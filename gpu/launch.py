"""Start a priority job with a declared GPU memory budget; make room by stopping the research server.

python -m gpu.launch --budget-gb X --name NAME [--wait SECONDS] -- command ...
python -m gpu.launch status | tick
Exit 3 = the budget does not fit. Output: numbers and names only.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

from gpu import nvsmi, server
from gpu.common import (ROOT, append_line, ensure_state, load_config, locked, open_private_log, pid_alive,
                        read_json, state, utc_now, write_json)


def tree_pids(root):
    out = subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True, timeout=30).stdout
    children = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
    seen, todo = set(), [int(root)]
    while todo:
        p = todo.pop()
        if p not in seen:
            seen.add(p)
            todo.extend(children.get(p, []))
    return seen


def tree_gpu_gb(root, gpu):
    pids = tree_pids(root)
    return round(sum(p["used_gb"] for p in gpu.get("procs", []) if p["pid"] in pids), 3)


def live_jobs(cfg, prune=False):
    jobs = [j for j in read_json(state(cfg, "jobs.json"), []) if pid_alive(j["pid"])]
    if prune:
        write_json(state(cfg, "jobs.json"), jobs)
    return jobs


def headroom(jobs, gpu):
    """GPU memory promised to running jobs but not yet used by them."""
    return round(sum(max(0.0, j["budget_gb"] - tree_gpu_gb(j["pid"], gpu)) for j in jobs), 3)


def _numbers(cfg, budget):
    jobs = live_jobs(cfg, prune=True)
    gpu = nvsmi.query()
    head = headroom(jobs, gpu)
    return {"free_gb": gpu["free_gb"], "headroom_gb": head, "available_gb": round(gpu["free_gb"] - head, 3),
            "need_gb": budget + cfg["floor_gb"], "jobs": len(jobs)}


def _fmt(d):
    return " ".join(f"{k}={v}" for k, v in d.items())


def admit(cfg, name, budget, wait_s):
    """Register the job when it fits. Returns True, or False after wait_s seconds."""
    deadline = time.time() + wait_s
    while True:
        with locked(cfg):
            n = _numbers(cfg, budget)
            if n["available_gb"] < n["need_gb"] and server.running(cfg):
                print(f"launch: stopping research server name={name} {_fmt(n)}", flush=True)
                state(cfg, "server_paused").write_text((server.status(cfg)["phase"] or "online") + "\n")
                server.stop(cfg)
                t0 = time.time()
                while time.time() - t0 < cfg.get("release_wait_s", 90):
                    n = _numbers(cfg, budget)
                    if n["available_gb"] >= n["need_gb"]:
                        break
                    time.sleep(cfg.get("release_poll_s", 2))
                print(f"launch: server stopped seconds={round(time.time() - t0, 1)}", flush=True)
            if n["available_gb"] >= n["need_gb"]:
                jobs = live_jobs(cfg)
                jobs.append({"name": name, "pid": os.getpid(), "budget_gb": budget, "started": utc_now()})
                write_json(state(cfg, "jobs.json"), jobs)
                print(f"launch: start name={name} budget_gb={budget} {_fmt(n)}", flush=True)
                return True
        if time.time() >= deadline:
            print(f"launch: does not fit name={name} budget_gb={budget} {_fmt(n)}", flush=True)
            return False
        time.sleep(cfg["poll_s"])


def tick(cfg=None):
    """Restart a paused server when free memory minus promised headroom covers it plus the floor."""
    cfg = cfg or load_config()
    with locked(cfg):
        paused = state(cfg, "server_paused")
        if not paused.exists():
            return "not-paused"
        if server.running(cfg):
            return "running"
        starting = state(cfg, "server_starting")
        if starting.exists() and time.time() - starting.stat().st_mtime < cfg["ready_timeout_s"] + 60:
            return "starting"
        gpu = nvsmi.query()
        avail = gpu["free_gb"] - headroom(live_jobs(cfg, prune=True), gpu)
        if avail < cfg["server_awake_gb"] + cfg["floor_gb"]:
            return "waiting"
        phase = paused.read_text().strip() or "online"
        starting.write_text(utc_now() + "\n")
        log = open_private_log(state(cfg, "server.log"))
        try:
            subprocess.Popen([sys.executable, "-m", "gpu.server", "start", "--phase", phase], cwd=str(ROOT),
                             stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        finally:
            os.close(log)
        print(f"launch: restarting research server phase={phase} available_gb={round(avail, 3)}", flush=True)
        return "restarting"


def run(cfg, name, budget, cmd):
    """Run the registered job as a child, track its peak GPU memory, deregister and log at exit."""
    t0 = time.time()
    peak, warned, last_tick, rc = 0.0, False, t0, 1
    child = subprocess.Popen(cmd)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda s, f: child.send_signal(s))
    try:
        while child.poll() is None:
            try:
                child.wait(timeout=cfg["poll_s"])
            except subprocess.TimeoutExpired:
                pass
            try:
                peak = max(peak, tree_gpu_gb(os.getpid(), nvsmi.query()))
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
            if peak > budget and not warned:
                print(f"launch: warning name={name} peak_gb={peak} budget_gb={budget}", flush=True)
                warned = True
            if time.time() - last_tick >= cfg.get("tick_s", 60):
                last_tick = time.time()
                tick(cfg)
        rc = child.returncode
    finally:
        with locked(cfg):
            jobs = [j for j in live_jobs(cfg) if j["pid"] != os.getpid()]
            write_json(state(cfg, "jobs.json"), jobs)
        secs = round(time.time() - t0, 1)
        append_line(state(cfg, "jobs_log.jsonl"), json.dumps(
            {"name": name, "budget_gb": budget, "peak_gb": peak, "seconds": secs, "returncode": rc,
             "time": utc_now()}))
        print(f"launch: done name={name} returncode={rc} seconds={secs} peak_gb={peak}", flush=True)
        tick(cfg)
    return rc if rc >= 0 else 128 - rc


def status(cfg):
    gpu = nvsmi.query()
    jobs = live_jobs(cfg)
    return {"free_gb": gpu["free_gb"], "total_gb": gpu["total_gb"], "headroom_gb": headroom(jobs, gpu),
            "floor_gb": cfg["floor_gb"], "jobs": jobs, "server": server.status(cfg)}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cfg = load_config()
    ensure_state(cfg)
    if argv[:1] == ["status"]:
        print(json.dumps(status(cfg), indent=1))
        return 0
    if argv[:1] == ["tick"]:
        print(f"tick: {tick(cfg)}")
        return 0
    ap = argparse.ArgumentParser(prog="gpu.launch")
    ap.add_argument("--budget-gb", type=float, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--wait", type=float, default=0.0)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("no command given after --")
    if not admit(cfg, a.name, a.budget_gb, a.wait):
        return 3
    return run(cfg, a.name, a.budget_gb, cmd)


if __name__ == "__main__":
    sys.exit(main())
