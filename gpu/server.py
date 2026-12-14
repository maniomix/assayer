"""Start, stop and check the research model server (one process group, one phase at a time).

python -m gpu.server start --phase online|protected [--no-wait] | stop | status
"""
import argparse
import getpass
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

from gpu.common import (append_line, ensure_state, load_config, open_private_log, pid_alive, read_json,
                        state, utc_now, write_json)


def _info(cfg):
    return read_json(state(cfg, "server.json"))


def running(cfg=None):
    cfg = cfg or load_config()
    info = _info(cfg)
    return bool(info) and pid_alive(info["pid"])


def _command(cfg, phase):
    ph = cfg["phases"][phase]
    subst = {"{port}": str(ph["port"]), "{gpu_frac}": str(cfg["gpu_frac"])}
    cmd = []
    for arg in cfg.get("serve_cmd_override") or cfg["serve_cmd"]:
        for k, v in subst.items():
            arg = arg.replace(k, v)
        cmd.append(arg)
    user = ph["server_user"]
    env = {k: str(v) for k, v in cfg.get("serve_env", {}).items()}
    if user == getpass.getuser():
        return cmd, dict(os.environ, **env), user
    home = f"/srv/sci/home/{user}"
    env.update(HOME=home, XDG_CACHE_HOME=f"{home}/.cache")
    return ["sudo", "-n", "-u", user, "env"] + [f"{k}={v}" for k, v in env.items()] + cmd, None, user


def _log_tail(cfg, n=20):
    try:
        with open(state(cfg, "server.log"), errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except FileNotFoundError:
        return ""


def wait_ready(timeout=None, cfg=None):
    """Wait until a real chat completion answers 200. Returns seconds waited."""
    cfg = cfg or load_config()
    timeout = cfg["ready_timeout_s"] if timeout is None else timeout
    info = _info(cfg) or {}
    url = f"http://127.0.0.1:{info.get('port')}/v1/chat/completions"
    body = json.dumps({"model": cfg["model_name"], "max_tokens": 4,
                       "messages": [{"role": "user", "content": "Say ok."}]}).encode()
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not info or not pid_alive(info["pid"]):
            raise RuntimeError("server process exited before it was ready; last log lines:\n" + _log_tail(cfg))
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=cfg.get("ready_request_s", 60)) as r:
                if r.status == 200:
                    return round(time.time() - t0, 1)
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(cfg.get("ready_poll_s", 5))
    raise TimeoutError(f"server not ready after {timeout} s; last log lines:\n" + _log_tail(cfg))


def start(phase, wait=True, cfg=None):
    cfg = cfg or load_config()
    if phase not in cfg["phases"]:
        raise ValueError(f"unknown phase {phase}")
    if running(cfg):
        raise RuntimeError("server already running; stop it first")
    ensure_state(cfg)
    cmd, env, user = _command(cfg, phase)
    log = open_private_log(state(cfg, "server.log"))
    try:
        os.write(log, f"\n=== {utc_now()} start phase={phase} user={user}\n".encode())
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    finally:
        os.close(log)
    info = {"pid": proc.pid, "pgid": proc.pid, "phase": phase, "user": user,
            "port": cfg["phases"][phase]["port"], "started": utc_now()}
    write_json(state(cfg, "server.json"), info)
    try:
        if wait:
            secs = wait_ready(cfg=cfg)
            print(f"server: ready phase={phase} seconds={secs}")
        state(cfg, "server_paused").unlink(missing_ok=True)
        state(cfg, "phase").write_text(phase + "\n")
    except BaseException:
        stop(cfg)
        raise
    finally:
        state(cfg, "server_starting").unlink(missing_ok=True)
    return info


def _signal_group(info, sig, same_user):
    if same_user:
        try:
            os.killpg(info["pgid"], sig)
        except ProcessLookupError:
            pass
        return
    name = "TERM" if sig == signal.SIGTERM else "KILL"
    subprocess.run(["sudo", "-n", "kill", f"-{name}", "--", f"-{info['pgid']}"], capture_output=True)
    if sig == signal.SIGKILL:  # anything left that runs as the server user
        subprocess.run(["sudo", "-n", "pkill", "-KILL", "-u", info["user"]], capture_output=True)


def stop(cfg=None):
    """Stop the server's process group: TERM, then KILL after stop_grace_s (60 s). Returns True if one was running."""
    cfg = cfg or load_config()
    info = _info(cfg)
    if not info:
        return False
    same_user = info["user"] == getpass.getuser()
    was_running = pid_alive(info["pid"])
    if was_running:
        t0 = time.time()
        _signal_group(info, signal.SIGTERM, same_user)
        while pid_alive(info["pid"]) and time.time() - t0 < cfg.get("stop_grace_s", 60):
            time.sleep(0.2)
        if pid_alive(info["pid"]):
            _signal_group(info, signal.SIGKILL, same_user)
            time.sleep(1)
        append_line(state(cfg, "server_events.tsv"),
                    f"{utc_now()}\tstop\t{info['phase']}\t{round(time.time() - t0, 1)}")
    state(cfg, "server.json").unlink(missing_ok=True)
    return was_running


def status(cfg=None):
    cfg = cfg or load_config()
    info = _info(cfg) or {}
    return {"running": running(cfg), "phase": info.get("phase"), "pid": info.get("pid"),
            "user": info.get("user"), "port": info.get("port"), "started": info.get("started"),
            "paused": state(cfg, "server_paused").exists()}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gpu.server")
    ap.add_argument("action", choices=["start", "stop", "status"])
    ap.add_argument("--phase", choices=["online", "protected"])
    ap.add_argument("--no-wait", action="store_true")
    a = ap.parse_args(argv)
    if a.action == "start":
        if not a.phase:
            ap.error("start needs --phase")
        start(a.phase, wait=not a.no_wait)
    elif a.action == "stop":
        print("server: stopped" if stop() else "server: not running")
    else:
        print(json.dumps(status(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
