"""Switch the research server between the online and the protected phase.

python -m gpu.phase switch online|protected [--dry-run-scrub] | show
Stop server -> wait until no server-user process holds GPU memory -> overwrite free memory -> check driver
-> start a fresh server under the new phase's user -> log.
"""
import argparse
import re
import pwd
import subprocess
import sys
import time

from gpu import launch, nvsmi, server
from gpu.common import append_line, ensure_state, load_config, state, utc_now


def current(cfg):
    try:
        return state(cfg, "phase").read_text().strip() or "none"
    except FileNotFoundError:
        return "none"


def owner_uid(pid):
    r = subprocess.run(["ps", "-o", "uid=", "-p", str(pid)], capture_output=True, text=True, timeout=10)
    return r.stdout.strip()


def server_uids(cfg):
    """Numeric ids of the server users; ps shortens long user names on Linux, so names are not compared."""
    out = set()
    for p in cfg["phases"].values():
        try:
            out.add(str(pwd.getpwnam(p["server_user"]).pw_uid))
        except KeyError:
            pass
    return out


def wait_no_server_procs(cfg):
    uids = server_uids(cfg)
    timeout = cfg.get("drain_timeout_s", 120)
    t0 = time.time()
    while True:
        left = [p["pid"] for p in nvsmi.query().get("procs", []) if owner_uid(p["pid"]) in uids]
        if not left:
            return round(time.time() - t0, 1)
        if time.time() - t0 > timeout:
            raise RuntimeError(f"phase switch refused: {len(left)} server process(es) still hold GPU memory "
                               f"after {timeout} s (pids {left}); kill them, then switch again")
        time.sleep(2)


def run_scrub(cfg, dry_run):
    keep = cfg["floor_gb"] + launch.headroom(launch.live_jobs(cfg), nvsmi.query())
    cmd = [sys.executable, "-m", "gpu.scrub", "--keep-gb", str(keep)] + (["--dry-run"] if dry_run else [])
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    print(out.strip())
    m = re.search(r"overwritten_gb=([0-9.]+)", out)
    return float(m.group(1)) if m else 0.0


def check_driver(cfg):
    drv = nvsmi.query().get("driver")
    if nvsmi.driver_ok(drv, cfg["min_driver"]):
        return True
    bar = "!" * 72
    print(f"{bar}\nWARNING: driver {drv} is older than {cfg['min_driver']}. The fix for cross-process GPU memory "
          f"disclosure is in {cfg['min_driver']}.\nUpdate the driver before trusting phase isolation.\n{bar}",
          file=sys.stderr)
    return False


def switch(to, cfg=None, dry_run_scrub=False):
    cfg = cfg or load_config()
    if to not in cfg["phases"]:
        raise ValueError(f"unknown phase {to}")
    ensure_state(cfg)
    if len({p["server_user"] for p in cfg["phases"].values()}) < len(cfg["phases"]):
        print("WARNING: phases share a server user; isolation needs a different user per phase", file=sys.stderr)
    frm, t0 = current(cfg), time.time()
    server.stop(cfg)
    wait_no_server_procs(cfg)
    gb = run_scrub(cfg, dry_run_scrub)
    check_driver(cfg)
    server.start(to, wait=True, cfg=cfg)
    secs = round(time.time() - t0, 1)
    append_line(state(cfg, "phase_log.tsv"), f"{utc_now()}\t{frm}\t{to}\t{gb}\t{secs}")
    print(f"phase: {frm} -> {to} scrubbed_gb={gb} seconds={secs}")
    return secs


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gpu.phase")
    ap.add_argument("action", choices=["switch", "show"])
    ap.add_argument("phase", nargs="?", choices=["online", "protected"])
    ap.add_argument("--dry-run-scrub", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config()
    if a.action == "show":
        print(current(cfg))
        return 0
    if not a.phase:
        ap.error("switch needs a phase")
    try:
        switch(a.phase, cfg, a.dry_run_scrub)
    except (RuntimeError, TimeoutError) as e:
        print(str(e), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
