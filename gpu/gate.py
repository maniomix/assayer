"""Duty-cycle gate for the research model's chat client.

While any priority job runs, the model may generate only `share` of the wall-clock time: after a request
that took d seconds the client sleeps d * (1/share - 1). Usage: gate.before(); <request>; gate.after(seconds).
python -m gpu.gate --set-share 0.2 | --show
"""
import argparse
import json
import sys
import time

from gpu.common import ensure_state, load_config, pid_alive, read_json, state


def pause_for(d, share):
    share = min(max(float(share), 1e-3), 1.0)
    return d * (1.0 / share - 1.0)


class DutyGate:
    def __init__(self, cfg=None, sleep=time.sleep):
        self.cfg = cfg or load_config()
        self.sleep = sleep

    def share(self):
        try:
            return float(state(self.cfg, "share").read_text().strip())
        except (FileNotFoundError, ValueError):
            return float(self.cfg["share_when_busy"])

    def busy(self):
        """Any live priority job (read-only: the loop users cannot write the state folder)."""
        return any(pid_alive(j["pid"]) for j in read_json(state(self.cfg, "jobs.json"), []))

    def paused(self):
        return state(self.cfg, "server_paused").exists() or state(self.cfg, "PAUSE").exists()

    def before(self):
        while self.paused():
            self.sleep(self.cfg.get("gate_poll_s", 10))

    def after(self, seconds):
        if not self.busy():
            return 0.0
        wait = pause_for(seconds, self.share())
        self.sleep(wait)
        return wait


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gpu.gate")
    ap.add_argument("--set-share", type=float)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config()
    if a.set_share is not None:
        if not 0 < a.set_share <= 1:
            ap.error("share must be in (0, 1]")
        ensure_state(cfg)
        state(cfg, "share").write_text(f"{a.set_share}\n")
    g = DutyGate(cfg)
    print(json.dumps({"share": g.share(), "busy": g.busy(), "paused": g.paused()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
