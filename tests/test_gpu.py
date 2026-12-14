"""Tests for gpu/: fake nvidia-smi (NVSMI_FAKE), state in a temp folder, a tiny HTTP server as the model."""
import getpass
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

from gpu import gate, launch, nvsmi, phase, scrub, server
from gpu.common import ROOT, write_json

FAKE_SERVER = r'''
import json, os, signal, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

def release(*_):
    path, free = os.environ.get("NVSMI_FAKE"), os.environ.get("FAKE_FREE_AFTER_STOP")
    if path and free:
        d = json.load(open(path)); d["free_gb"] = float(free); json.dump(d, open(path, "w"))
    os._exit(0)

signal.signal(signal.SIGTERM, release)

class H(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass

class Quick(HTTPServer):
    def server_bind(self):  # plain bind: HTTPServer would look up the host name here, which can take many seconds
        import socketserver
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]
Quick(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
'''


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.state = d / "state"
        self.fake = d / "nvsmi.json"
        script = d / "fake_server.py"
        script.write_text(FAKE_SERVER)
        self.set_gpu(free=10)
        me = getpass.getuser()
        self.cfg = {
            "state_dir": str(self.state), "floor_gb": 8, "server_awake_gb": 50, "gpu_frac": 0.5,
            "share_when_busy": 0.1, "poll_s": 0.2, "ready_timeout_s": 20, "min_driver": "580.178.04",
            "ready_poll_s": 0.1, "ready_request_s": 5, "stop_grace_s": 5, "release_wait_s": 5,
            "release_poll_s": 0.1, "tick_s": 0.5, "drain_timeout_s": 0.5, "gate_poll_s": 10,
            "phases": {"online": {"server_user": me, "loop_user": me, "port": free_port()},
                       "protected": {"server_user": me, "loop_user": me, "port": free_port()}},
            "serve_env": {"NVSMI_FAKE": str(self.fake), "FAKE_FREE_AFTER_STOP": "90"},
            "serve_cmd": ["false"], "serve_cmd_override": [sys.executable, str(script), "{port}"],
            "model_name": "fake"}
        self.cfg_path = d / "gpu.json"
        self.cfg_path.write_text(json.dumps(self.cfg))
        self.old_env = dict(os.environ)
        os.environ.update(NVSMI_FAKE=str(self.fake), SCI_STATE=str(self.state), SCI_GPU_CONFIG=str(self.cfg_path))
        self.state.mkdir()

    def tearDown(self):
        server.stop(self.cfg)
        os.environ.clear()
        os.environ.update(self.old_env)
        self.tmp.cleanup()

    def set_gpu(self, free, procs=(), driver="580.178.04"):
        write_json(self.fake, {"total_gb": 100, "used_gb": 100 - free, "free_gb": free, "util": 0,
                               "driver": driver, "procs": list(procs)})

    def launch(self, *args):
        return subprocess.run([sys.executable, "-m", "gpu.launch", *args], cwd=str(ROOT), capture_output=True,
                              text=True, timeout=40)

    def chat(self, port):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=b"{}")
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status


class TestGate(Base):
    def test_arithmetic(self):
        self.assertAlmostEqual(gate.pause_for(1.0, 0.1), 9.0)
        self.assertAlmostEqual(gate.pause_for(2.0, 0.5), 2.0)
        self.assertAlmostEqual(gate.pause_for(3.0, 1.0), 0.0)

    def test_after_sleeps_only_when_busy(self):
        slept = []
        g = gate.DutyGate(self.cfg, sleep=slept.append)
        self.assertEqual(g.after(2.0), 0.0)
        self.assertEqual(slept, [])
        write_json(self.state / "jobs.json", [{"name": "j", "pid": os.getpid(), "budget_gb": 1, "started": "t"}])
        self.assertTrue(g.busy())
        g.after(1.0)
        self.assertAlmostEqual(slept[-1], 9.0)
        (self.state / "share").write_text("0.5\n")
        g.after(1.0)
        self.assertAlmostEqual(slept[-1], 1.0)

    def test_before_waits_while_paused(self):
        pause = self.state / "PAUSE"
        pause.write_text("")
        calls = []

        def fake_sleep(s):
            calls.append(s)
            if len(calls) == 2:
                pause.unlink()
        gate.DutyGate(self.cfg, sleep=fake_sleep).before()
        self.assertEqual(calls, [10, 10])


class TestNvsmi(Base):
    def test_fake_and_parse(self):
        self.assertEqual(nvsmi.query()["free_gb"], 10)
        q = nvsmi.parse("275040, 1024, 274016, 37, 580.178.04\n",
                        "1234, 2048, /usr/bin/python3\n5678, [N/A], vllm, serve\n")
        self.assertAlmostEqual(q["total_gb"], 268.594, places=2)
        self.assertEqual(q["driver"], "580.178.04")
        self.assertEqual(q["procs"][0], {"pid": 1234, "used_gb": 2.0, "name": "/usr/bin/python3"})
        self.assertEqual(q["procs"][1]["used_gb"], 0.0)
        self.assertEqual(q["procs"][1]["name"], "vllm, serve")

    def test_driver_ok(self):
        self.assertTrue(nvsmi.driver_ok("580.178.04", "580.178.04"))
        self.assertTrue(nvsmi.driver_ok("580.200.1", "580.178.04"))
        self.assertTrue(nvsmi.driver_ok("590.10", "580.178.04"))
        self.assertFalse(nvsmi.driver_ok("580.95.05", "580.178.04"))
        self.assertFalse(nvsmi.driver_ok("580.178", "580.178.04"))
        self.assertFalse(nvsmi.driver_ok(None, "580.178.04"))


class TestServer(Base):
    def test_start_ready_stop(self):
        info = server.start("online", cfg=self.cfg)
        self.assertTrue(server.running(self.cfg))
        st = server.status(self.cfg)
        self.assertEqual((st["phase"], st["port"]), ("online", info["port"]))
        self.assertEqual(self.chat(info["port"]), 200)
        self.assertEqual((self.state / "phase").read_text().strip(), "online")
        self.assertEqual(oct((self.state / "server.log").stat().st_mode & 0o777), "0o600")
        self.assertTrue(server.stop(self.cfg))
        self.assertFalse(server.running(self.cfg))
        self.assertFalse((self.state / "server.json").exists())

    def test_death_before_ready(self):
        cfg = dict(self.cfg, serve_cmd_override=[sys.executable, "-c", "print('boom-xyz'); raise SystemExit(1)"])
        with self.assertRaises(RuntimeError) as cm:
            server.start("online", cfg=cfg)
        self.assertIn("boom-xyz", str(cm.exception))
        self.assertFalse(server.running(cfg))


class TestLaunch(Base):
    def test_refuses_when_no_fit_and_no_server(self):
        r = self.launch("--budget-gb", "5", "--name", "big", "--", "sleep", "0.1")
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("does not fit", r.stdout)
        self.assertFalse((self.state / "jobs_log.jsonl").exists())

    def test_runs_when_it_fits(self):
        self.set_gpu(free=50)
        r = self.launch("--budget-gb", "5", "--name", "small", "--", "sh", "-c", "exit 4")
        self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
        log = [json.loads(x) for x in (self.state / "jobs_log.jsonl").read_text().splitlines()]
        self.assertEqual((log[0]["name"], log[0]["returncode"]), ("small", 4))
        self.assertEqual(json.loads((self.state / "jobs.json").read_text()), [])

    def test_stops_server_then_tick_restarts_it(self):
        server.start("online", cfg=self.cfg)
        r = self.launch("--budget-gb", "5", "--name", "job1", "--", "sleep", "1")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("stopping research server", r.stdout)
        self.assertIn("restarting research server", r.stdout)
        log = [json.loads(x) for x in (self.state / "jobs_log.jsonl").read_text().splitlines()]
        self.assertEqual(log[0]["name"], "job1")
        self.assertGreaterEqual(log[0]["seconds"], 1)
        t0 = time.time()
        while (self.state / "server_paused").exists() and time.time() - t0 < 20:
            time.sleep(0.1)
        self.assertFalse((self.state / "server_paused").exists())
        self.assertTrue(server.running(self.cfg))
        self.assertEqual(self.chat(self.cfg["phases"]["online"]["port"]), 200)

    def test_tick_waits_without_memory(self):
        (self.state / "server_paused").write_text("online\n")
        self.set_gpu(free=40)  # 40 < 50 + 8
        self.assertEqual(launch.tick(self.cfg), "waiting")
        self.assertFalse(server.running(self.cfg))

    def test_headroom(self):
        child = subprocess.Popen(["sleep", "5"])
        try:
            gpu = {"procs": [{"pid": child.pid, "used_gb": 3.0, "name": "x"}]}
            self.assertIn(child.pid, launch.tree_pids(os.getpid()))
            self.assertEqual(launch.tree_gpu_gb(os.getpid(), gpu), 3.0)
            jobs = [{"pid": os.getpid(), "budget_gb": 20}, {"pid": 999999, "budget_gb": 4},
                    {"pid": os.getpid(), "budget_gb": 2}]
            self.assertEqual(launch.headroom(jobs, gpu), 17 + 4 + 0)
        finally:
            child.kill()
            child.wait()


class TestScrubAndPhase(Base):
    def test_plan(self):
        self.assertEqual(scrub.plan(30, 8), [4.0] * 5 + [2.0])
        self.assertEqual(scrub.plan(5, 8), [])
        self.assertEqual(scrub.plan(16, 8), [4.0, 4.0])

    def test_dry_run_cli(self):
        r = subprocess.run([sys.executable, "-m", "gpu.scrub", "--dry-run", "--keep-gb", "2"], cwd=str(ROOT),
                           capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("chunks=2 gb=8", r.stdout)

    def test_switch(self):
        server.start("online", cfg=self.cfg)
        phase.switch("protected", cfg=self.cfg, dry_run_scrub=True)
        self.assertEqual(phase.current(self.cfg), "protected")
        self.assertEqual(server.status(self.cfg)["phase"], "protected")
        self.assertEqual(self.chat(self.cfg["phases"]["protected"]["port"]), 200)
        row = (self.state / "phase_log.tsv").read_text().strip().split("\t")
        self.assertEqual(row[1:4], ["online", "protected", "0.0"])

    def test_switch_refuses_while_server_process_on_gpu(self):
        self.set_gpu(free=50, procs=[{"pid": os.getpid(), "used_gb": 1.0, "name": "python"}])
        with self.assertRaises(RuntimeError) as cm:
            phase.switch("online", cfg=self.cfg, dry_run_scrub=True)
        self.assertIn("still hold GPU memory", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
