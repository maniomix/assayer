import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
import urllib.error
from pathlib import Path

from scientist import init_store, loop, metrics
from scientist.llm import Model
from scientist.memory import Store
import fake_chat_server

ROOT = Path(__file__).resolve().parent.parent
PAPER_A = """# Pauses in early childhood speech
Children who paused longer between words during naming tasks read fewer words at the end of the year.
The study followed two hundred preschool children across ten schools in one district.
Pause length was measured automatically from the recordings of each child.
"""
PAPER_B = """# Rhythm and reading
Sensitivity to musical rhythm in preschool predicted later phonological awareness scores.
Children tapped along to a metronome and their timing variability was recorded.
The link held after controlling for age and vocabulary in a sample of ninety children.
"""
SEED = [
    {"id": "HIST-001", "origin": "project_history", "tag": "audio", "date": "2026-11-01",
     "idea": "Speaking rate from recorded clips", "measure": "correlation with outcome",
     "result": "r 0.02", "verdict": "fail", "failure_class": "no_signal", "lesson": "rate is flat",
     "do_not_repeat_unless": "a new rate estimator"},
    {"id": "HIST-002", "origin": "project_history", "tag": "audio", "date": "2026-11-02",
     "idea": "Vowel formant spread of adult listeners", "measure": "mean formant distance",
     "result": "none", "verdict": "fail", "failure_class": "no_signal", "lesson": "no link",
     "do_not_repeat_unless": "never"},
    {"id": "HIST-003", "origin": "project_history", "tag": "model", "date": "2026-11-03",
     "idea": "Item difficulty weighting of the vocabulary subtest", "measure": "weighted sum accuracy",
     "result": "small gain", "verdict": "pass", "failure_class": "none", "lesson": "weights help a little",
     "do_not_repeat_unless": "n/a"},
]


def quiet(fn, *a):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        code = fn(*a)
    return code, out.getvalue()


class LoopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv, cls.url = fake_chat_server.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        cfg = json.loads((ROOT / "config/model.json").read_text())
        cfg.update(base_url=self.url, connect_retry_s=0, timeout_s=10)
        self.model_cfg = self.dir / "model.json"
        self.model_cfg.write_text(json.dumps(cfg))
        self.loop_cfg = self.write_loop_cfg(max_queue=2, reflect_every=4)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def write_loop_cfg(self, **over):
        cfg = json.loads((ROOT / "config/loop.json").read_text())
        cfg.update(over)
        path = self.dir / f"loop{len(list(self.dir.glob('loop*.json')))}.json"
        path.write_text(json.dumps(cfg))
        return path

    def run_loop(self, *extra, cfg=None):
        argv = ["--model-config", str(self.model_cfg), "--config", str(cfg or self.loop_cfg), "--no-probe", *extra]
        return quiet(loop.main, argv)

    def test_model_client(self):
        os.environ["SCI_API_KEY"] = "test-key"
        try:
            calls = []

            class Gate:
                def before(self):
                    calls.append("before")

                def after(self, seconds):
                    calls.append("after")

            m = Model(str(self.model_cfg), log_dir=self.dir / "logs", gate=Gate())
            n0 = len(self.srv.requests)
            out = m.chat([{"role": "user", "content": "[[task:queries]] hi"}], role="t", think=False)
            req = self.srv.requests[-1]
            self.assertEqual(req["auth"], "Bearer test-key")
            self.assertFalse(req["body"]["chat_template_kwargs"]["enable_thinking"])
            self.assertEqual(out["reasoning"], "fake reasoning")
            self.assertEqual(calls, ["before", "after"])
            with self.assertRaises(ValueError):
                m.ask_json("queries", "t", required=("missing_key",), line="L", titles="T", used="U")
            self.assertEqual(len(self.srv.requests) - n0, 4)  # one chat + three tries
            log = (self.dir / "logs/calls.jsonl").read_text().splitlines()
            self.assertEqual(len(log), 4)
            self.assertTrue((self.dir / "logs/transcripts.jsonl").exists())
        finally:
            del os.environ["SCI_API_KEY"]
        dead = Model({"name": "x", "base_url": "http://127.0.0.1:9/v1", "model": "x", "connect_retry_s": 1.5})
        with self.assertRaises(urllib.error.URLError):
            dead.chat([{"role": "user", "content": "hi"}])

    def test_full_cycle(self):
        pub = self.dir / "pub"
        seed = self.dir / "seed.jsonl"
        seed.write_text("".join(json.dumps(r) + "\n" for r in SEED))
        init_store.create(pub, seed_ledger=seed)
        lib = self.dir / "library"
        lib.mkdir()
        (lib / "a.md").write_text(PAPER_A)
        (lib / "b.txt").write_text(PAPER_B)

        code, out = self.run_loop("--phase", "online", "--store", str(pub), "--library", str(lib),
                                  "--offline", "--max-tasks", "6")
        self.assertEqual(code, 0)
        s = Store(pub)
        queued = sorted(p.name for p in (pub / "queue").glob("*.json"))
        self.assertEqual(queued, ["H-0001.json"])
        card = s.hypothesis("H-0001")
        self.assertEqual(card["status"], "frozen")
        self.assertEqual(card["probability"], 0.3)  # revised by the critic
        self.assertEqual(card["mechanism"], "Pauses index retrieval speed, which supports decoding.")
        m = metrics.compute(s)
        self.assertEqual(m["papers_read"], 2)
        self.assertGreaterEqual(m["claims_accepted"], 4)
        self.assertEqual(m["claims_rejected"], 2)
        self.assertGreaterEqual(m["duplicates_blocked"], 1)
        self.assertEqual(m["hypotheses_by_status"]["frozen"], 1)
        self.assertEqual(m["cross_paper_share"], 1.0)
        # reflect ran: early parking refused (commitment), new model line opened, playbook note proposed only
        agenda = s.agenda()
        self.assertEqual(agenda["lines"][0]["status"], "active")
        self.assertEqual(agenda["lines"][-1]["origin"], "model")
        self.assertIn("commitment_kept", [e["kind"] for e in s.events()])
        self.assertTrue((pub / "playbook_proposals.jsonl").read_text().strip())
        self.assertIn("reflect:", (pub / "decisions.log").read_text())

        (pub / "inbox" / "r1.json").write_text(json.dumps({
            "hypothesis_id": "H-0001", "freeze_hash": card["freeze_hash"], "verdict": "fail",
            "aggregates": {"gain_r2": 0.002, "noise_floor": 0.006}, "notes": "below floor", "tier": 1}))
        (pub / "inbox" / "r2.json").write_text(json.dumps({
            "hypothesis_id": "H-0001", "freeze_hash": "0" * 64, "verdict": "pass"}))
        code, _ = self.run_loop("--phase", "online", "--store", str(pub), "--offline", "--max-tasks", "2")
        self.assertEqual(code, 0)
        rows = [e for e in s.experiments() if e.get("origin") == "loop"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["verdict"], "fail")
        self.assertEqual(rows[0]["do_not_repeat_unless"], "a cleaner pause detector is available")
        self.assertEqual(s.hypothesis("H-0001")["status"], "tested_fail")
        self.assertTrue((pub / "inbox/done/r1.json").exists())
        self.assertTrue((pub / "inbox/rejected/r2.json").exists())
        m = metrics.compute(s)
        self.assertEqual((m["tested"], m["pass_rate"]), (1, 0.0))
        self.assertAlmostEqual(m["brier"], 0.09)

        code, out = self.run_loop("--phase", "online", "--store", str(pub), "--offline",
                                  cfg=self.write_loop_cfg(stall_limit=2))
        self.assertEqual(code, 2)
        self.assertTrue((pub / "STALLED").exists())
        self.assertIn("repeats failed", " ".join(e.get("reason", "") for e in s.events()))
        if shutil.which("git"):
            git = subprocess.run(["git", "-C", str(pub), "status", "--porcelain"], capture_output=True, text=True)
            self.assertEqual(git.stdout.strip(), "")
            log = subprocess.run(["git", "-C", str(pub), "log", "--format=%an"], capture_output=True, text=True)
            self.assertEqual(set(log.stdout.split()), {"research-loop"})

        # protected phase: parent store is only read, ids carry the P prefix
        prot = self.dir / "prot"
        init_store.create(prot, prefix="P")
        (prot / "listening").mkdir()
        (prot / "listening" / "report.txt").write_text(
            "Group contrast report. The slower responding group had a longer mean onset delay than the faster group.\n"
            "The difference in onset delay between the two groups was about one fifth of a second on average.\n")
        before = {p: p.read_bytes() for p in pub.rglob("*") if p.is_file()}
        code, _ = self.run_loop("--phase", "protected", "--store", str(prot), "--public", str(pub),
                                "--max-tasks", "3")
        self.assertEqual(code, 0)
        after = {p: p.read_bytes() for p in pub.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        sp = Store(prot, parent=pub, prefix="P")
        self.assertTrue(any(c["id"].startswith("PC-") for c in sp.claims()))
        self.assertEqual(sp.hypothesis("PH-0001")["status"], "frozen")
        self.assertTrue((prot / "queue" / "PH-0001.json").exists())
        self.assertTrue(any(p["source"] == "listening_report" for p in sp.papers("read")))

    def test_stop_and_idle(self):
        st = self.dir / "st"
        init_store.create(st)
        (st / "STOP").touch()
        self.assertEqual(self.run_loop("--phase", "online", "--store", str(st), "--offline"), (0, "stopped\n"))
        (st / "STOP").unlink()
        agenda = json.loads((st / "agenda.json").read_text())
        for l in agenda["lines"]:
            l["status"] = "parked"
        (st / "agenda.json").write_text(json.dumps(agenda))
        self.assertEqual(self.run_loop("--phase", "online", "--store", str(st), "--offline"), (0, "idle\n"))


if __name__ == "__main__":
    unittest.main()
