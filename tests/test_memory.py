import json
import shutil
import tempfile
import unittest
from pathlib import Path

from scientist import init_store
from scientist.memory import Store


class TestStore(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_papers_claims_hypotheses_ledger(self):
        s = Store(self.dir / "a")
        pid = s.add_paper("library", "T", "some text", {"line": "L-01", "file": "t.txt"})
        self.assertTrue(pid.startswith("P-") and len(pid) == 14)
        self.assertEqual(s.add_paper("library", "T again", "some text"), pid)
        self.assertEqual(s.paper(pid)["line"], "L-01")
        self.assertEqual([p["id"] for p in s.papers("new")], [pid])
        s.set_paper(pid, status="read")
        self.assertEqual(s.papers("new"), [])
        self.assertEqual(s.paper_text(pid), "some text")
        c1 = s.add_claim({"paper": pid, "claim": "x", "quote": "q", "written_by": "m"})
        c2 = s.add_claim({"paper": pid, "claim": "y", "quote": "q", "written_by": "m"})
        self.assertEqual((c1["id"], c2["id"], c1["status"]), ("C-000001", "C-000002", "ok"))
        self.assertIn("time", c1)
        h = s.new_hypothesis({"statement": "s", "written_by": "m"})
        self.assertEqual((h["id"], h["status"]), ("H-0001", "proposed"))
        h["status"] = "frozen"
        s.save_hypothesis(h)
        self.assertEqual(s.hypothesis("H-0001")["status"], "frozen")
        self.assertEqual(len(s.hypotheses("frozen")), 1)
        e = s.append_experiment({"idea": "i", "verdict": "fail"})
        self.assertEqual(e["id"], "E-0001")
        s.append_experiment({"id": "X-7", "idea": "seed"})
        self.assertEqual(s.append_experiment({"idea": "j"})["id"], "E-0002")
        s.event("test", n=1)
        s.decide("did something")
        self.assertEqual(s.events()[0]["kind"], "test")
        self.assertIn("did something", (s.root / "decisions.log").read_text())

    def test_parent_is_read_only_and_prefix(self):
        pub = Store(self.dir / "pub")
        pid = pub.add_paper("library", "T", "public text")
        pub.add_claim({"paper": pid, "claim": "public", "quote": "q"})
        pub.new_hypothesis({"statement": "public h"})
        pub.append_experiment({"idea": "public row"})
        before = {p: p.read_bytes() for p in (self.dir / "pub").rglob("*") if p.is_file()}
        prot = Store(self.dir / "prot", parent=self.dir / "pub", prefix="P")
        self.assertEqual(prot.add_claim({"paper": pid, "claim": "c", "quote": "q"})["id"], "PC-000001")
        self.assertEqual(prot.new_hypothesis({"statement": "s"})["id"], "PH-0001")
        self.assertEqual(prot.append_experiment({"idea": "r"})["id"], "PE-0001")
        self.assertEqual(len(prot.claims()), 2)
        self.assertEqual(len(prot.hypotheses()), 2)
        self.assertEqual(len(prot.experiments()), 2)
        prot.set_paper(pid, status="read")
        self.assertEqual(prot.paper(pid)["status"], "read")
        self.assertEqual(pub.paper(pid)["status"], "new")
        after = {p: p.read_bytes() for p in (self.dir / "pub").rglob("*") if p.is_file()}
        self.assertEqual(before, after)

    def test_init_store_seed_and_git(self):
        seed = self.dir / "seed.jsonl"
        seed.write_text(json.dumps({"id": "HIST-001", "origin": "project_history", "idea": "a", "measure": "m",
                                    "verdict": "fail", "lesson": "l", "do_not_repeat_unless": "u"}) + "\n")
        s = init_store.create(self.dir / "st", seed_ledger=seed)
        self.assertEqual([e["id"] for e in s.experiments()], ["HIST-001"])
        init_store.create(self.dir / "st", seed_ledger=seed)  # second run does not copy again
        self.assertEqual(len(s.experiments()), 1)
        lines = s.agenda()["lines"]
        self.assertEqual([l["id"] for l in lines], ["L-01", "L-02", "L-03", "L-04"])
        self.assertTrue(lines[3]["exploration"])
        self.assertTrue(all(2 <= len(l["queries"]) <= 3 for l in lines))
        for d in ("inbox/done", "inbox/rejected", "queue", "quarantine", "logs"):
            self.assertTrue((s.root / d).is_dir())
        if shutil.which("git"):
            self.assertTrue((s.root / ".git").exists())
            Path(s.root / "note.txt").write_text("x")
            self.assertTrue(s.commit("add note"))


if __name__ == "__main__":
    unittest.main()
