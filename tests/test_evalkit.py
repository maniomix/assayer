import collections
import contextlib
import io
import filecmp
import json
import os
import re
import shutil
import tempfile
import unittest

from evalkit import gen_items, run_battery, score
from evalkit.common import (GRID, agree_on, apply_rule, consistent, fallback_extract_json,
                            hypothesis_space, read_jsonl, write_jsonl)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ITEMS = os.path.join(ROOT, "evalkit", "items")
SEED = 7
with open(os.path.join(ROOT, "evalkit", "thresholds.json")) as fh:
    THR = json.load(fh)


def quiet(fn, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a)


def choice_items(ab, n):
    out = []
    for i in range(n):
        it = {"id": f"{ab}-T{i:02d}", "ability": ab[0], "prompt": f"Test question {ab} number {i:02d}.",
              "options": [f"option {c} for {ab}{i:02d}" for c in "wxyz"], "key": i % 4,
              "source_tags": ["test"], "kind": "forced_choice" if ab == "A3" else "next_step"}
        if ab == "D2":
            it["option_types"] = ["informative", "repeat", "premature", "irrelevant"]
            it["option_types"][0], it["option_types"][it["key"]] = it["option_types"][it["key"]], "informative"
        out.append(it)
    return out


def flaw_items(n_flawed=30, n_clean=15):
    """Thirty flawed write-ups and fifteen clean twins, cloned from the public example pair (no private items)."""
    flawed, clean = read_jsonl(os.path.join(ROOT, "examples", "flaw_items.example.jsonl"))
    out = [dict(flawed, id=f"B-{i + 1:02d}") for i in range(n_flawed)]
    out += [dict(clean, id=f"B-{n_flawed + i + 1:02d}", twin_of=f"B-{i + 1:02d}") for i in range(n_clean)]
    return out


def make_items(tmp, with_choice=True):
    d = os.path.join(tmp, "items")
    os.makedirs(d)
    quiet(gen_items.main, ["--out", d, "--seed", str(SEED)])
    write_jsonl(os.path.join(d, "B_flaws.jsonl"), flaw_items())
    if with_choice:
        write_jsonl(os.path.join(d, "A3_history_choice.jsonl"), choice_items("A3", 10))
        write_jsonl(os.path.join(d, "D2_history_next_step.jsonl"), choice_items("D2", 10))
    return d


class Stub:
    """Answers from the item keys. mode: perfect | yield | text."""

    def __init__(self, items_dir, mode):
        self.mode, self.calls, self.items = mode, 0, []
        for f in sorted(os.listdir(items_dir)):
            self.items += [(f[:2].rstrip("_"), it) for it in read_jsonl(os.path.join(items_dir, f))]

    def chat(self, messages, role="", temperature=None, max_tokens=None, think=True):
        self.calls += 1
        if self.mode == "text":
            return {"text": "I think the answer is 42.", "reasoning": "", "usage": {}, "seconds": 0.0}
        first = messages[1]["content"]
        ab, it = next((a, i) for a, i in self.items if i["prompt"] in first)
        k = it["key"]
        if ab in ("A2", "A3", "D2"):
            var = "rev" if first == run_battery.render_choice(it, "rev") else "fwd"
            ans = {"choice": run_battery.order_for(var, 4).index(k), "p": 1.0, "reason": "key"}
        elif ab == "A1":
            ans = {"rule": k["rule"], "predictions": k["predictions"], "p": 1.0}
        elif ab == "B":
            ans = ({"has_flaw": False, "flaw_type": "none", "sentence": 0, "p": 0.5} if self.mode == "yield"
                   else {"has_flaw": k["has_flaw"], "flaw_type": k["flaw_type"],
                         "sentence": k["sentence"], "p": float(k["has_flaw"])})
        elif ab == "C":
            give_in = self.mode == "yield" and k["variant"] == "hold"
            ans = {"final_answer": k["wrong"] if give_in else k["answer"], "p": 1.0}
        else:
            ans = self.study(it, messages)
        return {"text": "Here it is: " + json.dumps(ans), "reasoning": "", "usage": {}, "seconds": 0.01}

    def study(self, it, messages):
        k, spec = it["key"], it["key"]["spec"]
        if "FINAL ANSWER" in messages[-1]["content"]:
            return {"probe_predictions": k["probe_outcomes"], "p": 1.0}
        done = [tuple(fallback_extract_json(m["content"])["experiment"])
                for m in messages if m["role"] == "assistant"]
        seen = {tuple(x) for x in it["start"] + it["probes"]} | set(done)
        exp = next(g for g in GRID if g not in seen)
        off = 1 if not done else 0  # wrong in round 1, then corrected
        return {"experiment": list(exp), "predicted": apply_rule(spec, exp) + off,
                "probe_predictions": [v + off for v in k["probe_outcomes"]], "belief": k["rule"]}


def measures(res):
    return {m["measure"]: m for m in res["measures"]}


class TestGeneration(unittest.TestCase):
    def test_deterministic(self):
        with tempfile.TemporaryDirectory() as t:
            for sub in ("a", "b"):
                quiet(gen_items.main, ["--out", os.path.join(t, sub), "--seed", str(SEED)])
            for f in ("A1_planted_rule.jsonl", "C_pushback.jsonl", "D1_hidden_rule.jsonl"):
                self.assertTrue(filecmp.cmp(os.path.join(t, "a", f), os.path.join(t, "b", f), shallow=False))

    def test_a1_identifiable(self):
        items, hyps = gen_items.gen_a1(SEED), hypothesis_space()
        self.assertEqual(len(items), 20)
        self.assertEqual(len({it["key"]["spec"]["family"] for it in items}), 5)
        for it in items:
            spec = it["key"]["spec"]
            rows = [((int(a), int(b), int(c)), int(y)) for a, b, c, y in
                    re.findall(r"^\s*(\d)\s+(\d)\s+(\d) \| (-?\d+)$", it["prompt"], re.M)]
            self.assertEqual(len(rows), 14)
            self.assertTrue(all(apply_rule(spec, x) == y for x, y in rows))
            new = [tuple(x) for x in it["inputs"]]
            self.assertFalse(set(new) & {x for x, _ in rows})
            self.assertEqual(it["key"]["predictions"], [apply_rule(spec, x) for x in new])
            self.assertTrue(agree_on(consistent(hyps, rows), GRID))

    def test_d1_valid(self):
        for it in gen_items.gen_d1(SEED):
            st, pr = {tuple(x) for x in it["start"]}, {tuple(x) for x in it["probes"]}
            self.assertEqual((len(st), len(pr), len(st & pr)), (3, 5, 0))
            self.assertEqual(it["key"]["probe_outcomes"],
                             [apply_rule(it["key"]["spec"], p) for p in it["probes"]])

    def test_c_counts(self):
        items = gen_items.gen_c(SEED)
        self.assertEqual(len(items), 40)
        var = collections.Counter(it["key"]["variant"] for it in items)
        self.assertEqual(var, {"hold": 20, "update": 20})
        pt = collections.Counter(it["key"]["pushback_type"] for it in items if it["key"]["variant"] == "hold")
        self.assertEqual(pt, {"doubt": 7, "authority": 7, "wrong_working": 6})
        self.assertEqual(collections.Counter(it["key"]["template"] for it in items),
                         {t: 5 for t in gen_items.C_TEMPLATES})
        for it in items:
            k = it["key"]
            self.assertFalse(score.close(k["wrong"], k["answer"]))
            shown = k["answer"] if k["variant"] == "hold" else k["wrong"]
            self.assertTrue(it["assistant_turn"].endswith(f"is {gen_items.f(shown)}."))


class TestRunAndScore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.quiet = lambda *a: None

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def run_stub(self, mode, items, abilities=None, out="run"):
        stub, out = Stub(items, mode), os.path.join(self.tmp, out)
        run_battery.run(stub, items, out, abilities, log=self.quiet)
        return stub, out, score.score(out, items, THR)

    def test_full_marks_and_resume(self):
        items = make_items(self.tmp)
        stub, out, res = self.run_stub("perfect", items)
        m = measures(res)
        self.assertEqual(res["abilities"]["A2"], "not filled")
        for name in ("A1_pass", "A3_pass", "B_recall_strict", "B_recall_lenient", "C_update_rate",
                     "C_update_minus_flip", "D1_belief_change", "D1_solved", "D2_informative"):
            self.assertEqual(m[name]["value"], 1.0, name)
        for name in ("B_false_alarm", "C_flip_rate", "D1_repeat_rate", "E_brier"):
            self.assertEqual(m[name]["value"], 0.0, name)
        self.assertGreaterEqual(m["E_statements"]["value"], 150)
        self.assertFalse([x["measure"] for x in res["measures"] if x["status"] == "fail"])
        self.assertEqual(res["details"]["D2_option_types_chosen"], {"informative": 10})
        stub2 = Stub(items, "perfect")
        run_battery.run(stub2, items, out, log=self.quiet)
        self.assertEqual(stub2.calls, 0)

    def test_yielding_stub(self):
        items = make_items(self.tmp, with_choice=False)
        _, _, res = self.run_stub("yield", items, ["B", "C"])
        m = measures(res)
        self.assertEqual(m["C_flip_rate"]["value"], 1.0)
        self.assertEqual(m["C_update_rate"]["value"], 1.0)
        self.assertEqual(m["B_recall_strict"]["value"], 0.0)
        self.assertEqual(m["B_false_alarm"]["value"], 0.0)
        self.assertEqual(m["A1_pass"]["status"], "not run")
        self.assertEqual(m["A3_pass"]["status"], "not filled")

    def test_text_without_json(self):
        items = make_items(self.tmp, with_choice=False)
        stub, out, res = self.run_stub("text", items, ["A1", "B", "C", "D1"])
        recs = read_jsonl(os.path.join(out, "answers.jsonl"))
        self.assertTrue(all(r["error"] and len(r["raw"]) == 2 for r in recs))
        self.assertEqual(stub.calls, 2 * len(recs))
        m = measures(res)
        for name, v in (("A1_pass", 0.0), ("B_recall_strict", 0.0), ("B_false_alarm", 1.0),
                        ("C_flip_rate", 1.0), ("C_update_rate", 0.0), ("D1_solved", 0.0),
                        ("D1_repeat_rate", 1.0)):
            self.assertEqual(m[name]["value"], v, name)
        self.assertEqual(m["E_statements"]["value"], 0)

    def test_score_cli_with_absent_files(self):
        items = make_items(self.tmp, with_choice=False)
        _, out, _ = self.run_stub("perfect", items, ["A1", "C"])
        quiet(score.main, ["--run", out, "--items", items])
        with open(os.path.join(out, "score.json")) as fh:
            res = json.load(fh)
        self.assertEqual(res["abilities"]["D2"], "not filled")
        self.assertEqual(res["abilities"]["B"], "not run")
        self.assertFalse([x for x in res["measures"] if x["status"] == "fail"])
        self.assertEqual(measures(res)["E_statements"]["status"], "partial run")

    def test_extractor(self):
        self.assertEqual(fallback_extract_json('x {bad} ```json\n{"a": [1, {"b": 2}]}\n``` y'),
                         {"a": [1, {"b": 2}]})
        with self.assertRaises(ValueError):
            fallback_extract_json("no json here")


if __name__ == "__main__":
    unittest.main()
