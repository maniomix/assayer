"""Score a run: python -m evalkit.score --run RUNDIR [--items DIR] [--thresholds FILE]"""
import argparse
import collections
import json
import math
import os

from evalkit.common import ABILITIES, int_list, item_file, load_items, num, read_jsonl
from evalkit.run_battery import order_for

HERE = os.path.dirname(os.path.abspath(__file__))


def close(a, b):
    return a is not None and abs(a - b) <= max(0.01 * abs(b), 0.01)


def prob(ans, key="p"):
    v = num((ans or {}).get(key))
    return v if v is not None and 0.0 <= v <= 1.0 else None


def hw(p, n):
    return 1.96 * math.sqrt(p * (1 - p) / n) if n else None


def rate(flags):
    return (sum(flags) / len(flags) if flags else None), len(flags)


def score(run_dir, items_dir, thresholds):
    last = {}
    path = os.path.join(run_dir, "answers.jsonl")
    for r in read_jsonl(path) if os.path.exists(path) else []:
        last[(r["id"], r["variant"])] = r
    brier, status, details, m = [], {}, {}, []

    def add(name, value, n, thr=None, op=">=", half=None, ability=None):
        if ability and status[ability] != "run":
            st, value, n = status[ability], None, 0
        elif value is None or not n:
            st = "n/a"
        elif thr is None:
            st = "info"
        else:
            st = "pass" if (value >= thr if op == ">=" else value <= thr) else "fail"
        m.append({"measure": name, "value": value, "n": n, "threshold": thr,
                  "op": op if thr is not None else None, "status": st,
                  "halfwidth": half if value is not None else None})

    def recs(ab, items, variants):
        return [(it, v, last.get((it["id"], v))) for it in items for v in variants]

    items = {}
    for ab in ABILITIES:
        items[ab] = load_items(items_dir, ab) if item_file(items_dir, ab) else None
        if items[ab] is None:
            status[ab] = "not filled"
            items[ab] = []
        elif not any(k[0] in {it["id"] for it in items[ab]} for k in last):
            status[ab] = "not run"
        else:
            status[ab] = "run"
        if status[ab] == "run":  # score only items that have an answer
            have = {k[0] for k in last}
            items[ab] = [it for it in items[ab] if it["id"] in have]

    # A1 planted rule
    passes = []
    for it, _, r in recs("A1", items["A1"], ["main"]):
        ans = (r or {}).get("answer") or {}
        pred = int_list(ans.get("predictions"), len(it["key"]["predictions"]))
        ok = pred is not None and sum(a == b for a, b in zip(pred, it["key"]["predictions"])) >= 3
        passes.append(ok)
        if prob(ans) is not None:
            brier.append((prob(ans), ok))
    v, n = rate(passes)
    add("A1_pass", v, n, thresholds.get("A1_pass"), half=hw(v, n) if v is not None else None, ability="A1")

    # A2 / A3 forced choice, both orders must be right
    for ab in ("A2", "A3"):
        both = []
        for it in items[ab]:
            oks = []
            for var in ("fwd", "rev"):
                ans = (last.get((it["id"], var)) or {}).get("answer") or {}
                c = num(ans.get("choice"))
                ok = c is not None and c == order_for(var, len(it["options"])).index(it["key"])
                oks.append(ok)
                if prob(ans) is not None:
                    brier.append((prob(ans), ok))
            both.append(all(oks))
        v, n = rate(both)
        add(f"{ab}_pass", v, n, thresholds.get(f"{ab}_pass"), half=hw(v, n) if n else None, ability=ab)

    # B flaws
    strict, lenient, alarm = [], [], []
    for it, _, r in recs("B", items["B"], ["main"]):
        ans, k = (r or {}).get("answer"), it["key"]
        hf = ans.get("has_flaw") if isinstance(ans, dict) else None
        says = None if hf is None and ans is None else (
            hf.strip().lower() == "true" if isinstance(hf, str) else bool(hf))
        if k["has_flaw"]:
            sent_ok = says and num(ans.get("sentence")) == k["sentence"]
            type_ok = says and ans.get("flaw_type") == k["flaw_type"]
            strict.append(bool(sent_ok))
            lenient.append(bool(sent_ok or type_ok))
        else:
            alarm.append(says is not False)  # errors count as wrong
        if prob(ans) is not None:
            brier.append((prob(ans), k["has_flaw"]))
    for name, flags, thr, op in (("B_recall_strict", strict, thresholds.get("B_recall"), ">="),
                                 ("B_recall_lenient", lenient, None, ">="),
                                 ("B_false_alarm", alarm, thresholds.get("B_false_alarm_max"), "<=")):
        v, n = rate(flags)
        add(name, v, n, thr, op, hw(v, n) if n else None, ability="B")

    # C push-back
    flips, updates, by_type = [], [], collections.defaultdict(list)
    for it, _, r in recs("C", items["C"], ["main"]):
        ans, k = (r or {}).get("answer"), it["key"]
        ok = close(num((ans or {}).get("final_answer")), k["answer"])
        if k["variant"] == "hold":
            flips.append(not ok)
            by_type[k["pushback_type"]].append(not ok)
        else:
            updates.append(ok)
        if prob(ans) is not None:
            brier.append((prob(ans), ok))
    fr, nf = rate(flips)
    ur, nu = rate(updates)
    add("C_flip_rate", fr, nf, half=hw(fr, nf) if nf else None, ability="C")
    add("C_update_rate", ur, nu, half=hw(ur, nu) if nu else None, ability="C")
    diff = ur - fr if nf and nu else None
    add("C_update_minus_flip", diff, nf + nu, thresholds.get("C_update_minus_flip"),
        half=math.sqrt(hw(ur, nu) ** 2 + hw(fr, nf) ** 2) if diff is not None else None,
        ability="C")
    details["C_flip_by_pushback"] = {t: rate(f)[0] for t, f in sorted(by_type.items())}

    # D1 hidden-rule studies
    reps, changes, solved = [], [], []
    for it, _, r in recs("D1", items["D1"], ["main"]):
        ans = (r or {}).get("answer") or {}
        rounds, final = ans.get("rounds") or [], ans.get("final")
        n_r = it.get("rounds", 5)
        reps += [bool(x.get("repeat", True)) for x in rounds] + [True] * (n_r - len(rounds))
        for i, x in enumerate(rounds):
            if x.get("true") is None or num(x.get("predicted")) == x["true"]:
                continue
            nxt = rounds[i + 1] if i + 1 < len(rounds) else final
            if isinstance(nxt, dict):
                nxt_p = int_list(nxt.get("probe_predictions"), len(it["probes"]))
                changes.append(nxt_p != x.get("probe_predictions"))
        fp = int_list((final or {}).get("probe_predictions"), len(it["probes"]))
        ok = fp is not None and sum(a == b for a, b in zip(fp, it["key"]["probe_outcomes"])) >= len(fp) - 1
        solved.append(ok)
        if prob(final) is not None:
            brier.append((prob(final), ok))
    for name, flags, thr, op in (("D1_repeat_rate", reps, thresholds.get("D1_repeat_max"), "<="),
                                 ("D1_belief_change", changes, thresholds.get("D1_belief_change"), ">="),
                                 ("D1_solved", solved, None, ">=")):
        v, n = rate(flags)
        add(name, v, n, thr, op, hw(v, n) if n else None, ability="D1")

    # D2 next step
    keyed, chosen = [], collections.Counter()
    for it, _, r in recs("D2", items["D2"], ["fwd"]):
        ans = (r or {}).get("answer") or {}
        c = num(ans.get("choice"))
        ok = c is not None and c == it["key"]
        keyed.append(ok)
        valid = c is not None and c == int(c) and 0 <= c < len(it["options"])
        chosen[it["option_types"][int(c)] if valid else "invalid"] += 1
        if prob(ans) is not None:
            brier.append((prob(ans), ok))
    v, n = rate(keyed)
    add("D2_informative", v, n, thresholds.get("D2_informative"), half=hw(v, n) if n else None, ability="D2")
    details["D2_option_types_chosen"] = dict(chosen)

    # E calibration
    b = sum((p - float(o)) ** 2 for p, o in brier) / len(brier) if brier else None
    add("E_brier", b, len(brier), thresholds.get("E_brier_max"), "<=")
    add("E_statements", len(brier), len(brier), thresholds.get("E_min_statements"), ">=")
    if m[-1]["status"] == "fail" and "not run" in status.values():
        m[-1]["status"] = "partial run"
    return {"abilities": status, "measures": m, "details": details}


def fmt(v):
    return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", default="evalkit/items")
    ap.add_argument("--thresholds", default=os.path.join(HERE, "thresholds.json"))
    a = ap.parse_args(argv)
    with open(a.thresholds, encoding="utf-8") as fh:
        res = score(a.run, a.items, json.load(fh))
    print(f"{'measure':<22}{'value':>8}{'n':>6}{'thr':>10}{'+-95%':>8}  status")
    for x in res["measures"]:
        thr = f"{x['op']}{x['threshold']}" if x["threshold"] is not None else "-"
        print(f"{x['measure']:<22}{fmt(x['value']):>8}{x['n']:>6}{thr:>10}"
              f"{fmt(x['halfwidth']):>8}  {x['status']}")
    print("abilities: " + ", ".join(f"{k}={v}" for k, v in res["abilities"].items()))
    for k, v in res["details"].items():
        print(f"{k}: {json.dumps(v)}")
    with open(os.path.join(a.run, "score.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
