"""Measures of the loop's work, computed from the store. Volume is logged, quality measures matter."""
import argparse
import json
from collections import Counter

from .memory import Store


def lineage_depth(hyps):
    by_id = {h["id"]: h for h in hyps}
    memo = {}

    def depth(hid, seen):
        if hid in memo:
            return memo[hid]
        if hid not in by_id or hid in seen:
            return 0
        d = 1 + max([depth(p, seen | {hid}) for p in by_id[hid].get("parents") or []], default=0)
        memo[hid] = d
        return d

    return max([depth(h, frozenset()) for h in by_id], default=0)


def compute(store):
    events = Counter(e.get("kind") for e in store.events())
    acc, rej = events["claim_accepted"], events["claim_rejected"]
    hyps = store.hypotheses()
    paper_of = {c["id"]: c.get("paper") for c in store.claims()}
    cards = [h for h in hyps if h.get("status") not in ("rejected_duplicate",)]
    spanning = [h for h in cards if len({paper_of.get(i) for i in h.get("connects") or []} - {None}) >= 2]
    rows = [e for e in store.experiments() if e.get("origin") == "loop"]
    decided = [e for e in rows if e.get("verdict") in ("pass", "fail")]
    briers = [(float(e["probability_before"]) - (e["verdict"] == "pass")) ** 2 for e in decided
              if isinstance(e.get("probability_before"), (int, float))]
    lines = {}
    for l in store.agenda().get("lines", []):
        lines[l["id"]] = {"status": l.get("status"),
                          "papers": sum(1 for p in store.papers() if p.get("line") == l["id"]),
                          "hypotheses": sum(1 for h in hyps if h.get("line") == l["id"]),
                          "tested": sum(1 for e in rows if e.get("tag") == l["id"])}
    return {
        "papers_total": len(store.papers()),
        "papers_read": len(store.papers("read")),
        "claims_accepted": acc,
        "claims_rejected": rej,
        "quote_pass_rate": round(acc / (acc + rej), 3) if acc + rej else None,
        "hypotheses_by_status": dict(Counter(h.get("status") for h in hyps)),
        "duplicates_blocked": events["duplicate_blocked"],
        "tested": len(rows),
        "passed": sum(1 for e in rows if e.get("verdict") == "pass"),
        "pass_rate": round(sum(e["verdict"] == "pass" for e in decided) / len(decided), 3) if decided else None,
        "brier": round(sum(briers) / len(briers), 4) if briers else None,
        "cross_paper_share": round(len(spanning) / len(cards), 3) if cards else None,
        "lineage_depth": lineage_depth(hyps),
        "tasks": events["task"],
        "task_errors": events["task_error"],
        "lines": lines,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(prog="scientist.metrics")
    ap.add_argument("--store", required=True)
    ap.add_argument("--public")
    a = ap.parse_args(argv)
    print(json.dumps(compute(Store(a.store, parent=a.public)), indent=1))


if __name__ == "__main__":
    main()
