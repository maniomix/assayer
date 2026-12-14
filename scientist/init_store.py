"""Create a store: folder layout, git, seeded ledger, playbook and starter agenda."""
import argparse
import datetime as dt
import json
from pathlib import Path

from .memory import Store, read_jsonl, write_json

PLAYBOOK = """# Playbook (version 1, set by the engineer)

1. Every claim carries a word-for-word quote from its source; a claim whose quote is not found is not stored.
2. Never repeat a failed idea unless its do-not-repeat-unless condition is met, and say how it is met.
3. Verdicts come only from the engineer's registered rule applied to aggregate results, never from the model.
4. Every hypothesis states a threshold above the noise floor and a kill rule that can actually fail.
5. Proposed changes to this playbook go to playbook_proposals.jsonl; the owner decides.
"""

SEED_KEYS = ("id", "origin", "tag", "date", "idea", "measure", "result", "verdict", "failure_class", "lesson",
             "do_not_repeat_unless")


EXAMPLE_AGENDA = Path(__file__).resolve().parent.parent / "examples" / "agenda.example.json"


def starter_agenda(template, day, commit_days=14):
    """Build agenda.json from a template file: {"domain": one sentence, "lines": [{title, question, queries, exploration}]}."""
    spec = json.loads(Path(template).read_text())
    review = (day + dt.timedelta(days=commit_days)).isoformat()
    lines = [{"id": f"L-0{i}", "title": l["title"], "question": l["question"], "queries": list(l.get("queries", [])),
              "used_queries": [], "status": "active", "priority": i, "exploration": bool(l.get("exploration")),
              "review_after": review, "created": day.isoformat(), "origin": "engineer", "notes": ""}
             for i, l in enumerate(spec["lines"], 1)]
    return {"domain": spec.get("domain", ""), "lines": lines, "history": []}


def create(root, seed_ledger=None, prefix="", agenda=None):
    store = Store(root, prefix=prefix)
    for name in ("claims.jsonl", "experiments.jsonl", "events.jsonl", "playbook_proposals.jsonl", "decisions.log"):
        (store.root / name).touch()
    (store.root / "papers" / ".keep").touch()
    if not (store.root / "playbook.md").exists():
        (store.root / "playbook.md").write_text(PLAYBOOK)
    if not (store.root / "agenda.json").exists():
        write_json(store.root / "agenda.json", starter_agenda(agenda or EXAMPLE_AGENDA, dt.date.today()))
    if seed_ledger and not read_jsonl(store.root / "experiments.jsonl"):
        for row in read_jsonl(seed_ledger):
            rec = {k: row.get(k) for k in SEED_KEYS}
            rec["origin"] = rec["origin"] or "project_history"
            rec["written_by"] = "engineer"
            store.append_experiment(rec)
    store.init_git()
    store.commit("initialise store")
    return store


def main(argv=None):
    ap = argparse.ArgumentParser(prog="scientist.init_store")
    ap.add_argument("--store", required=True)
    ap.add_argument("--seed-ledger")
    ap.add_argument("--prefix", default="", choices=("", "P"))
    ap.add_argument("--agenda", help="agenda template (default: examples/agenda.example.json)")
    a = ap.parse_args(argv)
    s = create(a.store, a.seed_ledger, a.prefix, a.agenda)
    print(json.dumps({"store": str(Path(a.store)), "ledger_rows": len(s.experiments()),
                      "lines": len(s.agenda()["lines"])}))


if __name__ == "__main__":
    main()
