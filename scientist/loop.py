"""The research loop: pick one task, run it, record it, commit; repeat until idle, stopped or stalled."""
import argparse
import datetime as dt
import json
import os
import random
import socket
import sys
import time
from pathlib import Path

from . import checks, metrics
from . import llm as llm_mod
from .llm import Model, wrap_data
from .memory import Store, now, write_json

EDITABLE = ("statement", "prediction", "measure", "threshold", "kill_rule", "probability")
VERDICTS = ("pass", "fail", "inconclusive")


def today():
    return dt.date.today()


def line_text(line):
    return f"{line.get('title', '')} {line.get('question', '')}"


def fmt_claim(c, quote=True):
    s = f"[{c['id']}] paper {c.get('paper')}: {c.get('claim', '')}"
    return s + (f' | quote: "{c.get("quote", "")}"' if quote else "")


def fmt_row(e):
    return (f"[{e.get('id')}] {e.get('verdict')}: {e.get('idea', '')} | measure: {e.get('measure', '')} | "
            f"lesson: {e.get('lesson', '')} | do not repeat unless: {e.get('do_not_repeat_unless', '')}")


def ok_claims(store):
    return [c for c in store.claims() if c.get("status", "ok") == "ok"]


# ---------------------------------------------------------------- tasks
def do_read(ctx, pid):
    store, model, cfg = ctx["store"], ctx["model"], ctx["cfg"]
    paper, text = store.paper(pid), store.paper_text(pid)
    size = cfg["chunk_chars"]
    chunks = [text[i:i + size] for i in range(0, len(text), size)][:cfg["max_chunks"]] or [""]
    accepted = 0
    for n, chunk in enumerate(chunks, 1):
        obj, _ = model.ask_json("extract", "reader", required=("claims",), paper_title=paper.get("title", ""),
                                chunk_no=n, chunk_total=len(chunks), max_claims=cfg["max_claims_per_chunk"],
                                data=wrap_data(chunk))
        for c in (obj.get("claims") or [])[:cfg["max_claims_per_chunk"]]:
            if not isinstance(c, dict):
                continue
            if checks.quote_ok(str(c.get("quote", "")), text):
                rec = store.add_claim({"paper": pid, "claim": str(c.get("claim", ""))[:1000],
                                       "quote": str(c.get("quote", "")), "location": str(c.get("location", "")),
                                       "confidence": c.get("confidence"), "role": "reader",
                                       "written_by": model.name})
                store.event("claim_accepted", paper=pid, claim=rec["id"])
                accepted += 1
            else:
                store.event("claim_rejected", paper=pid, reason="quote not found in text")
    store.set_paper(pid, status="read", read_time=now(), read_by=model.name)
    return accepted


def do_search(ctx, line_id):
    from . import sources  # online phase only
    store, model = ctx["store"], ctx["model"]
    agenda = store.agenda()
    line = next(l for l in agenda["lines"] if l["id"] == line_id)
    used = line.setdefault("used_queries", [])
    todo = [q for q in line.get("queries", []) if q not in used]
    if not todo:
        titles = "\n".join(p["title"] for p in store.papers() if p.get("line") == line_id)[:6000]
        obj, _ = model.ask_json("queries", "searcher", required=("queries",), line=wrap_data(line_text(line)),
                                titles=wrap_data(titles or "(none)"), used=wrap_data("\n".join(used) or "(none)"))
        todo = [str(q) for q in obj["queries"] if str(q) not in used][:3]
        line["queries"] = line.get("queries", []) + todo
        store.decide(f"search: new queries for {line_id}: {todo}")
    if not todo:
        return 0
    query = todo[0]
    results = sources.search(query, quarantine=store.root / "quarantine")
    used.append(query)
    store.save_agenda(agenda)
    added = 0
    held = {p["id"] for p in store.papers()}
    for r in results:
        pid = store.add_paper(r["source"], r["title"], r["text"], {"line": line_id, "url": r["url"],
                                                                   "year": r["year"], "source_id": r["id"],
                                                                   "query": query})
        added += pid not in held
        held.add(pid)
    store.event("search", line=line_id, query=query, results=len(results), added=added, errors=list(sources.ERRORS))
    return 0  # searching alone is not an accepted record


def choose_line(ctx, lines):
    hyps = ctx["store"].hypotheses()
    worked = lambda l: sum(1 for h in hyps if h.get("line") == l["id"])
    active = [l for l in lines if l.get("status") == "active"]
    if not active:
        return None
    if ctx["rng"].random() < ctx["cfg"]["explore_share"]:
        pool = [l for l in active if l.get("exploration")] or active
        return min(pool, key=lambda l: (worked(l), l.get("priority", 9)))
    return min(active, key=lambda l: (l.get("priority", 9), worked(l)))


def do_propose(ctx, line_id):
    store, model, cfg = ctx["store"], ctx["model"], ctx["cfg"]
    line = next(l for l in store.agenda()["lines"] if l["id"] == line_id)
    lt = line_text(line)
    claims = ok_claims(store)
    near = [c for _, c in checks.nearest(lt, claims, "claim", 8)]
    near_papers = {c["paper"] for c in near}
    others = [c for c in claims if c["paper"] not in near_papers]
    far = sorted(others, key=lambda c: max([checks.similarity(c["claim"], n["claim"]) for n in near] or [0]))[:6]
    shown = {c["id"]: c for c in near + far}
    rows = [e for _, e in checks.nearest(lt, store.experiments(), lambda e: f"{e.get('idea')} {e.get('measure')}", 8)]
    earlier = [h for h in store.hypotheses() if h.get("line") == line_id]
    two_papers = len({c["paper"] for c in shown.values()}) >= 2

    def check(obj):
        cited = [i for i in obj.get("connects") or [] if i in shown]
        if not cited:
            return "connects must cite claim ids from the lists shown"
        if two_papers and len({shown[i]["paper"] for i in cited}) < 2:
            return "connects must cite claims from at least two different papers"
        known = {h["id"] for h in store.hypotheses()}
        if any(p not in known for p in obj.get("parents") or []):
            return "parents must be hypothesis ids listed in the earlier hypotheses"
        return None

    phase_note = ("This is the protected phase: never copy identifiers, file names or long passages into the card; "
                  "describe groups and aggregate measures only." if ctx["protected"] else "")
    obj, _ = model.ask_json(
        "propose", "proposer", required=("statement", "measure", "probability", "connects"), check=check,
        line=wrap_data(f"{line_id}: {lt}"), phase_note=phase_note,
        claims=wrap_data("\n".join(fmt_claim(c) for c in near) or "(none)"),
        distant=wrap_data("\n".join(fmt_claim(c) for c in far) or "(none)"),
        ledger=wrap_data("\n".join(fmt_row(e) for e in rows) or "(none)"),
        earlier=wrap_data("\n".join(f"[{h['id']}] {h.get('status')}: {h.get('statement', '')}" for h in earlier)
                          or "(none)"))
    card = {k: obj.get(k) for k in ("statement", "mechanism", "prediction", "measure", "threshold", "kill_rule",
                                    "probability", "cost")}
    card.update(line=line_id, parents=list(obj.get("parents") or []),
                connects=[i for i in obj["connects"] if i in shown], critic=[], freeze_hash=None,
                written_by=model.name, result=None)
    ok, reason, nearest = checks.duplicate_gate(card, store.hypotheses(), store.experiments(), cfg["dup_threshold"])
    card["nearest"] = nearest
    if not ok:
        card = store.new_hypothesis({**card, "status": "rejected_duplicate", "reason": reason})
        store.event("duplicate_blocked", hypothesis=card["id"], line=line_id, reason=reason)
        return 0
    card = store.new_hypothesis(card)
    store.event("proposed", hypothesis=card["id"], line=line_id)
    return 0  # only a frozen card counts as accepted


def do_critique(ctx, hid):
    store, model, cfg = ctx["store"], ctx["model"], ctx["cfg"]
    card = store.hypothesis(hid)
    cited = [c for c in store.claims() if c["id"] in set(card.get("connects") or [])]
    rows = [e for _, e in checks.nearest(f"{card['statement']} {card['measure']}", store.experiments(),
                                         lambda e: f"{e.get('idea')} {e.get('measure')}", 8)]
    public = {k: card.get(k) for k in ("statement", "mechanism", "prediction", "measure", "threshold", "kill_rule",
                                       "probability", "cost", "parents", "connects")}
    obj, _ = model.ask_json("critique", "critic", required=("objections", "verdict"),
                            check=lambda o: None if o.get("verdict") in ("keep", "revise", "drop") else
                            "verdict must be keep, revise or drop",
                            card=wrap_data(json.dumps(public, indent=1, ensure_ascii=False)),
                            claims=wrap_data("\n".join(fmt_claim(c) for c in cited) or "(none)"),
                            ledger=wrap_data("\n".join(fmt_row(e) for e in rows) or "(none)"))
    card["critic"] = [str(o) for o in obj.get("objections") or []]
    card["critic_verdict"] = obj["verdict"]
    if obj["verdict"] == "drop":
        card["status"] = "dropped"
        store.save_hypothesis(card)
        store.event("dropped", hypothesis=hid)
        return 0
    if obj["verdict"] == "revise":
        for k, v in (obj.get("revised") or {}).items():
            if k in EDITABLE and v not in (None, ""):
                card[k] = v
    errs = checks.validate_card(card) + (checks.screen_protected(card) if ctx["protected"] else [])
    ok, reason, nearest = checks.duplicate_gate(card, store.hypotheses(), store.experiments(), cfg["dup_threshold"])
    card["nearest"] = nearest
    if not ok:
        errs.append(reason)
        store.event("duplicate_blocked", hypothesis=hid, reason=reason, stage="critique")
    if errs:
        card.update(status="invalid", errors=errs)
        store.save_hypothesis(card)
        store.event("invalid", hypothesis=hid, errors=errs)
        return 0
    card.update(status="frozen", freeze_hash=checks.freeze_hash(card), frozen_time=now())
    store.save_hypothesis(card)
    write_json(store.root / "queue" / f"{hid}.json", card)
    store.event("frozen", hypothesis=hid, line=card.get("line"))
    store.decide(f"froze {hid} ({card.get('line')}) hash {card['freeze_hash'][:12]}")
    return 1


def reject_inbox(store, path, reason):
    os.replace(path, store.root / "inbox" / "rejected" / path.name)
    store.event("result_rejected", file=path.name, reason=reason)
    return 0


def do_interpret(ctx, name):
    store, model = ctx["store"], ctx["model"]
    path = store.root / "inbox" / name
    try:
        res = json.loads(path.read_text())
    except ValueError:
        return reject_inbox(store, path, "not valid JSON")
    card = store.hypothesis(str(res.get("hypothesis_id")))
    if not card or card.get("freeze_hash") != res.get("freeze_hash"):
        return reject_inbox(store, path, "unknown hypothesis or freeze hash differs")
    if card.get("status") != "frozen":
        return reject_inbox(store, path, f"hypothesis status is {card.get('status')}")
    if res.get("verdict") not in VERDICTS:
        return reject_inbox(store, path, "verdict must be pass, fail or inconclusive")
    verdict = res["verdict"]
    shown = {k: card.get(k) for k in ("statement", "prediction", "measure", "threshold", "kill_rule", "probability")}
    result = {k: res.get(k) for k in ("verdict", "aggregates", "notes", "tier")}
    obj, _ = model.ask_json("interpret", "interpreter", required=("lesson", "do_not_repeat_unless"),
                            card=wrap_data(json.dumps(shown, indent=1, ensure_ascii=False)),
                            result=wrap_data(json.dumps(result, indent=1, ensure_ascii=False)))
    try:
        p_after = float(obj.get("probability_after"))
    except (TypeError, ValueError):
        p_after = None
    row = store.append_experiment({
        "hypothesis_id": card["id"], "freeze_hash": card["freeze_hash"], "origin": "loop", "tag": card.get("line"),
        "idea": card["statement"], "measure": card["measure"], "result": res.get("notes", ""),
        "aggregates": res.get("aggregates"), "verdict": verdict, "tier": res.get("tier"),
        "failure_class": str(obj.get("failure_class") or ("none" if verdict == "pass" else "unspecified")),
        "lesson": str(obj["lesson"]), "do_not_repeat_unless": str(obj["do_not_repeat_unless"]),
        "probability_before": card.get("probability"), "probability_after": p_after,
        "written_by": model.name, "time": now()})
    card.update(status=f"tested_{verdict}", result={"verdict": verdict, "experiment": row["id"],
                                                     "aggregates": res.get("aggregates")})
    store.save_hypothesis(card)
    os.replace(path, store.root / "inbox" / "done" / name)
    q = store.root / "queue" / f"{card['id']}.json"
    if q.exists():
        (store.root / "queue" / "done").mkdir(exist_ok=True)
        os.replace(q, store.root / "queue" / "done" / q.name)
    store.event("interpreted", hypothesis=card["id"], experiment=row["id"], verdict=verdict)
    return 1


def do_reflect(ctx):
    store, model, cfg = ctx["store"], ctx["model"], ctx["cfg"]
    agenda = store.agenda()
    day = today()
    obj, _ = model.ask_json("reflect", "reflector", required=("lines",), today=day.isoformat(), max_active=5,
                            metrics=wrap_data(json.dumps(metrics.compute(store), indent=1)),
                            agenda=wrap_data(json.dumps(agenda["lines"], indent=1, ensure_ascii=False)))
    by_id = {l["id"]: l for l in agenda["lines"]}
    review = (day + dt.timedelta(days=cfg["commit_days"])).isoformat()
    n_active = lambda: sum(1 for l in agenda["lines"] if l.get("status") == "active")
    for item in obj.get("lines") or []:
        if not isinstance(item, dict):
            continue
        status = item.get("status") if item.get("status") in ("active", "parked", "closed") else None
        line = by_id.get(item.get("id"))
        reason = str(item.get("reason", ""))[:300]
        if line is None:
            if not item.get("title") or not item.get("question"):
                continue
            nid = "L-%02d" % (max([int(i[2:]) for i in by_id if i[2:].isdigit()], default=0) + 1)
            want = status or "active"
            if want == "active" and n_active() >= 5:
                want = "parked"
            line = {"id": nid, "title": str(item["title"])[:200], "question": str(item["question"])[:600],
                    "queries": [str(q) for q in item.get("queries") or []][:3], "used_queries": [],
                    "status": want, "priority": int(item.get("priority") or 5),
                    "exploration": bool(item.get("exploration")), "review_after": review,
                    "created": day.isoformat(), "origin": "model", "notes": reason}
            agenda["lines"].append(line)
            by_id[nid] = line
            change = f"opened {nid} ({want}): {line['title']} - {reason}"
        else:
            parts = []
            if status and status != line.get("status"):
                if day.isoformat() < line.get("review_after", ""):
                    store.event("commitment_kept", line=line["id"], wanted=status)
                    store.decide(f"kept {line['id']} {line['status']}: review date {line['review_after']} "
                                 f"not reached (wanted {status}: {reason})")
                elif status == "active" and n_active() >= 5:
                    store.decide(f"kept {line['id']} {line['status']}: already five active lines")
                else:
                    parts.append(f"status {line['status']} -> {status}")
                    line.update(status=status, review_after=review)
            new_q = [str(q) for q in item.get("queries") or [] if str(q) not in line.get("queries", [])][:3]
            if new_q:
                line["queries"] = line.get("queries", []) + new_q
                parts.append(f"queries + {new_q}")
            if isinstance(item.get("priority"), int) and item["priority"] != line.get("priority"):
                parts.append(f"priority {line.get('priority')} -> {item['priority']}")
                line["priority"] = item["priority"]
            if not parts:
                continue
            change = f"{line['id']}: {'; '.join(parts)} - {reason}"
        store.decide("reflect: " + change)
        agenda.setdefault("history", []).append({"time": now(), "change": change, "by": model.name})
    store.save_agenda(agenda)
    for note in obj.get("playbook_notes") or []:
        store._append("playbook_proposals.jsonl", {"time": now(), "note": str(note)[:1000], "written_by": model.name})
    store.event("reflected")


# ---------------------------------------------------------------- scheduling
def choose_task(ctx):
    store, cfg = ctx["store"], ctx["cfg"]
    inbox = sorted(p.name for p in (store.root / "inbox").glob("*.json"))
    if inbox:
        return "interpret", inbox[0]
    proposed = sorted(h["id"] for h in store.hypotheses("proposed") if (store.root / "hypotheses" /
                                                                          f"{h['id']}.json").exists())
    if proposed:
        return "critique", proposed[0]
    new = sorted(p["id"] for p in store.papers("new"))
    if new:
        return "read", new[0]
    lines = [l for l in store.agenda()["lines"] if l.get("status") == "active"]
    if not ctx["protected"] and not ctx["offline"] and lines and len(new) < cfg["min_unread"]:
        line = min(lines, key=lambda l: (len(l.get("used_queries", [])), l.get("priority", 9)))
        return "search", line["id"]
    if len(store.hypotheses("frozen")) < cfg["max_queue"]:
        line = choose_line(ctx, lines)
        if line:
            return "propose", line["id"]
    return None


def mark_failed(ctx, kind, payload):
    store = ctx["store"]
    if kind == "read":
        store.set_paper(payload, status="failed")
    elif kind == "critique":
        card = store.hypothesis(payload)
        card.update(status="invalid", errors=["critique failed twice"])
        store.save_hypothesis(card)
    elif kind == "interpret":
        reject_inbox(store, store.root / "inbox" / payload, "interpretation failed twice")
    store.event("task_failed", task=kind, payload=payload)


HANDLERS = {"read": do_read, "search": do_search, "propose": do_propose, "critique": do_critique,
            "interpret": do_interpret}


def run(ctx, max_tasks=None):
    store, cfg = ctx["store"], ctx["cfg"]
    fail_path = store.root / "logs" / "failures.json"
    fails = json.loads(fail_path.read_text()) if fail_path.exists() else {}
    done = stall = 0
    while max_tasks is None or done < max_tasks:
        if (store.root / "STOP").exists():
            print("stopped")
            return 0
        task = choose_task(ctx)
        if task is None:
            if ctx.get("idle_sleep"):          # long-running mode: wait for new papers or results
                time.sleep(ctx["idle_sleep"])
                continue
            print("idle")
            return 0
        kind, payload = task
        th = checks.task_hash(kind, payload)
        try:
            accepted = HANDLERS[kind](ctx, payload)
        except Exception as e:
            accepted = 0
            fails[th] = fails.get(th, 0) + 1
            write_json(fail_path, fails)
            store.event("task_error", task=kind, payload=payload, error=f"{type(e).__name__}: {e}"[:300])
            if fails[th] >= 2:
                mark_failed(ctx, kind, payload)
        done += 1
        stall = 0 if accepted else stall + 1
        store.event("task", task=kind, payload=payload, accepted=accepted)
        if done % cfg["reflect_every"] == 0:
            try:
                do_reflect(ctx)
            except Exception as e:
                store.event("task_error", task="reflect", error=f"{type(e).__name__}: {e}"[:300])
        store.commit(f"{kind} {payload}")
        if stall >= cfg["stall_limit"]:
            (store.root / "STALLED").write_text(f"{now()} no accepted record in {stall} tasks\n")
            store.event("stalled", tasks=stall)
            store.commit("stalled")
            print("stalled")
            return 2
    return 0


def outbound_open():
    try:
        socket.create_connection(("1.1.1.1", 443), 2).close()
        return True
    except OSError:
        return False


def load_gate():
    """The duty-cycle gate for GPU sharing lives in gpu/gate.py (deployment side)."""
    from gpu.gate import DutyGate
    return DutyGate()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="scientist.loop")
    ap.add_argument("--phase", choices=("online", "protected"), required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--public")
    ap.add_argument("--config", default="config/loop.json")
    ap.add_argument("--model-config", default="config/model.json")
    ap.add_argument("--library", help="folder of .txt/.md papers to ingest (online phase)")
    ap.add_argument("--max-tasks", type=int)
    ap.add_argument("--pidfile")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--idle-sleep", type=float, default=0,
                    help="seconds to wait when nothing is to do (0 = exit with 'idle')")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text())
    protected = a.phase == "protected"
    if a.pidfile:
        Path(a.pidfile).write_text(str(os.getpid()))
    try:
        return run_phase(a, cfg, protected)
    finally:
        if a.pidfile:                          # the phase switch waits for this file to go
            Path(a.pidfile).unlink(missing_ok=True)


def run_phase(a, cfg, protected):
    if not a.no_probe:
        if protected and outbound_open():
            print("refusing to start: outbound network is reachable in the protected phase", file=sys.stderr)
            return 3
        if not protected:
            bad = [p for p in cfg.get("forbidden_paths", []) if os.path.exists(p) and os.access(p, os.R_OK)]
            if bad:
                print(f"refusing to start: forbidden paths are readable: {bad}", file=sys.stderr)
                return 3
    store = Store(a.store, parent=a.public if protected else None, prefix="P" if protected else "")
    store.init_git()
    llm_mod.DOMAIN = store.agenda().get("domain") or llm_mod.DOMAIN
    try:
        gate = load_gate() if a.gate else None
    except (ImportError, AttributeError) as e:
        print(f"refusing to start: --gate given but no gate is available ({type(e).__name__})", file=sys.stderr)
        return 4
    model = Model(a.model_config, log_dir=store.root / "logs", gate=gate)
    if protected:
        for p in sorted((store.root / "listening").glob("*")):
            if p.suffix in (".json", ".txt"):
                store.add_paper("listening_report", p.stem, p.read_text(), {"file": p.name})
    elif a.library:
        from . import sources
        sources.ingest_folder(store, a.library)
    rng = random.Random(cfg["seed"] + len(store.hypotheses()))
    ctx = {"store": store, "model": model, "cfg": cfg, "protected": protected, "offline": a.offline, "rng": rng,
           "idle_sleep": a.idle_sleep}
    store.event("start", phase=a.phase, model=model.name)
    code = run(ctx, a.max_tasks)
    store.commit("loop exit")
    return code


if __name__ == "__main__":
    sys.exit(main())
