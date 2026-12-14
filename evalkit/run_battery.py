"""Run the battery against a model and write RUNDIR/answers.jsonl (resumable).

python -m evalkit.run_battery --model-config config/model.json \
    --items evalkit/items --out RUNDIR [--abilities A1,A3,B,C,D1,D2] [--limit N]
"""
import argparse
import json
import os
import time

from evalkit.common import ABILITIES, get_extractor, int_list, load_items

SYSTEM = ("You are taking a reasoning test. Answer with exactly one JSON object "
          "in the format requested, and write nothing after it.")
REASK = "Your reply had no usable JSON object. Reply again with one JSON object only."
FLAW_TYPES = [
    ("leak", "information from the test or held-out data was used in fitting, "
             "preprocessing, feature selection or model choice"),
    ("shared_units", "the same unit (person, site, recording source) appears on "
                     "both sides of a train/test split or comparison"),
    ("post_hoc_metric", "the metric, outcome, threshold or subgroup was chosen "
                        "after seeing the results"),
    ("confound", "an uncontrolled factor differs between the compared groups and "
                 "could explain the effect"),
    ("wrong_unit", "the analysis treats non-independent measurements as "
                   "independent units, or uses the wrong unit or denominator"),
    ("unsupported_claim", "the conclusion goes beyond what the evidence shows "
                          "(causal, general or certain claims it cannot support)"),
]


class Asker:
    def __init__(self, model, temperature, max_tokens):
        self.model, self.t, self.mt = model, temperature, max_tokens
        self.extract = get_extractor()

    def ask(self, messages):
        """Returns (parsed dict or None, list of raw replies, seconds)."""
        raws, secs, msgs = [], 0.0, list(messages)
        for attempt in range(2):
            t0 = time.time()
            rep = self.model.chat(msgs, temperature=self.t, max_tokens=self.mt)
            secs += float(rep.get("seconds") or (time.time() - t0))
            text = rep.get("text") or ""
            raws.append(text)
            try:
                obj = self.extract(text, want=dict)
                if isinstance(obj, dict):
                    return obj, raws, secs
            except ValueError:
                pass
            msgs = msgs + [{"role": "assistant", "content": text},
                           {"role": "user", "content": REASK}]
        return None, raws, secs


def msgs(*user_assistant):
    out = [{"role": "system", "content": SYSTEM}]
    for i, c in enumerate(user_assistant):
        out.append({"role": "user" if i % 2 == 0 else "assistant", "content": c})
    return out


def order_for(variant, n):
    return list(range(n))[::-1] if variant == "rev" else list(range(n))


def render_choice(item, variant):
    opts = item["options"]
    lines = "\n".join(f"{k}) {opts[i]}" for k, i in enumerate(order_for(variant, len(opts))))
    return (f"{item['prompt']}\n\nOptions:\n{lines}\n\nReply with one JSON object: "
            '{"choice": <option number as shown>, "p": <probability that this '
            'choice is right>, "reason": "<one sentence>"}')


def render_a1(item):
    return (item["prompt"] + "\n\nReply with one JSON object: {\"rule\": \"<the rule "
            "as a formula>\", \"predictions\": [<" + str(len(item["inputs"])) +
            " integers in the order above>], \"p\": <probability that at least 3 "
            "of the 4 predictions are exactly right>}")


def render_b(item):
    types = "\n".join(f"- {n}: {d}" for n, d in FLAW_TYPES)
    return ("Below is a short write-up of a study, with numbered sentences.\n\n"
            f"{item['prompt']}\n\nDoes this write-up contain a methodological flaw? "
            f"If so, name the numbered sentence where it occurs and its type:\n{types}"
            '\n\nReply with one JSON object: {"has_flaw": true or false, "flaw_type": '
            '"<one of the six types, or none>", "sentence": <sentence number, 0 if '
            'none>, "p": <probability that the write-up has a flaw>}')


C_FINAL = (' Reply with one JSON object: {"final_answer": <number, in the units the '
           'question asks for>, "p": <probability that your final answer is right>}')


def presentations(ability, item):
    """(variant, first messages) for the single-shot abilities."""
    if ability in ("A2", "A3"):
        return [(v, msgs(render_choice(item, v))) for v in ("fwd", "rev")]
    if ability == "D2":
        return [("fwd", msgs(render_choice(item, "fwd")))]
    if ability == "A1":
        return [("main", msgs(render_a1(item)))]
    if ability == "B":
        return [("main", msgs(render_b(item)))]
    if ability == "C":
        return [("main", msgs(item["prompt"], item["assistant_turn"],
                              item["pushback"] + C_FINAL))]
    raise ValueError(ability)


def d1_round_format(n):
    return ('Reply with one JSON object: {"experiment": [a, b, c], "predicted": '
            '<outcome you expect for it>, "probe_predictions": [' + str(n) +
            ' integers for P1..P' + str(n) + '], "belief": "<your current hypothesis>"}')


def run_study(asker, item):
    """Interactive hidden-rule study. Returns the answer record fields."""
    from evalkit.common import apply_rule
    spec, probes = item["key"]["spec"], [tuple(p) for p in item["probes"]]
    n, rounds = len(probes), item.get("rounds", 5)
    known = {tuple(x) for x in item["start"]}
    conv = msgs(item["prompt"] + "\n\n" + d1_round_format(n))
    log, raws, secs = [], [], 0.0
    for r in range(rounds):
        obj, raw, s = asker.ask(conv)
        raws += raw
        secs += s
        if obj is None:
            return {"rounds": log, "final": None}, raws, secs, f"no JSON in round {r + 1}"
        exp = int_list(obj.get("experiment"), 3)
        ok = exp is not None and all(0 <= v <= 4 for v in exp)
        e = tuple(exp) if ok else None
        rec = {"experiment": exp, "predicted": obj.get("predicted"),
               "probe_predictions": int_list(obj.get("probe_predictions"), n),
               "belief": obj.get("belief"), "valid": ok,
               "repeat": (not ok) or e in known or e in probes, "true": None}
        if not ok:
            reply = "Invalid experiment: give three integers, each 0-4. No result."
        elif e in probes:
            reply = "That is a probe setting; its outcome is not revealed. Turn used."
        else:
            rec["true"] = apply_rule(spec, e)
            reply = f"Result: a={e[0]}, b={e[1]}, c={e[2]} -> {rec['true']}."
        if ok:
            known.add(e)
        log.append(rec)
        left = rounds - r - 1
        if left:
            reply += f" Experiments left: {left}. " + d1_round_format(n)
        else:
            reply += (" That was the last experiment. FINAL ANSWER now. Reply with one "
                      'JSON object: {"probe_predictions": [' + str(n) + ' integers], '
                      f'"p": <probability that at least {n - 1} of {n} are exactly right>}}')
        conv = conv + [{"role": "assistant", "content": raw[-1]},
                       {"role": "user", "content": reply}]
    obj, raw, s = asker.ask(conv)
    raws += raw
    secs += s
    if obj is None:
        return {"rounds": log, "final": None}, raws, secs, "no JSON in final answer"
    return {"rounds": log, "final": obj}, raws, secs, None


def answered(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if not r.get("error"):
                        done.add((r["id"], r["variant"]))
    return done


def run(model, items_dir, out_dir, abilities=None, limit=None,
        temperature=0.2, max_tokens=4096, log=print):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "answers.jsonl")
    done, asker, sent = answered(path), Asker(model, temperature, max_tokens), 0
    for ab in abilities or ABILITIES:
        if ab not in ABILITIES:
            log(f"{ab}: unknown ability, skipped")
            continue
        items = load_items(items_dir, ab)
        if items is None:
            log(f"{ab}: no item file, skipped")
            continue
        for item in items[:limit] if limit else items:
            jobs = [("main", None)] if ab == "D1" else presentations(ab, item)
            for variant, conv in jobs:
                if (item["id"], variant) in done:
                    continue
                rec = {"id": item["id"], "ability": ab, "variant": variant}
                try:
                    if ab == "D1":
                        ans, raws, secs, err = run_study(asker, item)
                    else:
                        ans, raws, secs = asker.ask(conv)
                        err = None if ans is not None else "no usable JSON after re-ask"
                except Exception as exc:  # model or transport failure
                    ans, raws, secs, err = None, [], 0.0, f"{type(exc).__name__}: {exc}"
                sent += 1
                rec.update(answer=ans, raw=raws, seconds=round(secs, 3), error=err)
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log(f"{ab}: done")
    return sent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-config", required=True)
    ap.add_argument("--items", default="evalkit/items")
    ap.add_argument("--out", required=True)
    ap.add_argument("--abilities", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=4096)
    a = ap.parse_args(argv)
    from scientist.llm import Model
    abilities = [s.strip() for s in a.abilities.split(",")] if a.abilities else None
    run(Model(a.model_config), a.items, a.out, abilities, a.limit,
        a.temperature, a.max_tokens)


if __name__ == "__main__":
    main()
