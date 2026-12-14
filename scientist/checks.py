"""Checks done in code: quote check, similarity, duplicate gate, card form, protected-phase screen, hashes."""
import hashlib
import json
import math
import re
from collections import Counter

STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being this that
these those it its into than then there their they we our you your he she his her not no nor so such can could
may might will would should do does did done have has had which who whom whose what when where why how all any
each more most other some only also very same both between about over under after before while during per via""".split())
QUOTES = {"‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
          "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"'}
DASHES = "‐‑‒–—―−"
FREE_TEXT = ("statement", "mechanism", "prediction", "measure", "threshold", "kill_rule", "cost")
REQUIRED = ("statement", "mechanism", "prediction", "measure", "threshold", "kill_rule", "probability", "cost")
METRIC_WORDS = re.compile(r"\b(r2|r\^2|r-squared|variance|correlat\w*|auc|accuracy|error|rmse|mae|mean|median|"
                          r"difference|ratio|rate|proportion|share|slope|coefficient|beta|score|count|"
                          r"duration|ms|seconds|percent|odds|likelihood|brier|delta|gain|regression|deviation)\b")


def norm(text):
    t = (text or "").replace("­", "")
    t = re.sub(r"(\w)-[ \t]*\r?\n\s*(\w)", r"\1\2", t)  # hyphenation across a line break
    for a, b in QUOTES.items():
        t = t.replace(a, b)
    for d in DASHES:
        t = t.replace(d, "-")
    return re.sub(r"\s+", " ", t.lower()).strip()


def quote_ok(quote, source_text, min_chars=25):
    q = norm(quote).strip(" \"'.,;:…")
    if q.endswith("..."):
        q = q[:-3].strip()
    return len(q) >= min_chars and q in norm(source_text)


def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", norm(text)) if w not in STOP and len(w) > 1]


def similarity(a, b):
    ca, cb = Counter(tokens(a)), Counter(tokens(b))
    dot = sum(v * cb[k] for k, v in ca.items())
    den = math.sqrt(sum(v * v for v in ca.values())) * math.sqrt(sum(v * v for v in cb.values()))
    return dot / den if den else 0.0


def nearest(text, records, key, k=8):
    get = key if callable(key) else (lambda r: str(r.get(key, "")))
    scored = sorted(((similarity(text, get(r)), r) for r in records), key=lambda x: -x[0])
    return scored[:k]


def duplicate_gate(card, hypotheses, experiments, threshold=0.6):
    text = f"{card.get('statement', '')} {card.get('measure', '')}"
    parents = set(card.get("parents") or [])
    found = []
    for h in hypotheses:
        if h.get("id") == card.get("id") or h.get("status") in ("rejected_duplicate", "invalid"):
            continue
        st = h.get("status", "")
        outcome = "fail" if st == "tested_fail" else "pass" if st == "tested_pass" else \
            "inconclusive" if st == "tested_inconclusive" else "open"
        found.append((similarity(text, f"{h.get('statement', '')} {h.get('measure', '')}"), h.get("id"), outcome))
    for e in experiments:
        found.append((similarity(text, f"{e.get('idea', '')} {e.get('measure', '')}"), e.get("id"),
                      e.get("verdict", "")))
    found.sort(key=lambda x: -x[0])
    near = [{"id": i, "sim": round(s, 3)} for s, i, _ in found[:5]]
    for sim, rid, outcome in found:
        if sim < threshold:
            break
        if outcome == "fail":
            return False, f"repeats failed {rid} (similarity {sim:.2f})", near
        if outcome in ("pass", "inconclusive") and rid in parents:
            continue
        if outcome in ("pass", "inconclusive"):
            return False, f"close to tested {rid} (similarity {sim:.2f}) without naming it as a parent", near
        return False, f"duplicate of {rid} (similarity {sim:.2f})", near
    return True, "", near


def validate_card(card):
    errs = [f"missing {k}" for k in REQUIRED if card.get(k) in (None, "", [], {})]
    try:
        if not 0 < float(card.get("probability")) < 1:
            errs.append("probability must be strictly between 0 and 1")
    except (TypeError, ValueError):
        errs.append("probability is not a number")
    if len(str(card.get("statement") or "")) > 600:
        errs.append("statement longer than 600 characters")
    if not card.get("connects"):
        errs.append("connects must cite at least one claim")
    if card.get("measure") and not METRIC_WORDS.search(norm(str(card["measure"]))):
        errs.append("measure does not name a computable quantity")
    return errs


def screen_protected(card):
    errs = []
    texts = [(k, str(card.get(k) or "")) for k in FREE_TEXT]
    texts += [(f"critic[{i}]", str(o)) for i, o in enumerate(card.get("critic") or [])]
    for k, t in texts:
        if len(t) > 400:
            errs.append(f"{k}: longer than 400 characters")
        if re.search(r"\d{5,}", t):
            errs.append(f"{k}: digit run of five or more")
        if re.search(r"(?:^|[\s(\"'])(?:~?/|\.{1,2}/|[A-Za-z]:\\)[\w.-]+|\b[\w-]+\.(?:wav|flac|mp3|csv|json|jsonl|"
                     r"txt|parquet|npy|pkl|py|md)\b", t):
            errs.append(f"{k}: looks like a file path")
        for q in re.findall(r"[\"“]([^\"”]+)[\"”]", t):
            if len(q.split()) > 6:
                errs.append(f"{k}: quoted passage longer than six words")
        if re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", t):
            errs.append(f"{k}: e-mail-like string")
    return errs


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def freeze_hash(card):
    keys = ("statement", "prediction", "measure", "threshold", "kill_rule", "probability")
    return hashlib.sha256(_canon({k: card.get(k) for k in keys}).encode()).hexdigest()


def task_hash(kind, payload):
    return hashlib.sha256(f"{kind}:{_canon(payload)}".encode()).hexdigest()
