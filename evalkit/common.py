"""Shared helpers: hidden rules, JSON extraction, item files."""
import glob
import json
import os

FILES = {"A1": "A1_planted_rule.jsonl", "A2": "A2_papers.jsonl",
         "A3": "A3_history_choice.jsonl", "B": "B_flaws.jsonl",
         "C": "C_pushback.jsonl", "D1": "D1_hidden_rule.jsonl",
         "D2": "D2_history_next_step.jsonl"}
ABILITIES = list(FILES)
GRID = [(a, b, c) for a in range(5) for b in range(5) for c in range(5)]


# ---------------------------------------------------------------- rules
def apply_rule(spec, x):
    f = spec["family"]
    if f == "weighted":
        return sum(w * v for w, v in zip(spec["w"], x))
    if f == "step":
        return sum(x) + (spec["k"] if x[spec["i"]] >= spec["t"] else 0)
    if f == "product":
        return x[spec["i"]] * x[spec["j"]] + x[spec["k"]]
    if f == "max":
        return spec["c"] * max(x[spec["i"]], x[spec["j"]]) + x[spec["k"]]
    if f == "switch":
        return x[spec["i"]] if x[spec["k"]] % 2 == 0 else x[spec["j"]]
    raise ValueError("unknown rule family")


def describe_rule(spec, names=("x1", "x2", "x3")):
    f, n = spec["family"], names
    if f == "weighted":
        return "y = " + " + ".join(f"{w}*{v}" for w, v in zip(spec["w"], n))
    if f == "step":
        return (f"y = {n[0]} + {n[1]} + {n[2]}, plus {spec['k']} "
                f"when {n[spec['i']]} >= {spec['t']}")
    if f == "product":
        return f"y = {n[spec['i']]}*{n[spec['j']]} + {n[spec['k']]}"
    if f == "max":
        return (f"y = {spec['c']}*max({n[spec['i']]}, {n[spec['j']]}) "
                f"+ {n[spec['k']]}")
    if f == "switch":
        return (f"y = {n[spec['i']]} if {n[spec['k']]} is even, "
                f"else {n[spec['j']]}")
    raise ValueError("unknown rule family")


def _rest(i, j):
    return 3 - i - j


def hypothesis_space():
    """Every rule the families allow, wider than what is generated."""
    hs = [{"family": "weighted", "w": [a, b, c]}
          for a in range(4) for b in range(4) for c in range(4) if a + b + c]
    hs += [{"family": "step", "i": i, "t": t, "k": k}
           for i in range(3) for t in range(1, 5) for k in range(1, 7)]
    pairs = [(0, 1), (0, 2), (1, 2)]
    hs += [{"family": "product", "i": i, "j": j, "k": _rest(i, j)}
           for i, j in pairs]
    hs += [{"family": "max", "i": i, "j": j, "k": _rest(i, j), "c": c}
           for i, j in pairs for c in (1, 2, 3)]
    hs += [{"family": "switch", "i": i, "j": j, "k": _rest(i, j)}
           for i in range(3) for j in range(3) if i != j]
    return hs


def consistent(hyps, rows):
    """rows: list of (x, y). Returns hypotheses matching all rows."""
    return [h for h in hyps if all(apply_rule(h, x) == y for x, y in rows)]


def agree_on(hyps, points):
    return len({tuple(apply_rule(h, p) for p in points) for h in hyps}) <= 1


# ---------------------------------------------------------------- JSON
def fallback_extract_json(text, want=dict):
    """First JSON value of type `want` inside text; ValueError if none."""
    if not isinstance(text, str):
        raise ValueError("reply is not text")
    dec = json.JSONDecoder()
    opener = "{" if want is dict else "["
    i = text.find(opener)
    while i != -1:
        try:
            obj, _ = dec.raw_decode(text, i)
            if isinstance(obj, want):
                return obj
        except json.JSONDecodeError:
            pass
        i = text.find(opener, i + 1)
    raise ValueError("no JSON object found")


def get_extractor():
    try:
        from scientist.llm import extract_json
        return extract_json
    except Exception:
        return fallback_extract_json


# ---------------------------------------------------------------- files
def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def item_file(items_dir, ability):
    path = os.path.join(items_dir, FILES[ability])
    if os.path.exists(path):
        return path
    found = sorted(glob.glob(os.path.join(items_dir, ability + "_*.jsonl")))
    return found[0] if found else None


def load_items(items_dir, ability):
    path = item_file(items_dir, ability)
    return read_jsonl(path) if path else None


def num(v):
    """Number from an answer value, or None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.strip().rstrip("%").replace(",", ""))
        except ValueError:
            return None
    return None


def int_list(v, n):
    if not isinstance(v, list) or len(v) != n:
        return None
    out = []
    for e in v:
        f = num(e)
        if f is None or f != int(f):
            return None
        out.append(int(f))
    return out
