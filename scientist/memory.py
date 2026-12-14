"""Plain-file memory: papers, claims, hypotheses, ledger, agenda, events. Optional read-only parent store."""
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

DIRS = ["papers", "hypotheses", "quarantine", "inbox", "inbox/done", "inbox/rejected", "queue", "logs"]
AUTHOR = ["-c", "user.name=research-loop", "-c", "user.email=loop@localhost", "-c", "commit.gpgsign=false"]


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def write_json(path, obj):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def read_jsonl(path):
    if not Path(path).exists():
        return []
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


class Store:
    def __init__(self, root, parent=None, prefix=""):
        self.root = Path(root)
        self.parent = Path(parent) if parent else None
        self.prefix = prefix
        for d in DIRS:
            (self.root / d).mkdir(parents=True, exist_ok=True)

    # ---- low-level helpers
    def _roots(self):  # read order: parent first, own records override
        return ([self.parent] if self.parent else []) + [self.root]

    def _append(self, name, obj, id_fmt=None):
        """Append one JSON line under an exclusive lock; assign a new id inside the lock if id_fmt is given."""
        with open(self.root / name, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            if id_fmt and not obj.get("id"):
                f.seek(0)
                obj["id"] = self._next_id([json.loads(l).get("id", "") for l in f if l.strip()], id_fmt)
            f.seek(0, 2)
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            fcntl.flock(f, fcntl.LOCK_UN)
        return obj

    def _next_id(self, ids, fmt):
        head = fmt.split("{")[0]
        pat = re.compile("^" + re.escape(self.prefix + head) + r"(\d+)$")
        nums = [int(m.group(1)) for m in (pat.match(i or "") for i in ids) if m]
        return self.prefix + fmt.format(max(nums, default=0) + 1)

    def _merged_jsonl(self, name):
        return [r for root in self._roots() for r in read_jsonl(root / name)]

    # ---- papers
    def add_paper(self, source, title, text, meta=None):
        sha = hashlib.sha256(text.encode()).hexdigest()
        pid = "P-" + sha[:12]
        if self.paper(pid):
            return pid
        meta = dict(meta or {})
        rec = {"id": pid, "source": source, "title": title, "sha256": sha, "status": "new", "time": now(),
               "line": meta.pop("line", None), "meta": meta}
        (self.root / "papers" / f"{pid}.txt").write_text(text)
        write_json(self.root / "papers" / f"{pid}.json", rec)
        return pid

    def paper(self, pid):
        for root in reversed(self._roots()):
            p = root / "papers" / f"{pid}.json"
            if p.exists():
                return json.loads(p.read_text())
        return None

    def paper_text(self, pid):
        for root in reversed(self._roots()):
            p = root / "papers" / f"{pid}.txt"
            if p.exists():
                return p.read_text()
        return ""

    def papers(self, status=None):
        recs = {}
        for root in self._roots():
            for p in sorted((root / "papers").glob("*.json")):
                rec = json.loads(p.read_text())
                recs[rec["id"]] = rec
        return [r for r in recs.values() if status is None or r.get("status") == status]

    def set_paper(self, pid, **fields):
        rec = self.paper(pid)
        rec.update(fields)
        own_txt = self.root / "papers" / f"{pid}.txt"
        if not own_txt.exists():
            own_txt.write_text(self.paper_text(pid))
        write_json(self.root / "papers" / f"{pid}.json", rec)
        return rec

    # ---- claims
    def add_claim(self, claim):
        rec = {"status": "ok", "superseded_by": None, "time": now(), **claim}
        return self._append("claims.jsonl", rec, "C-{:06d}")

    def claims(self):
        return self._merged_jsonl("claims.jsonl")

    # ---- hypotheses
    def new_hypothesis(self, card):
        card = {"status": "proposed", "time": now(), **card}
        own = [p.stem for p in (self.root / "hypotheses").glob("*.json")]
        card["id"] = self._next_id(own, "H-{:04d}")
        self.save_hypothesis(card)
        return card

    def save_hypothesis(self, card):
        write_json(self.root / "hypotheses" / f"{card['id']}.json", card)

    def hypothesis(self, hid):
        for root in reversed(self._roots()):
            p = root / "hypotheses" / f"{hid}.json"
            if p.exists():
                return json.loads(p.read_text())
        return None

    def hypotheses(self, status=None):
        recs = {}
        for root in self._roots():
            for p in sorted((root / "hypotheses").glob("*.json")):
                rec = json.loads(p.read_text())
                recs[rec["id"]] = rec
        return [r for r in recs.values() if status is None or r.get("status") == status]

    # ---- ledger
    def append_experiment(self, row):
        return self._append("experiments.jsonl", {"date": time.strftime("%Y-%m-%d"), **row}, "E-{:04d}")

    def experiments(self):
        return self._merged_jsonl("experiments.jsonl")

    # ---- agenda, events, decisions
    def agenda(self):
        for root in reversed(self._roots()):
            p = root / "agenda.json"
            if p.exists():
                return json.loads(p.read_text())
        return {"lines": [], "history": []}

    def save_agenda(self, obj):
        write_json(self.root / "agenda.json", obj)

    def event(self, kind, **fields):
        return self._append("events.jsonl", {"time": now(), "kind": kind, **fields})

    def events(self):
        return read_jsonl(self.root / "events.jsonl")

    def decide(self, text):
        with open(self.root / "decisions.log", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(f"{now()} {text}\n")

    # ---- git
    def _git(self, *args):
        return subprocess.run(["git", *AUTHOR, *args], cwd=self.root, capture_output=True, text=True)

    def init_git(self):
        if shutil.which("git") and not (self.root / ".git").exists():
            self._git("init", "-q")

    def commit(self, message):
        if not shutil.which("git") or not (self.root / ".git").exists():
            return False
        self._git("add", "-A")
        return self._git("commit", "-q", "--no-verify", "-m", message).returncode == 0
