"""Shared helpers: configuration, state files, process checks and the state lock."""
import contextlib
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_config():
    path = os.environ.get("SCI_GPU_CONFIG") or str(ROOT / "config" / "gpu.json")
    with open(path) as f:
        cfg = json.load(f)
    if os.environ.get("SCI_STATE"):
        cfg["state_dir"] = os.environ["SCI_STATE"]
    return cfg


def state(cfg, name=""):
    d = Path(cfg["state_dir"])
    return d / name if name else d


def ensure_state(cfg):
    state(cfg).mkdir(parents=True, exist_ok=True)


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def append_line(path, text):
    with open(path, "a") as f:
        f.write(text.rstrip("\n") + "\n")


def open_private_log(path):
    """Append-only log readable by the engineer only (it may hold text from either phase)."""
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)


def pid_alive(pid):
    """True if the process exists and is not a zombie. PermissionError counts as alive."""
    pid = int(pid)
    try:
        if os.waitpid(pid, os.WNOHANG)[0] == pid:
            return False  # our own child, now reaped
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    try:
        out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)],
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return True
    return bool(out) and not out.startswith("Z")


@contextlib.contextmanager
def locked(cfg):
    ensure_state(cfg)
    with open(state(cfg, "lock"), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
