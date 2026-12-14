"""Read GPU memory, utilisation, driver version and compute processes from nvidia-smi.

Memory is reported in GB meaning GiB (nvidia-smi MiB / 1024). NVSMI_FAKE=<file.json> returns that file (tests).
"""
import json
import os
import subprocess

GPU_Q = ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu,driver_version",
         "--format=csv,noheader,nounits"]
APP_Q = ["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name", "--format=csv,noheader,nounits"]


def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _gb(s):
    return round((_num(s) or 0.0) / 1024, 3)


def parse(gpu_csv, apps_csv):
    total, used, free, util, driver = [x.strip() for x in gpu_csv.strip().splitlines()[0].split(",")]
    procs = []
    for row in apps_csv.strip().splitlines():
        parts = [x.strip() for x in row.split(",", 2)]
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        procs.append({"pid": int(parts[0]), "used_gb": _gb(parts[1]), "name": parts[2] if len(parts) > 2 else ""})
    return {"total_gb": _gb(total), "used_gb": _gb(used), "free_gb": _gb(free), "util": _num(util),
            "driver": driver, "procs": procs}


def query():
    fake = os.environ.get("NVSMI_FAKE")
    if fake:
        with open(fake) as f:
            return json.load(f)

    def run(cmd):
        return subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60).stdout
    return parse(run(GPU_Q), run(APP_Q))


def driver_ok(driver, minimum):
    """Compare dotted versions numerically: driver_ok('580.178.04', '580.95.05') -> True."""
    if not driver:
        return False

    def key(v):
        return [int(p) if p.isdigit() else 0 for p in str(v).strip().split(".")]
    a, b = key(driver), key(minimum)
    n = max(len(a), len(b))
    return a + [0] * (n - len(a)) >= b + [0] * (n - len(b))


if __name__ == "__main__":
    print(json.dumps(query(), indent=1))
