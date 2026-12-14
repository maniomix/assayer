"""Overwrite free GPU memory between phases, or probe whether fresh memory arrives cleared.

python -m gpu.scrub [--keep-gb K] [--dry-run]     (K defaults to floor + headroom of running jobs)
python -m gpu.scrub --probe [GB]
Prints only gigabytes, seconds and byte counts.
"""
import argparse
import sys
import time

GIB = 1 << 30


def plan(free_gb, keep_gb, chunk_gb=4):
    total = max(0.0, float(free_gb) - float(keep_gb))
    full = int(total // chunk_gb)
    rest = round(total - full * chunk_gb, 3)
    return [float(chunk_gb)] * full + ([rest] if rest >= 0.01 else [])


def scrub(keep_gb, chunk_gb=4):
    import torch
    t0 = time.time()
    free_gb = torch.cuda.mem_get_info()[0] / GIB
    held, done = [], 0.0
    for c in plan(free_gb, keep_gb, chunk_gb):
        try:
            held.append(torch.zeros(int(c * GIB), dtype=torch.uint8, device="cuda"))
        except torch.cuda.OutOfMemoryError:
            break
        done += c
    torch.cuda.synchronize()
    del held
    torch.cuda.empty_cache()
    secs = round(time.time() - t0, 1)
    print(f"scrub: overwritten_gb={round(done, 1)} seconds={secs}")
    return done, secs


def probe(gb=8):
    import torch
    t = torch.empty(int(gb * GIB), dtype=torch.uint8, device="cuda")
    nonzero = int(torch.count_nonzero(t).item())
    print(f"probe: bytes={t.numel()} nonzero_bytes={nonzero}")
    return nonzero


def default_keep(cfg):
    from gpu import launch, nvsmi
    return cfg["floor_gb"] + launch.headroom(launch.live_jobs(cfg), nvsmi.query())


def main(argv=None):
    from gpu.common import load_config
    ap = argparse.ArgumentParser(prog="gpu.scrub")
    ap.add_argument("--keep-gb", type=float)
    ap.add_argument("--chunk-gb", type=float, default=4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--probe", type=float, nargs="?", const=8)
    a = ap.parse_args(argv)
    if a.probe is not None:
        probe(a.probe)
        return 0
    cfg = load_config()
    keep = default_keep(cfg) if a.keep_gb is None else a.keep_gb
    if a.dry_run:
        from gpu import nvsmi
        p = plan(nvsmi.query()["free_gb"], keep, a.chunk_gb)
        print(f"scrub plan: chunks={len(p)} gb={round(sum(p), 1)} keep_gb={round(keep, 1)} overwritten_gb=0")
        return 0
    scrub(keep, a.chunk_gb)
    return 0


if __name__ == "__main__":
    sys.exit(main())
