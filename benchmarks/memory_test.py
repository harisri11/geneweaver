"""Memory-safety test: run a large genome through the GPU pipeline chunk by chunk.

Generates a big mock FASTA (fast, with numpy), plants one known target per chunk,
runs the full pipeline on the GPU, and logs GPU memory after every chunk. If memory
use stays flat, VRAM use is bounded by the chunk size, not the genome size.

Usage (from the project root, on a machine with an NVIDIA GPU):
    python benchmarks/memory_test.py --bases 500000000
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
from numba import cuda

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from geneweaver.pipeline import run_search  # noqa: E402

GUIDE = "GACGCATAAAGATGAGACGC"


def write_big_fasta(path, n_bases, block, seed=0):
    """Write a random FASTA, planting GUIDE+TGG once per block. Returns planted positions."""
    rng = np.random.default_rng(seed)
    letters = np.frombuffer(b"ACGT", dtype=np.uint8)
    target = np.frombuffer((GUIDE + "TGG").encode(), dtype=np.uint8)
    planted = []
    with open(path, "wb") as f:
        f.write(b">chr_mem memory test genome\n")
        for start in range(0, n_bases, block):
            size = min(block, n_bases - start)
            chars = letters[rng.integers(0, 4, size=size, dtype=np.uint8)]
            p = int(rng.integers(0, size - 23))
            chars[p:p + 23] = target
            planted.append(start + p)
            lines = chars.reshape(-1, 80)
            f.write(np.hstack([lines, np.full((lines.shape[0], 1), 10, np.uint8)]).tobytes())
    return planted


def gpu_used_mb():
    try:
        free, total = cuda.current_context().get_memory_info()
        return (total - free) / 2**20
    except Exception:
        return float("nan")  # e.g. CUDA simulator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bases", type=int, default=500_000_000)
    ap.add_argument("--chunk-size", type=int, default=50_000_000)
    ap.add_argument("--out", default=os.path.join(ROOT, "benchmarks", "memory_log.csv"))
    a = ap.parse_args()

    n = a.bases - a.bases % 80  # whole 80-base lines
    path = os.path.join(ROOT, "data", f"memtest_{n}.fasta")
    print(f"Generating {n:,} bases ({n / 1e6:.0f} MB) -> {path}")
    planted = write_big_fasta(path, n, a.chunk_size)

    baseline = gpu_used_mb()
    rows = []

    def on_progress(ev):
        try:
            cuda.current_context().deallocations.clear()  # release finished chunks' buffers
        except AttributeError:
            pass  # CUDA simulator has no deallocation queue
        used = gpu_used_mb()
        rows.append({"chunk": ev["done"], "of": ev["total"],
                     "elapsed_s": round(ev["elapsed"], 2), "gpu_used_mb": round(used, 1)})
        print(f"chunk {ev['done']:>3}/{ev['total']} | {ev['elapsed']:7.1f}s | GPU memory used {used:8.1f} MB")

    t0 = time.perf_counter()
    try:
        hits = run_search(path, GUIDE, 3, "gpu", a.chunk_size, on_progress)
    except Exception as e:  # e.g. CUDA_ERROR_OUT_OF_MEMORY
        print(f"FAILED: {type(e).__name__}: {e}")
        raise
    finally:
        os.remove(path)  # the big FASTA is never kept
    secs = time.perf_counter() - t0

    found = {h.pos for h in hits if h.mismatches == 0}
    missing = [p for p in planted if p not in found]
    used = [r["gpu_used_mb"] for r in rows if r["gpu_used_mb"] == r["gpu_used_mb"]]
    print("\n--- summary ---")
    print(f"bases: {n:,} | chunks: {len(rows)} | time: {secs:.1f}s ({n / secs / 1e6:.1f} Mbases/s)")
    if used:
        print(f"GPU memory: baseline {baseline:.0f} MB | peak {max(used):.0f} MB | "
              f"last chunk {used[-1]:.0f} MB")
    print(f"planted targets found: {len(planted) - len(missing)}/{len(planted)}")
    print("RESULT:", "PASS - no CUDA out-of-memory" if not missing else "FAIL - planted targets missing")

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["chunk", "of", "elapsed_s", "gpu_used_mb"])
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()