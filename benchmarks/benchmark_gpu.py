"""CPU vs GPU benchmark for GeneWeaver (run on a machine with an NVIDIA GPU).

Parses the genome once (parsing is NOT timed), plants a few known targets so
the correctness check is meaningful, then times three things per genome size:
  - CPU search
  - GPU end-to-end (host->device copy + kernel + device->host copy)
  - GPU kernel only (data already on the GPU)
It also checks that CPU and GPU return identical hits for every chunk.

Usage (from the project root):
    python benchmarks/benchmark_gpu.py --sizes 10000000 50000000 100000000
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

from benchmarks.benchmark import GUIDE, ensure_fasta  # noqa: E402
from geneweaver.cpu_baseline import cpu_search  # noqa: E402
from geneweaver.gpu_kernel import align_kernel, gpu_search  # noqa: E402
from geneweaver.parser import encode, iter_chunks  # noqa: E402


def plant_targets(chunks, guide, per_chunk=5, seed=0):
    """Insert known targets (0-3 mismatches + TGG PAM) into the arrays, in memory."""
    rng = np.random.default_rng(seed)
    for _chrom, _start, c in chunks:
        for _ in range(per_chunk):
            p = int(rng.integers(0, len(c) - 23))
            t = guide.copy()
            k = int(rng.integers(0, 4))
            idx = rng.choice(20, k, replace=False)
            t[idx] = (t[idx] + 1) % 4
            c[p:p + 20] = t
            c[p + 20:p + 23] = [3, 2, 2]


def gpu_kernel_only(chunk, guide, threads=256):
    """Time just the kernel: data is uploaded first and not counted."""
    d_genome = cuda.to_device(chunk)
    d_guide = cuda.to_device(guide)
    d_out = cuda.device_array(chunk.shape[0], dtype=np.uint8)
    blocks = (chunk.shape[0] + threads - 1) // threads
    cuda.synchronize()
    t0 = time.perf_counter()
    align_kernel[blocks, threads](d_genome, d_guide, d_out)
    cuda.synchronize()
    return time.perf_counter() - t0


def bench(n_bases, max_mm, chunk_size):
    guide = encode(GUIDE)
    chunks = list(iter_chunks(ensure_fasta(n_bases), chunk_size))
    plant_targets(chunks, guide)

    cpu_s = gpu_s = ker_s = 0.0
    n_hits, same = 0, True
    for _chrom, _start, c in chunks:
        t = time.perf_counter()
        cpu_hits = cpu_search(c, guide, max_mm)
        cpu_s += time.perf_counter() - t

        t = time.perf_counter()
        gpu_hits = gpu_search(c, guide, max_mm)
        gpu_s += time.perf_counter() - t

        ker_s += gpu_kernel_only(c, guide)
        same &= (cpu_hits == gpu_hits)
        n_hits += len(cpu_hits)
    return cpu_s, gpu_s, ker_s, n_hits, same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+",
                    default=[10_000_000, 50_000_000, 100_000_000])
    ap.add_argument("--max-mm", type=int, default=3)
    ap.add_argument("--chunk-size", type=int, default=50_000_000)
    ap.add_argument("--out", default=os.path.join(ROOT, "benchmarks", "results_gpu.csv"))
    a = ap.parse_args()

    try:
        print("GPU:", cuda.get_current_device().name)
    except AttributeError:
        print("GPU: CUDA simulator (timings are not meaningful)")
    gpu_search(encode("ACGT" * 100), encode(GUIDE), a.max_mm)  # warm-up: JIT compile
    cuda.synchronize()

    rows = []
    for n in a.sizes:
        cpu_s, gpu_s, ker_s, hits, same = bench(n, a.max_mm, a.chunk_size)
        row = {"bases": n, "cpu_s": round(cpu_s, 3), "gpu_total_s": round(gpu_s, 3),
               "gpu_kernel_s": round(ker_s, 4),
               "speedup_total": round(cpu_s / gpu_s, 1),
               "speedup_kernel": round(cpu_s / ker_s, 1),
               "hits": hits, "results_match": same}
        rows.append(row)
        print(f"{n:>12,} bases | CPU {cpu_s:8.2f}s | GPU total {gpu_s:7.3f}s "
              f"({row['speedup_total']}x) | GPU kernel {ker_s:7.4f}s "
              f"({row['speedup_kernel']}x) | hits {hits} | match {same}")
        if not same:
            print("  WARNING: CPU and GPU results differ!")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()