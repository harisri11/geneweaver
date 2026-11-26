# GPU benchmark results (Tesla T4, Google Colab, 22 Nov 2026)

Pure Python CPU search vs the Numba CUDA kernel. Guide GACGCATAAAGATGAGACGC,
up to 3 mismatches, NGG PAM, random mock genome with known targets planted.
FASTA parsing is not timed.

| Bases | CPU | GPU end-to-end | Speedup | GPU kernel only | Speedup |
|---|---|---|---|---|---|
| 10M | 3.52 s | 0.016 s | 225x | 0.0035 s | 1,007x |
| 50M | 17.64 s | 0.077 s | 230x | 0.0164 s | 1,073x |
| 100M | 36.31 s | 0.157 s | 231x | 0.0328 s | 1,108x |

## Notes

- End-to-end includes host-to-device copy, kernel, device-to-host copy and hit
  extraction. Kernel-only excludes the copies, so it is not the user-facing speedup.
- CPU and GPU returned identical hits for every chunk (match True in all runs).
- The kernel is about 20% of end-to-end time; the rest is data transfer and result
  filtering, so filtering hits on the GPU is the next optimization to try.
- Baseline is a pure Python search (about 2.8 Mbases/s), as specified in the brief.
- Reproduce with: python benchmarks/benchmark_gpu.py --sizes 10000000 50000000 100000000