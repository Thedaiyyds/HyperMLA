# HyperMLA Benchmark Summary

- GPU: `NVIDIA GeForce RTX 5060 Ti` (CC `12.0`, SMs=`36`, L2=`32 MiB`)
- PyTorch: `2.15.0+cu132` (CUDA `13.2`), CUTLASS DSL: `4.8.0`
- Git: `48ee6e2abc50` (dirty=`True`)
- Note: `Eff KV GB/s` is logical effective KV bytes / latency; actual DRAM bandwidth must be read from NCU.

| Case | Backend | Mode | Splits | Grid(P) | SMEM(B) | JIT(ms) | Med(us) | P90(us) | Partial(us) | Merge(us) | Eff KV GB/s | TFLOPS |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v41_h8_t16_k640 | sm80_orig | cudagraph_warm | 1 | (1,16,1) | 80836 | 643.4 | 30.77 | 31.13 | - | - | 111.8 | 5.45 |
| v41_h8_t16_k640 | sm80_orig | cudagraph_cold_l2 | 1 | (1,16,1) | 80836 | - | 39.81 | 40.96 | - | - | 86.4 | 4.21 |
| v41_h8_t16_k640 | sm80_orig | cudagraph_warm | 2 | (2,16,1) | 80836 | 71.8 | 18.46 | 18.76 | 16.43 | 4.10 | 186.4 | 9.09 |
| v41_h8_t16_k640 | sm80_orig | cudagraph_cold_l2 | 2 | (2,16,1) | 80836 | - | 28.67 | 29.02 | 24.58 | 8.19 | 120.0 | 5.85 |
| v41_h8_t16_k640 | sm80_orig | cudagraph_warm | 4 | (4,16,1) | 80836 | - | 22.55 | 22.71 | 20.47 | 4.11 | 152.6 | 7.44 |
| v41_h8_t16_k640 | sm80_orig | cudagraph_cold_l2 | 4 | (4,16,1) | 80836 | - | 32.77 | 32.90 | 28.67 | 8.19 | 105.0 | 5.12 |
| v41_h8_t16_k640 | sm80_orig | cudagraph_warm | 4 | (4,16,1) | 80836 | - | 22.57 | 22.83 | 20.48 | 4.11 | 152.5 | 7.43 |
| v41_h8_t16_k640 | sm80_orig | cudagraph_cold_l2 | 4 | (4,16,1) | 80836 | - | 32.77 | 32.77 | 28.67 | 8.19 | 105.0 | 5.12 |
| v41_h8_t32_k640 | sm80_orig | cudagraph_warm | 1 | (1,32,1) | 80836 | - | 30.73 | 30.92 | - | - | 223.9 | 10.92 |
| v41_h8_t32_k640 | sm80_orig | cudagraph_cold_l2 | 1 | (1,32,1) | 80836 | - | 44.50 | 45.06 | - | - | 154.6 | 7.54 |
| v41_h8_t32_k640 | sm80_orig | cudagraph_warm | 2 | (2,32,1) | 80836 | - | 32.82 | 33.11 | 30.73 | 4.15 | 209.7 | 10.23 |
| v41_h8_t32_k640 | sm80_orig | cudagraph_cold_l2 | 2 | (2,32,1) | 80836 | - | 47.10 | 47.71 | 45.06 | 8.19 | 146.1 | 7.12 |
| v41_h8_t32_k640 | sm80_orig | cudagraph_warm | 4 | (4,32,1) | 80836 | - | 34.82 | 35.04 | 32.80 | 4.17 | 197.6 | 9.64 |
| v41_h8_t32_k640 | sm80_orig | cudagraph_cold_l2 | 4 | (4,32,1) | 80836 | - | 51.20 | 51.20 | 47.10 | 10.24 | 134.4 | 6.55 |
| v41_h8_t32_k640 | sm80_orig | cudagraph_warm | 2 | (2,32,1) | 80836 | - | 32.81 | 33.08 | 30.72 | 4.10 | 209.7 | 10.23 |
| v41_h8_t32_k640 | sm80_orig | cudagraph_cold_l2 | 2 | (2,32,1) | 80836 | - | 47.10 | 47.71 | 44.86 | 8.19 | 146.1 | 7.12 |
