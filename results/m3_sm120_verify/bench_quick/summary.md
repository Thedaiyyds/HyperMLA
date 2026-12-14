# HyperMLA Benchmark Summary

- GPU: `NVIDIA GeForce RTX 5060 Ti` (CC `12.0`, SMs=`36`, L2=`32 MiB`)
- PyTorch: `2.15.0+cu132` (CUDA `13.2`), CUTLASS DSL: `4.8.0`
- Git: `48ee6e2abc50` (dirty=`True`)
- Note: `Eff KV GB/s` is logical effective KV bytes / latency; actual DRAM bandwidth must be read from NCU.

| Case | Backend | Mode | Splits | Grid(P) | SMEM(B) | JIT(ms) | Med(us) | P90(us) | Partial(us) | Merge(us) | Eff KV GB/s | TFLOPS |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fp8_h64_t16_k512 | native_cuda | eager | 1 | (16,1,16) | 16464 | - | 966.66 | 967.36 | - | - | 4.5 | 1.11 |
| fp8_h64_t16_k512 | native_cuda | cudagraph_warm | 1 | (16,1,16) | 16464 | - | 968.98 | 969.03 | - | - | 4.5 | 1.11 |
| fp8_h64_t16_k512 | native_cuda | cudagraph_cold_l2 | 1 | (16,1,16) | 16464 | - | 1463.30 | 1467.39 | - | - | 3.0 | 0.73 |
| fp8_h64_t16_k512 | sm80_orig | eager | 1 | (1,16,4) | 94404 | 714.3 | 61.71 | 62.03 | - | - | 70.1 | 17.40 |
| fp8_h64_t16_k512 | sm80_orig | cudagraph_warm | 1 | (1,16,4) | 94404 | - | 61.49 | 61.76 | - | - | 70.3 | 17.46 |
| fp8_h64_t16_k512 | sm80_orig | cudagraph_cold_l2 | 1 | (1,16,4) | 94404 | - | 73.73 | 75.49 | - | - | 58.7 | 14.56 |
| v41_h8_t4_k640 | sm80_orig | eager | 10 | (10,4,1) | 80836 | 672.4 | 63.52 | 63.70 | - | - | 13.5 | 0.66 |
| v41_h8_t4_k640 | sm80_orig | cudagraph_warm | 10 | (10,4,1) | 80836 | - | 12.30 | 12.61 | 8.27 | 4.14 | 69.9 | 3.41 |
| v41_h8_t4_k640 | sm80_orig | cudagraph_cold_l2 | 10 | (10,4,1) | 80836 | - | 16.38 | 16.93 | 12.29 | 10.24 | 52.5 | 2.56 |
| v41_h16_t16_k640 | sm80_orig | eager | 2 | (2,16,1) | 94404 | 716.4 | 62.34 | 62.80 | - | - | 55.2 | 5.38 |
| v41_h16_t16_k640 | sm80_orig | cudagraph_warm | 2 | (2,16,1) | 94404 | - | 22.66 | 23.24 | 20.52 | 4.11 | 151.8 | 14.81 |
| v41_h16_t16_k640 | sm80_orig | cudagraph_cold_l2 | 2 | (2,16,1) | 94404 | - | 32.77 | 34.82 | 30.72 | 8.19 | 105.0 | 10.24 |
| v41_h64_t32_k2176 | sm80_orig | eager | 1 | (1,32,4) | 94404 | 0.6 | 483.06 | 483.10 | - | - | 43.5 | 18.89 |
| v41_h64_t32_k2176 | sm80_orig | cudagraph_warm | 1 | (1,32,4) | 94404 | - | 483.11 | 483.56 | - | - | 43.5 | 18.89 |
| v41_h64_t32_k2176 | sm80_orig | cudagraph_cold_l2 | 1 | (1,32,4) | 94404 | - | 504.83 | 506.21 | - | - | 41.7 | 18.08 |
