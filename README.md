# HyperMLA

High-performance Sparse MLA Decode kernel engineering project targeting DeepSeek-V4.1 on NVIDIA Ada Lovelace (SM89, RTX 4090), built atop the frozen vLLM SM80 CuTe DSL Sparse MLA baseline and FlashMLA test infrastructure.

## Current Structure

- `csrc/` & `hypermla/interface.py`: M1 Native CUDA scalar FP8-only baseline (`H=64` hardcoded, returns `(out, lse)`).
- `hypermla/backends/sm80_orig/`: Frozen upstream vLLM SM80 Sparse MLA baseline (`vllm@aa151b40925e42a20c79475660c3d84555687af9`, Apache-2.0, zero vLLM runtime dependency). See [PROVENANCE.md](hypermla/backends/sm80_orig/PROVENANCE.md).
- `hypermla/reference/ampere_ref.py`: Standalone PyTorch reference from upstream vLLM Ampere tests.
- `hypermla/api.py`: Minimal unified invocation interface (`SparseMlaInputs`, `BACKEND_CAPABILITIES`, `run_sparse_mla`, `from_flashmla_testcase`).
- `tests/`:
  - `tests/upstream/` & `tests/test_upstream_sparse_decode.py`: M0 FlashMLA test infrastructure.
  - `tests/test_sparse_decode.py`: M1 Native CUDA regression suite.
  - `tests/test_sm80_orig_smoke.py`: Minimal SM80 GPU smoke tests.
  - `tests/test_sm80_upstream_parity.py`: Ported upstream `test_bf16x2_decoders`, `test_sparse_mla` (9 cases), and `test_sparse_mla_v4_records` (5 cases).
  - `tests/test_unified_correctness.py`: Capability checks, dual-reference checks, boundary tests, FlashMLA cross-validation, and CUDA Graph tests.
- `benchmarks/`: `workloads.py` and `run_benchmark.py` (separating Cold JIT, Eager, CUDA Graph Warm-L2 / Cold-L2, and Partial/Merge breakdown).
- `profiling/`: `profile_target.py`, `run_ncu.sh`, and `dump_ptx_sass.sh`.
- `scripts/`: `check_env.py` and `setup_env_4090.sh`.

## Quick Commands

```bash
# 1. Environment health check
.venv/bin/python scripts/check_env.py --check-ncu-perm

# 2. Full correctness regression
OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q -rs

# 3. Unified benchmark (example)
.venv/bin/python benchmarks/run_benchmark.py \
  --backends native_cuda,sm80_orig \
  --suite m3_baseline \
  --modes eager,cudagraph_warm,cudagraph_cold_l2 \
  --out-dir results/m3_sm89_baseline

# 4. Dump PTX / CUBIN / SASS and register/SMEM resource usage
bash profiling/dump_ptx_sass.sh results/m3_sm89_profile/asm

# 5. Curated Nsight Compute profiling
bash profiling/run_ncu.sh results/m3_sm89_profile/ncu --mode summary
```
