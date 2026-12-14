# HyperMLA M3 租卡前工程准备报告（SM120 验证版）

- **生成日期**：2026-12-14
- **基准 Git Commit**：`48ee6e2abc50`（未提交工作区变更，等待用户集中审核）
- **本地验证 GPU**：`NVIDIA GeForce RTX 5060 Ti`（CC `12.0` / SM120，36 SMs，32 MiB L2，99 KB opt-in SMEM/CTA，100 KB SMEM/SM）
- **目标优化 GPU**：`NVIDIA GeForce RTX 4090`（CC `8.9` / SM89，128 SMs，72 MiB L2，99 KB opt-in SMEM/CTA，100 KB SMEM/SM）——**尚未租用**

> **重要声明**：本文档中的所有 GPU 测试、Benchmark 与反汇编结果均来自本地 **RTX 5060 Ti（SM120）**，仅用于验证代码正确性、CuTe DSL JIT 编译、CUDA Graph 兼容性及实验工具链闭环，**不作为也不替代 RTX 4090（SM89）的性能基线或架构验收结果**。

---

## 1. 各阶段完成情况

| 阶段 | 任务内容 | 状态 | 关键验证结果 |
| --- | --- | --- | --- |
| **Stage 1（A1）** | 复用并冻结上游 vLLM SM80 Kernel（`aa151b40...`）与 `ampere_ref` | **已完成** | `codecs.py` / `ampere_ref.py` 0 行改动，`sparse_mla.py` 仅 1 行 stream import 替换；脱离 `vllm` 导入通过；SM120 5 组 Smoke Test 全通过 |
| **Stage 2（A2）** | 建立最小化统一调用接口、Capability 检查与 FlashMLA Adapter | **已完成** | 实现 `hypermla/api.py`（`SparseMlaInputs`, `BACKEND_CAPABILITIES`, `check_backend_support`, `prepare_for_backend`, `run_sparse_mla`, `from_flashmla_testcase`）；无冗余 Registry/配置系统；旧 `hypermla.sparse_decode` 零回归 |
| **Stage 3（A3）** | 移植上游完整正确性测试、统一边界/交叉测试与 CUDA Graph 测试 | **已完成** | 全仓 **106 passed, 0 failed, 0 skipped**（含 `test_bf16x2_decoders` 位级、上游 9 组 V4.1 + 5 组 V4、11 组边界、7 组 FlashMLA 严格容差交叉验证、CUDA Graph `splits=1/4` 位级一致） |
| **Stage 4（A4）** | 实现统一 Benchmark 与多口径性能记录脚本并在 SM120 实测验证 | **已完成** | 区分 Cold JIT / Eager / CUDA Graph Warm-L2 / Cold-L2 及 Partial vs Merge 拆解；包含 `H=8` 的 `T=16, 32, 64, 128` 与 Split Sweep；成功导出 `env.json / results.json / results.csv / summary.md` |
| **Stage 5（A5）** | 实现 NCU、PTX、CUBIN、SASS 分析脚本并在 SM120 实测验证 | **已完成** | `dump_ptx_sass.sh` 在 SM120 完整产出 5 变体 `.ptx/.cubin/.sass`、资源占用和 SASS 指令混合；`run_ncu.sh` 验证端到端 NVTX 过滤启动，本机非 root 准确捕获并报告 `ERR_NVGPUCTRPERM` |
| **Stage 6（A6）** | 编写 RTX 4090 环境体检与部署脚本、更新 `README.md` 与 `.gitignore` | **已完成** | `scripts/check_env.py` 与 `scripts/setup_env_4090.sh` 通过语法与本机实测检查；M1 与未跟踪用户文件零破坏 |

---

## 2. 完整新增与修改文件清单

### 2.1 修改的已有跟踪文件（仅 3 个）

| 文件路径 | 变更内容 |
| --- | --- |
| `.gitignore` | 补充忽略 `*.cubin`, `*.ptx`, `*.sass`（保留 `results/` 下的 `.json/.csv/.md/.txt` 摘要） |
| `README.md` | 补充项目结构说明与常用体检/测试/Benchmark/Profiling 命令 |
| `hypermla/__init__.py` | 保留 `sparse_decode` 导出，补充导出 `api.py` 统一调用符号 |

> **冻结与零破坏确认**：`csrc/`、`setup.py`、`hypermla/interface.py`、`tests/upstream/`、`tests/test_sparse_decode.py`、`benchmarks/bench_sparse_decode.py` 均 **0 修改**；用户既有未跟踪文件 `benchmarks/__init__.py` 与 `experiments/` **未改动、未清理**。

### 2.2 新增文件清单

| 模块 | 新增文件 |
| --- | --- |
| **统一接口** | `hypermla/api.py` |
| **冻结 SM80 基线** | `hypermla/backends/__init__.py`, `hypermla/backends/sm80_orig/{__init__.py, _stream.py, codecs.py, sparse_mla.py, LICENSE, PROVENANCE.md}` |
| **上游 Reference** | `hypermla/reference/{__init__.py, ampere_ref.py, LICENSE}` |
| **正确性测试** | `tests/test_sm80_orig_smoke.py`, `tests/test_sm80_upstream_parity.py`, `tests/test_unified_correctness.py` |
| **Benchmark** | `benchmarks/workloads.py`, `benchmarks/run_benchmark.py` |
| **Profiling & 汇编** | `profiling/profile_target.py`, `profiling/dump_ptx_sass.sh`, `profiling/run_ncu.sh` |
| **部署与体检** | `scripts/check_env.py`, `scripts/setup_env_4090.sh` |
| **结果与文档** | `results/README.md`, `results/m3_sm120_verify/...`（SM120 验证产物）, `docs/M3_PRE_RENT_REPORT.md` |

---

## 3. 项目当前目录结构

```text
HyperMLA/
├── README.md
├── setup.py
├── .gitignore
├── csrc/
│   ├── bindings.cpp
│   ├── sparse_decode.h
│   └── sm89/sparse_decode.cu              # M1 Native CUDA Baseline (保留不动)
├── hypermla/
│   ├── __init__.py
│   ├── interface.py                       # M1 旧接口 (保留不动)
│   ├── api.py                             # 最小化统一调用接口、Capability 与 FlashMLA Adapter
│   ├── backends/
│   │   ├── __init__.py
│   │   └── sm80_orig/                     # 冻结上游 SM80 Baseline (Apache-2.0)
│   │       ├── LICENSE
│   │       ├── PROVENANCE.md
│   │       ├── __init__.py
│   │       ├── _stream.py
│   │       ├── codecs.py
│   │       └── sparse_mla.py
│   └── reference/
│       ├── LICENSE
│       ├── __init__.py
│       └── ampere_ref.py                  # 上游纯 PyTorch Reference
├── tests/
│   ├── upstream/                          # M0 FlashMLA 测试基础设施 (保留不动)
│   ├── test_upstream_sparse_decode.py     # M0 冒烟测试
│   ├── test_sparse_decode.py              # M1 回归测试
│   ├── test_sm80_orig_smoke.py            # SM80 最小 GPU Smoke Test
│   ├── test_sm80_upstream_parity.py       # 上游 decoders + 9 组 V4.1 + 5 组 V4 Parity
│   └── test_unified_correctness.py        # Capability / 双 Reference / 边界 / FlashMLA 交叉 / CUDA Graph
├── benchmarks/
│   ├── bench_sparse_decode.py             # M1 旧脚本 (保留不动)
│   ├── workloads.py                       # 14 个标准化 Workload & 4 套 Suite
│   └── run_benchmark.py                   # 统一 CLI Benchmark (JIT / Eager / Warm-L2 / Cold-L2 / Partial+Merge)
├── profiling/
│   ├── profile_target.py                  # 单 Workload + NVTX + 多变体编译触发器
│   ├── dump_ptx_sass.sh                   # PTX / CUBIN / SASS 导出与寄存器/指令统计
│   └── run_ncu.sh                         # 精选诊断指标 NCU 采集脚本
├── scripts/
│   ├── check_env.py                       # 软硬件与 NCU 权限体检脚本
│   └── setup_env_4090.sh                  # RTX 4090 一键部署脚本
├── results/
│   ├── README.md
│   └── m3_sm120_verify/                   # SM120 工具链实测输出
├── docs/
│   └── M3_PRE_RENT_REPORT.md              # 本报告
└── experiments/cute_dsl/                  # 用户原有 M2 学习目录 (未改动)
```

---

## 4. 上游 Kernel 适配 Diff

来源仓库：`https://github.com/vllm-project/vllm`  
固定 Commit：`aa151b40925e42a20c79475660c3d84555687af9`（许可证：Apache-2.0）

- `hypermla/backends/sm80_orig/codecs.py` vs 上游 `ampere/codecs.py`：**0 行差异**
- `hypermla/reference/ampere_ref.py` vs 上游 `ampere/reference.py`：**0 行差异**
- `hypermla/backends/sm80_orig/sparse_mla.py` vs 上游 `ampere/sparse_mla.py`：**仅 1 行 import 差异**：

```diff
--- a/vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/sparse_mla.py
+++ b/hypermla/backends/sm80_orig/sparse_mla.py
@@ -68,7 +68,7 @@
 from cutlass.cute.nvgpu import cpasync, warp
 from cutlass.cute.runtime import make_fake_stream, make_ptr
 
-from vllm.models.common.ops.moe_tail_fusion.primitives import current_cu_stream
+from ._stream import current_cu_stream
 
 from .codecs import (
     e2m1x2_bf16,
```

`hypermla/backends/sm80_orig/_stream.py` 仅包含上游原版 2 行实现：
```python
def current_cu_stream() -> cuda.CUstream:
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)
```

---

## 5. 正确性测试结果（RTX 5060 Ti / SM120）

执行命令：
```bash
OMP_NUM_THREADS=2 /home/thedai/HyperMLA/.venv/bin/python -m pytest -q -rs
```

实测结果：**`106 passed, 0 failed, 0 skipped`（耗时 9.50s）**。

| 测试文件 | 用例数 | 覆盖范围与核心结论 |
| --- | ---: | --- |
| `tests/test_upstream_sparse_decode.py` | 16 | M0 FlashMLA 量化/Reference/Checker（CPU + CUDA），全通过 |
| `tests/test_sparse_decode.py` | 42 | M1 Native CUDA FP8-only（36 形状×seed + 非连续 KV + 非默认 stream + 4 异常检查），全通过 |
| `tests/test_sm80_orig_smoke.py` | 5 | `sm80_orig` FP8-only / FP8+FP4 × 单 Split / 多 Split（含 `head_rows=8/16`），全通过 |
| `tests/test_sm80_upstream_parity.py` | 15 | 完整上游 Parity：`test_bf16x2_decoders`（**bitwise equal**）+ 9 组 V4.1 `test_sparse_mla` + 5 组 V4 `test_sparse_mla_v4_records`，全通过 |
| `tests/test_unified_correctness.py` | 28 | Capability 校验（1）、CPU 双 Reference 交叉一致性（4）+ `+inf` sink 边界记录（1）、GPU 11 组边界矩阵（chunk 1/63/64/65/129、block 1/5/32/64、全无效、空行、`H=8/16/64/128`、`splits=1/2/4/8`）、GPU `+inf` sink（2）、GPU 7 组 FlashMLA 严格容差交叉验证（含共同子集 `native_cuda` vs `sm80_orig`）、GPU CUDA Graph 捕获与重放（`splits=1` 与 `splits=4`，**`torch.equal` 位级一致**），全通过 |

### 正确性验证中的重要工程发现

1. **FlashMLA 严格容差在 SM120 上全部通过**：尽管 `sm80_orig` 的 PV 阶段将概率矩阵 `sP` 截断为 BF16 并使用 `exp2(fastmath=True)`，其在 7 组 FlashMLA 交叉测试（含 FP8-only、FP8+FP4、`topk_length`、`attn_sink`、`H=64/128`）中全部通过了 FlashMLA 严格阈值 `check_is_allclose(abs_tol=1e-3, rel_tol=2.01/128, cos_diff_tol=5e-6)`。
2. **两套 PyTorch Reference 的两个边界差异（已定位根因，非 Kernel 缺陷）**：
   - **`+inf` Attention Sink**：FlashMLA `lib.py` 会随机生成 `+inf` sink（期望输出 0）；上游 `ampere_ref.py` 计算 `exp(sink - max(scores, sink))` 在 `sink=+inf` 时产生 `inf - inf = NaN`。而真实的 `sm80_orig` CUDA Kernel 正确输出 `0` 且无 `NaN`（已在 `test_sm80_orig_posinf_sink_gpu` 实测验证）。
   - **FlashMLA NaN 毒化未使用 Slot 0**：FlashMLA `lib.py` 会将未使用的 KV slot 填为 `NaN`；上游 `ampere_ref.py` 将无效索引映射到 slot 0 后再执行 `einsum(p, k)`，遇到 slot 0 为 `NaN` 时会因 `0.0 * NaN` 毒化整行。而真实的 `sm80_orig` CUDA Kernel 对 `kind == 0` 的无效 key 直接清零 `sK`，**完全不受 NaN 毒化影响**（已在未清洗的 FlashMLA GPU 交叉测试中实测验证）。
3. **CUDA Graph 兼容性已验证**：`sm80_orig` 即使在 `splits=4` 内部调用 `torch.empty` 分配 `part/stats` 时，也能在 `torch.cuda.CUDAGraph` 下无报错捕获，且修改输入 `Q` 重放后与 Eager 模式**逐位一致**。

---

## 6. SM120 实际 Benchmark 与 Profiling 验证结果

> 再次强调：以下全部为本地 **RTX 5060 Ti（SM120，36 SMs，32 MiB L2）** 实测数据，用于验证脚本可靠性和数据采集管道，**不可作为 RTX 4090（SM89）基线结论**。

### 6.1 Quick Suite 实测（`results/m3_sm120_verify/bench_quick/summary.md`）

| Case | Backend | Mode | Splits | Grid(P) | SMEM(B) | JIT(ms) | Med(us) | P90(us) | Partial(us) | Merge(us) | Eff KV GB/s | TFLOPS |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp8_h64_t16_k512` | `native_cuda` | `eager` | 1 | `(16,1,16)` | 16464 | - | 966.66 | 967.36 | - | - | 4.5 | 1.11 |
| `fp8_h64_t16_k512` | `native_cuda` | `cudagraph_warm` | 1 | `(16,1,16)` | 16464 | - | 968.98 | 969.03 | - | - | 4.5 | 1.11 |
| `fp8_h64_t16_k512` | `native_cuda` | `cudagraph_cold_l2` | 1 | `(16,1,16)` | 16464 | - | 1463.30 | 1467.39 | - | - | 3.0 | 0.73 |
| `fp8_h64_t16_k512` | `sm80_orig` | `eager` | 1 | `(1,16,4)` | 94404 | 714.3 | 61.71 | 62.03 | - | - | 70.1 | 17.40 |
| `fp8_h64_t16_k512` | `sm80_orig` | `cudagraph_warm` | 1 | `(1,16,4)` | 94404 | - | 61.49 | 61.76 | - | - | 70.3 | 17.46 |
| `fp8_h64_t16_k512` | `sm80_orig` | `cudagraph_cold_l2` | 1 | `(1,16,4)` | 94404 | - | 73.73 | 75.49 | - | - | 58.7 | 14.56 |
| `v41_h8_t4_k640` | `sm80_orig` | `eager` | 10 | `(10,4,1)` | 80836 | 672.4 | 63.52 | 63.70 | - | - | 13.5 | 0.66 |
| `v41_h8_t4_k640` | `sm80_orig` | `cudagraph_warm` | 10 | `(10,4,1)` | 80836 | - | 12.30 | 12.61 | 8.27 | 4.14 | 69.9 | 3.41 |
| `v41_h8_t4_k640` | `sm80_orig` | `cudagraph_cold_l2` | 10 | `(10,4,1)` | 80836 | - | 16.38 | 16.93 | 12.29 | 10.24 | 52.5 | 2.56 |
| `v41_h16_t16_k640` | `sm80_orig` | `eager` | 2 | `(2,16,1)` | 94404 | 716.4 | 62.34 | 62.80 | - | - | 55.2 | 5.38 |
| `v41_h16_t16_k640` | `sm80_orig` | `cudagraph_warm` | 2 | `(2,16,1)` | 94404 | - | 22.66 | 23.24 | 20.52 | 4.11 | 151.8 | 14.81 |
| `v41_h16_t16_k640` | `sm80_orig` | `cudagraph_cold_l2` | 2 | `(2,16,1)` | 94404 | - | 32.77 | 34.82 | 30.72 | 8.19 | 105.0 | 10.24 |
| `v41_h64_t32_k2176` | `sm80_orig` | `eager` | 1 | `(1,32,4)` | 94404 | - | 483.06 | 483.10 | - | - | 43.5 | 18.89 |
| `v41_h64_t32_k2176` | `sm80_orig` | `cudagraph_warm` | 1 | `(1,32,4)` | 94404 | - | 483.11 | 483.56 | - | - | 43.5 | 18.89 |
| `v41_h64_t32_k2176` | `sm80_orig` | `cudagraph_cold_l2` | 1 | `(1,32,4)` | 94404 | - | 504.83 | 506.21 | - | - | 41.7 | 18.08 |

- **验证结论**：小 batch 下（如 `v41_h8_t4_k640`）Eager（63.52 us）与 CUDA Graph（12.30 us）相差 **5× 以上**，验证了分离 Wrapper 开销与 Kernel-only 计时的必要性；Cold-L2 与 Warm-L2 差距清晰可见。

### 6.2 Split Sweep 验证（`results/m3_sm120_verify/split_sweep/summary.md`）

在 SM120（36 SMs，100 KB SMEM/SM）上对 `v41_h8_t16_k640` 与 `v41_h8_t32_k640` 扫描 `splits=1, 2, 4, auto`：

| Case | Splits | Grid(P) | Warm-L2 Med(us) | Cold-L2 Med(us) | Partial Cold(us) | Merge Cold(us) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `v41_h8_t16_k640` | 1 | `(1,16,1)` | 30.77 | 39.81 | - | - |
| `v41_h8_t16_k640` | **2** | `(2,16,1)` | **18.46** | **28.67** | 24.58 | 8.19 |
| `v41_h8_t16_k640` | 4 (`auto`) | `(4,16,1)` | 22.57 | 32.77 | 28.67 | 8.19 |
| `v41_h8_t32_k640` | **1** | `(1,32,1)` | **30.73** | **44.50** | - | - |
| `v41_h8_t32_k640` | 2 (`auto`) | `(2,32,1)` | 32.81 | 47.10 | 44.86 | 8.19 |
| `v41_h8_t32_k640` | 4 | `(4,32,1)` | 34.82 | 51.20 | 47.10 | 10.24 |

- 这验证了 Split Sweep 脚本能够清晰捕捉不同 `T` 下 `default_splits` 与实际单 SM 驻留 CTA 数之间的差异；在 128 SM 的 RTX 4090 上将使用 `split_sweep` Suite 重点观测 `T=16, 32, 64, 128`。

### 6.3 PTX / CUBIN / SASS 导出验证（`results/m3_sm120_verify/asm/`）

- **工具链避坑记录**：验证中发现 CuTe DSL 4.8.0 内置的 `CUTE_DSL_KEEP=sass` 硬性要求 `nvdisasm >= 13.4`（本机 CUDA 13.1 会报错）。`profiling/dump_ptx_sass.sh` 已改为使用 `CUTE_DSL_KEEP=ptx,cubin` + `cuobjdump --dump-sass`，兼容 CUDA 12.8+ / 13.x。
- **SM120 实测资源占用（`cuobjdump --dump-resource-usage`）**：

| Variant | `REG` | `STACK` | `LOCAL` (Spill) | 静态 `SHARED` | 动态 SMEM（运行时） |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fp8_only_h8` | 126 | 0 | 0 | 1024 | 80836 B |
| `fp8_fp4_h8` | 128 | 0 | 0 | 1024 | 80836 B |
| `fp8_only_h16` | 152 | 0 | 0 | 1024 | 94404 B |
| `fp8_fp4_h16` | 168 | 0 | 0 | 1024 | 94404 B |
| `merge` | 40 | 0 | 0 | 0 | 0 B |

- **SM120 静态 SASS 指令混合（`sass_inst_summary.txt`）**：

| Variant | TotalInsts | HMMA | LDSM | LDG | LDGSTS | STS | LDS | LDL/STL Spill | HMUL2/HFMA2 | LOP3 | PRMT | MUFU.EX2 | BAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp8_fp4_h16` | 3272 | 64 | 72 | 60 | 4 | 78 | 132 | 0 | 272 | 370 | 188 | 7 | 7 |
| `fp8_fp4_h8` | 2752 | 32 | 52 | 58 | 2 | 51 | 92 | 0 | 272 | 370 | 157 | 4 | 7 |
| `fp8_only_h16` | 3136 | 64 | 72 | 57 | 4 | 78 | 117 | 0 | 272 | 370 | 188 | 7 | 7 |
| `fp8_only_h8` | 2600 | 32 | 52 | 55 | 2 | 51 | 77 | 0 | 272 | 368 | 157 | 4 | 7 |
| `merge` | 440 | 0 | 0 | 21 | 0 | 0 | 0 | 0 | 6 | 21 | 4 | 6 | 0 |

- **PTX 观测**：`fp8_only_h16` 与 `fp8_fp4_h16` 均包含恰好 `48` 条 `ld.global.nc.u32`（`16 keys × 3 words`），确认 `sKind == 2` 时 `second = first` 确实无条件生成了第二次 `ld.global.nc.u32`；在 SM89 上的实际指令级和带宽代价待 RTX 4090 NCU 验证。

### 6.4 NCU 脚本验证

- 执行 `bash profiling/run_ncu.sh results/m3_sm120_verify/ncu --mode summary --cases v41_h8_t4_k640` 验证了 `ncu` 进程挂载、NVTX `hypermla_profile/` 过滤参数和 CSV 日志输出逻辑。
- 本机以普通用户 `thedai` 运行时按预期返回 `ERR_NVGPUCTRPERM`（`scripts/check_env.py --check-ncu-perm` 同样准确检测出该状态）；`run_ncu.sh` 已增加 `==ERROR==` 退出码校验，避免静默失败。

---

## 7. 尚未验证的 SM89（RTX 4090）相关事项

以下事项**必须**在租用 RTX 4090 后实测完成，不得由 SM120 外推：

1. **SM89 编译与全量正确性**：`hypermla._C` 在 `TORCH_CUDA_ARCH_LIST=8.9` 下的重编、`sm80_orig` 在 `sm_89` 下的 CuTe DSL JIT 编译与全部 106 个 pytest 用例验收。
2. **SM89 真实性能基线**：`m3_baseline`（14 Case × 3 计时模式）与 `split_sweep`（重点 `T=16, 32, 64, 128` 在 128 SMs 下的表现）。
3. **SM89 真实资源占用与 Spill**：`sm_89` 下 `head_rows=8`（受 `min_blocks_per_mp=2` 约束）与 `head_rows=16` 的 `REG / STACK / LOCAL` 是否发生寄存器 Spill。
4. **SM89 NCU 诊断指标**：实际 DRAM Throughput、DRAM Read Amplification、L2 Hit Rate、Sector/Request、SMEM Bank Conflict、Tensor Core / FP16 / ALU / XU Pipe 活跃度、Achieved Occupancy 与 Warp Stall 分布（Long Scoreboard vs Short Scoreboard vs Barrier）。
5. **M4 优化假设在 SM89 上的优先级排序**：基于真实 RTX 4090 Roofline 与 NCU/SASS 数据决定 SM89 原生 FP8 转换、FP4 冗余 `LDG`、Split Heuristic、Tile/SMEM 与 Pipeline 优化的先后顺序。

---

## 8. RTX 4090 环境要求

| 组件 | 要求 / 推荐版本 | 原因 |
| --- | --- | --- |
| **GPU** | NVIDIA GeForce RTX 4090（CC `8.9`, 128 SMs, 24 GB） | 目标架构 SM89 |
| **权限** | root 容器权限或驱动开启 `NVreg_RestrictProfilingToAdminUsers=0` | `ncu` 读取硬件性能计数器必需（避免 `ERR_NVGPUCTRPERM`） |
| **CUDA Toolkit (`nvcc`)** | **>= 12.8**（推荐 12.8 / 13.1） | M1 `csrc/sm89/sparse_decode.cu` 使用了 CUDA 12.8 引入的 `__nv_fp8_e8m0` |
| **Python** | 3.12（推荐通过 `.venv` 隔离） | 与当前工程环境一致 |
| **PyTorch** | >= 2.7（推荐 2.14+ / 2.15+，带 CUDA 12.8+ 或 13.x） | 需支持 `torch.accelerator.device_index` 与 `torch.float8_e8m0fnu` |
| **CuTe DSL** | `nvidia-cutlass-dsl[cu12]==4.8.0` 或 `[cu13]==4.8.0`（匹配 Torch CUDA 主版本） | 与 vLLM `aa151b40...` `requirements/cuda.txt` 一致 |
| **其他 Python 包** | `cuda-bindings`, `pytest`, `numpy`, `ninja`, `setuptools`, `wheel` | 脱离 `vllm` 独立运行，**无需安装 vLLM** |
| **Profiling 工具** | `ncu`, `nsys`, `cuobjdump`, `nvdisasm` | NCU 采集与反汇编 |

---

## 9. 租卡后可以直接执行的完整命令及实验顺序

连接到 RTX 4090 实例并拉取本仓库后，按以下顺序逐条执行（总计预计 15~25 分钟）：

```bash
# Step 1: 环境配置、按 sm_89 编译 M1 扩展并执行全面体检（含 NCU 权限探测）
bash scripts/setup_env_4090.sh
.venv/bin/python scripts/check_env.py --check-ncu-perm --save results/m3_sm89_baseline/env_check.json

# Step 2: 全量正确性验证（106 个用例：M0 + M1 + SM80 Smoke + 上游 Parity + 统一边界/交叉/CUDA Graph）
OMP_NUM_THREADS=2 .venv/bin/python -m pytest -v -rs

# Step 3: 采集 SM89 主基线 Benchmark（14 个 Workload，区分 JIT / Eager / Warm-L2 / Cold-L2 / Partial+Merge）
.venv/bin/python benchmarks/run_benchmark.py \
  --backends native_cuda,sm80_orig \
  --suite m3_baseline \
  --modes eager,cudagraph_warm,cudagraph_cold_l2 \
  --warmup 20 --repeat 50 --rounds 5 \
  --out-dir results/m3_sm89_baseline/bench_main

# Step 4: 采集 SM89 Split Heuristic 敏感度扫描（覆盖 H=8 的 T=16, 32, 64, 128 与 H=16 的 T=16）
.venv/bin/python benchmarks/run_benchmark.py \
  --backends sm80_orig \
  --suite split_sweep \
  --splits 1,2,4,8,auto \
  --modes cudagraph_warm,cudagraph_cold_l2 \
  --warmup 20 --repeat 50 --rounds 5 \
  --out-dir results/m3_sm89_baseline/split_sweep

# Step 5: 导出 SM89 PTX / CUBIN / SASS 与寄存器/SMEM/Spill 静态汇总
bash profiling/dump_ptx_sass.sh results/m3_sm89_baseline/asm

# Step 6: 采集 5 个核心诊断 Workload 的精选 NCU CSV 指标（含 Cold-L2 选项）
bash profiling/run_ncu.sh results/m3_sm89_baseline/ncu \
  --mode summary \
  --backend sm80_orig \
  --cases fp8_h64_t16_k512,v41_h8_t4_k640,v41_h8_t32_k640,v41_h16_t16_k640,v41_h64_t32_k2176 \
  --splits auto --flush-l2

# Step 7 (可选): 针对最关键的 2 个 Case 导出完整 .ncu-rep 用于详细下钻分析
bash profiling/run_ncu.sh results/m3_sm89_baseline/ncu_full \
  --mode full \
  --backend sm80_orig \
  --cases v41_h8_t32_k640,v41_h64_t32_k2176 \
  --splits auto --flush-l2
```

---

## 10. 租卡前最终验收清单

- [x] 上游 SM80 Kernel（`aa151b40...`）已完整冻结至 `hypermla/backends/sm80_orig/`，仅 1 行 stream import 适配，保留 Apache-2.0 许可证与 `PROVENANCE.md`
- [x] 零 `vllm` 依赖可独立导入与运行
- [x] M1 Native CUDA 代码、M0 上游测试及用户未跟踪文件均未被破坏
- [x] 最小化统一调用接口、Capability 检查与 FlashMLA Adapter 就绪，无过度抽象
- [x] 上游完整测试（`test_bf16x2_decoders` + 9 组 V4.1 + 5 组 V4）与统一正确性测试（含边界、FlashMLA 严格容差交叉验证、CUDA Graph `splits=1/4`）在本地 RTX 5060 Ti 实测 **106/106 全通过**
- [x] Benchmark 脚本在本地 SM120 实测验证通过，支持 JIT / Eager / CUDA Graph Warm-L2 / Cold-L2 / Partial+Merge 拆解及 `T=16, 32, 64, 128` Split Sweep，结果正确落盘为 JSON/CSV/Markdown
- [x] PTX / CUBIN / SASS 导出与资源统计脚本在本地 SM120 实测通过（已解决 CUDA 13.1 下 `nvdisasm >= 13.4` 限制）
- [x] NCU 脚本完成端到端调用、NVTX 过滤与错误退出码校验（已知本地非 root 受限于 `ERR_NVGPUCTRPERM`）
- [x] RTX 4090 环境体检与部署脚本语法及逻辑验证通过
- [x] 未执行提前的 SM89 性能优化、未提交 PR、未推送远端、未自行租用 GPU
