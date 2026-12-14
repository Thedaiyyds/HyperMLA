# HyperMLA M3 RTX 4090（SM89）实验操作手册

本手册面向全新的 **Vast.ai 单卡 RTX 4090（SM89）** 实例，覆盖从选卡、SSH 登录、环境部署、全量正确性测试、Benchmark、汇编导出、NCU Profiling 到结果打包下载与安全释放实例的完整流程。

> **通用约定**
> - 所有命令均基于当前仓库真实脚本与参数，**严禁在未确认 NCU 权限前长时间占用高价实例**。
> - 占位符说明：
>   - `<VAST_IP>`：Vast.ai 实例公网 IP 或主机名
>   - `<VAST_PORT>`：Vast.ai SSH 映射端口
>   - `<VAST_USER>`：通常为 `root`
>   - `<GITHUB_PAT>`：具备 `HyperMLA` 仓库只读权限的 Fine-grained Personal Access Token（拉取后勿写入明文脚本）
>   - `<LOCAL_DEST>`：本地接收目录，例如 `/home/thedai/HyperMLA/results`
> - 远程工作目录默认：`/workspace/HyperMLA`（若镜像无 `/workspace`，可替换为 `/root/HyperMLA`）。
> - 实验输出目录默认：`results/m3_sm89_baseline/`。

---

## 0. Vast.ai 租卡环境选择标准（租卡前必查）

| 维度 | 推荐标准 | 原因与底线 |
| --- | --- | --- |
| **GPU 型号与数量** | `1× NVIDIA GeForce RTX 4090`（24 GB, CC `8.9`, 128 SMs） | 唯一目标架构 SM89；单卡即满足全部 M3 实验，勿多租 |
| **CUDA 镜像与驱动** | **推荐**：`nvidia/cuda:12.8.1-devel-ubuntu22.04`（或 `12.8+` / `13.1` **`devel`** 镜像，或预装 PyTorch 2.7+/cu128+ 且含完整 `nvcc` 与 `ncu` 的镜像）；**宿主机驱动 >= 570** | 1) M1 `csrc/sm89/sparse_decode.cu` 使用 CUDA 12.8 引入的 `__nv_fp8_e8m0`，**`nvcc < 12.8` 会编译失败**；<br>2) 必须选 **`devel`**（非 `runtime`），否则无 `nvcc` / `cuobjdump` / `ncu` |
| **CPU / 内存 / 磁盘** | CPU >= 8 vCPU；RAM >= 32 GB；磁盘 >= 40 GB 可用空间 | PyTorch + CUTLASS DSL + CUDA 编译缓存 + `.ncu-rep` 约需 15~25 GB；32 GB RAM 防止并发编译与大模型测试 OOM |
| **网络与带宽** | 下行 >= 300 Mbps、上行 >= 100 Mbps、可稳定直连 `github.com` 与 `pypi.org` / `download.pytorch.org` | 避免下载 PyTorch wheel（~3 GB）和回传 `.ncu-rep` 消耗过多租卡时长 |
| **NCU 性能计数器权限** | 优先选择 **Vast.ai Verified + VM 实例**，或确认容器拥有 NCU 硬件计数器权限（`ERR_NVGPUCTRPERM` 不报错） | **最大风险点**：部分共享 Docker 宿主机在内核级锁死 `NVreg_RestrictProfilingToAdminUsers=1` 且未授容器 `CAP_SYS_ADMIN`，会导致容器内即使 `root` 也无法跑 `ncu`。**建议上机第 1 步先验驱动参数，第 6 步实测 `ncu`，若受限立即换机** |

---

## 1. SSH 连接及 GPU 环境检查

- **执行位置**：先在【本地机器】建立 SSH 连接，随后在【远程 GPU 实例】检查硬件与 CUDA 工具链。
- **是否必做**：**必做**

### 命令

```bash
# [本地机器] 连接 Vast.ai 实例（建议启用保活防止长测试断连）
ssh -p <VAST_PORT> -o ServerAliveInterval=30 <VAST_USER>@<VAST_IP>
```

```bash
# [远程 GPU 实例] 一次性检查 GPU、驱动、nvcc、ncu、cuobjdump、磁盘与宿主机 NCU 参数
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
nvcc --version
which ncu nsys cuobjdump nvdisasm git python3
df -h /workspace /root /tmp 2>/dev/null || df -h /
grep -iE 'RestrictProfiling|ProfilingAdmin' /proc/driver/nvidia/params 2>/dev/null || true
```

### 预期输出与成功标准
- `nvidia-smi` 显示 `NVIDIA GeForce RTX 4090`, `8.9`, `24564 MiB` 左右，Driver `>= 570`。
- `nvcc --version` 显示 `release 12.8` 或更高（如 `12.9` / `13.1`）。
- `ncu` 与 `cuobjdump` 在 `PATH` 中（若在 `/usr/local/cuda/bin` 下未进 `PATH`，先执行 `export PATH=/usr/local/cuda/bin:$PATH`）。
- 磁盘可用空间 `>= 20 GB`。

### 失败处理
- 若 `nvcc` 缺失或 `< 12.8`：不建议浪费时间手动重装系统 CUDA Toolkit，直接释放实例换 `cuda:12.8+-devel` 镜像。
- 若 `ncu` 缺失：检查 `/opt/nvidia/nsight-compute/` 或 `/usr/local/cuda/bin/ncu`；若彻底缺失，可通过 `apt-get update && apt-get install -y nsight-compute-*` 安装，或直接更换完整镜像。
- 若 `/proc/driver/nvidia/params` 显示 `RmProfilingAdminOnly: 1`：暂不急着放弃，先在 Step 6 用真实 `ncu` 探针确认当前容器是否有权访问计数器。

---

## 2. GitHub 私有仓库访问与代码拉取

- **执行位置**：【远程 GPU 实例】
- **是否必做**：**必做**

### 命令（推荐方式 A：临时 HTTPS + Fine-grained PAT，不在磁盘落盘明文 Token）

```bash
# [远程 GPU 实例] 准备目录
mkdir -p /workspace && cd /workspace

# 以环境变量临时提供只读 PAT（执行完立即 unset，不写入 .git/config）
read -rsp "GitHub PAT: " GITHUB_PAT && echo
git clone --depth 1 "https://x-access-token:${GITHUB_PAT}@github.com/Thedaiyyds/HyperMLA.git" /workspace/HyperMLA
unset GITHUB_PAT

# 清理 .git/config 中的 Token，改为干净 URL
cd /workspace/HyperMLA
git remote set-url origin https://github.com/Thedaiyyds/HyperMLA.git
git log -n 1 --oneline
```

### 可选方式 B：SSH Agent Forwarding（若本地已配置 GitHub SSH Key）

```bash
# [本地机器] 用 -A 转发 SSH agent 连接
ssh -A -p <VAST_PORT> <VAST_USER>@<VAST_IP>

# [远程 GPU 实例]
git clone --depth 1 git@github.com:Thedaiyyds/HyperMLA.git /workspace/HyperMLA
cd /workspace/HyperMLA && git log -n 1 --oneline
```

### 预期输出与成功标准
- `git log -n 1 --oneline` 与本地推送的 M3 准备 Commit SHA 一致。
- `git remote -v` 中不包含明文 Token。

### 失败处理
- 若克隆报 403/404：确认 Fine-grained PAT 已勾选 `HyperMLA` 仓库的 `Contents: Read-only` 权限。

---

## 3. Python 虚拟环境创建

- **执行位置**：【远程 GPU 实例】(`/workspace/HyperMLA`)
- **是否必做**：**必做**

### 命令

```bash
# [远程 GPU 实例] 优先安装/使用 uv（安装依赖比 pip 快 5~10 倍，省租卡时间）
cd /workspace/HyperMLA
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# 若系统/容器已有带正确 PyTorch 的 python3.12，也建议新建独立 .venv 避免污染系统包
uv venv --python 3.12 /workspace/HyperMLA/.venv
/workspace/HyperMLA/.venv/bin/python --version
```

### 预期输出与成功标准
- 输出 `Python 3.12.x`。

### 失败处理
- 若 `uv` 下载受限，可回退：`python3 -m venv /workspace/HyperMLA/.venv`（需确认 `python3 --version` 为 `3.10`~`3.12`，避免 `3.14` 缺 wheel）。

---

## 4. PyTorch、CuTe DSL 及其他依赖安装

- **执行位置**：【远程 GPU 实例】(`/workspace/HyperMLA`)
- **是否必做**：**必做**

### 命令

根据 Step 1 `nvcc --version` 的主版本选择对应 PyTorch wheel（**推荐使用 CUDA 12.8 对应的 `cu128` 索引，最稳妥兼容 RTX 4090 与 `nvidia-cutlass-dsl[cu12]==4.8.0`**；若镜像为 CUDA 13.x，可将 `cu128` 换为 `cu130` / `cu132`）：

```bash
# [远程 GPU 实例] Step 4a: 安装 PyTorch（示例：CUDA 12.8）
cd /workspace/HyperMLA
uv pip install --python .venv/bin/python \
  --index-url https://download.pytorch.org/whl/cu128 \
  torch

# 验证 PyTorch CUDA、float8_e8m0fnu 与 torch.accelerator.device_index
.venv/bin/python -c "
import torch
print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'gpu:', torch.cuda.get_device_name(0))
assert hasattr(torch, 'float8_e8m0fnu')
assert hasattr(torch, 'accelerator') and hasattr(torch.accelerator, 'device_index')
print('PyTorch capability check OK')
"
```

```bash
# [远程 GPU 实例] Step 4b: 调用仓库部署脚本安装 CuTe DSL 4.8.0 及测试依赖（跳过本步 M1 编译，留给 Step 5 单独检查）
bash scripts/setup_env_4090.sh --no-build-m1
```

### 预期输出与成功标准
- `torch` 版本 `>= 2.7`（推荐 `2.14+`），`torch.cuda.get_device_name(0)` 为 `NVIDIA GeForce RTX 4090`。
- `nvidia-cutlass-dsl==4.8.0`、`cuda-bindings`、`pytest`、`numpy`、`ninja` 安装成功，无 `vllm` 依赖。

### 失败处理
- 若 `nvidia-cutlass-dsl[cu12]==4.8.0` 报 CUDA 版本冲突：检查 `torch.version.cuda` 主版本（12 vs 13），手动指定匹配的 `nvidia-cutlass-dsl[cu12]==4.8.0` 或 `nvidia-cutlass-dsl[cu13]==4.8.0`。
- 若实例基础镜像已预装兼容的 PyTorch 2.7+（如 Vast PyTorch 模板），可先用 `python3 -c "import torch; print(torch.__version__, torch.version.cuda)"` 检查；若版本满足要求，可用 `uv venv --system-site-packages` 复用系统 PyTorch，省去 3 GB 下载时间。

---

## 5. Native CUDA 扩展的 SM89 编译

- **执行位置**：【远程 GPU 实例】(`/workspace/HyperMLA`)
- **是否必做**：**必做**

### 命令

```bash
# [远程 GPU 实例] 仅执行 M1 SM89 编译与体检（不重复 pip 安装）
cd /workspace/HyperMLA
bash scripts/setup_env_4090.sh --skip-pip --build-m1

# 确认生成的 .so 内含 sm_89 cubin
cuobjdump --list-elf /workspace/HyperMLA/hypermla/_C*.so
```

### 预期输出与成功标准
- 编译退出码 `0`，无错误。
- `cuobjdump --list-elf` 输出包含 `sparse_decode.sm_89.cubin`（非 `sm_120`）。

### 失败处理
- 若报错 `identifier "__nv_fp8_e8m0" is undefined`：说明 `nvcc` 版本 `< 12.8`，检查 `which nvcc` 是否指向旧版 CUDA；若有 `/usr/local/cuda-12.8` 或更高版本，设置 `export CUDA_HOME=/usr/local/cuda-12.8 PATH=$CUDA_HOME/bin:$PATH` 后重编。
- 若报 `No module named 'setuptools'`：确认 Step 4b 已执行。

---

## 6. NCU 权限验证（尽早拦截！）

- **执行位置**：【远程 GPU 实例】(`/workspace/HyperMLA`)
- **是否必做**：**必做（在跑完整测试与 Benchmark 之前立即确认！）**

### 命令

```bash
# [远程 GPU 实例] 执行全量体检并落盘 env_check.json（含真实 NCU 硬件计数器探针）
cd /workspace/HyperMLA
mkdir -p results/m3_sm89_baseline
.venv/bin/python scripts/check_env.py \
  --check-ncu-perm \
  --save results/m3_sm89_baseline/env_check.json
```

### 预期输出与成功标准
- JSON 输出满足以下全部条件：
  - `"is_target_sm89": true`
  - `"sm_count": 128`
  - `"nvcc_supports_m1_e8m0": true`
  - `"cutlass_dsl": "4.8.0"`
  - `"cuda_bindings": "ok"`
  - `"native_cuda_ext"` 的 `"elfs"` 包含 `sm_89`
  - **`"ncu_permission": "OK"`**

### 失败处理
- 若 `"ncu_permission"` 显示 **`DENIED (ERR_NVGPUCTRPERM)`**：
  1. 若当前非 `root`，先尝试 `sudo` 权限运行 `ncu`。
  2. 若已是容器 `root` 仍报 `ERR_NVGPUCTRPERM`：说明该 Vast.ai 宿主机内核锁死了性能计数器且容器无权限解除。**请立即决定**：
     - **推荐**：直接释放该实例，换租支持 NCU 的 Vast.ai **VM 实例** 或其他宿主机（此时仅消耗了几分钟费用）。
     - 若仅想先拿 Benchmark/SASS 数据：可继续 Step 7~10，但 Step 11~12 的 NCU 采集将无法在该实例完成。

---

## 7. 完整正确性测试

- **执行位置**：【远程 GPU 实例】(`/workspace/HyperMLA`)
- **是否必做**：**必做**

### 命令

```bash
# [远程 GPU 实例] 运行全量 106 个 pytest 用例（含 M0/M1/SM80 Smoke/上游 Parity/统一边界/FlashMLA 交叉/CUDA Graph）
cd /workspace/HyperMLA
OMP_NUM_THREADS=2 .venv/bin/python -m pytest -v -rs \
  | tee results/m3_sm89_baseline/pytest_sm89.log
```

### 预期输出与成功标准
- 退出码 `0`：**`106 passed, 0 failed, 0 skipped`**（预计耗时 10~30s，含首次 SM89 CuTe DSL JIT 编译）。
- 完整日志落盘于 `results/m3_sm89_baseline/pytest_sm89.log`。

### 失败处理
- 若 `test_sparse_decode.py` 报 `no kernel image is available for execution`：说明 Step 5 未编出 `sm_89`，重跑 Step 5。
- 若 `test_unified_correctness.py` 中 `test_flashmla_cross_validation_gpu` 出现个别数值容差失败：**不要放宽容差**，完整保留 `pytest_sm89.log` 并记录具体失败用例与误差数值，供后续分析。

---

## 8. SM80 Original 与 Native CUDA Benchmark

- **执行位置**：【远程 GPU 实例】(`/workspace/HyperMLA`)
- **是否必做**：**必做**

> **计时口径确认**：`benchmarks/run_benchmark.py` 已分离 `Cold JIT`、`eager`、`cudagraph_warm`、`cudagraph_cold_l2` 及 `Partial / Merge` 拆解；其中 `cudagraph_cold_l2` 的 L2 Flush 缓冲（RTX 4090 L2=72 MiB → 分配 144 MiB）严格执行在 CUDA Event `[start, end]` 之外，**不计入 Kernel 延迟**。

### 命令

```bash
# [远程 GPU 实例] 运行 m3_baseline（14 个 Workload × 3 种计时模式）
cd /workspace/HyperMLA
.venv/bin/python benchmarks/run_benchmark.py \
  --backends native_cuda,sm80_orig \
  --suite m3_baseline \
  --modes eager,cudagraph_warm,cudagraph_cold_l2 \
  --warmup 20 --repeat 50 --rounds 5 \
  --out-dir results/m3_sm89_baseline/bench_main \
  | tee results/m3_sm89_baseline/bench_main.log
```

### 预期输出与成功标准
- 退出码 `0`（预计耗时 2~4 分钟）。
- 共同子集（`fp8_h64_t1_k512`, `fp8_h64_t16_k512`, `fp8_h64_t64_k2048`）产出 `native_cuda` 与 `sm80_orig` 双后端对比数据；其余 11 个 V4.1 FP8+FP4 Case 显式打印 `[SKIP] ... native_cuda` 并产出 `sm80_orig` 完整数据。
- 生成 `results/m3_sm89_baseline/bench_main/{env.json, results.json, results.csv, summary.md}`。

### 失败处理
- 若发生 OOM（RTX 4090 24 GB 极不易发生）：确认无其他进程占显存（`nvidia-smi`），或用 `--cases` 分批跑。

---

## 9. Split Heuristic Sweep

- **执行位置**：【远程 GPU 实例】(`/workspace/HyperMLA`)
- **是否必做**：**必做**（重点验证 `H=8` 下 `T=16, 32, 64, 128` 与 `H=16` 下 `T=16` 在 128 SMs 的 Split 表现）

### 命令

```bash
# [远程 GPU 实例] 对 split_sweep 套件扫描 splits = 1, 2, 4, 8, auto
cd /workspace/HyperMLA
.venv/bin/python benchmarks/run_benchmark.py \
  --backends sm80_orig \
  --suite split_sweep \
  --splits 1,2,4,8,auto \
  --modes cudagraph_warm,cudagraph_cold_l2 \
  --warmup 20 --repeat 50 --rounds 5 \
  --out-dir results/m3_sm89_baseline/split_sweep \
  | tee results/m3_sm89_baseline/split_sweep.log
```

### 预期输出与成功标准
- 退出码 `0`（预计耗时 1~2 分钟）。
- 生成 `results/m3_sm89_baseline/split_sweep/{env.json, results.json, results.csv, summary.md}`，其中 `Splits` 列清晰标注 `1 / 2 / 4 / 8 / auto(k)` 及 `Partial(us) / Merge(us)` 拆解。

### 失败处理
- 若单次耗时偏长，可降 `--repeat 30 --rounds 3`，但不改变 `splits` 集合。

---

## 10. PTX、CUBIN、SASS 导出

- **执行位置**：【远程 GPU 实例】(`/workspace/HyperMLA`)
- **是否必做**：**必做**

### 命令

```bash
# [远程 GPU 实例] 导出 5 个核心 SM80 变体在 sm_89 下的 PTX/CUBIN/SASS 与寄存器/SMEM/Spill 统计
cd /workspace/HyperMLA
bash profiling/dump_ptx_sass.sh results/m3_sm89_baseline/asm \
  | tee results/m3_sm89_baseline/asm_dump.log

# 顺手检查 FP4 冗余 load 在 sm_89 PTX 中的静态数量
grep -c "ld.global.nc.u32" \
  results/m3_sm89_baseline/asm/fp8_only_h16/*.ptx \
  results/m3_sm89_baseline/asm/fp8_fp4_h16/*.ptx \
  | tee results/m3_sm89_baseline/asm/ptx_ldg_counts.txt
```

### 预期输出与成功标准
- 生成 `fp8_only_h8`、`fp8_only_h16`、`fp8_fp4_h8`、`fp8_fp4_h16`、`merge` 五个子目录及 `.ptx/.cubin/.sass` 文件（架构后缀为 `sm_89`）。
- 生成 `results/m3_sm89_baseline/asm/resource_summary.txt`（含精确 `REG / STACK / LOCAL / SHARED`）与 `sass_inst_summary.txt`（明确为静态 SASS 指令数）。

### 失败处理
- 若报 `cuobjdump: command not found`：执行 `CUOBJDUMP_BIN=/usr/local/cuda/bin/cuobjdump bash profiling/dump_ptx_sass.sh results/m3_sm89_baseline/asm`。

---

## 11. NCU 精选指标采集

- **执行位置**：【远程 GPU 实例】(`/workspace/HyperMLA`)
- **是否必做**：
  - **必做**：`sm80_orig` 5 个核心诊断 Case（`fp8_h64_t16_k512`, `v41_h8_t4_k640`, `v41_h8_t32_k640`, `v41_h16_t16_k640`, `v41_h64_t32_k2176`），加 `--flush-l2` 模拟真实 Cold-L2 Decode 访存。
  - **可选**：`native_cuda` 在 `fp8_h64_t16_k512` 的对照 NCU 摘要，以及 `v41_h8_t64_k640` 在 `splits=1` vs `splits=auto` 下的对照。

### 命令

```bash
# [远程 GPU 实例] 必做：sm80_orig 核心 5 Case 精选诊断指标（CSV，Cold-L2）
cd /workspace/HyperMLA
bash profiling/run_ncu.sh results/m3_sm89_baseline/ncu \
  --mode summary \
  --backend sm80_orig \
  --cases fp8_h64_t16_k512,v41_h8_t4_k640,v41_h8_t32_k640,v41_h16_t16_k640,v41_h64_t32_k2176 \
  --splits auto \
  --flush-l2 \
  | tee results/m3_sm89_baseline/ncu_summary.log
```

```bash
# [远程 GPU 实例] 可选：补采 v41_h8_t64_k640 (auto vs splits=1) 与 native_cuda 对照
bash profiling/run_ncu.sh results/m3_sm89_baseline/ncu \
  --mode summary --backend sm80_orig --cases v41_h8_t64_k640 --splits auto --flush-l2
bash profiling/run_ncu.sh results/m3_sm89_baseline/ncu \
  --mode summary --backend sm80_orig --cases v41_h8_t64_k640 --splits 1 --flush-l2
bash profiling/run_ncu.sh results/m3_sm89_baseline/ncu \
  --mode summary --backend native_cuda --cases fp8_h64_t16_k512 --splits 1 --flush-l2
```

### 预期输出与成功标准
- 每个 Case 生成非空的 `results/m3_sm89_baseline/ncu/<case>_<backend>_s<splits>_metrics.csv`，且不含 `==ERROR==`。
- CSV 中只包含 `hypermla_profile/` NVTX 范围内的 `SparseMlaPartial`（及多 Split 时的 `SparseMlaMerge`），不含 L2 Flush 或 JIT 编译 Kernel。

### 失败处理
- 若某个指标名在当前 `ncu` 版本报 `Metric not found`：`ncu` 会在 CSV 中标明未知指标名，确认后仅剔除该单项并记录，不中断其他指标采集。

---

## 12. 完整 NCU Report 采集

- **执行位置**：【远程 GPU 实例】(`/workspace/HyperMLA`)
- **是否必做**：
  - **必做（至少 2 个代表性 Case）**：`v41_h8_t32_k640`（`head_rows=8` + 多 Split）与 `v41_h64_t32_k2176`（`head_rows=16` + 长 NVFP4）。
  - **可选**：`fp8_h64_t16_k512`（纯 MXFP8，供 M4 原生 FP8 转换评估）。

### 命令

```bash
# [远程 GPU 实例] 必做：采集 2 个核心 Case 的完整 --set detailed .ncu-rep（供本地 Nsight Compute UI 下钻 SASS Stall）
cd /workspace/HyperMLA
bash profiling/run_ncu.sh results/m3_sm89_baseline/ncu_full \
  --mode full \
  --backend sm80_orig \
  --cases v41_h8_t32_k640,v41_h64_t32_k2176 \
  --splits auto \
  --flush-l2 \
  | tee results/m3_sm89_baseline/ncu_full.log

# [远程 GPU 实例] 可选：纯 MXFP8 完整 report
bash profiling/run_ncu.sh results/m3_sm89_baseline/ncu_full \
  --mode full \
  --backend sm80_orig \
  --cases fp8_h64_t16_k512 \
  --splits auto \
  --flush-l2
```

### 预期输出与成功标准
- 生成 `results/m3_sm89_baseline/ncu_full/v41_h8_t32_k640_sm80_orig_sauto.ncu-rep` 与 `v41_h64_t32_k2176_sm80_orig_sauto.ncu-rep`（通常每个数 MB 至数十 MB）。
- 可用 `ncu --import results/m3_sm89_baseline/ncu_full/v41_h64_t32_k2176_sm80_orig_sauto.ncu-rep --page raw | head -n 30` 快速验证文件未损坏。

### 失败处理
- 若 `--set detailed` 单个 Case 超过 5 分钟，可改用单 Case 运行并保持 `--iters 1`（脚本已默认 `--iters 1`）。

---

## 13. 实验结果打包并下载至本地

- **执行位置**：先在【远程 GPU 实例】打包并生成校验码，再到【本地机器】`scp` 下载并校验解包。
- **是否必做**：**必做**

### 命令

```bash
# [远程 GPU 实例] 检查产出文件并打包（分两包：轻量文本/CSV/PTX/SASS 包 + 较大 .ncu-rep/.cubin 完整包，防止断传）
cd /workspace/HyperMLA/results
ls -lh m3_sm89_baseline/

# 完整打包整个 m3_sm89_baseline（含全部 json/csv/md/log/ptx/cubin/sass/ncu-rep）
tar -czf /workspace/m3_sm89_baseline.tar.gz m3_sm89_baseline
sha256sum /workspace/m3_sm89_baseline.tar.gz | tee /workspace/m3_sm89_baseline.tar.gz.sha256
ls -lh /workspace/m3_sm89_baseline.tar.gz
```

```bash
# [本地机器] 下载打包结果与 SHA256 校验文件
mkdir -p <LOCAL_DEST>
scp -P <VAST_PORT> \
  <VAST_USER>@<VAST_IP>:/workspace/m3_sm89_baseline.tar.gz \
  <VAST_USER>@<VAST_IP>:/workspace/m3_sm89_baseline.tar.gz.sha256 \
  <LOCAL_DEST>/

# [本地机器] 校验完整性并解包
cd <LOCAL_DEST>
sha256sum -c m3_sm89_baseline.tar.gz.sha256
tar -xzf m3_sm89_baseline.tar.gz
find m3_sm89_baseline -maxdepth 3 -type f | sort
```

### 预期输出与成功标准
- `sha256sum -c` 输出 **`m3_sm89_baseline.tar.gz: OK`**。
- 本地解包后确认以下 7 类核心产物全部存在且非空：
  1. `env_check.json`（确认 `is_target_sm89: true`, `ncu_permission: OK`）
  2. `pytest_sm89.log`（确认 `106 passed`）
  3. `bench_main/{env.json, results.json, results.csv, summary.md}`
  4. `split_sweep/{env.json, results.json, results.csv, summary.md}`
  5. `asm/{resource_summary.txt, sass_inst_summary.txt, ptx_ldg_counts.txt}` 及 5 个变体的 `.ptx/.cubin/.sass`
  6. `ncu/*_metrics.csv`（至少 5 个核心 Case）
  7. `ncu_full/*.ncu-rep`（至少 2 个核心 Case）

### 失败处理
- 若 `scp` 中断或较慢，使用断点续传：`rsync -avP -e "ssh -p <VAST_PORT>" <VAST_USER>@<VAST_IP>:/workspace/m3_sm89_baseline.tar.gz <LOCAL_DEST>/`。

---

## 14. 确认实验产物完整后结束 GPU 租用

- **执行位置**：先在【本地机器】二次核验，再在【远程 GPU 实例】清理，最后在 Vast.ai 控制台释放实例。
- **是否必做**：**必做**

### 命令

```bash
# [本地机器] 二次核验关键摘要可读且 .ncu-rep 可被本地 ncu 打开
head -n 30 <LOCAL_DEST>/m3_sm89_baseline/bench_main/summary.md
cat <LOCAL_DEST>/m3_sm89_baseline/asm/resource_summary.txt
cat <LOCAL_DEST>/m3_sm89_baseline/asm/sass_inst_summary.txt
ncu --import <LOCAL_DEST>/m3_sm89_baseline/ncu_full/v41_h64_t32_k2176_sm80_orig_sauto.ncu-rep --page raw | head -n 20
```

```bash
# [远程 GPU 实例] 清理仓库与历史记录（防止私有代码残留）后退出 SSH
rm -rf /workspace/HyperMLA /workspace/m3_sm89_baseline.tar.gz*
history -c || true
exit
```

### 释放确认清单
1. 本地 `m3_sm89_baseline` 7 类核心产物校验无误。
2. 在 Vast.ai 网页控制台对目标 RTX 4090 实例点击 **Destroy**（**不是仅 Stop**，Stop 仍可能收取存储费）。
3. 刷新 Vast.ai Console，确认实例已消失且计费已停止。
