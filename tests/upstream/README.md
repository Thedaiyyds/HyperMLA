# FlashMLA Sparse Decode 测试基础设施

源码取自 DeepSeek FlashMLA 的固定提交 `395cb3afbb331fef7b1b21e9340861b9436b42d8`。版权和 MIT 许可见 [LICENSE](LICENSE)。[上游测试目录](https://github.com/deepseek-ai/FlashMLA/tree/395cb3afbb331fef7b1b21e9340861b9436b42d8/tests)

| 本地文件 | 上游复用范围 |
| --- | --- |
| `ref.py` | 完整复制。仅调整 `lib` 的导入。 |
| `quant.py` | 完整复制。仅调整 `kernelkit` 的导入。包含 V4.1 FP8/FP4 打包、反量化及逻辑到物理 KV 索引转换。 |
| `lib.py` | 复制数据类、`_randperm_batch`、`generate_testcase`、`generate_testcase_for_decode`。移除官方扩展调用、架构筛选和性能统计入口。序列长度跟随 query 的设备，兼容旧版 PyTorch 的设备上下文。 |
| `sparse_decode.py` | 原样复制上游 `test-sparse-decode.py` 的 `gen_testcase`。将运行入口改为接收 Kernel callable，并保留官方 `out`、`lse` 比较调用和阈值。 |
| `kernelkit/` | 原样复制 `compare.py`、`generate.py`、`utils.py`。保留 `platform.py` 的 Ascend 检测，改用 PyTorch 判断 CUDA 是否可用。包入口只导出此处所需函数。 |

## 冒烟验证

从仓库根目录运行。项目需要支持 `float8_e4m3fn` 和 `float8_e8m0fnu` 相关操作的 PyTorch，以及上游随机种子函数使用的 NumPy。冒烟测试使用 pytest。

```bash
OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q -rs
```

测试覆盖 FP8/FP4 的字节打包与反量化、代表性官方用例的数据生成及 Reference，并用 Python 张量输出验证比较器的通过和拒绝路径。CUDA 可用时，同一组检查也在 `cuda:0` 上运行。

## 接入 HyperMLA Kernel

从 `gen_testcase()` 选择当前 Kernel 已支持的官方用例，使用 `raw.to_test_param()` 转换，然后调用 `check_sparse_decode(p, kernel, device="cuda:0")`。函数返回布尔值，可直接用于测试断言。用例表也保留了上游性能用例的参数，`check_sparse_decode` 对每个传入用例只调用 Kernel 一次。

`kernel(p, t)` 接收 `TestParam` 和 `TestcaseForDecode`。调用 CUDA 实现时传入以下数据。

- BF16 query `t.q`、`t.sm_scale` 和可选的 `t.attn_sink`。
- 主缓存 `t.kv_scope.get_kvcache_for_flash_mla()`、物理索引 `t.kv_scope.indices_in_kvcache` 和可选的 `t.kv_scope.topk_length`。有 `t.extra_kv_scope` 时，同样传入额外缓存的数据。
- 返回 BF16 `out`，形状为 `[b, s_q, h_q, d_v]`，以及 FP32 `lse`，形状为 `[b, h_q, s_q]`。Reference 使用同一用例中已经反量化的 `blocked_k`。

入口使用官方生成器的 BF16 默认 dtype，并在调用结束后恢复。设定 `p.seed` 可复现单个用例，默认值 `-1` 按上游递增分配。生成器沿用上游行为，会在 `p.decode` 上补齐省略的额外缓存长度和块大小。
