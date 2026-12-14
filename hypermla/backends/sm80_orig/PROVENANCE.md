# Upstream Provenance: vLLM SM80 Sparse MLA Baseline (`sm80_orig`)

## Upstream Source

- **Repository**: `https://github.com/vllm-project/vllm`
- **Pinned Commit**: `aa151b40925e42a20c79475660c3d84555687af9`
- **License**: Apache-2.0 (see [LICENSE](LICENSE) in this directory)
- **Role in HyperMLA**: Frozen SM80 original baseline for correctness verification, performance benchmarking, and ablation comparisons. **Do not apply performance optimizations or kernel math changes here.**

## Copied Files

| Local Path | Upstream Path | Modifications |
| --- | --- | --- |
| `hypermla/backends/sm80_orig/codecs.py` | `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/codecs.py` | Verbatim copy (0 lines changed) |
| `hypermla/backends/sm80_orig/sparse_mla.py` | `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/sparse_mla.py` | 1-line import change only (see diff below) |
| `hypermla/backends/sm80_orig/_stream.py` | `vllm/models/common/ops/moe_tail_fusion/primitives.py` (`current_cu_stream`) | Standalone 2-line helper extracted to remove `vllm` package dependency |
| `hypermla/backends/sm80_orig/LICENSE` | `LICENSE` | Verbatim copy |
| `hypermla/reference/ampere_ref.py` | `tests/models/deepseek_v41/nvidia/specialized_decode/ampere/reference.py` | Verbatim copy (0 lines changed) |
| `hypermla/reference/LICENSE` | `LICENSE` | Verbatim copy |

## Adaptation Diff (`sparse_mla.py`)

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

No changes were made to kernel math, thread/CTA mapping, MMA instructions, shared memory layout, dequantization, online softmax, or split heuristic.
