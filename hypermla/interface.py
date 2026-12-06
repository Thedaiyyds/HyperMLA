import torch
import math
from . import _C


def sparse_decode(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:

    # 1. Calculate default softmax scale
    if softmax_scale is None:
        softmax_scale = 1 / math.sqrt(q.shape[-1])
    # 2. Call C++ extension and return results
    return _C.sparse_decode(
        q,
        kv_cache,
        indices,
        softmax_scale
    )