# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Extracted from vllm/models/common/ops/moe_tail_fusion/primitives.py
# at vllm-project/vllm@aa151b40925e42a20c79475660c3d84555687af9.
"""Minimal CUDA stream helper to run the upstream SM80 Sparse MLA kernel
without importing vLLM."""

import cuda.bindings.driver as cuda
import torch


def current_cu_stream() -> cuda.CUstream:
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)
