# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile cache + launch of the verify attention (partials + combine)."""

import functools

import numpy as np
import torch

from . import combine as _combine
from . import kernel as _kernel


def _run_compiled(exe, *args):
    import flydsl.compiler as flyc

    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


STAGES = 4
STALE = 1


@functools.cache
def _get_kernel(ql, block_size, stages, stale):
    return _kernel.compile_verify(ql, block_size, stages, bool(stale))


@functools.cache
def _get_combine(ql, dg):
    return _combine.compile_combine(ql, dg)


COMBINE_DG = 0


def combine_dg(num_reqs):
    if COMBINE_DG:
        return COMBINE_DG
    return 1 if num_reqs <= 4 else (2 if num_reqs <= 16 else 8)


@functools.cache
def _cu_count(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


@functools.cache
def _part_buffer(device, numel):
    return torch.empty(numel, dtype=torch.float32, device=device)


def grid_size(num_reqs, cus):
    return cus


def verify_fp8kv(q, kv_cache, block_table, seq_lens, ql, sm_scale, k_scale, v_scale, output, grid=None):
    """Request r's rows r ql .. r ql + ql are the last positions of its sequence; row p sees keys k <= p."""
    rows, num_heads, head_dim = q.shape
    num_reqs = seq_lens.shape[0]
    if num_reqs == 0:
        return
    assert num_reqs <= _kernel.MAX_REQS and rows == num_reqs * ql
    assert q.is_contiguous() and output.is_contiguous()
    num_kv_heads, block_size = kv_cache.shape[1], kv_cache.shape[2]
    assert kv_cache.shape[3] == 2 * _kernel.D and kv_cache.stride(2) == 2 * _kernel.D and kv_cache.stride(3) == 1
    G = grid or grid_size(num_reqs, _cu_count(q.device))
    pf = _kernel.part_floats(ql)
    part = _part_buffer(q.device, (G + _kernel.MAX_REQS) * pf * num_kv_heads)
    c = float(np.float32(sm_scale) * np.float32(_kernel.LOG2E))
    stream = torch.cuda.current_stream(q.device)
    _run_compiled(
        _get_kernel(ql, block_size, STAGES, STALE),
        q.data_ptr(), kv_cache.data_ptr(), block_table.data_ptr(), seq_lens.data_ptr(), k_scale.data_ptr(),
        part.data_ptr(), part.numel() * 4, num_reqs, G, num_heads, num_kv_heads, block_table.stride(0),
        kv_cache.stride(0), kv_cache.stride(1), c, stream,
    )
    _run_compiled(
        _get_combine(ql, combine_dg(num_reqs)),
        seq_lens.data_ptr(), v_scale.data_ptr(), part.data_ptr(), part.numel() * 4, output.data_ptr(), num_reqs, G,
        num_heads, num_kv_heads, stream,
    )
