# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile cache, launch plan and launch of the bf16-KV sliding-window verify attention."""

import functools

import numpy as np
import torch

from . import kernel as _kernel
from .device import initialize_xcd_topology, on_gfx950

MAX_QL = 9
# scratch for the split partials: (request, KV head, column group) x split x tile workgroup rows
MAX_PART_ROWS = 4096


def _run_compiled(exe, *args):
    import flydsl.compiler as flyc

    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


@functools.cache
def _get_kernel(ql, splits, window, causal, block_size, cg, waves, xcds, timing=0):
    return _kernel.compile_swa_decode_bf16kv(ql, splits, window, causal, block_size, cg, waves, xcds, timing)


@functools.cache
def _buffers(device):
    part = torch.empty(MAX_PART_ROWS * _kernel.PART_U * 64 * 4, dtype=torch.float32, device=device)
    return part, torch.zeros(MAX_PART_ROWS, dtype=torch.int32, device=device)


@functools.cache
def _cu_count(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def plan(num_reqs: int, ql: int, window: int) -> tuple[int, int, int]:
    """(splits, column tiles per workgroup, waves) of a launch: graph-timed on MI355X, 7 and 9 rows, window 512,
    1..32 requests (kernels/attn-swa/logs/bench_verify_sweep.log)."""
    if num_reqs <= 16:
        return 3, 1, 4
    if num_reqs <= 24:
        return 2, 1, 4
    return 2, 2, 4


def swa_decode_bf16kv(q, kv_cache, block_table, seq_lens, query_start_loc, max_query_len, sm_scale, window, causal,
                      output, splits=None, cg=None, waves=None, xcd_count=None, timing=0):
    """Request r's rows ``query_start_loc[r] .. [r + 1]`` (at most ``max_query_len`` <= 9) are the last positions of
    its sequence; row p sees keys ``p - window < k <= p`` (non-causal: ``k < seq_len``). ``q``/``output``
    [rows, H, 128] bf16, ``kv_cache`` [pages, Hkv, page, 256] bf16 (K then V per token)."""
    rows, num_heads, _ = q.shape
    num_reqs = seq_lens.shape[0]
    if rows == 0 or num_reqs == 0:
        return
    num_kv_heads, block_size = kv_cache.shape[1], kv_cache.shape[2]
    ps, pc, pw = plan(num_reqs, max_query_len, window)
    splits = ps if splits is None else splits
    cg = pc if cg is None else cg
    waves = pw if waves is None else waves
    if xcd_count is None:
        xcd_count = initialize_xcd_topology()
    xcds = xcd_count if xcd_count and xcd_count > 1 else 0
    nt = (max_query_len * _kernel.HG + 15) // 16
    ncg = (nt + cg - 1) // cg
    group = xcds if xcds else 1
    grid_groups = -(-(num_reqs * ncg) // group) * group
    part, cnt = _buffers(q.device)
    assert grid_groups * num_kv_heads * splits * cg <= MAX_PART_ROWS or splits == 1
    c = float(np.float32(sm_scale) * np.float32(_kernel.LOG2E))
    exe = _get_kernel(max_query_len, splits, window, causal, block_size, cg, waves, xcds, timing)
    _run_compiled(exe, q.data_ptr(), kv_cache.data_ptr(), block_table.data_ptr(), seq_lens.data_ptr(),
                  query_start_loc.data_ptr(), output.data_ptr(), part.data_ptr(), cnt.data_ptr(), part.numel() * 4,
                  num_reqs, rows, num_heads, num_kv_heads, block_table.stride(0), kv_cache.stride(0) * 2,
                  kv_cache.stride(1) * 2, c, grid_groups * splits, torch.cuda.current_stream(q.device))
