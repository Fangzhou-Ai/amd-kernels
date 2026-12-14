# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile cache, split plan and launch of the draft-block bf16 sliding-window attention."""

import functools

import numpy as np
import torch

from . import kernel as _kernel

MAX_QL = 8
MAX_SPLITS = 32
MAX_REQS = 256


def _run(exe, *args):
    import flydsl.compiler as flyc

    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


@functools.cache
def _main(ql, splits, window, causal, block_size):
    return _kernel.compile_main(ql, splits, window, causal, block_size)


@functools.cache
def _combine(ql, splits):
    return _kernel.compile_combine(ql, splits)


@functools.cache
def _partials(device: torch.device) -> torch.Tensor:
    """Split partials, allocated on first use (the warm-up) so that graph capture records no allocation."""
    qt = (MAX_QL + 1) // 2
    return torch.empty(MAX_REQS * MAX_SPLITS * qt * (_kernel.NDT + 1) * 64 * 4, dtype=torch.float32, device=device)


@functools.cache
def _cu_count(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def plan_splits(num_reqs: int, cus: int = 256) -> int:
    """Workgroups per request: a power of two, at most one round of CUs (one workgroup per CU) and at most 32 (the
    combine's cost grows with the split count). Graph-timed sweep: benchmark_draft_block.py --sweep."""
    per = max(1, cus // max(num_reqs, 1))
    return int(min(MAX_SPLITS, 1 << (per.bit_length() - 1)))


def min_splits(window: int) -> int:
    """A wave looks up the pages of at most 128 chunks (two per lane)."""
    chunks = -(-(window + MAX_QL) // _kernel.CH) + 1
    return -(-chunks // (_kernel.NW * 128))


def swa_draft_block_bf16kv(
    q: torch.Tensor,  # [reqs * ql, 8, 128] bf16
    kv_cache: torch.Tensor,  # [pages, 1, block_size, 256] bf16 (K then V per token)
    block_table: torch.Tensor,  # [reqs, max_blocks] int32
    seq_lens: torch.Tensor,  # [reqs] int32
    ql: int,
    sm_scale: float,
    window: int,
    causal: bool,
    output: torch.Tensor,  # [reqs * ql, 8, 128] bf16
    splits: int | None = None,
) -> None:
    """Request r's ``ql`` rows ``r * ql ..`` are the last positions of its sequence; row p sees keys
    ``p - window < k <= p`` (causal; else ``< seq_len``). Requests with ``seq_len < ql`` write nothing."""
    num_reqs = seq_lens.shape[0]
    assert q.dtype == torch.bfloat16 and q.is_contiguous() and q.shape[1:] == (8, 128)
    assert kv_cache.dtype == torch.bfloat16 and kv_cache.shape[1] == 1 and kv_cache.shape[3] == 256
    assert kv_cache.stride(2) == 256 and kv_cache.stride(3) == 1
    assert block_table.dtype == torch.int32 and seq_lens.dtype == torch.int32
    assert 1 <= ql <= MAX_QL and num_reqs <= MAX_REQS and output.is_contiguous()
    if splits is None:
        splits = plan_splits(num_reqs, _cu_count(q.device))
    splits = max(splits, min_splits(window))
    c = float(np.float32(sm_scale) * np.float32(_kernel.LOG2E))
    part = _partials(q.device)
    stream = torch.cuda.current_stream(q.device)
    _run(_main(ql, splits, window, causal, kv_cache.shape[2]), num_reqs, block_table.stride(0),
         kv_cache.stride(0) * 2, seq_lens.data_ptr(), block_table.data_ptr(), q.data_ptr(), kv_cache.data_ptr(),
         output.data_ptr(), part.data_ptr(), c, num_reqs * splits, stream)
    if splits > 1:
        qt = (ql + 1) // 2
        _run(_combine(ql, splits), num_reqs, seq_lens.data_ptr(), part.data_ptr(), output.data_ptr(),
             num_reqs * qt * _kernel.NDT, stream)


def warmup_swa_draft_block_bf16kv(device: torch.device, ql: int, window: int, block_size: int, max_reqs: int,
                             causal: bool = True) -> None:
    """Compile and run every split variant up to ``max_reqs`` requests (before graph capture) and allocate the
    partials."""
    cus = _cu_count(device)
    splits = sorted({plan_splits(n, cus) for n in range(1, max_reqs + 1)})
    q = torch.zeros(ql, 8, 128, dtype=torch.bfloat16, device=device)
    kv = torch.zeros(2, 1, block_size, 256, dtype=torch.bfloat16, device=device)
    bt = torch.zeros(1, 1, dtype=torch.int32, device=device)
    sl = torch.full((1,), ql, dtype=torch.int32, device=device)
    out = torch.empty_like(q)
    for s in splits:
        swa_draft_block_bf16kv(q, kv, bt, sl, ql, 1.0, window, causal, out, splits=s)
    torch.cuda.synchronize(device)
