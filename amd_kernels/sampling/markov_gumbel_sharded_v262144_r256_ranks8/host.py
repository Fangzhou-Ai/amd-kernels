# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Communicator, workspace and entry of the vocabulary-sharded Markov draft chain (8 ranks, one launch per step)."""

import functools

import torch

from amd_kernels.common.rank8_comm import Rank8Comm
from amd_kernels.common.tensor_shim import _run_compiled
from amd_kernels.warm_up import entry

from . import kernel as _kernel
from .reference import RANK, V, VS

NMAX = _kernel.NMAX


class ShardedMarkovComm:
    """Peer blocks, epoch counter and workspace of one 8-rank group: a collective, build it on every rank before graph
    capture and call ``markov_gumbel_sharded`` on every rank in the same order."""

    def __init__(self, rank: int, group, device):
        self.rank = rank
        self.comm = Rank8Comm(rank, group, device, _kernel.BLOCK_BYTES, counters=16)
        self.device = self.comm.device
        self.ws = torch.zeros(_kernel.WORKSPACE_BYTES, dtype=torch.uint8, device=self.device)


def make_comm(rank: int, group, device) -> ShardedMarkovComm:
    return ShardedMarkovComm(rank, group, device)


@functools.cache
def _exe(mf: int):
    return _kernel.compile_markov_step(mf)


def _markov_gumbel_sharded(comm: ShardedMarkovComm, base, w1, w2_shard, anchor, idx_mapping, sample_pos, temperature,
                           seed, cache, out):
    n, k = sample_pos.shape
    dev = base.device
    assert base.dtype == torch.bfloat16 and base.shape == (n * k, VS) and base.is_contiguous()
    assert w1.dtype == torch.bfloat16 and w1.shape == (V, RANK) and w1.is_contiguous()
    assert w2_shard.dtype == torch.bfloat16 and w2_shard.shape == (VS, RANK) and w2_shard.is_contiguous()
    assert anchor.dtype == torch.int64 and anchor.shape == (n,) and anchor.is_contiguous()
    assert idx_mapping.dtype == torch.int32 and sample_pos.dtype == torch.int64 and sample_pos.is_contiguous()
    assert temperature.dtype == torch.float32 and seed.dtype == torch.int64
    assert cache.dtype == torch.bfloat16 and cache.dim() == 3 and cache.shape[1:] == (k, VS) and cache.is_contiguous()
    assert out.dtype == torch.int64 and out.shape == (n, k) and out.is_contiguous()
    assert 1 <= n <= NMAX and dev == comm.device
    exe = _exe(1 if n <= 16 else 2)
    c = comm.comm
    stream = torch.cuda.current_stream(dev)
    for s in range(k):
        prev, stride = (anchor, 1) if s == 0 else (out[:, s - 1], k)
        _run_compiled(exe, base.data_ptr(), w1.data_ptr(), w2_shard.data_ptr(), prev.data_ptr(), stride,
                      idx_mapping.data_ptr(), sample_pos.data_ptr(), temperature.data_ptr(), seed.data_ptr(),
                      cache.data_ptr(), out.data_ptr(), comm.ws.data_ptr(), c.ctr.data_ptr(), n, k, s, comm.rank,
                      *c.rot, stream)
    return out


def _mode(comm, base, *args, **kwargs):
    return 1 if args[4].shape[0] <= 16 else 2


def _inputs(mode, n, comm, base, w1, w2_shard, anchor, idx_mapping, sample_pos, temperature, seed, cache, out):
    rows = 16 * mode
    dev = base.device
    z = torch.zeros
    return (comm, z(rows, VS, dtype=torch.bfloat16, device=dev), w1, w2_shard, z(rows, dtype=torch.int64, device=dev),
            z(rows, dtype=torch.int32, device=dev), z(rows, 1, dtype=torch.int64, device=dev), temperature, seed,
            z(1, 1, VS, dtype=torch.bfloat16, device=dev), z(rows, 1, dtype=torch.int64, device=dev)), {}


markov_gumbel_sharded = entry("sampling/markov_gumbel_sharded_v262144_r256_ranks8", mode=_mode,
                              sizes=lambda mode: (1,), inputs=_inputs)(_markov_gumbel_sharded)
markov_gumbel_sharded.__doc__ = """The k Markov draft steps over the 8 vocabulary shards (``reference.py``), a
collective of the 8 ranks of ``comm``: ``base`` bf16 [n k, 32768] (this rank's shard of the draft lm_head output, rows
(request, step)), ``w1`` bf16 [262144, 256] (replicated), ``w2_shard`` bf16 [32768, 256] (this rank's rows of
``markov_w2``), int64 ``anchor`` [n], int32 ``idx_mapping`` [n], int64 ``sample_pos`` [n, k], fp32 ``temperature`` [R],
int64 ``seed`` [R]; writes this rank's cache shard ``cache`` bf16 [R, k, 32768] and the draft tokens ``out`` int64
[n, k] (the same on every rank). n <= 32. CUDA-graph safe; k launches."""
