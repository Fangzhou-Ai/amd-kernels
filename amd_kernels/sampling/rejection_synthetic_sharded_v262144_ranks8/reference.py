# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The contract of ``rejection_sample_sharded``: vLLM's ``rejection_sample`` for ``rejection_sample_method=synthetic``
(replicated bf16 draft-logits cache, no watermark, block verification or FLy window) over a vocabulary of 262144 held
as 8 shards of 32768 columns, one per rank, as the TP8 lm_head writes them; every rank returns the same tokens.

Inputs per rank: ``logits`` bf16 [M, 32768], this rank's vocabulary shard (columns [32768 rank, 32768 (rank + 1)))
of the raw lm_head output (no temperature, no mask); ``draft_logits`` bf16 [R, S, Vd] with Vd = 262144 (the
replicated Markov-sampler cache, pre-temperature) or Vd = 32768 (a cache that holds only this rank's columns);
``draft_sampled`` int64 [M] (row i + 1 of a request is the draft token of row i, < 0: a placeholder, always rejected),
``pos`` int64 [M], ``cu_num_logits`` int32 [B + 1] (request b owns rows [cu[b], cu[b + 1]), at most S + 1 of them),
``idx_mapping`` int32 [B] (request state), ``temperature`` / ``draft_temperature`` fp32 [R], ``seed`` int64 [R],
``rates`` fp32 [S] (conditional acceptance rates).

Per request with n = cu[b + 1] - cu[b] rows, step j = 0 .. n - 2 in order:
1. ``u = max(philox(seed, pos[cu[b] + j]), 2^-31)``: Triton's ``tl.rand`` (Philox 4x32-10).
2. accept iff the draft token of step j is >= 0 and ``u < rates[j]``; stop at the first rejection (``acc`` = the
   accepted count).
3. Row ``cu[b] + acc`` gets one token. Temperature 0: the lowest-id argmax of the target row. Otherwise the argmax of
   ``residual + gumbel``: ``residual`` is the target row / T for the bonus row (acc = n - 1) or a placeholder draft,
   else ``log p + log1p_neg_stable(q / p)`` where ``q < p`` and -inf elsewhere, with ``log p = t / T - lse(t / T)``,
   ``log q = d / Td - lse(d / Td)`` over the full vocabulary (d = draft row (slot, acc)); ``gumbel =
   -log(-log1p_neg_stable(u'))`` with u' the fp32 murmur3 uniform of (seed, pos[cu[b] + acc], vocab id). Ties take
   the lowest id; a row with no finite value takes id 0.
Output (identical on every rank): ``sampled`` int64 [B, S + 1] (the accepted draft tokens, the resampled token at
``acc``, -1 after) and ``num_sampled`` int32 [B] = ``acc + 1``.

The reference works in fp64 over the full bf16 rows; the kernel's fp32 sums, exp and log differ in the last bits, so
an argmax can differ only where its top-2 gap is tiny: ``margin`` fp32 [B] is that gap (the acceptance test is
exact: the kernel's Philox draw is bit-exact), and tests compare tokens where it exceeds 1e-3.
"""
import numpy as np
import torch

from amd_kernels.sampling.rejection_standard_v129280_s5.reference import (
    _argmax_lowest, _log1p_neg_stable, _top_gap, gumbel_noise, philox_uniform,
)

V = 262144
WORLD = 8
VS = V // WORLD
_M64 = (1 << 64) - 1


def rejection_sample_sharded_reference(logits, draft_logits, draft_sampled, pos, cu_num_logits, idx_mapping,
                                       temperature, draft_temperature, seed, rates):
    """(sampled int64 [B, S + 1], num_sampled int32 [B], margin fp32 [B]) of the module's contract; ``logits`` is the
    full bf16 [M, 262144] (the 8 shards side by side), ``draft_logits`` the full-vocabulary cache."""
    b = idx_mapping.shape[0]
    s = draft_logits.shape[1]
    assert logits.shape[1] == V and draft_logits.shape[2] == V
    dev = logits.device
    sampled = torch.full((b, s + 1), -1, dtype=torch.int64)
    num_sampled = torch.zeros(b, dtype=torch.int32)
    margin = torch.full((b,), float("inf"), dtype=torch.float32)
    ds, ps, cu = draft_sampled.cpu().tolist(), pos.cpu().tolist(), cu_num_logits.cpu().tolist()
    cols = torch.arange(V, device=dev)
    for r in range(b):
        slot = int(idx_mapping[r])
        temp, dtemp = float(temperature[slot]), float(draft_temperature[slot])
        sd = int(seed[slot]) & _M64
        base, n = cu[r], cu[r + 1] - cu[r]
        acc = 0
        for j in range(n - 1):
            u = philox_uniform(sd, ps[base + j])
            if not (ds[base + j + 1] >= 0 and u < float(rates[j])):
                break
            acc += 1
        t = logits[base + acc].double()
        if temp != 0.0:
            t = (logits[base + acc].float() / torch.tensor(temp, dtype=torch.float32, device=dev)).double()
        bonus = acc == n - 1
        tok = -1 if bonus else ds[base + acc + 1]
        if temp == 0.0:
            token = _argmax_lowest(t)
            margin[r] = _top_gap(t)
        else:
            if bonus or tok < 0:
                res = t
            else:
                lp_t = t - torch.logsumexp(t, 0)
                d = draft_logits[slot, acc].double() / float(np.float32(dtemp))
                lp_d = d - torch.logsumexp(d, 0)
                ratio = torch.exp(lp_d - lp_t)
                res = torch.where(ratio < 1.0, lp_t + _log1p_neg_stable(ratio), torch.full_like(t, float("-inf")))
            val = res + gumbel_noise(sd, ps[base + acc], cols)
            token = _argmax_lowest(val) if torch.isfinite(val.max()) else 0
            margin[r] = _top_gap(val) if torch.isfinite(val.max()) else float("inf")
        sampled[r, :acc] = torch.tensor(ds[base + 1:base + 1 + acc], dtype=torch.int64)
        sampled[r, acc] = token
        num_sampled[r] = acc + 1
    return sampled, num_sampled, margin
