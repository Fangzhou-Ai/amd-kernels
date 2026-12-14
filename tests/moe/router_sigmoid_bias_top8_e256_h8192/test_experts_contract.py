# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The router's sort and MXFP8 rows are the inputs of ``moe/mxfp4_relu2_norm_h8192_i4096_e32_top8``: its launches on
them give the same bits as the experts' own path (bf16 rows, its own sort and quant) on the router's top-8."""
import pytest
import torch

from amd_kernels.common.tensor_shim import _run_compiled
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import ExpertWeights, host as eh, mxfp4_experts
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.kernel import (I, compile_combine, compile_experts,
                                                                           compile_gemm2, max_blocks)
from amd_kernels.moe.router_sigmoid_bias_top8_e256_h8192 import router_sigmoid_bias_top8_e256_h8192, shuffle_weight

from ..mxfp4_relu2_norm_h8192_i4096_e32_top8.workload import EPS, make_experts, make_norm_scale
from .test_router import SCALE, make_x, require_gfx950

EOFF = 96


@pytest.fixture(scope="module")
def setup():
    require_gfx950()
    g = torch.Generator(device="cuda").manual_seed(7)
    w = (torch.randn(256, 8192, device="cuda", generator=g) * 0.02).bfloat16()
    bias = (torch.randn(256, device="cuda", generator=g) * 0.05).float()
    return shuffle_weight(w), bias, ExpertWeights.from_row_major(*make_experts()), make_norm_scale()


def experts_on_routing(r, w, ns, n):
    """The experts' launches fed with the router's outputs (no sort, no quant launch)."""
    dev = r.codes.device
    if n <= eh.MAX_TOKENS:
        bm, kw, pf1, ni, nb1, tn, pf2, nb2, hot, nwv, cw = eh.config_for(n)
        assert bm == r.block_m
        rows = r.ids.numel()
        q = torch.empty(rows * I, dtype=torch.uint8, device=dev)
        s = torch.empty(rows * (I // 32), dtype=torch.uint8, device=dev)
        slots = torch.empty(n * 8 * 8192, dtype=torch.bfloat16, device=dev)
        out = torch.empty(n, 8192, dtype=torch.bfloat16, device=dev)
        exe = compile_experts(bm=bm, kw=kw, pf1=pf1, ni=ni, nb1=nb1, tn2=tn, pf2=pf2, nb2=nb2, hot=bool(hot & 1), nwv=nwv,
                              cw=cw, ne=w.n_experts, hot1=bool(hot & 2))
        _run_compiled(exe, r.codes.view(-1), r.scales.view(-1), w.w1.view(-1), w.w1_scale.view(-1), q, s, w.w2.view(-1),
                      w.w2_scale.view(-1), slots, out.view(-1), r.topk_ids.view(-1), r.topk_weights.view(-1), ns.view(-1),
                      r.ids, r.weights, r.block_experts, r.num_valid, eh.ready_counters(dev), n, rows,
                      max_blocks(n, bm, w.n_experts), eh._eps_bits(EPS), EOFF, torch.cuda.current_stream())
        return out
    bm, kw, pf1, ni, nb1, tn, pf2, nb2, hot, nwv, cthreads = eh.LARGE_CONFIG
    assert bm == r.block_m
    q, s = eh.gemm1_relu2_quant(r.codes, r.scales, w, r.ids, r.block_experts, r.num_valid, bm=bm, kw=kw, pf=pf1,
                                rows=r.ids.numel(), ni=ni, nbuf=nb1, nwv=nwv, hot=bool(hot & 2))
    slots = torch.empty((n, 8, 8192), dtype=torch.bfloat16, device=dev)
    _run_compiled(compile_gemm2(tn=tn, bm=bm, pf=pf2, nbuf=nb2, hot=bool(hot & 1), nwv=nwv, ne=w.n_experts), q, s,
                  w.w2.view(-1), w.w2_scale.view(-1), slots.view(-1), r.ids, r.weights, r.block_experts, r.num_valid, n,
                  q.numel() // I, max_blocks(n, bm, w.n_experts), torch.cuda.current_stream())
    out = torch.empty(n, 8192, dtype=torch.bfloat16, device=dev)
    local = r.topk_ids - EOFF
    _run_compiled(compile_combine(ne=w.n_experts, threads=cthreads), local.view(-1), r.topk_weights.view(-1),
                  ns.view(-1), slots.view(-1), out.view(-1), n, eh._eps_bits(EPS), torch.cuda.current_stream())
    return out


@pytest.mark.parametrize("n", (7, 72, 144, 288, 1024, 2048))
def test_experts_take_the_routing(setup, n):
    ws, bias, w, ns = setup
    x = make_x(n, 11)
    r = router_sigmoid_bias_top8_e256_h8192(x, ws, bias, SCALE, expert_offset=EOFF)
    got = experts_on_routing(r, w, ns, n)
    want = mxfp4_experts(x, None, w, r.topk_weights, r.topk_ids, ns, EPS, expert_offset=EOFF)
    torch.cuda.synchronize()
    assert torch.equal(got, want)
