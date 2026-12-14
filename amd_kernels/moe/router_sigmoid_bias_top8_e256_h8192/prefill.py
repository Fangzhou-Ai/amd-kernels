# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Prefill routing launch: one workgroup per 64 rows computes the router logits of all 256 experts (bf16 MFMA, fp32),
the MXFP8 quant of its rows, the top-8 and the tile's local expert counts (``sort.compile_scatter``'s table).

K loop: the 64-row activation tile goes HBM -> LDS by asynchronous ``buffer_load ... lds`` into a ring of ``R`` slots
of one 64-K block (the swizzled fragment layout of ``router_sigmoid_bias_top16_e896_h7168``); wave w owns experts
64 w .. 64 w + 63 and loads their weight fragments straight into VGPRs (``P`` blocks ahead, L2 hits: every workgroup
streams the same 4 MB). Per block a wave issues its 2 DMAs and 8 weight loads, so ``vmcnt`` 10 covers the block it
consumes; past the last block the loads repeat block 127 into dead slots, so the loop has no tail. Wave w quantizes
row fragment w from the operand registers it already holds (32-column groups = one MFMA K step over the 4 lane
groups).

Epilogue: the logits go to LDS (row stride 260 words); 4 lanes per row each keep a sorted top-8 of 64 experts
(choice descending, a strict compare keeps the lower id first on equal choices), two bitonic merges with the xor-1
and xor-2 lanes give all 4 the row's top-8; the weights re-read the 8 logits, so the sigmoid is the selection's.
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ods
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher

from .reference import E, H, NE, TOPK

BM = 64
NB = H // 64
R = 8  # activation ring slots (64-K blocks)
SLOT = 4 * 2048
P = 2  # weight blocks in flight beyond the one consumed (also the loop unroll)
PER = 2 + 8  # VMEM ops a wave issues per block
LS = 260  # logits row stride (words)
LDS_BYTES = max(R * SLOT, BM * LS * 4)
NEG_LOG2E = -1.44269504088896340736
NT_LOAD = 2  # nontemporal: the activation rows are read once


def _raw(v):
    if not isinstance(v, ir.Value) and hasattr(v, "ir_value"):
        return v.ir_value()
    return v


def _lds_ptr(byte_addr):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(byte_addr)))


def _barrier():
    llvm.inline_asm(None, [], "s_barrier", "~{memory}", has_side_effects=True)


def _e8m0(amax):
    """e8m0 exponent of ceil_pow2(amax / 448), floored at 1; 255 (NaN / Inf) is not bumped."""
    u = (amax * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
    e = (u >> 23) & 255
    bump = ((u & 0x7FFFFF) != 0) & (e < 255)
    e = bump.select(e + 1, e)
    return (e < 1).select(fx.Int32(1), e)


def _fp8(old, a, b, scale, hi):
    ty = ir.VectorType.get([2], ir.IntegerType.get_signless(16))
    res = llvm.call_intrinsic(ty, "llvm.amdgcn.cvt.scalef32.pk.fp8.f32",
                              [llvm.bitcast(ty, _raw(old)), _raw(a), _raw(b), _raw(scale), fx.Boolean(hi).ir_value()],
                              [], [])
    return fx.Int32(llvm.bitcast(T.i32, res))


def _lds_atomic_add(byte_addr, value):
    llvm.AtomicRMWOp(llvm.AtomicBinOp.add, _lds_ptr(byte_addr), _raw(fx.Int32(value)), llvm.AtomicOrdering.monotonic,
                     syncscope="workgroup", alignment=4)


def sigmoid(x):
    return fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp2(x * fx.Float32(NEG_LOG2E)))


def better(a, ia, b, ib):
    """(a, ia) ranks before (b, ib): larger choice, then lower expert id."""
    return (a > b) | ((a == b) & (ia < ib))


def top8_insert(vals, ids, v, i):
    """Insert (v, i) into the descending list; a strict compare keeps earlier (lower id) entries first on ties."""
    nv, ni = list(vals), list(ids)
    for p in range(TOPK - 1, 0, -1):
        up = v > vals[p - 1]
        here = v > vals[p]
        nv[p] = up.select(vals[p - 1], here.select(v, vals[p]))
        ni[p] = up.select(ids[p - 1], here.select(i, ids[p]))
    up = v > vals[0]
    nv[0] = up.select(v, vals[0])
    ni[0] = up.select(i, ids[0])
    return nv, ni


def top8_merge(vals, ids, dist):
    """The top-8 of this lane's list and the xor-``dist`` lane's (both descending), descending."""
    pv = [v.shuffle_xor(dist, 64) for v in vals]
    pi = [v.shuffle_xor(dist, 64) for v in ids]
    c, ci = [], []
    for k in range(TOPK):
        bt = better(vals[k], ids[k], pv[TOPK - 1 - k], pi[TOPK - 1 - k])
        c.append(bt.select(vals[k], pv[TOPK - 1 - k]))
        ci.append(bt.select(ids[k], pi[TOPK - 1 - k]))
    d = TOPK // 2
    while d:
        for k in range(TOPK):
            if k & d == 0:
                j = k + d
                bt = better(c[k], ci[k], c[j], ci[j])
                c[k], c[j] = bt.select(c[k], c[j]), bt.select(c[j], c[k])
                ci[k], ci[j] = bt.select(ci[k], ci[j]), bt.select(ci[j], ci[k])
        d //= 2
    return c, ci


@functools.cache
@launcher
def compile_route_prefill(skel: int = 0):
    """``skel`` bits (floor measurements, outputs meaningless): 1 no MFMAs / quant, 2 no epilogue."""

    @fx.struct
    class Shared:
        buf: fx.Array[fx.Uint8, LDS_BYTES, 16]
        bias: fx.Array[fx.Float32, E, 16]
        cnt: fx.Array[fx.Int32, NE + 1, 16]

    name = f"moe_route_prefill_e{E}_h{H}_top{TOPK}_bm{BM}" + (f"_skel{skel}" if skel else "")

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(arg_x: fx.Int64, arg_w: fx.Int64, arg_bias: fx.Int64, arg_xq: fx.Int64, arg_xs: fx.Int64,
               arg_tw: fx.Int64, arg_tid: fx.Int64, arg_cnt: fx.Int64, i32_m: fx.Int32, i32_eoff: fx.Int32,
               i32_scale: fx.Int32):
        tx = fx.thread_idx.x
        bid = fx.Int32(fx.block_idx.x)
        smem = fx.SharedAllocator().allocate(Shared).peek()
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        g = lane // 16
        l16 = lane % 16
        r8 = lane // 8
        row0 = bid * BM
        xr = buffer_ops.create_buffer_resource_from_addr(arg_x, num_records_bytes=i32_m * (H * 2))
        wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=E * H * 2)
        lds_base = fx.Int32(fx.ptrtoint(smem.buf.ptr))
        bias_base = fx.Int32(fx.ptrtoint(smem.bias.ptr))
        cnt_base = fx.Int32(fx.ptrtoint(smem.cnt.ptr))

        br = buffer_ops.create_buffer_resource_from_addr(arg_bias, num_records_bytes=E * 4)
        smem.bias.ptr[tx] = fx.Float32(buffer_ops.buffer_load(br, tx, vec_width=1, dtype=fx.Float32))
        if tx < NE + 1:
            smem.cnt.ptr[tx] = 0

        x_src, x_dst = [], []
        for i in range_constexpr(2):
            d = wave + 4 * i
            jx = d % 2
            row = row0 + (d // 2) * 16 + jx * 8 + r8
            row = (row < i32_m).select(row, i32_m - 1)
            pc = (lane % 8) ^ ((r8 // 2) + jx * 4)
            x_src.append(row * (H * 2) + pc * 16)
            x_dst.append(d * 1024)
        aux_x = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), NT_LOAD)

        def dma(blk):
            blk = (blk < NB).select(blk, fx.Int32(NB - 1))
            for i in range_constexpr(2):
                dd = fx.Int32(fx.rocdl.readfirstlane(T.i32, lds_base + (blk % R) * SLOT + x_dst[i]))
                lp = fx.to_llvm_ptr(fx.inttoptr(fx.PointerType.get(T.i8, fx.AddressSpace.Shared), fx.Int64(dd)))
                _rocdl_ods.raw_ptr_buffer_load_async_lds(
                    xr, lp, fx.Int32(16).ir_value(), fx.Int32(x_src[i]).ir_value(),
                    fx.Int32(blk * 128).ir_value(), fx.Int32(0).ir_value(), aux=aux_x)

        w_off = [[((64 * wave + 16 * i + l16) * (H * 2) + kk * 64 + g * 16) // 4 for kk in range_constexpr(2)]
                 for i in range_constexpr(4)]

        def wload(blk):
            blk = (blk < NB).select(blk, fx.Int32(NB - 1))
            return [Vec(buffer_ops.buffer_load(wr, w_off[i][kk] + blk * 32, vec_width=4, dtype=fx.Int32))
                    for i in range_constexpr(4) for kk in range_constexpr(2)]

        r8r = l16 % 8
        hh = l16 // 8
        rd_off = [hh * 1024 + (r8r * 8 + ((kk * 4 + g) ^ ((r8r // 2) + hh * 4))) * 16 for kk in range_constexpr(2)]

        def rd(blk, m, kk):
            p = _lds_ptr(lds_base + (blk % R) * SLOT + m * 2048 + rd_off[kk])
            return Vec(llvm.load(T.vec(4, T.i32), p, alignment=16))

        xqr = buffer_ops.create_buffer_resource_from_addr(arg_xq, num_records_bytes=i32_m * H)
        xsr = buffer_ops.create_buffer_resource_from_addr(arg_xs, num_records_bytes=i32_m * (H // 32))
        qrow = row0 + wave * 16 + l16
        qok = qrow < i32_m

        def quant(xv, blk, kk):
            v = []
            for j in range_constexpr(4):
                dw = fx.Int32(xv[0][j])
                for m in range_constexpr(1, 4):
                    dw = (wave == m).select(fx.Int32(xv[m][j]), dw)
                v += [(dw << 16).bitcast(fx.Float32), (dw & fx.Int32(-65536)).bitcast(fx.Float32)]
            amax = fx.math.absf(v[0])
            for j in range_constexpr(1, 8):
                z = fx.math.absf(v[j])
                amax = (amax > z).select(amax, z)
            for sh in (16, 32):
                z = amax.shuffle_xor(sh, 64)
                amax = (amax > z).select(amax, z)
            e = _e8m0(amax)
            scale = (e << 23).bitcast(fx.Float32)
            lo = _fp8(_fp8(fx.Int32(0), v[0], v[1], scale, False), v[2], v[3], scale, True)
            hi = _fp8(_fp8(fx.Int32(0), v[4], v[5], scale, False), v[6], v[7], scale, True)
            k0 = blk * 64 + kk * 32 + g * 8
            buffer_ops.buffer_store(Vec.from_elements([lo, hi], fx.Int32), xqr, qrow * H + k0, offset_is_bytes=True,
                                    mask=qok)
            buffer_ops.buffer_store(e.to(fx.Int8), xsr, qrow * (H // 32) + blk * 2 + kk, offset_is_bytes=True,
                                    mask=qok & (g == 0))

        def block(blk, wcur, acc):
            fx.rocdl.s_waitcnt(lgkmcnt=0, vmcnt=(P - 1) * PER)
            _barrier()
            fx.rocdl.sched_barrier(0)
            dma(blk + R - 1)
            wnext = wload(blk + P)
            fx.rocdl.sched_barrier(0)
            out = list(acc)
            for kk in range_constexpr(2):
                xv = [rd(blk, m, kk) for m in range_constexpr(4)]
                if const_expr(not skel & 1):
                    for i in range_constexpr(4):
                        a = wcur[i * 2 + kk].bitcast(fx.BFloat16)
                        for m in range_constexpr(4):
                            out[i * 4 + m] = Vec(fx.rocdl.mfma_f32_16x16x32_bf16(
                                Vec.make_type(4, fx.Float32), [a, xv[m].bitcast(fx.BFloat16), out[i * 4 + m], 0, 0, 0]))
                    quant(xv, blk, kk)
            return out, wnext

        for b in range_constexpr(R - 2):
            dma(fx.Int32(b))
        w0 = wload(fx.Int32(0))
        dma(fx.Int32(R - 2))
        w1 = wload(fx.Int32(1))
        acc0 = [Vec.filled(4, 0.0, fx.Float32) for _ in range_constexpr(16)]
        init = [fx.as_ir_value(v) for v in acc0 + w0 + w1]
        result = init
        for it, old in range(fx.Index(0), fx.Index(NB // 2), fx.Index(1), init=init):
            acc = [Vec(old[k]) for k in range_constexpr(16)]
            wa = [Vec(old[16 + k]) for k in range_constexpr(8)]
            wb = [Vec(old[24 + k]) for k in range_constexpr(8)]
            blk = fx.Int32(it) * 2
            acc, wc = block(blk, wa, acc)
            acc, wd = block(blk + 1, wb, acc)
            result = yield [fx.as_ir_value(v) for v in acc + wc + wd]
        acc = [Vec(result[k]) for k in range_constexpr(16)]
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        _barrier()
        if const_expr(not skel & 2):
            # logits -> LDS: lane (g, l16) of fragment (i, m) holds experts 64 wave + 16 i + 4 g + j of row 16 m + l16
            for i in range_constexpr(4):
                for m in range_constexpr(4):
                    addr = lds_base + ((m * 16 + l16) * LS + 64 * wave + 16 * i + 4 * g) * 4
                    llvm.store(_raw(acc[i * 4 + m]), _lds_ptr(addr), alignment=16)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            _barrier()
            t = tx // 4
            q = tx % 4
            vals = [fx.Float32(float("-inf"))] * TOPK
            ids = [fx.Int32(E)] * TOPK
            for i in range_constexpr(16):
                e0 = 4 * (q + 4 * i)
                lg = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(lds_base + (t * LS + e0) * 4), alignment=16))
                bv = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(bias_base + e0 * 4), alignment=16))
                for j in range_constexpr(4):
                    c = sigmoid(fx.Float32(lg[j])) + fx.Float32(bv[j])
                    vals, ids = top8_insert(vals, ids, c, e0 + j)
            vals, ids = top8_merge(vals, ids, 1)
            vals, ids = top8_merge(vals, ids, 2)
            sg = [sigmoid(fx.Float32(llvm.load(T.f32, _lds_ptr(lds_base + (t * LS + ids[k]) * 4))))
                  for k in range_constexpr(TOPK)]
            total = sg[0]
            for k in range_constexpr(1, TOPK):
                total = total + sg[k]
            mul = i32_scale.bitcast(fx.Float32) / total
            wts = [s * mul for s in sg]
            row = row0 + t
            ok = row < i32_m
            ow, oi = [], []
            for h in range_constexpr(2):
                wsel, isel = wts[h], ids[h]
                for qq in range_constexpr(1, 4):
                    wsel = (q == qq).select(wts[2 * qq + h], wsel)
                    isel = (q == qq).select(ids[2 * qq + h], isel)
                ow.append(wsel)
                oi.append(isel)
            out_bytes = i32_m * (TOPK * 4)
            twr = buffer_ops.create_buffer_resource_from_addr(arg_tw, num_records_bytes=out_bytes)
            tir = buffer_ops.create_buffer_resource_from_addr(arg_tid, num_records_bytes=out_bytes)
            off = (row * TOPK + 2 * q) * 4
            buffer_ops.buffer_store(Vec.from_elements([ow[0].bitcast(fx.Int32), ow[1].bitcast(fx.Int32)], fx.Int32), twr,
                                    off, offset_is_bytes=True, mask=ok)
            buffer_ops.buffer_store(Vec.from_elements(oi, fx.Int32), tir, off, offset_is_bytes=True, mask=ok)
            for h in range_constexpr(2):
                le = oi[h] - i32_eoff
                loc = ok & (le >= 0) & (le < NE)
                _lds_atomic_add(cnt_base + loc.select(le, fx.Int32(NE)) * 4, 1)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            _barrier()
            cr = buffer_ops.create_buffer_resource_from_addr(arg_cnt, num_records_bytes=(bid + 1) * (NE * 4))
            buffer_ops.buffer_store(fx.Int32(smem.cnt.ptr[tx % NE]), cr, bid * NE + tx, mask=tx < NE)

    @flyc.jit
    def launch(arg_x: fx.Int64, arg_w: fx.Int64, arg_bias: fx.Int64, arg_xq: fx.Int64, arg_xs: fx.Int64,
               arg_tw: fx.Int64, arg_tid: fx.Int64, arg_cnt: fx.Int64, i32_m: fx.Int32, i32_eoff: fx.Int32,
               i32_scale: fx.Int32, stream: fx.Stream):
        kernel(arg_x, arg_w, arg_bias, arg_xq, arg_xs, arg_tw, arg_tid, arg_cnt, i32_m, i32_eoff, i32_scale).launch(
            grid=((i32_m + BM - 1) // BM, 1, 1), block=(256, 1, 1), stream=stream)

    return launch
