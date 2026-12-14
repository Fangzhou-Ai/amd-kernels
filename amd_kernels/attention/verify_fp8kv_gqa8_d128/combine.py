# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Combine of ``kernel.py``'s partials: per (request, tile, d-tile) one wave merges the request's partial slots in
workgroup order (log2-sum-exp weights, fp32), applies the V scale and writes the bf16 output rows."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .kernel import CH, D, HG, NC, NDT, _as_f32, _bits, _exp2, _global_i32_ptr, _maxf_nn, _pk_bf16, _work_map, part_floats, tiles

U = 16  # slots per step


def compile_combine(ql: int):
    QL = ql
    NT = tiles(QL)
    PF = part_floats(QL)
    LSE0 = NT * NDT * 64 * 4
    name = f"verify_fp8kv_combine_gqa8_d128_q{QL}"

    @flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def kernel(
        i32_reqs: fx.Int32,
        i32_g: fx.Int32,
        i32_H: fx.Int32,
        i32_hkv: fx.Int32,
        arg_seq: fx.Int64,
        arg_vs: fx.Int64,
        arg_part: fx.Int64,
        i64_part_bytes: fx.Int64,
        arg_out: fx.Int64,
    ):
        lane = fx.thread_idx.x % 64
        bx = fx.block_idx.x
        kvh = fx.block_idx.y
        req = bx // (NT * NDT)
        j = (bx // NDT) % NT
        dt = bx % NDT
        n, g = lane % 16, lane // 16
        f32p = fx.PointerType.get(T.f32, address_space=fx.AddressSpace.Global, alignment=4)
        v_scale = fx.Float32(fx.inttoptr(f32p, fx.Int64(arg_vs))[0])
        neg_inf = fx.Float32(float("-inf"))
        s_lane, nch_lane, cum_lane, total = _work_map(arg_seq, i32_reqs, lane, QL)
        nch = fx.Int32(fx.rocdl.readlane(T.i32, nch_lane, req))
        cum = fx.Int32(fx.rocdl.readlane(T.i32, cum_lane, req))
        pr = buffer_ops.create_buffer_resource_from_addr(arg_part, num_records_bytes=i64_part_bytes)
        if nch > 0:
            w0 = ((cum + 1) * i32_g - 1) // total
            w1 = ((cum + nch) * i32_g - 1) // total
            cnt = w1 - w0 + 1
            steps = (cnt + (U - 1)) // U
            init = [neg_inf, fx.Float32(0.0), Vec.filled(4, 0.0, fx.Float32)]
            res = init
            for it, st in range(fx.Index(0), fx.Index(steps), fx.Index(1), init=[fx.as_ir_value(x) for x in init]):
                m = fx.Float32(st[0])
                lsum = fx.Float32(st[1])
                acc = Vec(st[2])
                ws = [w0 + fx.Int32(it) * U + u for u in range_constexpr(U)]
                oks = [(ww <= w1) & ((ww * total) // i32_g < ((ww + 1) * total) // i32_g) for ww in ws]
                slots = [((ww + req) * i32_hkv + kvh) * PF for ww in ws]
                lses = [
                    _as_f32(buffer_ops.buffer_load(pr, sl + LSE0 + j * NC + n, vec_width=1, dtype=fx.Int32))
                    for sl in slots
                ]
                os_ = [
                    Vec(buffer_ops.buffer_load(pr, sl + ((j * NDT + dt) * 64 + lane) * 4, vec_width=4, dtype=fx.Int32)).bitcast(fx.Float32)
                    for sl in slots
                ]
                lses = [ok.select(x, neg_inf) for ok, x in zip(oks, lses)]
                mn = m
                for x in lses:
                    mn = _maxf_nn(mn, x)
                mu = (mn == neg_inf).select(fx.Float32(0.0), mn)
                al = _exp2(m - mu)
                acc = acc * Vec.filled(4, al, fx.Float32)
                lsum = lsum * al
                for u in range_constexpr(U):
                    wgt = _exp2(lses[u] - mu)
                    o = Vec.from_elements([oks[u].select(os_[u][e], fx.Float32(0.0)) for e in range_constexpr(4)], fx.Float32)
                    acc = acc + o * Vec.filled(4, wgt, fx.Float32)
                    lsum = lsum + wgt
                res = yield [fx.as_ir_value(mn), fx.as_ir_value(lsum), fx.as_ir_value(acc)]
            lsum = fx.Float32(res[1])
            acc = Vec(res[2])
            inv = (lsum > fx.Float32(0.0)).select(v_scale / lsum, fx.Float32(0.0))
            t = 2 * j + n // 8
            outr = buffer_ops.create_buffer_resource_from_addr(
                arg_out, num_records_bytes=fx.Int64(i32_reqs * QL) * fx.Int64(i32_H) * (D * 2)
            )
            row = ((req * QL + t) * i32_H + kvh * HG + n % 8) * D
            o2 = Vec.from_elements([_pk_bf16(acc[0] * inv, acc[1] * inv), _pk_bf16(acc[2] * inv, acc[3] * inv)], fx.Int32)
            buffer_ops.buffer_store(o2, outr, (row + 16 * dt + 4 * g) // 2, mask=t < QL)

    @flyc.jit
    def launch(
        arg_seq: fx.Int64,
        arg_vs: fx.Int64,
        arg_part: fx.Int64,
        i64_part_bytes: fx.Int64,
        arg_out: fx.Int64,
        i32_reqs: fx.Int32,
        i32_g: fx.Int32,
        i32_H: fx.Int32,
        i32_hkv: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(i32_reqs, i32_g, i32_H, i32_hkv, arg_seq, arg_vs, arg_part, i64_part_bytes, arg_out).launch(
            grid=(i32_reqs * (NT * NDT), i32_hkv, 1), block=(64, 1, 1), stream=stream
        )

    launch.kernel_name = name
    return launch
