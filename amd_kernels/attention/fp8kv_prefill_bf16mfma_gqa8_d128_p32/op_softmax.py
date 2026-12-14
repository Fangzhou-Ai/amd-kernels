# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project

# Portions adapted from ROCm/aiter (https://github.com/ROCm/aiter),
# aiter/ops/flydsl/kernels/fmha_gfx950/op_softmax.py at amd-aiter 0.1.30.post2:
# SPDX-License-Identifier: MIT
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""Online softmax (fp32, log2 domain, lazy rescale) as VALU closures, and the causal mask."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as as_mlir_value

from .pipeline import (
    DualwaveFp8KernelContext,
    _anchor_v_o,
    _apply_dualwave_causal_mask_pair,
    _attn_mask_vec2_imm,
    _causal_pair_thresholds,
    _read_exec_i64,
    _scale_o_accs,
    _score_lists_to_vecs,
    _score_pair_max,
    _score_pair_to_lists,
)


class DualwaveFp8SoftmaxHelper(DualwaveFp8KernelContext):
    def __init__(self, ctx):
        super().__init__(ctx)

    def _attn_mask_vec2_imm(
        self, rel_i32, neg_inf_i32, thr_x, thr_y, x_ref_i32, y_ref_i32
    ):
        return _attn_mask_vec2_imm(
            rel_i32, neg_inf_i32, thr_x, thr_y, x_ref_i32, y_ref_i32
        )

    def v_s_vec_to_lists(self, v_s):
        return _score_pair_to_lists(v_s)

    def _causal_mask_inplace(self, v_s, tile_idx):
        traits = self.traits
        s_lo, s_hi = v_s
        kv_tile_start = tile_idx * traits.BLOCK_N
        kv_start_i32 = fx.Int32(kv_tile_start)
        lane_off_i32 = fx.Int32(self.lane_div_32) * 4
        # q_row_i32 is set by init_q_row (called after helper construction), so read
        # it from the live ctx.
        rel_lo_i32 = fx.Int32(
            self.ctx_ref.q_row_i32 + self.delta_i32 - kv_start_i32 - lane_off_i32
        )
        rel_hi_i32 = rel_lo_i32 - 32
        neg_inf_i32 = fx.Int32(traits.NEG_INF_F32_BITS)
        pair_thresholds = _causal_pair_thresholds(False)
        _apply_dualwave_causal_mask_pair(s_lo, rel_lo_i32, neg_inf_i32, pair_thresholds)
        _apply_dualwave_causal_mask_pair(s_hi, rel_hi_i32, neg_inf_i32, pair_thresholds)

    def causal_mask_if_needed(self, v_s, tile):
        """Causal-mask one 64-key tile under a scalar-uniform branch (taken only where the tile reaches past this
        wave's first row)."""
        kv_end_pos = (fx.Int32(tile) + 1) * self.traits.BLOCK_N

        @flyc.jit
        def _run(v_s, tile=tile, kv_end_pos=kv_end_pos):
            s_lo, s_hi = v_s
            if self.ctx_ref.q_start_pos_i32 + self.delta_i32 < kv_end_pos:
                lo, hi = self.v_s_vec_to_lists(v_s)
                self._causal_mask_inplace((lo, hi), tile)
                s_lo, s_hi = _score_lists_to_vecs((lo, hi))
            return s_lo, s_hi

        return _run(v_s)

    def reduce_max(self, v_s):
        return _score_pair_max(v_s, self.c_neg_inf, self.fm_fast)

    def floor_masked_max(self, row_max):
        return fx.maxnumf(row_max, self.c_neg_floor)

    def scale_o(self, v_o, scale_scalar):
        _scale_o_accs(v_o, scale_scalar, self.traits)

    def anchor_v_o(self, v_o):
        return _anchor_v_o(self.traits, v_o)

    def softmax_chunks(self, v_s, m_row, l_row, out):
        """One tile's online softmax as a list of small VALU closures, run in order between the MFMAs of the
        other GEMMs. ``out`` receives ``p_ops`` (four bf16x8 PV operands), ``m``, ``l`` (rescaled), ``corr`` and
        ``all_below`` (no rescale needed: O keeps its scale)."""
        lo_v, hi_v = v_s
        st = {}

        def c_max():
            st["m_tile"] = self.floor_masked_max(self.reduce_max(v_s))

        def c_m():
            m_tile = st["m_tile"]
            diff = (m_tile - m_row) * self.c_logit_scale
            below = fx.Float32(diff) <= self.c_rescale_thr_f
            ballot = rocdl.ballot(T.i64, as_mlir_value(below))
            all_below = fx.Boolean(fx.Int64(ballot) == fx.Int64(_read_exec_i64()))
            m_new = all_below.select(fx.Float32(m_row), fx.maxnumf(fx.Float32(m_row), fx.Float32(m_tile)))
            corr = all_below.select(
                fx.Float32(1.0), fx.Float32((fx.Float32(m_row) - m_new) * self.c_logit_scale).exp2(fastmath="afn"))
            st["nsm"] = self.c_zero_f - self.c_logit_scale * m_new
            out.update(m=m_new, corr=corr, all_below=all_below, l=fx.Float32(l_row) * corr)

        def c_sub(h):
            vec = Vec(lo_v if h == 0 else hi_v)
            x = fx.fma(vec, fx.full(16, fx.Float32(self.c_logit_scale), fx.Float32),
                       fx.full(16, fx.Float32(st["nsm"]), fx.Float32), fastmath=self.fm_fast)
            st.setdefault("x", [None] * 32)
            for r in range_constexpr(16):
                st["x"][16 * h + r] = Vec(x)[r]

        def c_exp(q):
            st.setdefault("p", [None] * 32)
            for e in range_constexpr(4 * q, 4 * q + 4):
                st["p"][e] = fx.Float32(st["x"][e]).exp2(fastmath="afn")

        def c_cvt(j):
            p = st.get("p") or st["x"]
            words = [fx.Int32(rocdl.cvt_pk_bf16_f32(as_mlir_value(fx.Float32(p[8 * j + 2 * t])),
                                                    as_mlir_value(fx.Float32(p[8 * j + 2 * t + 1]))))
                     for t in range_constexpr(4)]
            out.setdefault("p_ops", [None] * 4)
            out["p_ops"][j] = Vec.from_elements(words, fx.Int32).ir_value()

        def c_sum():
            p = st["p"]
            acc = [Vec.from_elements([p[2 * i], p[2 * i + 1]], fx.Float32) for i in range(16)]
            while len(acc) > 1:
                acc = [acc[i] + acc[i + 1] for i in range(0, len(acc), 2)]
            out["l"] = fx.Float32(out["l"]) + (acc[0][0] + acc[0][1])

        chunks = [c_max, c_m, lambda: c_sub(0), lambda: c_sub(1)]
        for q in range(8):
            chunks.append(lambda q=q: c_exp(q))
            if q % 2 == 1:
                chunks.append(lambda j=q // 2: c_cvt(j))
        chunks.append(c_sum)
        return chunks

    def rescale_o(self, v_o, corr, all_below):
        """O *= corr unless the tile kept the running max (a wave-uniform branch)."""

        @flyc.jit
        def _run(v_o, corr=corr, all_below=all_below):
            o_out = [as_mlir_value(v_o[dc]) for dc in range_constexpr(self.traits.D_CHUNKS)]
            if fx.Boolean(llvm.intr_expect(as_mlir_value(all_below), fx.Boolean(True).ir_value())):
                pass
            else:
                accs = list(v_o)
                self.scale_o(accs, corr)
                o_out = [as_mlir_value(accs[dc]) for dc in range_constexpr(self.traits.D_CHUNKS)]
            return o_out

        return _run(v_o)
