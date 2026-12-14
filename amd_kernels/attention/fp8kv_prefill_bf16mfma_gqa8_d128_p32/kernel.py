# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project

# Portions adapted from ROCm/aiter (https://github.com/ROCm/aiter),
# aiter/ops/flydsl/kernels/fmha_gfx950/flash_attn_fp8_gfx950.py at amd-aiter 0.1.30.post2:
# SPDX-License-Identifier: MIT
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""Causal prefill attention of bf16 queries over a paged e4m3 KV cache on BF16 MFMAs (gfx950), one launch for the
cached prefix and the new causal block.

Per workgroup: one query head, 256 rows (8 waves x 32), 64-key tiles. K and V are converted from e4m3 to bf16 once per
workgroup and tile into MFMA operand images in LDS (op_lds), so the 8 waves share one conversion. Per tile t a wave
runs PV(t-1) and QK(t+1) as one stream of 32 MFMAs, its operands read from the images two MFMAs ahead, with the
online softmax of tile t (fp32, exp2, lazy rescale) and its share of the image conversion spread between the MFMAs;
the two waves of a SIMD run freely, one barrier per tile pair hands the images over. Pairs whose tiles lie wholly below
every row's diagonal skip the causal mask. Workgroups are regrouped so that the 8 heads of a query block share an XCD
(and its L2). Split-K over the KV range with a combine kernel for small grids.

Adapted from AITER's gfx950 FlyDSL fp8 flash attention: the kernel context and traits (pipeline), the paged V DMA
into the transpose layout, the causal mask, the split-K partial store and combine (op_epilog, op_combine), the
launch wrapper.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw
from flydsl.runtime.device import get_rocm_arch as get_hip_arch

from .op_combine import (
    DualwaveSplitKCombineContext,
    DualwaveSplitKCombineHelper,
)
from .op_epilog import DualwaveFp8StoreHelper
from .op_gemm import DualwaveFp8GemmHelper
from .op_lds import KvStager
from .op_softmax import DualwaveFp8SoftmaxHelper
from .pipeline import (
    IMG_TILE_BYTES,
    RING,
    VF8_TILE_BYTES,
    DualwaveFp8KernelContext,
    _make_dualwave_swp_fp8_traits,
    _reduction_pair,
)


def build_fp8kv_prefill_bf16mfma_module(
    num_heads,
    head_dim,
    num_kv_heads,
    rescale_threshold=8.0,
    num_kv_splits=1,
    block_m=256,
    causal=True,
    daz=True,
    return_lse=False,
    head_dim_v=None,
):
    """Build the launcher (packed varlen; split-K with ``num_kv_splits`` > 1)."""
    gpu_arch = get_hip_arch()

    if not gpu_arch.startswith("gfx950"):
        raise RuntimeError(
            f"fp8kv_prefill_bf16mfma requires gfx950 (ds_read_b64_tr_b8, v_cvt_scalef32_pk_bf16_fp8), got {gpu_arch}"
        )
    if head_dim_v is None:
        head_dim_v = head_dim

    if num_kv_heads is None:
        num_kv_heads = num_heads
    assert num_heads % num_kv_heads == 0
    NUM_KV_SPLITS = int(num_kv_splits)
    assert NUM_KV_SPLITS >= 1

    # All compile-time tile/layout constants live in the fp8 traits object.
    traits = _make_dualwave_swp_fp8_traits(
        num_heads,
        num_kv_heads,
        head_dim,
        head_dim_v=head_dim_v,
        block_m=block_m,
        causal=causal,
        daz=daz,
        rescale_threshold=rescale_threshold,
        num_kv_splits=num_kv_splits,
        varlen=True,
        cross_seqlen=True,
        return_lse=return_lse,
    )
    # Builder-level aliases used by SharedStorage and the launch/compile wrappers.
    SPLITK = traits.SPLITK
    BLOCK_M = traits.BLOCK_M
    BLOCK_SIZE = traits.BLOCK_SIZE
    HEAD_DIM = traits.HEAD_DIM
    NUM_HEADS_Q = traits.NUM_HEADS_Q
    BATCH_INTERLEAVE_GROUP = traits.BATCH_INTERLEAVE_GROUP
    RETURN_LSE = traits.RETURN_LSE
    DEFAULT_STRIDE_Q_N = traits.DEFAULT_STRIDE_Q_N
    DEFAULT_STRIDE_O_N = traits.DEFAULT_STRIDE_O_N

    @fx.struct
    class SharedStorage:
        vf8: fx.Array[fx.Int8, RING * VF8_TILE_BYTES, 128]
        kimg: fx.Array[fx.Int8, RING * IMG_TILE_BYTES, 16]
        vimg: fx.Array[fx.Int8, RING * IMG_TILE_BYTES, 16]

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def fp8kv_bf16mfma_prefill_kernel(
        Q: fx.Tensor,
        KV: fx.Tensor,
        BlockTable: fx.Tensor,
        O: fx.Tensor,
        Workspace: fx.Tensor,
        CuSeqQ: fx.Tensor,
        SeqLensKv: fx.Tensor,
        QDescale: fx.Tensor,
        KDescale: fx.Tensor,
        VDescale: fx.Tensor,
        LSE: fx.Tensor,
        seq_len: fx.Int32,
        bt_stride: fx.Int32,
        stride_q_n: fx.Int32,
        page_stride: fx.Int32,
        softmax_scale: fx.Float32,
        lse_stride_h: fx.Int32,
    ):
        ctx = DualwaveFp8KernelContext(
            traits,
            Q,
            KV,
            BlockTable,
            O,
            Workspace,
            CuSeqQ,
            SeqLensKv,
            QDescale,
            KDescale,
            VDescale,
            LSE,
            seq_len,
            bt_stride,
            stride_q_n,
            page_stride,
            softmax_scale,
            lse_stride_h,
        )
        ctx.init_types_and_constants()
        ctx.init_runtime_indices()
        ctx.init_lds(SharedStorage)
        ctx.init_thread_mapping()
        if const_expr(traits.CAUSAL):
            ctx.init_causal_lpt_order()
        ctx.init_sequence_lengths()
        ctx.init_descriptors()
        ctx.init_atoms_and_lds_ptrs()
        ctx.init_dma_thread_offsets()
        ctx.init_descale()
        ctx.init_tile_bounds()
        ctx.init_workspace_io()

        gemm_helper = DualwaveFp8GemmHelper(ctx)
        softmax_helper = DualwaveFp8SoftmaxHelper(ctx)
        stager = KvStager(ctx)
        output_store = DualwaveFp8StoreHelper(ctx)

        BN = traits.BLOCK_N
        D_CHUNKS = traits.D_CHUNKS
        t0 = ctx.split_t0
        t_end = ctx.split_t_end

        def _step(p_prev, v_tile, k_tile, v_s, tile, m_row, l_row, v_o, masked, extra=()):
            """PV(v_tile) and QK(k_tile) on the MFMAs, the online softmax of tile ``tile`` (scores ``v_s``) and the
            ``extra`` VALU closures in between; returns (P(tile), S(k_tile), m, l, O)."""
            if const_expr(masked):
                v_s = softmax_helper.causal_mask_if_needed(v_s, tile)
            sm = {}
            chunks = softmax_helper.softmax_chunks(v_s, m_row, l_row, sm) + list(extra)
            v_o, v_s_next = gemm_helper.stream(p_prev, stager, v_tile, k_tile, q_ops, v_o, chunks)
            v_o = softmax_helper.rescale_o(v_o, sm["corr"], sm["all_below"])
            return sm["p_ops"], v_s_next, sm["m"], sm["l"], v_o

        def _load_q_regs():
            ctx.init_q_row()
            return ctx.q_row, gemm_helper.load_q_bf16()

        PPT = BN // traits.PAGE_SIZE
        K_LOADS_PER_PAIR = const_expr(16 // traits.NUM_WAVES)
        pg01 = ctx.load_pages4(fx.Int32(t0) * PPT)
        pg23 = ctx.load_pages4(fx.Int32(t0) * PPT + 4)
        pg45 = ctx.load_pages4(fx.Int32(t0) * PPT + 8)

        q_row, q_ops = _load_q_regs()
        k01 = stager.load_k_pair(t0 * BN, pg01)
        k23 = stager.load_k_pair((t0 + 2) * BN, pg23)
        k34 = stager.load_k_pair((t0 + 3) * BN, pg23[2:4] + pg45[0:2])
        stager.dma_v(t0 * BN, t0, pg01[0:2])
        stager.dma_v((t0 + 1) * BN, t0 + 1, pg01[2:4])
        stager.dma_v((t0 + 2) * BN, t0 + 2, pg23[0:2])
        rocdl.s_waitcnt(vmcnt=0)
        rocdl.sched_barrier(0)
        rocdl.s_barrier()
        stager.store_k_pair(k01, t0)
        stager.store_k_pair(k23, t0 + 2)
        stager.convert_v_pair(t0)
        stager.zero_v(fx.Int32(t0) - 1)
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        rocdl.sched_barrier(0)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        # Seed the running max at the floor `floor_masked_max` clamps every tile max to, not -inf (fast math makes
        # a compile-time -inf poison).
        m_row = ctx.c_neg_floor
        l_row = ctx.c_zero_f
        v_o = [ctx.c_zero_v16f32 for _ in range_constexpr(D_CHUNKS)]
        _, v_s0 = gemm_helper.stream(None, stager, None, t0, q_ops, v_o)
        p_zero = [fx.full(4, 0, fx.Int32).ir_value() for _ in range_constexpr(4)]

        # Per tile t a wave runs PV(t-1) and QK(t+1) on the MFMAs with softmax(t) on the VALU in between; the two
        # waves of a SIMD interleave freely. Per tile pair (j, j+1), one barrier hands over the LDS images:
        # this pair reads K(j+1), K(j+2), V(j-1), V(j) and writes K(j+3), K(j+4), V(j+1), V(j+2); V(j+3), V(j+4)
        # arrive as e4m3 by DMA (waited before the barrier).
        pg67 = ctx.load_pages4(fx.Int32(t0) * PPT + 12)
        init_args = [m_row, l_row] + v_o + list(v_s0) + p_zero + pg23 + pg45 + pg67 + k34

        def _pair(j, loop_args, masked):
            m_row = loop_args[0]
            l_row = loop_args[1]
            n = 2 + D_CHUNKS
            v_o = [loop_args[2 + i] for i in range_constexpr(D_CHUNKS)]
            v_s = (loop_args[n], loop_args[n + 1])
            p_ops = [loop_args[n + 2 + i] for i in range_constexpr(4)]
            pg_a = [loop_args[n + 6 + i] for i in range_constexpr(4)]
            pg_b = [loop_args[n + 10 + i] for i in range_constexpr(4)]
            pg_c = [loop_args[n + 14 + i] for i in range_constexpr(4)]
            k_regs = [loop_args[n + 18 + i] for i in range_constexpr(K_LOADS_PER_PAIR)]

            stager.dma_v((j + 3) * BN, j + 3, pg_a[2:4])
            stager.dma_v((j + 4) * BN, j + 4, pg_b[0:2])
            # the images of this pair's hand-over are built between the first step's MFMAs (the V tr8 reads go
            # ahead of its operand reads, so the first operand wait covers them)
            v_raw = stager.read_v_pair(j + 1)
            conv = stager.k_chunks(k_regs, j + 3) + stager.v_chunks(v_raw, j + 1)
            p_ops, v_s, m_row, l_row, v_o = _step(
                p_ops, fx.Int32(j) - 1, j + 1, v_s, j, m_row, l_row, v_o, masked, conv)
            k_regs = stager.load_k_pair((j + 5) * BN, pg_b[2:4] + pg_c[0:2])
            p_ops, v_s, m_row, l_row, v_o = _step(p_ops, j, j + 2, v_s, j + 1, m_row, l_row, v_o, masked)

            # this pair's V DMAs (issued first) and image writes land before the hand-over
            rocdl.s_waitcnt(vmcnt=K_LOADS_PER_PAIR, lgkmcnt=0)
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)
            pg_d = ctx.load_pages4(fx.Int32(j) * PPT + 16)
            return [m_row, l_row] + v_o + list(v_s) + p_ops + pg_b + pg_c + pg_d + k_regs

        # pairs whose tiles lie wholly below every row's diagonal skip the causal mask
        t_diag = (fx.Int32(ctx.q_start) + ctx.delta_i32) // BN
        n_free = (t_diag - fx.Int32(t0)) // 2
        n_free = (n_free > fx.Int32(0)).select(n_free, fx.Int32(0))
        t_mid = fx.Int32(t0) + 2 * n_free
        t_mid = fx.Index((t_mid < fx.Int32(t_end)).select(t_mid, fx.Int32(t_end)))
        loop_results = init_args
        for j, loop_args in range(fx.Index(t0), t_mid, 2, init=init_args):
            loop_results = yield _pair(j, loop_args, False)
        mid = loop_results
        for j, loop_args in range(t_mid, t_end, 2, init=mid):
            loop_results = yield _pair(j, loop_args, True)
        m_row = loop_results[0]
        l_row = loop_results[1]
        v_o = [loop_results[2 + i] for i in range_constexpr(D_CHUNKS)]
        p_last = [loop_results[4 + D_CHUNKS + i] for i in range_constexpr(4)]
        v_o, _ = gemm_helper.stream(p_last, stager, fx.Int32(t_end) - 1, None, q_ops, v_o)
        l_lo, l_hi = _reduction_pair(l_row)
        l_row = fx.Float32(l_lo) + fx.Float32(l_hi)

        inv_l_rcp = rocdl.rcp(T.f32, _raw(l_row))
        inv_l = fx.Float32(
            (fx.Float32(l_row) > ctx.c_zero_f).select(inv_l_rcp, ctx.c_zero_f)
        )
        inv_l = inv_l * ctx.vd_fp8
        softmax_helper.scale_o(v_o, inv_l)
        rocdl.s_barrier()
        if const_expr(not SPLITK):
            output_store.store_final_o(v_o, q_row, m_row, l_row)
        else:
            output_store.store_splitk_partial_o(v_o, m_row, l_row, q_row)
            output_store.store_empty_split()

    # Combine kernel: out = sum_s w_s * O_s / sum_s w_s * l_s, w_s = exp2(m_s - m_max).
    # One wave row of 32 lanes covers a (b, h, s) row, 4 contiguous cols/lane.
    COMBINE_BLOCK = 256
    COMBINE_LANES_PER_ROW = traits.HEAD_DIM_V // 4
    COMBINE_ROWS_PER_BLOCK = COMBINE_BLOCK // COMBINE_LANES_PER_ROW

    @flyc.kernel(known_block_size=[COMBINE_BLOCK, 1, 1])
    def flash_attn_splitk_combine_kernel(
        O: fx.Tensor,
        WS: fx.Tensor,
        CuSeqQ: fx.Tensor,
        LSE: fx.Tensor,
        batch_size: fx.Int32,
        seq_len: fx.Int32,
        stride_o_n: fx.Int32,
        lse_stride_h: fx.Int32,
    ):
        ctx = DualwaveSplitKCombineContext(
            traits,
            O,
            WS,
            batch_size,
            seq_len,
            stride_o_n,
            CuSeqQ=CuSeqQ,
            LSE=LSE,
            lse_stride_h=lse_stride_h,
        )
        ctx.init_types_and_constants()
        ctx.init_runtime_indices()
        ctx.init_thread_mapping(COMBINE_ROWS_PER_BLOCK, COMBINE_LANES_PER_ROW)
        ctx.init_workspace()
        ctx.init_descriptors()

        combine = DualwaveSplitKCombineHelper(ctx)
        m_s, l_s = combine.load_ml_rows()
        m_max = combine.reduce_m_max(m_s)
        acc, den = combine.accumulate_splits(m_s, l_s, m_max)
        if const_expr(RETURN_LSE):
            combine.store_lse(m_max, den)
        o_pack = combine.pack_output(acc, den)
        combine.store_output(o_pack)

    @flyc.jit
    def launch_fp8kv_bf16mfma_prefill(
        Q: fx.Tensor,
        KV: fx.Tensor,
        BlockTable: fx.Tensor,
        O: fx.Tensor,
        Workspace: fx.Tensor,
        CuSeqQ: fx.Tensor,
        SeqLensKv: fx.Tensor,
        QDescale: fx.Tensor,
        KDescale: fx.Tensor,
        VDescale: fx.Tensor,
        LSE: fx.Tensor,
        batch_size: fx.Int32,
        seq_len: fx.Int32,
        bt_stride: fx.Int32,
        stride_q_n: fx.Int32,
        page_stride: fx.Int32,
        softmax_scale: fx.Float32,
        lse_stride_h: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008  framework idiom
    ):
        bs_idx = fx.Index(batch_size)
        sl_idx = fx.Index(seq_len)
        num_q_blocks = (sl_idx + BLOCK_M - 1) // BLOCK_M
        if const_expr(SPLITK):
            grid_z = bs_idx * NUM_KV_SPLITS
        elif const_expr(BATCH_INTERLEAVE_GROUP > 1):
            grid_z = bs_idx // BATCH_INTERLEAVE_GROUP
        else:
            grid_z = bs_idx

        passthrough_entries = (
            [
                ["denormal-fp-math-f32", "preserve-sign,preserve-sign"],
                ["no-nans-fp-math", "true"],
                ["unsafe-fp-math", "true"],
            ]
            if const_expr(daz)
            else None
        )
        fp8kv_bf16mfma_prefill_kernel(
            Q,
            KV,
            BlockTable,
            O,
            Workspace,
            CuSeqQ,
            SeqLensKv,
            QDescale,
            KDescale,
            VDescale,
            LSE,
            seq_len,
            bt_stride,
            stride_q_n,
            page_stride,
            softmax_scale,
            lse_stride_h,
            value_attrs={
                "rocdl.waves_per_eu": 1,
                "rocdl.flat_work_group_size": f"{BLOCK_SIZE},{BLOCK_SIZE}",
                "passthrough": passthrough_entries,
            },
        ).launch(
            grid=(NUM_HEADS_Q * BATCH_INTERLEAVE_GROUP, num_q_blocks, grid_z),
            block=(BLOCK_SIZE, 1, 1),
            stream=stream,
        )
        if const_expr(SPLITK):
            # One batch per y block keeps the combine kernel's O descriptor wave-uniform.
            combine_rows = NUM_HEADS_Q * sl_idx
            combine_blocks = (
                combine_rows + (COMBINE_ROWS_PER_BLOCK - 1)
            ) // COMBINE_ROWS_PER_BLOCK
            if const_expr(traits.HEAD_DIM_V == HEAD_DIM):
                stride_o_n = stride_q_n
            else:
                stride_o_n = fx.Int32(DEFAULT_STRIDE_O_N)
            flash_attn_splitk_combine_kernel(
                O, Workspace, CuSeqQ, LSE, batch_size, seq_len, stride_o_n, lse_stride_h
            ).launch(
                grid=(combine_blocks, bs_idx, 1),
                block=(COMBINE_BLOCK, 1, 1),
                stream=stream,
            )

    _dualwave_swp_llvm_options = {
        "enable-post-misched": False,
        "lsr-drop-solution": True,
        "disable-machine-sink": True,
    }

    _dualwave_swp_compile_hints = {
        "fast_fp_math": True,
        "unsafe_fp_math": True,
        "llvm_options": _dualwave_swp_llvm_options,
    }

    def _prepare(
        Q,
        KV,
        BlockTable,
        O,
        batch_size,
        seq_len,
        *,
        cu_seqlens_q,
        seq_lens_kv,
        page_stride,
        softmax_scale,
        q_descale,
        k_descale,
        v_descale,
        workspace=None,
        lse=None,
        lse_stride_h=0,
        stream=None,
    ):
        if SPLITK and workspace is None:
            raise ValueError("num_kv_splits > 1 requires a fp32 workspace")
        if RETURN_LSE and (lse is None or not lse_stride_h):
            raise ValueError("return_lse=True requires a fp32 lse tensor and lse_stride_h")
        return (
            Q,
            KV,
            BlockTable,
            O,
            workspace if SPLITK else O,
            cu_seqlens_q,
            seq_lens_kv,
            q_descale,
            k_descale,
            v_descale,
            O if lse is None else lse,
            batch_size,
            seq_len,
            BlockTable.stride(0),
            DEFAULT_STRIDE_Q_N,
            page_stride,
            softmax_scale,
            lse_stride_h,
            fx.Stream(stream),
        )

    def _launch(*args, **kwargs):
        with CompilationContext.compile_hints(_dualwave_swp_compile_hints):
            a = _prepare(*args, **kwargs)
            cf = getattr(launch_fp8kv_bf16mfma_prefill, "_cf", None)
            if cf is None:
                launch_fp8kv_bf16mfma_prefill._cf = flyc.compile(launch_fp8kv_bf16mfma_prefill, *a)
            else:
                cf(*a)

    def _compile(*args, **kwargs):
        with CompilationContext.compile_hints(_dualwave_swp_compile_hints):
            return flyc.compile(
                launch_fp8kv_bf16mfma_prefill, *_prepare(*args, **kwargs)
            )

    _launch.compile = _compile

    return _launch
