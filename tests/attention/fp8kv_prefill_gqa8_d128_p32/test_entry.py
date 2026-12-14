# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The ``fp8kv_prefill`` entry: routing, blocker reasons (host only) and the routed call's bits."""

import pytest
import torch

from amd_kernels.attention import fp8kv_prefill, fp8kv_prefill_blocker, fp8kv_prefill_shapes

FP8 = torch.float8_e4m3fn


def _args(device, heads=8, page=32, qdtype=FP8, kv_heads=1):
    q = torch.zeros(64, heads, 128, dtype=torch.uint8, device=device).view(qdtype) if qdtype == FP8 else torch.zeros(
        64, heads, 128, dtype=qdtype, device=device)
    kv = torch.zeros(4, kv_heads, page, 256, dtype=torch.uint8, device=device)
    bt = torch.zeros(1, 4, dtype=torch.int32, device=device)
    cu = torch.tensor([0, 64], dtype=torch.int32, device=device)
    sl = torch.tensor([64], dtype=torch.int32, device=device)
    out = torch.empty(64, heads, 128, dtype=torch.bfloat16, device=device)
    one = torch.ones(1, device=device)
    return q, kv, bt, cu, sl, 64, 64, out, one, one, one, 128**-0.5


def test_shapes():
    assert (128, 8, 32) in fp8kv_prefill_shapes()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU for available()")
def test_blocker():
    assert fp8kv_prefill_blocker(*_args("cuda")) is None
    assert "heads_per_kv=16" in fp8kv_prefill_blocker(*_args("cuda", heads=16))
    assert "page_size=16" in fp8kv_prefill_blocker(*_args("cuda", page=16))
    assert "e4m3" in fp8kv_prefill_blocker(*_args("cuda", qdtype=torch.bfloat16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="gfx950")
def test_entry_matches_package():
    from amd_kernels.attention.fp8kv_prefill_gqa8_d128_p32 import fp8kv_prefill as direct

    args = list(_args("cuda"))
    g = torch.Generator(device="cuda").manual_seed(0)
    args[0] = torch.randn(64, 8, 128, device="cuda", generator=g).to(FP8)
    args[1] = torch.randn(4, 1, 32, 256, device="cuda", generator=g).to(FP8).view(torch.uint8)
    args[2] = torch.tensor([[2, 0, 3, 1]], dtype=torch.int32, device="cuda")
    a = fp8kv_prefill(*args).clone()
    args[7] = torch.empty_like(args[7])
    b = direct(*args)
    assert torch.equal(a, b)
