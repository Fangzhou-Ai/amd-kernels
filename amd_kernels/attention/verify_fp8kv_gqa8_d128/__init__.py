# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Speculative-verify attention of full-attention layers over fp8 pages, 8 query heads per KV head (FlyDSL, gfx950)."""

__all__ = ["verify_fp8kv"]


def __getattr__(name):
    if name in __all__:
        from . import host

        return getattr(host, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
