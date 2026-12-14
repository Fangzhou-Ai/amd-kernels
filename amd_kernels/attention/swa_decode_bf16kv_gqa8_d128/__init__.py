# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Ergo sliding-window (window 512) verify attention over bf16 pages, 8 query heads per KV head (FlyDSL, gfx950)."""

__all__ = ["swa_decode_bf16kv"]


def __getattr__(name):
    if name in __all__:
        from . import host

        return getattr(host, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
