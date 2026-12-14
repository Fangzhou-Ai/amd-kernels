# Paged FP8-KV prefill attention entry, routed by shape

## What it does

Causal prefill attention of packed new tokens (e4m3 q `[T, H, d]`) over their sequences' paged e4m3 caches (prefix and
the new tokens, already inserted) into bf16 `[T, H, d]`. The key (head_dim, query heads per KV head, page size) is read
from q and the layer's cache `[pages, KV heads, page, 2 * d]`; (128, 8, 32) -> `fp8kv_prefill_gqa8_d128_p32`. Numerics
are the package's `reference.py`; the entry returns the direct call's bits.

## Entry points

- `fp8kv_prefill_common.fp8kv_prefill`: the attention; `fp8kv_prefill_blocker` (host checks), `fp8kv_prefill_shapes`.
- `fp8kv_prefill_common.fp8kv_prefill_warm_up`: compile the shape package's variants at load.

Dispatch: `_ROUTES` in `host.py`; a shape package is imported on the first call of its key.

## Performance

The entry adds only the dispatch in front of the routed package's call; the package's README holds its times.

## Tests

```bash
python3 -m pytest tests/attention/fp8kv_prefill_gqa8_d128_p32/test_entry.py -q
```
