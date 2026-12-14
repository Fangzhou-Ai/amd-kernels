# Paged FP8-KV prefill attention entry, routed by shape

## What it does

Causal prefill attention of packed new tokens (q `[T, H, d]`) over their sequences' paged e4m3 caches (prefix and the
new tokens, already inserted) into bf16 `[T, H, d]`. The key (query dtype, head_dim, query heads per KV head, page
size) is read from q and the layer's cache `[pages, KV heads, page, 2 * d]`: ("bf16", 128, 8, 32) ->
`fp8kv_prefill_bf16mfma_gqa8_d128_p32` (the served precision: bf16 queries, `q_descale=None`), ("e4m3", 128, 8, 32) ->
`fp8kv_prefill_gqa8_d128_p32` (queries the caller quantized to e4m3 with `q_descale`; FP8 Q and P are a precision
change the model's tolerance has to allow). Numerics are the package's `reference.py`; the entry returns the direct
call's bits.

## Entry points

- `fp8kv_prefill_common.fp8kv_prefill`: the attention; `fp8kv_prefill_blocker` (host checks), `fp8kv_prefill_shapes`.
- `fp8kv_prefill_common.fp8kv_prefill_warm_up`: compile the shape package's variants at load (default: bf16 queries).

Dispatch: `_ROUTES` in `host.py`; a shape package is imported on the first call of its key.

## Performance

The entry adds only the dispatch in front of the routed package's call; the package's README holds its times.

## Tests

```bash
python3 -m pytest tests/attention/fp8kv_prefill_gqa8_d128_p32/test_entry.py -q
```
