# Paged FP8-KV prefill attention with bf16 queries, GQA 8, D128, 32-token pages

## What it does

Causal prefill attention of a chunk of new tokens over their sequence's whole paged e4m3 KV cache: the cached prefix
and the new tokens (already inserted) in one launch, no gather/dequantize copy and no LSE merge. Inputs: bf16 queries
`[T, 8, 128]` (packed sequences, `cu_seqlens_q`), the layer's cache `[pages, 1, 32, 256]` (per token K then V, any
page stride, pages anywhere in a cache past 4 GiB), int32 block table and KV lengths, fp32 per-tensor K/V descales.
Query `i` of a sequence with `n` new tokens and KV length `L` attends keys `0 .. L - n + i`. Output bf16 `[T, 8, 128]`.
K and V are converted e4m3 -> bf16 exactly (once per workgroup and tile), QK and PV run on BF16 MFMAs with fp32
accumulation, P is rounded to bf16, the softmax is fp32. Contract and tolerance in `reference.py` (fp64 reference on the
bf16 queries; relative L2 <= 0.006, cosine >= 0.99998; two runs equal bit for bit).

## Entry points

- `amd_kernels.attention.fp8kv_prefill`: the attention for bf16 queries (routed here by `fp8kv_prefill_common`);
  split-K chosen per launch from the batch, query and KV lengths (`host.plan_splits`).
- `amd_kernels.attention.fp8kv_prefill_warm_up`: compiles every variant (4 split counts).
- `fp8kv_prefill_reference`: the torch contract.

## Performance

MI355X, one global layer (8 query heads, 1 KV head), cold pages (rotated over > 256 MB), CUDA graph replay, median of
60 replays, us.

| new tokens : prefix | 2K:0 | 2K:32K | 2K:140K | 2K:300K | 4K:140K | 8K:140K | 16K:0 | 16K:32K | 16K:140K | 16K:300K |
|---|---|---|---|---|---|---|---|---|---|---|
| us | 30.5 | 260.8 | 1058.7 | 2248.2 | 2133.1 | 4324.8 | 519.4 | 2363.7 | 8556.3 | 17770.5 |

## Tests

```bash
python3 -m pytest tests/attention/fp8kv_prefill_bf16mfma_gqa8_d128_p32 -q
python3 benchmarks/attention/fp8kv_prefill_bf16mfma_gqa8_d128_p32/benchmark_fp8kv_prefill_bf16mfma.py --baseline
```
