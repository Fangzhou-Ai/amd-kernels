# Speculative-verify attention, full context, fp8 KV, 8 query heads per KV head, head dim 128

## What it does

The verify attention of Ergo's 16 global (NoPE, full causal) layers at TP8: 8 query heads and 1 KV head per GPU,
`ql` = k + 1 query positions per request (7 or 9; 1..10 compile), causal inside the block, contexts up to 300K+, 1..64
requests. `q [reqs * ql, 8 Hkv, 128]` bf16; cache `[pages, Hkv, page, 256]` e4m3 (128 K then 128 V bytes per token,
page a multiple of 32: vLLM's 128-token pages as 32-token kernel blocks), int32 block table and seq lens, fp32 per-tensor
K / V scales. Requests with `seq_len < ql` (graph padding) write nothing. Contract: `reference.py` (exact K / V widened
to bf16, bf16 Q and P, fp32 softmax and sums, bf16 output; cosine >= 0.99998, rel L2 <= 4e-3 vs fp64; deterministic).

Two launches: `kernel.py` (the requests' 32-key chunks cut into one equal range per CU; per range one partial per
request it touches) and `combine.py` (a request's partials merged in workgroup order).

## Entry points

- `verify_fp8kv`: the attention of a step's verify blocks into bf16 (graph-capturable: grid and scratch depend on the
  request count only; the first call of a query length compiles; 10-13 MB of partials per device).

`host.py` picks the grid (one workgroup per CU) and the combine tier (d-tiles per workgroup by request count).

## Performance

MI355X, CUDA-graph replay (50 replays, median), KV cold (>= 1.5 GiB of distinct pages per replay), us per call.
Baseline: the path vLLM serves today for this layer (paged attention over the e4m3 cache with fp8 descales).
`benchmarks/attention/verify_fp8kv_gqa8_d128/benchmark_verify.py`.

| contexts | ql | requests -> baseline / new us |
|---|---|---|
| 128K each | 7 | 1 / 2 / 4 / 8 / 16 / 32 -> 37.7/26.1, 54.9/28.6, 67.9/39.5, 128.4/63.2, 234.3/116.0, 450.8/213.4 |
| 128K each | 9 | 1 / 2 / 4 / 8 / 16 / 32 -> 52.2/29.0, 56.0/32.4, 108.3/44.6, 171.6/74.9, 318.5/134.9, 608.5/249.7 |
| 30K..300K | 7 | 1 / 2 / 4 / 8 / 16 / 32 -> 64.7/31.5, 71.5/36.7, 136.7/62.3, 203.5/89.7, 384.0/156.9, 750.4/229.9 |
| 30K..300K | 9 | 1 / 2 / 4 / 8 / 16 / 32 -> 91.9/36.0, 72.4/41.2, 175.7/72.1, 260.4/101.5, 484.9/182.1, 864.3/276.7 |
| 32K each | 7 | 1 / 2 / 4 / 8 / 16 / 32 -> 17.9/21.9, 23.1/21.5, 27.4/22.9, 49.1/27.5, 74.7/40.0, 126.7/64.2 |
| 300K each | 9 | 1 / 2 / 4 / 8 / 16 / 32 -> 104.4/37.4, 111.1/50.0, 225.0/83.7, 364.5/155.5, 736.4/285.3, 1474/532.2 |

## Tests

```bash
python3 -m pytest tests/attention/verify_fp8kv_gqa8_d128 -q
python3 benchmarks/attention/verify_fp8kv_gqa8_d128/benchmark_verify.py
```
