# Sliding-window draft-block attention, bf16 KV, 8 query heads per KV head, head dim 128

## What it does

The DSpark drafter's attention (Amazon-FMR/Ergo-dspark at TP8: 8 q / 1 KV head per rank, 5 sliding layers, window
32768, bf16 KV) for its query block: `ql` (<= 8; 6 or 8 served) rows per request at the end of the sequence, causal
(the draft's sliding layers) or not. `q [reqs * ql, 8, 128]` bf16; cache `[pages, 1, page, 256]` bf16 (128 K then 128 V
per token, the TRITON_ATTN layout), page a multiple of 32; int32 block table and lengths. Requests with
`seq_len < ql` (graph padding) write nothing. Contract: `reference.py` (bf16 Q/K/V exact, fp32 scores, fp32 online
softmax, bf16 P, fp32 accumulation, splits merged in split order, bf16 output; cosine >= 0.99998 vs fp64).

## Entry points

- `swa_draft_block_bf16kv`: the attention of a step's draft query blocks into bf16; graph safe, deterministic.
- `warmup_swa_draft_block_bf16kv`: compiles every split variant up to a request count (before capture).
- `plan_splits` (`host.py`): splits per request count; `decode_reference` / `check_close`: the contract.

## Performance

One MI355X, graph replay, 5 layers on 5 distinct caches, full 32K windows (~150K contexts), K/V cold (1 GiB read
between replays), us per layer incl. ~2 us of replay overhead. Baseline: vLLM `unified_attention` as TRITON_ATTN
launches it on gfx950 (split-KV scratch, 64/16 segments).

| k=6, requests | 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|
| Triton | 37.8 | 49.8 | 55.1 | 94.5 | 160.5 | 177.8 | 278.9 | 318.8 |
| this | 26.7 | 27.6 | 29.2 | 38.7 | 46.7 | 58.3 | 79.4 | 103.4 |

| k=8, requests | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Triton | 38.5 | 44.8 | 57.2 | 98.0 | 182.9 | 341.8 |
| this | 30.5 | 31.3 | 32.7 | 41.4 | 61.4 | 107.0 |

## Tests

```bash
python3 -m pytest tests/attention/swa_draft_block_bf16kv_gqa8_d128_w32k -q
python3 benchmarks/attention/swa_draft_block_bf16kv_gqa8_d128_w32k/benchmark_draft_block.py --k 6 [--sweep] [n ...]
```
