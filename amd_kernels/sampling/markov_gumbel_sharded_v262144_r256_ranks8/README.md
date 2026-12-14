# DSpark Markov draft chain over 8 vocabulary shards, vocab 262144, Markov rank 256: one launch per step

## What it does
The loop of vLLM's `DSparkSpeculator._sample_sequential` after the base logits (`draft_sample_method=probabilistic`,
fused bias, fp32 noise) with the draft lm_head's logits left on their vocabulary shard: per step s and request r,
`bias = bf16(w1[prev] . w2_shard^T)` (MFMA, fp32 sum, one bf16 rounding) over this rank's 32768 columns only,
`y = bf16(base + bias)` stored into this rank's cache shard [R, k, 32768] (the input of
`sampling/rejection_synthetic_sharded_v262144_ranks8`), `y / T` + vLLM's murmur3 Gumbel draw (drafting salt, seed ^
(s << 32)), the shard's argmax folded over 256 workgroups (agent-scope tagged records), then one (value, id) per
request traded with the 7 peers; every rank writes the same draft token, the next step's `prev`. `markov_w2` is read
per rank as its 16 MB shard instead of the replicated 134 MB, and the base logits are never gathered. Contract
(`reference.py`): vLLM's chain; a bias can differ from vLLM's GEMM in its last bf16 bit (sum order); tests
teacher-force `prev` and compare ids where the top-2 gap exceeds 0.1.

## Entry points
- `make_comm`: peer blocks, epoch counter and workspace of the 8-rank group (a collective).
- `markov_gumbel_sharded`: the k steps (k launches) into `out` [n, k] and the cache shard; n <= 32 requests; graph
  safe; an `amd_kernels.warm_up` entry. The 256 workgroups of a launch must be co-resident.

## Performance
8 x MI355X; see kernels/lmhead-sampling/REPORT.md (`bench/draft_compare.py`: vLLM draft round vs this chain).

## Tests
- `python3 -m pytest tests/sampling/markov_gumbel_sharded_v262144_r256_ranks8 -q` (8 GPUs)
