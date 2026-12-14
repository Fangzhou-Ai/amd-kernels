# Synthetic rejection sampling over 8 vocabulary shards, vocab 262144: two launches, no logits all-gather

## What it does
vLLM's `rejection_sample` for `rejection_sample_method=synthetic` (the pinned-acceptance benchmark mode; replicated or
vocabulary-sharded bf16 draft-logits cache, no watermark, block verification or FLy window) when the TP8 lm_head's
logits stay where the GEMM wrote them: each rank holds `logits` bf16 [M, 32768], its vocabulary shard, and only
per-request scalars cross the link. Per request: the accepted count from the Philox draw against the rates (replicated
inputs, identical on every rank), then one token on the resample row: the target argmax at temperature 0, else the
argmax of `residual + gumbel` (`log p + log1p(-q / p)` for a rejected draft, the target row for the bonus row or a
placeholder) with vLLM's murmur3 noise. Launch 1 computes the row's (max, sum exp) of `t / T` and `d / Td` on the
shard and trades them with the 7 peers (global log-sum-exps); launch 2 scans the shard and trades (value, id).
Contract (`reference.py`): the fp64 rule over the full rows; tokens equal wherever the top-2 gap exceeds 1e-3 (the
acceptance is exact), and every rank returns the same tokens. Producer: `gemm/bf16_n32768_k8192` (raw bf16 shard rows,
divided by T in the kernel). Inputs: draft cache [R, S, 262144] (vLLM's replicated cache, columns of this rank read)
or [R, S, 32768] (the shard `sampling/markov_gumbel_sharded_v262144_r256_ranks8` writes).

## Entry points
- `make_comm`: peer blocks (uncached IPC), epoch counters and workspace of the 8-rank group (a collective).
- `rejection_sample_sharded`: the sampler (`sampled` [B, S + 1], -1 after the resampled token, `num_sampled` [B]);
  1-64 requests, up to 8 draft steps, any rows per request; graph safe; an `amd_kernels.warm_up` entry.
- `warmup_rejection_sample_sharded`: compile both launches and run one collective call, before graph capture.

## Performance
8 x MI355X, max over ranks, us per verify step. See kernels/lmhead-sampling/REPORT.md for the chain table
(`bench/chain_compare.py`: GEMM + all-gather + vLLM rejection_sample vs GEMM + this entry).

## Tests
- `python3 -m pytest tests/sampling/rejection_synthetic_sharded_v262144_ranks8 -q` (8 GPUs)
