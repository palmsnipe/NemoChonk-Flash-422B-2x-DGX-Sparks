# Projection placement and small-batch verification

> Historical benchmark. For these trial commands and patches, use the [archived revision](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/2b83fc87c0334898f555a542dcc67112fa184800/). See the [frozen build](../p25-final/README.md) for current results.

Keep the current first-fit cache. Enable the small-batch reduction in the normal build. It reduced the sum of small projection timings by 2.76% and 3.09% across the two Sparks. The server results show a much smaller effect on the full forward pass.

## Matched server runs

Each row changes **one** thing relative to the reference. The first four runs used CUDA events on both ranks. The final row repeats the target build with profiling off to check normal operation. Rates are median aggregate decode tokens per second across three sampled waves for each client count.

| Build | Cold 131K TTFT | Exact repeat | 1 client | 2 clients | 4 clients |
|---|---:|---:|---:|---:|---:|
| Baseline | 63.156 s | 7 ms | 31.56 | 54.21 | 79.98 |
| Narrow placement | 64.550 s | 6 ms | 35.13 | 50.47 | 72.92 |
| Paired placement | 62.794 s | 7 ms | 30.82 | 54.86 | 76.90 |
| Target reduction | 62.214 s | 7 ms | 33.32 | 54.87 | 78.10 |
| Production, profiling off | 61.426 s | 7 ms | 34.63 | 55.00 | 85.26 |

With two active streams the median target pass on rank 0 went from 69.31 to 69.05 ms. With four streams it went from 93.30 to 94.46 ms. At four clients the target run spanned 77.91–82.00 tok/s versus 78.70–81.06 at baseline. Draft acceptance across those waves fell from 65.3% to 62.3%. These runs do not establish a four-client speedup. At 12 verification rows the kernel is unchanged.

The target patch affects decode. The shorter cold run coincided with about 0.73 s less time in the two rank-0 all-reduce stages. We do not attribute the change in prefill time to the patch.

All five runs passed 20/20 concurrent label checks and both retrieval tests. The twelve fixed replies matched baseline hashes on every run. Scores remained 10/12, with the same Python and slice errors. These tests do not establish general model quality or full-window behavior.

## Projection placement

All three policies kept the same 1 GiB budget. We compared the cache hits on the second 6,144-token chunk with a cold start. The counts agreed across ranks. EXL3 times below sum the projection events over the ledger.

| Policy | Hits per full chunk | EXL3 seconds, head / worker | Cold TTFT | Repeat TTFT |
|---|---:|---:|---:|---:|
| Existing first fit | 56 | 18.12 / 18.19 | 63.156 s | 7 ms |
| Reserve narrow projections | 119 | 18.06 / 18.90 | 64.550 s | 6 ms |
| Prefer feed-forward pairs | 47 | 18.38 / 18.13 | 62.794 s | 7 ms |

First fit stays active. The [narrow policy](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/2b83fc87c0334898f555a542dcc67112fa184800/patches/optional/reserve-narrow-projections.patch) caps wide tiles at 440 MiB. It doubled hits, but the worker spent more time on projections. The [paired policy](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/2b83fc87c0334898f555a542dcc67112fa184800/patches/optional/prefer-ffn-pairs.patch) favors 11,264- and 3,584-wide local feed-forward projections until fewer than two shared matrices fit. Its 0.36 s cold advantage is smaller than the change in communication time alone. Neither policy demonstrated a reliable reduction in projection time on both ranks.

Both patches are independent alternatives to apply **one at a time** after the regular patch series in a clean P25 source checkout. The normal build ignores them. Rebuild and distribute the same binaries to both ranks for each experiment. The cache stores preconverted FP8 weights. Changing which tensors are resident can change rounding even though the fixed replies matched.

## Target forward pass

[Patch 0017](../../patches/p25/0017-unroll-small-k5-reduction.patch) unrolls the final split-K reduction by four on the EXL3 5-bit projection path for up to eight rows. The final block reads the partial sums in the same order. No new buffers or changes to sampling, rounding or draft depth are required. A pair of streams with two drafts each can use six rows. Four such streams use twelve rows and the original wide kernel.

Two rounds of isolated tests on both GPUs covered different prefetch distances, load hints, trellis indexing, unroll factors, register limits, shared-memory layouts and split-count specialization. We kept the small-batch change. In the full module, 187 of 188 GPU code sections matched the reference byte for byte. Only `tf_ml5_exl3_linear_sk_k5` changed.

[Module validation](../../tools/verify_projections.py) compared 91 cases per GPU, including 19 dequantizations, row counts 1 through 16, padding, guard bytes and split counters. All outputs matched byte for byte. The times below sum the per-shape median microseconds from the same test. Each median uses eight paired measurements with alternating order. This is a repeated-weight microbenchmark, so the totals are **not** model latency estimates.

| Shapes | [spark1](validate0.csv) before → after, µs | [spark2](validate1.csv) before → after, µs |
|---|---:|---:|
| All 36 small-batch cases | 1,368.21 → 1,330.48 | 1,356.62 → 1,314.68 |
| 15 shapes at four rows | 618.90 → 606.22 | 623.02 → 597.83 |
| 15 shapes at six rows | 629.88 → 610.46 | 615.09 → 603.39 |
| 15 shapes at twelve rows, unchanged kernel | 684.68 → 684.29 | 738.97 → 738.24 |

## Method

The reference is `176fe07`. All runs used two GB10s with the same weights, four 1,048,576-token slots, 4,194,304 FP8 KV tokens in total, 6,144-token prefill chunks and a 1 GiB projection cache per rank. Both hosts retained the 117 GiB launch check, 10 GiB startup reserve and 5 GiB sustained / 2 GiB emergency watchdogs. [Memory](memory.csv) is sampled system MemAvailable at one-second intervals. It can miss brief dips.

Each cold launch ran the following sequence on an idle cluster. The fixed questions came from the pinned P25 quality fixture used by `tools/compare_p25.py`. For each deterministic response we compared its hash and grade to the reference. No prompts or responses are recorded here.

1. Run `tools/check_nucleus.py` for greedy and sampled label checks.
2. Run `tools/check_context.py --probe-128k --seed 82735` for a cold 131,025-token ledger and exact repeat. Verify all three codes both times.
3. Run the twelve fixed tasks with sampling disabled.
4. Run `tools/bench.py --nucleus --tokens 128 1 2 4 4 2 1 2 1 4` for nine short sampled waves. Use `--context 1048576 --base "$base"` with each CLI.

Decode is aggregate generation from first token to last completion. Each rate is the median of three waves. The number of accepted drafts varies with sampling. The single cold run per build is sensitive to clocks and communication latency. The ledger probes 128K of each configured 1M slot capacity, without filling all four slots at once.

[Per-rank event totals](prefill.csv) are milliseconds over the first 131,023 tokens, excluding the last pair. [Speculation timings](rounds.csv) give median milliseconds per stage over recorded rounds by active stream count. Stages can overlap, and timing includes waiting on the other rank. See [retrieval](retrieval.csv), [individual waves](waves.csv) and [accuracy](quality.csv).
