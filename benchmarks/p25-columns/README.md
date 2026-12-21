# K5 projection computation on two Sparks

> Historical benchmark. For these trial commands and patches, use the [archived revision](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/2b83fc87c0334898f555a542dcc67112fa184800/). See the [frozen build](../p25-final/README.md) for current results.

**Keep the original kernels as the default.** The optional K5 kernels took less time in isolation. Sampled throughput fell by 1.0–4.8% while draft acceptance also fell. With greedy decoding the new build was 0.1–1.9% faster, with overlapping ranges at every concurrency level. The trials do not establish a consistent end-to-end gain.

## Decode with short prompts

Aggregate tokens per second from the first streamed token to the last completion. Each cell shows the median and range of four waves at 256 output tokens per client, temperature 0.7 and top-p 0.95. Draft acceptance is the fraction accepted across all four waves.

| Clients | Reference | New K5 kernels | Change | Draft acceptance |
|---:|---:|---:|---:|---:|
| 1 | 31.04 (29.88–33.74) | 29.55 (28.56–31.24) | -4.8% | 39.0% → 36.1% |
| 2 | 52.71 (50.98–54.57) | 51.89 (50.30–53.14) | -1.6% | 59.9% → 58.6% |
| 4 | 78.49 (76.16–79.95) | 77.68 (72.89–79.17) | -1.0% | 60.4% → 59.3% |

The 131,025-token ledger took 61.773 s before and 63.85 s after the change. Exact repeats took 9 ms on both builds. Both retrieved all three codes and reused every input token on repeat. The candidate's lowest sampled available memory was 6.23 GiB on the head and 6.50 GiB on the worker. We sampled once per second.

Both builds passed all 20 label checks. All twelve fixed responses matched byte for byte by SHA-256. The same ten passed the grader and both builds missed the Python and slice questions.

[Individual waves](waves.csv) · [Retrieval, accuracy and memory](checks.csv)

## Greedy control

All 21 replies matched by hash between the builds. The table shows median aggregate tok/s across three waves of 192 output tokens per client. Small scheduling differences can still change how many drafts the engine tries. [Paired waves and draft counts](greedy.csv)

| Clients | Reference (range) | New K5 kernels (range) | Change | Matches |
|---|---:|---:|---:|---:|
| 1 | 30.06 (27.55–31.42) | 30.64 (30.63–30.70) | +1.9% | 3/3 |
| 2 | 56.54 (55.36–56.58) | 56.58 (56.02–57.10) | +0.1% | 6/6 |
| 4 | 76.48 (74.70–78.96) | 76.95 (75.68–77.61) | +0.6% | 12/12 |

## What changed

[The optional patch](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/2b83fc87c0334898f555a542dcc67112fa184800/patches/optional/k5-columns.patch) divides the output columns of the 5-bit EXL3 projections among additional warps. Each output still uses the original four K partitions, Tensor Core math, split count and accumulation order. The change uses existing scratch space. It requires rebuilding the Zig executable and CUDA module together. The larger blocks use distinct entry point names so a mismatched launcher fails lookup.

| Rows in a projection | Threads per block | Work per warp |
|---|---:|---|
| 1–8 | 256 | Four 16-column tiles |
| 9–16 with at most 48 blocks in the grid | 512 | Two tiles, with two loop iterations unrolled |
| 9–16 with larger grids | 128 | Eight tiles, with a different shared-memory layout for the reduction |

A row is a token position in a batch. For example, four clients with two drafts each can produce twelve rows. More threads helped the smaller grids, but applying the same layout everywhere slowed several large matrices. The 128-thread path rotates stripes across memory banks, skips a redundant barrier and avoids storing unused rows. K3, K4, K6 and K8 use the previous layout.

## Kernel timing and accuracy

Positive values are reductions in elapsed time. In each of four trials, the [projection verifier](../../tools/verify_projections.py) alternates old and new builds for eight paired CUDA event timings per shape. Each timing includes 32 launches with the same weights. We sum median times over 15 shapes, compute the percentage saved, then report the median percentage across trials. These tests isolate the kernels and include cache reuse.

| Rows | spark1 | spark2 |
|---:|---:|---:|
| 4 | 3.58% | 5.38% |
| 6 | 6.39% | 5.84% |
| 9 | 1.24% | 2.44% |
| 12 | 3.15% | 0.83% |

All **91 K5 cases per GPU** matched byte for byte in every trial, including 19 prefill conversions, stride padding, guard bytes and split counters. Additional comparisons matched on 96 cases per GPU across four other bit widths. The compiler also emitted different machine code for the unmodified MXFP8 W1 kernel. Twelve tile sizes from 1 to 128 rows produced identical W1 outputs and scale bytes on each GPU. This validation covers the tested inputs.

[Kernel trials](kernel.csv) · [Timing ranges](summary.csv) · [Initial screen](screen.csv)

The screen evaluated 16 temporary builds. The digit denotes column groups. The letters identify regular mapping (a), interleaved warps (s), skipping the first scratch barrier (e), two-step unrolling (u), bank rotation (x), rotation with barrier removal (y), masking inactive rows as well (z) and adding reduction unrolling (h). The screen ran once per build and guided the final launch policy.

## Server method

Both Sparks ran TP2 on the same checkpoint with the 2,200 MHz cap, four 1,048,576-token slots, 4,194,304 sharded KV tokens, native MTP and 1 GiB of projection cache per rank. Profiling and the earlier prefill pipeline were disabled. The 117 GiB startup check, 10 GiB reserve, 5 GiB sustained floor and 2 GiB hard floor stayed in place.

The [reference build](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/commit/0ba3bcd315a2373ffb2546e9100391f0a9fa0153) was already serving. The candidate started fresh. Both ran label checks before the ledger. The first ledger submission had zero KV reuse. Initial projection cache state and thermals can still differ. There was one long prompt per build and no test at the full context limit.

For each build, run the following on an otherwise idle server in a separate results directory. Set `BASE` to the API origin without `/v1` and `P25_BENCH` to the pinned checkout's `p25/bench` directory. The fixed-answer check uses the helper added in the previous release.

```bash
args=(--base "$BASE" --context 1048576)
python3 tools/check_nucleus.py "${args[@]}" > nucleus.jsonl
python3 tools/check_context.py "${args[@]}" --probe-128k --seed 517398 > long.jsonl
python3 tools/compare_p25.py "$P25_BENCH" "${args[@]}" --quality-only > quality.jsonl
python3 tools/bench.py "${args[@]}" --nucleus --tokens 256 1 2 4 4 2 1 1 2 4 4 2 1 > waves.jsonl
```

The extra control used the same four topics with sampling and thinking disabled. It ran on the candidate first and then on the restored reference after startup and label checks. Each stream's reply was hashed incrementally so chunk boundaries do not affect the comparison.

```bash
python3 tools/bench.py "${args[@]}" --greedy --tokens 192 1 2 4 4 2 1 2 1 4 > greedy.jsonl
```

For an A/B rebuild, stop both ranks with `./stop.sh`, run `K5_COLUMNS=0 ./prepare.sh` for the reference or `K5_COLUMNS=1 ./prepare.sh` for the candidate, then use `PROFILE=max-context ./start.sh`. The build flag has no effect at launch. For the isolated GPU checks, keep a copy of each build's `runtime/AllOpt.cubin` and run the following on each idle Spark.

```bash
python3 tools/verify_projections.py /path/to/reference.cubin /path/to/candidate.cubin
```
