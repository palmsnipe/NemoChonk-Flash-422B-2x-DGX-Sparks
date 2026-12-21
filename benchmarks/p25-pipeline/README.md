# EXL3 prefill overlap and the target forward pass

> Historical benchmark. For these trial commands and patches, use the [archived revision](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/2b83fc87c0334898f555a542dcc67112fa184800/). See the [frozen build](../p25-final/README.md) for current results.

**Keep the projection pipeline off by default.** With profiling off, enabling it increased cold time to first token on a 131,025-token prompt from **64.24 to 66.05 seconds** (+2.8%). In the earlier profiled pair, the direction was reversed (63.55 to 61.93 seconds). Each configuration got one fresh start. The result is sensitive to run conditions and does not establish a speedup.

Skipping the last barrier in the grouped expert kernels saved **0.3%** in isolated W1 and W2 tests. The change is in the serving build. The measured difference is too small to infer a gain in end-to-end decode from three sampled waves per concurrency level.

## Server results

C1, C2 and C4 show aggregate decode in tokens per second with one, two and four simultaneous clients. The last column shows the lowest sampled available memory on each Spark.

| Run | Cold TTFT | Repeat | C1 | C2 | C4 | Head / worker GiB |
|---|---:|---:|---:|---:|---:|---:|
| Reference with profiling | 63.548 s | 9 ms | 30.81 | 53.64 | 80.48 | 6.12 / 6.54 |
| EXL3 pipeline with profiling | 61.925 s | 9 ms | 31.68 | 54.64 | 81.28 | 6.26 / 6.50 |
| Earlier reference without profiling | 62.426 s | 7 ms | 29.50 | 55.63 | 80.82 | 6.26 / 6.56 |
| Grouped expert change without profiling | 64.239 s | 10 ms | 29.88 | 51.75 | 82.40 | 6.27 / 6.56 |
| Grouped experts + pipeline without profiling | 66.046 s | 17 ms | 34.78 | 54.26 | 79.75 | 6.27 / 6.58 |

Compare the first two rows for profiled prefill and the last two for regular serving. The second run also collected two eager verification traces during the later short-prompt tests, so its decode rates are diagnostic only. The last three rows use normal serving settings. Of those, only the final row enables prefill overlap. The earlier reference comes from the [previous communication experiment](../p25-link/README.md). Separate launches, clocks under load and speculative acceptance all contribute noise.

The short decode prompts are below the 512-row threshold for the pipeline. Its higher C1 result coincided with a change in accepted drafts from 37.1% to 44.4% across the three waves. For C4, the reference ranged from 79.98 to 83.15 tok/s, which covers all three waves of the grouped expert build. At C2 the grouped build was slower in all three samples and accepted 60.9% of drafts versus 63.9% for the reference.

All five runs passed 20/20 label checks and retrieved all three codes on cold and cached requests. All 12 deterministic replies matched the baseline hashes. The same ten passed the grader each time. The existing `python` and `slice` failures remained.

[Server results](server.csv) · [Individual waves and draft acceptance](waves.csv) · [GPU timings](profile.csv) · [Target traces](eager.csv) · [Fresh prompts and exact repeats](repeat.csv)

## Cold versus warm projections

After the nine decode waves, we sent two new ledgers with the same seeds used for the earlier reference. Both had zero KV hits on the first request. The combined build took 62.47 and 62.19 seconds, versus 61.64 and 60.69 seconds on the earlier build. Each repeat correctly retrieved all three codes and reused the entire prompt in 7 and 6 ms. The lowest sampled available memory during these extra requests was 6.24 GiB on the head and 6.56 GiB on the worker.

Across all three ledgers, mean first-token latency went from 61.59 to 63.57 seconds (+3.2%). These runs span different launches and include both code changes. Only the first ledger has a matched test with the expert change alone.

## Where the time went

- Both GPUs staged 2,266 projections each across 22 prefill chunks. EXL3 time fell from 18.04 to 17.60 seconds on the head and from 18.29 to 18.22 seconds on the worker. These GPU spans overlap across the two machines. Blank fields in the reference indicate counters that were unavailable.
- Two eager target passes with four clients processed 12 rows each. Projections took roughly 30 ms and grouped W1 plus W2 took 28–30 ms per pass on each GPU. The eager runs include instrumentation overhead and are excluded from the normal graph timings.
- The complete CUDA module passed byte comparisons for both expert outputs across 11 routing shapes on each GPU. For the 12-row cases, the sum of median kernel times fell by 0.35% and 0.32%. We used six warmups and 101 timed repetitions, randomizing build order and streaming 128 MiB outside the timed region between builds.

[Full module results](kernels.csv) · [Candidate comparisons](variants.csv) · [K5 experiments](wide.csv)

The [grouped expert test](../../tools/verify-grouped-decode.cu) screened candidates with 51 timed repetitions. In `variants.csv`, `b` skips the final barrier, `d` reads routes directly, `p` adds padding, `r` limits registers and `s` restricts scale loads. `full` tests the rebuilt module. Direct route reads and register limits cost time. Interleaving K5 projection work slowed the 12-row test on both GPUs. We also tried skipping the first K5 barrier (`skip`), masking the upper rows (`upper`) and unrolling loops (`flat`, `flat2`). Results varied across shapes or devices and none of those K5 variants shipped. Positive saved percentages mean lower kernel time.

## What changed

The [projection pipeline](../../patches/p25/0020-pipeline-exl3-and-measure-target.patch) prepares weights for the next matrix on a second CUDA stream while the current projection is running. It pairs GDP query with key, value with gate, and feed-forward W1 with W2. The two matrices use separate halves of the existing 144 MiB scratch buffer. No extra weight cache or KV memory is required.

The pipeline runs only on eligible FP8 prefill pairs with at least 512 rows. Each matrix must be single-slice K5, fit in 72 MiB, and be ineligible for cache admission. The GPU waits on an event before consuming the second matrix. Other shapes and cache hits follow the original path. The prefill GEMM dimensions, rotations, scales and epilogue are unchanged.

The [expert patch](../../patches/p25/0021-skip-final-grouped-expert-barrier.patch) skips the final block-wide barrier in each grouped W1 and W2 loop. Threads still synchronize after filling shared memory and before reusing it for another group of eight. All threads in the block see the same route count. No arithmetic, route ordering or draft policy changes.

## How to reproduce

Use the [P25 placement method](../p25-placement/README.md#method) on two idle GB10s with matched 2,200 MHz GPU caps. Use a fresh start for each comparison. On the head, stop the current deployment and rebuild both ranks with the same patches before testing. Run one launch at a time.

```bash
# Exercise prefill overlap and sample two eager four-client verification passes
PROFILE=max-context PROJECTION_PIPELINE=1 P25_PROFILE=1 TRACE_TARGET=1 ./start.sh

# Normal serving, after stopping the previous run
PROFILE=max-context PROJECTION_PIPELINE=0 P25_PROFILE=0 TRACE_TARGET=0 ./start.sh
```

For these tests we used a 1 GiB projection cache per GPU, four fixed 1,048,576-token slots and 4,194,304 sharded FP8 KV tokens. The 117 GiB preflight check, 10 GiB allocation reserve, 5 GiB sustained and 2 GiB hard watchdogs stayed active. Memory observations sample system MemAvailable once a second and can miss shorter dips.

Each launch ran 20 label checks, a cold 131,025-token retrieval with an exact repeat, twelve deterministic questions, then nine sampled short-prompt waves. Decode is aggregate tok/s from the first streamed token to the last completion. Results use the median of three waves for each client count, 128 generated tokens per client, temperature 0.7 and top-p 0.95. Rates vary with draft acceptance. These prompts do not fill the four slots.


To reproduce the sequence, set `BASE` to the API origin without `/v1` and `P25_BENCH` to the pinned checkout's `p25/bench` directory. Use a separate output directory for each launch.

```bash
args=(--base "$BASE" --context 1048576)
python3 tools/check_nucleus.py "${{args[@]}}" > nucleus.jsonl
python3 tools/check_context.py "${{args[@]}}" --probe-128k --seed 82735 > long.jsonl
python3 tools/compare_p25.py "$P25_BENCH" "${{args[@]}}" --quality-only > quality.jsonl
python3 tools/bench.py "${{args[@]}}" --nucleus --tokens 128 1 2 4 4 2 1 2 1 4 > waves.jsonl
# Additional cold prompts on the combined build, after the decode waves
for seed in 87412 87413; do
  python3 tools/check_context.py "${{args[@]}}" --probe-128k --seed "$seed" > "$seed.jsonl"
done
```
