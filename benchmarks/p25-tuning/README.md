# P25 verification and KV staging

The deployed max-context profile enables batched sampled verification and grouped history transfers. Both changes reduce the time spent on their specific operations. The largest end-to-end improvement in this run was at four clients. Long cold prompts still take about a minute at 128K.

## Serving results with profiling off

| Clients | Sampled before → after, tok/s | Change | Greedy before → after, tok/s |
|---:|---:|---:|---:|
| 1 | 35.15 → 34.28 | −2.5% | 36.01 → 34.36 |
| 2 | 50.61 → 50.98 | +0.7% | 52.17 → 51.52 |
| 4 | 62.82 → 70.40 | +12.1% | 63.92 → 68.97 |

These are single end-to-end measurements for four fixed prompts. The one-client and greedy paths do not use the new sampled verifier. The 12.1% gain exceeds what verification timing alone explains. Use the individual trials below to judge variability. In a separate three-wave decode test the final median was 54.40 tok/s at two clients and 78.35 tok/s at four.

Four concurrent cold prompts averaged 17.96 s to first token on the final run, up from 16.47 s. Prefill throughput was 2,070 versus 2,082 tok/s. The maximum streaming gap rose from 1.11 s to 1.35 s. These single trials do not establish an improvement in prefill latency.

## Validation

- On **each** GB10, 324 stream comparisons produced identical accepted counts and emitted token IDs between scalar and batched CUDA verification. Cases include two to four streams, depths one through three, forced acceptance and rejection, and soft distributions with distinct seeds and sampling parameters.
- All six Zig test suites passed. The KV test covers input validation, broadcast order, empty history and group cleanup after a failed enqueue. A clean patch replay produced identical engine sources.
- Every run passed 20 distinct-stream checks across sampled and greedy decoding, both embedded retrieval checks, prefix reuse of 12,288 tokens and the 128K cold and cached ledger checks.
- All five runs scored 10/12 on the pinned strict JSON suite. The same Python comprehension and slice tasks failed before and after. On a final recheck the comprehension returned the right digits as strings and the slice included an extra 11. The GPU tests establish equivalence on their test inputs only. They do not prove that stochastic conversations always produce identical text.

Cold TTFT for 131,025 tokens was 64.926, 62.144, 62.052 s on the deployed build, with a median of 62.144 s. The original baseline measured 62.155 s once. Between trials, four short requests replaced the active histories. The server reported zero cached input tokens for each cold trial. Each immediate repeat reused all 131,025 tokens and took 7, 9, 9 ms respectively. The CSV lists the initial run for each configuration.

## What the CUDA measurements show

| Measurement | Profile | Batch | Grouped |
|---|---:|---:|---:|
| Two active streams, verification per round on spark1 | 1.800 ms | 0.998 ms | 1.007 ms |
| Four active streams, verification per round on spark1 | 3.540 ms | 1.010 ms | 1.026 ms |
| Four active streams, verification per round on spark2 | 3.628 ms | 1.024 ms | 1.011 ms |
| Four active streams, target pass per round on spark1 | 97.20 ms | 97.74 ms | 97.14 ms |
| 128K KV staging on spark1 | 554 ms | 506 ms | 385 ms |
| 128K KV staging on spark2 | 535 ms | 510 ms | 357 ms |
| Cold TTFT, one 128K prompt | 62.542 s | 62.781 s | 62.482 s |
| Two-client sampled decode, median | 49.24 tok/s | 53.25 tok/s | 51.07 tok/s |
| Four-client sampled decode, median | 75.94 tok/s | 76.13 tok/s | 77.72 tok/s |

Batching reduced the four-stream verification step by about 72% on both ranks. Target inference still took about 97 ms per round on each GPU. Grouping cut the staging step by 24% on spark1 and 30% on spark2 relative to the batch-only build. Staging accounted for less than 1% of total cold prefill before grouping. These component wins leave little scope for a large overall speedup.

The [individual decode waves](waves.csv) overlap across trials. The first four-stream wave used cold short prompts and subsequent waves could reuse them. Draft acceptance and request scheduling vary. Results may differ on other workloads.

## Method

Two DGX Sparks served one tensor-parallel model. Each trial started both ranks fresh with the same P25 CUDA module, FP8 sharding, a 1,024 MiB projection cache per rank, 6,144-token chunks, latency scheduling and a shared draft cap of two. `PROFILE=max-context` allocated four fixed slots of 1,048,576 tokens each, or 4,194,304 tokens in total. The probes test behavior up to 131,025 tokens in a slot. They do not fill all four slots to capacity.

The preflight floor was 117 GiB per Spark. The engine estimated 114.667 GiB including the 10 GiB startup reserve. Both watchdogs stayed enabled with a 5 GiB threshold for four seconds and a hard 2 GiB threshold for two samples. The minima in [results.csv](results.csv) are Linux MemAvailable sampled once per second during the HTTP tests. Subsecond dips can be missed.

| Trial | CUDA events | Batched sampled verification | Grouped KV |
|---|---|---|---|
| reference | off | off | off |
| profile | on | off | off |
| batch | on | on | off |
| grouped | on | on | on |
| final | off | on | on |

The reference used the previous P25 build at `7b9ad91`. The event-only build used patches 0001–0004. The two optimization trials used the same binary with patches 0001–0006. Compare `profile` with `batch` to isolate verification and `batch` with `grouped` to isolate transfer grouping. Event collection adds overhead. The unprofiled runs are the relevant pair for the overall serving comparison.

## Reproduce

Apply the recipe build on the stopped cluster. The extra scalar/batched correctness test runs on each idle Spark with a CUDA driver and standard Python. Copy the test script to the worker if it only has deployment files.

```bash
python3 tools/verify_mtp.py runtime/AllOpt.cubin
```

Use a fresh launch per trial, changing the three flags to match the table. Run on an otherwise idle cluster. Set `BASE` to the head's LAN endpoint without `/v1` and `SUITE` to the pinned upstream checkout's `p25/bench` directory. The reference predates the flags. The current build also supports the unbatched path for comparison.

```bash
PROFILE=max-context P25_PROFILE=1 BATCH_VERIFY=1 GROUP_KV=0 ./start.sh
python3 tools/check_nucleus.py --context 1048576 --base "$BASE"
python3 "$SUITE/bench_suite.py" --base "$BASE" --tag tune --prompt-tag tp-tune-0817 \
  --tests prefill,cold4,prefix --out "$(mktemp)"
python3 tools/check_context.py --context 1048576 --base "$BASE" --probe-128k --seed 82735
python3 tools/compare_p25.py "$SUITE" --base "$BASE"
python3 tools/bench.py --context 1048576 --base "$BASE" --nucleus --tokens 192 4 2 2 4 4 2
```

On each rank, read the CUDA events before stopping. Use the corresponding rank number in the historical Docker name.

```bash
docker logs nemochonk-p24-rank0 2>&1 | python3 tools/p25_events.py --prefill-tokens 131023
```

## Reading the measurements

- [events.csv](events.csv) reports each rank separately. The 22 contiguous prefill chunks cover 131,023 tokens before the final pair. CUDA times are in milliseconds. Expert work overlaps other kernels so the join time measures waiting and zero W1/W2 entries do not mean those kernels were skipped. Do not add the two ranks’ wall times.
- Shared sampled rounds are grouped by **active** streams. The per-round columns are medians over all recorded rounds at depth two, including the tails of larger waves. The target forward pass was already batched. The new path writes draft logits directly in step order and launches one acceptance kernel for the batch.
- In [results.csv](results.csv), `sampleN` and `greedyN` measure 512 generated tokens divided by wall time for four fixed prompts, including prefill, with N clients. Each prompt generates 128 tokens. `decodeN` measures aggregate output tokens per second from the first streamed token to the last completion, using the median of three 192-token waves per concurrency. These use different prompts. Only the second metric omits the initial wait. The reference predates the extra waves.
- `cold4_s` is mean time to first token with four simultaneous cold requests totaling 49,962 input tokens. `cold4_tps` is the suite's prefill rate and `max_gap_s` its maximum streaming gap. The 128K cold and exact-repeat tests use the same ledger and require all retrieval codes to match. Single-run wall times can vary with scheduling and clocks.
