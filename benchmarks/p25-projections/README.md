# P25 target verification and EXL3 projections

## Full server results

These initial measurements compare the same tasks with profiling off. They include prefill, sampling and scheduling as well as GPU work. Each test generated 512 tokens across four prompts.

| Clients | Sampled before → after, tok/s | Change | Greedy before → after, tok/s |
|---:|---:|---:|---:|
| 1 | 34.28 → 35.38 | +3.2% | 34.36 → 36.19 |
| 2 | 50.98 → 51.42 | +0.9% | 51.52 → 52.40 |
| 4 | 70.40 → 62.81 | -10.8% | 68.97 → 61.79 |

The four-client result varied between runs. We repeated the four simultaneous requests five more times per mode on the candidate, alternating sampled and greedy waves. Each wave used the same four tasks after replacing the histories and required zero cached tokens. The [five repeats](retest.csv) gave a sampled median of **67.45** (66.38–69.84) tok/s and a greedy median of **69.82** (69.63–70.36) tok/s. The older build only has a single matched end-to-end run. The data do not establish an overall four-client improvement.

In the separate first-token-to-finish test, two-client sampled throughput went from 54.40 to 54.19 tok/s and four-client throughput from 78.35 to 77.27 tok/s. These are medians of three short waves. Draft acceptance and scheduling vary, and small changes are within the observed spread. See [individual waves](waves.csv) and the [full table](results.csv).

### Cold prefill

[Cold request data](prefill.csv) includes elapsed times for one client and four clients. Four clients sent 49,962 tokens combined. Mean time to first token changed from 17.96 to 15.72 seconds, with prefill throughput increasing from 2,070 to 2,129 tokens/s. The 12,238-token probe got slower (6.26 to 6.79 seconds), and the 25,038-token probe changed little (11.17 to 11.12 seconds). These one-pass results vary with scheduling and warmup.

### 128K retrieval

| Build | Three cold runs (seconds) | Cold median (seconds) | Cached runs (milliseconds) |
|---|---|---:|---|
| original | 64.926, 62.144, 62.052 | 62.144 | 7, 9, 9 |
| normal | 61.433, 61.827, 62.843 | 61.827 | 9, 9, 7 |

Each run measured time to first token with the same 131,025-token ledger. Four short requests displaced the old histories before each extra run. All [cold probes](retrieval.csv) had zero cached input tokens. Every repeat reused all input tokens, and all three codes were retrieved correctly in both conditions. The initial measurements are also in results.csv.

All 20 isolation responses passed on each build across greedy and sampled modes with one to four simultaneous clients. The two shorter retrieval probes passed and the prefix test retained 12,288 input tokens. Both builds scored 10/12 in the strict JSON suite, missing the same Python comprehension and slice tasks. These checks do not measure general model quality. During the normal HTTP suite the lowest sampled MemAvailable was 6.24 GiB on the head and 6.55 GiB on the worker, measured once a second.

## Profiled runs

The target column measures the model forward pass that evaluates the proposed tokens. The medians include all shared sampled rounds at that active stream count, including tails of larger requests. Both runs used two drafts per stream. The prefill spans cover 22 chunks totaling 131,023 tokens before the last pair. [Per-rank CUDA events](events.csv) include individual component times. The two ranks run concurrently.

| Per-rank timing | spark1 before → after | spark2 before → after |
|---|---:|---:|
| Two-stream target, ms/round | 71.46 → 70.87 | 71.47 → 70.85 |
| Four-stream target, ms/round | 97.14 → 95.57 | 97.06 → 95.56 |
| EXL3 projection path, seconds | 17.56 → 17.25 | 17.58 → 17.79 |
| Two all-reduce spans combined, seconds | 10.02 → 12.12 | 8.93 → 9.02 |
| Total prefill, seconds | 62.36 → 63.89 | 62.35 → 63.90 |

The target pass improved modestly. The conversion microbenchmark below covers only one operation inside the full projection path. The prefill spans include variable synchronization waits, and time in an all-reduce can include waiting for the other rank. This profile does not identify the link as the cause. Overlapped experts are recorded as join time, so zeros in the W1 and W2 event columns do not imply zero work.

## Scope and reproduction

Two DGX Sparks ran NemoChonk Flash 422B A24B Preview EXL3 3.0 bpw with native MTP and two shared drafts. The max-context profile used four fixed 1,048,576-token slots, 4,194,304 tokens total with FP8 KV sharding, grouped transfers, batched sampled verification, a 1,024 MiB projection cache per GPU and 6,144-token prefill chunks. The 117 GiB preflight floor, 10 GiB startup reserve, and 5 GiB sustained and 2 GiB hard watchdog limits stayed unchanged. Full-capacity allocation was checked at startup. The longest retrieval prompt in these runs was 131,025 tokens.

The [six-patch reference](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/c061945cd24ef32400f8492f6aefda53886906cd) and this candidate use the same Zig engine, checkpoint and launch settings. Only the CUDA module changed on the cluster. Build each module in a separate stopped checkout using the recipe and keep the two versions of `runtime/AllOpt.cubin` for comparison. On each idle Spark with the recipe's CUDA toolchain, use the reference module first.

```bash
python3 tools/verify_projections.py reference.cubin candidate.cubin
nvcc -arch=sm_121a -O3 tools/verify-grouped-decode.cu -lcuda -o bench-expert
REPS=31 ./bench-expert reference.cubin candidate.cubin
```

For HTTP measurements, follow the [P25 tuning protocol](../p25-tuning/README.md#reproduce) with `BATCH_VERIFY=1` and `GROUP_KV=1`. Restart both ranks between profiled and normal launches. The table of HTTP results compares the previous `grouped` run (`control`) to `forward` with CUDA events enabled, and the previous `final` run (`original`) to `normal` with events disabled. Those reference runs were recorded earlier on the same cluster. The additional one-client decode test on the new build used `python3 tools/bench.py --context 1048576 --base "$BASE" --nucleus --tokens 192 1 1 1`.

## What changed in the kernels

[Patch 0007](../../patches/p25/0007-vectorize-fp8-projections.patch) rearranges work within a block to convert four adjacent 16-column K5 tiles to FP8. A 1,152-byte shared array allows aligned eight-byte stores. Partial or unaligned tiles keep the original path. There is no new persistent allocation.

Both ranks matched the original outputs byte for byte across 66 projection cases, including 14 prefill cases and 52 small-batch decode controls. The test also checks counter resets, output guards and row padding. The conversion-only estimate below weights the ten full matrix shapes by their frequency in the trunk. It excludes cache hits, GEMMs, synchronization and the rest of the model. It is **not** a prediction of time saved per prefill chunk. The timing uses eight alternating groups of ten launches per module with synthetic weights. Repeated weights can remain cached.

| Rank | Weighted conversion time before | After | Reduction |
|---|---:|---:|---:|
| [spark1](combo-0.csv) | 44.47 ms | 34.02 ms | 23.5% |
| [spark2](combo-1.csv) | 44.53 ms | 34.22 ms | 23.2% |

The CSV rows with `rows=0` and `offset=0` are the conversion measurements. In file order the multipliers are 24, 40, 40, 40, 40, 40, 12, 12, 4 and 4.

[Patch 0008](../../patches/p25/0008-hint-routed-expert-weight-reuse.patch) gives the GPU a cache eviction hint for grouped 3-bit W1 and W2 loads. Tiles serving up to eight routed rows favor early L2 eviction. Larger tiles favor retention for another pass. There is no change to sampling, routing, precision, split reductions or guard thresholds.

All 11 grouped expert shapes matched W1 and all four W2 split outputs byte for byte on each GPU. We timed 31 iterations after six warmups per shape with randomized build order and a 128 MiB cache scrub per pair. These are sums of median W1 and W2 times in microseconds. A row here is one token position in a model pass. Four clients with two drafts per client can produce 12 verification rows.

| Rows / local tiles | [spark1](combo-exp0.csv) before → after | [spark2](combo-exp1.csv) before → after |
|---|---:|---:|
| 1 / 5 | 263.7 → 226.8 | 268.3 → 231.2 |
| 6 / 27 | 1,064.0 → 1,044.4 | 1,070.7 → 1,050.7 |
| 12 / 51 | 1,943.4 → 1,936.3 | 1,942.4 → 1,935.2 |
| 12 / 29 | 1,146.8 → 1,125.5 | 1,142.8 → 1,124.1 |
| 31 / 16 | 802.6 → 814.6 | 810.2 → 814.0 |

The 31-row stress case regressed slightly. It is above the current 16-row speculative verification limit. The benefit at 12 rows depends on how many local experts the requests share. We also tested splitting dense projections across two warp teams, transposing the expert MMA, exchanging packed weights between lanes and changing 6-bit output-head loads. None gave a consistent improvement on the target shapes, so they were excluded.
