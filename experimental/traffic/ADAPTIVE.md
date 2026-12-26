# Adaptive grouped EXL3 dispatch

Starting with v0.12.0, adaptive dispatch is the build default for the [tuned eight-session 512K profile](../../README.md#install-on-the-head) with trial 34 and replay 51. It supersedes the [row-count-only dispatch](README.md#what-changed) in commit `a7ab570`. Leave `Q45_TRAFFIC` and `Q45_W2` unset to follow the profile. Rebuild with `Q45_TRAFFIC=0` for the original grouped kernels.

## Selection

`recordBatch` provides the number of sequences for the target pass. The policy is scoped to that pass and shared with the overlapping expert branch. It chooses the function when recording a CUDA graph, or at the equivalent call for eager execution. Changing the active batch reuses the graph for that width and depth. No new device graph, kernel, calibration run, or GPU synchronization is required. The peer handshake covers the CUDA module and the dispatch source.

| Active target sequences | Rows including drafts | W1 | W2 |
|---|---:|---|---|
| 2 or 8 | up to 8 | stock | cache8 |
| 2 or 8 | 9–24 | cache16 | cache16 |
| 1, 3–7 | any | stock | stock |
| Prefill, unsupported layouts or invalid geometry | any | stock | stock |

The earlier experiment improved every paired wave at two and eight requests, but lost four of five at four requests. This rule uses those measured widths. The row count alone is ambiguous. For instance, four sequences at four positions each and eight at two positions each both have 16 rows. Only the latter uses cache16. W1 also requires the 3-bit rotated layout. The logged width is the number of sequences actually scheduled. As individual clients finish, an eight-request wave can contain narrower batches.

## Serving test

Two GB10 Sparks in TP2 with the same weights and launch settings on both builds. Eight fixed slots of 524,288 tokens, 4,194,304 KV tokens, vision, 2 GiB projection cache per rank, 10 routed experts, trial 34 and replay 51. The 117 GiB admission threshold, 10 GiB startup reserve, 5 GiB four-second watchdog and 2 GiB hard guard were unchanged.

The [paired data](adaptive.csv) use a fresh v0.11.0 run followed by the candidate, [identical coding tasks and seeds](../w2/matrix.py), and fully cached short prompts. Temperature 0.6, top-p 0.95 and up to 256 output tokens per reply. Rates exclude each stream's first token. Median rates are aggregate tokens/s by wave. Pooled change uses total post-first tokens divided by summed decode spans. Small sequential tests are sensitive to system variation. This run does not establish long-context behavior or full-capacity headroom.

| Requests | Waves | v0.11.0 tok/s | Adaptive tok/s | Median rate change | Pooled change | Wins |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 37.26 | 36.82 | −1.18% | −1.96% | 2/5 |
| 2 | 5 | 52.80 | 53.75 | +1.80% | +1.63% | 4/5 |
| 4 | 8 | 83.03 | 83.13 | +0.12% | +0.87% | 5/8 |
| 8 | 8 | 116.845 | 119.22 | +2.03% | +2.33% | 8/8 |

The eight-request paired changes ranged from +0.66% to +5.95%. Pooled throughput improved 1.66% in the release-first block and 3.46% in the candidate-first block at that concurrency. Four-request throughput was effectively flat, with −0.04% pooled change in the confirmation block. Single-request throughput was lower despite stock selection at width one. System variation remains important at this scale. Across all 26 waves, pooled throughput rose 1.30%. These results compare the full candidate with v0.11.0. They do not isolate policy overhead against the previous experimental build.

## Checks

- First-use records on both ranks agreed for all 22 observed shared verification shapes. At 16 rows, four sequences used stock W1/W2 via a graph and eight used cache16 W1/W2 in eager mode. At 24 rows, the eight-sequence graph also used cache16 on both projections.
- All 111 timed coding responses (27,331 generated tokens per build) and 45 controls matched on output hashes, token counts, finish reasons, tool calls and thinking counts. All 26 timed waves matched speculative draft and acceptance totals. The code samples were compared for deterministic replay, not executed for correctness.
- Both builds passed 8/8 reference answers and read BIRCH from JPEG, WebP and PNG, including the structured tool call. Checkpoint reuse matched at 21,504 tokens for the solo branch, 25,600 with a waiting peer and 27,593 on retry.
- The original CUDA module was byte-identical. All 92 GPU projection cases passed across both ranks. The isolated checks ran alongside the CPU build for correctness only. There were 631 Zig test executions across suites including repeated imports, plus 28 repository tests.
- Lowest one-second MemAvailable samples were 6.484/6.974 GiB on the release and 6.449/6.951 GiB on adaptive for spark1/spark2. Both watchdogs remained active.

## Reproduction

Follow the [Q45 setup](../../README.md) on a separate, idle pair with eight slots and vision. Use the tuned settings and run `./prepare.sh` with `Q45_TRAFFIC` and `Q45_W2` unset. Startup verifies the same module and dispatch policy on both ranks. The test deployment used separate worktrees with the same pinned base assembly and AllOpt binary. The candidate rebuilt the server and compared the embedded CUDA module against the earlier validated one.

1. Run [the original paired protocol](../w2/README.md#reproduction) on stock and then the candidate. Use labels `baseline` and `adaptive`, the same root for the results, and the benchmark scripts from the experimental checkout. This replaces resident prompt histories.
2. While still on the candidate, collect the additional block below. After restoring v0.11.0, repeat its answer and vision checks and collect this same additional block with `label=baseline`. Both blocks use 256-token caps. The additional block changes project IDs and seeds.
3. Run `python3 -B experimental/w2/report.py "$results" --candidate adaptive --reverse` from the experimental checkout with no existing output CSV in the results directory.

```bash
source q45/profile.sh
python3 -B experimental/w2/matrix.py "$Q45_ROOT" "http://$API_HOST:$PORT" --reverse >"${results:?}/${label:?}/reverse.jsonl"
```

Before stopping the candidate, save the lines containing `[Traffic] replay` from each rank’s container logs. Run `python3 -B experimental/traffic/check_dispatch.py head.dispatch worker.dispatch` to check the geometry, observed function choices and agreement across ranks. The [observed records](adaptive.dispatch) show first use per shape. They are host-side dispatch diagnostics, not timings or counts of individual GPU kernel launches.
