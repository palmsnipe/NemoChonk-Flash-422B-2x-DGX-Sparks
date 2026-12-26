# Q45 v0.9.0 on two GB10s

This release builds on v0.8.0 (a543935) and keeps the same model, routing to ten experts per token, and the same FP8 KV layout. The test profile uses **8 × 524,288 tokens**, 4,194,304 total, sharded across both ranks. Vision stays enabled with 2,048 MiB of projection cache per rank, two idle banks and 7,168-token prefill chunks. The startup planner, engine memory checks, 1,792 MiB vision allowance, 10 GiB reserve and watchdogs are unchanged.

[Extended 64K and 128K expert overlap comparison](extended/README.md) · [Timing ranges and output matches](extended/medians.csv)

## Defaults and overrides in v0.9.0

For the [v0.10.0 defaults](../v010/README.md), a normal tuned launch uses trial 34. Use trial 2 explicitly to reproduce the v0.9.0 overlap policy.

Build and sync using the [Q45 instructions](../README.md). The [tuned profile](../../README.md#install-on-the-head) enables overlap by default with eight 512K slots, vision, 2,048 MiB of projections, RAM-only idle banks, dynamic drafts, 7,168-token chunks and selector mode 1. Other profiles retain the earlier decode path. All rebuilt Q45 profiles use the native reasoning fix. Check both rank logs for the same trial and experts=10. Restart between trials. The ranks check the mode and embedded selector hash during the peer handshake.

| Launch | Change relative to control |
| --- | --- |
| `./q45.sh start` | Default for the tuned profile, expert overlap (trial 2) |
| `Q45_TRIAL=0 ./q45.sh start` | Control with native reasoning levels only |
| `Q45_TRIAL=1 ./q45.sh start` | Medium-context parallel selection |
| `Q45_TRIAL=2 ./q45.sh start` | Concurrent routed experts during decode |
| `Q45_TRIAL=4 ./q45.sh start` | Adaptive shared speculative depth for 5–8 streams |

The three performance changes are independent bits. Only individual bits were benchmarked. Keep the grid-resizing experiment off. Returning to trial 0 restores the v0.8.0 performance paths. Returning to the v0.8.0 build also restores its reasoning behavior.

### Reasoning levels

The chat endpoint passes explicit reasoning effort to the checkpoint's Tekken settings. Minimal and low select low, medium and high select high, xhigh and max select max. Explicit thinking flags take precedence. With no effort, the previous behavior is preserved. An explicit level adds 12 prompt tokens in these tests. Switching levels changes an early prompt prefix, so keep a level fixed when measuring cache reuse. This setting can change generated tokens and latency. It is not a strict output budget.

### Medium selection

Inspired by [TensorFold b3f36060](https://github.com/ashhart/TensorFold/commit/b3f36060d4d184d3d85948dd3575c4aae44254f4). The experimental kernel partitions eligible rows above 8,192 positions, with four partitions below 32,768, eight until 65,536 and sixteen thereafter. It keeps Q45's ordering, tie handling and Q17 fallback. It reuses score scratch. Pure prefill is unaffected. The release cubin still has its original executable fingerprint.

### Expert overlap

The existing prompt branch now also handles eligible 1–24 row decode batches in trial 2. After mixer input projection, the expert stream runs the shortcut router and local routed experts concurrently with the mixer and first reduction. It joins before consuming the routed output. The decode split-K scratch comes from the branch's unused prompt workspace, with separate counters. No changes to expert selection, quantization or reduction precision.

### Wide speculation

For 5–6 active streams choose two or three drafts. For 7–8 choose one or two. The scheduler compares the estimated marginal accepted tokens per request with the cost of the extra draft. The cost priors are 18% and 24% respectively. It captures the shorter graph as well as the original, respects output and KV tails, and keeps the 24-row verification ceiling. These are active widths, so a wave that starts with eight clients can also exercise smaller widths.

## Results on two Sparks

Median aggregate decode in tok/s over three timed waves at each width. The control uses the experimental binary with the performance bits off. These workloads turn thinking off, so the control also checks that the reasoning change preserves the untuned path. The stable column is the separate v0.8.0 run.

| Workload | Clients | Stable | Control | Medium Top-K | Expert overlap | Adaptive drafts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sampled | 1 | 56.41 | 53.52 | — | 58.81 | — |
| Sampled | 4 | 102.05 | 89.46 | — | 103.05 | — |
| Sampled | 5 | 105.42 | 103.52 | — | — | 105.25 |
| Sampled | 6 | 117.85 | 115.76 | — | — | 119.85 |
| Sampled | 7 | 136.43 | 134.78 | — | — | 130.60 |
| Sampled | 8 | 143.80 | 142.38 | — | 144.85 | 137.59 |
| Cached 16K coding | 1 | 43.53 | 43.71 | 43.54 | 45.86 | — |
| Cached 16K coding | 4 | 87.23 | 86.58 | 104.30 | 90.17 | — |
| Cached 16K coding | 8 | 127.24 | 124.30 | 125.96 | 133.38 | — |
| Cached 56K coding | 1 | — | 42.65 | 42.58 | — | — |
| Cached 56K coding | 2 | — | 55.20 | 55.07 | — | — |

**Initial short-context results.** The extended test above informed the new overlap default. Medium selection and adaptive wide drafts remain opt-in. It gained 4.9% and 4.1% against control at one and four cached 16K clients with all 15 outputs identical. At eight clients the gain was 7.3% versus control and 4.8% versus stable, with 18 of 24 outputs matching control. Adaptive depth dropped from 1.98 to 1.92 drafts per sequence per full-width round at eight clients compared with stable. Its throughput fell at both seven and eight clients.

The medium selector's four-client 16K result is confounded by different outputs and fewer verification rounds. Only 6/12 outputs matched control and one wave took 39 rounds versus 45. The kernel alone was slower at 16K. At 56K all nine generated answers matched and the throughput change was −0.2% at each width. The 56K retrievals started with different cached prefixes, so only the fully warmed follow-ups are timed for comparison.

### Accuracy and limits

* All nine Zig test targets passed, including token fixtures using the local tokenizer. Counts overlap across imported targets. Selector comparisons against Q17 passed 576/576 on each GPU, including mixed lengths, ties and non-finite inputs through 524,288 positions.
* Both the old and new endpoint answered 15/15 basic reasoning probes correctly. On the multiplication probe the old low/high/max returned 24/24/24 completion tokens. The new levels produced 20/24/33. For each task, the second low request reused the full prompt. These probes test protocol behavior, not model quality on hard reasoning tasks.
* Each performance variant matched all 31 short greedy response hashes against control and passed 26 sampled exact-copy responses at widths 5–8. Each tested 16K and 56K retrieval returned its assigned ticket. JPEG, PNG, WebP and image-to-tool checks passed. The timed prompts are text only.
* Longer greedy code was sensitive to run conditions. Even stable versus control matched 27/39 16K responses. Medium matched 21/39 and overlap 33/39 against control. Sampled generations can diverge even with fixed seeds. The suite checks answer accuracy separately. No claim of general quality equivalence or simultaneous full-window saturation.
* Minimum observed available memory during the main measured intervals on head/worker was 6.65/7.10 GiB for medium, 6.49/6.96 GiB for overlap and 6.42/6.92 GiB for adaptive drafts. Samples every 0.5 seconds are approximate. Neither watchdog tripped.

### Reproduction

Run each profile separately on an idle pair. Start the control with `Q45_TRIAL=0 ./q45.sh start` and use the private LAN vision gateway. The sampled waves use temperature 0.6, top-p 0.95 and seeds 423 + client index + 8 × repetition. Two waves are code and one is prose. Priming uses four output tokens. Timed requests allow 96. Aggregate decode counts tokens after each client's first token, from the first response token in the wave to the last completion. The short greedy waves check accuracy and can differ in initial cache occupancy.

```bash
source q45/profile.sh
url="http://$API_HOST:$PORT"
python3 -B q45/v09/effort.py "$url"
python3 -B q45/bench.py "$Q45_ROOT" "$url" eight-v09 --context 524288 --subset checks
python3 -B vision/check_api.py "$url" 524288
python3 -B q45/bench.py "$Q45_ROOT" "$url" eight-v09 --context 524288 --subset all > control.jsonl
# Restart with one experiment, repeat checks and choose a subset.
python3 -B q45/bench.py "$Q45_ROOT" "$url" eight-v09 --context 524288 --subset short > overlap.jsonl
python3 -B q45/v09/report.py control.jsonl overlap.jsonl > comparison.csv
```

Use `long` for the selector, `short` for overlap and `wide` for adaptive drafts. Run `medium` separately on trial 0 and 1 for 56K. For the standalone selector check, compile q45/long/check.cu as in the existing [long-context tests](../long/README.md) with -DQ45_MEDIUM and the generated medium.cu include directory.

[Stable compared with control](results/ref.csv) · [Effort](results/effort.csv) · [Selector microbenchmarks](results/selector.csv) · [16K selector](results/medium.csv) · [56K selector](results/medium-medium.csv) · [Overlap](results/overlap.csv) · [Adaptive drafts](results/wide.csv)
