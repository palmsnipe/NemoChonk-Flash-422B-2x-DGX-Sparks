# Experimental Q45 serving changes

Based on the v0.12.1 recipe. The Alexbob0 source revision, Q45 CUDA modules and
checkpoint are unchanged. This branch patches the Zig server and scheduler. The implementation here adapts ideas from the
[TensorFold 1.5.0 release](https://github.com/ashhart/TensorFold/releases/tag/v1.5.0)
and PRs [12165](https://github.com/ashhart/TensorFold/pull/12165),
[10886](https://github.com/ashhart/TensorFold/pull/10886) and
[12182](https://github.com/ashhart/TensorFold/pull/12182) to the two-rank Mistral 5 path.
It does not install upstream LaneHost or change model math.

Build both ranks together following the [Q45 instructions](../README.md).
The proposal payload changes the TP wire. A distinct handshake digest prevents
mixing the two builds. Stop the owning recipe before starting a different pair.

For eight 512K slots leave `Q45_SERVING` unset to enable telemetry and
tool parsing (9). Remove any old `Q45_SERVING=0` override to inherit the
default. Set `Q45_SERVING=13` in the head's `local.sh` to add sampled
edit-copy, then sync and restart both ranks. Other layouts keep 0.
Edit-copy and benchmark mode require deterministic replay (default 51
on the tuned profile). The experimental depth controller and prefill
scheduler were removed. Bit 2 is reserved. Old settings 2 and 15 are rejected.

Add the values below to select features independently. The default 9 is
1 + 8. In normal operation clients cannot change these flags.

| Value | Feature |
|---:|---|
| 1 | Per-slot delivery intervals and accepted/drafted token counters in `/metrics`. Gaps exclude TTFT and the time between requests. Tokens queued in the same round have zero intervening scheduler time. |
| 4 | Sampled edit proposals from the same request's prediction or prompt. Require a unique suffix of 5–12 tokens within the last 16,384 source tokens on every lane of a shared round with at least two drafts. Otherwise use the existing MTP path. Skip proposals for four rounds after a complete miss. The target samples each position with the original keyed draws, then broadcasts acceptance and restores per-lane state. No extra graphs or KV allocations. |
| 8 | Preserve Tekken control markers inside quoted JSON strings across token boundaries. Match dotted or quoted function names against the exact request allowlist. No short-name matching or execution from prose. |

Metrics use fixed slot numbers and never include request text. Draft counters
cover the single-stream speculative and shared MTP paths. Existing greedy
wide-copy rounds and the separate two-lane fallback are outside that breakdown.
For a tool response the server buffers arguments for validation, so use wall
time and exact tool/argument checks instead of streaming token rate.

## Run the current comparison

Set `Q45_SERVING=bench` only on an isolated test pair. This mode allows
a per-request `q45_serving` override. An omitted field uses 9 and an explicit
zero selects the control. Remove the setting, sync and restart after testing.
The following commands use the
same request seeds at each setting. Files contain token counts, timings and
SHA-256 digests. No generated code is executed.

```bash
source q45/profile.sh
url="http://$API_HOST:$PORT"
python3 q45/serving/bench.py "$url" 0 code edit tool >control.jsonl
python3 q45/serving/bench.py "$url" 9 code edit tool >default.jsonl
python3 q45/serving/bench.py "$url" 13 code edit tool >copy.jsonl
python3 q45/serving/report.py control.jsonl default.jsonl copy.jsonl
```

Each code and edit sweep begins with a 12-token warm-up. Comparisons use
wall-clock aggregate decode (sum of tokens after the first in each stream
divided by the time from earliest first content to last completion).
The edit microbenchmark measures prefix reproduction at a fixed output limit.
The separate rewrite task checks a complete file against an expected edit.

For the full sequence use `bash q45/serving/compare.sh`. Its report uses
the first control for each workload as the reference. To include the installed
stable engine as a separate reference, run the same `bench.py` script against
it with mask `-1` and workloads `code edit tool` before switching engines.
Pass that file first to `report.py`. Mixed cases intentionally vary the
incoming document's header to avoid a cache hit and have no digest comparison.
Use fresh document headers for subsequent mixed runs if those prompts remain cached.

When launching from a transient systemd service use `ExitType=cgroup` to
keep the rank's memory watchdog alive after the start script returns. Check
the watchdog PID on each Spark before testing. The comparison script checks
both before each wave. Keep per-request overrides disabled outside testing.

## Archived two-Spark results, 2026-12-27

These measurements come from [the original experimental build](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/commit/905a2542aafd12bd709befa3dabd8c51c0649eb9).
The old masks 2 and 15 include the removed scheduler. The current comparison
uses 9 and 13 instead. No throughput figure below represents a fresh run
with the new default combination.

[All 80 waves](results.csv) include the installed v0.12.0 control (mask -1),
the v0.12.1-based test build with experiments off (0), individual features,
and the combination (15). The test used the same Q45 CUDA modules, eight
524,288-token slots, 4,194,304 KV tokens, vision, 2 GiB projections per
rank, ten experts, replay 51, and original memory thresholds. Each wave
ran on both ranks together. Temperature was 0.6 with top-p 0.95, fixed
per-lane seeds, and reasoning disabled. Tool calls used temperature zero.
This tests short coding, editing and concurrent prefill, not full context capacity.

| Isolated comparison | Off | On | Waves per setting |
|---|---:|---:|---:|
| Slot telemetry, eight coding streams | 129.58 tok/s | 132.37 tok/s | 4 |
| Adaptive depth, eight coding streams | 129.58 tok/s | 128.56 tok/s | 4 |
| Adaptive depth, 128-token edit prefix | 250.76 tok/s | 235.54 tok/s | 2 |
| Adaptive scheduling, incoming prompt TTFT | 4.70 s | 5.40 s | 2 |
| Adaptive scheduling, longest stream pause | 1.17 s | 1.40 s | 2 |
| Sampled copy, 128-token edit prefix | 248.90 tok/s | 273.31 tok/s | 2 |
| Sampled copy, full warm rewrite | 261.02 tok/s | 262.21 tok/s | 3 |
| Tool parser, warm batch of four | 617 ms | 607 ms | 3 off, 4 on |

Means exclude warm-ups. Coding uses the two reversed sequences in `ab` and
`confirm`. Each edit-prefix comparison uses the controls immediately bracketing
its two trials. Mixed tests send a new document 400 ms after seven coding
requests start. The pause column measures the largest gap between SSE content
events in each wave. Tool and rewrite means exclude cold inputs.

- Telemetry recorded all 760 inter-token gaps per 8 × 96 wave and 325
  accepted drafts out of 488 per wave. Variation between repeats was larger
  than the apparent throughput gain.
- The governor shortened some verification batches and reverted slow trials.
  The two mixed runs each yielded six extra rounds. Both incoming prompts
  waited longer. Keep the existing scheduler.
- Sampled copy matched 1,280/1,280 proposals on unchanged prefixes and
  1,275/1,344 on complete warm rewrites. The prefix ends before the requested
  change. The full-file test includes the change and sustained no clear gain.
- The tool parser passed the quoted-name, escaped-string, embedded-marker
  and unknown-tool unit checks. Live calls checked the exact function name
  and JSON arguments. Buffered tool results have no meaningful SSE decode rate.

| Concurrent coding requests | Stable | Test build off, two runs | All enabled, two runs |
|---:|---:|---:|---:|
| 1 | 39.22 | 37.05 / 39.28 | 32.20 / 39.46 |
| 2 | 61.18 | 58.67 / 61.77 | 55.01 / 63.55 |
| 4 | 92.30 | 92.60 / 87.23 | 94.28 / 92.28 |
| 8 | 133.32 | 132.19 / 120.30 | 134.12 / 133.71 |

These are aggregate tok/s from complete concurrency sweeps. At eight streams
both all-enabled runs were within 1% of the original stable run. Two runs
cannot establish a general speedup. Telemetry and tool handling were selected
for observability and correctness. Sampled edit-copy remains opt-in.

Every comparable feature-on output matched its control digest (210/210,
including warm-ups). Across all masks and controls, 64/64 full rewrites
and 48/48 tool calls passed their task-specific checks. Each individual mask
and the combined mask scored 8/8 on the separate digit check. The combined
run passed JPEG, PNG, WebP and image-to-tool checks. Seeded agreement
does not measure the correctness of arbitrary generated programs.
