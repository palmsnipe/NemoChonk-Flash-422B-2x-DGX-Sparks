# Captured target verification for deterministic Q45

This branch adds an opt-in alternative to [mode 49](../replay/README.md).
Use `Q45_REPLAY=177 ./q45.sh start` on an idle pair prepared from this
branch. Use `Q45_REPLAY=49` to select the deterministic control again.
An unset variable selects mode 51 on this tuned profile in v0.11.0. Changing modes requires a
clean stop of this deployment first.

## What changes

The entropy governor can request a single proposal at widths 5–8.
Trial 34 previously captured the maximum depth for those widths. With
eight requests, verifying one draft needs 16 target rows and verifying
two needs 24. Both shapes occur frequently in sampled code.

- Capture the missing one-draft sampled graphs at widths 5–8, each for
  short and normal contexts. Depth two at widths five and six retains
  the eager fallback when the graph is absent.
- After the full tensor-parallel target and vocabulary gather, put the
  entropy reduction and target draw in rank zero's graph. The worker
  completes its stream, waits for the decision broadcast and applies
  the same rollback and catch-up as the head. Both devices still run
  the entire target model and all ten selected experts.
- Prepare position-keyed target parameters before launching the graph.
  Store them in the last unused row of the existing 24-row draft
  buffer. Check extent and alignment, including packed proposal records.
  Use the first row for entropy results after the last proposal.
  Skip unused copies of proposal logits on unpacked wide sampled paths.
  The full-width packed proposal algorithm remains unchanged.

There is no new persistent tensor pool. CUDA graph metadata still costs
memory. All launch and runtime guards apply. Greedy, narrow batches and
prefill use their previous algorithms. The check for a valid captured graph
is shared by both ranks. No per-request debugging options are required.

## Checkpoint consistency

In the first comparison, an extra shared 8K workload exposed three
different responses out of eight. Restoring the last 16-aligned checkpoint
left fewer than 128 tokens to process. The existing code split the last
two control tokens into a separate forward pass. Computing from an earlier
checkpoint kept them in the same pass. The server logs showed 66 + 2
versus 68 rows at position 8,176.

Both modes now check whether the restored position is exactly the completed
mark that the final grid chunk would create for this prompt. In that case
the last two control tokens keep the original grouping. Short unrelated
matches retain the old boundary. This applies to the completed-split modes
(bit 16) on this branch. Changing prefill geometry can change seeded output
compared with an earlier build. At 12K, 11 of 64 first tokens changed on
each of two checkpoint sources compared with the old mode 49 replay.
The sources continued to agree with each other.

## Reproduction

The comparison uses a prepared, otherwise idle TP2 pair, 8 slots,
524,288 tokens per slot, 4,194,304 total KV positions, 2 GiB projection
cache per GPU, vision, and the same Q45 build settings. The tests replace
volatile prompt state. Choose fresh output names for each run.

```bash
source q45/profile.sh
verification_suite() {
    local label=$1 url="http://$API_HOST:$PORT"
    python3 -B q45/replay/probe.py "$Q45_ROOT" "$url" grid >"logs/$label.jsonl" || return 1
    python3 -B q45/replay/answers.py "$url" || return 1
    python3 -B q45/code/sustained.py "$Q45_ROOT" "$url" >"logs/$label-long.jsonl" || return 1
    python3 -B q45/verify/trace.py "$Q45_ROOT" "$url" >"logs/$label-trace.jsonl"
}
Q45_REPLAY=49 ./q45.sh start
verification_suite tref
# After confirming that the pair is idle
./q45.sh stop
Q45_REPLAY=177 ./q45.sh start
verification_suite tgraph
python3 -B q45/code/report.py logs tref tgraph
python3 -B q45/verify/report.py logs tref tgraph
python3 -B q45/verify/python_check.py "http://$API_HOST:$PORT"
python3 -B q45/verify/python_check.py "http://$API_HOST:$PORT" --typed
python3 -B vision/check_api.py "http://$API_HOST:$PORT" 524288
python3 -B q45/v09/effort.py "http://$API_HOST:$PORT"
```

The width test uses the server's production metrics. Mean draft depth is
draft count divided by full-width rounds and width. The gap column is the
median of each client's 95th-percentile stream gap in milliseconds.
Throughput includes the narrower tail after the first request finishes.
These counters do not provide individual CUDA kernel or round timings.

## Results with the corrected prefill boundary

The [paired runs](paired.csv) used the same binary on both GPUs and both
launches. Mode 49 ran first, then mode 177. Warm aggregate decode tok/s
counts output tokens after the first in each stream over the interval from
the earliest first token until the last stream finished. All timed input
tokens in the table were cached. Short code ran once per width. The
remaining workloads show the median of three eight-client waves.

| Workload | Mode 49 | Mode 177 | Change |
|---|---:|---:|---:|
| Short sampled code, 1 request | 57.54 | 57.06 | −0.8% |
| Short sampled code, 2 requests | 94.84 | 94.39 | −0.5% |
| Short sampled code, 4 requests | 143.06 | 142.53 | −0.4% |
| Short sampled code, 8 requests | 173.25 | 172.70 | −0.3% |
| 16K code, greedy | 140.50 | 144.57 | +2.9% |
| 16K code, sampled | 127.61 | 127.23 | −0.3% |
| High entropy control | 132.97 | 133.19 | +0.2% |
| Python, sampled, up to 256 tokens each | 115.26 | 116.30 | +0.9% |

**Keep graph verification experimental.** Greedy and widths below five
are unchanged controls. Their variation exceeds the observed differences
on sampled code. Python accepted 2,545 of 4,033 proposals in both modes.
All 111 timed responses matched by input and output fingerprints and token
counts. This test does not execute generated code or fill the four million
KV positions.

At 12K, each checkpoint source restored 12,272 of 12,341 tokens. Both
modes agreed on the 128 one-token checks and reproduced 19/19 regrouped
answers. First-token latency was 240 and 238 ms for mode 49, 238 and 247 ms
for mode 177. Before correcting the prefill boundary, these four observations
were 334, 322, 328 and 321 ms. This small sample measures reuse of one
specific checkpoint shape.

All 60 additional [width-test responses](widths.csv) matched. That
includes the eight shared archive prompts that had diverged on the first
build. This archive case had six full hits on the control and five on
the candidate. Throughput fell from 100.53 to 85.11 tok/s (−15.3%).
This is a real workload slowdown in that run, but the unequal prefill work
prevents attribution to verification alone. Three extra candidate waves
with the same inputs and seeds all reproduced the same eight outputs.
The first had zero full hits and ran at 69.5 tok/s. The next two had
eight full hits apiece and ran at 126.7 and 126.2 tok/s, with reversed
submission order on the last wave.

The concurrent digit check passed 8/8 on both modes. The candidate passed
15 reasoning checks, PNG, WebP, JPEG and an image tool call. Both builds
scored 4/8 on strict Python trace formatting. The candidate produced all
eight expected numerical sequences, but four were strings inside arrays.
Asking explicitly for an integer array improved the candidate's strict
score to 6/8. The check treats malformed output as a failure.

Peak-load testing used short synthetic requests and shared archives up to
16K. Minimum available memory sampled every two seconds during the final
candidate suite was about 6.36 GiB on the head and 6.89 GiB on the worker.
The startup minimum of 117 GiB, 10 GiB reserve, 1,792 MiB vision allowance,
5 GiB four-second floor and 2 GiB hard floor were unchanged. A fresh start
requires an idle pair. The head passed with little extra memory.
