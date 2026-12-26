# Seeded Q45 replay experiments

The tuned eight-session Q45 profile uses mode 51 in v0.11.0. The original experiments below use mode 0 as the v0.10.0 baseline.
A rebuild and a clean restart of both ranks are required. Mode 0 retains the
v0.10.0 sampler, internal checkpoints and existing depth policy. All other
modes require Q45_TRIAL=34. The launcher passes the same value to both ranks
and includes it in the startup handshake.

| Q45_REPLAY | Sampling | Tail checkpoint | Draft policy |
|---|---|---|---|
| 0 | Standard rejection sampling | Internal | Production |
| 1 | Coupled | Internal | Production |
| 3 | Coupled | Grid fallback | Production |
| 7 | Coupled | Grid fallback | Measured cost |
| 11 | Direct target for sampled requests | Grid fallback | Sampled MTP off |
| 17 | Coupled | Completed split | Production |
| 49 | Coupled | Completed split | Target entropy |
| 51 | Coupled | Completed split with [shared slice retention and slot selection](../team/README.md) | Target entropy |
| 113 | Coupled, experimental certified sampler | Completed split | Target entropy |
| 177 | Coupled, experimental graph verification | Completed split | Target entropy |

For example, after preparing this branch and stopping an idle pair, run
`Q45_REPLAY=17 ./q45.sh start` on the head. Use the normal stop script and
restart without the override to return to mode 51. Use an explicit `Q45_REPLAY=0` for the old policy. For an exact release rollback,
use the untouched v0.10.0 deployment. Switching modes discards volatile prompt state.

## Sampling

Pass an explicit integer seed and keep the rendered prompt and sampling
parameters fixed. The first draw of the request PRNG is read from a copy.
A counter based on the absolute input position selects a fresh key at each step.
Proposal and target rows cancel the pinned CUDA sampler's batch-index salt.
The draw no longer depends on arrival order, lane packing, how many drafts
were accepted, or when an output budget forces direct decode.

Every target row uses the existing full-vocabulary top-p sampler with the
request's temperature and min-p. Take the longest consecutive run of matching
proposal and target draws, then commit the target's first mismatch or bonus.
Only the verified prefix and one target draw advance the stream. The original
rank-zero decision broadcast, rollback and catch-up are retained. Scratch is
reused after the draft logits are dead. There is no added persistent GPU pool.

This is exact with respect to the direct sampler **for the same target logits**.
A given seed has a different meaning than it did under rejection sampling.
The coupling can accept fewer proposals. Small changes in actual logits,
prefill geometry, prompt bytes, or the sampler implementation can still change
text. An omitted seed retains the server's fallback behavior.

## Checkpoint test

Two source prompts share a long archive with a held-out target. Rotate all
eight slots between sources and verify a cold source. Issue the same target
with max_tokens=1 across 64 seeds. That removes draft acceptance as a cause.
The first target reads the source checkpoint. Subsequent requests read the
target's exact snapshot. Compare responses by seed, with the same target
request fingerprint, then compare sampled and greedy 64-token continuations.

* Internal mode captures recurrent state inside a larger prefill operation.
* Grid fallback skips that internal mark and lets existing completed checkpoints
  and exact prompt snapshots serve replays.
* Completed split cuts the last eligible prefill operation at the usual aligned
  mark. It uses the normal full checkpoint save after that pass, then computes
  the remaining suffix. The checkpoint pass never sees the donor suffix.
  Modes 17 and 49 also apply the existing 2,048-token active-slice rule
  when idle. Otherwise a change in the arrival order of siblings can turn
  one 2,100-row operation into 2,048 rows plus 52. This is a combined
  mitigation. Additional forward passes can increase cold prompt latency.

## Adaptive comparison

Mode 7 combines Q45's marginal-acceptance and round-time policy with shared
prompt checkpoints. It compares the last draft's estimated yield with its cost
at widths five through eight. It periodically retries full depth. The production
control also has dynamic depth at narrower widths.

Mode 49 adapts [TensorFold's governor](https://github.com/ashhart/TensorFold/commit/caafcb1f14c00ddf1642c5b45d04236217fb55e8).
We retained the standalone probability signal, policy thresholds and hysteresis
under Apache-2.0. The CUDA reduction and Q45 scheduling rules are local.
Rank zero reads the first verified target distribution per stream each round,
before any potentially invalid proposal suffix. It reduces raw BF16 logits
to four probabilities on the GPU, then transfers 16 bytes per stream.
For a sampled batch of at least five, a strict majority requesting shallow
verification caps the next round at one draft. The existing graph geometry
and output allowance still cap the batch. The signal never selects a token.

The underlying Q45 engine remains pinned to Alexbob0's sources with the
recipe's existing modifications. The current TensorFold lane scheduler is a
different implementation. Its MXFP4 bucket launch fix targets a different
expert path and is not applied to these EXL3 weights.

## Reproduction

On an otherwise idle test pair, use the Q45 source checkout pinned by the
recipe. Run one command per corresponding launch, using a fresh log path.
The test rotates synthetic prompts through all slots and will displace live
cache entries. It does not record generated text.

```bash
source q45/profile.sh
url="http://$API_HOST:$PORT"
# mode 1
python3 -B q45/replay/probe.py "$Q45_ROOT" "$url" internal >logs/internal.jsonl
# mode 3
python3 -B q45/replay/probe.py "$Q45_ROOT" "$url" grid >logs/grid.jsonl
# mode 7
python3 -B q45/replay/probe.py "$Q45_ROOT" "$url" adaptive >logs/adaptive.jsonl
# mode 11
python3 -B q45/replay/probe.py "$Q45_ROOT" "$url" direct >logs/direct.jsonl
# modes 17 and 49 use the same grid workload
python3 -B q45/replay/probe.py "$Q45_ROOT" "$url" grid >logs/split.jsonl
python3 -B q45/replay/probe.py "$Q45_ROOT" "$url" grid >logs/entropy.jsonl
# unmodified release
python3 -B q45/replay/probe.py "$Q45_ROOT" "$url" stable >logs/stable.jsonl
python3 -B q45/replay/report.py logs/{internal,grid,adaptive,direct,split,entropy,stable}.jsonl
```

For the independent kernel check, build check.cpp with a C++17 compiler,
the CUDA include directory and -lcuda. Pass the built sampling.cubin,
AllOpt.cubin and concentration.cubin in that order on each idle Spark.

## Two-Spark results, December 26, 2026

Implementation `0028c2d` was tested with the same local Q45 EXL3 checkpoint,
TP2, 8 × 524,288, 4,194,304 total sharded KV positions, 2,048 MiB projections
per rank, vision, ten experts per token, overlap 3 and shared prompt checkpoints.
Launch checks retained the 117 GiB floor, 10 GiB planner reserve and 1,792 MiB
vision allowance. Both guards remained at 5 GiB for 4 seconds and 2 GiB hard.
No weights, clocks or model settings were changed for this test.

[Run-level results](results.csv) · [Per-request fingerprints](audit.csv)

### Where repeatability was lost

The CUDA sampler incorporates the physical row number into the random draw.
The older speculative loop also consumed a new PRNG value per round. Varying
draft length could therefore change the variates for subsequent positions.
The independent CUDA probe on each Spark counted 671/896 differences versus
row zero before cancellation. Across 3,072 target-row checks per GPU, coupling
produced no mismatches. The GPU top-probability test also passed on both
nodes, including invalid-input fallback.

For short, cached, independent prompts, modes 3 and 11 matched on all 15
sampled responses at widths 1, 2, 4 and 8. Mode 3 gave 50.43, 84.65, 132.20
and 164.60 aggregate tokens/s, versus 27.41, 46.98, 78.54 and 120.92 for
direct decoding. Those are single waves. They isolate speculation within
the new sampling scheme. The release already has speculative decoding.

### Recurrent checkpoint consistency

The target was 12,341 tokens. The two sources shared 12,292 and 12,295 tokens
with it. Both could donate the 12,272 checkpoint. Each arm used the same
64 target seeds. The two TTFTs are the first target replay after each source.

| Mode | First-token agreements | Tokens restored | Replay TTFT (ms) | Cold source TTFT (s) |
|---|---:|---:|---:|---:|
| 1, internal | 50/64 | 12,272 | 325 / 322 | 6.14 / 5.19 |
| 3, grid | 64/64 | 7,168 | 2,212 / 2,187 | 6.58 / 5.18 |
| 7, grid and cost | 64/64 | 7,168 | 2,192 / 2,189 | 6.16 / 5.18 |
| 17, completed split | 64/64 | 12,272 | 319 / 320 | 5.93 / 5.81 |
| 49, completed split and entropy | 64/64 | 12,272 | 332 / 330 | 6.10 / 5.86 |

This isolates a dependence on the source prefill path even with generation
capped at one token. It does not identify a specific faulty GPU instruction.
Grid fallback alone still let arrival order change prefill geometry. Between
the two grid launches, 15/24 greedy and 21/24 sampled shared code responses
matched. The source slot and cold prompt order differed. The two completed
split launches agreed on all 128 first-token probes and all 72 timed responses,
including 24 greedy and 24 sampled code responses. Repeated waves reuse the
same snapshots. These are targeted regression checks, not independent samples
of model quality or a guarantee of bitwise identity for arbitrary workloads.

### Draft depth

Aggregate client decode uses total completion tokens less one per request
divided by the interval from the first emitted token to the last completion.
The figures below are medians of three warm waves at concurrency eight.
Each code arm used 16,436–16,437 prompt tokens, 64 output tokens at most,
temperature 0 or 0.6 and top-p 1 or 0.95 respectively. Invented names used
32 prompt tokens, a 128-token budget, temperature 1, top-p 1 and different
matched seeds per repetition. Each timed request reused its exact prompt.

| Profile | Greedy code | Sampled code | Invented names |
|---|---:|---:|---:|
| v0.10.0 release | 147.55 | 133.21 | 125.08 |
| 3, grid control | 152.68 | 130.08 | 116.06 |
| 7, grid and measured cost | 138.01 | 131.34 | 125.89 |
| 17, completed split control | 142.41 | 125.17 | 116.48 |
| 49, completed split and entropy | 143.96 | 127.61 | 132.27 |

Versus the release, mode 49 measured −2.4% on greedy code, −4.2% on
sampled code and +5.7% on invented names. These compare the whole feature
set. Changing the sampler and prefill path can change the outputs, even
with the same request. The release reproduced 10/19 regrouped short answers.
Mode 49 matched 19/19. These comparisons use the eight-wide result as the
reference, then match the same bodies at widths one, two and four, in reverse
order and as the four sampled lanes in a mixed batch. They test consistency,
not code quality. The v0.11.0 tuned profile favors repeatability. Use mode 0 to compare the original sampling policy.

Compare 7 with 3 and 49 with 17. Only the last pair reproduced all timed
outputs. At full width the entropy policy cut average depth from 1.985 to
1.012 on invented names. Accepted proposals rose from 33.56% to 47.75% of
attempts, while total accepted proposals fell from 1,082 to 932. Avoiding
wasted attempts paid for more rounds. Median throughput rose 13.6%. Sampled
code improved 1.9%. Greedy batches do not use the entropy controller.
Small differences are within plausible run-to-run variation. The experiments
were sequential with one launch per configuration, with no thermal controls.

The completed split and entropy build passed the concurrent digit task (8/8),
15 reasoning-effort checks, three image formats and the image tool-call check.
The full build passed 11 Zig suites including repeated dependency tests. Both
vision and text-only patch stacks applied cleanly to the pinned source.
These runs do not fill all four million KV positions or grade generated code.

Run `python3 -B q45/replay/answers.py "$url"` for the concurrent digit check.
To recreate audit.csv, give report.py the same inputs and add
`--audit audit.csv`. The wave counters in that file repeat once per client.
