# Seeded Q45 replay experiments

These are opt-in switches for the tuned eight-session Q45 profile on this branch.
A rebuild and a clean restart of both ranks are required. Mode 0 retains the
production sampler, internal checkpoints and existing depth policy. All other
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

For example, after preparing this branch and stopping an idle pair, run
`Q45_REPLAY=17 ./q45.sh start` on the head. Use the normal stop script and
restart without the override to go back to mode 0. For an exact release rollback,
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
