# Certified top-p search for Q45

This experiment builds on [deterministic replay](../replay/README.md).
It leaves the production default unchanged. To compare the two variants,
use an idle, prepared 8 × 524,288 deployment, start each mode separately on
the head and stop both ranks with `./q45.sh stop` between runs. The same
branch build supports both modes.

| Q45_REPLAY | Sampling | Checkpoint and draft policy |
|---|---|---|
| 49 | Original full scans | Completed split, fixed prefill boundaries, entropy governor |
| 113 | Certified search, no proposal packing | Same as 49 |

Both runs use all 10 selected experts per token, sharded 4,194,304 total KV
positions, vision, 2 GiB projection cache per rank and unmodified guards.
The 117 GiB launch threshold, 10 GiB reserve, 1,792 MiB vision allowance
and runtime floors of 5 GiB sustained for four seconds and 2 GiB hard still
apply. No new persistent device buffers are required.

## How the fast path works

For the first partition-function pass, each CUDA thread retains up to twelve
logits above a provisional threshold of max(min-p threshold, max logit − 7T).
The extra shared memory is 12 KiB per block. Each row keeps its original
maximum, total probability mass, search interval and per-thread order.

The block uses the small set only if **every** thread fits and its combined
mass reaches the required top-p mass. Above the provisional threshold all
qualifying candidates are present. At or below it the accumulated mass already
guarantees a successful search step. A spill or a failed mass check falls back
to the pinned full scan. Both paths use the same BF16 stopping criterion and
full-vocabulary Gumbel draw, including tied logits. The search shortcut preserves the dynamic cutoff.

The coupled target already selects the committed token. The new shared draft
path therefore skips saving the per-step rejection distributions. The proposal
and verification rows still cancel the lane salt and use the same absolute
position keys. Only the sampled paths change. Greedy performance is a control.

The sampler is extracted at build time from the SHA-checked Q45 source and
modified by [certified.patch](certified.patch). The original engine, model,
AllOpt module and the existing rejection sampler stay in place. The new CUDA
module is checked against an executable-section fingerprint, then included
in the rank handshake.

## Reproduce

After preparation, from the recipe root, use this function once per mode.
Run the stop command separately after verifying the pair is idle. The probes
displace cached prompts. They store timings and response fingerprints and
never execute generated code.

```bash
source q45/profile.sh
run_coding_test() {
    local mode=$1 label=$2 url="http://$API_HOST:$PORT"
    Q45_REPLAY="$mode" ./q45.sh start || return 1
    python3 -B q45/replay/probe.py "$Q45_ROOT" "$url" grid >"logs/$label.jsonl" || return 1
    python3 -B q45/replay/answers.py "$url" || return 1
    python3 -B q45/code/sustained.py "$Q45_ROOT" "$url" >"logs/$label-long.jsonl"
}
run_coding_test 49 ref49
# Stop the idle pair before running the second mode.
./q45.sh stop
run_coding_test 113 code113
python3 -B q45/code/report.py logs ref49 code113 > comparison.csv
```

Compile compare.cpp with a C++17 compiler, the CUDA include path and -lcuda.
Pass the deployed AllOpt.cubin and newly built certified.cubin to the executable
on each idle Spark. The kernel probe uses deterministic synthetic BF16 rows,
including a flat distribution, tied values, a shortlist-shaped tail, a single
overfull thread, and varying temperatures, min-p and top-p settings.

## Kernel measurements

Both GB10 GPUs matched the reference on 20,736 sampled rows each. Timings
are microseconds per call over 128 launches. These synthetic measurements
do not include model inference.

| Distribution | Rank 0 reference → fast | Rank 1 reference → fast |
|---|---:|---:|
| Concentrated, 8 rows | 479.27 → 151.62 | 479.34 → 151.64 |
| Concentrated, 24 rows | 302.04 → 154.10 | 304.07 → 159.80 |
| Dominant maximum, 24 rows | 303.43 → 151.10 | 300.16 → 153.45 |
| Forced overflow, 24 rows | 325.70 → 355.04 | 325.57 → 352.22 |

The fallback is slower because it also checks the mass certificate.

## Paired TP2 results

**Keep mode 49 for deterministic experiments.** The new sampler improves the
isolated kernel on concentrated rows, but the change did not improve sustained
coding throughput. Mode 113 remains opt-in.

| Warm workload with eight clients | Mode 49 tok/s | Mode 113 tok/s | Change |
|---|---:|---:|---:|
| Independent code, 96-token limit, one wave | 163.94 | 172.51 | +5.2% |
| 16K archive, greedy, 64-token limit | 144.03 | 144.03 | 0.0% |
| 16K archive, sampled, 64-token limit | 127.34 | 125.44 | −1.5% |
| High entropy control, sampled | 132.47 | 131.88 | −0.4% |
| Python modules, sampled, 256-token limit | 117.29 | 116.19 | −0.9% |

[Raw counters by wave](comparison.csv) include widths 1, 2 and 4 for the
short test. The other rows are medians of three eight-request waves. Rates
count generated tokens after the first per client over the interval from
earliest first token to last completion. Every timed prompt was fully cached.
Sampled code used temperature 0.6 and top-p 0.95. The Python waves changed
seeds each round. Runs were sequential, one launch per mode, with no
thermal controls. These are decode tests. They do not measure time to a
working software change or fill all four million KV positions.

- All 111 paired responses matched by input fingerprint, output fingerprint
  and token count. Both modes also reproduced all 19 regrouped answers.
- Two different source prompts restored 12,272 of 12,341 tokens. The first
  reused request took 319 and 330 ms in mode 49, then 332 and 360 ms in
  mode 113. The respective cold source prompts took 5.89–6.00 seconds.
  All 64 seeds agreed across sources, and both modes agreed for the 128
  one-token comparisons and the longer greedy and sampled checks.
- The new build passed eight concurrent digit checks, 15 reasoning checks,
  PNG, JPEG and WebP recognition, plus the image tool call. These checks
  cover selected prompts and cannot guarantee identical logits across all
  prompts or devices.
- The three Python waves accepted 2,545 of 4,033 drafts in both variants.
  Reducing time spent on unsuccessful verification and the
  [target forward pass](../v010/README.md#where-the-gpu-time-went) remains
  a more promising direction than further sampler tuning.

### Stable release control

A fresh v0.10.0 launch ran the same three sets of eight warm Python prompts
after the two deterministic builds. It delivered 118.87, 118.08 and 107.62
tok/s, a median of **118.08 tok/s**. Mode 49 was within 0.7% of this median.
The production rejection sampler uses seeds differently. All 24 requests
had the same input fingerprints but different output fingerprints between
the release and mode 49. Treat the release as a workload comparison only.
Add `--release logs/release-long.jsonl` to the report command to include
the control from a separate run of sustained.py on the release.
