# Grouped EXL3 weight reuse on two GB10s

This report covers the original row-count experiment at `a7ab570`. The [current adaptive policy and benchmarks](ADAPTIVE.md) use the scheduled sequence count as well.

Build-time experiment on top of v0.11.0 and the [W2 investigation](../w2/README.md). Reproduce the original row-count rule at `a7ab570` with `Q45_TRAFFIC=1` and `Q45_W2` unset. From v0.12.0 the same flag selects adaptive dispatch. The two experiments replace the same call sites.

## What changed

At eight streams the earlier target trace attributed 23.5% of summed GPU kernel time to grouped W1 and 20.7% to grouped W2. These are kernel durations, which can overlap. Each projection uses 4,128,768 bytes of packed 3-bit weights per expert (7,168 × 1,536). The stock grouped kernels traverse that expert’s weights once per eight local rows. Expert routing can send several tokens to one expert during speculative verification.

The candidate shares packed words between neighboring lanes and transposes the Tensor Core operation. The 16-row path decodes each weight fragment once and applies it to up to two separate eight-row activation tiles. It keeps the same per-row K partitions, accumulation order and 16 KiB shared reduction buffer. W1 preserves the clamp, BF16 rounding and FP16 rotation. W2 keeps four FP32 partials and the stock final reduction. There is no new persistent weight buffer.

| Verification rows | W1 | W2 |
|---:|---|---|
| 1 | cache8 | cache8 |
| 2–8 | stock | cache8 |
| 9–24 | cache16 | cache16 |
| Other shapes or prefill | stock | stock |

The dispatch key is the row count entering the grouped kernel. The actual benefit depends on how many of those rows share an expert. W1 stays on stock for unrotated outputs or other bit widths. The model still routes to 10 experts. The three TTGAI layers are unchanged.

## Isolated results

[Rank 0](pair0.csv) and [rank 1](pair1.csv) give median CUDA event times in microseconds, with nine rotated samples per kernel. Each GPU used 48 of its own layer 7 experts and seeded synthetic inputs. All six variants per projection matched v0.11.0 byte for byte across 92 projection cases, including repeat execution and masked slots. The checks cover W1 activations, W2 FP32 partials and the BF16 result after the unchanged final reduction. Both GPUs were idle before the probes.

| Pattern | W1 cache16 time saved | W2 cache16 time saved |
|---|---:|---:|
| Mixed local routes, 1–24 rows | 0.83% | 0.25% |
| Rotating routes, 3–24 rows | −0.02% | 0.35% |
| Same 10 experts, 10–24 rows | 33.95% | 42.45% |

Values are medians of paired reductions across both ranks. In the last case 10–16 rows take one pass instead of two, and 24 take two passes instead of three. None of the mixed cases sent more than seven rows to one expert. Bypassing L1 and limiting loads to 24 active lanes both regressed typical cases in these tests. The running candidate uses only the cacheable variants. Explicit weight traversals follow from the loop bounds. DRAM counters require administrator access on these hosts, so the timings do not measure physical bytes saved.

## Serving comparison

The head and worker ran the original v0.11.0 (`73ef74e`) and then the candidate on the same TP2 pair. Both used Q45, 8 × 524,288 slots, 4,194,304 total KV tokens, 2 GiB projection cache per GPU, vision, trial 34, deterministic replay 51 and shared checkpoints. The 117 GiB admission threshold, 10 GiB reserve, 5 GiB four-second watchdog and 2 GiB hard guard stayed in effect.

[Paired coding waves](paired.csv) use the [W2 protocol](../w2/README.md#paired-serving-test) with fresh runs of both builds, fully cached prompts, paired seeds and up to 256 generated tokens per reply. The median is aggregate decode throughput after first tokens. Pooled throughput uses total tokens after first tokens divided by total decode time. These are short-prompt measurements with sequential build order. They do not measure full-window performance or cold prefill.

| Concurrent requests | Waves | v0.11.0 tok/s | Candidate tok/s | Median rate change | Faster waves | Pooled change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 37.25 | 37.30 | +0.13% | 2 | −1.92% |
| 2 | 3 | 54.10 | 55.15 | +1.94% | 3 | +1.51% |
| 4 | 5 | 81.80 | 81.08 | −0.88% | 1 | −1.06% |
| 8 | 5 | 116.79 | 120.49 | +3.17% | 5 | +2.58% |

At eight streams the paired changes ranged from +0.85% to +6.15%, with a median paired improvement of 2.32%. Removing the largest win leaves a pooled gain of 1.66%. This is a sensitivity check, and the table includes every wave. At four streams the release won four of five waves. Across all 16 waves pooled throughput increased 0.79%. Keep the experiment opt-in for further eight-stream testing. A follow-up should compare multiple alternating boots and real routing distributions before promotion.

- 69/69 coding replies and 37/37 controls matched on output hashes, token counts, finish reasons, thinking counts and tool-call counts. All 16 timed waves matched on drafted and accepted tokens, with 16,579 generated tokens per build. The replay checks did not execute generated code.
- Both builds passed 8/8 reference answers, the JPEG, WebP and PNG BIRCH tests and the structured record call. Checkpoint reuse reached 21,504 tokens for the solo branch, 25,600 with a waiting peer and 27,593 on retry.
- Minimum sampled MemAvailable was 6.41/7.01 GiB (spark1/spark2) on the release and 6.50/7.03 GiB on the candidate. Samples were one second apart. This is not a full-window stress test.
- The candidate passed 28 repository tests and 627 Zig test executions across suites, including repeated imports. Startup verified identical binaries and profile settings on both nodes.

## Reproduce

Use a fresh Q45 checkout of `a7ab570` configured for eight slots and vision. With the pair stopped, run `Q45_TRAFFIC=1 ./prepare.sh` on the head as in the [recipe](../../README.md). Verify the same build on both ranks. The deployed experiment used a separate checkout and the pinned v0.11.0 assembly with the same original AllOpt module. Both rank logs should include `[Traffic]`. Use `Q45_TRAFFIC=0 ./prepare.sh` to rebuild with stock dispatch.

For isolated timings run from the checkout on each idle Spark with `rank` set to the local rank, 0 or 1. Supply the same compiled module from the head if the worker only has runtime files.

```bash
source q45/profile.sh
bash experimental/traffic/build.sh "$Q45_ROOT/q45/src/kernels/cuda/mistral5_exl3.cuh" build/traffic-probe
python3 -B experimental/traffic/probe.py "$Q45_ROOT" runtime/AllOpt.cubin build/traffic-probe/traffic.cubin "${rank:?}" >"pair$rank.csv"
```

Place both CSVs together and pass that directory to `python3 -B experimental/traffic/summary.py`. For the paired API test, run the [same benchmark commands](../w2/README.md#reproduction) for each active build using labels `baseline` and `traffic`. Finish with `python3 -B experimental/w2/report.py "$results" --candidate traffic`. These tests replace resident prompt histories.
