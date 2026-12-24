# Q45 long-context decode

Parallel Top-K targets sparse attention during CUDA graph replay. It leaves
prefill, the weights, the vision encoder and the speculative acceptance policy
unchanged. It uses the pinned Q45 source and two ideas from TensorFold
([parallel selection](https://github.com/ashhart/TensorFold/issues/11642)
and [grid sizing](https://github.com/ashhart/TensorFold/pull/11449)).
The implementation is specific to Q45.

[Separate 64K Top-K and graph benchmarks](ablation/README.md) ·
[Extended Top-K comparison at 64K and 128K](extended/README.md)

## Configuration

In v0.8.0 the [eight-slot 512K setup](../README.md#eight-slot-tuning) with vision
defaults to mode 1. All other profiles use mode 0 and reject nonzero modes.
CUDA grid resizing stays off unless explicitly selected. To override the
default, set `Q45_LONG_MODE` in `local.sh` on both nodes. Rebuild and sync
once when upgrading from v0.7.0. After that, changing modes requires a
restart and invalidates incompatible saved state. Check `[long] mode=1`
in both rank logs to confirm that only parallel selection is active.

| Mode | Selection | FP8 score grid |
| --- | --- | --- |
| 0 | Original Q17 | Original |
| 1 (default for 8 × 512K) | Partitioned | Original |
| 2 | Original Q17 | Bounded |
| 3 | Partitioned | Bounded |

Modes 1–3 require eight 524,288-token slots (4,194,304 total
KV positions) and a 64-row score tile. The test used 2,048 MiB of projection
cache per Spark, 7,168-token prefill chunks, dynamic draft depth, idle-cache
handling and vision. The planner adds a 32 MiB allowance per Spark for the
module and graph metadata. All startup checks, the vision allowance, the
10 GiB reserve and both runtime watchdog thresholds remain in place.

## How it works

* At 65,536 positions or more, split each eligible decode row across 16 blocks.
  Count ordered float keys, identify the bucket containing the 2,048th key
  and compact the candidates in token order. Finish using Q17's original
  low-bit refinement and tie rules. Saturation and candidate overflow use
  full Q17 selection. Shorter rows take the original passes. The helper
  kernels use otherwise idle score rows and only run on graphs with at most
  24 rows. This bounds each partition at 32,768 values for 16-bit counters.
* Retain only source nodes needed for executable updates. Select 16 to 512
  blocks per scoring row using the longest position in the batch, including
  verification tokens. Beyond 131,072 positions each block visits multiple
  grid strides. Update parameters only on bucket changes. Disable the three
  extra stages when the whole batch is below the selection cutoff.

## Reproduction

Run these checks with the model stopped on each Spark, or build on one GB10
and copy the two check executables to the other. Use the same CUDA 13.0.88
compiler, patched source tree and installed Q45 cubin as the server.

```bash
# From the recipe root, set SRC to the build directory containing q45/src.
K="$SRC/q45/src/kernels/cuda"
out=$(mktemp -d)
cuda=/usr/local/cuda-13.0
bash q45/long/build.sh "$K" "$out"
"$cuda/bin/nvcc" -O3 -arch=sm_121a --use_fast_math -I"$out" -I"$K" q45/long/check.cu -o "$out/check"
g++ -O3 -I"$cuda/include" q45/long/grid.cpp -lcuda -o "$out/grid"
"$out/check"
"$out/grid" runtime/AllOpt.cubin
```

The first check compares all returned token indices with the reference,
including ties, signed zeros, NaNs, infinities and mixed causal lengths.
The second compares all active score bits on the installed FP8 kernels at
three query widths, including a transition from 524,288 back to 8,193.
The timings in these checks measure individual kernels under synthetic load.

Run the same client on the head against a freshly started baseline and
candidate one at a time, with no other traffic. Set `SOURCE` to the pinned
Alexbob0 checkout and `URL` to the server root without `/v1`.

```bash
python3 -B q45/bench.py "$SOURCE" "$URL" eight-context --context 524288 > "$LABEL.jsonl"
# Optional on the candidate immediately after the full run
python3 -B q45/bench.py "$SOURCE" "$URL" eight-context-copy --context 524288
# After running once with LABEL=base and once with LABEL=new
python3 -B q45/long/compare.py base.jsonl new.jsonl > results.csv
python3 -B q45/bench.py "$SOURCE" "$URL" eight-long --context 524288
python3 -B vision/check_api.py "$URL" 524288
```


The comparison tool requires the same prompt hashes, cached-token totals and
full decode widths. It prints the CSV before returning a nonzero status if
any output hashes differ. Use `--quick-control` with `eight-context` to rerun
only the 4K group. These are generation tests, not an evaluation of code
quality. The ticket and passage tasks check exact answers independently.

## Earlier combined-mode measurements on two GB10s

[All 18 matched waves](results.csv) compare stable v0.7.0 at `8da8c60`
with mode 3. Each cell below shows stable → experimental aggregate decode
in tokens/s for one warmed 96-token Python generation per client, excluding
the first token. All widths reached the requested number of active decoders.
The lengths label the archive prompt before the follow-up (52–53 more tokens).
Every measured decode reused 100% of its prompt. Cache counts and input
hashes matched throughout. These single waves are indicative, not sustained rates.

| Archive | 1 client | 2 clients | 4 clients | 8 clients |
| --- | ---: | ---: | ---: | ---: |
| 4K | 42.17 → 43.21 | 63.84 → 66.16 | 98.67 → 103.11 | 128.76 → 134.31 |
| 64K | 43.44 → 41.34 | 53.06 → 53.20 | 78.74 → 78.51 | 112.75 → 108.39 |
| 128K | 38.93 → 39.71 | 50.43 → 55.79 | 77.07 → 81.75 | 117.27 → 120.40 |

The 128K retrieval batch reused 64,512 positions per client from the previous
archive. Its median time to first token was 153.10 s on stable and 154.03 s
on mode 3. Neither build started with a cold 128K prompt.

Both GB10s passed 384 selector and 108 grid comparisons each. For eight
synthetic rows at 131,072 positions, selector time fell from 182.18 to
35.78 µs on the head and 182.20 to 35.89 µs on the worker. With 24 rows
at 4,096 positions the single-query score kernel took 30.71 µs per GPU,
down from 44.83–44.89 µs. Real score distributions, fallback frequency and
the rest of the model determine the end-to-end result.

The candidate answered 24/24 retrievals correctly and copied 32/32 distinct
client passages exactly across greedy and sampled runs at 131,201 and
2,339 positions. JPEG, WebP, PNG and the image-based tool call passed.
Both ranks retained 54 graphs. The lowest available memory observed at
one-second intervals was 6.62 GiB on the head and 7.08 GiB on the worker.
The kernel tests go through 512K. No full eight-by-512K prompt run was made.

### Repeatability

In the first comparison, 79 of 93 response hashes matched. All 24 retrieval
answers matched. Two four-token priming responses and 12 of the 45 generated
code excerpts differed. The code matches by length were 9/15, 15/15 and
9/15. The first stable 4K rerun after restart reproduced **all 15** initial
experimental code hashes and only nine of the initial stable hashes. This
demonstrates variation within stable Q45. It does not establish the cause
of the 128K differences or guarantee identical generations.

[4K controls](control.csv) use the same input hashes. In order, `base` and
`new` are the full runs above, `repeat-new` is a 4K rerun on mode 3 after
vision validation, `repeat-base` is the first retest after restoring stable,
and `control-base` follows stable vision validation.

The three stable eight-client 4K rates ranged from 122.88 to 128.76 tok/s.
The two experimental runs reached 128.67 and 134.31 tok/s. Follow-up
[isolated tests](ablation/README.md) and [longer matched trials](extended/README.md)
supported enabling mode 1 for eight 512K slots. Grid resizing remains opt-in.
