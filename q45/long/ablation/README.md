# Q45 decode near 65,536 positions

Run on two DGX Sparks using the same EXL3 target, native MTP drafts, vision,
eight 524,288-token slots (4,194,304 total), 2,048 MiB of projection cache per
GPU, 7,168-token chunks, idle banks and adaptive depth. Startup checks, 10 GiB
reserve, 5 GiB sustained floor and 2 GiB hard floor stayed enabled throughout.

## Results

The earlier one-shot eight-client slowdown did not recur. Median aggregate
decode rates for the original 65,588–65,589-token follow-up, in tokens/s:

| Clients | Stable | Top-K only | Grid only | Both |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 39.31 | 40.24 | 38.27 | 40.43 |
| 2 | 52.04 | 55.05 | 54.30 | 55.08 |
| 4 | 82.96 | 85.69 | 84.95 | 82.08 |
| 8 | 113.40 | 117.78 | 115.01 | 114.77 |

At eight clients, stable ranged from 112.18 to 114.53 tok/s and both
optimizations together ranged from 110.58 to 118.30. Top-K alone had
the strongest median and tightest range (117.18–118.03). The combined
mode had one slow four-client wave. Above the cutoff there is no grid
reduction, so the difference between Top-K and both cannot be attributed
to a smaller grid. Below the cutoff the eight-client medians were 112.22,
114.28, 112.90 and 115.97 respectively. Those ranges overlap.

[Code measurements](code.csv) · [Fixed-answer measurements](copy.csv) ·
[Summary and ranges](medians.csv)

### Controlling startup order

The first exploratory baseline used a running stable server after shorter
prompts. Eight-client median decode was 111.26 tok/s. Its generated code
differed from the other runs and speculative acceptance differed too.
The first long prefill reported 2,146,859,776 projection-cache bytes in
use on that server versus 2,146,859,520 on the fresh launches. This is
an observed difference in cache state, and does not establish causality.

The table uses a fresh stable launch with the same workload order as the
experimental modes. All 90 timed code responses per mode matched the
fresh stable output hashes, including both lengths. Launch order was
Top-K, grid, both, then fresh stable. The earlier exploratory run is
excluded from the table.

All 63 copy responses per mode matched their requested passages and the
fresh stable output hashes. At eight clients, stable, Top-K, grid and both
reached 155.86, 159.70, 159.29 and 161.24 tok/s. At two clients the combined
mode fell to 169.01 from 182.73 tok/s. Top-K alone stayed close to stable
on the copy test at one, two and four clients. The [extended trial](../extended/README.md)
tested mode 1 at 64K and 128K before its promotion in v0.8.0.

Both ranks logged the requested mode and 2,048 MiB projection cache at
each experimental start. The lowest available memory sampled at roughly
one-second intervals was 6.66 GiB on the head and 7.07 GiB on the worker.
JPEG, WebP, PNG and an image-based tool call passed after restoring stable.

## Why two lengths?

The earlier 64K code benchmark measured 65,588–65,589 input tokens after chat
formatting and the follow-up. Above 65,536 positions the score grid already
runs at 512 blocks in either setting. Below that boundary the grid can shrink
to 256 blocks. Partitioned selection becomes eligible starting at 65,536.
The control uses 64,820–64,821 input tokens, so the entire 96-token decode
stays below the cutoff. Compare modes *within* each length. Changing the
archive changes the content, the completion and the draft acceptance rate.

## Method

Each launch starts with eight distinct 65,536-token retrieval requests.
The timed waves replay warmed code prompts, then truncate the archives for
the shorter control. Each eight-client wave must reach eight active decoders
and every timed request must reuse its full prompt. The separate copy test
uses 65,665 input tokens and checks all 96 output tokens against a known
passage per client. Copying has its own speculative verification behavior.
Its absolute throughput is specific to that workload.

Decode throughput divides total output excluding each first token by the
time from first content in the batch until the final stream ends. Report
the median across five runs at widths one and eight and three runs at two
and four. The shorter control has three runs at widths one and eight. Width
order varies by round. A single launch per mode cannot separate small gains
from launch order, temperature or scheduling noise.

## Reproduce

Follow the [long-context setup](../README.md). Use the same benchmark
client for all four configurations. Use the stable v0.7.0 server for
`stable` and modes 1, 2 and 3 on the experimental server for `topk`, `grid`
and `both`. Run the two commands back to back after each fresh start.
Set `SOURCE` to the pinned Alexbob0 checkout, `URL` to the server root and
`TAG` to the current configuration. Keep other clients idle.

```bash
python3 -B q45/bench.py "$SOURCE" "$URL" eight-ablation --context 524288 > "$TAG.jsonl"
python3 -B q45/bench.py "$SOURCE" "$URL" eight-ablation-copy --context 524288 > "$TAG.copy.jsonl"
# Once all four pairs have been recorded
python3 -B q45/long/ablation.py {stable,topk,grid,both}.jsonl > code.csv
python3 -B q45/long/ablation.py --copy {stable,topk,grid,both}.copy.jsonl > copy.csv
```

The comparison script rejects mismatched inputs, cache state or incomplete
runs. It prints the measurements and exits nonzero on output differences.

## Isolated GPU checks

Run the [selector check](../README.md#reproduction) with `--boundary` on
each idle GPU. The [kernel measurements](kernels.csv) use five timed
comparisons of 60 replays per selector and alternate which one runs first.
Each of 30 shapes per GPU passed the reference index comparison. At 65,588
positions and 24 rows the partitioned selector took about 43 µs on both
Sparks versus 47 µs for uniformly distributed scores and 98 µs for a normal
distribution with Q17. When all scores occupy a single coarse bucket, the
new path falls back to Q17 and took about 117 µs versus 100 µs. These are
synthetic tests. They do not measure fallback frequency on the live server.
