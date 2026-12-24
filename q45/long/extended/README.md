# Q45 parallel Top-K at 64K and 128K

Two DGX Sparks, TP=2. Stable Q45 (8da8c60) ran first, followed by
Q45 with partitioned Top-K alone (d99ac9a, Q45_LONG_MODE=1). Both kept
the original FP8 score grid. All speeds are aggregate across the listed
clients on the pair. Each server launched fresh, with vision on.

At eight clients, 64K coding improved 3.8% and exact copy improved 5.2%.
The 128K coding gain at eight clients was just 0.4%, with overlapping
ranges. Median cached time to first token (TTFT) rose from 94 to 108 ms
in that case. The largest coding gain was 5.1% at two clients and 128K.
All 240 timed replies matched across builds after aligning the checkpoint.

Both ranks stayed healthy. During the Top-K test, one-second samples
of available memory reached lows of 6.60 GiB on the head and 7.15 GiB on
the worker. The vision checks passed for JPEG, WebP, PNG and a tool call
using text read from the test image.

[Median speeds, ranges and TTFT](medians.csv) · [All measured batches](waves.csv)

## Coding, five batches per cell, 192 output tokens per client

| Archive | Clients | Stable tok/s | Top-K tok/s | Change | Stable TTFT (ms) | Top-K TTFT (ms) | Matching replies |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64K | 1 | 42.08 | 42.58 | +1.2% | 8.52 | 9.52 | 5/5 |
| 64K | 2 | 51.59 | 52.49 | +1.8% | 13.4 | 11.24 | 10/10 |
| 64K | 4 | 77.50 | 78.37 | +1.1% | 17.88 | 16.25 | 20/20 |
| 64K | 8 | 107.72 | 111.79 | +3.8% | 25.73 | 29.79 | 40/40 |
| 128K | 1 | 42.04 | 42.74 | +1.7% | 13.93 | 13.41 | 5/5 |
| 128K | 2 | 58.01 | 60.95 | +5.1% | 18.35 | 19.59 | 10/10 |
| 128K | 4 | 88.86 | 91.56 | +3.0% | 27.53 | 25.39 | 20/20 |
| 128K | 8 | 124.22 | 124.70 | +0.4% | 94.44 | 108.22 | 40/40 |

## Exact copy, three batches per cell, 96 output tokens per client

| Archive | Clients | Stable tok/s | Top-K tok/s | Change | Stable TTFT (ms) | Top-K TTFT (ms) | Matching replies |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64K | 1 | 156.50 | 156.72 | +0.1% | 9.48 | 8.44 | 3/3 |
| 64K | 2 | 183.38 | 184.13 | +0.4% | 13.13 | 12.37 | 6/6 |
| 64K | 4 | 189.87 | 190.48 | +0.3% | 19.8 | 17.6 | 12/12 |
| 64K | 8 | 157.47 | 165.70 | +5.2% | 25.9 | 31.2 | 24/24 |
| 128K | 1 | 138.28 | 139.52 | +0.9% | 11.14 | 12.86 | 3/3 |
| 128K | 2 | 144.68 | 145.52 | +0.6% | 19.78 | 20.63 | 6/6 |
| 128K | 4 | 167.76 | 168.39 | +0.4% | 74.02 | 23.65 | 12/12 |
| 128K | 8 | 109.46 | 110.12 | +0.6% | 85.38 | 80.04 | 24/24 |

## Archive loading over eight simultaneous requests

| Build | Archive | Cached per client | New per client | Engine prefill tok/s | Median TTFT (s) | Last TTFT (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stable | 64K | 0 | 65,536 | 2,379.3 | 133.65 | 220.85 |
| Stable | 128K | 64,512 | 66,560 | 2,223.2 | 153.26 | 240.02 |
| Top-K | 64K | 0 | 65,536 | 2,371.8 | 134.36 | 221.52 |
| Top-K | 128K | 64,512 | 66,560 | 2,255.8 | 151.18 | 236.51 |

The 64K load began cold. The 128K load extended the same archives,
reusing 64,512 tokens per client. Engine prefill divides new tokens by
engine busy time. Load TTFT includes queuing. Top-K changes decode only.

## Method and limits

* Eight 524,288-token slots, 4,194,304 total sharded KV positions, MTP
  with adaptive depth, 7,168-token prefill chunks, 2 GiB projection cache
  per GPU, idle cache and vision. These trials exercised up to 131,188
  input tokens per client. They did not fill the entire KV pool.
* Keep the 117 GiB startup minimum and planner check, including the 10 GiB
  reserve and 1,792 MiB vision allowance. Both watchdogs use a 5 GiB
  sustained threshold over four seconds and a 2 GiB hard floor.
* Retrieve one exact six-digit answer from each of eight distinct archives.
  Prime each follow-up with a four-token answer, then time fully cached
  greedy streams through the vision gateway. Rotate client counts each
  round. Each timed batch must reach the requested number of concurrent
  decoders and return the specified number of tokens per client.
* At 64K, the coding and copy instructions follow the retrieval exchange.
  At 128K one stable client repeated the ticket after two tokens in an
  exploratory coding run. Discard those follow-ups. Both builds use the
  coding or copy instruction in place of the final retrieval question
  at 128K. Compare builds within each row. The two lengths have different
  prompt layouts and speculative acceptance can vary with the content.
* The first Top-K coding warm-up at 128K reused 131,008 tokens per slot
  versus 129,024 for stable. Seven of eight replies in that first eight-way
  batch differed. This comparison excludes that attempt and a subsequent
  warm-up at 131,056. An untimed 129,040-token archive on Top-K restored
  the same 129,024-token prefill boundary as stable. The harness now sends
  this alignment request on both builds and checks the boundary.
* Decode throughput counts output tokens after the first per stream,
  divided by elapsed time from the earliest first token to the last
  stream completion. TTFT measures time from batch start. The tables
  report medians across batches, with a median across clients within
  each TTFT batch. The CSV includes individual batch rates and counters.
* The harness checks exact retrieval and passage text. Matching code
  hashes measure consistency, not functional correctness. Repeats reuse
  the same inputs within a launch. Small changes may reflect run variation.

## Reproduce

Use a fresh server for each build, with no other traffic. Run the extended
harness from this checkout against each API. SOURCE points to Alexbob0's
v1.0 source (46f0bfc), URL to the API root and TAG to stable or topk.

```bash
python3 -B q45/bench.py "$SOURCE" "$URL" eight-extended --context 524288 > "$TAG.jsonl"
# After collecting both runs
python3 -B q45/long/extended.py stable.jsonl topk.jsonl results
```
