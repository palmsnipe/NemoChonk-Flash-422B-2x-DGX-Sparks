# Expert overlap at 64K and 128K

Two NVIDIA DGX Sparks, TP=2, NemoChonk Flash Q45, commit e1fa59c. Both runs used the same binary with native reasoning levels. Trial 2 ran first, then trial 0 after a clean restart. Only decode expert overlap changed. Medium selection and wide adaptive drafts were disabled.

**Overlap improved median coding throughput by 3.56–6.13% across all eight cases.** Every coding batch with overlap beat the fastest control batch at the same length and width. The 150 timed coding responses and 90 exact copies matched across runs. For eight clients at 128K, coding throughput rose from 126.06 to 130.71 tok/s. Median cached TTFT went from 85.66 to 86.30 ms.

The effect is workload-dependent. Prefill changed by less than 1%. At eight clients and 128K, exact copy gained only 0.84% and its median cached TTFT went from 83.82 to 109.53 ms. During measured runs, minimum sampled available memory on the head/worker was 6.32/6.91 GiB with overlap and 6.54/7.11 GiB without it. These are half-second samples. The 117 GiB startup threshold, 10 GiB reserve, 1,792 MiB vision allowance, 5 GiB sustained watchdog and 2 GiB hard threshold were unchanged.

## Median aggregate decode

Rates are tokens per second across all clients. TTFT is the median time to first token in milliseconds for cached requests, measured from batch start. Matches count identical output hashes on the same input. Throughput measures tokens after the first per client from the first response token to the last completion.

### Coding

| Archive | Clients | Overlap off | Overlap on | Change | TTFT off → on (ms) | Matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64K | 1 | 42.63 | 45.01 | +5.56% | 8.7 → 8.06 | 5/5 |
| 64K | 2 | 52.47 | 54.89 | +4.61% | 12.56 → 12.37 | 10/10 |
| 64K | 4 | 78.20 | 81.34 | +4.02% | 17.56 → 17.52 | 20/20 |
| 64K | 8 | 110.97 | 114.92 | +3.56% | 30.27 → 29.71 | 40/40 |
| 128K | 1 | 42.69 | 45.31 | +6.13% | 11.89 → 12.28 | 5/5 |
| 128K | 2 | 60.75 | 64.09 | +5.49% | 16.69 → 17.53 | 10/10 |
| 128K | 4 | 90.66 | 95.21 | +5.02% | 77.42 → 76.25 | 20/20 |
| 128K | 8 | 126.06 | 130.71 | +3.69% | 85.66 → 86.3 | 40/40 |

### Exact copy

| Archive | Clients | Overlap off | Overlap on | Change | TTFT off → on (ms) | Matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64K | 1 | 156.28 | 165.78 | +6.07% | 8.43 → 9.35 | 3/3 |
| 64K | 2 | 184.66 | 191.94 | +3.94% | 10.66 → 10.71 | 6/6 |
| 64K | 4 | 191.69 | 191.96 | +0.14% | 16.27 → 19.59 | 12/12 |
| 64K | 8 | 164.25 | 172.09 | +4.77% | 26.87 → 26.05 | 24/24 |
| 128K | 1 | 139.54 | 146.11 | +4.71% | 13.07 → 12.44 | 3/3 |
| 128K | 2 | 143.01 | 151.10 | +5.66% | 39.36 → 15.39 | 6/6 |
| 128K | 4 | 171.08 | 177.21 | +3.59% | 24.6 → 21.7 | 12/12 |
| 128K | 8 | 110.81 | 111.75 | +0.84% | 83.82 → 109.53 | 24/24 |

## Archive load

The first eight 64K requests were cold. The 128K requests extended the archives, reusing 64,512 tokens per client. Load times include queuing.

| Archive | Overlap | Prefill tok/s | Median TTFT (s) | Last TTFT (s) |
| --- | --- | ---: | ---: | ---: |
| 64K | off | 2394.87 | 132.35 | 219.39 |
| 64K | on | 2413.31 | 131.42 | 217.69 |
| 128K | off | 2228.73 | 153.18 | 239.39 |
| 128K | on | 2225.00 | 153.59 | 239.78 |

## Method and scope

* Each build served eight fixed 524,288-token slots with 4,194,304 total KV positions, vision, ten routed experts per token, and 2,048 MiB projection cache per GPU. Both used 7,168-token chunks, two idle banks, the release parallel selector and the original score grid. All guard thresholds stayed in place.
* Each startup ran 15 public effort probes and the image and tool checks. Timing used greedy text requests with thinking off. The prompts allowed 192 coding output tokens or a 96-token reference passage. The repeated batches had full cache hits. Each timed batch reached the requested simultaneous decode count.
* Each archive and concurrency had five coding runs and three copy runs in rotating order. The 128K code requests reused the same 129,024-token priming checkpoint. The workload reached 131,188 input tokens per client. No full-window fill or long-duration stability test was attempted.
* The original [extended benchmark](../../long/extended/README.md#reproduce) reproduces this comparison. Pass the control JSONL first and the overlap JSONL second. Its two column labels are renamed here to identify the trials. Rates and timings are local measurements from one launch per condition. Matching code hashes measure consistency, without executing generated programs.

[Median rates and ranges](medians.csv) · [Batch measurements](waves.csv) · [Load timing](load.csv) · [Checks and minimum available memory](checks.csv)
