# NemoChonk Flash 422B on two DGX Sparks

Thanks to [@Alexbob0](https://github.com/Alexbob0) for the [Q45 engine and benchmark workloads](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/tree/v1.0). All three columns below report our local measurements.

Measured 21 December 2026 on two headless NVIDIA GB10s with two active RoCE rails. The sharded Q45 profile served four fixed slots of 1,048,576 tokens each. On the four-client Python test it generated **95.25 aggregate tok/s**, up from **74.71** on P25. Cold retrieval of 131,116 tokens took **56.56 seconds**, 1.50 seconds longer than the smaller Q45 configuration.

## Decode throughput

Each row reports aggregate output tokens per second, using the median of three simultaneous batches. Each client requested 192 tokens, greedy, thinking disabled. Timing runs from the first content across clients to the final close, subtracting one initial token per client. The percentage uses the unrounded P25 and sharded measurements.

| Workload | Clients | P25 4M | Q45 1M | Q45 sharded 4M | vs P25 |
|---|---:|---:|---:|---:|---:|
| Python | 1 | 33.40 | 50.93 | 51.75 | +54.9% |
| Python | 2 | 51.00 | 71.92 | 72.76 | +42.7% |
| Python | 4 | 74.71 | 89.04 | 95.25 | +27.5% |
| French prose | 1 | 31.51 | 41.53 | 43.93 | +39.4% |
| French prose | 2 | 50.16 | 66.89 | 72.53 | +44.6% |
| French prose | 4 | 86.57 | 91.55 | 94.17 | +8.8% |
| JSON | 1 | 46.13 | 50.00 | 52.37 | +13.5% |
| JSON | 2 | 61.96 | 74.82 | 81.15 | +31.0% |
| JSON | 4 | 82.29 | 106.56 | 106.41 | +29.3% |
| Copy | 1 | 105.77 | 179.62 | 209.94 | +98.5% |
| Copy | 2 | 66.79 | 170.08 | 223.13 | +234.1% |
| Copy | 4 | — | 171.27 | 198.11 | — |

One P25 stream stopped after a single token in two four-client copy runs. We excluded that comparison. Copy benefits heavily from speculative decoding and is a poor estimate of coding speed.

Sampled Python at temperature 0.6, top-p 0.95 and seed 423 reached **43.8 / 68.0 / 93.8 tok/s** at one, two and four clients on sharded Q45. P25 reached 39.7 / 39.0 / 73.8 and local Q45 reached 42.6 / 59.9 / 86.4. This was a single batch per client count. At four clients the Q45 reference reused 52 prompt tokens and the other profiles reused 105.

## Time to first content

We requested a ticket from a synthetic document, then repeated the identical request once. All three configurations returned the correct ticket, with zero cached tokens on the first pass and full reuse on repeat. The repeated requests are a best case for prompt reuse. No tools or reasoning were involved.

| Prompt tokens | Pass | P25 4M | Q45 1M | Q45 sharded 4M |
|---:|---|---:|---:|---:|
| 32,812 | Cold | 18.52 s | 15.38 s | 14.29 s |
| 32,812 | Repeat | 16.6 ms | 5.0 ms | 4.7 ms |
| 131,116 | Cold | 65.54 s | 55.06 s | 56.56 s |
| 131,116 | Repeat | 8.0 ms | 7.3 ms | 7.1 ms |

## Scope and reproducibility

We used the same two hosts and the v1.0 streaming client for all three runs. P25 used its canonical model name, both Q45 variants used the dgx-spark alias. All 44 Q45 batches had identical input hashes between the two local Q45 profiles. Greedy batch cache counts matched the [release records](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/blob/v1.0/results/v1/decode.csv). The sharded run matched 75 of 84 reference outputs, including all 63 Python, prose and JSON outputs. All nine differences came from one copy input across client counts and repetitions. Those outputs matched P25 and were one character longer. These checks do not establish general model quality.

- [P25](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/5a5af0e37498df64f76d687016e02d3bac9a77ef) used max-context, EXL3, a 1 GiB projection cache per rank and native MTP.
- Both local [Q45 builds](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/releases/tag/v1.0) used three TTGAI MXFP4 layers, the remaining 33 EXL3 expert layers and native Mistral MTP with a 65,536-entry shortlist. The author's separate draft pack was unavailable. The reference used a dynamic 1M pool, 6.5 GiB of projections per rank and 12,256-token chunks.
- Sharded Q45 used 2 GiB of projections per rank, 6,144-token chunks, six sparse KV pools per rank and a replicated MTP cache. Each rank reported 17.828 GiB of FP8 KV and a 114.914 GiB estimate including the 10 GiB reserve. This compares complete configurations. Small differences can be run variation.

[Per-batch measurements](waves.csv) · [Operating and test instructions](../../q45/README.md)

## Four-session validation

Four different documents each had their own ticket. All 12 checks passed across the first pass, immediate repeat and a changed instruction. Median time to first content was 18.95 s, 99 ms and 791 ms respectively. Exact repeats reused 66,456 of 66,456 prompt tokens. Changed instructions reused 66,176 of 66,468.

A second test submitted four 270,382-token requests with a common archive and distinct assignments. All four were active together on the initial pass. Three slots copied 270,336 tokens each from slot 0. All eight answers across both passes contained the correct ticket.

| Pass | Logical prompt tokens | Reused tokens | Time to first content across clients |
|---|---:|---:|---:|
| Initial | 1,081,528 | 811,008 | 131.05–132.17 s |
| Exact repeat | 1,081,528 | 1,081,528 | 12–238 ms |

Each of the four slots retained its complete prompt for the repeat. The run crossed 1M combined tokens with a common prefix. We verified 4,194,304 allocated positions through the slot geometry tests, rank logs and live API. We did not fill four independent 1M contexts. Slots have fixed limits including output, with no overflow into other slots. The sharded layout gives up the extra idle histories and disk persistence.

Sampled available system memory stayed at or above 7.78 GiB on the head and 8.41 GiB on the worker during monitoring. Both memory watchdogs remained active, with a 5 GiB floor for four seconds and a 2 GiB hard floor for two samples. Neither fired.
