# Earlier Q45 releases and benchmarks

[Current setup and benchmarks](../README.md) · [Four-session comparison](#performance-on-two-dgx-sparks) · [Eight-session benchmarks](#experimental-eight-slot-q45-with-vision)

These results cover several versions, workloads and configurations. Compare runs within each table. Use the current installation guide for build settings.

## v0.11.0 deterministic replay

The tuned eight-session profile now uses seeded speculative sampling, entropy-based draft depth, completed prompt checkpoints and queue-aware idle slot selection. The scheduler can keep a shared checkpoint closer to the end of a common prompt without allocating more KV memory.

| T3 Code specialist median TTFT | Previous experiment | v0.11.0 | v0.11.0 repeat |
| --- | ---: | ---: | ---: |
| Fresh audit | 54.45 s | 41.81 s | 33.71 s |
| Same-thread follow-up | 2.65 s | 2.09 s | 3.83 s |

With identical inputs in a separate two-request test, the waiting peer reused 25,600 tokens versus 21,504. All 393 replay responses matched the deterministic control.

One director and seven Pi specialists on two Sparks. Fresh prompt reuse reached 85.58%, with seven streams observed decoding together. Follow-up latency varied. The repeat verified both watchdogs after a temporary launcher stopped the first run’s head watchdog. Prompt alignment and graph settings differed. One specialist misreported a denominator. See [the audit, limitations and replay tests](../q45/team/README.md) before extrapolating. The default four-session install is unchanged.

## v0.10.0 shared checkpoints

**Shared prompt checkpoints are on by default for the [tuned eight-session profile](../README.md#install-on-the-head).** When several agents start with the same text, Q45 can keep a common checkpoint while the first agent processes its private history. The others can resume from that checkpoint. Both Sparks use existing memory for this. Checkpoints disappear when the server stops.

In a T3 Code audit with one Pi director and seven specialists, the specialists’ median time to first token (TTFT) after a cold restart fell **51.8%**, from **130.2 to 62.8 seconds**. Six of seven specialists reused 35,840 prompt tokens each during the new run.

| First request per specialist | v0.9.0 median TTFT | v0.10.0 median TTFT | Prompt tokens reused, before → after |
| --- | ---: | ---: | ---: |
| Fresh threads | 41.13 s | 38.36 s | 85.58% → 85.58% |
| Resumed threads with long private histories | 130.18 s | 62.80 s | 0% → 56.94% |

One run per configuration and scenario. The seven resumed prompts grew by 0.18% in total between trials. The director started first and is excluded from the table. Fresh threads already reused their shared prefix. We saw no consistent improvement in general decode throughput. Projection placement, CUDA profiling and the new wide draft policy remain off by default.

[T3 Code measurements and limitations](../q45/v010/t3/README.md) · [Two-Spark prefill, decode and accuracy tests](../q45/v010/README.md)

### Earlier changes in v0.9.0

**Q45 now honors the requested reasoning level.** The chat endpoint maps `reasoning_effort` to the model's native low, high and max settings. Minimal maps to low, medium to high and xhigh to max. Thinking stays off when no setting is requested. Explicit thinking flags take precedence. Keep the level consistent across a conversation to maximize prefix reuse.

**Expert overlap is on by default for the [tuned eight-session profile](../README.md#install-on-the-head).** The engine runs routed experts alongside attention and the first reduction during decode. It still routes to ten experts per token. Fresh installs retain four 1M slots. The 384K profile and other untuned configurations keep their prior decode paths.

## Performance on two DGX Sparks

| Concurrent clients | P25 4M | Local Q45 1M | Sharded Q45 4M | Gain over P25 |
|---:|---:|---:|---:|---:|
| 1 | 33.40 | 50.93 | **51.75** | +54.9% |
| 2 | 51.00 | 71.92 | **72.76** | +42.7% |
| 4 | 74.71 | 89.04 | **95.25** | +27.5% |

Aggregate Python decode tokens per second, median of three batches per row with 192 output tokens per client and thinking off. These are local measurements of three complete configurations. Cold time to first content at 131,116 tokens was **56.56 s** on sharded Q45, 55.06 s on local Q45 and 65.54 s on P25.

The largest simultaneous test used four 270,382-token prompts with a common prefix. Exact repeats reused all 1,081,528 tokens. The 4M figure describes allocated capacity. We have yet to fill all four slots with independent 1M conversations.

[Methods, correctness and other workloads](q45-sharded/README.md) · [135 measured batches](q45-sharded/waves.csv) · [Earlier experiments](README.md)

### Experimental eight-slot Q45 with vision

#### v0.9.0 · Expert overlap at 64K and 128K

The eight-session setup delivered **3.6–6.1% faster coding decode** on two DGX Sparks. At each client count and archive length, the slowest overlap batch beat the fastest control batch. All 150 timed coding outputs and 90 exact copies matched across runs.

| Clients | 64K off → on (tok/s) | Change | 128K off → on (tok/s) | Change |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 42.63 → 45.01 | +5.56% | 42.69 → 45.31 | +6.13% |
| 2 | 52.47 → 54.89 | +4.61% | 60.75 → 64.09 | +5.49% |
| 4 | 78.20 → 81.34 | +4.02% | 90.66 → 95.21 | +5.02% |
| 8 | 110.97 → 114.92 | +3.56% | 126.06 → 130.71 | +3.69% |

Median aggregate throughput over five fully cached greedy coding batches per cell, 192 output tokens per client, thinking off. Both runs used the same Q45 binary with the reasoning fix. Prefill changed by less than 1%. Cached time to first token varied by workload. At eight clients and 128K it went from 85.66 to 86.30 ms for code and from 83.82 to 109.53 ms for exact copy.

[Method, memory and TTFT](../q45/v09/extended/README.md) · [All batches](../q45/v09/extended/waves.csv) · [Reasoning and opt-in experiments](../q45/v09/README.md)

#### v0.8.0 · Parallel Top-K for long contexts

The **eight-session 512K profile** now uses parallel Top-K by default. At 65,536 positions and above, eligible decode rows split selection across 16 CUDA blocks. Shorter rows keep the original selector. CUDA score-grid resizing stays off. The four-session 1M and eight-session 384K profiles keep their original selection path.

| Clients | 64K v0.7 → Top-K (tok/s) | Change | 128K v0.7 → Top-K (tok/s) | Change |
|---:|---:|---:|---:|---:|
| 1 | 42.08 → 42.58 | +1.2% | 42.04 → 42.74 | +1.7% |
| 2 | 51.59 → 52.49 | +1.8% | 58.01 → 60.95 | **+5.1%** |
| 4 | 77.50 → 78.37 | +1.1% | 88.86 → 91.56 | +3.0% |
| 8 | 107.72 → 111.79 | **+3.8%** | 124.22 → 124.71 | +0.4% |

Median aggregate decode across five fully cached coding batches per row and length, 192 output tokens per client, greedy sampling and thinking off. Compare builds within a column because the two archive lengths use different follow-up prompts. At eight clients and 128K, the throughput ranges overlap and median cached TTFT rose from 94 to 108 ms. Cold 64K prefill was essentially unchanged. All 240 timed coding and copy responses matched across builds after aligning the warm-up checkpoint.

[Setup and fallback](../q45/long/README.md#configuration) · [Measurements, TTFT and method](../q45/long/extended/README.md) · [Raw batches](../q45/long/extended/waves.csv) · [Top-K and grid comparison](../q45/long/ablation/README.md)

#### v0.7.0 · Adaptive decoding and idle histories

**v0.7.0** adds opt-in idle history banks, adaptive speculative decoding and larger prefill chunks. With eight clients, median time to first token (TTFT) on fully cached sampled prompts fell from **292.3 to 20.0 ms**. Aggregate decode rose **8.9% greedy** and **4.9% sampled**.

| Clients | Greedy tok/s, v0.6 → tuned v0.7 | Sampled tok/s, v0.6 → tuned v0.7 | Cached sampled TTFT |
|---:|---:|---:|---:|
| 1 | 50.38 → 51.84 | 42.23 → 45.50 | 4.9 → 4.8 ms |
| 2 | 74.02 → 76.94 | 62.33 → 63.39 | 41.1 → 6.9 ms |
| 4 | 91.06 → 94.26 | 88.08 → 90.83 | 115.8 → 12.1 ms |
| 6 | 112.43 → 117.90 | 107.98 → 113.38 | 200.6 → 15.3 ms |
| 8 | 137.73 → 149.92 | 128.27 → 134.61 | 292.3 → 20.0 ms |

Four batches of short code and prose prompts per width and mode, up to 128 output tokens per client. All 84 greedy outputs matched. Sampled runs used temperature 0.6 and top-p 0.95, with three early stops in the tuned build and one in the baseline. These measurements compare two builds of our recipe on the same pair of Sparks. Small differences can vary between runs.

Cold prefill stayed near 2,400 tokens/s. With four simultaneous 81,920-token prompts, median cold TTFT went from 92.07 to 90.78 s. Exact replays went from 170 to 82 ms. The largest benefit was on concurrent cache hits.

[Enable the tested settings](../q45/README.md#eight-slot-tuning) · [Method and results](q45-eight/adaptive.md) · [Measurements and hashes](q45-eight/adaptive.json)

#### How the profiles differ

| Setting | [Alexbob0 v1.1](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/blob/v1.1/recipe/run.sh) | Our tuned v0.7.0 eight-slot profile |
|---|---:|---:|
| Fixed slots × context | 4 × 524,288 | 8 × 524,288 |
| Total FP8 KV positions | 2,097,152 | 4,194,304 |
| Projection cache per Spark | 5 GiB | 2 GiB |
| Prefill chunk | 12,256 | 7,168 |
| Eligible displaced text prefix | 16,384–147,456 | 16,384–24,576 (RAM only) |

Both recipes use the same hybrid EXL3/MXFP4 model layout. Our eight-slot profile makes room for more simultaneous conversations. Our default four-slot profile allocates the same 4M KV across four 1M contexts. [Snapshot setup and privacy](../q45/README.md#alexbob0-v11-features-on-eight-slots)

#### v0.6.0 image reuse and disk snapshots

The [v0.6.0 measurements](q45-eight/v11.md) used 6,144-token chunks. A repeated question about a losslessly re-encoded 896 px screenshot reached first content in a median of **10.9 ms** across five re-encodings. With disk snapshots enabled, an 81,918-token text prompt took **452 ms** after a restart and warm-up, down from 35.47 s cold. For disk snapshots, keep 6,144-token chunks and use `Q45_PERSIST=1`. This supports 16,384–86,016-token text prefixes.

#### Earlier v0.5.0 benchmarks

With eight clients, the [optimized sampler](q45-eight/sampling.md) reached **130.93 tok/s** across eight warmed code and prose batches, up from 127.52 tok/s (+2.7%). The gain was 1.8% across the seven pairs where all responses reached 192 tokens. Each Spark kept 2 GiB of projection cache. The eight slots hold 524,288 tokens each for 4,194,304 total KV positions.

| Warm eight-client test | [Grouped draft heads](q45-eight/drafts.md) retested | New sampler | Median TTFT before → after |
|---|---:|---:|---:|
| Sampled, 192 tokens | 127.52 tok/s | 130.93 tok/s | 298 → 303 ms |
| Sampled, 128 tokens | 129.69 tok/s | 133.35 tok/s | 305 → 299 ms |
| Greedy, 128 tokens | 144.40 tok/s | 144.96 tok/s | 270 → 273 ms |

Sampling used temperature 0.6 and top-p 0.95 with thinking off. Rates are aggregate means. A second run of the 128-token sampled inputs during the concurrency sweep reached 119.52 tok/s, including one early stop. Run-to-run variation exceeds the measured gain. The separate greedy sweep with partial prompt reuse fell from 139.07 to 132.03 tok/s at eight clients. All 84 greedy sweep responses matched. The four-slot table above uses a different workload.

[Eight-slot configuration](q45-eight/README.md) · [Concurrency sweeps and accuracy checks](q45-eight/sampling.md) · [Measurements](q45-eight/sampling.json)
