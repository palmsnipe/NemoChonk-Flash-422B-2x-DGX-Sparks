# Q45 v0.10.0 on two DGX Sparks

**Trial 34 is the default for the [tuned eight-session profile](../../README.md#install-on-the-head).** It adds shared prompt checkpoints to the existing expert overlap policy. In a [T3 Code swarm](t3/README.md), the median time for a resumed specialist to receive its first token fell from 130.18 to 62.80 seconds. The gain depends on the common prefix and the length of each private history. General cold prefill and decode showed no consistent improvement across lengths. Trials 10, 18 and 66 remain opt-in.

The pair served **8 × 524,288 tokens** with 4,194,304 total sharded FP8 KV tokens, vision, 2 GiB of projection cache per Spark, ten routed experts and the original memory checks. The startup floor is 117 GiB available. The planner includes a 10 GiB reserve and 1,792 MiB for vision. The watchdogs keep the 5 GiB floor for four seconds and the 2 GiB hard floor.

## Eight agents starting together

Each client received the same 14,800-token synthetic brief followed by a private 7,430-token appendix and an individual ticket. The complete requests used 178,120 prompt tokens in total each run. Time to first token (TTFT) includes queueing. The last column measures how long the last agent waited to start receiving text.

| Input set | Mode | Reused tokens | Median TTFT | Last TTFT |
| --- | --- | ---: | ---: | ---: |
| A | Control | 0 | 44.36 s | 76.55 s |
| A | Shared checkpoint | 86,016 | 28.38 s (−36.0%) | 40.58 s (−47.0%) |
| B | Control | 0 | 45.32 s | 76.90 s |
| B | Shared checkpoint | 86,016 | 27.50 s (−39.3%) | 39.80 s (−48.2%) |

[Set A](results.csv) used the experimental binary with and without the feature. [Set B](agents.csv) changed the synthetic documents and compared trial 34 with the original restored v0.9.0 server. The two runs used opposite ordering. All eight tickets were correct each time. The improvement depends on identical early tokens and private suffixes long enough to rotate the old checkpoint out. Each input set was tested once per mode. These timings cover the synthetic requests only. A real agent task also includes orchestration and tool execution.

## Matched prefill and decode

[All 188 waves with prompt and response fingerprints](results.csv) include each width and repetition. Cold prefill is a single uncached archive at each length, reported as input tokens per engine prefill second. Decode is aggregate tokens/s over eight simultaneous requests, median of three waves. Read each cell from left to right as **16K / 64K / 128K**.

| Mode | Cold prefill | Greedy decode | Sampled decode | Min available GiB, head / worker |
| --- | ---: | ---: | ---: | ---: |
| Control (2) | 2,418 / 2,416 / 2,339 | 152.7 / 123.4 / 130.6 | 133.0 / 117.2 / 116.1 | 6.45 / 6.97 |
| Shared checkpoint (34) | 2,422 / 2,428 / 2,278 | 152.5 / 130.7 / 122.6 | 133.8 / 118.9 / 120.5 | 6.47 / 7.00 |
| Paired projections (18) | 2,261 / 2,400 / 2,294 | 143.5 / 128.9 / 121.4 | 138.5 / 119.8 / 119.3 | 6.44 / 6.94 |
| Adaptive depth (66) | 2,365 / 2,345 / 2,269 | 150.7 / 123.3 / 128.6 | 146.5 / 118.7 / 115.3 | 6.15 / 6.72 |

The four configurations ran separately in the order above, with a fresh process and the same binary. Memory is Linux MemAvailable sampled about every 0.5 s during each primary run. The measurements do not establish a full-context worst case. Every timed eight-request wave reached eight simultaneous decoders. Each archive has one common history, then eight different coding continuations. These are **not eight independent cold 128K prefills**. Each wave at widths 1, 2 and 4 was timed once. A preliminary four-token warm-up failed the full-reuse check and was excluded. The matched runs used a 192-token priming budget and verified 100% prompt reuse before accepting timed results.

Reported decode excludes each response's first token and uses the interval from the earliest first token to the last completion. The limit was 64 generated tokens per response. Sampled coding used temperature 0.6, top-p 0.95 and repeatable per-client seeds. Client TTFT is measured from the start of a wave. The small number of repetitions, differences in generated text and timing-dependent scheduling make small deltas inconclusive.

At 16K, trial 66 achieved 146.5 sampled tokens/s versus 133.0. Both arms drafted exactly two tokens per stream in every eight-way round, with 1.51 versus 1.32 accepted. The speed difference cannot be attributed to shortening drafts in those rounds. At 128K, trial 66 finished slightly below control in both modes.

## Correctness

All four full runs passed 26 exact sampled copies at widths 5–8, eight distinct ticket answers on shared input and three cold retrievals. Each passed 15 reasoning checks, image recognition for JPEG, WebP and PNG, image-to-tool calling and invalid input handling. The harness checks input fingerprints, cache counts, completion status and traffic from other clients. Nine Zig test suites passed, including scheduler, placement and sibling-state tests. The patch stack also applied to clean trees with and without vision.

Shared-archive response fingerprints matching trial 2 across all widths were 64/93 greedy and 8/93 sampled for trial 34, 30/93 and 0/93 for trial 18, and 77/93 and 6/93 for trial 66. Even with identical requests, admission order can change which recurrent boundary primes each sibling. Full prompt reuse on a later turn does not guarantee identical initial states. A fingerprint mismatch measures divergence. It does not score a generated program's correctness. The generated code was never executed.

### Independent histories

[Independent runs](isolated.csv) use eight disjoint 8,323–8,324-token histories, each primed separately so that no other client's long prompt determines the prefill boundary. The reference is the original v0.9.0 build after restoration. The requests at widths 1, 2, 4 and 8 have 96 output tokens available. These are text fingerprint matches, including repeated clients across widths.

| Experiment | Cold, 4 tokens | Greedy | Sampled, fixed seeds |
| --- | ---: | ---: | ---: |
| Shared checkpoint | 8/8 | 15/15 | 6/15 |
| Paired projections | 4/8 | 5/15 | 3/15 |
| Adaptive depth | 8/8 | 15/15 | 5/15 |

The independent test isolates changes outside the shared-prefix use case. Exact ticket checks exercise sharing itself, including different private answers. Together these are smoke and regression checks. They do not establish quality parity across real coding tasks or verify all eight slots filled to their maximum. More useful follow-up tests would include real multi-agent traces, cancellation while a producer owns the retained checkpoint and a repeated unmodified control for the samples.

### Low acceptance

[Unpredictable generation](entropy.csv) used eight short prompts asking for invented planet names at temperature 1.0 and top-p 1.0, with three seed sets and a 128-token cap. This was intended to exercise the reduced-depth path. In rounds with eight live streams, mean speculative depth fell from 1.995 to 1.278. Whole-wave throughput moved from **121.2 to 121.7 tokens/s** at the median. The range widened from 120.5–122.6 to 112.6–133.6. Some outputs ended early, changing the active width during the wave. None of the 24 sampled strings matched across builds. This shows the policy activates. It is weak evidence for a speed gain.

## What changed

All trials use the same Q45 model and preserve ten routed experts. The base is [v0.9.0](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/releases/tag/v0.9.0) at `0c1cac6`. The new engine is a patch on top of that release. The launcher accepts one additional experiment at a time for the tuned profile. Leaving `Q45_TRIAL` unset on this profile selects trial 34. Set `Q45_TRIAL=2` for the v0.9.0 comparison. All modes keep the native reasoning fix.

| Trial | Change relative to trial 2 |
| --- | --- |
| 2 | Same compiled experimental binary with all new optimizations and profiling disabled |
| 10 | Record CUDA events inside shared decode graphs and for prefill operations on both ranks |
| 18 | Favor paired 1,280 and 3,584 projections and small indexer matrices in the existing FP8 weight cache |
| **34 (default)** | Retain a common recurrent checkpoint when several text requests share a long prefix followed by private work |
| 66 | Estimate the value of one additional speculative token at widths 5–8 using observed draft acceptance and round time |

**Shared prefixes.** Only a request already processing its prompt can block a fresh request. The scheduler scores shared boundaries in 7,168-token increments by estimated saved work. Both ranks retain the chosen boundary in an existing recurrent state. Copying still checks the common token prefix and uses the existing sibling-copy path. A grid checkpoint alone cannot satisfy an entire exact prompt. No new KV pools or disk snapshots are allocated. This can defer the first individual request or displace a later checkpoint. It applies to eligible text requests and does not establish image-prefix reuse. Share a stable system brief early, then append each agent's private instructions. Keep unrelated users or trust domains on separate endpoints.

**Placement.** In steady 7,168-token chunks, the number of projection cache hits rose from 122 to 188 per chunk. Hits have different costs. The new selection displaces larger projections and changes the numerical path for some products. The cold measurements favor the original policy.

**Draft policy.** Per-request histories track the fraction of attempts accepted at each position. Cost estimates are split by width, sampling and context. After four consecutive reductions the scheduler probes full depth. It captures the extra CUDA graphs in advance. The existing cap and each request's remaining output budget still apply. The observed eight-way draft count includes shortening near the output limit.

## Where the GPU time went

[CUDA event medians from both GPUs](profile.csv) come from a separate instrumented run. Decode columns cover shared graphs with at least two streams. Context is grouped by the nearest archive length. Prefill figures cover full chunks with starting offsets below or above 65,536. Timings on parallel streams overlap. Do not add expert times to the main-stream total.

| Median, ms | Spark 1 | Spark 2 |
| --- | ---: | ---: |
| Early prefill, complete chunk | 2,933.95 | 2,933.70 |
| Late prefill, complete chunk | 3,181.65 | 3,181.20 |
| Early → late sparse scoring | 250.05 → 497.10 | 248.80 → 496.95 |
| Late EXL3 projections | 905.65 | 914.40 |
| 128K greedy, eight streams, draft | 11.290 | 11.292 |
| 128K greedy, eight streams, target body | 135.863 | 135.882 |
| 128K greedy, eight streams, output head | 2.652 | 2.653 |

The output head took about 1.8% of these three decode phases. A faster target forward pass has much more room to help. During prefill, sparse scoring roughly doubled in time as the context grew.

### Offline output-head screening

[Per-rank probe measurements](screen.csv) cover 16 synthetic normal queries on each real vocabulary half (131,072 rows × 5,632). The probe dequantizes the 6-bit trellis, rotates the weights, packs a 4-bit approximation in blocks of 64 and bounds residuals with Cauchy–Schwarz. It gives the proxy an optimistic exact incumbent and falls back above 256 survivors. The unverified proxy alone selected the correct local winner 23/32 times. **97.60% of rows survived on average. All 32 probes required full fallback** and recovered the reference winner. The timing columns measure individual offline FP64 kernels only. They exclude transfers, CPU filtering and fallback. These bounds apply to the probe's reference arithmetic. They provide no certification for the production split-K kernel. The server never uses this shortcut.

## Reproduce

Start from the [Q45 deployment instructions](../README.md) with matching code and weights on both Sparks. Set `Q45_SLOTS=8`, `Q45_CONTEXT=524288`, `Q45_VISION=1`, `Q45_CACHE_MIB=2048`, `Q45_IDLE=1`, `Q45_PERSIST=0`, `Q45_DYNAMIC=1`, `Q45_CHUNK=7168` and `Q45_LONG_MODE=1`. Rebuild both ranks using the recipe before switching trials. Commands below run at the recipe root. Keep other requests paused. Start each full trial from an idle, stopped pair. Stop only this recipe between trials.

```bash
source q45/profile.sh
url="http://$API_HOST:$PORT"
trial=2   # repeat with 34, 18 and 66
Q45_TRIAL="$trial" ./q45.sh start
python3 -B vision/check_api.py "$url" 524288
python3 -B q45/v09/effort.py "$url"
python3 -B q45/bench.py "$Q45_ROOT" "$url" eight-v010 --context 524288 --subset all > "$trial.jsonl"
```

Use `--subset checks` for independent prompts, `--subset wide` for the second team prompt and `--subset entropy` for hard-to-predict sampling. The latter two were run only on relevant builds. For profiling, launch trial 10, use `--subset short` and collect both container logs in rank order. The first file supplied to the comparison script is the reference.

```bash
python3 -B q45/v010/results.py 2.jsonl 34.jsonl 18.jsonl 66.jsonl
python3 -B q45/v010/results.py --subset checks restored-isolated.jsonl pin-isolated.jsonl paired-isolated.jsonl depth-isolated.jsonl
python3 -B q45/v010/profile.py rank0.log rank1.log
```

The screening probe is separate. Run only with both ranks stopped on idle hardware. Compile it on each Spark and use its local rank and manifest directory. The wrapper requires 117 GiB available.

```bash
mkdir -p build
nvcc -O3 -arch=sm_121a q45/v010/screen.cu -lcuda -o build/screen
python3 -B q45/v010/screen.py "$Q45_ROOT" 0  # use 1 on the worker
```
