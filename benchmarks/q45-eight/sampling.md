# Eight-session sampled decoding on two DGX Sparks

Tested on 22 December 2026 with the Q45 engine, eight fixed slots of 524,288 tokens, 4,194,304 sharded FP8 KV positions, vision, a 6,144-token prefill chunk and 2 GiB of projection cache per Spark. [Measurements and output hashes](sampling.json)

## Matched eight-client runs

The baseline uses the grouped draft heads and sampled graphs from `9010329`. The optimized engine is `3fadb9c`. Both ran the same warmed prompts on the same pair of GB10s. A run with unrelated client traffic was discarded and repeated.

| Workload | Batches | Baseline tok/s | Updated tok/s | Change | Median TTFT before → after | Draft acceptance before → after |
|---|---:|---:|---:|---:|---:|---:|
| Sampled, 192 tokens | 8 | 127.52 | 130.93 | +2.7% | 298 → 303 ms | 56.38 → 56.00% |
| Sampled, 128 tokens | 4 | 129.69 | 133.35 | +2.8% | 305 → 299 ms | 61.46 → 62.85% |
| Greedy, 128 tokens | 4 | 144.40 | 144.96 | +0.4% | 270 → 273 ms | 62.91 → 63.21% |

The 192-token run improved in six of eight paired batches. One baseline response stopped naturally at 86 tokens. Removing that entire pair yields 129.18 → 131.47 tok/s (+1.8%). The median per-client p95 gap between stream events changed from 128.55 to 126.84 ms. Only full-width rounds count toward draft acceptance. Small changes in TTFT and throughput vary by run. The three optimizations were timed together.

## Concurrency sweep

Four 128-token batches per row and mode. The sampled sweep warms every width. The greedy sweep follows the earlier recipe and varies the number of cached prompts per batch. Compare greedy results with the [earlier greedy sweep](drafts.md). The two TTFT columns reflect different prompt reuse.

| Clients | Sampled tok/s | Sampled TTFT | Greedy tok/s | Greedy TTFT | Earlier greedy tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 42.55 | 5 ms | 51.73 | 259 ms | 51.86 |
| 2 | 60.65 | 44 ms | 74.86 | 222 ms | 76.48 |
| 4 | 91.54 | 140 ms | 89.00 | 415 ms | 91.18 |
| 6 | 113.34 | 206 ms | 114.27 | 518 ms | 114.45 |
| 8 | 119.52 | 302 ms | 132.03 | 606 ms | 139.07 |

All 84 greedy outputs matched. One sampled response ended naturally at 53 tokens in the final eight-client batch. Both sweeps reached every requested concurrency level.

The eight-client sweep repeated the same 128-token sampled input hashes as the warm comparison. It measured 119.52 tok/s including the early stop and 124.62 tok/s across the other three batches. This variation exceeds the gain in the first comparison. The partially cached eight-client greedy rate was 5.1% below the previously published sweep. Treat the sampled speedup as preliminary.

## Accuracy and memory

- Before starting the new servers, each GPU reproduced all 768 proposals and all packed logit rows byte for byte against the pinned kernels. Each also matched 501 accepted, 171 residual and 336 bonus decisions. The harness covers peaked, tied, masked, near-zero and broad distributions with varying temperature, top-p and min-p.
- The later timing harness replaces every eighth mixed trial with an all-sampled one. While serving, spark1 matched every trial again. On spark2 this separate CUDA process returned an out-of-memory error with the model resident. Both inference ranks remained healthy. Run the standalone binary with the model stopped. The end-to-end measurements use both GPUs.
- All 32 warmed greedy responses matched the previous engine. None of the 96 sampled output hashes matched across deployments. The scheduler assigns random draws by batch row, so the fixed-logit test holds row assignment constant. For end-to-end checks, 16/16 sampled JSON sorts passed. Exact copies passed on 32/32 requests, covering mixed and greedy requests and both modes beyond the short attention boundary.
- Eight distinct retrieval tests passed initially, on repeat and after editing the suffix. The latter two batches reused 54,000 and 53,440 prompt tokens. These are totals across eight requests.
- Vision passed 15/15 checks, JPEG, WebP, PNG, malformed-input rejection and image tool calling. Both eight-client OCR batches returned 7/8 exact strings and 8/8 with whitespace removed. The model separated the digits of `61539` with newlines, as in the earlier test. The repeat reused 1,224 tokens.
- Across the updated inference suites, observed minimum available memory was 7.33 GiB on the head and 7.78 GiB on the worker. The 117 GiB startup check, 10 GiB planner reserve, vision allowance and 5/2 GiB watchdog thresholds stayed in place.

## What changed

The engine selects the new CUDA path for sampled and mixed batches with eight clients, two drafts and a vocabulary of 262,144. Smaller batches and shorter tails use the original sampling kernels.

- During the first logit scan each proposal block writes its own sequence-major BF16 row. This removes 16 device-to-device copy commands per full round. The verifier reads the proposal maximum, cutoff and truncated normalization sum from 256 bytes inside unused draft workspace. The KV pool does not change.
- The top-p search retains up to eight candidates per CUDA thread in shared memory, preserving the original vector order. It uses this cache only when every thread fits and the retained mass covers the target. Broad distributions and overflows fall back to the dense search. The cutoff is still determined by the reference bisection, with the same BF16 early exit. This preserves the full target vocabulary.
- One launch verifies both four-client groups. Rank 0 sends the token and accepted-count arrays in one decision packet before rollback. Both ranks check the embedded sampler and the unmodified Q45 module during startup.

## Reproduction

Use [the eight-slot profile](README.md) with `Q45_VISION=1`, `Q45_SLOTS=8`, `Q45_CONTEXT=524288` and `Q45_CACHE_MIB=2048`. Build from the pinned source with CUDA 13.0.88. The recipe verifies the executable sections of the two additional local kernels separately from the 222 original Q45 sections. Set `build_dir` to the directory under `build/q45.*` that produced the server. On the worker, copy the same `sampling.cubin` and test binary from the head if needed.

With inference stopped, on each Spark use the same test executable, pinned Q45 module and sampling module from the build.

```bash
g++ -O2 -Wall -Wextra -I/usr/local/cuda/include q45/check-sampling.cpp -lcuda -o build/check-sampling
build/check-sampling runtime/AllOpt.cubin "$build_dir/sampling.cubin"
```

For server tests, start the recipe and wait for healthy status. Use the same updated benchmark client on each deployment. Only run one suite at a time.

```bash
source q45/profile.sh
url="http://$API_HOST:$PORT"
for suite in eight-sampling eight-drafts eight-mixed eight-copy eight-long eight-prefix; do
    python3 q45/bench.py "$Q45_ROOT" "$url" "$suite" --context "$CONTEXT"
done
python3 vision/test.py "$Q45_ROOT" "$url" eight
python3 vision/test.py "$Q45_ROOT" "$url" accuracy
python3 vision/check_api.py "$url" "$CONTEXT"
python3 q45/bench.py "$Q45_ROOT" "$url" eight --context "$CONTEXT"
python3 q45/bench.py "$Q45_ROOT" "$url" eight-sampled-sweep --context "$CONTEXT"
```

The first two suites are the direct before/after comparison. The primary suite alternates Python code and French prose across four repetitions each. Every batch gets a four-token warmup per client. The second suite uses the [earlier 128-token method](drafts.md). Temperature is 0.6 with top-p 0.95 for sampling and zero for greedy. Thinking is off. Requests have individual seeds. Batch positions and the number of concurrent participants can change, so identical seeds need not produce identical sampled completions.

Throughput is the mean of per-batch aggregate rates from first content to last completion, excluding each client's first token. TTFT is the median of batch medians. A normal early stop stays in the results. The greedy sweep uses a different warmup pattern. The sampled sweep primes each width before measuring. Short-prompt results do not predict throughput with four million KV positions occupied.
