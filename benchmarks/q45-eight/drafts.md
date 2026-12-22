# Eight-stream sampled graphs and grouped draft heads

Measured on two headless DGX Sparks on 22 December 2026. All builds used eight 524,288-token sessions, 4,194,304 sharded FP8 KV tokens, vision, 2 GiB of projection cache per rank and a 6,144-token prefill chunk. [Results and output hashes](drafts.json)

## Warm eight-client decode

| Build | Greedy tok/s | Sampled tok/s | Greedy TTFT | Sampled TTFT |
|---|---:|---:|---:|---:|
| Wide MTP (d0d602a) | 139.30 | 127.33 | 270 ms | 303 ms |
| Add sampled CUDA graphs (5f6be42) | 139.10 | 128.12 | 272 ms | 295 ms |
| Add grouped heads (23ef31d) | 143.50 | 128.04 | 267 ms | 315 ms |
| Repeat combined build | 145.38 | 122.97 | 271 ms | 309 ms |

The first combined run measured +3.0% for greedy decode and +0.6% for sampled decode against the fresh baseline. Treat small differences cautiously. Only the combined build was repeated. Two of its 32 repeat samples stopped at 12 and 57 tokens with finish reason `stop`. The 122.97 tok/s result includes both shorter completions. Graph replay keeps the proposal chain and target verification in one graph for steady batch depths, with fresh sampling parameters and distinct seed rows for every step. Short tails still run eagerly.

## Greedy concurrency sweep

| Clients | [Previous wide MTP](wide-mtp.md) tok/s | Combined tok/s | Change | Combined TTFT |
|---:|---:|---:|---:|---:|
| 1 | 51.62 | 51.86 | +0.5% | 256 ms |
| 2 | 73.77 | 76.48 | +3.7% | 275 ms |
| 4 | 89.91 | 91.18 | +1.4% | 420 ms |
| 6 | 113.82 | 114.45 | +0.6% | 600 ms |
| 8 | 133.64 | 139.07 | +4.1% | 611 ms |

The separate 64-token sampled code probe with eight clients and no prompt cache measured 92.96 tok/s, down from 96.00 tok/s previously. That is one batch per build. There is no clear sampled throughput gain across these tests.

## Validation

- 84/84 greedy sweep outputs matched the previous run. The warm comparison matched 32/32 greedy and 1/32 sampled responses against baseline. Rerunning the combined build matched 32/32 greedy and 0/32 sampled responses against its first run. The CUDA sampler uses the batch row in its random draw. The scheduler can change that row as requests enter and finish, even with identical request seeds.
- On each GPU, replaying 32 batches of two draft steps with fresh parameters produced the same 512 sampled IDs as eager execution for fixed logits. With the deployed 32,768 rows per rank, greedy partial values and IDs and sampled BF16 logits matched byte for byte on random and tied inputs.
- Two additional eight-client sampled runs each sorted 12 integers per prompt into JSON correctly for all eight requests at temperature 0.6 and top-p 0.95.
- All 32 passage copies matched across eight simultaneous clients in short greedy, mixed, longer greedy and longer sampled batches. On longer ticket prompts, all 24 answers matched. A repeated batch reused all 54,000 prompt tokens and appended requests reused 53,440.
- All 15 vision cases, PNG, WebP, JPEG and the image tool call passed. Concurrent OCR matched 7/8 strings exactly and 8/8 ignoring whitespace. Replays reused 1,224 prompt tokens.
- Minimum available memory sampled during the combined test runs was 7.35 GiB on the head and 7.86 GiB on the worker. The 117 GiB startup check, 10 GiB planning reserve, 1,792 MiB vision allowance and 5 GiB sustained / 2 GiB hard floors stayed enabled.

## Isolated draft head timings

Mean milliseconds per call over 32 launches with synthetic inputs at the deployed 32,768 local rows per rank. Each check ran while inference was idle.

| Spark | Generic argmax | Tiled argmax | Generic logits | Tiled logits |
|---|---:|---:|---:|---:|
| spark1 | 2.270 | 0.796 | 1.185 | 0.779 |
| spark2 | 2.121 | 0.783 | 1.215 | 0.795 |

The draft head accounts for only part of each verification round. These timings exclude the target forward pass, communication, acceptance and rollback.

## How to reproduce

Use the [eight-slot setup](README.md) with vision and 524,288 tokens per slot. Start from the pinned Q45 tree each time. For a controlled comparison, prepare each build with the same benchmark client. The baseline is d0d602a, the second build adds sampled-graph.patch and the third adds draft-tiles.patch. Each server pair must use identical binaries. Stop the old pair before installing another build.

The dispatch uses the two-dimensional grid already supported by the verified Q21 kernels in AllOpt.cubin. The second grid axis selects rows 0–3 and 4–7. Each tile reuses one packed weight read across four input rows. The full target vocabulary and rejection rules stay unchanged. On each idle Spark, compare the old and new kernels with deterministic random inputs and an all-zero input to exercise ties.

```bash
g++ -O2 -Wall -Wextra -I/usr/local/cuda/include q45/check-drafts.cpp -lcuda -o build/check-drafts
build/check-drafts runtime/AllOpt.cubin
```

Once the server is ready, run on the head with no other clients.

```bash
source q45/profile.sh
url="http://$API_HOST:$PORT"
python3 q45/bench.py "$Q45_ROOT" "$url" eight-drafts --context "$CONTEXT"
```

The eight-drafts suite warms each prompt family, then runs greedy, sampled, sampled and greedy batches of eight, with a limit of 128 output tokens per client. The two tasks are Python code and French prose. Sampled runs use temperature 0.6, top-p 0.95 and per-client seeds that change between repetitions. Thinking is off. The aggregate rate excludes the first token and measures the interval from the first content delivered to any client until the last completion. Each reported throughput is a mean of four batches. TTFT is the median of the four batch medians.

For the separate concurrency sweep, run the [wide MTP checks](wide-mtp.md#implementation-and-reproduction). The sweep has different prompt reuse and admission timing. Do not compare its absolute values directly with the warm eight-drafts measurements. The long copy test also replays sampled requests with different temperatures, top-p, min-p and seeds per slot after crossing the 2,048-token attention threshold.

These are short generation tests on one pair of Sparks. They do not establish performance with all 4,194,304 KV positions filled or prove equivalence of sampling distributions.
