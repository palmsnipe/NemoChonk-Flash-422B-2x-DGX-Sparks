# Eight fixed sessions with vision

See the [v0.7.0 measurements](adaptive.md) and [tuning instructions](../../q45/README.md#eight-slot-tuning) for the optional 7,168-token chunks, idle history banks and adaptive drafts.

The original experiment keeps the sharded Q45 model, 2 GiB of projection cache per GPU, 6,144-token prefill chunks and the split Pixtral encoder. The normal profile still has four 1M slots. Run only one profile at a time.

## Configuration

Prepare a separate checkout with the [vision instructions](../../vision/README.md). Add these values to local.sh on the head before preparation.

```bash
Q45_VISION=1
Q45_CACHE_MIB=2048
Q45_CHUNK=6144
Q45_SLOTS=8
Q45_CONTEXT=393216
```

For 512K, use `Q45_CONTEXT=524288`. After a profile change, stop the current service, synchronize local.sh with the same checkout on the worker and start again. Keep the clients' context limits aligned. Each fixed slot includes input, reasoning, image tokens and output.

| Profile | Tokens per slot | Total tokens | FP8 KV per rank |
|---|---:|---:|---:|
| 8 × 384K | 393,216 | 3,145,728 | 13.37 GiB |
| 8 × 512K | 524,288 | 4,194,304 | 17.83 GiB |

The engine calculates fixed offsets directly and leaves the four-entry shared-pool protocol alone. The current eight-slot build supports speculative decoding at every width. See the [wide MTP benchmark](wide-mtp.md) for the comparison with the original eight-slot build. Pixtral encodes new images serially. Health checks require the expected slot count, context and total pool. Startup still requires 117 GiB available on each rank, with a 10 GiB planner reserve, 1,792 MiB vision allowance, 5 GiB sustained floor and 2 GiB hard floor. The eight-slot planner also allows 256 MiB for extra graphs. The launcher waits up to one minute after hashing the encoder weights for memory to recover.

## Reproduce

Use a quiet server. Run these commands in the active checkout on the head. The first argument to the benchmark scripts points to the pinned Alexbob0 v1.0 checkout with the q26 benchmark tools.

```bash
source q45/profile.sh
url="http://$API_HOST:$PORT"
python3 vision/check_api.py "$url" "$CONTEXT"
python3 q45/bench.py "$Q45_ROOT" "$url" eight --context "$CONTEXT"
python3 vision/test.py "$Q45_ROOT" "$url" eight
python3 vision/test.py "$Q45_ROOT" "$url" accuracy
python3 q45/bench.py "$Q45_ROOT" "$url" eight-copy --context "$CONTEXT"
```

The decode table averages two code and two French prose batches per concurrency. Each stream generates 128 tokens with thinking off and temperature zero. The aggregate rate counts output tokens after each first token, timed from first content in the wave to the final completion. TTFT is the median of the four wave medians. These short prompts can reuse cached prefixes. The geometric tests check slot boundaries, and the runtime tests sample simultaneous decodes. Neither test fills millions of tokens.

## Baseline results on two headless GB10 Sparks

These measurements were taken at commit `3e71131`, which switched to direct batched decoding above four active streams.

Measured 22 December 2026. The first attempt encountered unrelated LAN traffic and was excluded. Both reported runs used the same head-local client. The 512K run used loopback to isolate the endpoint. See [wave timings and input/output hashes](results.json).

| Clients | 384K aggregate tok/s | 512K aggregate tok/s | 384K TTFT | 512K TTFT |
|---:|---:|---:|---:|---:|
| 1 | 52.18 | 51.98 | 255 ms | 255 ms |
| 2 | 74.15 | 72.71 | 171 ms | 168 ms |
| 4 | 89.46 | 92.00 | 412 ms | 487 ms |
| 6 | 91.20 | 90.80 | 651 ms | 435 ms |
| 8 | 110.54 | 109.49 | 687 ms | 651 ms |

Each wave reached the requested live decode count. Switching from four to eight clients in the 512K profile increased aggregate throughput by 19%. Dividing by client count gives 23.0 versus 13.7 tok/s per client. The six-client case gains little because wider batches cross the speculative verification limit. The 1% difference at eight clients between context sizes is small relative to run-to-run variation. A separate 64-token sampled code wave at temperature 0.6 measured 79.69 and 78.72 aggregate tok/s respectively.

Minimum available memory sampled every 250 ms was 11.87 / 12.33 GiB at 384K and 7.28 / 7.79 GiB at 512K (head / worker). Neither watchdog fired. Short tests cannot establish the minimum under sustained long-context or high-resolution image loads.

## Accuracy and reuse

- All 84 greedy benchmark outputs matched between profiles. All 29 comparable checks per profile matched the four-slot vision baseline, including the arithmetic smoke test. Hash equality checks for regressions only.
- Each profile passed 24/24 ticket retrieval checks and 8/8 simultaneous exact copies of separate 96-token passages. Repeating short tickets reused 8,720/8,720 tokens. Changing their endings gave zero hits on these short prompts.
- On the 512K profile, run `python3 q45/bench.py "$Q45_ROOT" "$url" eight-prefix --context "$CONTEXT"` for longer prompts. Across eight distinct histories, all 24 answers were correct. Initial median TTFT was 14.70 s. Replay reused 54,000/54,000 tokens at 0.24 s. Appending an instruction reused 53,440/54,024 tokens at 1.48 s.
- Each profile passed 15/15 basic vision checks and the image-based function call. Eight simultaneous OCR submissions returned the right characters on all eight, seven exact. The model put each digit of 61539 on a separate line even when queried alone. Replays reused all 1,224 prompt tokens. New image encoding is serialized, so simultaneous submissions do not guarantee simultaneous vision prefill.
