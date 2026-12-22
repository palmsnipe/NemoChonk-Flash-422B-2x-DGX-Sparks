# Speculative decoding with eight Q45 slots

Tested on 22 December 2026 with two headless DGX Sparks and the same 512K configuration as the [original eight-slot benchmark](README.md). Both builds use vision, sharded FP8 KV (8 × 524,288 = 4,194,304 tokens), 2,048 MiB of projection cache per rank and 6,144-token prefill chunks. Rebuild and sync both ranks together. The wider peer message uses a distinct protocol identifier.

## Decode results

Each row averages four streaming batches, two code and two French prose, with 128 output tokens per client, temperature zero and thinking off. Aggregate throughput excludes each initial token and spans first content to final completion. TTFT is the median of the four batch medians. The previous build at `3e71131` used plain batched decode above four clients. These are sequential measurements on the same hardware. Small differences may reflect normal timing variation.

| Clients | Previous tok/s | Wide MTP tok/s | Change | Wide MTP TTFT |
|---:|---:|---:|---:|---:|
| 1 | 51.98 | 51.62 | -0.7% | 255 ms |
| 2 | 72.71 | 73.77 | +1.4% | 164 ms |
| 4 | 92.00 | 89.91 | -2.3% | 347 ms |
| 6 | 90.80 | 113.82 | +25.4% | 617 ms |
| 8 | 109.49 | 133.64 | +22.1% | 712 ms |

The biggest gains appeared at six and eight clients. Exact-width counters recorded 170 six-stream verification rounds (1,660 of 3,006 drafts accepted, 55.2%) and 190 eight-stream rounds (1,890 of 3,016 accepted, 62.7%). These counts exclude time spent at other widths during admission and completion. The eight-stream sampled code probe at temperature 0.6 increased from 78.72 to 96.00 aggregate tok/s in one 64-token wave.

At eight streams the rate works out to about 16.7 tok/s per client. Four clients averaged about 22.5 tok/s each. The higher throughput comes with tradeoffs. Median first-token latency rose from 435 to 617 ms at six clients and from 651 to 712 ms at eight. At four clients throughput fell 2.3%. Additional repetitions would be useful before attributing small changes to the engine.

## Validation

- All 84 paired greedy output hashes matched the original eight-slot run. Every timed wave reached its requested decoding width. Greedy comparisons cover these prompts only. The sampled test measures throughput, not distributional equivalence.
- All eight clients reproduced distinct 96-token passages exactly in each of three tests covering greedy, mixed sampled/greedy, and warmed 2,339-token prompts. The latter crossed the short-attention boundary. The model accepted 350 of 480 full-width proposals in that test.
- Both retrieval suites passed all 24 checks each. The longer test reused 54,000 of 54,000 tokens on replay and 53,440 of 54,024 after a change to each prompt ending. Median first-token latency was 14.54 s cold, 244 ms on replay and 1.55 s with the new endings.
- Basic vision checks passed 15/15, including colors, two-image order, spatial questions and text. JPEG, WebP, PNG and an image-based tool call passed. Concurrent OCR yielded 7/8 exact strings and 8/8 after removing whitespace, as in the baseline. Repeating the image requests reused 1,224/1,224 prompt tokens.
- Minimum sampled available RAM was 7.38 GiB on the head and 7.93 GiB on the worker. Neither watchdog fired. The short-prompt results do not predict performance at the context limit.

## Implementation and reproduction

- The shared verifier accepts up to eight independent slots. At each step the scheduler caps drafts at the configured depth and at `floor(24 / active_streams) - 1`. Six streams can propose three tokens apiece, eight can propose two. The original 24-row verification and rollback allocations stay in place.
- All active streams share the draft and target passes. Sampled verification uses two groups of at most four, with separate draft and target strides, preserving the original CUDA sampler ABI. Greedy and sampled rows can coexist. Verified copying retains its own four-lane limit.
- Only the steady depth for each width is captured in the eight-slot build. Shorter tails can execute eagerly. No lab API options are required. The metrics `tensorfold:mtp_wideN_rounds_total`, `tensorfold:mtp_wideN_drafts_total` and `tensorfold:mtp_wideN_accepted_total` isolate widths N = 5 through 8 during batch turnover.
- Preserve the 117 GiB startup minimum, 10 GiB reserve, 1,792 MiB encoder allowance and 5 GiB sustained / 2 GiB hard floors. The startup and boundary tests verify capacity. These benchmarks did not fill the entire 4M-token allocation.

Follow the [eight-slot instructions](README.md) with `Q45_CONTEXT=524288` and a fresh experimental build. Use an idle endpoint. The Python suites require the pinned Alexbob0 benchmark tools.

```bash
source q45/profile.sh
url="http://$API_HOST:$PORT"
python3 vision/check_api.py "$url" "$CONTEXT"
for suite in eight-copy eight-mixed eight; do
    python3 q45/bench.py "$Q45_ROOT" "$url" "$suite" --context "$CONTEXT"
done
python3 vision/test.py "$Q45_ROOT" "$url" eight
python3 vision/test.py "$Q45_ROOT" "$url" accuracy
for suite in eight-prefix eight-long; do
    python3 q45/bench.py "$Q45_ROOT" "$url" "$suite" --context "$CONTEXT"
done
```

See [the measurements](wide-mtp.json) for hashes, cache counts and verifier activity by batch width.
