# Q45 vision on two DGX Sparks

Measured 21 December 2026 on two headless GB10s with sharded KV, four fixed 1,048,576-token slots, 2,048 MiB of projection cache per rank and 6,144-token prefill chunks. This test confirmed the configured capacity. It did not fill four million tokens. See [results.json](results.json) for individual timings and output hashes.

## Streaming performance

| Clients | Text baseline tok/s | Text with vision tok/s | New charts tok/s | Repeated charts tok/s | New chart TTFT | Repeat TTFT |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 51.26 | 51.42 | 42.91 | 42.95 | 684 ms | 5 ms |
| 2 | 75.34 | 78.08 | 66.21 | 79.16 | 1,120 ms | 34 ms |
| 4 | 90.84 | 92.24 | 71.05 | 99.51 | 2,007 ms | 100 ms |

Rates are aggregate output tokens per second. The timed interval runs from the first content in the batch to the last completion and excludes one initial token per client from the numerator. It includes the wait for any remaining clients to start. TTFT is median time to first content, including image preparation. Thinking was off, temperature zero, 128 output tokens per client.

Text columns average four batches per concurrency, two code and two prose. Small differences are within the range where more trials would be needed to establish a gain. All 31 input and output hash pairs matched, including the smoke and retrieval checks. On one 8,236-token retrieval prompt, cold TTFT rose from 3.56 to 3.93 seconds and repeat TTFT from 4.4 to 5.3 ms.

Each vision row used one wave of different 672 × 448 charts and one exact repeat after encoder warmup. All 427 prompt tokens per client hit on replay. New images queue for the split encoder, so the cold rate captures staggered starts. Chart descriptions measure speed, not correctness.

## Accuracy and limits

- 15/15 basic synthetic checks covering colors, OCR, spatial reasoning and two-image ordering. Initial result was 14/15. The final preprocessing caps flat-color inputs at 224 px. Detailed 896 × 896 mock interfaces passed 8/8 row-reading and button-color checks.
- Four simultaneous distinct OCR requests returned 4/4 exact strings. Non-streaming PNG, JPEG and WebP checks passed. The model returned the correct JSON argument for an image-based function call. Pi also read a synthetic PNG in an isolated client profile.
- A 51-turn simulation with distinct images read the latest number correctly. Cold TTFT was 9.89 s. Replacing only the last screenshot reused 6,144 of 7,803 tokens and took 996 ms. Repeating the updated request reused all 7,803 tokens and took 9.5 ms.
- A single message with 51 distinct numbered images also returned the correct last number. **Failure** in a separate test with 50 identical red squares followed by one blue square. The model answered red for the final image. A successful HTTP response does not guarantee reliable visual recall.
- Against a separate CPU PyTorch BF16 computation from the original checkpoint, the 504 × 196 SPARK fixture produced 126 rows. Global cosine was 0.9892, mean row cosine 0.9862, minimum 0.7414 and RMSE 0.00255. The mean cleared the 0.98 smoke threshold. The weakest row warrants further study. This limited suite cannot establish full multimodal parity.
- Each encoder process showed 404 MiB in nvidia-smi after testing. The minimum sampled MemAvailable was 6.62 GiB on the head and 7.49 GiB on the worker, including CPU validation and tokenizer tests. Neither watchdog fired. Both retained the 5 GiB sustained and 2 GiB hard floors.

## Reproduce

Use an idle pair with the [vision build](../../vision/README.md). Run the text suite separately on the previous and experimental builds with fresh prefix states. For an external deployment, set the source argument to the pinned Alexbob0 checkout. Ensure the test font is available.

```bash
source q45/profile.sh
base="http://$API_HOST:$PORT"
python3 q45/bench.py "$Q45_ROOT" "$base" vision-text
for suite in accuracy regression panel history throughput adjacent; do
    python3 vision/test.py "$Q45_ROOT" "$base" "$suite"
done
python3 vision/check_api.py "$base"
```

Inspect the per-request ok fields, including the known history failure. For the CPU check, capture the exact post-resize RGB input and matching runtime/vision-cache entry using the grid and ID from the gateway journal. Run in a CPU environment with PyTorch, enough spare RAM and access to the pinned source file.

```bash
python3 vision/reference.py "$SHARD_13" fixture.rgb 504 196 "$EMBEDDING_FILE"
```

The measured deployment reused the pinned manifests and verified Q45 CUDA module. We compiled the patched Zig server and both encoder stages, checked the patch against a clean archive and ran the server suite with the real tokenizer. A complete fresh model download and installation was outside this benchmark.
