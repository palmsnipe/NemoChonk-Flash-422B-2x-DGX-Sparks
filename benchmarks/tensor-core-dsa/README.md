# NemoChonk Flash 422B · Tensor Core sparse attention

Two DGX Sparks, TP=2, EXL3 3.0 bpw, four 524,288-token slots and 2,097,152 total FP8 KV tokens. Native MTP with two shared drafts, 6,144-token prefill chunks, round-robin scheduling and the projection cache off. The 10 GiB startup reserve, 5 GiB sustained guard for four seconds and 2 GiB hard floor stayed in place.

## 128K tokens per session

Each pair shows the earlier standard run followed by the Tensor Core build. Cold TTFT is the mean time to the first nonempty streamed content or reasoning token. The elapsed column includes all 400 generated tokens per request through the last stream ending.

| Streams | Cold TTFT (s) | Reduction | Prefill (tok/s) | Cold elapsed (s) | Cached TTFT (ms) | Cached decode (tok/s total) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 98.38 → 92.61 | 5.9% | 1334 → 1417 | 114.33 → 108.47 | 109 → 108 | 24.24 → 24.40 |
| 2 | 196.66 → 184.33 | 6.3% | 1327 → 1416 | 216.61 → 203.88 | 161 → 163 | 43.16 → 41.27 |
| 4 | 386.04 → 363.09 | 5.9% | 1340 → 1426 | 417.76 → 393.39 | 273 → 278 | 61.48 → 60.34 |

Minimum sampled available memory during the timed runs was 10.60 GiB on spark1 and 10.96 GiB on spark2. The largest run used four simultaneous 128K prompts. Testing all four slots at their 512K limit remains open.

### Measurement protocol

- One cold batch at each concurrency using independent synthetic numeric ledgers, then three identical repeats. Each cold request had 131,068–131,074 input tokens. Counters confirmed zero KV reuse cold and 100% reuse cached. The exact repeats measure an ideal prefix hit.
- The benchmark script, prompt seeds and sampling settings were the same across builds. Thinking was enabled, temperature 1, top-p 1 and min-p 0.005. Prefill speed divides prompt tokens by server prefill time. Cached TTFT is the median across repeated streams. Decode is the median of each repeated batch's total output tokens divided by time from first content to last completion. The [per-stream CSV](per-stream.csv) repeats batch-level columns on every stream row. In both the CSV and the [JSON summary](summary.json), `standard` identifies the baseline and `final` identifies the Tensor Core build. Repeat 0 is cold. Repeats 1–3 are cached.
- Each cold comparison is a single measurement against a prior run, without a confidence interval. Draft acceptance and sampling can move decode rates. The change only targets long prompt processing.

## Correctness

The new path runs on full 64-row prefill tiles from one slot when the tile ends at or beyond position 32,768. The scorer converts E4M3 keys to BF16 and uses FP32 Tensor Core accumulation. A two-pass radix estimate locates the selection boundary. Nearby scores are recomputed in the previous FP32 order before the full selector ranks the keys and resolves ties. This keeps the memory allocation unchanged. The correction margin was tested empirically. The results apply to the tested inputs.

- All 34 host tests passed. The previous 152 executable CUDA kernel sections matched byte for byte. Three new kernels were added.
- 39 test cases per GPU covered random, repeated, zero, closely related and unusually scaled inputs, including the 524,288-position boundary. The uncorrected scorer changed 1,210 index positions. Corrected selection matched all 4,849,664 tested positions.
- A temporary validation binary ran the original and new scoring paths against the very same model tensors in one 131,074-token request. It compared the ordered 2,048-key selections for each eligible row on both ranks. The recorded progress accounts for at least 2,407,530,496 positions with zero mismatches. Its 108.7 s timing is excluded. The production build has no double execution.
- Both long retrieval answers were identical at 66,058 and 105,658 tokens. The original engine varied its wording on three shorter free-response prompts even in two fixed-order controls. The candidate also varied below the new path's threshold. All stable replies and follow-ups matched. Two provisional deployments automatically rolled back on strict free-text checks before the live tensor comparison.
- The 128K microbenchmark on a 64-row tile measured 2.45 → 1.65 ms on spark1 and 2.36 → 1.50 ms on spark2 for scoring plus selection. This is only one stage of prefill.

## Reproduce the workload

The [third patch](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/7b9ad913c7a17dca5836c1c52b60e81e47fac4dd/patches/0003-tensor-core-dsa.patch) adds the scoring path to the pinned P24 engine. Both runs used the standard scheduler, with the optional latency policy disabled. The baseline used the engine before this patch. Use the same checkpoint and build flags for both runs.

From the recipe root, run the [benchmark client](../../tools/bench.py) against an idle server. Change the base URL if the server is bound to a LAN address. Start with a fresh prompt cache on each build. The benchmark can displace existing prompt histories.

```bash
for n in 1 2 4; do
  python3 tools/bench.py --base http://127.0.0.1:8888 --long \
    --seed "$((826000 + 100 * n))" --tokens 400 "$n" "$n" "$n" "$n"
done
```

The measurement client also recorded stream event times for the maximum gap column. The repository client uses the same prompt generator and decoding parameters. Seeds control the input ledgers. Sampled outputs and draft acceptance can vary.
