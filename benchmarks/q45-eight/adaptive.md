# Q45 with compact idle banks and adaptive drafts

[Settings](../../q45/README.md#eight-slot-tuning) · [Measurements, input and output hashes](adaptive.json) · [Alexbob0 v1.1](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/releases/tag/v1.1)

22 December 2026, two DGX Sparks over direct dual-rail RoCE. Both runs use eight fixed 524,288-token sessions, 4,194,304 total FP8 KV tokens, vision and a 2 GiB projection cache per Spark. The comparison uses our archived v0.6.0 eight-slot results on this pair. The target weights, draft head and shortlist stayed the same. The new run combines RAM banks, a bounded replay burst, acceptance-based draft depth and 7,168-token prefill chunks. This measures their combined effect. It does not isolate individual speedups.

**Result.** At eight clients, aggregate throughput rose 8.9% greedy and 4.9% sampled. The largest change was cached response time. Cold prefill stayed near 2,400 tokens/s. There is little evidence for increasing chunk size alone.

## Decode and cached requests

Mean aggregate decode across four code and prose batches per width, with up to 128 output tokens per client. Rates count output after the first token on each stream, from the first content in the batch to the last completion. The sampled sweep primes each batch, then uses temperature 0.6, top-p 0.95 and fixed seeds. The greedy sweep permits partial prompt reuse. TTFT is the median of the sampled batches' client medians.

| Clients | Greedy tok/s, old → new | Sampled tok/s, old → new | Sampled change | Sampled TTFT, old → new |
|---:|---:|---:|---:|---:|
| 1 | 50.38 → 51.84 | 42.23 → 45.50 | +7.7% | 4.9 → 4.8 ms |
| 2 | 74.02 → 76.94 | 62.33 → 63.39 | +1.7% | 41.1 → 6.9 ms |
| 4 | 91.06 → 94.26 | 88.08 → 90.83 | +3.1% | 115.8 → 12.1 ms |
| 6 | 112.43 → 117.90 | 107.98 → 113.38 | +5.0% | 200.6 → 15.3 ms |
| 8 | 137.73 → 149.92 | 128.27 → 134.61 | +4.9% | 292.3 → 20.0 ms |

All 168 timed input hashes matched the baseline. 84/84 greedy output hashes matched. Three sampled completions ended before 128 tokens, compared with one in the archived run. Batch ordering and draft depth can change sampled output. See the task checks below. Small rate differences can reflect timing noise.

## Long prompts

Synthetic six-digit retrieval with distinct archives per client. Each row is a single cold batch followed by an exact replay. The two builds used identical request hashes. Cold batches started with zero cached tokens and replays reused the entire input. Prefill is uncached prompt tokens divided by engine prefill busy time. TTFT includes scheduler wait from the first request launch. Last TTFT is the time until every stream has started.

| Prompt per client | Clients | Prefill tok/s, old → new | Median cold TTFT, old → new | Last cold TTFT, old → new | Median replay TTFT, old → new |
|---:|---:|---:|---:|---:|---:|
| 16,384 | 1 | 2424 → 2421 | 6.76 → 6.77 s | 6.76 → 6.77 s | 5.4 → 5.5 ms |
| 16,384 | 2 | 2395 → 2418 | 10.81 → 10.20 s | 13.75 → 13.62 s | 41.2 → 9.7 ms |
| 16,384 | 4 | 2413 → 2414 | 17.94 → 17.07 s | 27.36 → 27.35 s | 108.7 → 12.7 ms |
| 81,920 | 1 | 2401 → 2417 | 34.12 → 33.89 s | 34.12 → 33.89 s | 9.8 → 11.4 ms |
| 81,920 | 2 | 2402 → 2411 | 52.49 → 51.42 s | 68.29 → 68.02 s | 43.0 → 12.5 ms |
| 81,920 | 4 | 2386 → 2416 | 92.07 → 90.78 s | 137.51 → 135.82 s | 169.8 → 81.5 ms |

## Cache behavior and correctness

The copy checks in the JSON file compare the scheduler before and after coalescing exact hits on the experimental build. For example, mixed sampled and greedy copies started in 19.6 ms versus 312 ms. The decode and prefill tables above use the released build as their baseline.

* The ninth distinct retrieval displaced a 16,438-token prompt. Both ranks restored all of it. TTFT went from 7.76 s cold to 10.3 ms on return. The ten retrievals were correct.
* The initial port kept reusing one short slot after this sequence. Rotating recent short slots restored 8,720/8,720 tokens in the immediate eight-client replay, with 20.8 ms median TTFT.
* Eight prompts that crossed the first 7,168-token checkpoint passed all 24 retrievals. The replay reused 62,192 of 62,192 prompt tokens. After appending a short instruction the server reused 61,632 of 62,216 (99.1%). Median TTFT was 16.11 s cold, 20 ms for the exact repeat and 1.49 s after the edit. The roughly 1K prompts in the shorter test had no reusable checkpoint after the same edit.
* All 28 long retrievals and 32 exact passage copies passed, including mixed and sampled decoding. Sampled JSON sorting passed 16/16.
* The API read JPEG, WebP and PNG correctly and called the requested tool with the word from the image. Vision passed 15/15 checks and all 25 pixel-cache cases. Eight-client OCR matched the previous build at 14/16 exact and 16/16 ignoring whitespace. One number came back on separate lines twice.
* The planner required 116.95 GiB per Spark including the 10 GiB reserve and 1,792 MiB vision allowance. With those allowances the 8,192 and 12,256 chunk plans required 118.06 and 120.45 GiB, beyond the available 117 whole GiB at startup. Both stayed untested. Two compact banks per GPU accept displaced prefixes of 16,384 to 24,576 tokens. Earlier edits may need more prefill because each slot keeps two extra checkpoints instead of five.
* The lowest observed MemAvailable was 6.65 GiB on the head and 7.20 GiB on the worker, sampled every 250 ms. The 117 GiB startup check, sustained 5 GiB floor and 2 GiB hard floor stayed in place. This measured up to eight active decoders and 80K-token prompts at four clients. Eight full 512K prompts were not stress-tested.

## Reproduce

Use an idle pair with the experimental build and identical settings on both nodes. Start with an empty vision cache. Run from the head.

```bash
export Q45_IDLE=1 Q45_DYNAMIC=1 Q45_CHUNK=7168 Q45_PERSIST=0
source q45/profile.sh
./q45.sh start
url="http://$API_HOST:$PORT"
python3 -B vision/probe.py "$url"
python3 -B vision/test.py "$Q45_ROOT" "$url" accuracy
python3 -B vision/test.py "$Q45_ROOT" "$url" eight
python3 -B q45/check_sort.py "$Q45_ROOT" "$url"
for suite in eight-copy eight-mixed eight-long; do
    python3 -B q45/bench.py "$Q45_ROOT" "$url" "$suite" --context "$CONTEXT"
done
python3 -B q45/check_idle.py "$Q45_ROOT" "$url"
for suite in eight eight-sampled-sweep eight-prefill; do
    python3 -B q45/bench.py "$Q45_ROOT" "$url" "$suite" --context "$CONTEXT"
done
python3 -B vision/check_api.py "$url" "$CONTEXT"
python3 -B q45/bench.py "$Q45_ROOT" "$url" eight-prefix --context "$CONTEXT" --prefix-stride 7168
```
