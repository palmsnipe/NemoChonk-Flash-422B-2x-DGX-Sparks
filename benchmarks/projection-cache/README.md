# Projection cache on two DGX Sparks

## Results

Keep **1 GiB per Spark for max-context**. At 2 GiB, the four-prompt cold average improved by 0.94 s, but the single long prompt took 0.55 s longer and sampled throughput with four clients dropped 2.6%. Minimum head memory fell by 1.03 GiB. The 2 GiB test completed only about 216 MiB above the head's 5 GiB watchdog at its lowest sample. No watchdog or temporary cutoff triggered. These are single trials, so small differences may be run-to-run variation.

| Per rank | Cold 131K | Cached 131K | Four cold prompts, mean TTFT | Min available, head / worker |
|---:|---:|---:|---:|---:|
| 1 GiB | 62.246 s | 7 ms | 17.49 s | 6.242 / 6.529 GiB |
| 1.5 GiB | 61.936 s | 9 ms | 20.81 s | 5.744 / 6.044 GiB |
| 2 GiB | 62.795 s | 6 ms | 16.56 s | 5.211 / 5.496 GiB |

Aggregate end-to-end tokens per second by client count

| Per rank | Sampled 1 | Sampled 2 | Sampled 4 | Greedy 1 | Greedy 2 | Greedy 4 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 GiB | 35.33 | 49.20 | 68.51 | 36.13 | 51.39 | 69.98 |
| 1.5 GiB | 33.26 | 50.10 | 66.01 | 34.32 | 52.44 | 70.62 |
| 2 GiB | 33.80 | 48.07 | 66.74 | 35.54 | 51.08 | 70.43 |

All sizes passed both short retrieval cases and the long test on the corrected build. Each repeat reused all 131,025 prompt tokens. All sizes passed 10 of 12 short grading cases, missing `python` and `slice` as in the original 1 GiB baseline. See [full results](results.csv) for per-test prefill rates. The upstream task named `cold_prefill_20k` actually contained 25,036 tokens. We tested only the 1M profile on the hardware in this comparison.

## Method

The only setting varied was `PROJECTION_CACHE_MIB`. All three runs used the same P25 executable, checkpoint and CUDA module on both ranks. We restarted both ranks between sizes and ran the tests in the same order. All runs used `PROFILE=max-context`, four 1,048,576-token slots, 4,194,304 KV tokens, staging, latency scheduling, 6,144-token chunks and native MTP. The launcher required 117 GiB available per Spark. The 10 GiB startup reserve, 5 GiB for four seconds and 2 GiB for two samples stayed in effect.

Projection caching saves repeated weight conversions during prefill. The warm test instead exercises prompt reuse. Each 128K trial asks for three codes in a 131,025-token ledger, then repeats the identical prompt. The four-request prefill test sends four distinct prompts of about 12K each. It measures average time to first content across the four streams. The short generation tests run four tasks in waves of one, two or four clients for 512 output tokens total per row. Rates include prompt processing and HTTP overhead. Sampling uses temperature 0.7 and top-p 0.95. Greedy uses temperature zero.

We sampled Linux `MemAvailable` each second during the benchmark. Shorter dips may be missed. The 2 GiB trial also had a separate temporary stop condition at two readings below 5.125 GiB about 250 ms apart. This extra check was only for the supervised trial. Do not infer sustained load safety or capacity at four completely full 1M slots from these tests.

## Correctness

The initial 2 GiB trial failed both short retrieval cases and the 131K test. We excluded these timings. With a partially filled cache, a fused first projection could produce only FP8 activations even when the following projection needed BF16 input from scratch. The [boundary check](../../patches/p25/0003-guard-partial-projection-pairs.patch) allows fusion when both tiles fit or the second tile already has a cached scale. It accounts for aligned scales and entry capacity. Otherwise the first projection keeps the BF16 activation available. The engine tests cover both sides of the boundary, a previously cached second tile and mismatched keys.

## Reproduce

Use an idle server with no other clients. Keep the default cache for daily use unless both nodes have enough margin. Run each size separately after stopping the recipe and verify memory before increasing it. Monitor both ranks during startup and inference. These commands replace in-memory prompt histories.

```bash
source ./config.sh
base=http://$API_HOST:$PORT
suite=/path/to/pinned-checkout/p25/bench
mib=1024
PROFILE=max-context PROJECTION_CACHE_MIB="$mib" ./start.sh
python3 "$suite/bench_suite.py" --base "$base" --tag profiles --prompt-tag cache-10248 \
    --tests prefill,cold4,prefix --out "build/cache-$mib.json"
python3 tools/check_context.py --base "$base" --context 1048576 --probe-128k --seed 71351
python3 tools/compare_p25.py "$suite" --base "$base" --context 1048576
```
