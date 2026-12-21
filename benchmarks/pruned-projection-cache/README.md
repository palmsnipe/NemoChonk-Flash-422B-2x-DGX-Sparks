# Pruned EXL3 projection cache on two DGX Sparks

This test changes the space used for dequantized FP8 projection weights. It keeps four sharded 1,048,576-token slots, 4,194,304 KV tokens in total, native MTP and 6,144-token prefill chunks. A larger projection cache can save repeated work across chunks of a cold prompt. A repeated prompt can reuse its KV independently of this setting.

## Prefill

| Cache per Spark | Cold 32K TTFT | Cold 128K TTFT | Effective 128K tokens/s | Exact repeat at 128K |
|---|---:|---:|---:|---:|
| 1 GiB | 14.471 s | 61.386 s | 2,134 | 7–10 ms |
| 2 GiB | 14.613 s | 60.569 s | 2,163 | 9 ms |
| 3 GiB | 14.173 s | 60.357 s | 2,171 | 7–22 ms |

These are median times to first token (TTFT) across three distinct 32,753-token prompts and two distinct 131,025-token prompts at each cache size. Effective throughput divides prompt length by TTFT, including client and scheduling overhead. The repeat column gives the observed range. Each repeat reused the entire prompt and recovered all expected codes. [Individual requests](retrieval.csv)

The 3 GiB setting saved 1.029 seconds at 128K compared with 1 GiB. Its advantage over 2 GiB was only 0.212 seconds, smaller than the 1.157-second spread between the two 3 GiB measurements. The GPU logs showed 56, 123 and 191 new projection cache hits per full subsequent 6,144-token chunk on the head at 1, 2 and 3 GiB respectively. These counters count projection lookups, not cached prompt tokens.

## Decode and accuracy

| Cache per Spark | One client | Two clients | Four clients |
|---|---:|---:|---:|
| 1 GiB | 30.01 | 52.37 | 79.84 |
| 2 GiB | 29.32 | 52.37 | 79.08 |
| 3 GiB | 29.28 | 52.57 | 79.95 |

Values are aggregate median tokens/s for short prompts, 192 tokens generated per client, measured from the first streamed token until all responses finished. One and two clients ran four waves each. Four clients ran ten waves. The [decode data](decode.csv) also includes separate 128-token greedy checks excluded from these medians. The four-client difference between 1 and 3 GiB is about 0.14%, much smaller than the variation across waves.

All three settings matched on the 36 graded outputs, including the same two missed fixed answers and three missed integer-list tasks. Each passed all 20 sampled and greedy streaming label checks. [Case scores](accuracy.csv)

## Concurrent prefill and available memory

| Cache per Spark | Mean TTFT for four clients | Last client TTFT | Min available on head | Min available on worker |
|---|---:|---:|---:|---:|
| 1 GiB | 39.54 s | 59.32 s | 8.91 GiB | 9.20 GiB |
| 2 GiB | 39.73 s | 59.91 s | 7.59 GiB | 7.96 GiB |
| 3 GiB | 39.11 s | 58.67 s | 6.64 GiB | 6.87 GiB |

Each setting ran one simultaneous wave of four distinct 32,749-token prompts. All four clients were active together, none reused prompt tokens and all returned the expected codes. Neither watchdog triggered. [Memory sample counts and minima](memory.csv)

**Keep the 1 GiB default.** The modest reduction in cold TTFT at 3 GiB costs about 2 GiB of memory per Spark, and short decode did not consistently improve. The larger setting remains available for workloads dominated by long uncached prompts.

## Test setup

The [1 GiB pruned baseline](../pruned-4l/README.md) and 2 GiB trial used the same engine. For 3 GiB, patch 0023 added size validation and tests. The rebuilt CUDA module was byte-identical. Both nodes verified identical model and overlay checksums. The three trials ran sequentially, without alternating the order. Small changes can reflect run-to-run variation. The longest single prompt tested was 131,025 tokens. Four 1M sessions were allocated but never filled.

Use the [pruned checkout](../../tools/prune/README.md) with both ranks stopped. Select one size per launch, then use the [same prompts and decode settings](../p25-final/README.md#decode). Stop both ranks with `./stop.sh` between tests. The default remains 1 GiB for max-context.

```bash
PROFILE=max-context PROJECTION_CACHE_MIB=3072 ./start.sh
```

Both ranks budgeted 114.667, 115.667 and 116.667 GiB respectively, including the 10 GiB boot reserve. The 117 GiB startup check, 5 GiB sustained floor for four seconds and 2 GiB hard floor stayed enabled. The memory report samples Linux MemAvailable once per second and can miss short dips.
