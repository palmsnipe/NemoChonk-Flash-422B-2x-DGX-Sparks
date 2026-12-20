# Faster cold prefill with four 1M slots

## How to run it

Use this checkout's [setup procedure](../../README.md). Rebuild the server for both ranks. The v0.1.0 executable does not recognize the new flag. Start from the head with both ranks stopped.

```bash
KV_SHARD=1 CONTEXT=1048576 PREFILL_LATENCY=1 PREFILL_STAGE=1 ./start.sh
```

The scheduler policy is independent of staging. Use `PREFILL_STAGE=0` to restore the previous attention path on the next start. The engine checks that both ranks agree before allocating GPU memory.

## Why the change helps

The sharded server stores each of the twelve sparse attention layers on one rank. In v0.1.0, the owner received the other GPU's queries and computed attention for both. This works well for small requests but leaves the peer waiting on long inputs. The [profile](profile.csv) showed the cost of sparse index selection increasing with the position in the prompt. For example, the 6,144-token chunk starting at offset 67,584 spent about 0.33 s per GPU on indexing. At offset 122,880 that rose to 0.77 s.

[Patch 10](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/7b9ad913c7a17dca5836c1c52b60e81e47fac4dd/patches/0010-stage-prefill.patch) makes one temporary copy of the layer's preceding FP8 keys, values, index keys and scales. Each GPU then computes its own attention heads. The existing split indexer divides eligible tiles between the two GPUs. The owner writes the new permanent entries and the peer reuses its scratch space at the next layer. The same CUDA stream orders transfers and computation, including across slot changes. The path rebuilds its scratch state from the current owner every time. It does not depend on stale copies surviving cancellation, rollback or cache eviction.

Staging requires single-slot prefill, at least 1,024 new rows, and no more than 256 previous rows per new row. The last constraint limits network traffic for small follow-ups to a large history. Decode, MTP verification and small prompt additions retain the original path.

| Per Spark | Sharded v0.1.0 | With staging |
|---|---:|---:|
| Permanent KV | 17.83 GiB | 17.83 GiB |
| Temporary history | 0 | 652 MiB + 24 KiB zero slot IDs |
| Total estimated including 10 GiB reserve | 112.60 GiB | 113.24 GiB |
| Minimum available before launch | 117 GiB | 117 GiB |

Both tests used four independent 1,048,576-token slots, 6,144-token chunks, native MTP and latency scheduling. Both watchdogs retained a 5 GiB threshold for four seconds and a 2 GiB threshold for two consecutive samples.

## Results on two DGX Sparks

| Cold workload | Sharded v0.1.0 | With staging |
|---|---:|---:|
| One 131,025-token retrieval, first token | 103.24 s | 88.47 s |
| Same request repeated, first token | 6 ms | 6 ms |
| Four 128K requests, mean first token | 301.39 s | 257.04 s |
| Four 128K requests, last first token | 464.48 s | 395.96 s |
| Four 128K requests, server prefill time | 418.77 s | 351.74 s |

The individual retrieval test used the same ledger before and after. The four-client comparison uses the [prior release's measurements](../kv-sharding/README.md) with identical seeds, scheduling policy, hardware and output budget. Each cold value comes from one trial. Do not generalize the percentages to all workloads.

The last completion in the cold four-client trial arrived after 412.4 seconds, compared with 480.1 earlier. In the nine fully cached waves, median **aggregate** decode rates were 24.52, 41.12 and 63.20 tok/s with one, two and four clients, respectively. The prior medians were 25.44, 41.78 and 61.37. These are medians of three sampled waves per concurrency. Draft acceptance varies and no consistent decode speedup was established. See [wave counters](waves.csv) and [retrieval results](retrieval.csv).

The staged build matched 20 short reference answers and all 16 outputs across four distinct multi-turn conversations, including small and large continuations. A separate run checked four growing histories for 64 rounds. All 256 answers were correct, follow-ups reused 99.696% of input tokens, and median follow-up time to first token was 0.844 s. These checks do not measure model-wide numerical equivalence.

The 262,155-token test retrieved all three codes correctly in 203.05 seconds cold and 14 ms on an exact repeat. We did not measure a 256K baseline. The lowest sampled available memory during the staged run was 8.41 GiB on the head and 8.66 GiB on the worker. Neither watchdog tripped. We tested four concurrent 128K prompts and one 256K prompt. Four simultaneous full 1M prompts remain untested.

## Reproducing the measurements

Run on the head with the server idle. The probe checks three codes at different positions, repeats the prompt and checks the cache counters. A fresh server or new seed is needed for a cold run. The first four-client batch primes the next nine cached waves. The tests can displace other users' in-memory histories.

```bash
source ./config.sh
base=http://$API_HOST:$PORT
python3 tools/check_context.py --context 1048576 --base "$base" --probe-128k --seed 71351
python3 tools/bench.py --context 1048576 --base "$base" --long --seed 826400 --tokens 400 4 4 2 1 1 2 4 2 1 4
python3 tools/soak.py --context 1048576 --base "$base" --turns 64 --seed 26701
python3 tools/check_context.py --context 1048576 --base "$base" --probe-256k --seed 871231
```

The [baseline profile](profile.csv) used `TF_M5_PROFILE_PREFILL=1` inside both containers during a separate cold run. Durations are milliseconds. The profiler synchronizes the GPU stream and records chunks of at least 512 tokens, excluding the two-token tail in this case. Neither column in the table uses profiled wall times. Timings for the two ranks overlap and should not be summed.
