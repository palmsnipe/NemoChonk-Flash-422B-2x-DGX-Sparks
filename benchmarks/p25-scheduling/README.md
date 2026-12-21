# Expert overlap and shared drafting on two Sparks

> Historical benchmark. For these trial commands and patches, use the [archived revision](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/2b83fc87c0334898f555a542dcc67112fa184800/). See the [frozen build](../p25-final/README.md) for current results.

Two NVIDIA GB10s served NemoChonk Flash 422B A24B Preview EXL3 3.0 bpw with native MTP. Each run allocated four fixed slots of 1,048,576 tokens, 4,194,304 total, using sharded FP8 KV. Both ranks kept the 1,024 MiB projection cache, 6,144-token prefill chunks, batched sampled verification, grouped KV transfers and the two-draft cap. The 117 GiB preflight floor, 10 GiB startup reserve, and 5 GiB sustained and 2 GiB hard watchdog thresholds were unchanged.

## Prefill

The [timings](timings.csv) include single cold prompts, a wave of four cold prompts totaling 49,962 tokens, and a repeat retrieval that reused all 131,025 prompt tokens. The two baselines come from the [preceding projection benchmark](../p25-projections/README.md). Each row represents one launch. Compare profiled runs separately because GPU event collection adds overhead.

| Run | Expert schedule | Adaptive drafting | Profiling | Cold 128K TTFT | Four cold clients, mean TTFT |
|---|---|---|---|---:|---:|
| forward | Original | Off | On | 64.04 s | 18.19 s |
| pipeline | Late join and early FP8 exchange | On | On | 64.38 s | 17.90 s |
| late | Late join | Off | On | 62.87 s | 15.83 s |
| normal | Original | Off | Off | 61.43 s | 15.72 s |
| release | Late join | On | Off | 63.97 s | 16.96 s |
| default | Original | Off | Off | 62.39 s | 17.43 s |

The [GPU event totals](prefill-events.csv) span 22 chunks covering the first 131,023 tokens. Each rank runs concurrently. The first and second all-reduce spans include time waiting for a peer. Adding them gives 12.12 s on the head with the original schedule, 12.48 s with the split exchange and 10.73 s with the late join alone. Splitting reduced expert wait from 9.43 s to 7.93 s on the head but did not improve overall prompt latency. These timings depend on the relative speed of both GPUs.

## Decode

The [individual runs](decode.csv) report aggregate throughput from first streamed token to last completion. The sampled benchmark uses temperature 0.7, top-p 0.95 and min-p 0.005. Each client generates 192 tokens. Short prompts can be cached in later runs. The stress workload uses 128 tokens per client at temperature 1.6 with thinking off, top-p 1 and min-p 0. Its purpose is to exercise the fallback. The unprofiled default delivered 49.07 and 77.63 tok/s at two and four clients in the stress test. The combined experiment delivered 45.92 and 71.65 tok/s. These are two waves per concurrency, with different sampled outputs.

| Unprofiled run | One client | Two clients | Four clients |
|---|---:|---:|---:|
| normal | 31.34 | 54.19 | 77.27 |
| release | 30.34 | 51.44 | 75.89 |
| default | 31.10 | 53.91 | 77.61 |

The combined candidate (release) used four plain decode rounds in each four-client sampled wave and none in the two-client waves. High-temperature trials used eight to twelve plain rounds per wave. All remaining shared rounds used up to two drafts per client. See the [fixed-task and memory results](results.csv) for the additional tests. The four-client throughput ranges overlap. Neither change showed a reliable improvement, so both switches default to zero.

## Validation and reproduction

The fixed task suite scored 10/12 on the baseline, the original split-exchange experiment, the combined candidate and the final default. All four missed the same Python and slice cases. On each build, the recipe checked 20 independent answers across greedy and sampled groups with one to four clients. The 128K check retrieved the expected codes on the cold prompt and the exact repeat. These are spot checks. The largest prompt tested here was 131,025 tokens. We did not fill four 1M slots.

During the first stress test, the original stream formatter sent incomplete UTF-8 bytes in separate JSON events. Two runs failed strict decoding. We discarded those incomplete runs. Patch 0011 waits for a complete character and replaces malformed or truncated sequences at text boundaries. Unit tests split a multilingual string at each byte. Both the streaming and regular chat endpoints subsequently returned the same accented text, Chinese character and emoji.

Build with the repository instructions. Use a fresh launch for each profile and keep other clients idle. Change the flags on the launch line to select each test. The host and port come from your local configuration.

```bash
export PROFILE=max-context
source ./config.sh
base="http://$API_HOST:$PORT"
P25_PROFILE=0 EXPERT_PIPELINE=1 ADAPTIVE_SHARED=1 ./start.sh
args=(--base "$base" --context 1048576)
python3 tools/check_nucleus.py "${args[@]}"
python3 tools/check_context.py "${args[@]}" --probe-128k --seed 82735
python3 tools/bench.py "${args[@]}" --nucleus --tokens 192 4 2 2 4 4 2
python3 tools/bench.py "${args[@]}" --stress --tokens 128 4 2 2 4
python3 tools/bench.py "${args[@]}" --nucleus --tokens 192 1 1 1
```

For the 12K, 25K, four-client and prefix workloads, run the pinned P25 `bench_suite.py` with `--tests prefill,cold4,prefix --prompt-tag tp-tune-0817` before the 128K check. For the fixed quality and end-to-end workloads, run [compare_p25.py](../../tools/compare_p25.py) before the sampled waves. See the [earlier benchmark](../p25-projections/README.md) for the source pin and command details. The late-join profiling run skipped the fixed task suite and the standard decode waves.
