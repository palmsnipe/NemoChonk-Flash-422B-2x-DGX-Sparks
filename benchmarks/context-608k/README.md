# Four fixed KV slots at 608K

The optional 608K profile adds 98,304 tokens per session (+18.75%). It keeps FP8 KV, native MTP, four slots, two shared drafts per stream and 6,144-token prefill chunks. The default remains 512K. Each slot includes prompt, reasoning and output tokens.

## Launch and verify

After preparing both nodes, stop any running instance of this recipe with `./stop.sh`. Use the following commands from the recipe root on the head. The probe sends a synthetic ledger twice, takes several minutes and can evict cached prompts. Use an idle server and a fresh seed for another cold run. For LAN deployments add `--base http://<head-ip>:8888` to the probe.

```bash
CONTEXT=622592 ./start.sh
python3 tools/check_context.py --seed 71153
```

To return to the standard profile, run `./stop.sh` followed by `./start.sh` with the default configuration.

## Memory per Spark with replicated KV

The following estimates apply when `KV_SHARD=0`. See [the sharded profile](../kv-sharding/README.md) for the separate 1M implementation.

The engine allocates a full copy of the FP8 keys, values, scales and sparse index on each rank. Twelve sparse attention layers and one MTP layer each use 652 bytes per token on each Spark. The two copies represent the same positions. The model's maximum position count alone does not determine how many slots fit.

| Tokens per slot | Total tokens | KV per rank | Estimated cost including reserve | Launch policy |
|---:|---:|---:|---:|---|
| 524,288 | 2,097,152 | 16.55 GiB | 110.90 GiB | Default |
| 622,592 | 2,490,368 | 19.66 GiB | 114.03 GiB | Opt in, require 117 GiB available |
| 786,432 | 3,145,728 | 24.83 GiB | 119.24 GiB | Over budget |
| 1,048,576 | 4,194,304 | 33.11 GiB | 127.58 GiB | Over budget |

[Both rank estimates](budget.csv) come from P24’s `estimateRankMemoryProfile` and `checkMemoryBudget` using the two native-MTP manifests, the reference settings and 117 GiB available. Passing the estimate alone does not qualify a profile for deployment. The 10 GiB reserve is part of the startup estimate. Actual memory use also includes allocations outside this estimate. The independent watchdog on each Spark enforces a 5 GiB floor for four seconds and a 2 GiB hard floor for two consecutive samples. Both remain active throughout inference.

## On-device check

Both ranks used the [grouped EXL3 decode patch](../grouped-decode/README.md) with dual-rail RoCE. The API reported four slots of 622,592 tokens. A cold 617,475-token prompt took 659.437 s to the first streamed token. An immediate repeat reused all 617,475 tokens and took 0.015 s to the first token. Both runs retrieved the three embedded shipping codes in order. The two trials used identical synthetic input at temperature zero with thinking disabled and 72 reply tokens allowed. An exact replay is a best case for reuse. A changed prompt can take much longer.

Four simultaneous arithmetic requests and their four follow-ups also passed. The large prompt used one slot. This test does not measure four simultaneous 608K prefills.

All 20 short outputs matched the 512K control. In a separate multi-turn test with deliberately truncated first replies, one of four follow-ups continued the prior answer. After allowing complete first replies, all four returned the requested word.

Available memory sampled once per second reached a minimum of 7.50 GiB on rank 0 and 7.76 GiB on rank 1. Both watchdogs were active. Neither rank restarted.

The [short control](../grouped-decode/README.md) used four waves per concurrency with 192 generated tokens per stream and reports the median aggregate rate across the final three. The 608K profile trades memory headroom for capacity. These short measurements cannot establish a throughput change for long prompts.

| Clients | 512K slots (tok/s) | 608K slots (tok/s) |
|---:|---:|---:|
| 1 | 42.34 | 43.04 |
| 2 | 62.50 | 61.08 |
| 4 | 93.84 | 91.07 |
