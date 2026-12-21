# Inter-GPU transfers, expert scheduling and projection capacity

> Historical benchmark. For these trial commands and patches, use the [archived revision](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/2b83fc87c0334898f555a542dcc67112fa184800/). See the [frozen build](../p25-final/README.md) for current results.

**For four 1M slots**, the earlier expert schedule reduced time waiting at the expert join from 9.80 to 9.00 seconds on the head and from 10.95 to 10.39 seconds on the worker. Cold TTFT improved by 0.63 seconds (1.0%). That is small enough that another launch could reverse the result. The packet experiment and eight-channel override both increased cold latency. Keep automatic NCCL channel selection and serial FP8 reductions.

**For four 512K slots**, increasing the projection cache from 1 to 6 GiB per rank reduced cold TTFT from 61.83 to 58.58 seconds (5.3%). The control run with smaller slots alone saved just 0.38 seconds relative to the 4M reference. Projection time fell by 4.47 seconds on the head and 3.93 seconds on the worker with the larger cache. The minimum available memory was 10.65 and 10.92 GiB respectively. The speed benefit is mainly for uncached prompts. These sampled waves do not establish a sustained decode gain.

## Server comparison

| Build | KV tokens | Projections | Cold TTFT | Repeat | 1 client | 2 clients | 4 clients |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reference | 4,194,304 | 1 GiB | 62.214 s | 7 ms | 33.32 | 54.87 | 78.10 |
| Half KV | 2,097,152 | 1 GiB | 61.83 s | 24 ms | 36.91 | 54.72 | 80.34 |
| Half KV + 6 GiB | 2,097,152 | 6 GiB | 58.578 s | 7 ms | 36.81 | 55.54 | 82.63 |
| Packet overlap | 4,194,304 | 1 GiB | 63.73 s | 9 ms | 31.66 | 52.21 | 80.39 |
| Earlier experts | 4,194,304 | 1 GiB | 61.581 s | 6 ms | 34.73 | 52.74 | 80.86 |
| 8 NCCL channels | 4,194,304 | 1 GiB | 62.782 s | 7 ms | 29.39 | 51.95 | 79.56 |
| Earlier experts, profiling off | 4,194,304 | 1 GiB | 65.36 s | 8 ms | 34.18 | 54.32 | 77.58 |
| Original schedule, profiling off | 4,194,304 | 1 GiB | 62.426 s | 7 ms | 29.50 | 55.63 | 80.82 |

The first row uses the [previous target run](../p25-placement/README.md) at `b5c5070`. Matched tests use CUDA event profiling. The last two rows compare schedules with profiling disabled. Decode is aggregate tokens per second, median of three sampled 128-token waves at each client count. Changing acceptance rates and launch-to-launch variation affect these measurements. Each cold figure in this table is one run. The test covers four concurrent requests and a separate 131,025-token ledger. It does not fill all slots to their limit.

All runs kept four slots, sharded FP8 KV, 6,144-token prefill chunks, batched verification, grouped KV transfers, the 117 GiB preflight check, 10 GiB startup reserve and both watchdog thresholds. Every build reproduced all twelve deterministic baseline replies including the existing Python and slice misses, passed all 20 label checks and returned all three codes on both the cold and cached ledger. The exact repeat reused 131,025 tokens. [Accuracy](quality.csv) · [Retrieval](retrieval.csv) · [Decode waves](waves.csv) · [Minimum available memory](memory.csv)

## Follow-up without profiling

We ran the first ledger after a restart on each schedule, then two fresh ledgers with seeds 87412 and 87413 after the decode waves. All six prompts had zero KV reuse on first submission and complete reuse on repeat. The first ledger includes projection-cache warmup. [Per-run timings and retrieval checks](repeat.csv)

| Schedule | First ledger | Second ledger | Third ledger | Mean | Median |
|---|---:|---:|---:|---:|---:|
| Original | 62.43 s | 61.64 s | 60.69 s | 61.59 s | 61.64 s |
| Earlier experts | 65.36 s | 61.10 s | 60.73 s | 62.40 s | 61.10 s |

Earlier dispatch reduced the profiled wait but showed no consistent end-to-end gain. The mean and median favor different schedules, and the last pair differed by only 40 ms. Keep the original schedule as the default. The eight-channel and packet experiments also remain opt-in. The 6 GiB cache result is a separate single comparison with profiling enabled.

## Where the time went

GPU event totals in seconds over the first 131,023 tokens. The two ranks run together. Reductions include peer waits, and overlapping work means times are not additive. [All prefill stages in milliseconds](prefill.csv) · [Speculative round medians](rounds.csv)

| Build | Rank | Projection | Expert wait | First reduction | Second reduction | Total |
|---|---|---:|---:|---:|---:|---:|
| Reference | head | 18.01 | 9.80 | 4.55 | 5.41 | 62.08 |
| Reference | worker | 17.95 | 10.95 | 4.72 | 4.47 | 62.06 |
| Half KV | head | 17.73 | 9.66 | 4.63 | 5.71 | 61.70 |
| Half KV | worker | 17.95 | 11.19 | 4.32 | 4.07 | 61.70 |
| Half KV + 6 GiB | head | 13.26 | 9.29 | 5.33 | 6.54 | 58.43 |
| Half KV + 6 GiB | worker | 14.02 | 11.41 | 4.31 | 4.02 | 58.45 |
| Packet overlap | head | 18.07 | 9.40 | 5.42 | 6.49 | 63.59 |
| Packet overlap | worker | 18.60 | 10.84 | 5.12 | 4.68 | 63.60 |
| Earlier experts | head | 18.69 | 9.00 | 4.17 | 5.51 | 61.46 |
| Earlier experts | worker | 18.76 | 10.39 | 3.94 | 4.06 | 61.44 |
| 8 NCCL channels | head | 17.70 | 10.07 | 4.51 | 6.23 | 62.65 |
| 8 NCCL channels | worker | 18.43 | 12.16 | 3.72 | 3.87 | 62.65 |

## Capacity trade-off

The half-pool control changes only the slot geometry. The 6 GiB run uses the same four 524,288-token slots. Per full chunk, cached lookups rose from 56 to 392. More projections stay in FP8 without reconversion, but changing cache residency can affect rounding. The startup estimator charges the entire slab. The launcher and engine both reject this larger setting for unsharded KV or 1M slots.

## Transfer and synchronization experiments

The [two-rank transfer test](exchange.csv) checked received bytes and timed batches of 24 simultaneous sends and receives with CUDA events. Each measurement uses the median of seven batches after one warmup. Default throughput was about 21 GB/s per direction for the two large payloads. Changing channel counts and chunk sizes had a small effect. The deployment retains NCCL defaults.

[Packet overlap](../../patches/p25/0019-overlap-fp8-packet-transfers.patch) splits each large FP8 exchange at a scale-block boundary. One stream converts the next chunk while the other exchanges the previous chunk. Both chunks use disjoint portions of the existing buffers. A startup check compares a rank-specific deterministic input reduced by the serial implementation against two pipelined reductions on each rank.

[Expert mode 3](../../patches/p25/0018-schedule-routed-prefill-and-guard-large-cache.patch) starts the routed branch before GDP projections for eligible prefill batches of at least 512 rows. Shared W1 runs before the branch join. The dependency still precedes shared W2 and the fused exchange. The MQA fork point, numerical reduction order and draft policy stay unchanged.

At eight channels, rank 0 transmitted 17,842,176 bytes in 0.830 ms and 22,708,224 bytes in 1.053 ms per exchange. The default took 0.852 ms and 1.070 ms. This small improvement in isolation did not carry over to the server. The packet experiment added exchanges and event dependencies. Its two reduction spans on the head totaled 11.91 seconds versus 9.96 at baseline.

### Reproducing the server runs

Rebuild both ranks once using the normal recipe. Start from the max-context profile with the standard cache and both experimental flags off. Run only one launch at a time, stopping the server between launches. The following are independent alternatives.

```bash
PROFILE=max-context P25_PROFILE=1 ./start.sh
PROFILE=performance PROJECTION_CACHE_MIB=1024 P25_PROFILE=1 ./start.sh
PROFILE=performance PROJECTION_CACHE_MIB=6144 P25_PROFILE=1 ./start.sh
PROFILE=max-context PACKET_PIPELINE=1 P25_PROFILE=1 ./start.sh
PROFILE=max-context EXPERT_PIPELINE=3 P25_PROFILE=1 ./start.sh
PROFILE=max-context NET_CHANNELS=8 P25_PROFILE=1 ./start.sh
PROFILE=max-context EXPERT_PIPELINE=3 P25_PROFILE=0 ./start.sh
PROFILE=max-context EXPERT_PIPELINE=0 P25_PROFILE=0 ./start.sh
```

Use the [same workload and order](../p25-placement/README.md#method) and substitute `--context 524288` for the two performance runs. The 6 GiB run can change FP8 rounding on longer prompts. Match the context window in your client if you switch between the two slot sizes. Changing a shell variable for a single launch leaves the saved profile unchanged.
