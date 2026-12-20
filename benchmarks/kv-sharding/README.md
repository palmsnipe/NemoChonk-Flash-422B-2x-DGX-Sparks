# Four fixed 1M slots on two Sparks

## Deployment and trade-off

`KV_SHARD=1 CONTEXT=1048576 ./start.sh` is an experimental capacity profile. It allocates 4,194,304 tokens across four independent slots of 1,048,576 tokens each. No slot can borrow capacity. Input, reasoning and output must fit together. Stop the recipe first and use two otherwise idle, headless Sparks.

- [Layer ownership](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/7b9ad913c7a17dca5836c1c52b60e81e47fac4dd/patches/0006-layer-kv-sharding.patch) alternates by sparse attention layer. Each rank stores six of twelve FP8 KV pools, including scales and index keys. Both keep the MTP draft pool. For each sparse layer, the peer sends its BF16 query to the owner. The owner runs attention for both query slices and returns the peer's result. Both ranks keep the same projections, expert partition and reductions. This saves memory but adds communication and serializes part of attention. Prefix copies operate on locally owned layers only.
- The [selection kernel](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/7b9ad913c7a17dca5836c1c52b60e81e47fac4dd/patches/0007-vector-topk.patch) evaluates two keys per lane with a packed scan. The [graph change](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/7b9ad913c7a17dca5836c1c52b60e81e47fac4dd/patches/0008-shared-short-graphs.patch) adds short MTP verification graphs for two and three simultaneous streams. The estimate includes a peer query buffer and 256 MiB of graph allowance. The optional single-graph GDP patch stayed off.
- [Cold slot selection](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/7b9ad913c7a17dca5836c1c52b60e81e47fac4dd/patches/0009-cold-slot-lru.patch) evicts the oldest idle slot when no entry can resume. A shared header alone used to win the tie and could overwrite a recent conversation, even if the cached state saved zero computation. A real restorable prefix still wins over a cold slot.
- Both systems ran the same P24 server and CUDA module built from the pinned engine and this patch series. The model revision and native MTP weights were unchanged. See [the parent recipe](../../README.md) for setup and the [replicated KV measurements](../context-608k/README.md) for lower context limits.

| Allocation per rank at 4 × 1M | Replicated KV | Sharded KV |
|---|---:|---:|
| Sparse plus MTP pools | 13 | 7 |
| KV GiB | 33.11 | 17.83 |
| Total startup estimate including 10 GiB reserve | 127.58 GiB | 112.60 GiB |
| Launch with 117 GiB available | Refused | Passed |

The launcher requires 117 GiB available on **both** nodes. The engine also performs its own budget check. The runtime watchdog on each node keeps its 5 GiB floor for 4 seconds and 2 GiB hard floor for two consecutive samples. Startup reserve is part of the estimate and does not guarantee that much free memory during inference.

## Live comparison

### Decode throughput

| Workload | Clients | Historical 512K tok/s | Sharded tok/s | Optimized sharded tok/s | Optimized draft acceptance | Optimized median TTFT |
|---|---:|---:|---:|---:|---:|---:|
| 128K | 1 | 24.55 | 24.02 | 25.44 | 38.98% | 108 ms |
| 128K | 2 | 44.31 | 41.47 | 41.78 | 56.81% | 158 ms |
| 128K | 4 | 64.41 | 62.80 | 61.37 | 59.40% | 282 ms |
| Short | 1 | — | 42.63 | 41.99 | 60.52% | — |
| Short | 2 | — | 60.65 | 60.99 | 78.04% | — |
| Short | 4 | — | 91.34 | 90.54 | 79.76% | — |

At four clients the final 128K runs ranged from 61.01 to 63.50 tok/s. The median was 4.7% below the replicated 512K reference. Use sharding for capacity. These runs do not establish a consistent speedup. TTFT here is the median of the per-wave average times to the first content or reasoning delta.

### Cold prefill and scheduling

A batch of four independent 128K prompts contained **524,285 input tokens** and generated 400 tokens per session. Each column is a single batch. First-token times are sorted by arrival.

| Seconds | First sharded build | Optimized sharded build |
|---|---:|---:|
| Earliest first token | 400.6 | 121.6 |
| Second | 414.5 | 250.9 |
| Third | 416.7 | 368.5 |
| Last | 419.0 | 464.5 |
| Mean first-token time | 412.7 | 301.4 |
| Server busy with prefill | 418.3 | 418.8 |
| Last completion | 445.0 | 480.1 |

The optimized build brought the average first token forward by 27.0%. The last reply finished 7.9% later. Scheduling changed which user waited. Total time spent on prefill differed by less than 1%. The previous 512K profile averaged 351.7 s in the four-client cold trial. For a single 131,025-token retrieval prompt, sharding took 105.4 s on the first build and 105.0 s on the final build, compared with about 88 s previously. The repeated probe took 7 ms and 9 ms respectively.

In a separate mixed test, a 36,900-token prompt started first. Three shorter requests arrived during prefill. All four retrieved their own six-digit codes. First-token times in seconds for 36,900 / 12,324 / 6,180 / 612 input tokens went from 40.84 / 31.20 / 21.98 / 4.66 to 42.72 / 23.53 / 14.56 / 5.42. Use `PREFILL_LATENCY=1` for earlier answers under contention or `PREFILL_LATENCY=0` for round robin.

The first sharded build used round robin. The final build combined the selection and graph changes and the eviction fix with `PREFILL_LATENCY=1`. Differences between those builds include all four changes. The earlier [512K measurements](../grouped-decode/README.md) used the same 128K prompts for four streams, and different seed groups for one and two. Treat small changes as indicative. No confidence intervals were estimated.

[Per-wave data](rounds.csv) includes warmups and cold runs. The rate is total completion tokens divided by time from first streamed token to last completion across the wave. Only compare fully cached waves for decode, because overlapping prefill can dominate this interval. The reported rates are medians of three cached waves per concurrency. The long workload uses independent numeric ledgers, thinking enabled, temperature 1, top-p 1, min-p 0.005 and 400 output tokens. The short report workload uses 192 tokens, temperature 0.01 and thinking disabled. Draft acceptance uses total accepted divided by total drafted across the measured waves.

## Correctness

The optimized server matched all 20 short answer controls. It retrieved three codes in the correct order both cold and cached, and passed four concurrent arithmetic prompts and four follow-up checks. Punctuation differed from the earlier unsharded ledger answer. These are functional tests, and do not establish model-wide numerical equivalence.

The [four-history test](histories.csv) exposed an eviction problem in the second build. Four new conversations sharing a short header kept displacing newer histories while earlier benchmark entries occupied the other slots. In the eight completed follow-up rounds before stopping that test, reuse was 22.34% and median TTFT was 9.61 s. Patch 9 makes a zero-hit decision by recency. After another four-client cold and cached run, all 256 answers were correct over 64 rounds. Follow-ups reused 99.696% of prompt tokens and median TTFT was 0.851 s. The first build also reached 99.696% in its 64-round run. The issue depended on admission order and slot availability. The test now fails on any follow-up round below 98% reuse.

The CSV labels are `shard` for the initial implementation, `tuned-before-fix` for the interrupted run and `tuned-lru` for the deployment. The tables compare the first and last. During the final launch and tests, minimum sampled available memory was 8.94 GiB on rank 0 and 9.36 GiB on rank 1, sampled about once per second. Neither watchdog tripped. This sampling interval can miss transient dips.

The installed GPU kernels wrote keys, values and index keys into the first and last 1,024 positions of each slot. With zero queries, attention should produce the known mean of the values selected from the two ends. Each GPU produced all 16,384 expected BF16 values in decode and 131,072 in prefill. The test used sparse virtual memory in an independent process, with the same 1,048,576 stride as the server. The running server allocated its full cache, but the largest simultaneous end-to-end test was four 128K prompts. **Four full 1M prompts have not been tested.**

The CUDA selection comparison checked 64 rows × 2,048 indices × eight lengths × four score distributions on each GPU, including ties and positions through 1,048,575. Each of the four candidates matched the reference in all 8,388,608 index comparisons across the two GPUs. [CUDA timings](topk.csv) use build 0 for the reference and builds 1–4 for two, four, eight and sixteen keys per lane. Case 0 uses random scores. At 1M, the chosen two-key version took 4.504 vs 5.069 ms on the head and 4.508 vs 5.053 ms on the worker for 64 rows. These are kernel timings only. The other cases exercise repeated, all-equal and nearly equal scores.

## Reproduction

Use an idle server. These benchmarks replace cached prompts. Run the mixed and ledger checks once per cold start or use fresh seeds. Select a scheduler policy before launching the ranks. From the head checkout after a sharded launch, run the following.

```bash
source ./config.sh
base=http://$API_HOST:$PORT
python3 tools/test.py
python3 tools/mixed.py --base "$base"
python3 tools/check_context.py --base "$base" --context 1048576 --probe-128k
python3 tools/bench.py --base "$base" --context 1048576 --report --tokens 192 1 1 1 1 2 2 2 2 4 4 4 4
python3 tools/bench.py --base "$base" --context 1048576 --long --seed 826400 --tokens 400 4 4 2 1 1 2 4 2 1 4
python3 tools/soak.py --base "$base" --context 1048576 --turns 64
```

The code retrieval probe places three codes at different depths in a synthetic ledger. Omit `--probe-128k` and use a fresh seed to attempt a much slower near-limit **single** request. The four-history test checks independent six-digit answers on every turn.

To test the installed CUDA module on each idle node, copy the test sources to the worker or use a shared source checkout. The address test uses a separate process with its own virtual allocations. It never accesses a server's memory. The selection comparison requires a pre-optimization reference module.

```bash
mkdir -p build
g++ -O2 -std=c++17 -I/usr/local/cuda/include tools/verify-kv-boundaries.cpp -lcuda -o build/check-kv
build/check-kv runtime/AllOpt.cubin
nvcc -O3 -std=c++17 -arch=sm_121a tools/verify-dsa-topk.cu -lcuda -o build/check-topk
build/check-topk /path/to/reference/AllOpt.cubin runtime/AllOpt.cubin
```
