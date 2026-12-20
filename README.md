# NemoChonk Flash 422B on two DGX Sparks

Serve **NemoChonk-Flash-422B-A24B-Preview** with four independent sessions over a direct ConnectX-7 link. The default is 512K per slot. [Experimental KV sharding](benchmarks/kv-sharding/README.md) enables 1M per slot. This experimental recipe combines [MiaAI Lab’s 3.0 bpw EXL3 checkpoint](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw), the [original Mistral MTP head](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) and a patched build of [Alexbob0’s P25 TensorFold engine](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/tree/2636cf95f71efe5b12626c76ec565d8f9774d731/p25).

| Setting | Default |
|---|---|
| Parallelism | One tensor-parallel rank per Spark, two RoCE v2 rails |
| KV cache | FP8, four fixed slots of 524,288 tokens each, 2,097,152 total |
| Speculative decoding | Native MTP, up to two drafts per stream during concurrent decoding |
| Prefill | 6,144-token chunks, exact prompt reuse, 1 GiB projection cache on P25 |
| Memory safeguards | 10 GiB startup reserve, watchdog at 5 GiB for 4 s or 2 GiB for two consecutive samples |
| API | OpenAI-compatible chat completions at http://127.0.0.1:8888/v1 |

## Performance on two DGX Sparks

[Expert scheduling and inter-GPU tests](benchmarks/p25-link/README.md) showed shorter waits with earlier expert dispatch but no consistent latency improvement on four 1M slots. The original schedule remains the default. With four 512K slots, moving from 1 GiB to 6 GiB of cached projection weights cut cold time to first token from **61.83 s to 58.58 s** in one profiled 131K comparison. See the [one-launch option](#projection-cache).

[Projection placement and target verification](benchmarks/p25-placement/README.md) tested two cache layouts and a smaller decode change. The default keeps first-fit placement and unrolls the 5-bit projection reduction for up to eight rows. The sum of isolated small-batch projection times fell **2.8% on spark1 and 3.1% on spark2**. The two-stream target pass went from 69.31 to 69.05 ms. Four-stream throughput showed no clear improvement. Rebuild the CUDA module on both Sparks to use the change.

[Rolling recurrent checkpoints](benchmarks/p25-recurrent/README.md) cut time to first token from **116.27 s to 0.48 s** when editing the end of a 276K prompt. The server recomputed 107 tokens instead of 215,147 with the same checkpoint memory. A cold load measured 147.23 s versus 143.13 s before. The benefit depends on the location of the edit. Rebuild the server on both ranks to use this policy.

The [sparse scoring and exact top-K update](benchmarks/p25-sparse/README.md) reduced combined GPU time for these two kernels by **14.9% at 128K** and **36.1% at 1M** on synthetic 64-row tiles. At 128K, cold time to first token measured **61.13 s** versus 62.57 s on the [previous W2 build](benchmarks/p25-fusion/README.md). A full cache hit took 6 ms. Mean cold four-client TTFT rose from 16.40 s to 17.40 s.

Short-prompt median aggregate decode measured **30.20, 52.70 and 73.35 tok/s** with one, two and four clients. These medians were lower than the previous 32.22, 54.10 and 79.44. The short prompts stay below the sparse selection threshold. See the [per-run data](benchmarks/p25-sparse/decode.csv) for sampling variability. Rebuild the server and CUDA module together on both Sparks when upgrading.

### Earlier scheduling benchmark

The [scheduling comparison](benchmarks/p25-scheduling/README.md) used the **max-context** profile. Fixed drafting and the original expert schedule remain the defaults. The streaming fix is active in either configuration.

| Active clients | Fixed drafting, total tok/s | Late expert join + adaptive drafting, total tok/s |
|---:|---:|---:|
| 1 | 31.10 | 30.34 |
| 2 | 53.91 | 51.44 |
| 4 | 77.61 | 75.89 |

Each number is the median of three sampled 192-token runs per client with CUDA profiling off. The default served a cold 131,025-token retrieval in **62.39 s** to first token and an exact repeat in **7 ms**. The experimental combination measured 63.97 s and 7 ms. The four-client cold prefill wave favored the experiment slightly, 16.96 s versus 17.44 s mean TTFT. The results vary across launches.

### Earlier projection benchmark

Measured with the **max-context** profile, four 1M-token slots, a 1 GiB projection cache per Spark, native MTP and profiling off. All rates are in tokens/second. The controlled tests used a shared draft cap of two.

| Clients | Sampled decode, total | Average per client | Sampled end to end | Greedy end to end |
|---:|---:|---:|---:|---:|
| 1 | 31.34 | 31.34 | 35.38 | 36.19 |
| 2 | 54.19 | 27.10 | 51.42 | 52.40 |
| 4 | 77.27 | 19.32 | 62.81 | 61.79 |

Decode measures from the first streamed token to the last completion. The decode columns use the median of three 192-token runs per client at temperature 0.7 and top-p 0.95. The per-client figure divides aggregate throughput by client count. The end-to-end columns include prompt processing and show one pass over four fixed tasks with 128 generated tokens each. Five additional four-client runs gave a median of **67.45** (66.38–69.84) tok/s sampled and **69.82** (69.63–70.36) tok/s greedy.

| Cold prompt workload | Prefill (tokens/s) | Mean time to first token |
|---|---:|---:|
| 12,238 tokens, one client | 1,804 | 6.79 s |
| 25,038 tokens, one client | 2,253 | 11.12 s |
| 49,962 tokens, four clients combined | 2,129 | 15.72 s |

A separate **131,025-token** retrieval took a median **61.83 s** to first token over three cold runs and **7–9 ms** on exact repeats with all input tokens cached. These tests verify the 4M allocation and exercise up to 128K in a single prompt. They do not measure four simultaneous 1M-token prompts. [Full results, comparisons and reproduction steps](benchmarks/p25-projections/README.md).

## Choose a profile

All profiles keep four fixed slots. Each limit includes input, reasoning and output. Slots cannot borrow from each other. The launcher checks available memory on both hosts before starting. The engine separately checks its allocation including the 10 GiB reserve. Both watchdog thresholds stay the same.

| PROFILE | Tokens per slot | Total KV tokens | Sharded KV | P25 projection cache per Spark | Minimum available per Spark |
|---|---:|---:|:---:|---:|---:|
| `standard` (default) | 524,288 | 2,097,152 | No | 1 GiB | 109 GiB |
| `performance` | 524,288 | 2,097,152 | Yes | 2 GiB | 117 GiB |
| `max-context` | 1,048,576 | 4,194,304 | Yes | 1 GiB | 117 GiB |

Use `standard` for the simplest setup. The experimental `performance` profile spends some of the memory saved by sharding on projection weights. Sharding adds communication, so benchmark your workload before assuming a speedup. Use `max-context` on dedicated headless hosts for long conversations. We have verified the allocation and retrieval at shorter lengths. We have yet to fill four 1M slots simultaneously.

After setup, stop both ranks with `./stop.sh` before changing profiles. For a single launch on the head, run one of the following commands.

```bash
PROFILE=standard ./start.sh
PROFILE=performance ./start.sh
PROFILE=max-context ./start.sh
```

To keep a profile across restarts, set `PROFILE=${PROFILE:-max-context}` in `local.sh` and sync the file to the worker as described under [Operate](#operate). Replace the old `KV_SHARD`, `CONTEXT`, `PREFILL_STAGE` and `PREFILL_LATENCY` lines when migrating. Without a named profile, manual settings still work, including the [608K option](benchmarks/context-608k/README.md) with `CONTEXT=622592`. A named profile sets context and sharding together.

For either sharded profile, look for `sharded=true trunk_pools=6 replicated_mtp=true` in both logs. Each Spark holds six of twelve sparse layers and a copy of the draft cache. Sharded profiles enable [staged prefill](benchmarks/staged-prefill/README.md) and latency scheduling by default. Staging consumes 652 MiB plus the slot ID buffer per Spark at 1M. Use `PREFILL_STAGE=0` or `PREFILL_LATENCY=0` to disable either independently. See [sharding tests](benchmarks/kv-sharding/README.md).

### Projection cache

For a one-launch trade of context capacity for prefill speed, rebuild both ranks with the new patches and stop the model before running the following on the head.

```bash
PROFILE=performance PROJECTION_CACHE_MIB=6144 EXPERT_PIPELINE=0 ./start.sh
```

This selects four **524,288-token** slots, 2,097,152 tokens total. Set clients to that window during the test. After stopping, use `PROFILE=max-context PROJECTION_CACHE_MIB=1024 ./start.sh` for four 1,048,576-token slots. A normal launch uses your saved settings. Changing profiles clears the in-memory prompt cache.

P25 stores dequantized FP8 projection weights for later prefill chunks. This cache is independent of prompt reuse and KV capacity. A larger cache consumes the extra memory **on each Spark**. A launch with `PROJECTION_CACHE_MIB=1536` uses 512 MiB more per rank than the 1 GiB default. Additional projections use scratch space once the cache fills.

Upgrade both binaries once using the preparation steps below. For sizes available on all profiles, set `PROJECTION_CACHE_MIB` to `1024`, `1536` or `2048` without rebuilding. Keep the profile default until you measure the lowest available memory on the busier rank under load. Avoid increasing the cache if that leaves little margin above the 5 GiB watchdog.

```bash
# With both ranks stopped and enough headroom on each Spark
PROFILE=max-context PROJECTION_CACHE_MIB=1536 ./start.sh
source ./config.sh
curl -fsS "http://$API_HOST:$PORT/health" | python3 tools/health.py --context 1048576
docker logs nemochonk-p24-rank0 2>&1 | grep projection_cache_mib
ssh "$WORKER" 'docker logs nemochonk-p24-rank1 2>&1 | grep projection_cache_mib'
```

In our [two-Spark tests](benchmarks/projection-cache/README.md), increasing the cache from 1 GiB to 2 GiB saved no time on a single 131K prompt and left only about 0.21 GiB above the watchdog on the head. We recommend 1 GiB for `max-context`.

Check that both ranks report the same size. They exchange the configured size before allocation. The memory planner charges the full cache to each rank, including space for aligned scales within the configured limit.

## Before you start

- Two headless GB10 Sparks with 128 GB unified memory each, a direct ConnectX-7 link, two active HCAs per host, private IPv4 and RoCE v2. Check each host with `ip -br -4 addr` and `rdma link`.
- Docker with NVIDIA GPU support, a CUDA 13 compatible driver, RDMA devices, Bash, SSH, rsync, Python 3.11+ and standard Linux utilities on both. Git, curl and the Hugging Face CLI (`hf`) on the head. Verify access to the pinned model repositories and the NVIDIA PyTorch container.
- Same absolute home path on both hosts and passwordless SSH from the head over the direct link. Clone only on the head. Use a fresh deployment path with no spaces on either host.
- Allow roughly 210 GiB of free local storage per host for weights, native MTP, image and build files. Stop other GPU workloads yourself. The launcher rejects less than 109 GiB available on either host. The engine separately checks its full allocation including reserve, so more can be required. The reference launch had 117 GiB available.
- Use only trusted hosts and networks. The API has no authentication. Keep loopback binding unless you explicitly need a private LAN address. Never forward these ports to the internet.

## Install on the head

```bash
git clone https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks.git
cd NemoChonk-Flash-422B-2x-DGX-Sparks
cp local.sh.example local.sh
${EDITOR:-vi} local.sh
./prepare.sh
./start.sh
```

Set `WORKER`, `HEAD_IP`, both interfaces, both HCA lists and the GID index to match the direct link. Verify each HCA with `cat /sys/class/infiniband/<HCA>/ports/1/gid_attrs/types/<INDEX>`. The example device names vary by cabling. Keep secrets out of `local.sh`, which is copied to the worker. Authenticate with the HF CLI locally if necessary.

Preparation builds the Docker image when missing, fetches the selected engine at a pinned commit, applies the ordered patches, runs host tests and compiles Zig and CUDA for sm_121a. It downloads the pinned EXL3 snapshot into the standard HF cache on the head. The extractor fetches the native head via public HTTP range requests from the pinned original Mistral checkpoint and checks the resulting 6.07 GiB pack against its SHA-256. Both ranks read local weights. Only the selected model files and referenced objects are synced. Existing worker model files are skipped and verified. The worker needs no Git checkout.

Preparation can take a long time. Use a persistent terminal. On a failed transfer, rerun `./prepare.sh` after checking the error. If a checksum fails, inspect the affected file before trying again. Do not lower memory guards to force a launch.

## Operate

Run these commands from the checkout on the head. The examples use the default API address.

```bash
./check.sh
curl -fsS http://127.0.0.1:8888/health
curl -fsS http://127.0.0.1:8888/v1/models
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"NemoChonk-Flash-422B-A24B-Preview","messages":[{"role":"user","content":"What is 6 times 7?"}],"max_tokens":128,"enable_thinking":false}'
docker logs -f nemochonk-p24-rank0
# In another shell, from the same directory
source ./config.sh
ssh "$WORKER" docker logs -f nemochonk-p24-rank1
```

Use `./stop.sh` to stop both ranks and `./start.sh` to resume. A restart clears the in-memory prompt cache. Check `logs/memguard.log` on each Spark if a rank stops. After editing the shared configuration, sync it to the prepared worker with `rsync -a local.sh "$WORKER:$PWD/"` after sourcing the current config. Use a fresh installation for a different worker. Re-run preparation on a stopped cluster for engine changes.

## P25 prefill and sampled decoding

The default build applies the [four-slot patch](patches/p25/0001-four-slot-sharded.patch) to Bob’s P25 snapshot. It uses MXFP8 expert projections, overlapped routing, FP8 prefill reductions, Tensor Core sparse indexing and fused projection kernels. The [projection cache patch](patches/p25/0002-projection-cache.patch) adds runtime sizing and accounts for it in the memory budget. The [activation fallback](patches/p25/0003-guard-partial-projection-pairs.patch) keeps the input needed by the second projection when only the first fits in cache.

Sampled MTP now passes each request’s temperature, top-p and min-p to both drafting and verification. A single request uses the native sampled path. Two through four compatible streams use our shared verifier with up to two drafts per stream. Mixed greedy and sampled batches or requests with too little room for a full verification step use ordinary decoding. During active generation, incoming prefills run in slices up to 2,048 tokens to reduce stalls.

By default, the [batched sampling patch](patches/p25/0005-batched-sampled-verification.patch) writes draft logits in step order and verifies compatible sampled streams in one CUDA launch. Each stream keeps its own seed, sampling parameters, acceptance count and rollback. Set `BATCH_VERIFY=0` for the scalar reference. This changes how the acceptance check runs. The target model already evaluates several sequences together.

The [KV transfer patch](patches/p25/0006-group-kv-staging.patch) groups the six existing NCCL broadcasts of a sparse layer’s history. Both ranks validate the regions before the first transfer. Grouping is on by default with staged sharded prefill and adds no staging buffers. Set `GROUP_KV=0` for individual broadcasts. The ranks check that both optimization flags agree at startup.

For measurements, set `P25_PROFILE=1` on the head at launch. This enables [CUDA event logging](patches/p25/0004-profile-staging-and-shared-mtp.patch) on both ranks and is off by default. Feed each rank’s log separately to `python3 tools/p25_events.py` to see median sampled round timings. See [validation and benchmarks](benchmarks/p25-tuning/README.md) for the controlled comparisons.

The [projection patch](patches/p25/0007-vectorize-fp8-projections.patch) converts adjacent 5-bit tiles to FP8 with aligned stores. The [expert cache patch](patches/p25/0008-hint-routed-expert-weight-reuse.patch) adjusts GPU cache hints for W1 and W2 based on how often a tile is read. Both are compiled into the P25 CUDA module. Rebuild and sync it before starting an upgraded deployment.

[The W2 reduction](patches/p25/0012-specialize-w2-reduction.patch) uses a fixed-order sum for decode batches up to 16 rows. The two-Spark kernel benchmark showed about 38.5% less time in this individual reduction. The [benchmarks and accuracy checks](benchmarks/p25-fusion/README.md) also cover a fused 5-bit EXL3 projection. Direct FP8 MMA was slower and changed some BF16 outputs, so only the standalone benchmark uses that kernel.

[Expert overlap](patches/p25/0009-overlap-fp8-expert-reduction.patch) controls when the main GPU stream waits for routed experts during prefill. The default `EXPERT_PIPELINE=0` waits before the shared feed-forward layers. Mode `1` waits after them. Mode `2` also exchanges completed pairs of FP8 blocks early, preserving the original rank partition and 64-element scale boundaries. Mode `3` starts routed GDP experts before the projections and joins between shared W1 and W2 on large prefill batches. See the [measured results](benchmarks/p25-link/README.md). Mode `2` remains experimental. It shortened the expert wait but added communication overhead.

[Adaptive shared drafting](patches/p25/0010-adaptive-shared-drafting.patch) is available with `ADAPTIVE_SHARED=1`. After eight compatible speculative rounds below 40% draft acceptance for two clients or 50% for three or four, the scheduler measures four plain rounds. If their time per token is at least 5% lower, it continues for 12 more plain rounds before retrying MTP. A change of active requests resets the window. This switches between the configured shared depth and zero without adding graph shapes. Single-client drafting is unchanged. The `tensorfold:mtp_shared_plain_rounds_total` metric counts the probes and extensions. Set `ADAPTIVE_SHARED=0` to use fixed-depth shared verification.

[Streaming output](patches/p25/0011-stream-complete-utf8.patch) now buffers up to three trailing bytes when a token ends inside a UTF-8 character. This keeps each JSON event decodable by strict clients. Rebuild the server on upgrade. See the [scheduling measurements](benchmarks/p25-scheduling/README.md) for both experiments and the stress test.

Use the recipe launchers on both hosts. Bob’s standalone launcher selects two slots. Keep the existing container names for log access and shutdown. After an upgrade, run `./stop.sh`, then `./prepare.sh` and `./start.sh` from the head. The preparation step rebuilds and synchronizes both ranks, including the engine marker checked at launch. For troubleshooting, `SAMPLED_TOPP_SPEC=0 ./start.sh` restores the previous top-p gate on the next start. The P25-only launcher retains the original Docker names for compatibility. Remove any legacy engine and single-graph overrides before upgrading.

See [P25 measurements](benchmarks/p25/README.md) and [cache sizing](benchmarks/projection-cache/README.md).

## Experimental lower-latency scheduling

With both ranks stopped, use `PREFILL_LATENCY=1 ./start.sh` to try it for one launch. Use `PREFILL_LATENCY=0 ./start.sh` to restore round-robin scheduling. Leave the variable unset in local.sh when testing overrides.

During concurrent cold prefills the optional policy favors the shortest remaining uncached prompt for three chunks, then gives the next waiting slot a turn in rotating order. It gives active streams up to seven additional decode rounds between expensive chunks. This may reduce mean time to first token (TTFT) at the expense of the last prompt’s wait. It does not reduce the work for a single cold prompt.

In a **CPU scheduler simulation**, four equal 128K prompts took 88 chunks in either policy. Mean completion moved from 86.5 to 58.75 chunks. The simulation excludes GPU timing and decode cost. The option is off in the standard profile. The [live comparison](benchmarks/kv-sharding/README.md) used the optimized sharded engine with this policy enabled.

## Historical experiments

The [archived P24 recipe](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/7b9ad913c7a17dca5836c1c52b60e81e47fac4dd) retains its build instructions, CUDA experiments and optional patches. Earlier benchmark reports refer to that revision.

## Provenance and validation

- The P25 build pins Alexbob0’s [P25 7d snapshot](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/tree/2636cf95f71efe5b12626c76ec565d8f9774d731/p25). The P24 series below is retained in Git history for attribution. The P25 patch independently carries forward sharding, concurrent verification and the optional prefill scheduler.

- The retired [P24 engine](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark) builds on [TensorFold](https://github.com/ashhart/TensorFold) and [David Kinnes’ fork](https://github.com/davidkinnes/TensorFold). The first patch adds concurrent native speculation, slot-local rollback, wider EXL3 verification, sparse attention changes, explicit listener binding and updated resource estimates. It draws on TensorFold [#10647](https://github.com/ashhart/TensorFold/pull/10647) and [#10746](https://github.com/ashhart/TensorFold/pull/10746). The second patch adds the optional scheduler and its tests. The third patch implements Tensor Core sparse index scoring and cutoff correction for the P24 prefill path. Patches 4 and 5 target expert prefill and grouped decode. Patches 6 through 8 add KV sharding, paired selection and short verification graphs. Patch 9 avoids evicting a recent conversation when no idle slot offers a reusable state. Patch 10 lets both GPUs process large prefill chunks with a temporary copy of one layer’s history. The optional single-graph patch is applied last only when explicitly enabled.
- [MiaAI Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) provided the watchdog and the toolchain reference. See [NOTICE](NOTICE), [upstream notices](attribution/) and [third-party credits](THIRD_PARTY_NOTICES.md).
- Run `python3 tools/test.py` for offline profile checks. The CI workflow also applies every P25 patch to a clean tree at the pinned revision. Kernel correctness and server timing require real GPUs.
- Recipe and patches are distributed under [Apache-2.0](LICENSE), subject to retained third-party notices. Model weights, tokenizer and containers have their own terms and are fetched separately.
