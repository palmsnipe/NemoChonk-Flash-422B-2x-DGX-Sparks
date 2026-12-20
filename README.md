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

P25 stores dequantized FP8 projection weights for later prefill chunks. This cache is independent of prompt reuse and KV capacity. A larger cache consumes the extra memory **on each Spark**. A launch with `PROJECTION_CACHE_MIB=1536` uses 512 MiB more per rank than the 1 GiB default. Additional projections use scratch space once the cache fills.

Upgrade both binaries once using the preparation steps below. For subsequent launches, set `PROJECTION_CACHE_MIB` to `1024`, `1536` or `2048` without rebuilding. P24 keeps this cache off. Keep the profile default until you measure the lowest available memory on the busier rank under load. Avoid increasing the cache if that leaves little margin above the 5 GiB watchdog.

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

Use the recipe launchers on both hosts. Bob’s standalone launcher selects two slots. Keep the existing container names for log access and shutdown. After an upgrade, run `./stop.sh`, then `./prepare.sh` and `./start.sh` from the head. The preparation step rebuilds and synchronizes both ranks, including the engine marker checked at launch. For troubleshooting, `SAMPLED_TOPP_SPEC=0 ./start.sh` restores the previous top-p gate on the next start. To return to P24, set `ENGINE=p24` in `local.sh` and repeat the stop, preparation and start steps.

See [P25 measurements](benchmarks/p25/README.md) for tests on the sharded profile. The following optimization experiments record earlier P24 builds.

## Experimental lower-latency scheduling

With both ranks stopped, use `PREFILL_LATENCY=1 ./start.sh` to try it for one launch. Use `PREFILL_LATENCY=0 ./start.sh` to restore round-robin scheduling. Leave the variable unset in local.sh when testing overrides.

During concurrent cold prefills the optional policy favors the shortest remaining uncached prompt for three chunks, then gives the next waiting slot a turn in rotating order. It gives active streams up to seven additional decode rounds between expensive chunks. This may reduce mean time to first token (TTFT) at the expense of the last prompt’s wait. It does not reduce the work for a single cold prompt.

In a **CPU scheduler simulation**, four equal 128K prompts took 88 chunks in either policy. Mean completion moved from 86.5 to 58.75 chunks. The simulation excludes GPU timing and decode cost. The option is off in the standard profile. The [live comparison](benchmarks/kv-sharding/README.md) used the optimized sharded engine with this policy enabled.

## Grouped EXL3 decode

The [fifth patch](patches/0005-grouped-exl3-decode.patch) uses read-only caching for overlapping 3-bit weight loads in the grouped W1 and W2 kernels. It applies automatically. All 11 synthetic routing cases matched the original kernels bit for bit on both Sparks.

| Concurrent requests | Previous aggregate decode | Updated aggregate decode | Change |
|---:|---:|---:|---:|
| 1 | 24.23 tok/s | 24.55 tok/s | +1.3% |
| 2 | 42.23 tok/s | 44.31 tok/s | +4.9% |
| 4 | 59.85 tok/s | 64.41 tok/s | +7.6% |

These are medians of three cached waves with 128K tokens per client and 400 generated tokens each. Cold prefill took slightly longer in this run. See the [kernel measurements, timing ranges and test commands](benchmarks/grouped-decode/README.md).

## Optional single-graph MTP and GDP rollback

With `ENGINE=p24` in `local.sh` and both ranks stopped, `MTP_SINGLE_GRAPH=1 ./prepare.sh` builds the [experimental patch](patches/optional/0005-single-graph-mtp-gdp.patch) alongside the standard patches. The comparison below was measured before the grouped decode update. Start normally with `./start.sh`. Use `MTP_SINGLE_GRAPH=0 ./prepare.sh` on a stopped cluster to rebuild the default version. Changing the flag at startup has no effect.

The candidate matched the original GPU decisions and recurrent state in the regression tests. At four concurrent 128K prompts, median aggregate decode measured **59.81 tok/s** versus **59.85 tok/s** on the standard build. The default build remains the better starting point. See the [side-by-side measurements and validation steps](benchmarks/graph-gdp/README.md).

## Packed expert prefill

The [fourth patch](patches/0004-packed-moe-prefill.patch) pads the shared-memory rows in the W1 and W2 projections and adjusts W1 loop unrolling. It applies automatically at build time. The attention scorer, KV layout, model weights and memory guards stay unchanged.

With 128K tokens per request, the two-Spark system processed about **1,500 uncached tokens/s**. The comparison starts with the Tensor Core build described below. Each concurrency level had one cold wave and three cached repeats.

| Streams | Mean cold time to first token | Time saved | Cached aggregate decode |
|---:|---:|---:|---:|
| 1 | 92.61 → 87.52 s | 5.5% | 25.52 tok/s |
| 2 | 184.33 → 174.39 s | 5.4% | 41.25 tok/s |
| 4 | 363.09 → 345.75 s | 4.8% | 60.13 tok/s |

See the [kernel timings, validation and benchmark instructions](benchmarks/packed-moe/README.md) for the comparison with the previous build.

## Tensor Core sparse attention scoring

The third patch accelerates the attention indexer on full 64-row tiles of a single sequence during prefill, starting at 32,768 positions. The engine assigns eligible tiles to both ranks. Short prompts, partial tiles, mixed-slot verification and decode use the original kernels. No additional weight files, configuration or global GPU buffers are needed.

The scorer uses BF16 Tensor Core operations with FP32 accumulation. A two-pass radix search estimates the cutoff for 2,048 keys. Scores close to the cutoff are recomputed in the original FP32 order before the existing selector handles ranking and ties. Raw scores can differ from the reference. The validation target is the ordered list of selected keys.

Across both GB10s, 78 synthetic cases through 524,288 positions matched the reference on all 4,849,664 selected index positions. A separate comparison build ran both implementations on the same input tensors during a 128K prefill and recorded no differences across more than 2.4 billion index positions. Two retrieval prompts of 66,058 and 105,658 tokens returned the same codes. These checks cover the tested inputs. Even the original engine sometimes produces different free-form wording on repeated requests.

### 128K prefill comparison

With the standard scheduler and independent prompts, mean time to first token fell by roughly 6% in the Tensor Core run. The table compares one cold wave against an earlier baseline with identical seeds. Cached decode is the median of three repeated waves with 400 generated tokens per stream and full prompt reuse. The scoring change does not target decode.

| Streams | Cold TTFT before → after | Cached aggregate decode before → after |
|---:|---:|---:|
| 1 | 98.38 → 92.61 s | 24.24 → 24.40 tok/s |
| 2 | 196.66 → 184.33 s | 43.16 → 41.27 tok/s |
| 4 | 386.04 → 363.09 s | 61.48 → 60.34 tok/s |

See the [benchmark report and reproduction commands](benchmarks/tensor-core-dsa/README.md), [per-stream measurements](benchmarks/tensor-core-dsa/per-stream.csv) and [JSON summary](benchmarks/tensor-core-dsa/summary.json).

## Earlier measurements and reproduction

On the reference pair, four cold 128K requests took 391 s on average to first token. The engine processed 524,285 uncached tokens over about 393 s of prefill. The table uses repeated synthetic prompts with 100% reuse, three waves of 400 generated tokens per stream, temperature 1, top_p 1, min_p 0.005 and thinking enabled. TTFT includes the first nonempty reasoning or content event. Decode is total completion tokens divided by elapsed time from the first such event to the final stream ending.

| Concurrent sessions | Median aggregate decode | Median cached TTFT |
|---:|---:|---:|
| 1 | 24.35 tok/s | 110 ms |
| 2 | 42.05 tok/s | 160 ms |
| 4 | 60.15 tok/s | 270 ms |

The prior short-prompt four-stream median was 69.11 tok/s. These are observations from the reference deployment with the default policy. Different prompt content and acceptance rates will change results.

```bash
# Idle server only. Supply --base http://<LAN-IP>:8888 for LAN deployments.
python3 tools/bench.py --long --tokens 12 4
python3 tools/bench.py --long 1 2 4 4 2 1 2 1 4
```

For an uncached trial choose a new `--seed` or restart first. Inspect `prompt_tokens_cached_total` in the counters (zero deltas are omitted). A cold run can displace active histories. For mixed prompt timing use TTFT and server prefill counters separately, since staggered prefills can overlap decode.

## Provenance and validation

- The P25 build pins Alexbob0’s [P25 7d snapshot](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/tree/2636cf95f71efe5b12626c76ec565d8f9774d731/p25). The P24 series below is for the fallback build only. The P25 patch independently carries forward sharding, concurrent verification and the optional prefill scheduler.

- [P24](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark) builds on [TensorFold](https://github.com/ashhart/TensorFold) and [David Kinnes’ fork](https://github.com/davidkinnes/TensorFold). The first patch adds concurrent native speculation, slot-local rollback, wider EXL3 verification, sparse attention changes, explicit listener binding and updated resource estimates. It draws on TensorFold [#10647](https://github.com/ashhart/TensorFold/pull/10647) and [#10746](https://github.com/ashhart/TensorFold/pull/10746). The second patch adds the optional scheduler and its tests. The third patch implements Tensor Core sparse index scoring and cutoff correction for the P24 prefill path. Patches 4 and 5 target expert prefill and grouped decode. Patches 6 through 8 add KV sharding, paired selection and short verification graphs. Patch 9 avoids evicting a recent conversation when no idle slot offers a reusable state. Patch 10 lets both GPUs process large prefill chunks with a temporary copy of one layer’s history. The optional single-graph patch is applied last only when explicitly enabled.
- [MiaAI Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) provided the watchdog and the toolchain reference. See [NOTICE](NOTICE), [upstream notices](attribution/) and [third-party credits](THIRD_PARTY_NOTICES.md).
- P24 is a separate engine fork. The checkout pins its own commit even when a newer upstream TensorFold tag appears. Both ranks used a freshly built Docker image and matching artifacts. The sharded deployment reused verified local weights and the native MTP pack. A download from an empty cache remains untested in this run.
- Run `python3 tools/test.py` for offline profile checks. The CI workflow also applies every patch, including the optional one, to a clean tree at the pinned revision. Kernel correctness and server timing require real GPUs.
- Recipe and patches are distributed under [Apache-2.0](LICENSE), subject to retained third-party notices. Model weights, tokenizer and containers have their own terms and are fetched separately.
