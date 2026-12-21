# P25 engine on the four-layer pruning branch

[Setup and profiles](../README.md) · [Benchmark reports](../benchmarks/README.md)

## Build and upgrade policy

The [patch manifest](../patches/p25/SHA256SUMS) pins patches 0001–0024. The frozen base ends at 0021. The build and CI check every file before applying the patches to the pinned P25 source. This preserves the source of the measured deployment, including inactive engine paths. The launcher uses the original expert schedule, serial FP8 reductions, automatic NCCL channels and fixed-depth shared drafting. It exchanges 61 expert pairs during startup. Both ranks should log `pairs=61` and `verified`.

If you used an experimental branch, remove enabled `BLACKWELL_TRIAL`, `K5_COLUMNS`, `SPEC_POLICY`, `EXPERT_PIPELINE`, `ADAPTIVE_SHARED`, `PACKET_PIPELINE`, `PROJECTION_PIPELINE`, `TRACE_TARGET` and `NET_CHANNELS` overrides from your shell or `local.sh`. The launcher accepts their old default values. The [experiment archive](../benchmarks/README.md#experiment-archive) links to the original code and commands.

To upgrade an existing checkout, stop both ranks with `./stop.sh` before changing versions. Keep `local.sh`, update the head checkout, then run `./prepare.sh` and `./start.sh` on the head. Preparation rebuilds and synchronizes the two ranks. Pulling Git changes alone leaves existing runtime binaries in place.

## Optional MTP vocabulary shortlist

Patch 0024 changes the draft output projection only. It takes Tekken IDs 0–65,535, including the special IDs and byte fallbacks. BPE merge rank is a proxy for usage frequency. This is a static subset, so a workload with many later tokens may see lower acceptance. Each rank gets alternating IDs and 32,768 rows. The converter uses the native BF16 output matrix, packs two E2M1 values per byte and chooses an E8M0 scale per 32 weights by comparing the squared error of two adjacent scales.

The greedy draft path maps local winners to global IDs. The sampled path gathers draft logits and scatters them into full vocabulary order, masking missing candidates before sampling. The target still scores all 262,144 tokens. Changing proposals can change seeded samples. Shared draft depth, verification, KV and the projection cache keep the same settings.

Follow the [pruning instructions](../tools/prune/README.md) first. With both ranks stopped, run the following from this branch on the head. The converter needs the pinned Mistral snapshot's final shard, `consolidated-00013-of-00013.safetensors`, and the NVIDIA PyTorch 26.07 container. Set `NATIVE_OUTPUT_SHARD` to use an alternate location for the same file. The script verifies the shard hash and writes separate artifacts in `runtime/`.

```bash
PROFILE=max-context MTP_SHORTLIST=1 ./prepare.sh
PROFILE=max-context PROJECTION_CACHE_MIB=1024 MTP_SHORTLIST=1 ./start.sh
```

If both hosts already have this engine and the base manifests, use `./prepare-shortlist.sh` in place of the full preparation. Check both logs for `32768 local rows/rank`. Run `python3 tools/check_shortlist.py --base http://HOST:8888` on an idle server to check generation beyond the shortlist. Use the actual API host in place of HOST.

Set `MTP_SHORTLIST=0` at the next start for the original draft projection. The launcher defaults to 0. Both settings keep the same model ID and client limits. [Benchmark and validation details](../benchmarks/pruned-shortlist/README.md).

## Preparation

Preparation builds the Docker image when missing, fetches the selected engine at a pinned commit, applies the ordered patches, runs host tests and compiles Zig and CUDA for sm_121a. It downloads the pinned EXL3 snapshot into the standard HF cache on the head. The extractor fetches the native head via public HTTP range requests from the pinned original Mistral checkpoint and checks the resulting 6.07 GiB pack against its SHA-256. Both ranks read local weights. Only the selected model files and referenced objects are synced. Existing worker model files are skipped and verified. The worker needs no Git checkout.

Preparation can take a long time. Use a persistent terminal. On a failed transfer, rerun `./prepare.sh` after checking the error. If a checksum fails, inspect the affected file before trying again. Do not lower memory guards to force a launch.

## Profiles and migration

To keep a profile across restarts, set `PROFILE=${PROFILE:-max-context}` in `local.sh` and sync the file to the worker as described under [Operate](../README.md#operate). Replace the old `KV_SHARD`, `CONTEXT`, `PREFILL_STAGE` and `PREFILL_LATENCY` lines when migrating. Without a named profile, manual settings still work, including the [608K option](../benchmarks/context-608k/README.md) with `CONTEXT=622592`. A named profile sets context and sharding together.

For either sharded profile, look for `sharded=true trunk_pools=6 replicated_mtp=true` in both logs. Each Spark holds six of twelve sparse layers and a copy of the draft cache. Sharded profiles enable [staged prefill](../benchmarks/staged-prefill/README.md) and latency scheduling by default. Staging consumes 652 MiB plus the slot ID buffer per Spark at 1M. Use `PREFILL_STAGE=0` or `PREFILL_LATENCY=0` to disable either independently. See [sharding tests](../benchmarks/kv-sharding/README.md).

### Projection cache

The four-layer pruning branch accepts an experimental **3 GiB per Spark** with four sharded 1,048,576-token slots. This requires patch 0023 on both nodes and the overlay from [the conversion instructions](../tools/prune/README.md). After a rebuild, start a stopped deployment from the head with one of these commands.

```bash
# One launch at 3 GiB with all 4,194,304 KV tokens
PROFILE=max-context PROJECTION_CACHE_MIB=3072 ./start.sh

# After stopping both ranks, return to 1 GiB with the same slot geometry
PROFILE=max-context PROJECTION_CACHE_MIB=1024 ./start.sh
```

The 3 GiB option is specific to this pruned engine. Both launcher and engine reject it with shorter slots. The budget still charges the full projection cache, full-width expert estimate, KV and 10 GiB reserve. The 117 GiB launch minimum and both runtime watchdog floors are unchanged. Always check both rank logs for the actual allocation. A larger projection cache helps only when the associated projection work would otherwise repeat.

For a one-launch trade of context capacity for prefill speed, prepare the same build on both ranks and stop the model before running the following on the head.

```bash
PROFILE=performance PROJECTION_CACHE_MIB=6144 ./start.sh
```

This selects four **524,288-token** slots, 2,097,152 tokens total. Set clients to that window during the test. After stopping, use `PROFILE=max-context PROJECTION_CACHE_MIB=1024 ./start.sh` for four 1,048,576-token slots. A normal launch uses your saved settings. Changing profiles clears the in-memory prompt cache.

P25 stores dequantized FP8 projection weights for later prefill chunks. This cache is independent of prompt reuse and KV capacity. A larger cache consumes the extra memory **on each Spark**. A launch with `PROJECTION_CACHE_MIB=1536` uses 512 MiB more per rank than the 1 GiB default. Additional projections use scratch space once the cache fills.

Upgrade both binaries once using the [installation steps](../README.md#install-on-the-head). For sizes available on all profiles, set `PROJECTION_CACHE_MIB` to `1024`, `1536` or `2048` without rebuilding. Keep the profile default until you measure the lowest available memory on the busier rank under load. Avoid increasing the cache if that leaves little margin above the 5 GiB watchdog.

```bash
# With both ranks stopped and enough headroom on each Spark
PROFILE=max-context PROJECTION_CACHE_MIB=1536 ./start.sh
source ./config.sh
curl -fsS "http://$API_HOST:$PORT/health" | python3 tools/health.py --context 1048576
docker logs nemochonk-p24-rank0 2>&1 | grep projection_cache_mib
ssh "$WORKER" 'docker logs nemochonk-p24-rank1 2>&1 | grep projection_cache_mib'
```

In our [two-Spark tests](../benchmarks/projection-cache/README.md), increasing the cache from 1 GiB to 2 GiB saved no time on a single 131K prompt and left only about 0.21 GiB above the watchdog on the head. We recommend 1 GiB for `max-context`.

Check that both ranks report the same size. They exchange the configured size before allocation. The memory planner charges the full cache to each rank, including space for aligned scales within the configured limit.

## P25 prefill and sampled decoding

The default build applies the [four-slot patch](../patches/p25/0001-four-slot-sharded.patch) to Bob’s P25 snapshot. It uses MXFP8 expert projections, overlapped routing, FP8 prefill reductions, Tensor Core sparse indexing and fused projection kernels. The [projection cache patch](../patches/p25/0002-projection-cache.patch) adds runtime sizing and accounts for it in the memory budget. The [activation fallback](../patches/p25/0003-guard-partial-projection-pairs.patch) keeps the input needed by the second projection when only the first fits in cache.

Sampled MTP now passes each request’s temperature, top-p and min-p to both drafting and verification. A single request uses the native sampled path. Two through four compatible streams use our shared verifier with up to two drafts per stream. Mixed greedy and sampled batches or requests with too little room for a full verification step use ordinary decoding. During active generation, incoming prefills run in slices up to 2,048 tokens to reduce stalls.

The [batched sampling patch](../patches/p25/0005-batched-sampled-verification.patch) writes draft logits in step order and verifies compatible sampled streams in one CUDA launch. Each stream keeps its own seed, sampling parameters, acceptance count and rollback. Set `BATCH_VERIFY=0` for the scalar reference. This changes how the acceptance check runs. The target model already evaluates several sequences together.

The [KV transfer patch](../patches/p25/0006-group-kv-staging.patch) groups the six existing NCCL broadcasts of a sparse layer’s history. Both ranks validate the regions before the first transfer. Grouping is on by default with staged sharded prefill and adds no staging buffers. Set `GROUP_KV=0` for individual broadcasts. The ranks check that both optimization flags agree at startup.

For measurements, set `P25_PROFILE=1` on the head at launch. This enables [CUDA event logging](../patches/p25/0004-profile-staging-and-shared-mtp.patch) on both ranks and is off by default. Feed each rank’s log separately to `python3 tools/p25_events.py` to see median sampled round timings. See [validation and benchmarks](../benchmarks/p25-tuning/README.md) for the controlled comparisons.

The [projection patch](../patches/p25/0007-vectorize-fp8-projections.patch) converts adjacent 5-bit tiles to FP8 with aligned stores. The [expert cache patch](../patches/p25/0008-hint-routed-expert-weight-reuse.patch) adjusts GPU cache hints for W1 and W2 based on how often a tile is read. Both are compiled into the P25 CUDA module. Rebuild and sync it before starting an upgraded deployment.

[The W2 reduction](../patches/p25/0012-specialize-w2-reduction.patch) uses a fixed-order sum for decode batches up to 16 rows. The two-Spark kernel benchmark showed about 38.5% less time in this individual reduction. The [benchmarks and accuracy checks](../benchmarks/p25-fusion/README.md) also cover a fused 5-bit EXL3 projection. Direct FP8 MMA was slower and changed some BF16 outputs, so it remains in the archive.

[Streaming output](../patches/p25/0011-stream-complete-utf8.patch) now buffers up to three trailing bytes when a token ends inside a UTF-8 character. This keeps each JSON event decodable by strict clients. Rebuild the server on upgrade. See the [scheduling measurements](../benchmarks/p25-scheduling/README.md) for both experiments and the stress test.

Use the recipe launcher on the head. The upstream standalone launcher selects two slots. For troubleshooting, `SAMPLED_TOPP_SPEC=0 ./start.sh` restores the older top-p gate for one launch.

## Prefill scheduling

Sharded profiles enable latency scheduling by default. Set `PREFILL_LATENCY=0` for round-robin scheduling or `PREFILL_LATENCY=1` for latency scheduling.

During concurrent cold prefills the optional policy favors the shortest remaining uncached prompt for three chunks, then gives the next waiting slot a turn in rotating order. It gives active streams up to seven additional decode rounds between expensive chunks. This may reduce mean time to first token (TTFT) at the expense of the last prompt’s wait. It does not reduce the work for a single cold prompt.

In a **CPU scheduler simulation**, four equal 128K prompts took 88 chunks in either policy. Mean completion moved from 86.5 to 58.75 chunks. The simulation excludes GPU timing and decode cost. The option is off in the standard profile. The [live comparison](../benchmarks/kv-sharding/README.md) used the optimized sharded engine with this policy enabled.

## Historical experiments

The [archived P24 recipe](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/7b9ad913c7a17dca5836c1c52b60e81e47fac4dd) retains its build instructions, CUDA experiments and optional patches. Earlier benchmark reports refer to that revision.

## Provenance and validation

- The P25 build pins Alexbob0’s [P25 7d snapshot](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/tree/2636cf95f71efe5b12626c76ec565d8f9774d731/p25). The P24 series is retained in Git history for attribution. The P25 patch independently carries forward sharding, concurrent verification and the optional prefill scheduler.

- The retired [P24 engine](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark) builds on [TensorFold](https://github.com/ashhart/TensorFold) and [David Kinnes’ fork](https://github.com/davidkinnes/TensorFold). The first patch adds concurrent native speculation, slot-local rollback, wider EXL3 verification, sparse attention changes, explicit listener binding and updated resource estimates. It draws on TensorFold [#10647](https://github.com/ashhart/TensorFold/pull/10647) and [#10746](https://github.com/ashhart/TensorFold/pull/10746). The second patch adds the optional scheduler and its tests. The third patch implements Tensor Core sparse index scoring and cutoff correction for the P24 prefill path. Patches 4 and 5 target expert prefill and grouped decode. Patches 6 through 8 add KV sharding, paired selection and short verification graphs. Patch 9 avoids evicting a recent conversation when no idle slot offers a reusable state. Patch 10 lets both GPUs process large prefill chunks with a temporary copy of one layer’s history. The archived P24 instructions also cover the single-graph trial.
- [MiaAI Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) provided the watchdog and the toolchain reference. See [NOTICE](../NOTICE), [upstream notices](../attribution/) and [third-party credits](../THIRD_PARTY_NOTICES.md).
- Run `python3 tools/test.py` for offline profile checks. The CI workflow also applies every P25 patch to a clean tree at the pinned revision. Kernel correctness and server timing require real GPUs.
- Recipe and patches are distributed under [Apache-2.0](../LICENSE), subject to retained third-party notices. Model weights, tokenizer and containers have their own terms and are fetched separately.
