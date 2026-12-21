# Engine and tuning guide

[Setup and profiles](../README.md) · [Benchmark reports](../benchmarks/README.md)

## Preparation

Preparation builds the Docker image when missing, fetches the selected engine at a pinned commit, applies the ordered patches, runs host tests and compiles Zig and CUDA for sm_121a. It downloads the pinned EXL3 snapshot into the standard HF cache on the head. The extractor fetches the native head via public HTTP range requests from the pinned original Mistral checkpoint and checks the resulting 6.07 GiB pack against its SHA-256. Both ranks read local weights. Only the selected model files and referenced objects are synced. Existing worker model files are skipped and verified. The worker needs no Git checkout.

Preparation can take a long time. Use a persistent terminal. On a failed transfer, rerun `./prepare.sh` after checking the error. If a checksum fails, inspect the affected file before trying again. Do not lower memory guards to force a launch.

## Profiles and migration

To keep a profile across restarts, set `PROFILE=${PROFILE:-max-context}` in `local.sh` and sync the file to the worker as described under [Operate](../README.md#operate). Replace the old `KV_SHARD`, `CONTEXT`, `PREFILL_STAGE` and `PREFILL_LATENCY` lines when migrating. Without a named profile, manual settings still work, including the [608K option](../benchmarks/context-608k/README.md) with `CONTEXT=622592`. A named profile sets context and sharding together.

For either sharded profile, look for `sharded=true trunk_pools=6 replicated_mtp=true` in both logs. Each Spark holds six of twelve sparse layers and a copy of the draft cache. Sharded profiles enable [staged prefill](../benchmarks/staged-prefill/README.md) and latency scheduling by default. Staging consumes 652 MiB plus the slot ID buffer per Spark at 1M. Use `PREFILL_STAGE=0` or `PREFILL_LATENCY=0` to disable either independently. See [sharding tests](../benchmarks/kv-sharding/README.md).

### Projection cache

For a one-launch trade of context capacity for prefill speed, prepare the same build on both ranks and stop the model before running the following on the head.

```bash
PROFILE=performance PROJECTION_CACHE_MIB=6144 EXPERT_PIPELINE=0 ./start.sh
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

With `SPEC_POLICY=0`, the [batched sampling patch](../patches/p25/0005-batched-sampled-verification.patch) writes draft logits in step order and verifies compatible sampled streams in one CUDA launch. Each stream keeps its own seed, sampling parameters, acceptance count and rollback. Set `BATCH_VERIFY=0` for the scalar reference. This changes how the acceptance check runs. The target model already evaluates several sequences together.

The [parallel rejection patch](../patches/p25/0022-parallel-mtp-rejection.patch) adds two policies for sampled MTP. Rebuild and sync both ranks with `./prepare.sh` before enabling them. Set `SPEC_POLICY` on the head. Both ranks check the same value in the startup handshake.

| Policy | Solo sampled drafts | Shared draft cap | Verification with `BATCH_VERIFY=1` |
|---|---:|---:|---|
| `0` | 4 | 2 | Legacy scalar for solo and one block per stream for shared |
| `1` | 4 | 2 | Parallel row reductions followed by ordered rejection sampling |
| `2` | 3 | 2 | Same as 1 with one fewer solo target row |

These caps assume the standard shared depth setting. Greedy decoding is unchanged. Parallel verification uses one CUDA block for each target and proposal distribution, including the bonus target. Each block stores the row maximum, argmax, nucleus cutoff and normalizer in a 16-byte record. A second kernel uses those records in order and stops at the first rejection. The target forward pass still evaluates all candidate rows. Policy 2 reduces this work when only one stream is active, including at the end of a multi-client wave. A different chain length can change seeded sampled replies. Compare [acceptance, round time and decode rates](../benchmarks/p25-draft/README.md) together.

The [KV transfer patch](../patches/p25/0006-group-kv-staging.patch) groups the six existing NCCL broadcasts of a sparse layer’s history. Both ranks validate the regions before the first transfer. Grouping is on by default with staged sharded prefill and adds no staging buffers. Set `GROUP_KV=0` for individual broadcasts. The ranks check that both optimization flags agree at startup.

For measurements, set `P25_PROFILE=1` on the head at launch. This enables [CUDA event logging](../patches/p25/0004-profile-staging-and-shared-mtp.patch) on both ranks and is off by default. Feed each rank’s log separately to `python3 tools/p25_events.py` to see median sampled round timings. See [validation and benchmarks](../benchmarks/p25-tuning/README.md) for the controlled comparisons.

The optional [K5 projection patch](../patches/optional/k5-columns.patch) uses 256 threads for up to eight input rows. For 9–16 rows it uses 512 threads on grids of at most 48 blocks and 128 threads otherwise. The additional warps work on separate output columns. The four K partitions and sum order stay fixed. With the server stopped, run `K5_COLUMNS=1 ./prepare.sh` to rebuild and sync both ranks with the new kernel entry points. Repeating preparation with `K5_COLUMNS=0` restores the original kernels. This is a build option. See [measurements and validation](../benchmarks/p25-columns/README.md).

### Experimental Blackwell kernels

Use `BLACKWELL_TRIAL` only when building. Each value selects one patch on top of the normal P25 series. Leave `K5_COLUMNS=0` during these trials. With both ranks stopped, run `BLACKWELL_TRIAL=projection ./prepare.sh` to rebuild and sync, then start the service as usual. To revert, stop both ranks and repeat preparation with `BLACKWELL_TRIAL=off`. Setting the variable at launch does not change an existing CUDA module.

| Value | CUDA changes |
|---|---|
| `off` (default) | Standard P25 patch series |
| `attention` | Double-buffer sparse index keys, permute 16-byte sectors and use matrix loads |
| `compact` | Same attention pipeline with shared storage for query and key tiles and warp-level position lookup. Tested in isolation as a standalone variant |
| `adaptive` | Use the compact scorer only for complete single-slot prefill tiles ending at 4,096–81,920 tokens. See the [adaptive dispatch results](../benchmarks/p25-adaptive/README.md) |
| `projection` | Stage packed K5 weights and use aligned 16-byte writes for FP8 conversion |
| `experts` | Transpose grouped K3 tensor operations to avoid duplicate work on partially filled route tiles |

See the [two-Spark tests](../benchmarks/p25-blackwell/README.md) for measured trade-offs and parity checks.

Set `PROJECTION_PIPELINE=1` to prepare the second matrix in eligible uncached EXL3 prefill pairs on another CUDA stream. It reuses the existing scratch buffer. The grouped expert kernels skip the final shared-memory barrier automatically. Both changes require a rebuild and sync. See [measurements and limitations](../benchmarks/p25-pipeline/README.md).

For a breakdown of the target forward pass, use `P25_PROFILE=1 TRACE_TARGET=1`. This runs the first two eligible four-client sampled verification passes eagerly. Read the `TARGET_EAGER` lines separately from normal CUDA graph timings. Leave tracing off for throughput comparisons.

The [projection patch](../patches/p25/0007-vectorize-fp8-projections.patch) converts adjacent 5-bit tiles to FP8 with aligned stores. The [expert cache patch](../patches/p25/0008-hint-routed-expert-weight-reuse.patch) adjusts GPU cache hints for W1 and W2 based on how often a tile is read. Both are compiled into the P25 CUDA module. Rebuild and sync it before starting an upgraded deployment.

[The W2 reduction](../patches/p25/0012-specialize-w2-reduction.patch) uses a fixed-order sum for decode batches up to 16 rows. The two-Spark kernel benchmark showed about 38.5% less time in this individual reduction. The [benchmarks and accuracy checks](../benchmarks/p25-fusion/README.md) also cover a fused 5-bit EXL3 projection. Direct FP8 MMA was slower and changed some BF16 outputs, so only the standalone benchmark uses that kernel.

[Expert overlap](../patches/p25/0009-overlap-fp8-expert-reduction.patch) controls when the main GPU stream waits for routed experts during prefill. The default `EXPERT_PIPELINE=0` waits before the shared feed-forward layers. Mode `1` waits after them. Mode `2` also exchanges completed pairs of FP8 blocks early, preserving the original rank partition and 64-element scale boundaries. Mode `3` starts routed GDP experts before the projections and joins between shared W1 and W2 on large prefill batches. See the [measured results](../benchmarks/p25-link/README.md). Mode `2` remains experimental. It shortened the expert wait but added communication overhead.

[Adaptive shared drafting](../patches/p25/0010-adaptive-shared-drafting.patch) is available with `ADAPTIVE_SHARED=1`. After eight compatible speculative rounds below 40% draft acceptance for two clients or 50% for three or four, the scheduler measures four plain rounds. If their time per token is at least 5% lower, it continues for 12 more plain rounds before retrying MTP. A change of active requests resets the window. This switches between the configured shared depth and zero without adding graph shapes. Single-client drafting is unchanged. The `tensorfold:mtp_shared_plain_rounds_total` metric counts the probes and extensions. Set `ADAPTIVE_SHARED=0` to use fixed-depth shared verification.

[Streaming output](../patches/p25/0011-stream-complete-utf8.patch) now buffers up to three trailing bytes when a token ends inside a UTF-8 character. This keeps each JSON event decodable by strict clients. Rebuild the server on upgrade. See the [scheduling measurements](../benchmarks/p25-scheduling/README.md) for both experiments and the stress test.

Launch both ranks from the head with the recipe scripts. Bob’s standalone launcher selects two slots. Keep the existing container names for log access and shutdown. After an upgrade, run `./stop.sh`, then `./prepare.sh` and `./start.sh` from the head. The preparation step rebuilds and synchronizes both ranks, including the engine marker checked at launch. For troubleshooting, `SAMPLED_TOPP_SPEC=0 ./start.sh` restores the previous top-p gate on the next start. Remove any legacy engine and single-graph overrides before upgrading.

See [P25 measurements](../benchmarks/p25/README.md) and [cache sizing](../benchmarks/projection-cache/README.md).

## Experimental lower-latency scheduling

With both ranks stopped, use `PREFILL_LATENCY=1 ./start.sh` to try it for one launch. Use `PREFILL_LATENCY=0 ./start.sh` to restore round-robin scheduling. Leave the variable unset in local.sh when testing overrides.

During concurrent cold prefills the optional policy favors the shortest remaining uncached prompt for three chunks, then gives the next waiting slot a turn in rotating order. It gives active streams up to seven additional decode rounds between expensive chunks. This may reduce mean time to first token (TTFT) at the expense of the last prompt’s wait. It does not reduce the work for a single cold prompt.

In a **CPU scheduler simulation**, four equal 128K prompts took 88 chunks in either policy. Mean completion moved from 86.5 to 58.75 chunks. The simulation excludes GPU timing and decode cost. The option is off in the standard profile. The [live comparison](../benchmarks/kv-sharding/README.md) used the optimized sharded engine with this policy enabled.

## Historical experiments

The [archived P24 recipe](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/7b9ad913c7a17dca5836c1c52b60e81e47fac4dd) retains its build instructions, CUDA experiments and optional patches. Earlier benchmark reports refer to that revision.

## Provenance and validation

- The P25 build pins Alexbob0’s [P25 7d snapshot](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/tree/2636cf95f71efe5b12626c76ec565d8f9774d731/p25). The P24 series is retained in Git history for attribution. The P25 patch independently carries forward sharding, concurrent verification and the optional prefill scheduler.

- The retired [P24 engine](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark) builds on [TensorFold](https://github.com/ashhart/TensorFold) and [David Kinnes’ fork](https://github.com/davidkinnes/TensorFold). The first patch adds concurrent native speculation, slot-local rollback, wider EXL3 verification, sparse attention changes, explicit listener binding and updated resource estimates. It draws on TensorFold [#10647](https://github.com/ashhart/TensorFold/pull/10647) and [#10746](https://github.com/ashhart/TensorFold/pull/10746). The second patch adds the optional scheduler and its tests. The third patch implements Tensor Core sparse index scoring and cutoff correction for the P24 prefill path. Patches 4 and 5 target expert prefill and grouped decode. Patches 6 through 8 add KV sharding, paired selection and short verification graphs. Patch 9 avoids evicting a recent conversation when no idle slot offers a reusable state. Patch 10 lets both GPUs process large prefill chunks with a temporary copy of one layer’s history. The optional single-graph patch is applied last only when explicitly enabled.
- [MiaAI Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) provided the watchdog and the toolchain reference. See [NOTICE](../NOTICE), [upstream notices](../attribution/) and [third-party credits](../THIRD_PARTY_NOTICES.md).
- Run `python3 tools/test.py` for offline profile checks. The CI workflow also applies every P25 patch to a clean tree at the pinned revision. Kernel correctness and server timing require real GPUs.
- Recipe and patches are distributed under [Apache-2.0](../LICENSE), subject to retained third-party notices. Model weights, tokenizer and containers have their own terms and are fetched separately.
