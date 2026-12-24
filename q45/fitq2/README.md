# Experimental Q45 FITQ2 profile

This profile loads [Mia's 3.5 bpw checkpoint](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw/tree/382e7a98a2a53b4e49c1c2e84782aa638bafaaef) on two GB10 Sparks. It keeps the original Q45 API and serves eight independent 524,288-token slots (4,194,304 total). Each slot includes the prompt, reasoning, and output. The normal EXL3/MXFP4 profile remains the default.

The packer validates the pinned manifest and all 36 shard digests, derives the intermediate widths for all 36 MoE layers, and partitions intact trellis tiles at 128-element rotation boundaries. The runtime decodes fq3p5, fq5 and fq6 directly with block-128 dynamic A8 activation quantization. The vision gateway uses the checkpoint's BF16 Pixtral tower. The MTP weights are verified and kept on disk. The neural MTP head stays unloaded to preserve the reserve and all eight contexts. The server uses verified speculative decoding for both greedy and sampled output. It proposes tokens from matching text in the same request or from an OpenAI-style `prediction`. It can still generate fresh text one token at a time. Overlap, idle banks, the EXL3 projection cache and disk sessions stay off. Live prompt reuse stays enabled. No fallback to the hybrid weights happens inside the FITQ2 build.

Use a separate checkout with the existing Q45 dependencies and the same absolute checkout path on both machines. Allow at least 270 GiB free on the head and 90 GiB on the worker for the model, packed weights and build files, plus space for Docker if needed. Keep the existing 117 GiB available-memory requirement on both nodes, 10 GiB planner reserve, 1,792 MiB per-rank vision allowance and 5/2 GiB watchdogs. These are unified-memory machines.

## CUDA execution

At 48 or more input tokens per expert chunk, routes are grouped by expert. Eight routes can share a decoded weight tile in an INT8 Tensor Core operation. W1 and W2 share the same route map, and results return to the original order before reduction. Smaller expert batches keep DP4A. Dense projections use split-K for widths up to 11,264, with DP4A for the smallest fq6 jobs. The planner includes the extra scratch, recurrent snapshots, sampling rows and a 768 MiB graph allowance.

The verifier runs up to seven proposed tokens for a single request or two per request at eight-way concurrency. Its 24-row cap includes one input per stream. Each slot advances its own sampler and recurrent state only through the verified prefix. The startup line `mtp=false` refers to neural weights. The `tensorfold:mtp_drafted_total` and `tensorfold:mtp_accepted_total` metrics also count these lookup drafts.

## Setup

Copy the fabric and private LAN settings from an existing working Q45 local.sh into this checkout's local.sh. Do not copy Q45_DEPLOYMENT or Q45_ROOT. Set the following values.

```bash
PROFILE=max-context
Q45_FITQ2=1
Q45_VISION=1
Q45_SLOTS=8
Q45_CONTEXT=524288
Q45_CHUNK=4096
Q45_CACHE_MIB=0
Q45_DYNAMIC=0
Q45_IDLE=0
Q45_PERSIST=0
```

Stop the old serving deployment first. Supply the directory containing the expected Q45 v1.0 params.json and Tekken v15 tokenizer. Their hashes are checked before packing. The tokenizer matches the FITQ2 release. Follow the model's Mistral 5 Ecosystem license and do not commit or redistribute the checkpoint with this code.

```bash
FITQ2_BASE=/absolute/path/to/prepared/manifests/native0 bash q45/prepare.sh
./q45.sh start
./q45.sh status
docker logs -f nemo-sharded-q45-rank0
# In another terminal on the head
source q45/profile.sh
ssh "$WORKER" docker logs -f nemo-sharded-q45-rank1
./q45.sh stop
```

## Verification

Run the small CUDA check on both hosts while no server is occupying the GPUs. The tile tests use the packed-byte digests from [TensorFold PR 11425](https://github.com/ashhart/TensorFold/pull/11425). The projection check compares the GPU outputs against a scalar reference for the same quantized activations. The checks do not establish the model card's perplexity or KL results. See [FITQ](https://github.com/Morrowmake/fitq) for the format family.

```bash
bash q45/fitq2/check.sh
# With a ready server, run the same commands on both model variants
source q45/profile.sh
url="http://$API_HOST:$PORT"
python3 q45/bench.py engine/fitq-source "$url" eight-fitq2 --context 524288
python3 q45/bench.py engine/fitq-source "$url" eight-fitq2-long --context 524288
python3 vision/check_api.py "$url" 524288
python3 q45/fitq2/probes.py "$url" --clients 1
python3 q45/fitq2/probes.py "$url" --clients 8
# Optimized profile only, on an idle server
python3 q45/fitq2/spec_check.py "$url"
python3 q45/bench.py engine/fitq-source "$url" eight-long --context 524288
```

The benchmark uses the Q45 v1.0 code and French prose jobs with thinking disabled and a 128-token cap. It warms each group, then uses greedy decoding followed by sampling at temperature 0.6 and top-p 0.95. Aggregate throughput excludes the first token in each stream. The 24 exact-answer probes are local regression checks only.

## Two-Spark evaluation

Tests ran on two GB10s on the same private link. The [per-workload measurements](benchmark.csv) cover three deployments. The CSV labels are `base` for Q45 v0.7.0 (8da8c60, hybrid with neural speculation), `fit` for the first FITQ2 build (68e27c4, target only), and `fast` for the Tensor Core and lookup speculation changes together. These tests measure deployed systems. They do not isolate the effects of the kernels, speculation and quantization.

All 27 groups including warm-ups and retrieval used matching request hashes. Each number is mean aggregate output tokens/s over one code and one French prose run with 128 generated tokens per request. All three builds reached eight simultaneously decoding requests. Peak decoding was sampled every 200 ms, so short responses can finish between polls.

| Clients | FITQ2 greedy | Optimized greedy | Gain | FITQ2 sampled | Optimized sampled | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 12.67 | 16.61 | +31.1% | 12.57 | 14.71 | +17.1% |
| 2 | 19.75 | 26.21 | +32.7% | 19.45 | 23.85 | +22.6% |
| 4 | 34.76 | 42.13 | +21.2% | 34.22 | 37.81 | +10.5% |
| 8 | 45.23 | 57.15 | +26.4% | 45.03 | 53.34 | +18.4% |

The hybrid remains faster. At 1, 2, 4 and 8 clients respectively it achieved 48.35, 75.55, 108.59 and 163.28 tokens/s greedy and 44.86, 58.59, 96.03 and 128.94 tokens/s sampled.

Eight simultaneous retrieval requests contained 2,576 prompt tokens in total. Every build returned eight correct tickets and reused all prompt tokens on immediate repeat. The table shows median time to first token in seconds including queueing.

| Workload | Hybrid | FITQ2 | Optimized FITQ2 |
| --- | ---: | ---: | ---: |
| Eight tickets, cold | 2.082 | 22.184 | 5.570 |
| Eight tickets, cached | 0.020 | 0.352 | 0.284 |
| 4,390-token ticket, cold | — | 63.301 | 12.562 |
| 4,390-token ticket, cached | — | 0.0082 | 0.0053 |

The 4,390-token test crossed the 2,048-token sparse attention threshold and the 4,096-token prefill boundary with a matching input hash and the correct answer. It reused all 4,390 prompt tokens on replay.

### Speculation and correctness

On a separate 64-token verbatim copy test at eight clients, throughput including prefill rose from 23.21 to 45.41 tokens/s greedy and 46.73 to 66.59 sampled. Both builds reused 104 prompt tokens in the greedy wave and 847 in the sampled wave. The optimized engine accepted 256 of 256 proposed tokens per wave. This task favors lookup. For original prose there may be no suitable proposal at all.

All 18 copy outputs at one and eight clients matched the previous build. In the separate rollback check, deliberately wrong proposals triggered rejection in each wave. The answers matched the same optimized build without supplied predictions at both temperatures. The eight-client case exercised different rejection points within one batch.

Both GPUs matched all 768 packed tile hashes. Relative RMS error against the scalar A8 reference was 0.157–0.165%. The routed Tensor Core tests at 490 and 5,120 rows had a relative RMS difference of 0.00000011 from the DP4A path. Both FITQ2 deployments passed the JPEG, WebP and PNG BIRCH tests and the structured record tool call.

The strict short-answer score was 15/24 for both FITQ2 builds and 16/24 for the hybrid at both one and eight clients. All 24 FITQ2 answers stayed identical across builds and concurrency levels. Longer generation is not bit-exact. Output hashes matched the earlier engine for 9 of 30 greedy and 1 of 30 seeded sampled 128-token generations. The benchmark does not grade those outputs. These checks do not establish perplexity or general quality parity.

With eight distinct 2,339-token prompts, median cold TTFT was 30.745 s including queueing. Both replays reused all 18,712 tokens. All eight streams copied their 96-token passages exactly, reaching 67.55 tokens/s greedy and 67.34 sampled. Each wave accepted 453 of 468 proposed tokens. This tests the longer attention path, without filling eight 524,288-token contexts.

The planner required 115.04 GiB per rank including its 10 GiB reserve. The lowest observed available memory during polling was 10.16 GiB on the head and 10.54 GiB on the worker. Sampling can miss short dips.

Keep this profile experimental. For maximum speed, use the hybrid. To switch back, stop both FITQ2 ranks with `./q45.sh stop` in this checkout and run `./q45.sh start` in the original checkout. Both profiles expose the same model ID.
