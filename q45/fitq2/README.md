# Experimental Q45 FITQ2 profile

This profile loads [Mia's 3.5 bpw checkpoint](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw/tree/382e7a98a2a53b4e49c1c2e84782aa638bafaaef) on two GB10 Sparks. It keeps the original Q45 API and serves eight independent 524,288-token slots (4,194,304 total). Each slot includes the prompt, reasoning, and output. The normal EXL3/MXFP4 profile remains the default.

The packer validates the pinned manifest and all 36 shard digests, derives the intermediate widths for all 36 MoE layers, and partitions intact trellis tiles at 128-element rotation boundaries. The runtime decodes fq3p5, fq5 and fq6 directly with block-128 dynamic A8 activation quantization. The vision gateway uses the checkpoint's BF16 Pixtral tower. The MTP weights are verified and kept on disk. This engine runs target-only with no draft graphs, overlap, idle banks, EXL3 projection cache or disk sessions. Live prompt reuse stays enabled. No fallback to the hybrid weights happens inside the FITQ2 build.

Use a separate checkout with the existing Q45 dependencies and the same absolute checkout path on both machines. Allow at least 270 GiB free on the head and 90 GiB on the worker for the model, packed weights and build files, plus space for Docker if needed. Keep the existing 117 GiB available-memory requirement on both nodes, 10 GiB planner reserve, 1,792 MiB per-rank vision allowance and 5/2 GiB watchdogs. These are unified-memory machines.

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
```

The benchmark uses the Q45 v1.0 code and French prose jobs with thinking disabled and a 128-token cap. It warms each group, then uses greedy decoding followed by sampling at temperature 0.6 and top-p 0.95. Aggregate throughput excludes the first token in each stream. The 24 exact-answer probes are local regression checks only.

## Two-Spark evaluation

Tests ran on two GB10s on the same private link. The baseline was Q45 v0.7.0 (8da8c60) with the eight-session hybrid profile and speculative decoding. FITQ2 used the settings above. The timings compare deployed systems. They cannot isolate the effect of quantization alone. The FITQ2 path uses a direct CUDA integer dot product with A8 activations and reads the packed expert weights separately for each route. It does not have the grouped prefill kernels or speculative decode of the baseline.

Each number is the mean aggregate output tokens/s across one code run and one French prose run, with 128 generated tokens per request. All 27 groups including warm-ups and retrieval used matching request hashes. Both systems reached eight simultaneously decoding requests. See the [per-workload measurements](benchmark.csv). In the CSV, base is the original Q45 and fit is this branch. Peak decoding is sampled every 200 ms, so a two-token response can finish between polls.

| Clients | Q45 greedy | FITQ2 greedy | Q45 sampled | FITQ2 sampled |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 48.35 | 12.67 | 44.86 | 12.57 |
| 2 | 75.55 | 19.75 | 58.59 | 19.45 |
| 4 | 108.59 | 34.76 | 96.03 | 34.22 |
| 8 | 163.28 | 45.23 | 128.94 | 45.03 |

Eight simultaneous retrieval requests contained 2,576 prompt tokens in total. Both profiles returned eight correct tickets and reused all prompt tokens on the immediate repeat. Median TTFT, including queueing, went from 2.082 s cold and 0.020 s cached on Q45 to 22.184 s cold and 0.352 s cached on FITQ2. Both passed the BIRCH image test in JPEG, WebP and PNG and the structured record tool call.

All 768 synthetic trellis tiles matched the reference hashes on each Spark. Relative RMS error against the scalar A8 reference was 0.157–0.165%. The 24 exact-answer prompts gave 15/24 for FITQ2 and 16/24 for the hybrid at both one and eight clients. Each FITQ2 answer was identical at both concurrency levels. This set uses strict integer formatting with thinking off. It is too small to establish a general quality difference.

The FITQ2-only 4,390-token retrieval test crossed both the 2,048-token sparse attention threshold and the 4,096-token chunk boundary. It returned the expected ticket in both runs. The first token arrived after 63.30 s cold and 0.0082 s with all 4,390 tokens cached. The tests verified the configured slot capacity and exercised eight clients. They did not fill eight 524,288-token contexts.

Keep this profile experimental. Use the hybrid for interactive workloads. To switch back, stop both FITQ2 ranks with `./q45.sh stop` in this checkout and run `./q45.sh start` in the original checkout. Both profiles expose the same model ID.
