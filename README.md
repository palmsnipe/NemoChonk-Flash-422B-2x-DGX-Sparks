# NemoChonk Flash 422B on two DGX Sparks

Serve **NemoChonk-Flash-422B-A24B-Preview** through an OpenAI-compatible API on two headless NVIDIA GB10 systems. New installations use **Q45 with four fixed 1,048,576-token sessions**. The two GPUs split the FP8 KV cache, giving 4,194,304 tokens in total. Input, reasoning and output share each slot. An idle slot cannot lend space to another session.

Thanks to [@Alexbob0](https://github.com/Alexbob0) for the [Q45 TensorFold engine and benchmark suite](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/releases/tag/v1.0) and the [v1.1 improvements](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/releases/tag/v1.1). His v1.1 release builds on our split Pixtral encoder and sharded serving work. We brought his pixel cache, paired text snapshots and predictive edit example back to our eight-session profile.

[Install](#install-on-the-head) · [Operate](#operate) · [Upgrades and P25](#upgrades-and-p25) · [Q45 details](q45/README.md) · [Benchmark results](benchmarks/q45-sharded/README.md)

**Experimental vision** · [Setup, request format and limitations](vision/README.md) · [Accuracy and two-Spark benchmarks](benchmarks/q45-vision/README.md)

**Experimental eight-slot profiles** · [384K and 512K setup, tradeoffs and measurements](benchmarks/q45-eight/README.md) · [Eight-stream speculative decoding](benchmarks/q45-eight/wide-mtp.md)

## Performance on two DGX Sparks

| Concurrent clients | P25 4M | Local Q45 1M | Sharded Q45 4M | Gain over P25 |
|---:|---:|---:|---:|---:|
| 1 | 33.40 | 50.93 | **51.75** | +54.9% |
| 2 | 51.00 | 71.92 | **72.76** | +42.7% |
| 4 | 74.71 | 89.04 | **95.25** | +27.5% |

Aggregate Python decode tokens per second, median of three batches per row with 192 output tokens per client and thinking off. These are local measurements of three complete configurations. Cold time to first content at 131,116 tokens was **56.56 s** on sharded Q45, 55.06 s on local Q45 and 65.54 s on P25.

The largest simultaneous test used four 270,382-token prompts with a common prefix. Exact repeats reused all 1,081,528 tokens. The 4M figure describes allocated capacity. We have yet to fill all four slots with independent 1M conversations.

[Methods, correctness and other workloads](benchmarks/q45-sharded/README.md) · [135 measured batches](benchmarks/q45-sharded/waves.csv) · [Earlier experiments](benchmarks/README.md)

### Experimental eight-slot Q45 with vision

The [v0.6.0 measurements](benchmarks/q45-eight/v11.md) cover the eight-slot profile on two DGX Sparks. A repeated question about a losslessly re-encoded 896 px screenshot reached first content in a median of **10.9 ms** across five re-encodings. After a restart, an optional disk snapshot restored all 81,918 text tokens in one test, bringing first content from 35.47 s cold to **452 ms** once the model was ready.

Eight clients averaged **137.73 tok/s greedy** and **128.27 tok/s sampled** in the 128-token concurrency sweep. Results varied at lower concurrency. These runs compare our own builds. We have no matched speed comparison against Alexbob0’s four-session configuration.

#### How the profiles differ

| Setting | [Alexbob0 v1.1](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/blob/v1.1/recipe/run.sh) | Our tested eight-slot profile |
|---|---:|---:|
| Fixed slots × context | 4 × 524,288 | 8 × 524,288 |
| Total FP8 KV positions | 2,097,152 | 4,194,304 |
| Projection cache per Spark | 5 GiB | 2 GiB |
| Prefill chunk | 12,256 | 6,144 |
| Eligible text snapshot length | 16,384–147,456 | 16,384–86,016 |

Both recipes use the same hybrid EXL3/MXFP4 model layout. Our eight-slot profile makes room for more simultaneous conversations. Our default four-slot profile allocates the same 4M KV across four 1M contexts. [Snapshot setup and privacy](q45/README.md#alexbob0-v11-features-on-eight-slots)

#### Earlier v0.5.0 benchmarks

With eight clients, the [optimized sampler](benchmarks/q45-eight/sampling.md) reached **130.93 tok/s** across eight warmed code and prose batches, up from 127.52 tok/s (+2.7%). The gain was 1.8% across the seven pairs where all responses reached 192 tokens. Each Spark kept 2 GiB of projection cache. The eight slots hold 524,288 tokens each for 4,194,304 total KV positions.

| Warm eight-client test | [Grouped draft heads](benchmarks/q45-eight/drafts.md) retested | New sampler | Median TTFT before → after |
|---|---:|---:|---:|
| Sampled, 192 tokens | 127.52 tok/s | 130.93 tok/s | 298 → 303 ms |
| Sampled, 128 tokens | 129.69 tok/s | 133.35 tok/s | 305 → 299 ms |
| Greedy, 128 tokens | 144.40 tok/s | 144.96 tok/s | 270 → 273 ms |

Sampling used temperature 0.6 and top-p 0.95 with thinking off. Rates are aggregate means. A second run of the 128-token sampled inputs during the concurrency sweep reached 119.52 tok/s, including one early stop. Run-to-run variation exceeds the measured gain. The separate greedy sweep with partial prompt reuse fell from 139.07 to 132.03 tok/s at eight clients. All 84 greedy sweep responses matched. The four-slot table above uses a different workload.

[Eight-slot configuration](benchmarks/q45-eight/README.md) · [Concurrency sweeps and accuracy checks](benchmarks/q45-eight/sampling.md) · [Measurements](benchmarks/q45-eight/sampling.json)

## Before you start

- Two headless GB10 Sparks with 128 GB unified memory each. Q45 requires **117 GiB available per node at startup**. Stop other large workloads first. The planner includes a 10 GiB reserve. The watchdogs stop the service below 5 GiB for four seconds or below 2 GiB for two samples.
- Direct ConnectX-7 link with two active HCAs per node, private IPv4 and RoCE v2. Check with `ip -br -4 addr` and `rdma link`. Verify the GID type with `cat /sys/class/infiniband/<HCA>/ports/1/gid_attrs/types/<INDEX>`.
- Docker with NVIDIA GPU support, CUDA 13 compatible driver, RDMA devices, Bash, SSH, rsync and Python 3.11+ on both machines. Use identical absolute home paths with no spaces and key-based SSH from head to worker.
- On the head, install Git, patch, curl, the Hugging Face CLI (`hf`) and the **CUDA 13.0.88 compiler**. Set `NVCC` if it lives outside `/usr/local/cuda-13.0/bin/nvcc`. The Docker build supplies Zig 0.17.0. Verify access to the model repositories and NVIDIA PyTorch 26.07 image.
- For a fresh install, allow about 245 GiB of local disk on the head and 215 GiB on the worker. The base EXL3 snapshot uses about 154 GiB per node. The head also caches an 18 GiB Mistral output shard for draft preparation. Existing HF snapshots are reusable.

## Install on the head

Choose a new directory on both machines. Only the head needs a Git checkout.

```bash
git clone --branch experimental/eight-slots https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks.git NemoChonk-Q45-eight
cd NemoChonk-Q45-eight
cp local.sh.example local.sh
${EDITOR:-vi} local.sh
```

For the v0.6.0 eight-session baseline, follow the [vision prerequisites](vision/README.md) and set `Q45_VISION=1`, `Q45_SLOTS=8`, `Q45_CONTEXT=524288`, `Q45_CACHE_MIB=2048` and `Q45_CHUNK=6144` in `local.sh` before preparation. The default remains four 1M sessions. See the [eight-slot experiment](benchmarks/q45-eight/adaptive.md) for the larger chunk size, idle-cache behavior and decode measurements.

Set `WORKER`, `HEAD_IP`, both interfaces, both HCA lists and the GID index to match the direct link. Keep secrets out of `local.sh` because it is copied to the worker. Authenticate with the HF CLI on the head if needed.

The API has no authentication. Keep `API_HOST=127.0.0.1` for local use, or set a private LAN address on the head for trusted clients. Never forward the ports to the internet.

```bash
./prepare.sh
./start.sh
```

Preparation fetches the pinned Q45 sources, builds and checks the engine, verifies weights, packs native draft rows on CPU, generates both rank manifests and syncs the worker. Use a persistent terminal. If interrupted, inspect the error before rerunning preparation. Each rank reads local weights.

## Operate

Run these commands from the recipe directory on the head.

```bash
source ./config.sh
base="http://$API_HOST:$PORT"
curl -fsS "$base/health"
curl -fsS "$base/v1/models"
curl -fsS "$base/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"NemoChonk-Flash-422B-A24B-Preview","messages":[{"role":"user","content":"What is 6 times 7?"}],"max_tokens":128,"enable_thinking":false}'
```

| Task | Command |
|---|---|
| Verify both hosts with the service stopped | `./check.sh` |
| Start both ranks | `./start.sh` |
| Follow Q45 head logs | `docker logs -f nemo-sharded-q45-rank0` |
| Follow Q45 worker logs after sourcing config | `ssh "$WORKER" docker logs -f nemo-sharded-q45-rank1` |
| Stop both ranks | `./stop.sh` |
| Restart | `./stop.sh && ./start.sh` |

Q45 reuses live prefixes and can copy checkpoints between sessions. By default, restarting clears the cache. The eight-slot build supports [optional RAM banks, adaptive drafts and larger chunks](q45/README.md#eight-slot-tuning). Disk persistence is a separate opt-in setting. If a rank stops unexpectedly, check `logs/guard.log` on each host.

## Upgrades and P25

Already prepared P25 installations keep P25. The launcher reads `runtime/ENGINE` to avoid mixing binaries. To migrate, clone into a **separate directory** and configure the network with a fresh `local.sh`. Stop the old service before preparing and starting Q45. Retain the previous directory for rollback. Only one pair can serve at a time.

To prepare P25 in a new directory, set `ENGINE=p25` in `local.sh` before preparation. Choose `PROFILE=standard` (512K, 109 GiB minimum), `performance` (sharded 512K, 117 GiB) or `max-context` (sharded 1M, 117 GiB). P25 keeps its original 21 patches, 61 expert swaps and historical `nemochonk-p24-rank0` and `nemochonk-p24-rank1` container names. [P25 build and configuration](docs/engine.md) · [P25 measurements](benchmarks/p25-final/README.md)

If you keep both installations, you can set `Q45_DEPLOYMENT="$HOME/NemoChonk-Q45-sharded"` in the P25 checkout’s `local.sh` with `ENGINE` unset. Use the actual absolute Q45 checkout path and the same network settings and max-context profile in both directories. Start, check and stop then use that deployment’s configuration. Run preparation inside the chosen checkout. Keep the P25 worker’s copy of `local.sh` in sync. To switch back after stopping Q45, run `ENGINE=p25 ./start.sh` and later `ENGINE=p25 ./stop.sh`.

For an existing Q45 installation that uses external manifests, see [upgrading the original launcher](q45/README.md#upgrading-the-original-launcher). For a managed Q45 install, stop the service, update the checkout and rerun preparation after engine changes.

## Credits and license

The hybrid target uses [MiaAI Lab EXL3 3.0 bpw](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw) for 33 expert layers and [TTGAI MXFP4](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300) for layers 5, 12 and 16. The draft comes from [Mistral’s native MTP head](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview). See [Alexbob0’s Q45 sources](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/tree/v1.0/q45), [NOTICE](NOTICE) and [third-party credits](THIRD_PARTY_NOTICES.md).

Recipe and patches are [Apache-2.0](LICENSE). Weights, tokenizer and containers have separate terms and are downloaded by the operator.
