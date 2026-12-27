# NemoChonk Flash 422B on two DGX Sparks

Serve **NemoChonk-Flash-422B-A24B-Preview** with an OpenAI-compatible API on two headless NVIDIA GB10 systems. Q45 splits the FP8 KV cache between the Sparks. Both configurations below provide 4,194,304 tokens in fixed slots. Input, reasoning and output share a slot. Sessions cannot borrow unused space from each other.

| Configuration | Concurrent sessions | Tokens per session | Vision | Projection cache per Spark |
|---|---:|---:|---|---:|
| Default | 4 | 1,048,576 | Optional | 2 GiB |
| Tuned for parallel agents | 8 | 524,288 | Required | 2 GiB |

[Requirements](#before-you-start) · [Install](#install-on-the-head) · [Operate](#operate) · [Benchmarks](#performance-on-two-dgx-sparks) · [Upgrades and P25](#upgrades-and-p25)

## Experimental v0.13.0 serving branch

The eight-session, 512K profile now reports per-slot delivery gaps and speculative acceptance in `/metrics`. Tool calls preserve protocol markers inside JSON strings and check the exact declared function name. Leave `Q45_SERVING` unset for these defaults. Set `Q45_SERVING=13` in `local.sh` to also try sampled edit-copy. The four-session profile is unchanged. Rebuild and sync both ranks together before switching to this branch.

On two Sparks, sampled edit-copy improved unchanged-prefix throughput from 248.90 to 273.31 tok/s. Full rewrites averaged 261.02 and 262.21 tok/s respectively. We removed the experimental scheduler after it increased first-token latency from 4.70 to 5.40 seconds during concurrent prefill. The existing dynamic drafts and adaptive EXL3 dispatch are unchanged.

[Serving options and benchmark methodology](q45/serving/README.md) · [Original 80 benchmark waves](q45/serving/results.csv)

[Two-Spark pipeline experiments and results](q45/pipeline/README.md) cover solo draft graphs, proposal temperature, decision exchange and layer scratch reuse. These experiments are opt-in and retain all eight slots.

## Before you start

- Two headless GB10 Sparks with 128 GB unified memory each. Q45 requires **117 GiB available per node at startup**. Stop other large workloads first. The planner includes a 10 GiB reserve. The watchdogs stop the service below 5 GiB for four seconds or below 2 GiB for two samples.
- Direct ConnectX-7 link with two active HCAs per node, private IPv4 and RoCE v2. Check with `ip -br -4 addr` and `rdma link`. Verify the GID type with `cat /sys/class/infiniband/<HCA>/ports/1/gid_attrs/types/<INDEX>`.
- Docker with NVIDIA GPU support, CUDA 13 compatible driver, RDMA devices, Bash, SSH, rsync and Python 3.11+ on both machines. Use identical absolute home paths with no spaces and key-based SSH from head to worker.
- On the head, install Git, patch, curl, the Hugging Face CLI (`hf`) and the **CUDA 13.0.88 compiler**. Set `NVCC` if it lives outside `/usr/local/cuda-13.0/bin/nvcc`. The Docker build supplies Zig 0.17.0. Verify access to the model repositories and NVIDIA PyTorch 26.07 image.
- For a fresh install, allow about 245 GiB of local disk on the head and 215 GiB on the worker. The base EXL3 snapshot uses about 154 GiB per node. The head also caches an 18 GiB Mistral output shard for draft preparation. Existing HF snapshots are reusable.

## Install on the head

Choose a new directory on both machines. Only the head needs a Git checkout.

```bash
git clone --branch experimental/v0.13.0-serving https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks.git NemoChonk-Q45-eight
cd NemoChonk-Q45-eight
cp local.sh.example local.sh
${EDITOR:-vi} local.sh
```

Set `WORKER`, `HEAD_IP`, both interfaces, both HCA lists and the GID index to match the direct link. Keep secrets out of `local.sh` because preparation copies it to the worker. Authenticate with the HF CLI on the head if needed.

The API has no authentication. Keep `API_HOST=127.0.0.1` for local use, or choose a private LAN address on the head for trusted clients. Never forward the ports to the internet.

**For four 1M sessions**, leave the tuning block commented. For optional image input, follow the [vision setup](vision/README.md) and set only `Q45_VISION=1`.

**For eight 512K sessions**, follow the [vision setup](vision/README.md) and uncomment this block in `local.sh` before preparation.

```bash
Q45_VISION=1
Q45_SLOTS=8
Q45_CONTEXT=524288
Q45_IDLE=1
Q45_DYNAMIC=1
Q45_CHUNK=7168
```

The tuned profile enables parallel Top-K, expert overlap, shared prompt checkpoints, deterministic sampling and adaptive grouped EXL3 dispatch. Keep the default 2 GiB projection cache and RAM-only idle banks. See [eight-slot tuning](q45/README.md#eight-slot-tuning) for overrides, disk snapshots and tradeoffs.

Run both commands from a persistent terminal on the head.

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

## Performance on two DGX Sparks

The tuned eight-session build selects grouped EXL3 kernels based on active sessions and the number of positions under verification. Two and eight active sessions can reuse packed weights. Four active sessions keep the original kernels.

Median aggregate tokens/s on fully cached short prompts, with paired seeds and up to 256 generated tokens per response.

| Concurrent requests | v0.11.0 | v0.12.0 adaptive | Change | Faster runs |
|---:|---:|---:|---:|---:|
| 1 | 37.26 | 36.82 | −1.18% | 2/5 |
| 2 | 52.80 | 53.75 | +1.80% | 4/5 |
| 4 | 83.03 | 83.13 | +0.12% | 5/8 |
| 8 | 116.845 | **119.22** | **+2.03%** | **8/8** |

The eight-request gain held when we reversed the run order. Four-request throughput was essentially flat. One-request throughput dipped despite using the original kernels. All 156 responses matched on output hashes and metadata, and both ranks agreed on 22 observed verification shapes. These measurements cover warm decode. They do not measure cold prefill or full-window speed.

[Benchmark method and accuracy checks](experimental/traffic/ADAPTIVE.md) · [Paired measurements](experimental/traffic/adaptive.csv) · [Dispatch records](experimental/traffic/adaptive.dispatch) · [Upgrade and rollback](#upgrades-and-p25)

[Earlier benchmarks and agent tests](benchmarks/q45-history.md) · [Four-session performance](benchmarks/q45-sharded/README.md) · [Vision results](benchmarks/q45-vision/README.md) · [Eight-session measurements](benchmarks/q45-eight/README.md) · [Replay and slot assignment](q45/team/README.md)

## Upgrades and P25

**Upgrading Q45 to v0.12.0** requires deploying a new server and planner to both Sparks. For a managed checkout, stop the pair, update the recipe, rerun `./prepare.sh` on the head and then run `./start.sh`. For the tuned eight-session 512K configuration, verify `[long] mode=1`, `[coupled] mode=51` and `[v09] trial=34 experts=10` in both rank logs. Also check for `[Traffic] adaptive widths 2,8 enabled` on both ranks.

To rebuild with the original grouped kernels, leave `Q45_W2` unset and run `Q45_TRAFFIC=0 ./prepare.sh` on the stopped pair before starting it again. The selection happens at build time. A restart alone keeps the existing binary. Remove explicit trial and replay overrides from your shell and `local.sh` to follow the default. A change of engine or mode can invalidate saved snapshots.

Already prepared P25 installations keep P25. The launcher reads `runtime/ENGINE` to avoid mixing binaries. To migrate, clone into a **separate directory** and configure the network with a fresh `local.sh`. Stop the old service before preparing and starting Q45. Retain the previous directory for rollback. Only one pair can serve at a time.

To prepare P25 in a new directory, set `ENGINE=p25` in `local.sh` before preparation. Choose `PROFILE=standard` (512K, 109 GiB minimum), `performance` (sharded 512K, 117 GiB) or `max-context` (sharded 1M, 117 GiB). P25 keeps its original 21 patches, 61 expert swaps and historical `nemochonk-p24-rank0` and `nemochonk-p24-rank1` container names. [P25 build and configuration](docs/engine.md) · [P25 measurements](benchmarks/p25-final/README.md)

If you keep both installations, you can set `Q45_DEPLOYMENT="$HOME/NemoChonk-Q45-sharded"` in the P25 checkout’s `local.sh` with `ENGINE` unset. Use the actual absolute Q45 checkout path and the same network settings and max-context profile in both directories. Start, check and stop then use that deployment’s configuration. Run preparation inside the chosen checkout. Keep the P25 worker’s copy of `local.sh` in sync. To switch back after stopping Q45, run `ENGINE=p25 ./start.sh` and later `ENGINE=p25 ./stop.sh`.

For an existing Q45 installation that uses external manifests, see [upgrading the original launcher](q45/README.md#upgrading-the-original-launcher). For a managed Q45 install, stop the service, update the checkout and rerun preparation after engine changes.

## Credits and license

Thanks to [@Alexbob0](https://github.com/Alexbob0) for the [Q45 TensorFold engine and benchmark suite](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/releases/tag/v1.0) and the [v1.1 improvements](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/releases/tag/v1.1). His v1.1 release builds on our split Pixtral encoder and sharded serving work. Our eight-session profile adapts his idle cache and adaptive draft depth alongside the pixel cache, paired text snapshots and predictive edit example.

The hybrid target uses [MiaAI Lab EXL3 3.0 bpw](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw) for 33 expert layers and [TTGAI MXFP4](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300) for layers 5, 12 and 16. The draft comes from [Mistral’s native MTP head](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview). See [Alexbob0’s Q45 sources](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/tree/v1.0/q45), [NOTICE](NOTICE) and [third-party credits](THIRD_PARTY_NOTICES.md).

Recipe and patches are [Apache-2.0](LICENSE). Weights, tokenizer and containers have separate terms and are downloaded by the operator.
