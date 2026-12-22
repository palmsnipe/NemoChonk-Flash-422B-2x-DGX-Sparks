# NemoChonk Flash 422B on two DGX Sparks

## Sharded Q45 on two Sparks

Thanks to [@Alexbob0](https://github.com/Alexbob0) for the [v1.0 Q45 TensorFold recipe](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/releases/tag/v1.0), its hybrid weights layout, KV sharding support and benchmark suite. This integration uses his engine with native Mistral MTP, four fixed **1,048,576-token slots** and **4,194,304 total KV tokens**.

| Concurrent clients | P25 4M | Local Q45 1M | Sharded Q45 4M | Gain over P25 |
|---:|---:|---:|---:|---:|
| 1 | 33.40 | 50.93 | **51.75** | +54.9% |
| 2 | 51.00 | 71.92 | **72.76** | +42.7% |
| 4 | 74.71 | 89.04 | **95.25** | +27.5% |

These are aggregate Python decode tokens per second from three local runs per row, using the median with 192 output tokens per client and thinking off. The 131,116-token cold lookup took 56.56 s on sharded Q45, compared with 55.06 s on local Q45 and 65.54 s on P25. The longest concurrent test used 270,382 tokens per slot with a common prefix.

**Q45 is opt-in.** The [Q45 launcher](q45/README.md) requires a separate prepared v1.0 checkout, hybrid weight manifests and native MTP assets on both hosts. It trades idle history banks and disk persistence for fixed capacity. The default `./start.sh` still launches P25.

[Benchmark results and limitations](benchmarks/q45-sharded/README.md) · [Raw measurements](benchmarks/q45-sharded/waves.csv) · [Q45 setup](q45/README.md)

## Original P25 deployment

The instructions below apply to the original `./start.sh` entry point.

Serve **NemoChonk-Flash-422B-A24B-Preview** through an OpenAI-compatible API. Two NVIDIA GB10s run one TensorFold rank each with 3.0 bpw EXL3 weights, FP8 KV and native MTP. All profiles support four concurrent requests.

**Frozen P25 recipe.** The build uses [21 pinned patches](patches/p25/SHA256SUMS) and the original 61 expert swaps. Choose `max-context` for four 1M-token sessions on dedicated headless Sparks. The default `standard` profile provides four 512K slots.

[Profiles](#choose-a-profile) · [Installation](#install-on-the-head) · [Operations](#operate) · [Engine and upgrades](docs/engine.md) · [Benchmarks](benchmarks/README.md)

## P25 performance on two DGX Sparks

The final benchmark used `max-context`, with four slots allocated throughout. Decode rates are **aggregate medians** on short prompts, with 192 generated tokens per client.

| Simultaneous clients | Decode | Waves |
|---:|---:|---:|
| 1 | 31.44 tok/s | 4 |
| 2 | 52.31 tok/s | 4 |
| 4 | 76.75 tok/s | 10 |

A cold 32,753-token prompt took **14.57 s** to first token (median of three). At 131,025 tokens it took **60.81 s** (mean of two). Exact repeats reused the entire prompt in these tests and returned the first token in 5–9 ms. These measurements cover prompts up to 128K in a 1M slot.

The final expert placement and W1 trial improved four-client decode by 2.4% across ten waves and left 128K prefill essentially unchanged. It missed our 5% repeatability threshold. This recipe keeps the original build.

[Final comparison and raw results](benchmarks/p25-final/README.md) · [GPU clock and power comparison](benchmarks/p25-clocks/README.md)

## Choose a profile

All three profiles use 6,144-token prefill chunks and native MTP with up to two drafts per stream during concurrent decoding.

| PROFILE | Tokens per slot | Total KV tokens | Sharded KV | P25 projection cache per Spark | Minimum available per Spark |
|---|---:|---:|:---:|---:|---:|
| `standard` (default) | 524,288 | 2,097,152 | No | 1 GiB | 109 GiB |
| `performance` | 524,288 | 2,097,152 | Yes | 2 GiB | 117 GiB |
| `max-context` | 1,048,576 | 4,194,304 | Yes | 1 GiB | 117 GiB |

Each slot has a fixed budget for input, reasoning and output combined. Idle slots cannot lend tokens to another session. Use `standard` for the simplest setup or `max-context` for long sessions on dedicated headless Sparks. The `performance` profile caches more projection weights. See [measurements](benchmarks/p25-link/README.md) and [cache sizing](docs/engine.md#projection-cache).

All profiles keep the 10 GiB startup reserve and both watchdogs. The watchdog stops the model if available memory falls below 5 GiB for four seconds or below 2 GiB for two consecutive samples. Keep these guards enabled.

## Before you start

- Two headless GB10 Sparks with 128 GB unified memory each, a direct ConnectX-7 link, two active HCAs per host, private IPv4 and RoCE v2. Check each host with `ip -br -4 addr` and `rdma link`.
- Docker with NVIDIA GPU support, a CUDA 13 compatible driver, RDMA devices, Bash, SSH, rsync, Python 3.11+ and standard Linux utilities on both. Git, curl and the Hugging Face CLI (`hf`) on the head. Verify access to the pinned model repositories and the NVIDIA PyTorch container.
- Same absolute home path on both hosts and passwordless SSH from the head over the direct link. Clone only on the head. Use a fresh deployment path with no spaces on either host.
- Allow roughly 210 GiB of free local storage per host for weights, native MTP, image and build files. Stop other GPU workloads yourself. Check available memory against the profile table. The engine also checks its full allocation plus reserve.
- Use only trusted hosts and networks. The API has no authentication. Keep the default `http://127.0.0.1:8888/v1` endpoint unless you explicitly need a private LAN address. Never forward these ports to the internet.

## Install on the head

```bash
git clone https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks.git
cd NemoChonk-Flash-422B-2x-DGX-Sparks
cp local.sh.example local.sh
${EDITOR:-vi} local.sh
```

Set `WORKER`, `HEAD_IP`, both interfaces, both HCA lists and the GID index to match the direct link. Verify each HCA with `cat /sys/class/infiniband/<HCA>/ports/1/gid_attrs/types/<INDEX>`. The example device names vary by cabling. Keep secrets out of `local.sh`, which is copied to the worker. Authenticate with the HF CLI locally if necessary.

For four 1M slots, uncomment `PROFILE=${PROFILE:-max-context}` in `local.sh`. Otherwise leave the default in place. Run the following in a persistent terminal.

```bash
./prepare.sh
./start.sh
```

Preparation builds the image and patched P25 engine, downloads and verifies the weights and native MTP head, then syncs local copies to the worker. Only the head needs a Git checkout. If a transfer fails, inspect the error before rerunning `./prepare.sh`. [Build details and troubleshooting](docs/engine.md#preparation).

## Operate

Run these commands on the head. They use the address in your configuration.

```bash
source ./config.sh
base="http://$API_HOST:$PORT"
curl -fsS "$base/health"
curl -fsS "$base/v1/models"
curl -fsS "$base/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"NemoChonk-Flash-422B-A24B-Preview","messages":[{"role":"user","content":"What is 6 times 7?"}],"max_tokens":128,"enable_thinking":false}'
```

| Task | Command on the head |
|---|---|
| Verify both installations | `./check.sh` |
| Follow head logs | `docker logs -f nemochonk-p24-rank0` |
| Follow worker logs after sourcing the config | `ssh "$WORKER" docker logs -f nemochonk-p24-rank1` |
| Stop both ranks | `./stop.sh` |
| Start with your saved profile | `./start.sh` |
| Start once with four 1M slots, after stopping | `PROFILE=max-context ./start.sh` |

A restart clears the in-memory prompt cache. If a rank stops unexpectedly, check `logs/memguard.log` on each Spark. After editing `local.sh`, source `./config.sh` again and sync with `rsync -a local.sh "$WORKER:$PWD/"`. Use a fresh installation for a different worker. Stop both ranks and rerun preparation after engine upgrades.

## Credits and license

The P25 recipe pairs [MiaAI Lab’s 3.0 bpw EXL3 checkpoint](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw) with [Mistral’s native MTP head](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) and [Alexbob0’s P25 TensorFold build](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/tree/2636cf95f71efe5b12626c76ec565d8f9774d731/p25). The container names retain the historical P24 label.

Recipe and patches are [Apache-2.0](LICENSE). Weights, tokenizer and containers have separate terms. See [NOTICE](NOTICE), [third-party credits](THIRD_PARTY_NOTICES.md) and [provenance and validation](docs/engine.md#provenance-and-validation).
