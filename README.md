# NemoChonk Flash 422B on two DGX Sparks

Run **NemoChonk-Flash-422B-A24B-Preview** on two NVIDIA GB10s with four concurrent sessions and an OpenAI-compatible API. Each Spark runs one TensorFold rank. The standard profile provides **512K tokens per session**. Experimental KV sharding doubles that to **1M per session**.

[Benchmarks](#performance-on-two-dgx-sparks) · [Profiles](#choose-a-profile) · [Setup](#before-you-start) · [API and logs](#operate) · [Engine and tuning](docs/engine.md)

## Performance on two DGX Sparks

**Four clients reached 78 tok/s under both clock policies.** Capping both GPUs at 2,200 MHz cut mean combined GPU power by 34% across the decode tests. We used the `max-context` profile with four 1M slots allocated and native MTP throughout.

| Concurrent clients | 2,200 MHz cap | NVIDIA default | Change |
|---:|---:|---:|---:|
| 1 | 31.33 tok/s | 31.68 tok/s | +1.1% |
| 2 | 52.50 tok/s | 54.26 tok/s | +3.4% |
| 4 | 78.14 tok/s | 78.15 tok/s | +0.02% |

These are **aggregate decode rates** for short prompts, measured as the median of four runs with 256 output tokens per client. The two GPUs together averaged 71.8 W capped and 109.2 W at NVIDIA defaults during active decode. Individual runs overlap at every client count.

A separate single-client test with **131,025 uncached tokens** averaged **61.17 s** to first token under the cap and **59.04 s** at default clocks. Exact repeats took 7–9 ms. The longest prompt tested here used about one eighth of one slot.

[Benchmark chart](benchmarks/p25-clocks/benchmark.png) · [Method, power and raw results](benchmarks/p25-clocks/README.md) · [Previous experiments](benchmarks/README.md)

[Adaptive sparse attention](benchmarks/p25-adaptive/README.md) cut isolated score and selection time by 28.5% at 32K. Median time to first token on the full model was 14.90 s versus 14.53 s originally. The adaptive build remains opt-in.

The [Blackwell CUDA trials](benchmarks/p25-blackwell/README.md) tested asynchronous sparse attention, staged K5 projections and grouped W1/W2 independently. The staged projections matched the original 131K prefill time. The other trials added 3–6 seconds. The three changes remain opt-in.

In the [EXL3 pipeline tests](benchmarks/p25-pipeline/README.md), overlapping weight preparation with prefill increased cold latency from 64.24 to 66.05 seconds with profiling off. The pipeline remains opt-in. Skipping a final synchronization in the grouped expert kernels saved 0.3% in isolated tests, with no clear end-to-end decode gain.

The [draft verification tests](benchmarks/p25-draft/README.md) reduced the isolated four-stream verifier from 1.82 to 0.52 ms. Shorter solo chains raised draft acceptance from 36.9% to 45.3%. Four-client throughput reached 77.44–80.16 tok/s across two starts, versus 80.90 originally. Both changes remain opt-in.

The [K5 projection tests](benchmarks/p25-columns/README.md) found faster isolated kernels, but the four-client median changed from 78.49 to 77.68 tok/s under sampling and from 76.48 to 76.95 tok/s with greedy decoding. All 21 greedy replies matched. The original kernels remain the default.

## Choose a profile

All three profiles use 6,144-token prefill chunks and native MTP with up to two drafts per stream during concurrent decoding.

| PROFILE | Tokens per slot | Total KV tokens | Sharded KV | P25 projection cache per Spark | Minimum available per Spark |
|---|---:|---:|:---:|---:|---:|
| `standard` (default) | 524,288 | 2,097,152 | No | 1 GiB | 109 GiB |
| `performance` | 524,288 | 2,097,152 | Yes | 2 GiB | 117 GiB |
| `max-context` | 1,048,576 | 4,194,304 | Yes | 1 GiB | 117 GiB |

Each slot has a fixed budget for input, reasoning and output combined. Idle slots cannot lend tokens to another session. Use `standard` for the simplest setup or `max-context` for long sessions on dedicated headless Sparks. The experimental `performance` profile caches more projection weights. See [measurements](benchmarks/p25-link/README.md) and [cache sizing](docs/engine.md#projection-cache).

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

This recipe pairs [MiaAI Lab’s 3.0 bpw EXL3 checkpoint](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw) with [Mistral’s native MTP head](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) and [Alexbob0’s P25 TensorFold build](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/tree/2636cf95f71efe5b12626c76ec565d8f9774d731/p25). The container names retain the historical P24 label.

Recipe and patches are [Apache-2.0](LICENSE). Weights, tokenizer and containers have separate terms. See [NOTICE](NOTICE), [third-party credits](THIRD_PARTY_NOTICES.md) and [provenance and validation](docs/engine.md#provenance-and-validation).
