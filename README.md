# NemoChonk Flash 422B on two DGX Sparks

Serve **NemoChonk-Flash-422B-A24B-Preview** through an OpenAI-compatible API on two headless NVIDIA GB10 systems. New installations use **Q45 with four fixed 1,048,576-token sessions**. The two GPUs split the FP8 KV cache, giving 4,194,304 tokens in total. Input, reasoning and output share each slot. An idle slot cannot lend space to another session.

Thanks to [@Alexbob0](https://github.com/Alexbob0) for the [Q45 TensorFold engine and benchmark suite](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/releases/tag/v1.0) and the [v1.1 improvements](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/releases/tag/v1.1). His v1.1 release builds on our split Pixtral encoder and sharded serving work. Our eight-session profile adapts his idle cache and adaptive draft depth alongside the pixel cache, paired text snapshots and predictive edit example.

[Install](#install-on-the-head) · [Operate](#operate) · [Upgrades and P25](#upgrades-and-p25) · [Q45 details](q45/README.md) · [Benchmark results](benchmarks/q45-sharded/README.md)

**Experimental vision** · [Setup, request format and limitations](vision/README.md) · [Accuracy and two-Spark benchmarks](benchmarks/q45-vision/README.md)

**Experimental eight-slot profiles** · [384K and 512K setup, tradeoffs and measurements](benchmarks/q45-eight/README.md) · [Eight-stream speculative decoding](benchmarks/q45-eight/wide-mtp.md)

[Expert overlap and reasoning](q45/v09/README.md) · [64K and 128K benchmarks](q45/v09/extended/README.md) · [Parallel Top-K](q45/long/README.md)

[Seeded replay](q45/replay/README.md) · [Coding throughput and sampler tests](q45/code/README.md) · [Captured target verification](q45/verify/README.md)

## New in v0.12.0

**Adaptive dispatch is now the default for the [tuned eight-session 512K profile](#install-on-the-head).** Q45 chooses grouped EXL3 kernels using the number of active sequences and the number of token positions under verification. Two and eight active sequences can reuse packed weights. Four active sequences keep the original kernels, even when their draft tokens fill the same number of rows as an eight-session batch.

### Coding decode on two Sparks

Median aggregate tokens/s on fully cached short prompts, with paired seeds and up to 256 generated tokens per response.

| Concurrent requests | v0.11.0 | Adaptive | Change | Faster runs |
|---:|---:|---:|---:|---:|
| 1 | 37.26 | 36.82 | −1.18% | 2/5 |
| 2 | 52.80 | 53.75 | +1.80% | 4/5 |
| 4 | 83.03 | 83.13 | +0.12% | 5/8 |
| 8 | 116.845 | **119.22** | **+2.03%** | **8/8** |

The eight-request gain held when we reversed the run order. Four-request throughput was essentially flat. One-request throughput dipped despite using the original kernels. All 156 responses matched on output hashes and metadata, and both ranks agreed on 22 observed verification shapes. These measurements cover warm decode. They do not measure cold prefill or full-window speed.

[Benchmark method and accuracy checks](experimental/traffic/ADAPTIVE.md) · [Paired measurements](experimental/traffic/adaptive.csv) · [Dispatch records](experimental/traffic/adaptive.dispatch) · [Upgrade and rollback](#upgrades-and-p25)

## New in v0.11.0

The tuned eight-session profile now uses seeded speculative sampling, entropy-based draft depth, completed prompt checkpoints and queue-aware idle slot selection. The scheduler can keep a shared checkpoint closer to the end of a common prompt without allocating more KV memory.

| T3 Code specialist median TTFT | Previous experiment | v0.11.0 | v0.11.0 repeat |
| --- | ---: | ---: | ---: |
| Fresh audit | 54.45 s | 41.81 s | 33.71 s |
| Same-thread follow-up | 2.65 s | 2.09 s | 3.83 s |

With identical inputs in a separate two-request test, the waiting peer reused 25,600 tokens versus 21,504. All 393 replay responses matched the deterministic control.

One director and seven Pi specialists on two Sparks. Fresh prompt reuse reached 85.58%, with seven streams observed decoding together. Follow-up latency varied. The repeat verified both watchdogs after a temporary launcher stopped the first run’s head watchdog. Prompt alignment and graph settings differed. One specialist misreported a denominator. See [the audit, limitations and replay tests](q45/team/README.md) before extrapolating. The default four-session install is unchanged.

## v0.10.0 shared checkpoints

**Shared prompt checkpoints are on by default for the [tuned eight-session profile](#install-on-the-head).** When several agents start with the same text, Q45 can keep a common checkpoint while the first agent processes its private history. The others can resume from that checkpoint. Both Sparks use existing memory for this. Checkpoints disappear when the server stops.

In a T3 Code audit with one Pi director and seven specialists, the specialists’ median time to first token (TTFT) after a cold restart fell **51.8%**, from **130.2 to 62.8 seconds**. Six of seven specialists reused 35,840 prompt tokens each during the new run.

| First request per specialist | v0.9.0 median TTFT | v0.10.0 median TTFT | Prompt tokens reused, before → after |
| --- | ---: | ---: | ---: |
| Fresh threads | 41.13 s | 38.36 s | 85.58% → 85.58% |
| Resumed threads with long private histories | 130.18 s | 62.80 s | 0% → 56.94% |

One run per configuration and scenario. The seven resumed prompts grew by 0.18% in total between trials. The director started first and is excluded from the table. Fresh threads already reused their shared prefix. We saw no consistent improvement in general decode throughput. Projection placement, CUDA profiling and the new wide draft policy remain off by default.

[T3 Code measurements and limitations](q45/v010/t3/README.md) · [Two-Spark prefill, decode and accuracy tests](q45/v010/README.md)

### Earlier changes in v0.9.0

**Q45 now honors the requested reasoning level.** The chat endpoint maps `reasoning_effort` to the model's native low, high and max settings. Minimal maps to low, medium to high and xhigh to max. Thinking stays off when no setting is requested. Explicit thinking flags take precedence. Keep the level consistent across a conversation to maximize prefix reuse.

**Expert overlap is on by default for the [tuned eight-session profile](#install-on-the-head).** The engine runs routed experts alongside attention and the first reduction during decode. It still routes to ten experts per token. Fresh installs retain four 1M slots. The 384K profile and other untuned configurations keep their prior decode paths.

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

#### v0.9.0 · Expert overlap at 64K and 128K

The eight-session setup delivered **3.6–6.1% faster coding decode** on two DGX Sparks. At each client count and archive length, the slowest overlap batch beat the fastest control batch. All 150 timed coding outputs and 90 exact copies matched across runs.

| Clients | 64K off → on (tok/s) | Change | 128K off → on (tok/s) | Change |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 42.63 → 45.01 | +5.56% | 42.69 → 45.31 | +6.13% |
| 2 | 52.47 → 54.89 | +4.61% | 60.75 → 64.09 | +5.49% |
| 4 | 78.20 → 81.34 | +4.02% | 90.66 → 95.21 | +5.02% |
| 8 | 110.97 → 114.92 | +3.56% | 126.06 → 130.71 | +3.69% |

Median aggregate throughput over five fully cached greedy coding batches per cell, 192 output tokens per client, thinking off. Both runs used the same Q45 binary with the reasoning fix. Prefill changed by less than 1%. Cached time to first token varied by workload. At eight clients and 128K it went from 85.66 to 86.30 ms for code and from 83.82 to 109.53 ms for exact copy.

[Method, memory and TTFT](q45/v09/extended/README.md) · [All batches](q45/v09/extended/waves.csv) · [Reasoning and opt-in experiments](q45/v09/README.md)

#### v0.8.0 · Parallel Top-K for long contexts

The **eight-session 512K profile** now uses parallel Top-K by default. At 65,536 positions and above, eligible decode rows split selection across 16 CUDA blocks. Shorter rows keep the original selector. CUDA score-grid resizing stays off. The four-session 1M and eight-session 384K profiles keep their original selection path.

| Clients | 64K v0.7 → Top-K (tok/s) | Change | 128K v0.7 → Top-K (tok/s) | Change |
|---:|---:|---:|---:|---:|
| 1 | 42.08 → 42.58 | +1.2% | 42.04 → 42.74 | +1.7% |
| 2 | 51.59 → 52.49 | +1.8% | 58.01 → 60.95 | **+5.1%** |
| 4 | 77.50 → 78.37 | +1.1% | 88.86 → 91.56 | +3.0% |
| 8 | 107.72 → 111.79 | **+3.8%** | 124.22 → 124.71 | +0.4% |

Median aggregate decode across five fully cached coding batches per row and length, 192 output tokens per client, greedy sampling and thinking off. Compare builds within a column because the two archive lengths use different follow-up prompts. At eight clients and 128K, the throughput ranges overlap and median cached TTFT rose from 94 to 108 ms. Cold 64K prefill was essentially unchanged. All 240 timed coding and copy responses matched across builds after aligning the warm-up checkpoint.

[Setup and fallback](q45/long/README.md#configuration) · [Measurements, TTFT and method](q45/long/extended/README.md) · [Raw batches](q45/long/extended/waves.csv) · [Top-K and grid comparison](q45/long/ablation/README.md)

#### v0.7.0 · Adaptive decoding and idle histories

**v0.7.0** adds opt-in idle history banks, adaptive speculative decoding and larger prefill chunks. With eight clients, median time to first token (TTFT) on fully cached sampled prompts fell from **292.3 to 20.0 ms**. Aggregate decode rose **8.9% greedy** and **4.9% sampled**.

| Clients | Greedy tok/s, v0.6 → tuned v0.7 | Sampled tok/s, v0.6 → tuned v0.7 | Cached sampled TTFT |
|---:|---:|---:|---:|
| 1 | 50.38 → 51.84 | 42.23 → 45.50 | 4.9 → 4.8 ms |
| 2 | 74.02 → 76.94 | 62.33 → 63.39 | 41.1 → 6.9 ms |
| 4 | 91.06 → 94.26 | 88.08 → 90.83 | 115.8 → 12.1 ms |
| 6 | 112.43 → 117.90 | 107.98 → 113.38 | 200.6 → 15.3 ms |
| 8 | 137.73 → 149.92 | 128.27 → 134.61 | 292.3 → 20.0 ms |

Four batches of short code and prose prompts per width and mode, up to 128 output tokens per client. All 84 greedy outputs matched. Sampled runs used temperature 0.6 and top-p 0.95, with three early stops in the tuned build and one in the baseline. These measurements compare two builds of our recipe on the same pair of Sparks. Small differences can vary between runs.

Cold prefill stayed near 2,400 tokens/s. With four simultaneous 81,920-token prompts, median cold TTFT went from 92.07 to 90.78 s. Exact replays went from 170 to 82 ms. The largest benefit was on concurrent cache hits.

[Enable the tested settings](q45/README.md#eight-slot-tuning) · [Method and results](benchmarks/q45-eight/adaptive.md) · [Measurements and hashes](benchmarks/q45-eight/adaptive.json)

#### How the profiles differ

| Setting | [Alexbob0 v1.1](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/blob/v1.1/recipe/run.sh) | Our tuned v0.7.0 eight-slot profile |
|---|---:|---:|
| Fixed slots × context | 4 × 524,288 | 8 × 524,288 |
| Total FP8 KV positions | 2,097,152 | 4,194,304 |
| Projection cache per Spark | 5 GiB | 2 GiB |
| Prefill chunk | 12,256 | 7,168 |
| Eligible displaced text prefix | 16,384–147,456 | 16,384–24,576 (RAM only) |

Both recipes use the same hybrid EXL3/MXFP4 model layout. Our eight-slot profile makes room for more simultaneous conversations. Our default four-slot profile allocates the same 4M KV across four 1M contexts. [Snapshot setup and privacy](q45/README.md#alexbob0-v11-features-on-eight-slots)

#### v0.6.0 image reuse and disk snapshots

The [v0.6.0 measurements](benchmarks/q45-eight/v11.md) used 6,144-token chunks. A repeated question about a losslessly re-encoded 896 px screenshot reached first content in a median of **10.9 ms** across five re-encodings. With disk snapshots enabled, an 81,918-token text prompt took **452 ms** after a restart and warm-up, down from 35.47 s cold. For disk snapshots, keep 6,144-token chunks and use `Q45_PERSIST=1`. This supports 16,384–86,016-token text prefixes.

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
git clone --branch main https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks.git NemoChonk-Q45-eight
cd NemoChonk-Q45-eight
cp local.sh.example local.sh
${EDITOR:-vi} local.sh
```

For the tuned v0.12.0 configuration, follow the [vision prerequisites](vision/README.md) and add these settings to `local.sh` before preparation. Without this profile a new installation uses four 1M sessions.

```bash
Q45_VISION=1
Q45_SLOTS=8
Q45_CONTEXT=524288
Q45_CACHE_MIB=2048
Q45_IDLE=1
Q45_DYNAMIC=1
Q45_CHUNK=7168
Q45_PERSIST=0
```

Leave `Q45_LONG_MODE`, `Q45_TRIAL`, `Q45_REPLAY`, `Q45_W2` and `Q45_TRAFFIC` unset for parallel Top-K, expert overlap, shared checkpoints (trial 34), deterministic sampling with slot affinity (mode 51) and adaptive dispatch. Set `Q45_REPLAY=0` for the v0.10.0 sampling and checkpoint policy. Set `Q45_TRIAL=2` for the previous overlap-only policy or `Q45_TRIAL=0` to disable both overlap and shared checkpoint retention. Setting `Q45_LONG_MODE=0` with no trial override disables all three. See [eight-slot tuning](q45/README.md#eight-slot-tuning) for disk persistence and cache tradeoffs.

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

**Upgrading Q45 to v0.12.0** requires deploying a new server and planner to both Sparks. For a managed checkout, stop the pair, update the recipe, rerun `./prepare.sh` on the head and then run `./start.sh`. For the tuned eight-session 512K configuration, verify `[long] mode=1`, `[coupled] mode=51` and `[v09] trial=34 experts=10` in both rank logs. Also check for `[Traffic] adaptive widths 2,8 enabled` on both ranks.

To rebuild with the original grouped kernels, leave `Q45_W2` unset and run `Q45_TRAFFIC=0 ./prepare.sh` on the stopped pair before starting it again. The selection happens at build time. A restart alone keeps the existing binary. Remove explicit trial and replay overrides from your shell and `local.sh` to follow the default. A change of engine or mode can invalidate saved snapshots.

Already prepared P25 installations keep P25. The launcher reads `runtime/ENGINE` to avoid mixing binaries. To migrate, clone into a **separate directory** and configure the network with a fresh `local.sh`. Stop the old service before preparing and starting Q45. Retain the previous directory for rollback. Only one pair can serve at a time.

To prepare P25 in a new directory, set `ENGINE=p25` in `local.sh` before preparation. Choose `PROFILE=standard` (512K, 109 GiB minimum), `performance` (sharded 512K, 117 GiB) or `max-context` (sharded 1M, 117 GiB). P25 keeps its original 21 patches, 61 expert swaps and historical `nemochonk-p24-rank0` and `nemochonk-p24-rank1` container names. [P25 build and configuration](docs/engine.md) · [P25 measurements](benchmarks/p25-final/README.md)

If you keep both installations, you can set `Q45_DEPLOYMENT="$HOME/NemoChonk-Q45-sharded"` in the P25 checkout’s `local.sh` with `ENGINE` unset. Use the actual absolute Q45 checkout path and the same network settings and max-context profile in both directories. Start, check and stop then use that deployment’s configuration. Run preparation inside the chosen checkout. Keep the P25 worker’s copy of `local.sh` in sync. To switch back after stopping Q45, run `ENGINE=p25 ./start.sh` and later `ENGINE=p25 ./stop.sh`.

For an existing Q45 installation that uses external manifests, see [upgrading the original launcher](q45/README.md#upgrading-the-original-launcher). For a managed Q45 install, stop the service, update the checkout and rerun preparation after engine changes.

## Credits and license

The hybrid target uses [MiaAI Lab EXL3 3.0 bpw](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw) for 33 expert layers and [TTGAI MXFP4](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300) for layers 5, 12 and 16. The draft comes from [Mistral’s native MTP head](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview). See [Alexbob0’s Q45 sources](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/tree/v1.0/q45), [NOTICE](NOTICE) and [third-party credits](THIRD_PARTY_NOTICES.md).

Recipe and patches are [Apache-2.0](LICENSE). Weights, tokenizer and containers have separate terms and are downloaded by the operator.
