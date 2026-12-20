# GPU clock comparison on two DGX Sparks

**NemoChonk Flash 422B on two GB10s** with the same server, sharded 4M KV allocation and native MTP throughout. Rates show aggregate decode across all active clients, measured on short prompts. Each cell is the median of four runs with 256 generated tokens per client.

| Concurrent clients | 2,200 MHz cap | NVIDIA default | Change |
|---:|---:|---:|---:|
| 1 | 31.33 tok/s | 31.68 tok/s | +1.1% |
| 2 | 52.50 tok/s | 54.26 tok/s | +3.4% |
| 4 | 78.14 tok/s | 78.15 tok/s | +0.02% |

![Clock comparison including cold latency and GPU power](benchmark.png)

**The cap was the better trade-off for sustained decode on this pair.** Combined GPU power averaged 34% less under the cap across the decode runs. The four-client medians differed by only 0.013 tok/s. Individual runs overlap at every client count. Treat the small differences as observations on these prompts. For example, at two clients the fraction of accepted drafts also rose from 58.4% to 61.8% at default clocks.

## Long prompts and per-run data

One 131,025-token prompt with zero KV reuse averaged **61.17 s** to first token under the cap and **59.04 s** at default clocks (2.13 s faster, a 3.5% reduction). All four cold requests and their exact repeats returned the three expected codes. The repeats reused every prompt token.

Each decode cell below gives both individual waves in tok/s in execution order. The long prompt was a separate single-client retrieval test.

| Block | Policy | Cold TTFT | Exact repeat | 1 client | 2 clients | 4 clients |
|---|---|---:|---:|---:|---:|---:|
| A1 | 2,200 MHz cap | 61.029 s | 8 ms | 29.99 / 30.49 | 54.79 / 54.00 | 74.40 / 78.97 |
| B1 | NVIDIA default | 58.791 s | 7 ms | 29.59 / 31.66 | 54.40 / 54.79 | 78.17 / 78.56 |
| B2 | NVIDIA default | 59.289 s | 9 ms | 32.48 / 31.70 | 54.12 / 53.58 | 78.14 / 77.53 |
| A2 | 2,200 MHz cap | 61.314 s | 7 ms | 32.82 / 32.17 | 50.99 / 50.95 | 77.32 / 80.60 |

## GPU telemetry

| Phase | Policy | Head / worker SM clock | Head / worker GPU power | Combined | Peak °C, head / worker |
|---|---|---:|---:|---:|---:|
| Retrieval | 2,200 MHz cap | 2,177 / 2,174 MHz | 49.0 / 53.2 W | 102.2 W | 72 / 71 |
| Retrieval | NVIDIA default | 2,431 / 2,424 MHz | 72.1 / 76.5 W | 148.6 W | 78 / 76 |
| Decode | 2,200 MHz cap | 2,184 / 2,171 MHz | 34.8 / 37.0 W | 71.8 W | 67 / 65 |
| Decode | NVIDIA default | 2,470 / 2,470 MHz | 53.1 / 56.1 W | 109.2 W | 73 / 70 |

Mean combined GPU power during active decode changed by +52.0%. The two ranks sampled independently. The figures exclude CPU, fans, storage and other system power.

## Test setup

- [Recipe revision 66dbb45](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/66dbb458a998040c07c0c75ce836a8bab4d7d088) on two NVIDIA DGX Sparks, one GB10 per rank, driver 580.178.04, dual-rail RoCE v2. The client ran on the head.
- NemoChonk-Flash-422B-A24B-Preview, EXL3 3.0 bpw, TensorFold P25, TP2, native MTP with up to two shared drafts. The original expert schedule, automatic NCCL channel selection and serial FP8 reductions stayed in place. CUDA event profiling stayed off.
- `max-context` with four fixed 1,048,576-token slots, 4,194,304 sharded FP8 KV tokens, 6,144-token prefill chunks and a 1 GiB projection cache on each Spark. Both ranks kept the 117 GiB launch check, 10 GiB reserve and 5 GiB / 2 GiB watchdogs.
- One running server throughout. Block order was **cap → default → default → cap** to put the two clock modes at the same average position in the run. Both GPUs used the same clock policy. Default allows NVIDIA to vary clocks with workload, power and temperature. No manual overclock or change to power limits.

## Reproduce

Use an idle server and run the commands below from the checkout on the head. Use the same settings on **both** hosts for each block. The launcher does not set GPU clocks. On our dedicated hosts, the cap was set with `nvidia-smi -lgc 0,2200` and cleared with `nvidia-smi -rgc`. Clock changes require administrator access and affect all workloads. Record your original policy and restore it afterwards.

Use seeds `932101`, `932102`, `932103`, `932104` in order, one per block. Use fresh seeds on reruns to avoid prior ledger hits. Each block starts with an excluded four-client warmup.

```bash
source ./config.sh
opts=(--base "http://$API_HOST:$PORT" --context 1048576)
seed=932101
python3 tools/bench.py "${opts[@]}" --nucleus --tokens 96 4
python3 tools/check_context.py "${opts[@]}" --probe-128k --seed "$seed"
python3 tools/bench.py "${opts[@]}" --nucleus --tokens 256 1 2 4 4 2 1
```

- **Decode** uses short prompts with thinking enabled, temperature 0.7, top-p 0.95 and min-p 0.005. Each wave starts its clients together. Divide all generated tokens by the time from the first streamed content or reasoning delta to the last completed stream. This matches [bench.py](../../tools/bench.py) and includes the initial tokens in the numerator. The headline is the median of four wave rates per client count and clock policy. Sampling changes the number of accepted drafts. The test does not measure decode after a 131K prefill.
- **Time to first token** is measured separately using [check_context.py](../../tools/check_context.py) with thinking off and greedy decoding. Each fresh ledger has the same structure and length, with different random numbers to prevent cache hits. Cold refers to zero prompt tokens reused on a warm server. The second request repeats the exact ledger. The test checks all three codes in order on both requests. No test filled four 1M slots.
- **Telemetry** comes from `nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits -l 1` on each Spark. The CSV omits warmups and the first second of each phase, plus the second before decode. The retrieval interval includes the short answer and repeat. For the summary, retain samples with GPU utilization ≥80% and pool both blocks of a policy. Report median SM clock per rank and sum the two ranks’ mean GPU power readings. These one-second samples give approximate GPU power only. Measuring system energy would require wall power data.

[Decode waves](waves.csv) · [Retrieval checks](retrieval.csv) · [GPU samples](telemetry.csv) · [All benchmark reports](../README.md)
