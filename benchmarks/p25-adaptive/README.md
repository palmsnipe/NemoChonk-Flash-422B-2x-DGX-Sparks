# Adaptive sparse attention on two DGX Sparks

> Historical benchmark. For these trial commands and patches, use the [archived revision](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/2b83fc87c0334898f555a542dcc67112fa184800/). See the [frozen build](../p25-final/README.md) for current results.

**Keep the original build for this workload.** Selecting the compact scorer at medium lengths saved 28.5% of score and selection time at 32,768 tokens. That operation is only part of prefill. The first token on the server took longer at both lengths we tried.

| Server | Cold 32K | Cold 128K | 1 client | 2 clients | 4 clients |
|---|---:|---:|---:|---:|---:|
| Deployed original | 14.53 s | 61.20 s | 31.20 | 52.37 | 77.92 |
| Adaptive | 14.90 s | 63.53 s | 31.13 | 54.97 | 77.32 |
| Original dispatcher with adaptive CUDA module | 14.65 s | 61.24 s | — | — | — |

[Summary](summary.csv) · [Prompt timings](retrieval.csv) · [Decode waves](waves.csv)

The 32K column shows the median of three distinct 32,749-token prompts. The 128K column shows one 131,025-token prompt per build. Each cold request used zero cached tokens. Each repeat reused the entire prompt and recovered all three codes. The samples are too few to establish a small latency difference.

The last three columns show aggregate decode in tokens per second on short prompts, measured from first streamed token to last completion. Each rate is a median of four waves at temperature 0.7, top-p 0.95 and min-p 0.005 with thinking enabled and 192 generated tokens per client. The dispatch change runs only in prefill. Sampled replies varied under concurrent scheduling, with 10/28 hashes matching. All seven greedy hashes matched with thinking off and 128 tokens per client. Both builds passed the 20 streaming labels and matched all 12 fixed-answer hashes, including the same two misses on `python` and `slice`.

## Why include a control?

Recompiling the unchanged engine also changed machine code for one other prefill kernel, `tf_ml5_p25_w1_mxfp8`. Compared with that clean rebuild, the adaptive module retained all 188 existing kernel bodies and added one entry point. To compare host dispatch with the CUDA module held constant, we also ran the original server executable with the adaptive module. That control repeated the prefill and accuracy tests and skipped decode throughput. At 32K, adaptive dispatch took 0.25 seconds longer than the control and was slower on each of the three prompts. On the single 128K prompt, adaptive dispatch was 2.30 seconds slower than the control.

## Dispatch and accuracy

Both TP2 ranks select the scorer on the host before launching a prefill tile. The extent is the last position plus one, including any cached prefix. Only complete 64-row, single-slot tiles in eager FP8 Tensor Core prefill with top-K 2,048 use the new entry point, and only at 4,096–81,920 tokens inclusive. A 128K request can therefore use both paths as its prefill progresses. Partial tiles, graph replay, decode and long-context histogram selection retain their previous paths. No extra KV allocations are required.

We measured the always-compact variant twice on each GB10, interleaving 51 timing repetitions of the reference and trial on the full-row grid. At 81,920 tokens it saved at least 5.8% in each run. By 92,160 tokens the results were mixed. We chose 81,920 as a conservative upper bound. The first compact tile was logged at 4,096 on rank 0 and 4,160 on rank 1.

| Tile extent | Always compact | Adaptive |
|---:|---:|---:|
| 4,096 | 12.8% | 13.0% |
| 32,768 | 27.8% | 28.5% |
| 65,536 | 17.2% | 17.1% |
| 81,920 | 6.6% | 12.3% |
| 131,072 | −7.7% | 0.0% |
| 1,048,576 | −6.6% | 0.0% |

Positive percentages mean less time for scoring and exact top-K together. Each cell is the median of four paired percentage savings, two per rank, for 64 rows and mode 0. The two columns come from separate experiments. The [calibration sweep](sweep.csv) covered 115 cases per pass. The [adaptive checks](verified.csv) covered 123 per pass, including both sides of the cutoffs, partial rows and signed and zero weights. Scores matched bit for bit and selected indices were identical. The isolated verifier mirrors the host selection rule. Zig tests check its actual boundaries, and rank logs confirm use in live requests.

## Reproduction

The server used the P25 deployment through patch 0021, with native MTP, sharded KV, four slots of 1,048,576 tokens, 4,194,304 KV tokens total, 6,144-token prefill chunks and 1,024 MiB of projection cache per rank. Both nodes required 117 GiB available before startup and kept the 10 GiB reserve, 5 GiB floor for four seconds and 2 GiB hard floor. The server tests used prompts up to 131,025 tokens. Only the isolated GPU tests reached 1M positions.

The [optional build](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/2b83fc87c0334898f555a542dcc67112fa184800/docs/engine.md#experimental-blackwell-kernels) also applies after patch 0022 in the current recipe. Stop both ranks before rebuilding. Use `BLACKWELL_TRIAL=adaptive ./prepare.sh` to build and sync, then `PROFILE=max-context ./start.sh`. Rebuild with `BLACKWELL_TRIAL=off` to revert. The server and CUDA module must be built together.

For isolated checks, keep copies of the original, compact and adaptive modules. In the CUDA development environment on each idle GPU, set the paths below and run twice.

```bash
nvcc -arch=sm_121a -O3 -std=c++20 tools/verify-dsa-score.cu -lcuda -o dsa-score
DSA_SWEEP=1 ./dsa-score "$REF" "$COMPACT"
DSA_SWEEP=1 DSA_COMPACT_LO=4096 DSA_COMPACT_HI=81920 ./dsa-score "$REF" "$ADAPTIVE"
```

For the server tests, use an idle cluster with a cold prompt cache. Set `P25_BENCH` to the pinned upstream `p25/bench` directory.

```bash
source config.sh
args=(--base "http://$API_HOST:$PORT" --context 1048576)
python3 tools/check_nucleus.py "${args[@]}"
python3 tools/compare_p25.py "$P25_BENCH" "${args[@]}" --quality-only
for seed in 49191 49192 49193; do
    python3 tools/check_context.py "${args[@]}" --probe-32k --seed "$seed"
done
python3 tools/check_context.py "${args[@]}" --probe-128k --seed 7723301
python3 tools/bench.py "${args[@]}" --nucleus --sample-seed 41822 --tokens 192 1 2 4 4 2 1 1 2 4 4 2 1
python3 tools/bench.py "${args[@]}" --greedy --tokens 128 1 2 4
```
