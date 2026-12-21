# Blackwell kernel trials on two DGX Sparks

> Historical benchmark. For these trial commands and patches, use the [archived revision](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/2b83fc87c0334898f555a542dcc67112fa184800/). See the [frozen build](../p25-final/README.md) for current results.

**Keep the original kernels for the four-slot profile.** We tested three CUDA changes independently. We also screened a smaller version of the attention kernel on both GPUs.

Time to first token (TTFT) used a single 131,025-token prompt. The last three columns show aggregate decode in tokens per second on short prompts, reported as the median of four waves at each concurrency. Rows follow test order. [Summary](summary.csv) · [Individual waves](waves.csv)

| CUDA module | Cold TTFT | Cached TTFT | 1 client | 2 clients | 4 clients |
|---|---:|---:|---:|---:|---:|
| Original, first run | 61.56 s | 10 ms | 29.00 | 52.36 | 78.75 |
| Sparse attention | 67.42 s | 6 ms | 31.62 | 53.45 | 79.13 |
| K5 projection | 61.86 s | 7 ms | 31.83 | 53.57 | 79.46 |
| Grouped W1/W2 | 65.30 s | 9 ms | 31.69 | 53.08 | 80.59 |
| Original, repeat | 61.88 s | 7 ms | 31.18 | 53.03 | 78.86 |

Cold TTFT on the projection build landed between the original runs. The attention build added 5.54–5.86 seconds and the expert build added 3.42–3.74 seconds. All builds reused the entire prompt on the repeat.

Four clients reached 80.59 tok/s with the grouped expert kernel. The first reference run ranged from 72.65 to 81.87 tok/s across its four waves. On a separate greedy four-client test the expert kernel reached 77.09 tok/s between the original runs of 78.49 and 76.52. The new kernel was also slower in the isolated test. That evidence is too weak to make it the default.

All three trials matched all seven greedy reply hashes and all 12 fixed-answer hashes. The score remained 10/12, with misses on `python` and `slice`. Each build passed 20/20 streaming labels and both long-prompt retrieval checks. Sampled outputs varied across concurrent runs. Even the original matched only 10 of 28 seeded reply hashes on repeat. This limits how precisely we can compare decode rates.

We found one build difference outside the target kernels. A clean recompilation with unchanged CUDA sources using the trial build command reproduced the same change in `tf_ml5_p25_w1_mxfp8` as all three trials. Against this clean recompile, each candidate changed only the expected kernel bodies. The clean recompile was inspected offline. The reference runs used the original deployed binary, so small prefill timing differences may include this compiler effect.

## What changed

1. **Sparse attention** adapts the asynchronous key transfers and swizzled matrix loads from [TensorFold PR #10918](https://github.com/ashhart/TensorFold/pull/10918) to the P25 E4M3 indexer. It retains the P25 scales, masks, score order and exact top-K. This tests the indexer portion of upstream commit [5363afe](https://github.com/ashhart/TensorFold/commit/5363afe9a82d41c58fb97ed889dac8336f8673a7). The other upstream kernels target a different execution path. The separate `compact` kernel reuses shared storage after reading the queries and distributes positions across a warp.
2. **Projection** stages each packed K5 weight block once using two buffers in the existing reduction storage. The prefill converter uses 16-byte stores and a permuted shared layout. Neither path changes the checkpoint format.
3. **Experts** puts the 16 weight rows on the long axis of the tensor operation for grouped K3 W1 and W2. Each pass handles at most eight live routes. The store puts the results back in the original order.

## Accuracy and timing

We compared each CUDA module directly to the deployed module on **each** idle GB10. All trials used the same TP2 server executable, EXL3 checkpoint and native MTP head. These checks cover regressions on specific inputs. They do not measure general model quality.

| GPU test per Spark | Parity | Timing against the reference |
|---|---|---|
| [Attention](dsa-score.csv), 69 cases per variant | Exact scores and selected indices through 1,048,576 positions | At 131,072 positions with 64 rows, score plus selection took 12.8% and 13.8% longer |
| Compact attention, kernel only | Same 69 cases | 27.7% and 27.9% less time at 32,768, then 7.6% and 6.2% more at 131,072 |
| [K5 projections](projections.csv), 91 cases | Identical output bytes, stride padding, guards and split counters | Six-row shapes took 2.2% and 5.0% less time in total. At 12 rows there was no saving |
| [Grouped experts](grouped-decode.csv), 11 route layouts | Identical W1 and W2 results, including empty and partially filled tiles | Combined time across the layouts rose 1.3% on both GPUs |

Each pair of percentages is in rank order. For attention, use mode 0 and 64 rows, with build 0 as the reference. Projection rows of zero measure FP8 conversion. For experts, sum the combined times separately for `base` and `new`. These sums give each shape one execution, independent of how often that shape occurs during inference.

## Test conditions

- Two Sparks ran the `max-context` profile. Each of four slots had 1,048,576 tokens, for 4,194,304 total. Preflight required 117 GiB per rank. The 10 GiB reserve, 5 GiB sustained floor for four seconds and 2 GiB hard floor stayed in place. The projection cache was 1,024 MiB per rank, with 6,144-token prefill chunks. The extra one-second memory sampler started late during the attention trial. Both production watchdogs ran from launch.
- The deployed reference used P25 at `2636cf9` with recipe patches through 0021 and the original speculative verifier. We changed only the CUDA module between tests. The optional patches also apply after 0022 in the current recipe. A fresh full build can generate different code.
- Each trial retrieved three codes in one cold 131,025-token prompt and its exact repeat. The cold request reused zero tokens. The repeat reused all 131,025. We did not fill four million tokens with live requests.
- Short prompts used temperature 0.7, top-p 0.95, min-p 0.005, thinking on and 192 generated tokens per client. Each rate covers the first streamed token through the last completion across the wave. The benchmark checks idle state and counts requests to detect unrelated traffic. Equal seeds can yield different sampled replies under concurrent scheduling. The [wave data](waves.csv) include matching reply counts and MTP counters.
- Separate 128-token greedy checks disabled thinking. Compare those hashes and the fixed-answer suite for parity. Single cold measurements and four waves per client count cannot reliably distinguish small speed differences.

## Reproduce

[Select a build](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/2b83fc87c0334898f555a542dcc67112fa184800/docs/engine.md#experimental-blackwell-kernels) and keep a reference and candidate CUDA module for the isolated checks. On each idle Spark, run the CUDA tests in the recipe's CUDA development environment. Set `REF` and `TEST` to the module paths.

```bash
nvcc -arch=sm_121a -O3 -std=c++20 tools/verify-dsa-score.cu -lcuda -o dsa-score
./dsa-score "$REF" "$TEST"
python3 tools/verify_projections.py "$REF" "$TEST"
nvcc -arch=sm_121a -O3 -std=c++20 tools/verify-grouped-decode.cu -lcuda -o grouped-decode
REPS=51 ./grouped-decode "$REF" "$TEST"
```

Run each relevant check against its corresponding candidate. For server tests, start each build separately on both ranks. From the recipe root on the head, set `P25_BENCH` to the pinned upstream `p25/bench` directory.

```bash
source config.sh
args=(--base "http://$API_HOST:$PORT" --context 1048576)
python3 tools/check_nucleus.py "${args[@]}"
python3 tools/compare_p25.py "$P25_BENCH" "${args[@]}" --quality-only
python3 tools/check_context.py "${args[@]}" --probe-128k --seed 9938453
python3 tools/bench.py "${args[@]}" --nucleus --sample-seed 41822 --tokens 192 1 2 4 4 2 1 1 2 4 4 2 1
python3 tools/bench.py "${args[@]}" --greedy --tokens 128 1 2 4
```
