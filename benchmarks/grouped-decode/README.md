# Grouped EXL3 decode on two DGX Sparks

The [fifth patch](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/7b9ad913c7a17dca5836c1c52b60e81e47fac4dd/patches/0005-grouped-exl3-decode.patch) changes the 3-bit weight loader used by the grouped W1 and W2 kernels with the recipe’s L2 profile. Each packed 16×16 tile has 24 words. Adjacent lanes use overlapping word pairs. The loader allows the read-only cache to serve these overlaps and handles the last word with an explicit wrap. The trellis decoder, MMA layout, rotation, activation, FP32 reductions and expert routing are unchanged. Both deployments used the same server executable and model checkpoint. The optional single-graph MTP experiment was **off** for both.

## Kernel timings

The [CUDA comparison program](../../tools/verify-grouped-decode.cu) uses synthetic packed weights and half-precision inputs, 1,536 latent dimensions, 7,168 expert dimensions and ten routes per token before sharding. The number of local experts and routes varies. A row is a token processed in one pass. Speculative verification processes several rows per request.

Before timing, the program checks all W1 outputs and all four W2 splits against the baseline byte for byte. It randomizes the order of builds on each iteration and streams 128 MiB before each W1/W2 pair outside the timed interval to reduce carryover. The measurements below average the two GPU medians from 101 CUDA-event timings after six warmups. Combined savings use the sum of the kernel medians. See [all eleven shapes on both GPUs](kernels.csv).

| Rows | Local tiles | Routes | W1 before → after (µs) | W2 before → after (µs) | Combined time saved |
|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 5 | 144.1 → 161.0 | 119.6 → 103.3 | −0.2% |
| 2 | 10 | 10 | 254.2 → 254.1 | 237.5 → 200.4 | 7.5% |
| 5 | 21 | 25 | 498.3 → 458.0 | 463.5 → 389.8 | 11.9% |
| 6 | 27 | 30 | 620.8 → 564.9 | 593.4 → 500.1 | 12.3% |
| 12 | 51 | 60 | 1,140.5 → 1,003.7 | 1,114.8 → 942.5 | 13.7% |
| 12 | 29 | 60 | 668.8 → 599.2 | 639.3 → 539.5 | 13.0% |
| 16 | 63 | 80 | 1,395.9 → 1,220.8 | 1,372.5 → 1,161.0 | 14.0% |

The one-row W1 kernel slowed down. W2 made up nearly all of the difference in that case. Both GPUs produced bit-identical results in all eleven shapes including an empty rank and tiles with up to sixteen routed rows. Two of 155 executable CUDA sections differed, the grouped K3 W1 and W2 kernels. Neither kernel spilled registers.

## End-to-end method

The baseline was measured on the same pair of Sparks earlier in the same test session with the four standard patches. The candidate changes only the CUDA module. Both used TP=2 over dual-rail RoCE, 4 × 524,288-token slots (2,097,152 FP8 KV tokens), two concurrent MTP drafts per stream and 6,144-token prefill chunks. Both kept the 109 GiB launch minimum, 10 GiB startup reserve, 5 GiB sustained memory floor for four seconds and 2 GiB hard floor per Spark.

Twenty short greedy and sampled answers across one to four clients matched the baseline exactly. A 131,025-token retrieval prompt returned all three hidden codes in order, cold and cached. Four concurrent arithmetic prompts and their follow-ups returned the expected answers. These checks cover targeted regressions, not general reasoning quality.

For each concurrency, clients sent independent prompts of about 131,072 tokens. The first wave ran cold. Three repeats used the cached prompts. Each request generated 400 tokens at temperature 1, top-p 1, min-p 0.005 with thinking enabled. The input seeds reproduce the ledgers. The server samples completions independently. A separate short-prompt control used temperature 0.01 with thinking disabled and generated 192 tokens.

Cold TTFT is the mean time to the first nonempty content or reasoning event. Cached TTFT is the median across repeated requests. Aggregate throughput is the median over three repeated waves, counting all completion tokens from the first token of any stream until the last stream ended. The wall time per round divides this interval by the server's decode round counter delta. It includes the tail when some requests have already finished. Sampling and draft acceptance can affect throughput even at similar round times.

## Two-Spark results at 128K per client

| Clients | Mean cold TTFT (s) | Median cached TTFT (s) | Aggregate cached decode (tok/s) | Rate change | Draft acceptance |
|---:|---:|---:|---:|---:|---:|
| 1 | 87.41 → 88.69 | 0.109 → 0.105 | 24.23 → 24.55 | +1.3% | 35.84% → 34.26% |
| 2 | 174.01 → 176.43 | 0.159 → 0.184 | 42.23 → 44.31 | +4.9% | 57.06% → 59.53% |
| 4 | 343.76 → 351.74 | 0.271 → 0.261 | 59.85 → 64.41 | +7.6% | 59.45% → 61.26% |

The largest improvement came with four simultaneous requests. The three cached waves measured 64.06, 64.41 and 64.78 tok/s, compared with 59.85, 63.68 and 59.49 on the baseline. Draft acceptance varied, so the rate change includes both kernel and sampling effects. Cold TTFT increased 1.4–2.3% in the single cold wave per concurrency. All repeated prompts hit the cache in full. The lowest sampled available memory during the new 128K run was 10.64 GiB on the head and 10.87 GiB on the worker. This run verified the allocation and used approximately a quarter of the configured context per client.

## Short control and per-round timing

| Clients | Short aggregate decode (tok/s) | Change | Short ms/round | 128K ms/round |
|---:|---:|---:|---:|---:|
| 1 | 40.64 → 42.34 | +4.2% | 80.44 → 78.19 | 98.66 → 97.59 |
| 2 | 58.90 → 62.50 | +6.1% | 83.73 → 79.49 | 102.32 → 97.84 |
| 4 | 87.16 → 93.84 | +7.7% | 108.57 → 102.30 | 135.85 → 129.31 |

See the [per-stream observations](per-stream.csv), [individual waves](rounds.csv) and [summary](summary.json). In these files, `standard` denotes the original build and `final` denotes the updated build. Wave zero is the initial pass.

## Reproducing the measurements

Build the standard recipe before and after the fifth patch, keeping the two CUDA modules separate. Use the CUDA toolchain in the recipe image on each idle GPU for the synthetic comparison.

```bash
nvcc -arch=sm_121a -O3 -L/usr/local/cuda/lib64/stubs tools/verify-grouped-decode.cu -lcuda -o verify-grouped-decode
REPS=101 ./verify-grouped-decode /path/to/reference/AllOpt.cubin /path/to/updated/AllOpt.cubin
```

For the 128K benchmark, start each build with a fresh prompt cache and no other clients. Run on the head from the configured recipe root.

```bash
source ./config.sh
for n in 1 2 4; do
  python3 tools/bench.py --base "http://$API_HOST:$PORT" --long \
    --seed "$((826000+n*100))" --tokens 400 "$n" "$n" "$n" "$n"
done
```
