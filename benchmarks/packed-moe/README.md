# Packed expert prefill on two DGX Sparks

The [fourth recipe patch](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/7b9ad913c7a17dca5836c1c52b60e81e47fac4dd/patches/0004-packed-moe-prefill.patch) changes the two packed expert projections used during prefill. The baseline includes [Tensor Core sparse attention scoring](../tensor-core-dsa/README.md). Both runs used the same EXL3 3.0 bpw model, four slots of 524,288 tokens each, 2,097,152 FP8 KV tokens in total, TP=2, native MTP with two shared drafts, 6,144-token chunks, round-robin scheduling and no projection cache. Both used a 10 GiB startup reserve, a 5 GiB guard sustained for four seconds and a 2 GiB hard floor per Spark.

## Kernel measurements

Each block reduces rows of 128 floats. A stride of 128 mapped the same column of every row to the same shared-memory banks. Eight extra floats per row spread the stores across banks and keep vector loads aligned. The extra 256 bytes per block come from on-chip shared memory. W1 also unrolls its 96 inner steps in groups of three. W2 keeps groups of four. The ordered small-batch W2 path, decode kernels and KV allocation are unchanged.

The synthetic test used packed FP16 activations, fixed pseudorandom trellis words, 1,536 latent dimensions and 7,168 hidden dimensions. The test alternated the two builds in randomized order, warmed each five times and measured 41 launches per kernel with CUDA events on each Spark. The table averages the two GPU medians. The last column uses the sum of the two median kernel times. See the [individual GPU results](kernels.csv).

| Allocation of routes to experts | Routes | W1 before → after (ms) | W2 before → after (ms) | Combined time saved |
|---|---:|---:|---:|---:|
| 80 experts, 84–163 routes each | 9,583 | 3.774 → 3.706 | 6.322 → 4.857 | 15.2% |
| Every tile height from 1 through 128 | 8,256 | 4.160 → 4.113 | 6.166 → 5.210 | 9.7% |
| 8 heavily used experts out of 80 | 10,367 | 4.423 → 4.378 | 6.089 → 4.544 | 15.1% |

On both GPUs all W1 outputs and individual W2 route contributions matched the baseline bit for bit. Grouping up to ten routes per destination exercises the FP32 atomic reduction, which can sum in different orders. The largest absolute difference in that test was 2.98 × 10⁻⁷. Comparing the compiled modules found changes only in `tf_ml5_p9_w1` and `tf_ml5_p9_w2` out of 155 executable sections.

## End-to-end checks

Two synthetic retrieval prompts returned the same shipping codes in the requested order. The first token arrived in 42.58 s for 66,058 tokens and 69.78 s for 105,658 tokens, down from 47.35 s and 77.28 s respectively. These are single observations on fixed inputs.

The concurrency test used independent numeric ledgers, one cold wave at each concurrency and three immediate repeats. Each request generated 400 tokens. Cold time to first token (TTFT) is the mean across requests in the cold wave, measured to the first nonempty content or reasoning event. Prefill throughput divides uncached tokens by the server's prefill busy time. Cached TTFT is the median over repeated requests. Cached decode is the median aggregate generation rate over repeated waves, measured from the first token to the last stream ending. The comparison uses an earlier run on the same machines with identical input seeds. Sampled text, speculative acceptance, power limits and timing can vary.

| Streams | Cold TTFT (s) | TTFT reduction | Prefill (tok/s) | Cold elapsed (s) | Cached TTFT (ms) | Cached decode (tok/s total) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 92.61 → 87.52 | 5.5% | 1,417 → 1,499 | 108.47 → 103.81 | 108 → 115 | 24.40 → 25.52 |
| 2 | 184.33 → 174.39 | 5.4% | 1,416 → 1,496 | 203.88 → 194.24 | 163 → 158 | 41.27 → 41.25 |
| 4 | 363.09 → 345.75 | 4.8% | 1,426 → 1,497 | 393.39 → 377.14 | 278 → 276 | 60.34 → 60.13 |

All four requests ran concurrently. The server reported zero prompt reuse on the cold waves and 100% on each repeat. Available memory sampled at one-second intervals reached a minimum of 10.72 GiB on the head and 10.99 GiB on the worker during the optimized 128K series. Neither rank restarted or reported a CUDA error. The test covered four 128K prompts. It did not fill four 512K contexts.

[Per-stream measurements](per-stream.csv) · [Summary](summary.json). The files label the previous Tensor Core build `standard` and the fourth-patch build `final`.

## Reproduction

Use the first three recipe patches for the baseline and all four for the optimized build. Start each build with a fresh prompt cache. Run the following from the recipe root on an idle server, replacing the base URL with the server's LAN URL if needed. This workload can evict earlier prompt histories.

```bash
for n in 1 2 4; do
  python3 tools/bench.py --base http://127.0.0.1:8888 --long \
    --seed "$((826000 + 100 * n))" --tokens 400 "$n" "$n" "$n" "$n"
done
```

The recording client used the same workload and additionally recorded inter-event gaps.
