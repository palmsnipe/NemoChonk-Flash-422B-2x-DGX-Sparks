# Four-layer EXL3 trial on two DGX Sparks

**The main benefit is memory.** Shrinking four routed layers saves 2.399 GiB of weight storage per GPU at runtime. Four-client throughput rose about 4% in this comparison. Short single-client decode and long cold prefill showed no reliable improvement.

The comparison uses the [frozen P25 results](../p25-final/README.md) collected earlier on the same two Sparks and a fresh run of the [pruned build](../../tools/prune/README.md). The frozen runtime checksums match the archived run. These are sequential measurements with the same prompts, seeds and settings. We did not alternate deployments or control for changes in clock speed and temperature. Generated tokens and speculative acceptance can differ.

## Throughput and latency

Aggregate decode in tokens per second, measured from first token to last completion. Each client generated 192 tokens with nucleus sampling. The table excludes the separate greedy checks. [Individual waves](decode.csv)

| Concurrent clients | Waves per build | Frozen median | Pruned median | Change | Frozen mean | Pruned mean |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 31.44 | 30.01 | −4.6% | 30.60 | 30.32 |
| 2 | 4 | 52.31 | 52.37 | +0.1% | 52.65 | 52.63 |
| 4 | 10 | 76.75 | 79.84 | +4.0% | 76.46 | 79.63 |

The first four four-client waves moved from 74.14 to 80.92 tok/s. The six follow-up waves moved from 77.10 to 79.61 tok/s. Four-client results overlap across the two builds. Use the [same commands and seeds](../p25-final/README.md#decode) to reproduce the decode comparison.

| Retrieval test | Frozen TTFT | Pruned TTFT |
|---|---:|---:|
| 32,753 tokens, cold median of three | 14.566 s | 14.471 s |
| 131,025 tokens, cold median of two | 60.814 s | 61.386 s |
| 131,025 tokens, exact repeat | 7–9 ms | 9–10 ms |
| Four concurrent 32,749-token prompts, slowest first token in one wave | 64.602 s | 59.323 s |

All [ledger probes](retrieval.csv) retrieved the three expected codes. Exact repeats reused the full prompt. The concurrent probe reached four active clients. Health reported 1,048,576 tokens per slot and 4,194,304 total with KV sharding. This run did not fill all four 1M slots.

## Quality checks

- The two builds produced identical answers on the 12 fixed cases and 24 integer-list cases. Both scores were 10/12 and 21/24. Both passed 20/20 streamed label checks including greedy and sampled requests. [Case results](quality.csv)
- All seven longer greedy generation hashes differed. These hashes test reproducibility. The small task suite cannot establish general quality equivalence.
- The [kernel checks](kernels.txt) produced identical logs on both GPUs. W1 and both prefill W2 variants matched exactly against zero-padded reference inputs. The worst split-K decode W2 relative L2 difference was 4.47e-7.
- All 2,048 expert pairs passed structural checks. One pair in every shard was decoded again from disk and evaluated on 64 seeded Gaussian inputs, for 128 pairs total. [Expert diagnostics](diagnostics.csv) show maximum pruning-only normalized squared error below 3.2e-13. After quantization, mean normalized squared output error relative to native MXFP4 rose from 0.02230 to 0.02776. The largest increases were in layers 12 and 16. These are synthetic reconstruction errors. Perplexity on natural text remains unmeasured.

## Memory and limits

The original and experimental deployments used four slots, the max-context profile, a 1 GiB projection cache, native MTP and the same guards. Both retained the 117 GiB startup minimum, 10 GiB boot reserve and 5/2 GiB watchdog. The minimum observed Linux MemAvailable in one-second samples rose from 6.25 to 8.91 GiB on the head and 6.55 to 9.20 GiB on the worker. The trial monitor also covered the follow-up and four-client retrieval tests. The frozen monitor covered the initial suite. Neither observed minimum is a guarantee of worst-case headroom.

Keep this build experimental pending a broader quality evaluation. The original checkpoint remains necessary for the other layers, and the overlay consumes additional disk space.
