# Exact top-K and fused FP8 sparse scoring on two DGX Sparks

We tested the production CUDA module at `5d2c30c`, [exact selection](../../patches/p25/0013-exact-radix-topk.patch) alone, [fused scoring](../../patches/p25/0014-fuse-sparse-scoring.patch) on top and [first-pass fusion](../../patches/p25/0015-fuse-long-context-radix-histogram.patch) for long prompts. Both GPUs ran each kernel test independently. The server tests ran the two GPUs together in TP2.

## Changes

- **Selector** (`fdc82dc`). The previous 11/11/10-bit radix selection was already exact. The 12/12/8-bit version stores the count in the low 24 bits of each second-pass histogram entry. An unsigned atomic also accumulates the low byte of each key in the high byte. At most 1,048,576 keys contribute, so the count cannot carry into that byte. If exactly one key lands in the winning bucket, the byte supplies the exact suffix. Otherwise a third pass resolves the threshold. Strict winners retain chronological order and ties favor recent positions.
- **Scorer** (`a2fc297`). Each block reuses a tile of 64 FP8 keys for 16 queries instead of eight. Each shuffle stage halves the outputs a lane owns, reducing 24 XOR shuffles to seven while preserving the FP32 addition tree. The same lanes scale and store the final causal scores. This path runs on single-slot Tensor Core prefill. Scalar decode scoring is unchanged. Selection remains a separate kernel.
- **First histogram** (`148de23`). The scorer can also accumulate the high 12 bits of each score key. This saves one scan in the selector. The server takes this path only on full 64-row tiles in eager single-slot FP8 prefill from 262,144 positions onward. The first experiment at 32K was slower, and the two ranks disagreed at 128K. The histogram needs 1 MiB. It reuses the query projection input on the same CUDA stream after the GEMM and checks the available scratch size. Smaller batches fall back to the ordinary selector. Rebuild the **server and CUDA module together** because the updated server resolves two new symbols.
- **Footprint**. The selector uses 16,528 bytes of shared memory per block and the scorer uses 30,240. Neither spills registers. The original entry points remain available and there is no additional persistent GPU allocation. Of 186 CUDA code sections, only `tf_ml5_dsa_topk_select` changed in the first step and only `tf_ml5_dsa_index_score_tc_fp8` in the second.

## Kernel measurements

Times are microseconds for 64 causal query rows ending at the indicated length, averaged over the two GPUs' medians. The inputs are synthetic, with positive head weights and finite random FP8 keys. Each GPU interleaved builds in randomized order over 21 trials. CUDA events time each stage and the entire pair, so the medians need not add up.

| Length | Original pair | Selector only | + fused scorer | Final dispatch | Pair time saved vs original |
|---:|---:|---:|---:|---:|---:|
| 32K | 204.9 | 200.9 | 183.4 | 189.6 | 7.5% |
| 128K | 931.6 | 871.8 | 787.2 | 792.7 | 14.9% |
| 256K | 2,616.1 | 2,433.6 | 1,880.2 | 1,701.2 | 35.0% |
| 512K | 5,325.9 | 4,941.1 | 3,813.1 | 3,364.5 | 36.8% |
| 1M | 10,723.5 | 10,092.0 | 7,822.6 | 6,849.0 | 36.1% |

At 128K the selector alone went from 426.8 to 366.4 µs. The subsequent scorer change cut scoring from 505.2 to 436.6 µs. At 1M the first histogram saved a further 12.4% of pair time, including the buffer clear. [Per-rank times](kernels.csv) include smaller batches. Short tiles can be slower. At eight rows the new tile can leave half its warps underused. A 32-row prototype improved 1M scoring further but regressed at shorter lengths.

## Accuracy and reproduction

On each GPU, [selector tests](../../tools/verify-dsa-topk.cu) compared 50 batches of 64 rows, including constant scores, near ties and raw float bit patterns. The [scoring tests](../../tools/verify-dsa-score.cu) compared 69 batches, including partial tiles, all-zero weights, mixed-sign weights, the 2,048-key cutoff and a nonzero row offset. All candidate score bits and ordered indices matched the reference. The CPU checked the final active row of each scoring case against an independent threshold selection. No guard or causal-boundary check failed.

Raw results for [selector rank 0](select-routed-0.csv), [rank 1](select-routed-1.csv), [score and selection rank 0](pair-routed-0.csv) and [rank 1](pair-routed-1.csv) use build IDs 0 for the reference, 1 for selection alone, 2 for both and 3 for the final dispatch. The large prefill table uses mode 0. Primarily diagnostic shapes use three trials.

Save the CUDA modules built with the recipe flags through patches 0012, 0013, 0014 and 0015 respectively as `ref.cubin`, `exact.cubin`, `both.cubin` and `routed.cubin`. On each idle Spark, run in the recipe's CUDA build environment from the recipe root.

```bash
nvcc -std=c++20 -O3 -arch=sm_121a tools/verify-dsa-topk.cu -lcuda -o verify-topk
nvcc -std=c++20 -O3 -arch=sm_121a tools/verify-dsa-score.cu -lcuda -o verify-score
./verify-topk ref.cubin exact.cubin both.cubin routed.cubin
./verify-score ref.cubin exact.cubin both.cubin routed.cubin
```

## Live two-Spark comparison

The reference is the [previous W2 run](../p25-fusion/README.md) with the same saved CUDA module. We restarted the cluster once with selection alone and again with the final scorer and histogram dispatch. We isolated the intermediate scorer in the GPU tests only. The server used the max-context profile, four fixed 1,048,576-token slots, 4,194,304 total sharded FP8 KV tokens, 6,144-token chunks, a 1 GiB projection cache per rank and two shared drafts. Profiling was off. Both launches kept the 117 GiB startup check, 10 GiB reserve, 5 GiB sustained and 2 GiB hard watchdogs. The available-memory minima during the final standard suite were 6.23 and 6.49 GiB.

| [Model metric](model.csv) | Previous W2 | Exact selector | Final |
|---|---:|---:|---:|
| Cold TTFT, 131,025 tokens | 62.567 s | 61.613 s | 61.133 s |
| Same prompt fully reused | 9 ms | 9 ms | 6 ms |
| Mean cold TTFT, four clients | 16.396 s | 18.308 s | 17.402 s |
| Aggregate decode, one client | 32.22 | 32.56 | 30.20 |
| Aggregate decode, two clients | 54.10 | 52.15 | 52.70 |
| Aggregate decode, four clients | 79.44 | 76.98 | 73.35 |

All three runs passed 20/20 isolated outputs and the retrieval probes. All scored 10/12 on the fixed tasks, missing `python` and `slice`. A single cold prompt per build gives a directional result only. The final 128K prompt reached the first token 2.3% sooner, while the four-client cold wave took 6.1% longer on average.

[Decode rates](decode.csv) are median aggregate tokens per second from the first streamed token to the last completion across three sampled 192-token waves per concurrency. The longest prompt plus reply was 219 tokens, below the 2,048-token sparse selection cutoff. The final medians were lower at every concurrency. Draft acceptance also fell from 41.8%, 63.1% and 60.5% to 38.2%, 58.2% and 58.6%. These short samples do not establish a causal change in decode performance.

Use the [scheduling procedure](../p25-scheduling/README.md#validation-and-reproduction) with `EXPERT_PIPELINE=0 ADAPTIVE_SHARED=0 P25_PROFILE=0`, batch verification and grouped KV enabled. Skip the optional stress test. Use seed 82735 for the 128K probe.

### Crossing the 256K threshold

The final server retrieved all three codes from a 276,555-token prompt in **143.134 s** to first token. It reused all 276,555 tokens in **9 ms** on exact repeat, again returning all codes. Available memory bottomed at 6.24 GiB on rank 0 and 6.55 GiB on rank 1 during this probe. No previous-build comparison was run at this size. 1M is the tested kernel length and configured slot capacity. The largest end-to-end prompt was approximately 270K.

```bash
python3 tools/check_context.py --base http://spark1.local:8888 --context 1048576 --probe-270k --seed 82737
```

A follow-up edit changed the end of the user message. The prompt grew to 276,587 tokens. The scheduler found a common prefix of 276,551 but restored only 61,440 tokens, recomputing 215,147. P25 requires a valid recurrent checkpoint alongside the cached KV. This run had 11 extra states per slot, ten fixed grid points at 6,144-token intervals and one reserved for the thinking suffix. The edit occurred before the suffix checkpoint. This is a prompt edit, distinct from appending a new message to an intact conversation.

The edited prompt took 116.269 s to first token and then streamed 192 tokens at 33.854 tok/s, measured from the first streamed token through completion. This single-client sample used temperature 0.7, top-p 0.95 and min-p 0.005. It is a diagnostic of checkpoint reuse, with no prior-build baseline.
