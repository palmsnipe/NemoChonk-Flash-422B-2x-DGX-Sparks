# EXL3 FP8 fusion and W2 reduction

> Historical benchmark. For these trial commands and patches, use the [archived revision](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/2b83fc87c0334898f555a542dcc67112fa184800/). See the [frozen build](../p25-final/README.md) for current results.

We tested two independent changes on both GB10s against the CUDA module from `7349377`. The regular build includes only the faster, bit-exact W2 reduction. The direct K5 MMA kernel is a standalone experiment. It has no server dispatch path.

## W2 reduction

[Patch 0012](../../patches/p25/0012-specialize-w2-reduction.patch) specializes the final reduction for 1–16 rows, ten routes, four splits and 1,536 outputs. The kernel skips absent routes, unrolls the loops and retains the FP32 addition order before the BF16 store. Larger batches use the generic path. The first prototype was slower on sparsely routed 24- and 32-row inputs. None of the 185 other GPU code sections changed.

[The verifier](../../tools/verify-w2.cu) compared both modules to an independent CPU sum. All 58 shapes on each GPU matched byte for byte, including padded guards, absent routes filled with NaNs, odd widths and fallback shapes. All 45 specialized cases were faster on each GPU. Summing their median times gives a 38.5% reduction on spark1 and 38.6% on spark2. Timings are microseconds per reduction, measured in alternating CUDA graphs of 100 calls with 21 samples per graph. They exclude the upstream W2 matrix multiply.

| Rows, five local routes | [spark1](w2only-w20.csv) before → after | [spark2](w2only-w21.csv) before → after |
|---:|---:|---:|
| 1 | 2.824 → 1.580 | 2.831 → 1.596 |
| 6 | 2.831 → 1.620 | 2.870 → 1.621 |
| 12 | 3.035 → 1.948 | 3.054 → 1.929 |

At four clients with two drafts each the verifier can process 12 rows. Savings of about a microsecond per layer are small compared with the total target forward pass.

## Fused EXL3 projections

[The optional kernel](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/2b83fc87c0334898f555a542dcc67112fa184800/patches/optional/fused-k5-mma.patch) reads compressed 5-bit weights, decodes them in registers and feeds E4M3 Tensor Core operations directly. It computes BF16 projection outputs in the rotated basis. The current path converts the weight tile once and reuses it. The fused implementation repeats that work for each 64-row block. The repeated decoding is a likely explanation for the slowdown as the prompt grows.

[The verifier](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/2b83fc87c0334898f555a542dcc67112fa184800/tools/verify-fused.cu) compares uncached conversion plus cuBLASLt against the fused projection using identical synthetic inputs, output stride and BF16 layout. The input rotation and output transform are outside both timings. Each entry below sums the medians of nine alternating CUDA-event measurements over ten production matrix shapes, one invocation of each. The separate 128-column offset case checks tails and padding. These are kernel measurements, not prompt times.

| Rows | [spark1](eval-fused0.csv) reference → fused, ms | [spark2](eval-fused1.csv) reference → fused, ms |
|---:|---:|---:|
| 256 | 3.15 → 4.92 | 3.20 → 5.14 |
| 2,048 | 8.51 → 40.67 | 8.36 → 41.37 |
| 6,144 | 19.68 → 125.69 | 19.88 → 126.49 |

On each Spark, 84,851 of 405,504,000 BF16 values differed across 33 cases. Maximum relative RMS error was 0.0000719 and minimum cosine similarity was 0.9999999974. All outputs were finite and the guards and padding were intact. The fused path lost on every production shape on both devices and did not meet bitwise parity, so we excluded it from serving and did not run a model-level trial with it.

## Reproduce kernel measurements

Use an idle device and the same CUDA 13 build environment as the recipe. Save the reference from commit `7349377` as `reference.cubin`. Build the normal recipe with patch 0012 as `w2.cubin`. For the fusion experiment, apply the optional patch to a **disposable copy** of the patched P25 source, then recompile the same CUDA module as `experimental.cubin`. The experimental module includes both kernels. Each verifier invokes only the change it measures.

```bash
nvcc -std=c++20 -arch=sm_121a -O3 tools/verify-w2.cu -lcuda -o verify-w2
nvcc -std=c++20 -arch=sm_121a -O3 tools/verify-fused.cu -lcuda -lcublasLt -o verify-fused
./verify-w2 reference.cubin w2.cubin
./verify-fused reference.cubin experimental.cubin
```

## Full model with W2 enabled

Both Sparks ran the same model with four fixed 1,048,576-token slots and 4,194,304 sharded FP8 KV tokens. The server retained the 117 GiB startup floor, 10 GiB reserve, 5 GiB sustained watchdog and 2 GiB hard floor. Minimum observed available RAM during the model benchmark was 6.13 GiB on spark1 and 6.45 GiB on spark2.

The reference is the [previous default run](../p25-scheduling/README.md) with the exact CUDA binary saved before this change. The optimized run uses patch 0012 alone. Both used two drafts, profiling off, batch verification and grouped KV on. [Decode rates](decode.csv) are medians of three 192-token runs per client at temperature 0.7, top-p 0.95 and min-p 0.005. Rates cover first streamed token through last completion. Their observed ranges overlap at each concurrency level. Separate launches and stochastic samples limit attribution.

| Clients | Reference aggregate tok/s | W2 aggregate tok/s |
|---:|---:|---:|
| 1 | 31.10 | 32.22 |
| 2 | 53.91 | 54.10 |
| 4 | 77.61 | 79.44 |

[Model results](model.csv) include end-to-end rates and retrieval. Cold 131,025-token first-token latency went from 62.39 s to 62.57 s. Full prompt reuse took 7 ms and 9 ms respectively. Both retrieved all codes, passed 20/20 isolated outputs, and scored 10/12 on the fixed tasks with the same Python and slice misses. We verified the allocation for four 1M sessions. The largest individual prompt tested was 131,025 tokens.

Use the [scheduling test procedure](../p25-scheduling/README.md#validation-and-reproduction) with `EXPERT_PIPELINE=0 ADAPTIVE_SHARED=0 P25_PROFILE=0` and the max-context profile. The optimized run skipped the optional stress test between the concurrent and single-client waves.
