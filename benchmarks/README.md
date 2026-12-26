# Benchmarks on two DGX Sparks

[v0.12.0 adaptive grouped EXL3 dispatch](../experimental/traffic/ADAPTIVE.md) compares 26 paired coding waves with v0.11.0 on the tuned eight-slot profile. [Download the measurements](../experimental/traffic/adaptive.csv).

See the [P25 and Q45 comparison](q45-sharded/README.md) for the four-slot sharded profile and the [batch measurements](q45-sharded/waves.csv) for the underlying timings.

See the [final P25 benchmark](p25-final/README.md) for the frozen four-slot build, or see the [GPU clock comparison](p25-clocks/README.md) for performance and power at 2,200 MHz and default clocks.

## Experiment archive

Earlier trials used different builds, sampling settings or prompt lengths. Compare variants within each report. Historical commands and patches for retired P25 variants are available in the [last experimental revision](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/2b83fc87c0334898f555a542dcc67112fa184800).

| Question | Results and test data |
|---|---|
| Where does the compact scorer help? | [Adaptive sparse attention dispatch](p25-adaptive/README.md) |
| How did asynchronous attention, staged projections and narrower expert tiles perform? | [Blackwell CUDA tests](p25-blackwell/README.md) |
| How much does parallel verification save? | [Speculative acceptance and target verification](p25-draft/README.md) |
| Does splitting K5 projections across more warps help? | [Projection computation and server benchmarks](p25-columns/README.md) |
| Can EXL3 overlap and fewer expert barriers help? | [Projection pipeline and target forward pass](p25-pipeline/README.md) |
| How do cache size and communication affect prefill? | [Inter-GPU transfers and expert scheduling](p25-link/README.md) · [Projection cache size](projection-cache/README.md) · [Cache placement](p25-placement/README.md) |
| What happens when the end of a long prompt changes? | [Recurrent checkpoints and prefix reuse](p25-recurrent/README.md) |
| Which GPU kernels improved? | [Sparse scoring and exact top-K](p25-sparse/README.md) · [EXL3 fusion and W2 reduction](p25-fusion/README.md) · [Projection kernels](p25-projections/README.md) |
| How does speculative decoding scale? | [Scheduling and draft depth](p25-scheduling/README.md) · [Batched verification and KV transfers](p25-tuning/README.md) · [P25 baseline](p25/README.md) |
| How did we get four 1M slots? | [KV sharding](kv-sharding/README.md) · [Staged prefill](staged-prefill/README.md) · [608K configuration](context-608k/README.md) |

The [previous README](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/66dbb458a998040c07c0c75ce836a8bab4d7d088/README.md#performance-on-two-dgx-sparks) collects the earlier headline numbers.

## Earlier engine experiments

[Tensor Core scoring](tensor-core-dsa/README.md) · [Grouped decode](grouped-decode/README.md) · [Packed experts](packed-moe/README.md) · [CUDA graphs and GDP](graph-gdp/README.md)

See the [engine guide](../docs/engine.md) for the current flags, build history and credits.
