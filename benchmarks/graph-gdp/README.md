# Single-graph speculation and batched GDP rollback

> Historical benchmark. For these trial commands and patches, use the [archived revision](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/2b83fc87c0334898f555a542dcc67112fa184800/). See the [frozen build](../p25-final/README.md) for current results.

This optional [patch](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/7b9ad913c7a17dca5836c1c52b60e81e47fac4dd/patches/optional/0005-single-graph-mtp-gdp.patch) is applied after the four standard recipe patches. The original engine already fuses GDP convolution, recurrence and snapshots, and captures fixed-depth greedy solo speculation. The changes focus on the remaining host work and memory traffic.

* For eligible sampled requests, one CUDA graph runs all draft steps, target verification and rejection sampling. Temperatures, probability thresholds and seeds are uploaded for each round. Draft logits stay in step-major order and a verifier block handles each sequence. The GPU reads the same draft IDs and seeds as in the original path.
* Shared greedy rounds also capture drafting and target verification. CPU acceptance remains intact for greedy rounds. Short and long attention paths use separate graphs. The adaptive greedy and suffix paths continue to use their original logic.
* Rank zero still confirms the final decision across both GPUs before rollback. The fused GDP kernel uses aligned 16-byte transfers for the recurrent state. One additional launch restores rejected slots across all layers after EOS handling. Fully accepted slots keep their live state. Catch-up stays outside the captured round.

## Build and reproduce

Use a separate recipe checkout or save both baseline binaries first. Follow the normal cluster preparation instructions with both ranks stopped. Run `MTP_SINGLE_GRAPH=1 ./prepare.sh`, then `./start.sh`. This is a build option. A normal start reuses whichever binaries were last prepared. To return to the standard build, stop both ranks, run `MTP_SINGLE_GRAPH=0 ./prepare.sh` and start again. The patched server and CUDA module must be installed as a pair on both ranks.

To check the CUDA changes independently, run the [comparison harness](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/2b83fc87c0334898f555a542dcc67112fa184800/tools/verify-graph-gdp.cu) on each idle Spark with an unpatched module built from the four standard patches and the candidate module. The modules are passed in baseline-first order. Use the CUDA build environment from the recipe.

```sh
nvcc -arch=sm_121a -O3 -L/usr/local/cuda/lib64/stubs tools/verify-graph-gdp.cu -lcuda -o verify-graph-gdp
./verify-graph-gdp /path/to/baseline/AllOpt.cubin /path/to/candidate/AllOpt.cubin
```

For each deployment, start with a fresh process and no other requests. Run from the recipe root on the head with the configured IP.

```bash
source ./config.sh
for n in 1 2 4; do
  python3 tools/bench.py --base "http://$API_HOST:$PORT" --long \
    --seed "$((826000+n*100))" --tokens 400 "$n" "$n" "$n" "$n"
done
```

## Validation

Each Spark matched its baseline bit for bit for 558 sampled decisions (283 fully accepted and 275 partially accepted or rejected), 84 GDP layer chains and 91 multi-layer rollback batches. These include nonconsecutive slot IDs, mixed accepted lengths and sibling branches. The synthetic sampler checks use multiple temperatures, thresholds and two vocabulary widths. Of 155 baseline CUDA code sections, only the GDP chain and the old verifier changed. The new module has 156 sections, including a new batched rollback kernel.

Twenty short model responses using greedy and sampled generation with one through four live requests matched the original outputs. Both a cold and a fully cached 131,025-token ledger returned three hidden codes in order. Four arithmetic requests and their four follow-ups passed. These are regression tests on specific inputs. They do not establish general model quality.

## Measurement method

Both builds used the same 3.0 bpw EXL3 checkpoint, four slots of 524,288 tokens each, 2,097,152 total FP8 KV tokens, TP=2, two concurrent drafts per stream, 6,144-token prefill chunks, strict MQA and no expert overlap. Both kept the minimum 109 GiB available at launch, 10 GiB startup reserve, 5 GiB sustained floor for four seconds and 2 GiB hard floor per Spark.

Each client submitted an independent prompt of approximately 131,072 tokens. Cold TTFT is the mean to the first content or reasoning token in the first wave. Cached TTFT is the median over all repeated requests. Decode is the median aggregate rate over three fully cached repeats, using completion tokens divided by the interval from first token to the last stream ending. The draft acceptance rate is accepted drafts divided by proposed drafts. Approximate round time uses that same wall interval divided by the server's decode-round count, including any tail after a client finishes. This is an end-to-end measurement.

The prompt seed fixes the input ledger. Sampling at temperature 1, top-p 1 and min-p 0.005 can vary between runs. A separate short-prompt control used temperature 0.01 with thinking disabled and 192 generated tokens per client to reduce sampling variation. Both sets use one initial wave and three repeats.

## Results on two GB10 Sparks

Values run from the standard build to the single-graph candidate. Rates are aggregate tokens per second. Each client had a separate 128K prompt.

| Clients | Mean cold TTFT (s) | Median cached TTFT (s) | Cached decode (tok/s) | Change | Draft acceptance | Wall time per round (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 87.41 → 87.81 | 0.109 → 0.107 | 24.23 → 23.64 | −2.4% | 35.84% → 34.24% | 98.66 → 99.76 |
| 2 | 174.01 → 174.35 | 0.159 → 0.161 | 42.23 → 39.42 | −6.7% | 57.06% → 54.28% | 102.32 → 101.72 |
| 4 | 343.76 → 345.87 | 0.271 → 0.271 | 59.85 → 59.81 | −0.07% | 59.45% → 58.12% | 135.85 → 135.79 |

All timed repeats reused 100% of the prompt tokens. Minimum sampled available memory was 10.64 and 10.95 GiB on the standard build and 10.68 and 10.92 GiB on the candidate, head and worker respectively. The benchmark verifies the configured capacity. It does not fill all four slots to their 512K limit.

| Clients | Short control (tok/s) | Change | Wall time per round (ms) |
|---:|---:|---:|---:|
| 1 | 40.64 → 41.34 | +1.7% | 80.44 → 80.08 |
| 2 | 58.90 → 60.37 | +2.5% | 83.73 → 82.60 |
| 4 | 87.16 → 87.15 | −0.01% | 108.57 → 107.62 |

The short control saw small improvements with one and two clients, with considerable variation between samples. At 128K the ranges overlap for all three concurrency levels. Each round costs about the same, and the candidate accepted fewer draft tokens in these particular samples. This experiment bundled graph capture and GDP changes. It cannot attribute a difference to either change separately. Keep the standard build as the default.

See [per-stream timing](per-stream.csv), [individual waves and acceptance counters](rounds.csv) and [summary statistics](summary.json). In those files, `standard` means the four-patch baseline, `final` means the candidate and trial zero is the initial wave.
