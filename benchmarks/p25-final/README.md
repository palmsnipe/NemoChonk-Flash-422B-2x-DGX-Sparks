# Final P25 benchmark on two DGX Sparks

**The recipe keeps the original 61-pair placement and W1 kernel.** The trial balanced expert workloads more evenly, but cold 128K latency was effectively unchanged. Four-client decode improved by 6.4% in the first four waves and 1.7% in a second set with the test order reversed. That fell short of a repeatable 5% gain.

Both builds used NemoChonk Flash 422B A24B Preview, EXL3 3.0 bpw, native MTP and one GB10 per rank. The [frozen build](../../patches/p25/SHA256SUMS) uses P25 patches 0001–0021. The trial added 73 expert swaps and changed the first routed expert projection (W1). This report compares the two complete builds. The trial code is excluded from the recipe.

## Decode

Rates are aggregate tokens per second across active clients, from the first streamed token to the last completion. Each client generated 192 tokens from a short prompt. The separate 128-token greedy checks in the CSV are excluded from these medians. The table reports medians. The ten-wave row combines the previous two four-client rows.

| Clients | Waves | Frozen | Trial | Change |
|---|---:|---:|---:|---:|
| 1 | 4 | 31.44 | 30.74 | −2.3% |
| 2 | 4 | 52.31 | 54.05 | +3.3% |
| 4, initial | 4 | 74.14 | 78.88 | +6.4% |
| 4, confirmation | 6 | 77.10 | 78.44 | +1.7% |
| **4, combined** | **10** | **76.75** | **78.60** | **+2.4%** |

![Ten matched four-client decode waves, comparing the frozen and trial builds](decode.svg)

The [individual waves](decode.csv) used temperature 0.7, top-p 0.95 and min-p 0.005, with thinking enabled. The initial sequence ran the frozen build first. The confirmation ran the trial first and used fresh seeds. Each pair used matching seeds, but sampled text and draft acceptance can vary. The six confirmation waves averaged 78.03 tok/s on the frozen build and 77.57 on the trial. Small changes depend on the run and summary statistic.

To repeat the sampled waves on an idle server using the max-context profile, run these commands from the recipe root on the head.

```bash
source ./config.sh
args=(--base "http://$API_HOST:$PORT" --context 1048576 --nucleus --tokens 192)
python3 tools/bench.py "${args[@]}" --sample-seed 41822 1 2 4 4 2 1 1 2 4 4 2 1
python3 tools/bench.py "${args[@]}" --sample-seed 66200 4 4 4 4 4 4
```

## Time to first token

Lower is better. The single-client tests used cold prompts followed by exact repeats. All cold prompts reported zero reuse. Each repeat reused the whole prompt. All three shipping codes were retrieved in the correct order every time.

| Workload | Frozen | Trial |
|---|---:|---:|
| 32,753 tokens, median of three | 14.566 s | 14.361 s |
| 131,025 tokens, mean of two | 60.814 s | 60.968 s |
| Exact repeats, range | 5–9 ms | 5–9 ms |
| Four simultaneous 32,749-token prompts, mean | 42.017 s | 39.363 s |
| Same wave, last client to receive a token | 64.602 s | 59.048 s |

The four-client test used distinct prompts and reached four concurrent requests. The last client received a token 8.6% sooner on the trial in this single wave. An [earlier run](previous-wave.csv) of the same prompts on the original build took 60.978 s for the last client, narrowing the difference to 3.2%. More repetitions would be needed to establish a consistent advantage. [Prompt-level results](retrieval.csv)

To check 128K cold retrieval and exact reuse, use an idle server with no matching prompt cached.

```bash
source ./config.sh
for seed in 7724111 7724112; do
    python3 tools/check_context.py --base "http://$API_HOST:$PORT" --context 1048576 --probe-128k --seed "$seed"
done
```

## Expert placement and W1

A separate diagnostic build collected routing counts for synthetic code, prose and numeric prompts. We fitted up to three additional disjoint swaps per layer using the first seed for each prompt type. On 288 held-out layer and chunk combinations, the mean absolute difference in assigned rows between ranks fell from 11.12% to 2.51% of total rows. These [replay estimates](placement.csv) use the original routes. The timed runs had profiling disabled.

The W1 trial changed the shared-memory layout and specialized partially filled tiles at 80 and 112 rows. Both GPU checks reproduced the original packed E4M3 outputs and scales byte for byte across tile sizes 1–128. Across 12 held-out shapes with synthetic inputs and weights, the sum of median W1 kernel times fell 1.8% on rank 0 and 1.1% on rank 1. Each shape used three warm-ups and nine timed rounds per variant in rotating order. [Kernel measurements](w1.csv) include the intermediate layout-only variant (`xor_ms`) and the selected combination (`tail_ms`).

## Accuracy and memory

Both builds passed 20/20 streaming label tests, scored 10/12 on the fixed-answer suite and 21/24 on additional integer-list tasks. Both missed the same cases. Eleven of twelve fixed answers matched byte for byte. One JSON list had different formatting. Only one of seven greedy essay hashes matched across builds. Regrouping floating-point reductions can change generated text. These checks do not establish general model equivalence. [Scores and hashes](checks.csv)

Both ranks allocated four fixed 1,048,576-token slots, 4,194,304 sharded KV tokens in total, a 1 GiB projection cache per rank and 6,144-token prefill chunks. The largest prompt tested here was 131,025 tokens. Both builds kept the 117 GiB preflight minimum, 10 GiB startup reserve and 5/2 GiB watchdogs. The lowest sampled available memory during the primary suite was 6.25/6.55 GiB on ranks 0/1 for the frozen build and 6.24/6.53 GiB for the trial.

[Back to the recipe](../../README.md) · [Previous benchmarks](../README.md)
