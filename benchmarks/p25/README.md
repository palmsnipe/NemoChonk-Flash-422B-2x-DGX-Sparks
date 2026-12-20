# P25 prefill and nucleus sampling on two GB10 Sparks

The [P25 engine](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/tree/2636cf95f71efe5b12626c76ec565d8f9774d731/p25) replaces the P24 base. Our patch keeps the 16-row verification arena, per-slot rollback, fixed-slot layer sharding and optional history staging. A shared sampled step saves the draft logits for each slot contiguously and passes that slot’s temperature, top-p and min-p to the P25 rejection kernel. Each slot commits only its own accepted prefix and next token. Control protocol 10 checks the two ranks before allocation.

Both runs used the same two Sparks, native MTP, 3.0 bpw EXL3 weights, four fixed 1,048,576-token slots, a sharded 4,194,304-token pool, two shared drafts, 6,144-token prefill chunks, staging and latency scheduling. P25 adds a 1 GiB projection cache and limits active prefill slices to 2,048 tokens while another request decodes. This is a comparison of complete builds. It does not isolate any one kernel or establish a peak throughput figure.

## Short tasks

We ran the four [upstream tasks](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/blob/2636cf95f71efe5b12626c76ec565d8f9774d731/p25/bench/bench_suite.py) sequentially, in pairs and all at once. Each row covers 512 output tokens (128 per task) with thinking off and zero cached prompt tokens. Aggregate throughput divides 512 by the sum of wave durations, including prompt processing. Sampling used temperature 0.7 and top-p 0.95. Greedy used temperature zero. These are individual trials. See [throughput and counters](throughput.csv).

| Clients | Sampling, P24 → P25 tok/s | Greedy, P24 → P25 tok/s | P25 sampled drafts accepted |
|---:|---:|---:|---:|
| 1 | 21.87 → 32.59 | 35.63 → 32.40 | 344 / 612 |
| 2 | 35.08 → 50.23 | 52.29 → 52.19 | 307 / 412 |
| 4 | 50.91 → 65.22 | 68.22 → 69.98 | 296 / 398 |

P24 drafted zero tokens in the sampled cases. The single-client greedy result fell 9.1%, despite the same number of drafts and accepts. The two-client greedy result was nearly unchanged.

## Cold prefill

These are [one-pass HTTP results](prefill.csv) using the upstream prompt tag p25-v7c. Rate uses server prefill busy time. TTFT uses time to first streamed content. Both single requests retrieved the embedded code on both builds. The four-client row uses four independent prompts of roughly 12K each.

| Prompt tokens | P24 → P25 prefill tok/s | P24 → P25 mean TTFT |
|---:|---:|---:|
| 12,237 | 1,553 → 2,184 | 7.88 → 5.61 s |
| 25,037 | 1,582 → 2,154 | 15.83 → 11.62 s |
| 49,958 across four clients | 1,562 → 2,085 | 22.45 → 18.01 s |

The four-client maximum streaming gap fell from 4.01 to 1.11 seconds. [Bob’s two-slot run](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/blob/2636cf95f71efe5b12626c76ec565d8f9774d731/RESULTS.md) remains faster for these cold prefill workloads. The systems were measured separately with different cache and scheduler configurations.

## Long contexts

The single 131,025-token retrieval returned the correct three codes. The repeat served all 131,025 prompt tokens from cache in 9 ms to first token. The independent four-client trial sent 524,285 uncached input tokens and generated 400 tokens per stream.

| Cold workload | [Staged P24](../staged-prefill/README.md) | P25 | Time saved |
|---|---:|---:|---:|
| Single retrieval TTFT | 88.47 s | 62.11 s | 29.8% |
| Mean TTFT, four clients | 257.04 s | 189.74 s | 26.2% |
| Last TTFT, four clients | 395.96 s | 300.38 s | 24.1% |
| Server prefill busy time | 351.74 s | 254.78 s | 27.6% |
| Last response finished | 412.41 s | 316.93 s | 23.2% |

The four first tokens arrived at 72.53, 151.75, 234.32 and 300.38 seconds. The [wave log](long.csv) includes a cold aggregate rate that spans ongoing prompt processing. Only warm waves are compared for decode below.

Each request generated 400 tokens with thinking enabled and min-p 0.005. The first two columns use temperature 1 and top-p 1 with the median of three fully cached waves. The final column uses temperature 0.7 and top-p 0.95 for one additional fully cached wave. There is no matching P24 baseline for that column. All rates are aggregate output tok/s from first delta to last stream end.

| Clients | Staged P24 | P25 | P25 nucleus |
|---:|---:|---:|---:|
| 1 | 24.52 | 26.49 | 24.24 |
| 2 | 41.12 | 41.42 | 43.08 |
| 4 | 63.20 | 60.44 | 59.35 |

At four clients, P25's median was 4.4% lower, with individual runs from 59.92 to 63.85 tok/s. The four-client nucleus wave accepted 851 of 1,462 drafted tokens and had 281 ms mean TTFT. All 12 warm waves reused every prompt token.

## Correctness and memory

- Both versions scored 10/12 on the upstream exact-answer test. Both missed the Python list-comprehension and slice cases. The four-slot retrieval trial matched all 16 previous answers. All 20 label responses were correct across sampled and greedy runs with one through four clients.
- Sixteen rounds on four independent histories produced 64 correct answers. Follow-ups reused 99.67% of input tokens. A separate mixed-length test returned all four reference numbers. The prefix check reused 12,288 tokens on the second request.
- The tests cover request behavior and selected answers. They do not prove identical sampling distributions or full-model numerical equivalence. Four simultaneous full 1M prompts remain untested.
- Each rank budgeted 17.828 GiB of KV and 114.667 GiB overall including the 10 GiB reserve. Both Sparks required 117 GiB available before launch. The runtime guards remain at 5 GiB for four seconds and 2 GiB for two consecutive samples. Minimum sampled available memory was 6.20 GiB on the head and 6.46 GiB on the worker. One-second polling can miss shorter dips. Neither watchdog tripped.

## Reproduction

Run on the head after building and starting the recipe. These checks replace cached histories, so use an idle server. The P25 source directory is the one printed by build.sh. The comparison tool checks both upstream Python file hashes before loading them.

```bash
source ./config.sh
base=http://$API_HOST:$PORT
suite=/path/to/p25-checkout/p25/bench
python3 tools/check_nucleus.py --context 1048576 --base "$base"
python3 tools/compare_p25.py "$suite" --context 1048576 --base "$base"
python3 "$suite/bench_suite.py" --base "$base" --out build/p25-http.json --tag staged-p25 --prompt-tag p25-v7c --tests prefill,cold4,prefix
python3 tools/mixed.py --base "$base"
python3 tools/soak.py --context 1048576 --base "$base" --turns 16 --seed 26701
python3 tools/check_context.py --context 1048576 --base "$base" --probe-128k --seed 71351
python3 tools/bench.py --context 1048576 --base "$base" --long --seed 826400 --tokens 400 4 4 2 1 1 2 4 2 1 4
python3 tools/bench.py --context 1048576 --base "$base" --long --seed 826400 --tokens 400 --nucleus 4 2 1
```
