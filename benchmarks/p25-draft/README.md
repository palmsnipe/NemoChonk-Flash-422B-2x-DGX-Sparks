# Speculative draft acceptance and target verification

> Historical benchmark. For these trial commands and patches, use the [archived revision](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/2b83fc87c0334898f555a542dcc67112fa184800/). See the [frozen build](../p25-final/README.md) for current results.

**Keep the original policy by default.** At four clients the isolated rejection verifier took 71% less time, but the fastest experimental server run reached 80.16 tok/s against 80.90 on the original. We restored the original binaries after testing. Rebuild before trying the two opt-in modes.

For a single sampled stream, three proposals raised acceptance from **36.88% to 45.28%**. Both three-draft runs cut the estimated time per decode round from 79.06 to about 74.5 ms. They also accepted fewer drafts per round, down from 1.41 to 1.30. Across four seeds, each shorter-chain run proposed 954 tokens and accepted 432, compared with 1,212 proposed and 447 accepted originally. Check the individual counters in the wave data.

The eight extra solo requests are a reason to try `SPEC_POLICY=2` on a solo workload. Their median was 33.05 and 33.55 tok/s across two starts, versus 32.02 with the same binary on policy 0. The original binary was not measured on this extra set. The legacy control was itself 11% slower than the original on the main solo test despite identical responses. Variation across restarts and prompt sets limits how much of that gain we can attribute to the policy.

## Server measurements

Median aggregate decode in tokens per second. The last three columns cover the main one-client test. Rows follow run order. Each configuration ran after a separate server start. The extended solo test followed the other tests and was added after the original run.

| Run | 1 client | 2 clients | 4 clients | Extended solo | Solo acceptance | Accepted per round | ms per round |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original server (`baseline`) | 31.62 | 53.32 | 80.90 | — | 36.88% | 1.41 | 79.06 |
| Parallel, four solo drafts (`candidate`) | 29.41 | 49.47 | 74.44 | 30.58 | 36.88% | 1.41 | 85.19 |
| Parallel, three solo drafts (`short`) | 31.85 | 53.16 | 80.16 | 33.05 | 45.28% | 1.301 | 74.34 |
| Legacy control, same binary (`control`) | 28.16 | 51.34 | 77.60 | 32.02 | 36.88% | 1.41 | 86.85 |
| Parallel, three solo drafts again (`repeat`) | 31.08 | 50.71 | 77.44 | 33.55 | 45.28% | 1.301 | 74.55 |

The original server ran commit `ce59153` without the optional K5 kernels. With the [new patch](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/2b83fc87c0334898f555a542dcc67112fa184800/patches/p25/0022-parallel-mtp-rejection.patch), `candidate` uses policy 1, `short` and `repeat` use policy 2, and `control` uses policy 0. Policies 1 and 2 use the same two-draft path whenever two to four clients decode together. Only the solo path differs, including when a batch drains to a single active stream. Variation in the multi-client numbers cannot establish a benefit from changing solo depth.

## What changed on the GPU

The target still scores the draft chain in a single forward pass. With policy 2 it evaluates four solo rows instead of five. Separately, the new CUDA verifier computes the sampling cutoffs and probability normalizers for target and draft rows in parallel. It preserves the ordered accept/reject test, residual sampling and bonus draw. No confidence threshold was relaxed.

For four clients and two drafts each, isolated rejection verification took **1.821 → 0.525 ms** on rank 0 and **1.823 → 0.525 ms** on rank 1. This saves about 1.3 ms in a synthetic case. Whole four-client rounds took around 100 ms. The kernel timing excludes model inference, draft generation, cross-rank synchronization and rollback.

## Correctness and scope

Each GPU passed 570 stream comparisons against scalar and batched verification, including the rejection position and returned tokens. All 164 Zig tests and 20 host tests passed. The original fixed-answer suite scored 10/12, with misses on `python` and `slice`. Every tested configuration reproduced the same 12 fixed answer hashes and seven greedy response hashes and passed all 20 streamed label checks. These small tests do not measure general model quality.

The four seeded solo responses in the main test matched across the original, candidate and control. Only five of eight extended solo responses matched between candidate and control. The three mismatches used longer prompts. End-to-end sampling is sensitive to numerical and scheduling changes. The kernel comparisons establish equality on the tested inputs only. In the CSV files `matched` compares output hashes with the original server, except the extra solo suite where the reference is `candidate`.

## Method

We held the profile at four slots of 1,048,576 tokens with KV sharding, for 4,194,304 total. The projection cache stayed at 1,024 MiB per rank. The preflight threshold was 117 GiB per Spark with a 10 GiB engine reserve. The running memory guards stayed at 5 GiB for four seconds and a 2 GiB hard floor. Both GPUs had a 2,200 MHz ceiling. The target weights, native MTP head and sampling distribution were unchanged.

Each server ran the streaming label and fixed-answer checks first. We measured 12 short-prompt waves at temperature 0.7, top-p 0.95 and min-p 0.005 with thinking enabled. Every client generated 192 tokens. Each row reports the median of four aggregate rates from first streamed token to final completion. A separate 128-token run checked three streams. Greedy checks used 128 tokens and thinking off. Request counters excluded unrelated traffic.

Draft acceptance is total accepted divided by total proposed. Accepted tokens per round divide accepted drafts by all decode rounds, including the ordinary tail. Estimated milliseconds per round divide aggregate client decode time (first token to last completion for each wave) by the server's decode rounds. This includes overhead outside the verifier. Fixed seeds make solo samples comparable at equal depth. Concurrent starts and finishes can change batch membership, and sampled replies differed across runs. Hashes cover streamed reasoning and answer text.

The extra solo test used eight 160-token requests across four topics, first with short prompts and then with independent numeric prefixes of about 3,180 tokens. These prefixes cross the 2,048-token sparse attention threshold. No run filled a 1M slot.

### Reproduction

Use an idle cluster. Build and sync once with the new patch, then stop the server between policies. Use the same base URL and run from the recipe root. Set `P25_BENCH` to the pinned checkout's `p25/bench` directory. The original build predates policy selection. The control uses the new binary with policy 0.

```bash
PROFILE=max-context SPEC_POLICY=1 ./start.sh
source ./config.sh
base="http://$API_HOST:$PORT"
python3 tools/check_nucleus.py --base "$base" --context 1048576
python3 tools/compare_p25.py "$P25_BENCH" --base "$base" --context 1048576 --quality-only
python3 tools/bench.py --base "$base" --context 1048576 --nucleus --sample-seed 41822 --tokens 192 1 2 4 4 2 1 1 2 4 4 2 1
python3 tools/bench.py --base "$base" --context 1048576 --nucleus --sample-seed 4831 --tokens 128 3
python3 tools/bench.py --base "$base" --context 1048576 --greedy --tokens 128 1 2 4
PYTHONPATH=tools python3 benchmarks/p25-draft/solo.py --base "$base"
```

For the isolated kernel check, run `python3 tools/verify_mtp.py runtime/AllOpt.cubin` on each GPU after rebuilding with the new patch and while the service is stopped. It compares scalar, legacy batched and parallel rejection on forced accepts, forced rejects and overlapping distributions. Vocabulary widths were 1,024, 1,031 and 262,144. The timing columns use the largest width, soft trial zero and medians of eight sets of 12 launches in alternating order. The one-stream timing reference uses the old batch kernel at one stream. The original server used the scalar path there.

[Wave measurements](waves.csv) · [Summary](summary.csv) · [Kernel times](kernel.csv) · [Quality and memory](checks.csv)
