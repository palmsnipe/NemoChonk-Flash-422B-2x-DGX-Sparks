# Grouped EXL3 W2 on Q45

Experimental branch based on v0.11.0 (`73ef74e`). This is a build-time option.
The tuned v0.12.0 build now defaults to [adaptive dispatch](../traffic/ADAPTIVE.md). Set `Q45_TRAFFIC=0` and leave `Q45_W2` unset during preparation to reproduce the original grouped kernels.

## Change

The grouped down projection in the 33 EXL3 layers multiplies an activation tile by packed weights. Transposing the operation puts 16 weight columns on the 16-row side of the Tensor Core instruction. Eight activation rows fill the other side. This removes the duplicate activation half and one of the two MMA instructions used per 16-column fragment. Each lane loads one packed word and takes the next word from a neighbor via a warp shuffle. Shared-memory swizzling lets the four warps reduce results in the original order.

Both grouped W2 call sites select `q45_w2_shuffle` for decode with 1–24 rows, 7,168 inputs, 1,536 outputs and 10 routes. Prefill, larger batches, other shapes and the three TTGAI layers retain their original paths. The four FP32 splits, scratch capacity, routing, final BF16 reduction, sampler, checkpoints and KV layout are unchanged. Both ranks include the embedded module in their compatibility handshake.

## GPU checks

Both GB10s ran the same 23 cases with independent inputs. Each GPU used 48 of its local layer 7 experts, synthetic signed FP16 activations and randomized routing weights. Cases cover 1, 3, 4, 8, 10, 12, 16 and 24 rows, partial rank masks, an empty rank and repeated experts. All six variants matched the pinned reference byte for byte on weighted FP32 split buffers and final BF16 outputs, including repeat runs, masked slots and trailing canaries. The primary could not allocate a second CUDA context while serving the baseline. Both measurements below ran with the server stopped.

Median **reduction in isolated W2 time** across both GPUs, using the median of nine rotated CUDA event samples per case. The final BF16 reduction is checked separately and excluded from timings.

| Local routing pattern | Cases | Selected shuffle | Transpose alone |
|---|---:|---:|---:|
| 2–8 random local experts per row | 16 | 2.63% | 1.44% |
| 5 rotating local experts per row | 14 | 2.19% | 0.67% |
| Same 10 experts on every row | 14 | 19.12% | 18.42% |

The last row stresses reuse. It overstates the gain for ordinary coding. [Rank 0](free0.csv) and [rank 1](free1.csv) include the empty case and all variants in microseconds. The module was compiled for sm_121a with CUDA 13.0. The checked-in executable fingerprint covers all six kernels.

## Paired serving test

Two Sparks in TP2. Both runs used 8 × 524,288 fixed slots (4,194,304 KV tokens), vision, 2 GiB of projection cache per GPU, all 10 selected experts, replay 51, trial 34 and 7,168-token prefill chunks. Both retained the 117 GiB admission floor, 10 GiB startup reserve, 5 GiB four-second watchdog and 2 GiB hard guard.

[Paired results](paired.csv) cover one baseline block followed by one candidate block. The coding comparison uses warm, fully cached inputs, a 256-token generation budget, temperature 0.6, top-p 0.95 and paired seeds. The rate for a wave is the sum of generated tokens after each first token divided by the time from the earliest first token through the last completion. The table reports median aggregate tokens/s per concurrency. This measures short-prompt decode. It does not establish a long-context or cold-prefill speedup.

| Requests | Waves | v0.11.0 | Shuffle W2 | Median rate change | Faster waves | Pooled change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 37.24 | 37.44 | +0.54% | 3 | +1.73% |
| 2 | 3 | 53.76 | 55.23 | +2.73% | 3 | +1.49% |
| 4 | 5 | 80.91 | 83.08 | +2.68% | 3 | +1.34% |
| 8 | 5 | 118.78 | 119.23 | +0.38% | 2 | −0.80% |

Pooled throughput divides all tokens after the first by the sum of decode spans. Across all 16 timed waves it improved 0.45%. At eight requests paired changes ranged from −6.24% to +3.07%. Keep the experiment opt-in. There is no reliable eight-stream gain here. Short runs and sequential build order leave room for clock and thermal variation.

- All 69 timed responses (16,579 generated tokens per build) and 37 controls matched on response hash, token count, finish reason, tool calls and thinking count. All 16 waves also matched speculative draft and acceptance counts. The replay check compares hashes and metadata. It does not execute the generated code.
- Both builds passed 8/8 answer checks and read BIRCH in JPEG, WebP and PNG, including the structured record call. The checkpoint test reused 21,504 tokens alone, 25,600 with a waiting peer and 27,593 on exact retry.
- Minimum sampled MemAvailable on spark1 and spark2 was 6.39 and 7.00 GiB for v0.11.0, 6.50 and 7.01 GiB for W2. One-second samples do not establish worst-case headroom for eight full contexts.
- The repository's 28 tests passed. The Zig build passed 626 test executions across suites, including repeated imports and the new dispatch boundary test.

## Reproduction

For a fresh, configured Q45 checkout with eight slots and vision, use the standard [recipe](../../README.md) with `Q45_W2=1 ./prepare.sh` on the head. The switch applies at build time. To restore stock W2, omit that flag and rebuild with `Q45_TRAFFIC=0`. The measurements used a separate worktree with the pinned v0.11.0 assembly, the same original AllOpt module, and a new server linked to the candidate cubin. Keep existing deployments separate. The two rank logs should each contain `[W2] grouped shuffle enabled`.

To repeat the isolated test on each idle Spark, stop the pair, supply the host's rank as `rank`, and use the pinned source root from the profile. Run on the head first and copy the tested cubin to the worker if it has no local build.

```bash
source q45/profile.sh
bash experimental/w2/build.sh "$Q45_ROOT/q45/src/kernels/cuda/mistral5_exl3.cuh" build/w2-probe
python3 -B experimental/w2/probe.py "$Q45_ROOT" runtime/AllOpt.cubin build/w2-probe/w2.cubin "$rank"
```

For serving, use a fresh output directory shared across the two runs. Start each build separately on the idle pair, with no competing traffic. The probes displace cached histories and log only measurements and hashes for coding prompts. Run the following from the experimental checkout with the correct profile and `label` set to `baseline` or `w2`.

```bash
set -e
source q45/profile.sh
url="http://$API_HOST:$PORT"
dest="${results:?}/${label:?}"
mkdir "$dest"
python3 -B experimental/w2/matrix.py "$Q45_ROOT" "$url" >"$dest/matrix.jsonl"
python3 -B q45/replay/answers.py "$url"
python3 -B vision/check_api.py "$url" 524288
python3 -B q45/team/boundary.py "$Q45_ROOT" "$url" >"$dest/boundary.jsonl"
python3 -B experimental/w2/matrix.py "$Q45_ROOT" "$url" --extra >"$dest/extra.jsonl"
```

After both runs, `python3 -B experimental/w2/report.py "$results"` checks paired outputs and writes a fresh `paired.csv`. Optional `head.mem` and `worker.mem` files contain timestamp and MemAvailable in KiB sampled once per second.
