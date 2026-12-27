# Two-Spark pipeline experiments

The experimental controls default to zero. They require the eight-slot Q45 profile, 524,288 tokens per slot, 2,048 MiB projection cache and deterministic replay 51. They leave 4,194,304 KV positions, all ten experts, the vision gateway and all memory guards intact. The model and CUDA module are unchanged. Deploy matching binaries on both ranks. The control byte layout changes in this build.

## Controls

Set `Q45_LAYER_REUSE=1` at launch to let GDP layers borrow the remote MQA staging buffers. On the same main stream, each remote-attention layer receives a fresh prefix and writes the current chunk before reading it. GDP layers finish before the next such transfer. The three GDP buffers remain mutually disjoint. The implementation checks byte capacity before each reuse and falls back to dedicated storage. The planner still budgets for separate buffers. Recheck these lifetimes before introducing concurrent layer execution.

`Q45_PIPELINE` takes a decimal sum of the following bits. Only the one-active-stream sampled MTP path changes. The other seven slots stay available. Multi-stream scheduling and sampling stay on the normal path as soon as the server batches requests.

| Bit value | Experiment |
| ---: | --- |
| 1 | Let rank 0 sample the verified tokens and send them with the accepted count in one decision. Rank 1 still fences target work and checks RoCE. |
| 2 | Multiply proposal temperature by 0.90. |
| 4 | Replay the proposal chain with a dedicated CUDA graph for depths 2–4, with separate short and long variants. Fall back to eager execution without a matching graph. |
| 8 | Record CUDA intervals and host synchronization on both ranks. Keep off during throughput measurements. |
| 16 | Multiply proposal temperature by 1.10. Incompatible with bit 2. |

Only the draft temperature changes. The target still uses the caller's temperature, full vocabulary and position-indexed seeds. The clock measurements cover work on the main stream including dependencies. The gap from the end of catch-up until the next round can include scheduling, interruptions or other work. It is not a direct measure of GPU utilization. Host synchronization spans the RoCE checks and decision broadcast. Do not add overlapping durations from the two ranks.

## Reproduce

Follow the [two-Spark build instructions](../README.md) first. Use an idle test server. `Q45_PIPELINE=bench` enables the request field `q45_pipeline` and captures the optional graphs. Keep this mode off on a shared server. For the memory comparison, repeat the cold runs after a clean restart with `Q45_LAYER_REUSE=0` and then `1` using the same binary and benchmark mode.

```bash
Q45_PIPELINE=bench Q45_LAYER_REUSE=1 bash q45.sh start
source q45/profile.sh
url="http://$API_HOST:$PORT"
python3 q45/replay/answers.py "$url"
python3 vision/check_api.py "$url" 524288
python3 q45/pipeline/bench.py "$url" 0 long0 long1 code0 code1 code2 code3
python3 q45/serving/bench.py "$url" -1 code rewrite tool
python3 q45/pipeline/check.py "$url"
for m in 8 9 12 13; do python3 q45/pipeline/bench.py "$url" "$m" code0; done
docker logs nemo-sharded-q45-rank0 2>&1 | grep -F '[pipe]' > rank0.txt
ssh "$WORKER" 'docker logs nemo-sharded-q45-rank1 2>&1' | grep -F '[pipe]' > rank1.txt
python3 q45/pipeline/trace.py rank0.txt rank1.txt
python3 q45/pipeline/bench.py "$url" 0 code0 code1 code2 code3
python3 q45/pipeline/series.py "$url" > cross.jsonl
python3 q45/pipeline/recall.py "$url"
```

The four inventory tasks use different seeds, temperature 1, reasoning off and 192 generated tokens. The crossover rotates mode order by task and reverses it on the second pass. Decode rate uses 191 intervals divided by elapsed time from first content to stream completion. Digests check output equality, not whether the generated code passes its own tests. The scorer never executes generated code.


## Profile on two GB10 Sparks

The instrumented inventory parser generated the same 192 tokens for each combination. Both ranks agreed on all 272 traced decisions, with 120 accepted proposals out of 214 in each pass. Timing excludes the subsequent uninstrumented crossover.

| Median per round | Original | Packed decision | Solo graph | Both |
| --- | ---: | ---: | ---: | ---: |
| Head draft including uploads | 7.722 ms | 7.803 ms | 7.487 ms | 7.555 ms |
| Head target verification | 55.494 ms | 54.962 ms | 54.509 ms | 54.596 ms |
| Head decision exchange | 145 µs | 6.5 µs | 130.5 µs | 4 µs |
| Worker sampling and readback | 341 µs | <1 µs | 340 µs | <1 µs |
| Worker decision exchange | 417.5 µs | 564 µs | 382.5 µs | 591.5 µs |

The worker reaches the receive earlier and waits for the head. Removing duplicate work helps that stage, but the full target forward pass dominates the round. The median inter-round stream gap was at most 1 µs. These intervals cannot separate time spent computing from waiting inside the target graph.

[Two-rank event summary](trace.csv)

## Warm sampled coding

| Mode | Setting | Pooled tok/s | Change | Accepted drafts |
| ---: | --- | ---: | ---: | ---: |
| 0 | Control | 39.22 | — | 52.43% |
| 1 | Packed decision | 39.26 | +0.1% | 52.43% |
| 2 | Draft temperature ×0.90 | 39.77 | +1.4% | 52.66% |
| 16 | Draft temperature ×1.10 | 39.35 | +0.3% | 52.09% |
| 4 | Solo CUDA graph | 38.80 | −1.1% | 52.43% |
| 5 | Packed decision and graph | 39.60 | +1.0% | 52.43% |

All 48 warm responses matched the v0.12.0 reference byte for byte. The best result is small compared with the differences between tasks. At the original temperature the four tasks ranged from 34.59 to 42.92 tok/s and from 43.9% to 57.9% acceptance. The lower proposal temperature improved acceptance by only 0.23 percentage points in aggregate.

## Memory reuse and eight slots

Each Spark avoided 55,050,240 bytes (52.5 MiB) of temporary allocations. Median time to first content across two cold 14.8K prompts went from 7.42 s to 7.71 s. The sample is too small to establish a change in prefill speed. The separate 68,831-token recall task returned both labels correctly in 34.37 s cold and 0.21 s on full prompt reuse. Those are end-to-end times for different cache states, not evidence of a graph speedup.

| One 96-token wave per concurrency | C1 | C2 | C4 | C8 |
| --- | ---: | ---: | ---: | ---: |
| Stable v0.12.0 | 39.31 | 61.78 | 92.27 | 131.48 |
| Experimental control | 39.24 | 61.61 | 93.41 | 134.80 |
| Experimental with scratch reuse | 36.58 | 57.74 | 87.60 | 121.31 |

The table reports aggregate decode tok/s at temperature 0.6 after an eight-stream warmup. Each experimental deployment matched the 41 stable reference outputs including warmup, eight complete rewrites and four tool calls. Both passed concurrent digit extraction (8/8), JPEG, WebP, PNG and image-based tool invocation. The first C8 slowdown did not persist. Three more warm C8 runs with scratch reuse gave 133.81, 134.38 and 133.94 tok/s.

After restoring stable v0.12.0, the three warm C8 repeats measured 134.18, 134.93 and 134.53 tok/s. Median throughput was 134.53 on stable and 133.94 on the experimental deployment (−0.4%). These separate boots and short waves do not establish a meaningful difference. Solo optimizations were off for the C8 repeats.

## Combined check

A second crossover paired the full solo path (mode 7, packed decision, 0.90 proposal temperature and solo graph) with mode 0 on the same scratch-reuse deployment. It measured **39.80 vs 39.30 tok/s** (+1.3%). All 16 outputs matched. The change is too small to recommend as a new default. Keep all pipeline flags off outside experiments.

To regenerate [the wave and individual request results](results.csv), save each benchmark's JSON lines under a common directory. Use the following basenames with a `.jsonl` extension, then call `python3 q45/pipeline/report.py DIRECTORY`.

| Names | Method |
| --- | --- |
| pipebase, plain, reuse | Inventory benchmark with the two long jobs followed by code0–3. Stable uses mode −1 to omit the override. Use mode 0 on experimental with layer reuse disabled and enabled respectively. |
| widebase, plain-wide, reuse-wide | Serving benchmark with `-1 code rewrite tool` on the same three deployments. |
| trace | Concatenate modes 8, 9, 12 and 13 for code0 with layer reuse enabled. |
| cross, combined | Warm all four code jobs. Run `series.py "$url"` and then, after warming again, `series.py "$url" 0 7`. |
| reuse-repeat, stable-repeat | Run the serving benchmark with `-1 warm quick quick quick` on each. The report drops the 12-token warmup here. |

For individual jobs the first-token column measures first text. For a wave the column gives the slowest first response, cached and output counts are totals, and decode throughput covers the first to last streams. The matching counts compare with stable digests for that workload.
