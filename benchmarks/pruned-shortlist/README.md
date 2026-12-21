# MTP draft vocabulary on two DGX Sparks

**Keep the full draft head as the default.** The 65,536-token shortlist helped sampled decode most with one client. It was slower in the greedy checks and its benefit depends on token coverage. Use `MTP_SHORTLIST=1` to try it on this branch.

## Sampled decode

| Clients | Full draft tok/s | Shortlist tok/s | Median change | Matched waves faster | Draft acceptance, full → shortlist |
|---:|---:|---:|---:|---:|---:|
| 1 | 28.51 | 30.55 | +7.2% | 4/4 | 35.2% → 32.6% |
| 2 | 50.92 | 51.89 | +1.9% | 2/4 | 58.8% → 55.8% |
| 4 | 76.29 | 79.18 | +3.8% | 8/10 | 61.5% → 56.0% |

These are aggregate medians. At four clients the **mean** rose by 2.0%, from 76.64 to 78.19 tok/s. The ranges overlap (73.68–79.63 and 73.87–81.11 tok/s). Treat the two-client difference as inconclusive. The four-client gain falls short of the frozen recipe's 5% threshold.

Both ranks budgeted 114.760 GiB including the 10 GiB reserve, up from 114.667 GiB. Lowest sampled available memory with the shortlist was 8.57 GiB on the head and 8.83 GiB on the worker. The 117 GiB startup requirement, sustained 5 GiB floor and hard 2 GiB floor stayed in force.

[Per-wave results](decode.csv) · [Graded checks](accuracy.csv) · [Memory](memory.csv) · [Outside-vocabulary test](outside.json)

## Method

These measurements compare the four-layer pruned model at `fa35cd5` with patch 0024 enabled at `1bc3f9f`. Each run started a new TP2 server with four sharded 1,048,576-token slots, 4,194,304 KV tokens, 1,024 MiB of projection cache per Spark and the same memory guards. The build produced a byte-identical CUDA module. The shortlist reuses its MXFP4 kernels and changes the tensors and the shared draft path in Zig.

Both servers ran the same short prompts in the same order, full head first. Each client requested 192 tokens at temperature 0.7, top-p 0.95 and min-p 0.005 with thinking enabled. The rate is total generated tokens divided by the interval from first streamed token to last completion. Aggregate rates include every concurrent client. Four-client medians include the six extra waves. The greedy check requested 128 tokens with thinking disabled. Sampled requests used the same seeds, but different proposals can produce different text.

These measurements cover short-context decode. Capacity was checked from the running server. No 1M prompt or full-pool stress test was performed.

## Validation

Each rank loaded 32,768 alternating Tekken IDs. Relative squared error after reading back both packed weight shards was 1.286% against BF16. On each GB10, the CUDA projection was compared with FP32 matmul on the **unpacked MXFP4** values for random batches of 1, 2 and 4. Maximum relative L2 error was 0.173%. All tested argmax IDs matched and all three batch sizes passed the two-rank scatter and mask checks.

All 36 graded greedy responses matched the control byte for byte. Both runs scored 10/12 on the pinned P25 tasks and 21/24 on the integer-list tasks. Both passed 20/20 stream-isolation checks. These checks detect regressions on the selected cases. They do not establish equivalence on general workloads.

An additional four-client test requested repeated words such as `Kubernetes` and `SQLite`. All eight responses matched exactly across greedy and top-p decoding with active drafting. Retokenizing the answers with the server confirmed that each included at least 11 tokens beyond the shortlist. Run `python3 tools/check_shortlist.py --base "$BASE"` to repeat this check.

### Greedy decode

| Clients | Full draft tok/s | Shortlist tok/s | Draft acceptance, full → shortlist |
|---:|---:|---:|---:|
| 1 | 35.36 | 32.63 | 47.4% → 36.0% |
| 2 | 56.01 | 53.02 | 65.5% → 51.6% |
| 4 | 79.49 | 75.92 | 65.6% → 52.7% |

One greedy wave per concurrency level produced seven identical stream hashes across the two builds. Drafting got cheaper but more proposals were rejected. The control was faster in all three greedy waves.

Token coverage matters. In the sampled stream-isolation test, acceptance fell from 247/286 to 157/536. For example, the tokenizer encodes ` GOLD` as ID 162547, outside the draft prefix. A draft cannot propose that token, so the target must supply it. Static merge rank may be a poor fit for workloads with specialized names or repeated identifiers.

## Reproduction

Use the [shortlist setup](../../docs/engine.md#optional-mtp-vocabulary-shortlist) and set `MTP_SHORTLIST` to 0 or 1 when starting the server. Use the same idle cluster and set `BASE` to the server URL without `/v1`.

```bash
args=(--base "$BASE" --context 1048576)
python3 tools/check_nucleus.py "${args[@]}"
python3 tools/bench.py "${args[@]}" --nucleus --sample-seed 41822 --tokens 192 1 2 4 4 2 1 1 2 4 4 2 1
python3 tools/bench.py "${args[@]}" --greedy --tokens 128 1 2 4
python3 tools/bench.py "${args[@]}" --nucleus --sample-seed 66200 --tokens 192 4 4 4 4 4 4
```

For the CUDA checks, run this separately on each stopped Spark with the checkout's `tools/prune` directory and matching runtime artifacts present.

```bash
docker run --rm --network none --gpus all --memory 6g --memory-swap 6g \
  -u "$(id -u):$(id -g)" -v "$PWD/tools/prune:/tools:ro" -v "$PWD/runtime:/runtime:ro" \
  --entrypoint python3 nvcr.io/nvidia/pytorch:26.07-py3 /tools/verify_shortlist.py /runtime
```
