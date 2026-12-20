# Reusing recurrent state after a long prompt edit

The previous [sparse-scoring run](../p25-sparse/README.md#crossing-the-256k-threshold) shared 276,551 tokens with an edited prompt, yet the server could only restore 61,440. KV alone cannot restore the recurrent model state. [Patch 0016](../../patches/p25/0016-rotate-long-prefix-checkpoints.patch) changes where the engine saves that state.

## What changed

Each rank retained 11 extra checkpoints per slot, using 1,302,614,016 bytes across four slots. The policy leaves the independent prompt snapshot and the tool-return checkpoint intact.

- Keep all ten 6,144-token grid points while they fit.
- On longer prompts, retain boundaries 1, 2, 4, 6, 8 and 10. Recycle the other four positions for recent boundaries. After a rewind, fill empty positions before replacing the oldest.
- Only publish a completed prefix. A rewind still discards later states and a cancelled prefill still invalidates the slot.

A tradeoff is that a long session can lose checkpoints at boundaries 3, 5, 7 and 9. Edits near those positions may need up to one extra early chunk. Edits between the early anchors and the recent window can still require substantial replay. The benefit depends on where the tokenized prompts diverge.

## Two-Spark results

The [recorded measurements](measurements.csv) compare `20ea1c7` with `847777c`. Both used the same CUDA module, native MTP, four 1,048,576-token slots and the max-context profile. We measured one run of each case. Timings run from the client request to the first streamed token.

| Case | Fixed grid | Rolling grid | Restored with rolling | Recomputed with rolling |
|---|---:|---:|---:|---:|
| Cold ledger | 143.134 s | 147.228 s | 0 | 276,555 |
| Exact repeat | 9 ms | 14 ms | 276,555 | 0 |
| Edit the last instruction | 116.269 s | 0.476 s | 276,480 | 107 |
| Change the blue code | Unmeasured | 7.880 s | 264,192 | 12,363 |
| Restore the original code | Unmeasured | 7.846 s | 264,192 | 12,363 |

The final instruction edit reduced the time to first token by 99.6% in this case. The cold run took 2.9% longer. The sampled edit streamed 192 tokens at 37.37 tok/s versus 33.85 tok/s before. Sampling variability and a single run limit conclusions about decode speed. The edit is a timing probe. The other four requests check the three retrieved codes, including both directions of the branch change. All four passed.

## Reproduce

Rebuild and sync both ranks. Start an idle max-context server with the standard 6,144-token chunk and a cold prefix cache for the ledger. Run this from the recipe root.

```bash
python3 tools/check_recurrent.py --base http://spark1.local:8888
```

The test uses a deterministic 270K ledger with seed 82737. It checks the current tokenizer and grid layout. Restart with a cold ledger before repeating it. The test suite also covers publication, branch invalidation, tiny checkpoint budgets and the thinking suffix.

All 20 session-isolation outputs passed. The fixed-task score remained 10/12 with the same Python and slice misses. During the live suite, minimum observed available RAM was 6.23 GiB on spark1 and 6.51 GiB on spark2. We retained the 117 GiB preflight minimum, 10 GiB startup reserve, 5 GiB sustained and 2 GiB hard watchdog limits.
