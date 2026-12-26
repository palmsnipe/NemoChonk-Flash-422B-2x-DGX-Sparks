# Shared prompt checkpoints in a T3 Code swarm

One Pi director delegated seven read-only CSV analyses to native Pi children on the two DGX Sparks. All used NemoChonk Q45 with reasoning off. The control used the v0.9.0 build (trial 2). The experimental build used trial 34, adding shared checkpoint retention to the same expert overlap and parallel Top-K defaults. All other new experiments stayed disabled.

[Q45 v0.10.0 settings and synthetic tests](../README.md) · [Release overview](../../../README.md)

## First model request per specialist

| Scenario | Build | Median TTFT | Slowest TTFT | Requests with reuse | Reused / input tokens | Cache hit rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fresh | v0.9.0 | 41.13 s | 45.77 s | 6/7 | 252,288 / 294,791 | 85.58% |
| Fresh | Checkpoints | 38.36 s | 42.42 s | 6/7 | 252,288 / 294,791 | 85.58% |
| Resume | v0.9.0 | 130.18 s | 202.41 s | 0/7 | 0 / 376,961 | 0.00% |
| Resume | Checkpoints | 62.80 s | 97.99 s | 6/7 | 215,040 / 377,633 | 56.94% |

TTFT is the time from arrival at TensorFold to its first output token, including scheduling. Cache hit rate is reused prompt tokens divided by all input tokens for that group. It is distinct from the number of positive cache hits. Pi usage counts and TensorFold log counters matched on every included request by completion ID.

## Resumed threads

Each analyst first inspected a different CSV partition. The same director then sent the same seven follow-ups on each server after a cold restart. All seven returned the expected identifiers and final row labels. The previous turn added 672 input tokens across the seven histories in the second run, about 0.18%. The resumed tasks used no tools. No previous server KV state was persisted. Six specialists copied 35,840 tokens each from a sibling during the checkpoint run.

| Analyst | v0.9.0 input | Checkpoint input | v0.9.0 TTFT | Checkpoint TTFT | Checkpoint reused |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 53,635 | 53,733 | 43.31 s | 38.95 s | 0 |
| B | 54,561 | 54,657 | 130.18 s | 97.99 s | 35,840 |
| C | 53,643 | 53,736 | 68.21 s | 46.94 s | 35,840 |
| D | 53,719 | 53,818 | 202.41 s | 92.07 s | 35,840 |
| E | 53,713 | 53,810 | 164.84 s | 62.80 s | 35,840 |
| F | 53,990 | 54,087 | 185.18 s | 71.37 s | 35,840 |
| G | 53,700 | 53,792 | 107.45 s | 57.84 s | 35,840 |

The director went first. Its own cold TTFT increased from 41.21 to 49.82 seconds as its input grew from 90,714 to 109,143 tokens. Its work includes orchestration and notification turns. The full interval between the first logged model request and the last matched response was 267.5 s on v0.9.0 and 169.8 s on trial 34. This interval excludes model startup and is sensitive to the director’s tool choices.

## Fresh threads

Two fresh directors used the same project and delegation prompt. Each analyst ran a local CSV check, then reported the requested figures. Short assignments let the existing server reuse the recent common prefix. The long private partitions in the resumed case would ordinarily displace that earlier checkpoint.

- v0.9.0 tool follow-ups had 7/7 hits, 99.19% token reuse and 0.477 s median TTFT.
- v0.10.0 tool follow-ups had 7/7 hits, 99.14% token reuse and 0.478 s median TTFT.

All seven specialists completed both fresh audits with one tool call each. Analyst E reported the correct counts (15, 5, 15) with the wrong denominator in both runs (45 or 60). The correct denominator is 15 per build. Timing and reuse measurements were computed independently from server records.

## Workload and data

A Pi director used T3 Code’s native asynchronous delegation with seven children in the same checkout. All eight used the local model with reasoning off. Each analyst verified a different measure from the [Q45 test records](../README.md) using a local command. The director checked the number of waves with eight active decoders. Each analyst then read a separate 75-row CSV partition before the restart tests. A cold restart cleared the server cache before each verification. The director asked the same seven threads for their own partition seal and final wave name from history.

The request files use A–G for the seven children and Lead for the director. Times are in seconds. The summary groups each specialist’s first request, tool follow-ups, director requests and all requests. Summed prefill time is a work measure. It can differ from elapsed time. The published files omit prompts, output text, request identifiers and absolute timestamps.

## Scope

Across four trials, 85 assistant requests matched Pi session records. Each server log also ended with a short request without a corresponding Pi session message. Those four trailing requests were excluded.

One live run per configuration and scenario, without randomized order. The measurements describe this project and prompt layout. They do not estimate a general decode speedup. A director waiting on tools can occupy a thread without decoding. No changes were made to global harness settings.

Both ranks retained 8 fixed 524,288-token slots (4,194,304 tokens total), vision, 2,048 MiB of projection cache each, ten routed experts, RAM-only idle banks and 7,168-token chunks. Guards include 117 GiB startup minimum, the planner’s 10 GiB reserve, and the 5 GiB sustained and 2 GiB hard watchdog thresholds.

[Summary data](summary.csv) · [Baseline fresh](v09.csv) · [Checkpoints fresh](pinfresh.csv) · [Baseline resume](v09resume.csv) · [Checkpoints resume](pinresume.csv)
