# Q45 checkpoint retention and idle slot selection

The tuned profile uses `Q45_TRIAL=34` and `Q45_REPLAY=51`. This is
[mode 49](../replay/README.md) with two scheduler changes. The smaller
session profiles and the four-slot install keep their original defaults.

* The original policy keeps a 7,168-token grid checkpoint. When a producer
  has waiting peers, the head can retain a later completed 2,048-row
  interleave boundary inside that grid cell. It checks token equality up
  to the common boundary and leaves room for the final control tokens.
  The worker checks the boundary and saves the same position. This
  reuses the first of two existing recurrent checkpoint buffers. The
  second remains available for the end of the prompt.
* Admission stays FIFO and the capacity check runs first. The head scores
  idle destinations against up to seven queued requests. It favors keeping
  a large pending continuation or recent divergent history when a cheaper
  idle destination exists. Live matches stay local. Moving a branch to
  another slot requires the engine's existing validated sibling copy.
  No request can read a sibling's private suffix. This is a preference,
  so a full queue can still evict history.

The serving path keeps eight 524,288-token slots, 4,194,304 total KV
positions, TP2, ten selected experts, a 2,048 MiB projection cache on
each device and Pixtral vision. There is no new persistent tensor pool.
The 117 GiB startup minimum, 10 GiB planner reserve, 1,792 MiB vision
allowance, sustained 5 GiB floor for four seconds and 2 GiB hard floor
remain in place. Neither parked chat history nor unused KV capacity is
reserved for a particular client.

## Two-Spark swarm results

One T3 run per profile, with the same audit project, director prompt
and follow-up instructions. The comparison starts from the previous
experimental deployment (177), which used captured target verification.
Mode 51 keeps entropy-based depth selection and runs the regular verifier.

| First request per specialist | Median TTFT | Last TTFT | Prompt tokens reused | Hit rate | Peak running / decoding |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh, 177 | 54.45 s | 75.97 s | 215,040 / 294,770 | 72.95% | 8 / 5 |
| Fresh, 51 | 41.81 s | 45.83 s | 252,288 / 294,805 | 85.58% | 8 / 7 |
| Warm, 177 | 2.65 s | 5.13 s | 297,400 / 298,663 | 99.58% | 7 / 5 |
| Warm, 51 | 2.09 s | 3.77 s | 296,944 / 298,240 | 99.57% | 7 / 6 |

All seven children used local tools on the first pass and recalled
their results without tools on the second pass. Both directors counted
72 qualifying waves. The first run got all seven assignments right.
On the second run analyst E reported the correct match counts (15, 5,
15) but gave 60 as the denominator. The data gives 15 per build, 45 total.
The director and follow-up repeated the mistake. Six of seven answers
were fully correct. This small audit cannot establish a change in model
quality.

Six specialists started from a sibling in each run. The donor processed
its full input. Each sibling restored 35,840 tokens before and 42,048
after. Five extra input tokens per specialist changed the final slice
from 126 to 131 tokens, crossing the existing 128-row tail threshold.
42,048 is an edit checkpoint. The wall-clock gain cannot be assigned
solely to the new scheduler. Tool timing, prompt text and the graph
setting also varied. Each phase had one additional server response
without a matching Pi response ID, excluded from participant metrics.
The warm pass used the same threads with resident history on each build.

## Reproduction

Build both ranks from the same checkout. Start with the [tuned settings](../../README.md)
on an idle pair. Changing replay mode requires restarting both ranks.
Use mode 49 to disable only the two scheduler changes. Mode 177 enables
the captured verification experiment instead of those two changes.
A fixed seed reproduces the random draws for a fixed token sequence
and sampling configuration. Different prompts, floating point logits
and tools can still change the answer.

Run `python3 q45/team/fixture.py /path/to/new-directory` and add the
generated project in T3 Code. Use [the director prompt](director.txt)
and then [the follow-up](warm.txt). The fixture reproduces the project
instructions and the five files
`results.csv`, `agents.csv`, `profile.csv`, `isolated.csv` and `screen.csv`
from [v0.10](../v010). Use a Pi director and seven native Pi children
on the same model, reasoning off. Each analyst checks one item with a
local tool. The director independently counts eight-client repeat waves
reaching eight active requests. Send a second batch to the same children
asking for their figures again without tools.

| Analyst | Task |
| --- | --- |
| A | Median specialist first token and reused tokens for control and pin |
| B | Last specialist first token and percentage change for controlB and pinB |
| C | Cold 131,072-token prefill rate change from control to paired |
| D | Median eight-client sampled decode at 131,072 tokens for control and depth |
| E | Sum independent repeat matches across widths and the denominator for each of three builds |
| F | Rank-zero trunk, draft and head latency at 131,072 with eight greedy clients |
| G | Probe count, fallback count, proxy matches and mean survivor fraction |

Match the Pi response IDs to server timing records. Cross-check the prompt
and reuse counters against Pi usage. Sample the health endpoint every
250 ms. [Swarm data](swarm.csv) contains the first request per participant,
the number of calls each made and the peak counts for the whole phase.
TTFT includes scheduling. Reuse is the ratio of summed cached to summed
input tokens. The director starts before delegation and is excluded from
the specialist latency and reuse figures.

For the controlled check, run on an otherwise idle pair. These tests
displace volatile histories. Save output in a new directory for each test.

```bash
source q45/profile.sh
url="http://$API_HOST:$PORT"
python3 -B q45/team/boundary.py "$Q45_ROOT" "$url"
```

## Replay and throughput

For a comparison with fewer variables, we also measured mode 49
against mode 51 on the same hardware. Both use coupled sampling,
canonical suffixes, the entropy controller and the same verifier.
Median aggregate decode rates for three warm eight-stream waves are
shown in tokens per second. Small changes can reflect run variation.

| Workload | 49 | 51 | Change |
| --- | ---: | ---: | ---: |
| Greedy archive code | 140.50 | 144.02 | +2.5% |
| Sampled archive code | 127.61 | 127.43 | −0.1% |
| High entropy | 132.97 | 131.60 | −1.0% |
| Sustained Python | 115.26 | 117.92 | +2.3% |

[Per-wave results](paired.csv) include acceptance counts and warm hits.
To repeat, collect the same [coding workloads](../code/README.md)
and [width tests](../verify/README.md) for both modes. For each label,
save the probe with the grid workload as `LABEL.jsonl`, the sustained
test as `LABEL-long.jsonl` and the trace as `LABEL-trace.jsonl`.
Then run the three reports on the same directory.

```bash
python3 -B q45/code/report.py logs control candidate
python3 -B q45/verify/report.py logs control candidate
python3 -B q45/team/compare.py logs control candidate
```

All 393 input and output fingerprint pairs, finish reasons and output
lengths matched the mode 49 control. This includes 277 probe responses,
32 longer coding responses and 84 [width-test responses](widths.csv),
including priming and repeated requests. The 128 donor probes and 19
regrouped checks are subsets of these workloads. Matching output is
evidence of replay consistency, not a general correctness score.

The additional live checks passed eight concurrent digit questions,
15 reasoning checks, JPEG, WebP, PNG and an image-derived tool call.

## Isolating the new policy

We ran `boundary.py` on 5cda63b. Two fixed-seed requests share a long
archive followed by distinct private suffixes. With no peer waiting,
the producer kept a 21,504-token grid checkpoint. The next branch used
a different slot and the original prompt retried with a full
27,593/27,593 hit. With both inputs arriving together after rotating the
slots, one cold producer served a **25,600-token** checkpoint to its
peer. This saved 4,096 additional tokens of prefill. Both 48-token
outputs matched their sequential counterparts. These are checkpoint
counts, since changing arrival order also changes scheduling delays.

Available memory sampled every two seconds during the swarm and replay
tests stayed above 6.38 GiB on the head and 6.92 GiB on the worker.
The launch margin on the head was narrow. We did not fill all four
million KV positions in this test.
### Checking the watchdogs

We ran the first candidate benchmark through a temporary user service.
Its control group stopped the head's detached memory watchdog when the
launcher exited. The settings stayed at their configured values, but
the external head guard was absent for part of testing. We restored it
and ran the audit again with both watchdog processes verified.

Use the normal `./start.sh` from a login shell. Avoid wrapping the
launcher in a transient service that cleans up the entire control
group on exit. On each machine, from the prepared deployment, check
the running process after the launcher exits and again from a new
SSH session before putting the server under load.

```bash
ps -p "$(cat logs/q45-guard.pid)" -o pid,etime,args
tail -n 1 logs/guard.log
```

Expect the correct rank container, a 5 GiB floor, four-second hold
and 2 GiB hard limit. The launch log alone only records startup.

### Repeat with both watchdogs verified

On the same TP2 server, a fresh director delegated the seven audit
tasks again. Both ranks retained the same watchdog PID before and
after the test. The runtime guard checks and thresholds stayed enabled.

| Mode 51 repeat | Median specialist TTFT | Last TTFT | Reused tokens | Hit rate |
| --- | ---: | ---: | ---: | ---: |
| Fresh | 33.71 s | 39.72 s | 252,224 / 294,791 | 85.56% |
| Same-thread follow-up | 3.83 s | 6.70 s | 294,272 / 297,554 | 98.90% |

The [individual requests](watched.csv) show that the first round
reached eight active requests and seven simultaneous decoders.
Five peers restored 42,048 tokens and one used the 41,984-token
interleave checkpoint. All seven follow-ups reused history, but six
restored 41,984 tokens and processed more of the private suffix.
Follow-up medians were 2.09 s and 3.83 s across the two candidate
runs, spanning the 2.65 s control. There is no consistent warm latency
win. The same incorrect denominator appeared in this repeat.

The guarded boundary repeat again restored 21,504 tokens for the
sequential branch, 25,600 with a waiting peer and 27,593 for the
original retry. Both generated outputs matched. During the monitored
repeat and boundary check the lowest sampled available memory was
6.46 GiB on rank zero and 6.98 GiB on rank one.
