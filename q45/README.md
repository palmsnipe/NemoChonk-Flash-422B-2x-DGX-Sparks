# Q45 with four fixed 1M slots

Q45 is an optional launcher for an existing two-Spark installation. It uses [Alexbob0 v1.0](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/tree/v1.0/q45) at commit `46f0bfc70d5faff733b2060b7492214d9a886881`. Keep the P25 deployment in a separate checkout because both launchers use the runtime directory. Only one pair of ranks can run at a time.

## Operate from the head

After another service releases both GPUs, run these from the root of the prepared sharded checkout.

```bash
./q45.sh check
./q45.sh start
./q45.sh status
docker logs -f nemo-sharded-q45-rank0
```

Run `./q45.sh stop` to stop both ranks. For worker logs, run `docker logs -f nemo-sharded-q45-rank1` on the worker. The default API uses port 8888, model `NemoChonk-Flash-422B-A24B-Preview`, alias `dgx-spark`. The LAN patch accepts a private IPv4 or loopback bind address. Keep both the API and fabric on trusted networks. The service has no authentication.

## What changed

| Setting | Local Q45 reference | Sharded Q45 |
|---|---:|---:|
| Concurrent streams | 4 | 4 |
| KV tokens | 1,048,576 shared | 4,194,304 fixed |
| KV per stream | Up to the available pool | 1,048,576 |
| Sparse KV layers per GPU | 12 | 6 |
| Projection cache per GPU | 6,656 MiB | 2,048 MiB |
| Prefill chunk | 12,256 | 6,144 |
| Extra idle history banks | 4 | 0 |

Both configurations run the same hybrid target and native MTP draft with 32,768 shortlisted rows per rank. The three TTGAI layers replace EXL3 layers 5, 12 and 16. The remaining 33 expert layers use Mia's EXL3 weights. No author-only draft pack is needed in this local installation.

The engine already implements alternating KV ownership, grouped staging and fixed slots. Shared-pool relocation and the optional idle history banks are incompatible with this layout. Live prefix reuse and sibling checkpoint copying stay enabled. Sessions cannot borrow idle capacity. The limit includes input, reasoning and output. The additional idle histories and disk persistence are unavailable here.

## Rebuild on a prepared cluster

This is an integration with the local Q45 installation. It does not provision a fresh weight set. Keep the pinned Q45 checkout at `~/mistral-5-flash-nemochonk-422b-2x-spark` or set `Q45_ROOT` in local.sh. Each host needs its own prepared `manifests/native0` or `manifests/native1`, the referenced model files and the Docker image from this project. The manifest paths are absolute. The head uses the verified CUDA 13.0.88 module in `build/AllOpt.cubin` from that checkout and Zig 0.17.0 from `.local/zig/zig` or `ZIG`. Use matching absolute home directories and passwordless SSH.

1. On the head, use a separate checkout and copy your cluster's local.sh there. Set `PROFILE=max-context` and the appropriate private `API_HOST`. The P25 launcher uses its own runtime and settings.
2. While both ranks are stopped, run `./q45/build.sh`, then `./q45/sync.sh`. The latter creates the worker directory or reuses one marked for this experiment.
3. Run the checks and start commands above. The engine checks a 10 GiB reserve. The host scripts require 117 GiB available, enforce the engine's estimate on each rank, and run the existing watchdogs at 5 GiB for four seconds and 2 GiB for two samples. Lowering these guards is unsafe on GB10.
4. For a controlled experiment, pass `Q45_CACHE_MIB` and `Q45_CHUNK` to the head launcher. The default combination is the tested profile. The planner rejects oversized combinations. Use the same settings when checking and starting.

## Validation

From the sharded repository root, with no other requests and a fresh process, run the suites in order. The capacity case uses the same long document in all four clients with different suffixes.

```bash
source q45/profile.sh
out=$(mktemp -d logs/test.XXXXXXXX)
for suite in compare sample stress; do
    python3 -B q45/bench.py "$Q45_ROOT" "http://$API_HOST:$PORT" "$suite" > "$out/$suite.jsonl" || break
done
python3 -B q45/capacity.py "$Q45_ROOT" "http://$API_HOST:$PORT"
python3 -B q45/report.py "$Q45_ROOT" "$out"
```

The report reads local P25 and Q45 reference results under `$Q45_ROOT/runs`. See the [measurements and limitations](../benchmarks/q45-sharded/README.md).
