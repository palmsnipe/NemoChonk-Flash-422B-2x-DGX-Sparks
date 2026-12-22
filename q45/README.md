# Q45 with four fixed 1M slots

Q45 is the default for new installations. Start with the [installation guide](../README.md#install-on-the-head). It uses [Alexbob0 v1.0](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/tree/v1.0/q45) at commit `46f0bfc70d5faff733b2060b7492214d9a886881`. Keep the P25 deployment in a separate checkout because both launchers use the runtime directory. Only one pair of ranks can run at a time.

## Operate from the head

After another service releases both GPUs, run these from the root of the prepared sharded checkout.

```bash
./check.sh
./start.sh
./q45.sh status
docker logs -f nemo-sharded-q45-rank0
```

Run `./stop.sh` to stop both ranks. For worker logs, run `docker logs -f nemo-sharded-q45-rank1` on the worker. The default API uses port 8888, model `NemoChonk-Flash-422B-A24B-Preview`, alias `dgx-spark`. The LAN patch accepts a private IPv4 or loopback bind address. Keep both the API and fabric on trusted networks. The service has no authentication.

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

## Preparation and memory checks

Run `./prepare.sh` from the root on the head with the GPUs free. Repeat after upgrades. Git clones the pinned source into `engine/q45`. The build uses the container’s Zig 0.17.0 and the head’s CUDA 13.0.88 compiler. The installer checks all 222 CUDA executable sections against the upstream fingerprint before installing the module. Host-specific compiler symbol names may differ. Full-file SHA-256 hashes verify the installed binaries during transfer and startup.

The head verifies the pinned Mia snapshot, the three TTGAI shards and the original Mistral draft. It packs the first 65,536 vocabulary rows from the pinned BF16 output shard into MXFP4 on CPU. Each rank gets alternating token IDs. The builder verifies both shortlist hashes, generates the hybrid manifests and transfers only the required files. Keep the configured paths in place because the manifests use absolute paths.

The memory planner and engine include a 10 GiB reserve. The launcher checks 117 GiB available on each host, validates the projected footprint and starts both watchdogs. Keep the watchdogs enabled. The tested profile uses `Q45_CACHE_MIB=2048` and `Q45_CHUNK=6144`. Use only those defaults for the measured configuration.

If the build fails, check the CUDA compiler version, build output and the log under `build/q45.*/ptxas.log`. If verification fails, inspect the named file and revision on the affected host. Existing weights are retained. If a launch fails, inspect `logs/plan`, `logs/guard.log` and both rank logs. A restart requires enough free memory for both ranks.

## Upgrading the original launcher

A checkout prepared before v0.3 with `runtime/q45.sha256` and no `runtime/ENGINE` keeps the original external model directory. The compatibility entry point is `./q45.sh`. To refresh its worker scripts, stop both ranks and run the following from the upgraded checkout.

```bash
source q45/profile.sh
rsync -aR config.sh local.sh memguard.sh q45/{rank,serve,profile}.sh "$WORKER:$PWD/"
./check.sh
./start.sh
```

For managed preparation, use a new checkout instead. Keep the original external tree until all deployments using its model data have been retired.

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

The optional report step needs previously measured P25 and Q45 reference JSONL files under `$Q45_ROOT/runs`. Skip that step on a fresh checkout. See the [measurements and limitations](../benchmarks/q45-sharded/README.md).

### Alexbob0 v1.1 features on eight slots

The port keeps our Q45 CUDA and sampled verification kernels. It brings in
[Alexbob0’s v1.1](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/releases/tag/v1.1)
pixel cache, optional prediction example and paired text snapshots. Rebuild
and deploy matching server, planner and launch scripts on both hosts before
using these features. Never mix ranks from different builds.

* With vision enabled, the gateway reuses a projection when the grid and
  normalized RGB input match exactly. Lossless WebP and PNG can share it.
  Inspect `pixel_hits` at `/vision/status`. The raw file alias index holds
  at most 4,096 hashes and the projection cache remains capped at 1 GiB.
* For targeted greedy edits, [with_prediction](edit.py) can send the original file
  as a draft. It requires temperature zero and thinking off, skips tool
  requests and leaves the model’s verification in charge. Clients have to
  supply this field explicitly.
* Text snapshots are **off by default**. Set `Q45_PERSIST=1` in both
  copies of `local.sh` or on the head for one launch with
  `Q45_PERSIST=1 ./q45.sh start`. Use only with eight 524,288-token slots
  and vision. Each rank writes its half of eligible text prefixes under
  `runtime/sessions/<build-and-manifest-hash>/rankN`. These files contain
  sensitive conversation data and are unencrypted. Use private local disks.
  Each build directory has an 8 GiB quota per rank. A fresh build or
  changed manifest uses a separate directory. Never reuse files with
  replaced weights. Image-bearing prefixes are excluded.
* For this profile the eligible prefix range is 16,384 to 86,016 tokens.
  Two staging banks and scratch use about 975 MiB per rank. The optional
  mode uses two extra recurrent checkpoints per slot in place of five.
  Editing earlier text may require more prefill. KV capacity, projections,
  startup reserve and guards stay unchanged.
* Drain clients and run `./q45.sh stop`. With persistence active, the
  scheduler blocks new admissions during the paired checkpoint. Both
  writers must finish and validate before teardown. If the command fails,
  check both logs and retry once idle. If a stop is interrupted after the
  seal, use `./q45.sh resume` while both ranks are still running.
  An abrupt shutdown cannot guarantee a recent snapshot.
