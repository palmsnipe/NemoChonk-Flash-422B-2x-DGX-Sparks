# Four-layer pruning experiment

This branch targets two headless GB10s. Use an isolated checkout with its own runtime. Keep the frozen recipe for rollback. Never combine a server binary, GPU module or manifests from different builds.

## What changes

We take the early-layer narrowing idea from [TTGAI's NemoChonk conversion](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300). This experiment uses a different quantizer and targets the two-Spark engine.

| Raw checkpoint layer | Original channels | Stored channels | Removed per expert |
|---:|---:|---:|---:|
| 5 | 7,168 | 5,376 | 1,792 |
| 12 | 7,168 | 5,632 | 1,536 |
| 16 | 7,168 | 2,560 | 4,608 |
| 21 | 7,168 | 6,400 | 768 |

For each of the 512 experts per layer we inspect the original MXFP4 W1 scale bytes. A channel is eligible only when every block has scale below 2⁻¹⁵ (E8M0 byte below 112). Conversion fails if a width would require dropping another channel. The remaining eligible channels serve as zero padding. We reorder W1 rows and W2 columns together to distribute active channels across 128-way Hadamard groups.

Each pair gets new 3-bit EXL3 mul1 trellises using randomized sign transforms, the [ExLlamaV3 K3 solver](https://github.com/turboderp-org/exllamav3/tree/4a6d9e2255f475bad2dee41a3e07c7e6783f3733) and two alternating diagonal fits. There is no activation calibration or Hessian correction. All other keys come from the original recipe, including MTP. Patch 0022 changes the per-layer dimensions in the shape checks, allocations, loading, placement transfers and projection kernels. The full-width memory budget and launch guards remain in force.

## Build and verify

Use the HF cache on **each** machine with these existing snapshots. Both are read-only inputs.

- [Mistral native MXFP4](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/bc99044e7a0f40f04f349437a65aa4d4677124fc)
- [Mia EXL3](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw/tree/049e2ade35e2faf982ccf68a7064fb4fa31823e9)

On the head, follow the base recipe for local.sh and select max-context. Start from the experimental checkout, with the same absolute path available on the worker. Leave both GPUs idle. These commands create separate overlay files. Keep them outside the original HF snapshots.

```bash
source config.sh
cd tools/prune
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/exp" -w /exp \
  --memory 2350m --memory-swap 2350m --entrypoint bash nvcr.io/nvidia/pytorch:26.07-py3 build.sh
./run codec.py
ssh "$WORKER" "mkdir -p '$PWD'"
rsync -a *.py k3.so run "$WORKER:$PWD/"
```

Run each rank in its own terminal from the head's tools/prune directory. Source the recipe config on the head for WORKER. Use the same container image on both machines. A partial conversion can resume with `--resume` in the same directory and revision. This checks the structure and statistics of each existing file before skipping it.

```bash
./run convert.py 0 && ./run readback.py 0
ssh "$WORKER" "cd '$PWD' && ./run convert.py 1 && ./run readback.py 1"
```

After both finish, stage the 128 shards and their diagnostics. The complete overlay occupies about 11 GiB per machine in addition to the unchanged snapshots. The recipe checks the same file hashes on both ranks.

```bash
cd ../..
source config.sh
mkdir -p runtime/pruned
cp -al tools/prune/rank0/. runtime/pruned/
rsync -a "$WORKER:$PWD/tools/prune/rank1/" runtime/pruned/
python3 tools/prune/summarize.py runtime/pruned
./prepare.sh
./start.sh
```

The readback test reopens every shard and recalculates one sampled expert's output error against the native model using 64 Gaussian inputs. The staging check validates every expert key, shape, dtype, file range and codebook. To test the GPU kernels separately, copy the frozen and rebuilt AllOpt.cubin modules to distinct names in tools/prune and run `./run verify_kernels.py ref.cubin trial.cubin` there. It compares the same tensors at narrow width and with zero padding to 7,168 channels. Only split-K decode allows a relative L2 tolerance of 1e-5.

Stop both experimental ranks with `./stop.sh` from their own checkout before launching the frozen version. The API model ID stays the same for client compatibility. Check the Docker label `nemochonk.recipe` to identify the active checkout.
