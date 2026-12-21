#!/usr/bin/env bash
# Only derive draft artifacts from the pinned, local Mistral output shard.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./config.sh
shard="$HOME/.cache/huggingface/hub/models--mistralai--NemoChonk-Flash-422B-A24B-Preview/snapshots/bc99044e7a0f40f04f349437a65aa4d4677124fc/consolidated-00013-of-00013.safetensors"
src=$(readlink -e "${NATIVE_OUTPUT_SHARD:-$shard}")
if docker inspect nemochonk-p24-rank0 >/dev/null 2>&1; then
    echo 'Stop the head rank before preparing the shortlist.' >&2
    exit 1
fi
ssh -n -o BatchMode=yes "$WORKER" "cd '$PWD' && test -f .nemochonk-tp2 && ! docker inspect nemochonk-p24-rank1 >/dev/null 2>&1"
echo "97b9152b6ad1a3af80d43fbc2bc3923c4afa15f07c0d80a2ba64942b3b213f37  $src" | sha256sum -c -
docker run --rm --network none --memory 7g --memory-swap 7g --user "$(id -u):$(id -g)" \
    -v "$src:/head.safetensors:ro" -v "$PWD/tools:/tools:ro" -v "$PWD/runtime:/runtime" \
    -e OMP_NUM_THREADS=8 --entrypoint python3 nvcr.io/nvidia/pytorch:26.07-py3 \
    -u /tools/prune/shortlist.py /head.safetensors /runtime
files=(runtime/rank{0,1}-shortlist.json runtime/shortlist-rank{0,1}.safetensors)
sha256sum runtime/rank{0,1}-native-mtp.json "${files[@]}" >runtime/SHORTLIST.sha256
rsync -acR "${files[@]}" runtime/SHORTLIST.sha256 "$WORKER:$PWD/"
ssh -n "$WORKER" "cd '$PWD' && sha256sum -c runtime/SHORTLIST.sha256"
