#!/usr/bin/env bash
# Reuse cached downloads and verify the exact EXL3, MXFP4 and draft inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
source q45/profile.sh
[[ -z ${Q45_DEPLOYMENT:-} ]] || { echo 'Run this inside the Q45 deployment.' >&2; exit 1; }
[[ $Q45_ROOT == "$PWD/engine/q45" && -f runtime/ENGINE ]]
hf=${HF_CLI:-hf}
if [[ $hf == hf && -x $HOME/.local/bin/hf ]] && ! command -v hf >/dev/null; then
    hf="$HOME/.local/bin/hf"
fi
export HF_CLI="$hf"
hub=$HOME/.cache/huggingface/hub
model="$HF_REPO/snapshots/$MODEL_REVISION"
if ! python3 tools/verify.py "$model"; then ./download.sh; fi
python3 tools/verify.py "$model" --full
models=$Q45_ROOT/models
mkdir -p "$models/ttgai"
for layer in 05 12 16; do
    file=moe-L$layer.safetensors
    if [[ ! -e $models/ttgai/$file ]]; then
        "$hf" download TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300 "$file" \
          --revision ad015955e04c32b54ed38f74f515667fb73bdd0e --local-dir "$models/ttgai"
    fi
done
if [[ ! -e $models/native-mtp.safetensors ]]; then
    if [[ ! -e mtp-native/native-mtp.safetensors ]]; then python3 mtp-native/extract-head.py; fi
    ln mtp-native/native-mtp.safetensors "$models/native-mtp.safetensors"
fi
(cd "$models" && sha256sum -c "$OLDPWD/mtp-native/SHA256SUMS")
if [[ ! -e $models/shortlist-rank0.safetensors || ! -e $models/shortlist-rank1.safetensors ]]; then
    repo=mistralai/NemoChonk-Flash-422B-A24B-Preview
    rev=bc99044e7a0f40f04f349437a65aa4d4677124fc
    file=consolidated-00013-of-00013.safetensors
    src=$hub/models--mistralai--NemoChonk-Flash-422B-A24B-Preview/snapshots/$rev/$file
    if [[ ! -f $src ]]; then "$hf" download "$repo" "$file" --revision "$rev" --cache-dir "$hub"; fi
    src=$(readlink -e "$src")
    echo "97b9152b6ad1a3af80d43fbc2bc3923c4afa15f07c0d80a2ba64942b3b213f37  $src" | sha256sum -c -
    temp=$(mktemp -d "$PWD/build/draft.XXXXXXXX")
    docker run --rm --network none --memory 2g --memory-swap 2g --user "$(id -u):$(id -g)" \
        -v "$src:/head.safetensors:ro" -v "$PWD/q45/shortlist.py:/shortlist.py:ro" -v "$temp:/out" \
        -e OMP_NUM_THREADS=4 --entrypoint python3 "$IMAGE" -u /shortlist.py /head.safetensors /out
    for rank in 0 1; do
        file=shortlist-rank$rank.safetensors
        if [[ ! -e $models/$file ]]; then ln "$temp/$file" "$models/$file"; fi
    done
fi
if [[ ${Q45_VISION:-0} == 1 ]]; then
    repo=mistralai/NemoChonk-Flash-422B-A24B-Preview
    rev=bc99044e7a0f40f04f349437a65aa4d4677124fc
    file=consolidated-00013-of-00013.safetensors
    src=$hub/models--mistralai--NemoChonk-Flash-422B-A24B-Preview/snapshots/$rev/$file
    if [[ ! -f $src ]]; then "$hf" download "$repo" "$file" --revision "$rev" --cache-dir "$hub"; fi
    python3 vision/pack.py "$src"
fi
python3 -B q45/manifest.py "$Q45_ROOT" "$model"
for rank in 0 1; do
    (cd "$Q45_ROOT" && sha256sum models/native-mtp.safetensors models/ttgai/moe-L{05,12,16}.safetensors \
      "models/shortlist-rank$rank.safetensors" manifests/native"$rank"/{manifest.json,params.json,tekken.json}) >"runtime/assets$rank.sha256"
done
