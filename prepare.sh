#!/usr/bin/env bash
# Run once on the head. Sync into a new directory on the worker only.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./config.sh
[[ -d runtime/pruned ]] || { echo 'First stage both converted halves under runtime/pruned. See tools/prune/README.md.' >&2; exit 1; }
ssh -o BatchMode=yes "$WORKER" "test \$HOME = '$HOME' && { test ! -e '$PWD' || test -f '$PWD/.nemochonk-tp2'; } && ! docker inspect nemochonk-p24-rank1 >/dev/null 2>&1" || {
    echo "Need passwordless SSH, no existing worker rank and a matching home directory and a recipe directory at $PWD on worker." >&2; exit 1;
}
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    docker build -t "$IMAGE" .
fi
./build.sh
./download.sh
python3 tools/verify.py "$HF_REPO/snapshots/$MODEL_REVISION" --full
if [[ ! -e mtp-native/native-mtp.safetensors ]]; then python3 mtp-native/extract-head.py; fi
(cd mtp-native && sha256sum -c SHA256SUMS)
for i in 0 1; do python3 runtime/prepare.py "$HF_REPO/snapshots/$MODEL_REVISION" "$i" --out runtime; done
python3 mtp-native/stage-manifests.py
python3 tools/prune/stage.py
sha256sum runtime/rank?-native-mtp.json runtime/checkpoint.json runtime/pruned/*.safetensors >>runtime/SHA256SUMS
remote_id=$(ssh "$WORKER" "docker image inspect --format '{{.Os}} {{.Architecture}} {{json .RootFS.Layers}} {{json .Config}}' '$IMAGE' 2>/dev/null || true")
if [[ -z "$remote_id" ]]; then
    docker save "$IMAGE" | ssh "$WORKER" docker load
elif [[ "$remote_id" != "$(docker image inspect --format '{{.Os}} {{.Architecture}} {{json .RootFS.Layers}} {{json .Config}}' "$IMAGE")" ]]; then
    echo "Conflicting worker image tag. Choose a separate IMAGE in local.sh." >&2; exit 1
fi
ssh "$WORKER" "mkdir -p '$PWD/logs' '$HF_REPO' && touch '$PWD/.nemochonk-tp2'"
python3 tools/snapshot-files.py "$HF_REPO" > build/files.txt
rsync -a --partial-dir=.rsync-partial --ignore-existing --files-from=build/files.txt "$HF_REPO/" "$WORKER:$HF_REPO/"
rsync -aR --partial-dir=.rsync-partial config.sh local.sh memguard.sh run-rank.sh stop-rank.sh check.sh tools/verify.py runtime/pruned/*.safetensors runtime/{ENGINE,mistral5-server-tp2.dual,check-manifest,AllOpt.cubin,SHA256SUMS,rank?-native-mtp.json,checkpoint.json} mtp-native/{native-mtp.safetensors,SHA256SUMS} "$WORKER:$PWD/"
ssh "$WORKER" "set -e; cd '$PWD'; (cd mtp-native && sha256sum -c SHA256SUMS); python3 tools/verify.py '$HF_REPO/snapshots/$MODEL_REVISION' --full"
if [[ $MTP_SHORTLIST == 1 ]]; then ./prepare-shortlist.sh; fi
./check.sh
