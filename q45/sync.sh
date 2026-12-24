#!/usr/bin/env bash
# Transfer only Q45 artifacts and the pinned model files. Exclude HF credentials.
set -euo pipefail
cd "$(dirname "$0")/.."
source q45/profile.sh
[[ -z ${Q45_DEPLOYMENT:-} ]] || { echo 'Run this inside the Q45 deployment.' >&2; exit 1; }
[[ $Q45_ROOT == "$PWD/engine/q45" ]] || { echo 'External model tree. Use a fresh deployment path.' >&2; exit 1; }
remote() { ssh -n -o BatchMode=yes "$WORKER" "set -e; $1"; }
remote "test \$HOME = '$HOME'
test ! -e '$PWD' || test -f '$PWD/.nemochonk-sharded-q45'
if docker inspect nemo-sharded-q45-rank1 >/dev/null 2>&1; then
    test \"\$(docker inspect -f '{{index .Config.Labels \"nemochonk.recipe\"}}' nemo-sharded-q45-rank1)\" != '$PWD'
fi"
if [[ ${1:-} == preflight ]]; then
    if [[ $Q45_FITQ2 == 1 ]]; then
        remote "mkdir -p '$PWD/logs'; touch '$PWD/.nemochonk-sharded-q45'"
    fi
    exit 0
fi
if [[ $(docker inspect -f '{{index .Config.Labels "nemochonk.recipe"}}' nemo-sharded-q45-rank0 2>/dev/null || :) == "$PWD" ]]; then
    echo 'Stop this Q45 deployment before syncing.' >&2; exit 1
fi
fmt='{{.Os}} {{.Architecture}} {{json .RootFS.Layers}} {{json .Config}}'
image=$(docker image inspect --format "$fmt" "$IMAGE")
other=$(remote "docker image inspect --format '$fmt' '$IMAGE' 2>/dev/null || true")
if [[ -z $other ]]; then
    docker save "$IMAGE" | ssh -o BatchMode=yes "$WORKER" docker load
    other=$(remote "docker image inspect --format '$fmt' '$IMAGE'")
fi
[[ $image == "$other" ]] || { echo "Different image on worker. Use a separate IMAGE tag." >&2; exit 1; }
sha256sum -c runtime/q45.sha256
if [[ $Q45_FITQ2 == 1 ]]; then
    [[ $(<runtime/FORMAT) == fitq2 ]]
    remote "mkdir -p '$PWD/logs' '$PWD/runtime'"
    # The worker received its own weight set directly from pack.py.
    rsync -aR config.sh local.sh memguard.sh q45/{rank,serve,profile}.sh \
        runtime/{server,plan,AllOpt.cubin,FORMAT,q45.sha256,pixtral,pixtral1.bin,pixtral1.sha256} "$WORKER:$PWD/"
    (cd engine/q45/manifests/native0 && sha256sum -c weights.sha256)
    sha256sum engine/q45/manifests/native0/weights.sha256 >runtime/assets0.sha256
    remote "cd '$PWD'
    sha256sum -c runtime/q45.sha256
    sha256sum -c runtime/pixtral1.sha256
    (cd engine/q45/manifests/native1 && sha256sum -c weights.sha256)
    sha256sum engine/q45/manifests/native1/weights.sha256 > runtime/assets1.sha256"
    exit 0
fi
remote "mkdir -p '$PWD/logs' '$HF_REPO'; touch '$PWD/.nemochonk-sharded-q45'"
python3 tools/snapshot-files.py "$HF_REPO" >build/files.txt
rsync -a --partial-dir=.rsync-partial --ignore-existing --files-from=build/files.txt "$HF_REPO/" "$WORKER:$HF_REPO/"
# A missing or damaged existing weight fails verification. Never replace it.
rsync -aR --ignore-existing --partial-dir=.rsync-partial \
    engine/q45/models/{native-mtp,shortlist-rank1,ttgai/moe-L05,ttgai/moe-L12,ttgai/moe-L16}.safetensors "$WORKER:$PWD/"
rsync -aR --partial-dir=.rsync-partial config.sh local.sh memguard.sh tools/verify.py \
    q45/{rank,serve,profile}.sh runtime/{server,plan,AllOpt.cubin,checkpoint.json,ENGINE,q45.sha256,assets1.sha256} \
    engine/q45/manifests/native1/{params.json,tekken.json,manifest.json} "$WORKER:$PWD/"
if [[ ${Q45_VISION:-0} == 1 ]]; then
    rsync -aR runtime/{pixtral,pixtral1.bin,pixtral1.sha256} "$WORKER:$PWD/"
fi
remote "cd '$PWD'
sha256sum -c runtime/q45.sha256
python3 tools/verify.py '$HF_REPO/snapshots/$MODEL_REVISION' --full
cd '$Q45_ROOT'
sha256sum -c '$PWD/runtime/assets1.sha256'"
