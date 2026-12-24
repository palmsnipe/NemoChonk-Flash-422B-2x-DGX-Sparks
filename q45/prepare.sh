#!/usr/bin/env bash
# Provision only this checkout. Use a separate path for a legacy installation.
set -euo pipefail
cd "$(dirname "$0")/.."
source q45/profile.sh
[[ -z ${Q45_DEPLOYMENT:-} ]] || { echo 'Run this inside the Q45 deployment.' >&2; exit 1; }
exec 8>prepare.lock
flock -n 8
if [[ $Q45_ROOT != "$PWD/engine/q45" ]]; then
    echo 'Automated preparation needs a fresh checkout. Leave existing external deployments intact.' >&2
    exit 1
fi
if docker inspect nemo-sharded-q45-rank0 &>/dev/null; then
    echo 'Stop Q45 before preparing another deployment.' >&2; exit 1
fi
bash q45/sync.sh preflight
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    docker build -t "$IMAGE" .
fi
./q45/build.sh
if [[ $Q45_FITQ2 == 1 ]]; then
    : "${FITQ2_BASE:?Set FITQ2_BASE to the prepared native0 architecture and tokenizer directory}"
    source_dir="$HOME/models/hf/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw"
    hf download "Mia-AiLab/${source_dir##*/}" --revision 382e7a98a2a53b4e49c1c2e84782aa638bafaaef --local-dir "$source_dir"
    python3 q45/fitq2/check_plan.py "$source_dir" "$FITQ2_BASE" runtime/plan
    python3 q45/fitq2/pack.py "$source_dir" "$FITQ2_BASE" --worker "$WORKER"
    python3 vision/pack.py "$source_dir/model-00034-of-00036.safetensors"
else
    ./q45/assets.sh
fi
./q45/sync.sh
./q45.sh check
