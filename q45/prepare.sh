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
./q45/assets.sh
./q45/sync.sh
./q45.sh check
