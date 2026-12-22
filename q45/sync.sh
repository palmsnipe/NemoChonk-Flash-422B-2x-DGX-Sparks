#!/usr/bin/env bash
# Sync only the experiment, never the user's P25 runtime or the reference Q45 weights.
set -euo pipefail
cd "$(dirname "$0")/.."
source q45/profile.sh
[[ "$PWD" != "$Q45_ROOT" ]]
if docker inspect nemo-sharded-q45-rank0 &>/dev/null; then
    echo 'Stop the test ranks before syncing.' >&2; exit 1
fi
ssh -n -o BatchMode=yes "$WORKER" "set -e; test \$HOME = '$HOME'
if docker inspect nemo-sharded-q45-rank1 >/dev/null 2>&1; then exit 1; fi
test -s '$Q45_ROOT/manifests/native1/manifest.json'
test ! -e '$PWD' || test -f '$PWD/.nemochonk-sharded-q45'
mkdir -p '$PWD/logs'
touch '$PWD/.nemochonk-sharded-q45'"
rsync -aR config.sh local.sh memguard.sh q45/{rank,serve,profile}.sh \
    runtime/{server,plan,AllOpt.cubin,q45.sha256} "$WORKER:$PWD/"
