#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./config.sh
./stop-rank.sh 0 &
head_stop=$!
ssh -o BatchMode=yes "$WORKER" "bash '$PWD/stop-rank.sh' 1" &
worker_stop=$!
wait "$head_stop"
wait "$worker_stop"
