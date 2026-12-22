#!/usr/bin/env bash
# Alexbob0 v1.1 checkpoint protocol, with one-shot gates in the head container.
set -euo pipefail
case "${1:-}" in checkpoint|resume) action=$1 ;; *) exit 64 ;; esac
head=nemo-sharded-q45-rank0
[[ $(docker inspect -f '{{index .Config.Labels "nemochonk.recipe"}}' "$head") == "$PWD" ]]
gate=/tmp/q60-$action.once
docker exec "$head" sh -c 'umask 077; set -C; : >"$1"' sh "$gate"
trap 'docker exec "$head" rm -f -- "$gate" >/dev/null 2>&1 || :' EXIT
if ! curl --noproxy '*' -fsS --max-time 120 -X POST -d '' "http://127.0.0.1:18888/internal/$action"; then
    echo "Check requests and both rank logs. If admissions remain sealed, run ./q45.sh resume." >&2
    exit 1
fi
echo
