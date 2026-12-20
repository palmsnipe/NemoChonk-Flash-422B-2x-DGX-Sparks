#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
rank="${1:?rank required}"
[[ "$rank" == 0 || "$rank" == 1 ]]
name="nemochonk-p24-rank$rank"
if docker inspect "$name" >/dev/null 2>&1; then
  owner=$(docker inspect -f '{{index .Config.Labels "nemochonk.recipe"}}' "$name")
  [[ "$owner" == "$PWD" ]] || { echo "Refusing to stop another deployment: $name" >&2; exit 1; }
  docker stop --time 15 "$name" >/dev/null || true
  docker logs "$name" > "logs/rank$rank-$(date +%Y%m%d-%H%M%S).log" 2>&1 || true
  docker rm "$name" >/dev/null
fi
./memguard.sh stop "$PWD/memguard.pid"
