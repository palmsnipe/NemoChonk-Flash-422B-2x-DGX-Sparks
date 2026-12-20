#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./config.sh
exec 9>start.lock
flock -n 9
./check.sh
if docker inspect nemochonk-p24-rank0 >/dev/null 2>&1 || ssh -o BatchMode=yes "$WORKER" 'docker inspect nemochonk-p24-rank1 >/dev/null 2>&1'; then
  echo 'Stop existing NemoChonk ranks with ./stop.sh before starting.' >&2
  exit 1
fi
head_free=$(awk '/^MemAvailable:/ {print int($2/1048576)}' /proc/meminfo)
worker_free=$(ssh -o BatchMode=yes "$WORKER" "awk '/^MemAvailable:/ {print int(\$2/1048576)}' /proc/meminfo")
[[ "$head_free" =~ ^[0-9]+$ && "$worker_free" =~ ^[0-9]+$ ]]
budget="$head_free"
if (( worker_free < budget )); then budget="$worker_free"; fi
if (( budget < MIN_AVAILABLE_GIB )); then
  echo "Need at least $MIN_AVAILABLE_GIB GiB available on both nodes (head=$head_free, worker=$worker_free)." >&2
  exit 1
fi
if ss -ltnH "sport = :$PORT or sport = :$PEER_PORT" | grep -q .; then
  echo "An existing service occupies port $PORT or $PEER_PORT; stop it before starting." >&2
  exit 1
fi
echo "Starting $ENGINE: TP=2, $PARALLEL slots, $CONTEXT context each, $budget GiB per-rank budget, 10 GiB boot reserve, KV sharding=$KV_SHARD, prefill staging=$PREFILL_STAGE, MTP=$MTP, shared draft cap=$SHARED_MTP_DEPTH, prefill chunk=$PREFILL_CHUNK, projection cache=$PROJECTION_CACHE_MIB MiB per rank, batch verification=$BATCH_VERIFY, spec policy=$SPEC_POLICY, grouped KV=$GROUP_KV, expert pipeline=$EXPERT_PIPELINE, packet pipeline=$PACKET_PIPELINE, network channels=$NET_CHANNELS, adaptive shared MTP=$ADAPTIVE_SHARED, profiling=$P25_PROFILE, projection pipeline=$PROJECTION_PIPELINE, target trace=$TRACE_TARGET."
success=0
trap 'if (( success == 0 )); then ./stop.sh || true; fi' EXIT
./run-rank.sh 0 "$budget"
ssh -o BatchMode=yes "$WORKER" "PROFILE='${PROFILE:-}' NET_CHANNELS='$NET_CHANNELS' PACKET_PIPELINE='$PACKET_PIPELINE' EXPERT_PIPELINE='$EXPERT_PIPELINE' ADAPTIVE_SHARED='$ADAPTIVE_SHARED' GROUP_KV='$GROUP_KV' BATCH_VERIFY='$BATCH_VERIFY' SPEC_POLICY='$SPEC_POLICY' PROJECTION_PIPELINE='$PROJECTION_PIPELINE' TRACE_TARGET='$TRACE_TARGET' P25_PROFILE='$P25_PROFILE' PROJECTION_CACHE_MIB='$PROJECTION_CACHE_MIB' ENGINE='$ENGINE' SAMPLED_TOPP_SPEC='$SAMPLED_TOPP_SPEC' KV_SHARD='$KV_SHARD' PREFILL_STAGE='$PREFILL_STAGE' CONTEXT='$CONTEXT' PREFILL_LATENCY='$PREFILL_LATENCY' bash '$PWD/run-rank.sh' 1 '$budget'"
for (( attempt=0; attempt<180; attempt++ )); do
  [[ $(docker inspect -f '{{.State.Running}}' nemochonk-p24-rank0) == true ]]
  [[ $(ssh -o BatchMode=yes "$WORKER" "docker inspect -f '{{.State.Running}}' nemochonk-p24-rank1") == true ]]
  if curl --noproxy '*' -fsS --max-time 3 "http://$API_HOST:$PORT/health" 2>/dev/null | python3 tools/health.py --context "$CONTEXT"; then
    echo
    echo "NemoChonk is ready at http://$API_HOST:$PORT/v1"
    success=1
    exit 0
  fi
  sleep 5
done
echo 'Timed out waiting for the model.' >&2
exit 1
