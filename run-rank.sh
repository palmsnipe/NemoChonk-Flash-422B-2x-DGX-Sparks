#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./config.sh
rank="${1:?rank required}"
budget="${2:?RAM budget in GiB required}"
[[ "$rank" == 0 || "$rank" == 1 ]]
[[ "$SHARED_MTP_DEPTH" =~ ^[0-3]$ ]]
if ! [[ "$budget" =~ ^[0-9]+$ && "$budget" -ge "$MIN_AVAILABLE_GIB" ]]; then
  echo "Rank $rank needs at least $MIN_AVAILABLE_GIB GiB at context $CONTEXT." >&2
  exit 1
fi
if [[ "$rank" == 0 ]]; then
  iface="$HEAD_IFACE"
  hcas="$HEAD_HCAS"
else
  iface="$WORKER_IFACE"
  hcas="$WORKER_HCAS"
fi
manifest="/runtime/rank$rank.json"
mtp_args=(--no-mtp)
mtp_mount=()
if [[ "$MTP" == 1 ]]; then
  manifest="/runtime/rank$rank-native-mtp.json"
  [[ -r "$PWD/mtp-native/native-mtp.safetensors" && -r "$PWD$manifest" ]]
  mtp_args=()
  mtp_mount=(-v "$PWD/mtp-native:/mtp:ro")
else
  [[ "$MTP" == 0 ]]
fi
[[ "$PREFILL_CHUNK" =~ ^(4096|6144|8192|12288)$ && "$PREFILL_CACHE" =~ ^[01]$ ]]
# Preserve legacy Docker identifiers so existing deployments can stop and restart safely.
[[ "$(cat runtime/ENGINE)" == "$ENGINE" ]] || { echo 'Engine mismatch. Rebuild and sync both ranks.' >&2; exit 1; }
# Do not silently accept flags with an older executable.
if ! grep -aqF TF_M5_ADAPTIVE_SHARED runtime/mistral5-server-tp2.dual; then
    echo 'P25 scheduling support missing. Rebuild the engine and sync both ranks.' >&2
    exit 1
fi
if [[ "$PACKET_PIPELINE" == 1 || "$EXPERT_PIPELINE" == 3 || "$PROJECTION_CACHE_MIB" == 6144 ]] && ! grep -aqF TF_M5_PACKET_PIPELINE runtime/mistral5-server-tp2.dual; then
    echo 'Rebuild and sync the P25 server before enabling the new options.' >&2
    exit 1
fi
if [[ "$PROJECTION_PIPELINE" == 1 || "$TRACE_TARGET" == 1 ]] && ! grep -aqF TF_M5_PROJECTION_PIPELINE runtime/mistral5-server-tp2.dual; then
    echo 'Rebuild and sync the P25 server before using projection overlap or target traces.' >&2
    exit 1
fi
if [[ "$SPEC_POLICY" != 0 ]] && ! grep -aqF TF_M5_SPEC_POLICY runtime/mistral5-server-tp2.dual; then
    echo 'Rebuild and sync both ranks before changing speculative verification.' >&2
    exit 1
fi
fast=(-e TF_M5_SPEC_POLICY="$SPEC_POLICY"
      -e TF_M5_PROJECTION_PIPELINE="$PROJECTION_PIPELINE"
      -e TF_M5_TRACE_TARGET="$TRACE_TARGET"
      -e TF_M5_PACKET_PIPELINE="$PACKET_PIPELINE"
      -e TF_M5_EXPERT_PIPELINE="$EXPERT_PIPELINE"
      -e TF_M5_ADAPTIVE_SHARED="$ADAPTIVE_SHARED"
      -e TF_M5_GROUP_KV="$GROUP_KV"
      -e TF_M5_BATCH_VERIFY="$BATCH_VERIFY"
      -e TF_M5_PROFILE_PREFILL="$((2 * P25_PROFILE))"
      -e TF_M5_PROJECTION_CACHE_MIB="$PROJECTION_CACHE_MIB"
      -e TF_M5_SHORTCUT_OVERLAP=3 -e TF_M5_MOE_MXFP8=1 -e TF_M5_WIDE_BF16=1
      -e TF_M5_DSA_TC_FP8=1 -e TF_M5_B1_UNROT=2 -e TF_M5_B1_FUSED_ACT=1
      -e TF_M5_B1_FUSED_AMAX=1 -e TF_M5_B1_AUTOTUNE=1 -e TF_M5_MQA_F16=1
      -e TF_M5_GDP_FUSED=1 -e TF_M5_GDP_WY=1 -e TF_M5_AR_FP8=1
      -e TF_M5_AR2_OVERLAP=0 -e TF_M5_STREAM_PRIO=1
      -e TF_M5_SAMPLED_TOPP_SPEC="$SAMPLED_TOPP_SPEC")
if [[ "$NET_CHANNELS" != auto ]]; then
    fast+=(-e NCCL_NCHANNELS_PER_NET_PEER="$NET_CHANNELS")
fi
name="nemochonk-p24-rank$rank"
./memguard.sh start "$name" "$MEMGUARD_GIB" "$PWD/logs/memguard.log" "$PWD/memguard.pid" 4 "$MEMGUARD_HARD_GIB"
if ! docker run --label "nemochonk.recipe=$PWD" -d --name "$name" --gpus all --network host --ipc host \
    --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$PWD/runtime:/runtime:ro" -v "$HF_REPO:/weights:ro" "${mtp_mount[@]}" \
    -e NCCL_SOCKET_IFNAME="$iface" -e NCCL_IB_HCA="$hcas" \
    -e NCCL_IB_GID_INDEX="$GID_INDEX" -e NCCL_IB_DISABLE=0 -e NCCL_DEBUG=WARN \
    -e TF_ROCE_HCA="$hcas" -e TF_ROCE_GID_INDEX="$GID_INDEX" \
    -e TF_M5_PREFILL_STAGE="$PREFILL_STAGE" \
    -e TF_M5_KV_SHARD="$KV_SHARD" -e TF_M5_HTTP_BIND="$API_HOST" -e TF_M5_ROCE=1 -e TF_M5_INTERLEAVE=1 -e TF_M5_PREFILL_CHUNK="$PREFILL_CHUNK" \
    -e TF_M5_PREFILL_LATENCY="$PREFILL_LATENCY" -e TF_M5_EXACT_PROMPT=1 -e TF_M5_FUSED_ROLLBACK=1 -e TF_M5_DRAFT_CONFIRM=0 -e TF_M5_SHARED_MTP_DEPTH="$SHARED_MTP_DEPTH" \
    -e TF_M5_SHORT_DECODE=1 -e TF_M5_EXL3_PREFILL=1 -e TF_M5_EXL3_PREFILL_MIN_B=256 \
    -e TF_M5_MOE_PREFILL=64 -e TF_M5_REBALANCE=1 -e TF_M5_B1_CACHE="$PREFILL_CACHE" \
    -e TF_M5_DSA_NQ=4 -e TF_M5_DSA_TILE=64 -e TF_M5_DSA_SPLIT=1 \
    "${fast[@]}" -e TF_M5_MQA_PRODUCERS=0 -e TF_M5_ROUTE_TRACE=0 \
    --entrypoint /runtime/mistral5-server-tp2.dual "$IMAGE" \
    "/weights/snapshots/$MODEL_REVISION" /runtime/AllOpt.cubin "$PORT" "$CONTEXT" "$PARALLEL" \
    --tp 2 --rank "$rank" --peer "$HEAD_IP:$PEER_PORT" --tp-backend nccl \
    --manifest "$manifest" "${mtp_args[@]}" --ram-budget-gib "$budget"; then
  ./memguard.sh stop "$PWD/memguard.pid"
  exit 1
fi
