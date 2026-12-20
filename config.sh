# Shared defaults. Keep host-specific values in local.sh.
PORT=8888
PEER_PORT=29500
IMAGE=nemochonk-p24:cuda13
API_HOST=127.0.0.1
GID_INDEX=3
[[ -r ./local.sh ]] || { echo 'Copy local.sh.example to local.sh and configure your cluster first.' >&2; exit 1; }
source ./local.sh
# Named profiles own the slot geometry. Keep old local.sh files working when
# no profile is specified. Never expand an unsharded pool to 4M tokens.
case "${PROFILE:-}" in
    standard) KV_SHARD=0; CONTEXT=524288 ;;
    performance) KV_SHARD=1; CONTEXT=524288 ;;
    max-context) KV_SHARD=1; CONTEXT=1048576 ;;
    "")
        CONTEXT=${CONTEXT:-524288}
        KV_SHARD=${KV_SHARD:-0}
        PREFILL_LATENCY=${PREFILL_LATENCY:-0}
        PREFILL_STAGE=${PREFILL_STAGE:-0}
        ;;
    *) echo 'PROFILE must be standard, performance or max-context.' >&2; return 1 ;;
esac
PREFILL_LATENCY=${PREFILL_LATENCY:-$KV_SHARD}
PREFILL_STAGE=${PREFILL_STAGE:-$KV_SHARD}
if [[ "$PREFILL_STAGE" != 0 && ( "$PREFILL_STAGE" != 1 || "$KV_SHARD" != 1 ) ]]; then
    echo 'PREFILL_STAGE must be 0 or 1. Staging requires KV_SHARD=1.' >&2
    return 1
fi
case "$KV_SHARD:$CONTEXT" in
  0:524288) MIN_AVAILABLE_GIB=109 ;;
  0:622592|1:524288|1:622592|1:1048576) MIN_AVAILABLE_GIB=117 ;;
  *) echo 'Invalid profile. 1048576 tokens require KV_SHARD=1.' >&2; return 1 ;;
esac
PARALLEL=4
MODEL_REVISION=049e2ade35e2faf982ccf68a7064fb4fa31823e9
HF_REPO="$HOME/.cache/huggingface/hub/models--Mia-AiLab--NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw"
MEMGUARD_GIB=5
MEMGUARD_HARD_GIB=2
MTP=1
SHARED_MTP_DEPTH=2
PREFILL_CHUNK=6144
ENGINE=${ENGINE:-p25}
if [[ "$ENGINE" != p25 || "${MTP_SINGLE_GRAPH:-0}" != 0 ]]; then
    echo 'This recipe supports P25 only. Remove legacy ENGINE and MTP_SINGLE_GRAPH settings.' >&2
    return 1
fi
PREFILL_CACHE=1
if [[ "${PROFILE:-}" == performance ]]; then
    PROJECTION_CACHE_MIB=${PROJECTION_CACHE_MIB-2048}
else
    PROJECTION_CACHE_MIB=${PROJECTION_CACHE_MIB-1024}
fi
case "$PROJECTION_CACHE_MIB" in
    1024|1536|2048) ;;
    6144) [[ "$KV_SHARD:$CONTEXT" == 1:524288 ]] || { echo '6 GiB requires the sharded 512K profile.' >&2; return 1; } ;;
    *) echo 'Invalid projection cache size.' >&2; return 1 ;;
esac
GROUP_KV=${GROUP_KV:-$PREFILL_STAGE}
if [[ ! "$GROUP_KV" =~ ^[01]$ || ( "$GROUP_KV" == 1 && "$PREFILL_STAGE" != 1 ) ]]; then
    echo 'GROUP_KV must be 0 or 1. Grouped transfers require PREFILL_STAGE=1.' >&2
    return 1
fi
# 0 = original join, 1 = late join, 2 = split exchange, 3 = earlier GDP fork and join after shared W1.
EXPERT_PIPELINE=${EXPERT_PIPELINE:-0}
ADAPTIVE_SHARED=${ADAPTIVE_SHARED:-0}
[[ "$EXPERT_PIPELINE" =~ ^[0123]$ ]] || { echo 'EXPERT_PIPELINE must be 0, 1, 2 or 3.' >&2; return 1; }
[[ "$ADAPTIVE_SHARED" =~ ^[01]$ ]] || { echo 'ADAPTIVE_SHARED must be 0 or 1.' >&2; return 1; }
# Use auto by default so NCCL picks its own network channel count.
NET_CHANNELS=${NET_CHANNELS:-auto}
case "$NET_CHANNELS" in
    auto|4|8) ;;
    *) echo 'NET_CHANNELS must be auto, 4 or 8.' >&2; return 1 ;;
esac
PACKET_PIPELINE=${PACKET_PIPELINE:-0}
[[ "$PACKET_PIPELINE" =~ ^[01]$ ]] || { echo 'PACKET_PIPELINE must be 0 or 1.' >&2; return 1; }
BATCH_VERIFY=${BATCH_VERIFY:-1}
# 0 legacy, 1 parallel rejection, 2 also use three solo sampled drafts.
SPEC_POLICY=${SPEC_POLICY:-0}
[[ "$SPEC_POLICY" =~ ^[012]$ ]] || { echo 'SPEC_POLICY must be 0, 1 or 2.' >&2; return 1; }
[[ "$BATCH_VERIFY" =~ ^[01]$ ]] || { echo 'BATCH_VERIFY must be 0 or 1.' >&2; return 1; }
PROJECTION_PIPELINE=${PROJECTION_PIPELINE:-0}
TRACE_TARGET=${TRACE_TARGET:-0}
[[ "$PROJECTION_PIPELINE" =~ ^[01]$ && "$TRACE_TARGET" =~ ^[01]$ ]] || { echo 'Projection pipeline and target trace require 0 or 1.' >&2; return 1; }
P25_PROFILE=${P25_PROFILE:-0}
[[ "$TRACE_TARGET" == 0 || "$P25_PROFILE" == 1 ]] || { echo 'TRACE_TARGET requires P25_PROFILE=1.' >&2; return 1; }
[[ "$P25_PROFILE" =~ ^[01]$ ]] || { echo 'P25_PROFILE must be 0 or 1.' >&2; return 1; }
SAMPLED_TOPP_SPEC=${SAMPLED_TOPP_SPEC:-1}
[[ "$SAMPLED_TOPP_SPEC" =~ ^[01]$ ]] || return 1
[[ "$PWD" =~ ^/[a-zA-Z0-9_.\/-]+$ && "$WORKER" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*@[0-9.]+$ ]]
[[ "$IMAGE" =~ ^[a-zA-Z0-9][a-zA-Z0-9./:_-]*$ && "$HOME" =~ ^/[a-zA-Z0-9_.\/-]+$ ]]
[[ "$PREFILL_LATENCY" =~ ^[01]$ && "$GID_INDEX" =~ ^[0-9]+$ ]]
: "${HEAD_IFACE:?}" "${HEAD_HCAS:?}" "${WORKER_IFACE:?}" "${WORKER_HCAS:?}"
python3 - "$HEAD_IP" "${WORKER#*@}" "$API_HOST" "$PORT" "$PEER_PORT" <<'PY'
import sys,ipaddress as ip
head,peer,api=map(ip.IPv4Address,sys.argv[1:4])
nets=[ip.ip_network(n) for n in ('10.0.0.0/8','172.16.0.0/12','192.168.0.0/16')]
def lan(addr):return any(addr in n for n in nets)
if head==peer or not lan(head) or not lan(peer) or not (lan(api) or api.is_loopback):
    sys.exit("Use distinct private IPv4 fabric addresses and a loopback or private LAN API address.")
ports=sys.argv[4:]
if len(set(ports))!=2 or any(not x.isdecimal() or not 1024<=int(x)<=65535 for x in ports):
    sys.exit("Set distinct unprivileged TCP ports.")
PY
