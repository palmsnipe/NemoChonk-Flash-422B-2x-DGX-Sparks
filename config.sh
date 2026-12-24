# Shared defaults. Keep host-specific values in local.sh.
PORT=8888
PEER_PORT=29500
IMAGE=nemochonk-p24:cuda13
API_HOST=127.0.0.1
GID_INDEX=3
[[ -r ./local.sh ]] || { echo 'Copy local.sh.example to local.sh and configure your cluster first.' >&2; exit 1; }
source ./local.sh
Q45_FITQ2=${Q45_FITQ2:-0}
[[ $Q45_FITQ2 =~ ^[01]$ ]] || return 1
export Q45_FITQ2
# Never overwrite a previously prepared engine with the other ABI.
# A P25 checkout can point its control commands at a separate, prepared
# Q45 checkout on the head. ENGINE=p25 still selects its own runtime.
runtime_dir=runtime
if [[ -n ${Q45_DEPLOYMENT:-} && ${ENGINE:-q45} == q45 ]]; then
    if [[ ! $Q45_DEPLOYMENT =~ ^/[a-zA-Z0-9_./-]+$ || ! -x $Q45_DEPLOYMENT/q45.sh ||
          ! -s $Q45_DEPLOYMENT/runtime/q45.sha256 || $Q45_DEPLOYMENT -ef . ]]; then
        echo 'Q45_DEPLOYMENT must point to a separate, prepared Q45 checkout.' >&2
        return 1
    fi
    runtime_dir=$Q45_DEPLOYMENT/runtime
    ENGINE=q45
fi
installed=
if [[ -s $runtime_dir/ENGINE ]]; then
    installed=$(<"$runtime_dir/ENGINE")
    [[ $installed == p25 || $installed == q45 ]] || { echo 'Unknown runtime/ENGINE' >&2; return 1; }
elif [[ -s $runtime_dir/q45.sha256 ]]; then
    installed=q45
fi
ENGINE=${ENGINE:-${installed:-q45}}
if [[ $ENGINE != p25 && $ENGINE != q45 ]] || [[ -n $installed && $installed != "$ENGINE" ]]; then
    echo 'Choose q45 or p25 in a separate checkout for each engine.' >&2; return 1
fi
export ENGINE
if [[ $ENGINE == q45 ]]; then
    PROFILE=${PROFILE:-max-context}
    if [[ $PROFILE != max-context || ${CONTEXT:-${Q45_CONTEXT:-1048576}} != "${Q45_CONTEXT:-1048576}" || ${KV_SHARD:-1} != 1 ||
          ${PREFILL_STAGE:-1} != 1 || ${GROUP_KV:-1} != 1 || ${PREFILL_LATENCY:-1} != 1 ]]; then
        echo 'Q45 requires sharded max-context. Use ENGINE=p25 for legacy profiles.' >&2; return 1
    fi
    if [[ -n ${PROJECTION_CACHE_MIB+x} && $PROJECTION_CACHE_MIB != "${Q45_CACHE_MIB:-2048}" ]]; then
        echo 'Use Q45_CACHE_MIB for Q45 or ENGINE=p25 for legacy settings.' >&2; return 1
    fi
fi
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
if [[ "${MTP_SINGLE_GRAPH:-0}" != 0 ]]; then
    echo 'Remove the retired MTP_SINGLE_GRAPH setting.' >&2
    return 1
fi
PREFILL_CACHE=1
if [[ $ENGINE == q45 ]]; then
    SHARED_MTP_DEPTH=3
    PROJECTION_CACHE_MIB=${Q45_CACHE_MIB:-2048}
    PREFILL_CHUNK=${Q45_CHUNK:-6144}
    # Experimental fixed slots. Both ranks read this from the identical local.sh.
    case "${Q45_SLOTS:-4}:${Q45_CONTEXT:-1048576}" in
        4:1048576) ;;
        8:393216|8:524288)
            if [[ $Q45_FITQ2 == 1 ]]; then
                [[ ${Q45_VISION:-0} == 1 && $Q45_CONTEXT == 524288 && $PROJECTION_CACHE_MIB == 0 && $PREFILL_CHUNK == 4096 ]] || return 1
            else
            [[ ${Q45_VISION:-0} == 1 && $PROJECTION_CACHE_MIB == 2048 && ( $PREFILL_CHUNK == 6144 || $PREFILL_CHUNK == 7168 ) ]] || {
                echo "Eight slots require vision, 2048 MiB projections and 6144 or 7168 prefill." >&2; return 1;
            }
            fi
            PARALLEL=8
            CONTEXT=$Q45_CONTEXT
            ;;
        *) echo "Unsupported Q45 slot count or context" >&2; return 1 ;;
    esac
elif [[ "${PROFILE:-}" == performance ]]; then
    PROJECTION_CACHE_MIB=${PROJECTION_CACHE_MIB-2048}
else
    PROJECTION_CACHE_MIB=${PROJECTION_CACHE_MIB-1024}
fi
if [[ $Q45_FITQ2 == 1 ]]; then
    [[ $ENGINE == q45 && $PARALLEL == 8 && $CONTEXT == 524288 && -z ${Q45_DEPLOYMENT:-} ]] || return 1
fi
case "$PROJECTION_CACHE_MIB" in
    0) [[ $Q45_FITQ2 == 1 ]] || return 1 ;;
    1024|1536|2048) ;;
    2560|3072|4096) [[ $ENGINE == q45 ]] || return 1 ;;
    6144) [[ "$KV_SHARD:$CONTEXT" == 1:524288 ]] || { echo '6 GiB requires the sharded 512K profile.' >&2; return 1; } ;;
    *) echo 'Invalid projection cache size.' >&2; return 1 ;;
esac
GROUP_KV=${GROUP_KV:-$PREFILL_STAGE}
if [[ ! "$GROUP_KV" =~ ^[01]$ || ( "$GROUP_KV" == 1 && "$PREFILL_STAGE" != 1 ) ]]; then
    echo 'GROUP_KV must be 0 or 1. Grouped transfers require PREFILL_STAGE=1.' >&2
    return 1
fi
# Keep saved configurations with the old defaults working. Refuse an
# enabled experiment instead of silently launching with different settings.
for flag in EXPERT_PIPELINE ADAPTIVE_SHARED PACKET_PIPELINE SPEC_POLICY PROJECTION_PIPELINE TRACE_TARGET K5_COLUMNS; do
    if [[ ${!flag:-0} != 0 ]]; then
        echo "Remove $flag from local.sh or the environment. The frozen recipe uses the original P25 path." >&2
        return 1
    fi
done
unset flag
if [[ ${BLACKWELL_TRIAL:-off} != off || ${NET_CHANNELS:-auto} != auto ]]; then
    echo 'Remove BLACKWELL_TRIAL and NET_CHANNELS overrides before using the frozen recipe.' >&2
    return 1
fi
BATCH_VERIFY=${BATCH_VERIFY:-1}
[[ "$BATCH_VERIFY" =~ ^[01]$ ]] || { echo 'BATCH_VERIFY must be 0 or 1.' >&2; return 1; }
P25_PROFILE=${P25_PROFILE:-0}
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
