# Shared defaults. Keep host-specific values in local.sh.
PORT=8888
PEER_PORT=29500
IMAGE=nemochonk-p24:cuda13
API_HOST=127.0.0.1
GID_INDEX=3
[[ -r ./local.sh ]] || { echo 'Copy local.sh.example to local.sh and configure your cluster first.' >&2; exit 1; }
source ./local.sh
PREFILL_LATENCY=${PREFILL_LATENCY:-0}
# Explicit opt-in. Never expand an unsharded pool to 4M tokens.
CONTEXT=${CONTEXT:-524288}
KV_SHARD=${KV_SHARD:-0}
PREFILL_STAGE=${PREFILL_STAGE:-0}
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
case "$ENGINE" in
    p25) PREFILL_CACHE=1 ;;
    p24) PREFILL_CACHE=0 ;;
    *) echo 'ENGINE must be p24 or p25' >&2; return 1 ;;
esac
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
