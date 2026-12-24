#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source q45/profile.sh
[[ -z ${Q45_DEPLOYMENT:-} ]] || { echo 'Run this inside the Q45 deployment.' >&2; exit 1; }
rank=$1
[[ $rank =~ ^[01]$ ]]
name=nemo-sharded-q45-rank$rank
pidfile="$PWD/logs/q45-guard.pid"
model="$Q45_ROOT/manifests/native$rank"
if [[ $rank == 0 ]]; then iface=$HEAD_IFACE; hcas=$HEAD_HCAS; else iface=$WORKER_IFACE; hcas=$WORKER_HCAS; fi
case "$2" in
stop)
    if docker inspect "$name" &>/dev/null; then
        [[ $(docker inspect -f '{{index .Config.Labels "nemochonk.recipe"}}' "$name") == "$PWD" ]]
        docker stop --time 15 "$name"
        docker logs "$name" >"logs/q45-rank$rank-$(date +%Y%m%d-%H%M%S).log" 2>&1
        docker rm "$name"
    fi
    ./memguard.sh stop "$pidfile"
    ;;
check|run)
    sha256sum -c runtime/q45.sha256
    if [[ $Q45_FITQ2 == 1 ]]; then
        [[ $(<runtime/FORMAT) == fitq2 ]]
        sha256sum -c "runtime/assets$rank.sha256"
        # Already hashed the complete rank set at preparation, verify the entry points again.
        (cd "$model"; grep -E '  (manifest.json|params.json|tekken.json)$' weights.sha256 | sha256sum -c -)
    elif [[ -e runtime/FORMAT ]]; then
        echo 'FITQ2 build requires its dedicated profile' >&2; exit 1
    elif [[ -e runtime/ENGINE ]]; then
        # Full weight hashes were checked at preparation. Check the smaller
        # manifests at startup without paging the entire checkpoint back in.
        (cd "$Q45_ROOT"; grep '  manifests/' "$OLDPWD/runtime/assets$rank.sha256" | sha256sum -c -)
        python3 tools/verify.py "$HF_REPO/snapshots/$MODEL_REVISION"
    fi
    if [[ $rank == 0 ]]; then address=$HEAD_IP; else address=${WORKER#*@}; fi
    ip -o -4 addr show dev "$iface" | awk '{print $4}' | cut -d/ -f1 | grep -Fx "$address"
    docker image inspect "$IMAGE" >/dev/null
    [[ -z "$(ss -ltnH "sport = :$PORT or sport = :$PEER_PORT")" ]] || { echo "Serving ports in use"; exit 1; }
    if docker inspect "$name" &>/dev/null; then echo "$name already exists. Stop its owning deployment first." >&2; exit 1; fi
    IFS=, read -ra rails <<< "$hcas"
    [[ ${#rails[@]} == 2 && ${rails[0]} != "${rails[1]}" ]]
    for rail in "${rails[@]}"; do
        grep -q ACTIVE "/sys/class/infiniband/$rail/ports/1/state"
        grep -qi 'RoCE v2' "/sys/class/infiniband/$rail/ports/1/gid_attrs/types/$GID_INDEX"
    done
    if [[ ${Q45_VISION:-0} == 1 ]]; then
        sha256sum -c "runtime/pixtral$rank.sha256"
        [[ -x runtime/pixtral && -z "$(ss -ltnH 'sport = :18888')" && "$PORT" != 18888 ]]
        API_HOST=127.0.0.1
        PORT=18888
    fi
    ./runtime/plan "$model" "$model/manifest.json" "$rank" "$PARALLEL" "$Q45_IDLE" 2>logs/plan
    need=$(awk -v c="$Q45_CHUNK" -v m="$Q45_CACHE_MIB" -v ctx="$CONTEXT" '$1==ctx && $2==c && $3==m {print $4}' logs/plan)
    free=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
    [[ $need =~ ^[0-9]+$ && $free =~ ^[0-9]+$ ]]
    if [[ ${Q45_VISION:-0} == 1 ]]; then
        # Extra allowance for staged weights, context, tiled attention and reader.
        need=$((need + 1792*1024))
    fi
    # Hashing the packed vision weights can briefly depress MemAvailable.
    # Allow it to recover, then enforce the unmodified startup thresholds.
    if [[ $PARALLEL == 8 ]]; then
        for retry in {1..60}; do
            (( free >= MIN_AVAILABLE_GIB*1048576 && free >= need )) && break
            sleep 1
            free=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
            [[ $free =~ ^[0-9]+$ ]] || exit 1
        done
    fi
    echo "Rank $rank needs $need KiB including 10 GiB reserve, available $free KiB"
    (( free >= MIN_AVAILABLE_GIB*1048576 && free >= need )) || exit 1
    [[ $2 == run ]] || exit 0
    budget=$((free/1048576))
    (( budget*1048576 >= need )) || { echo 'Insufficient whole GiB for engine guard' >&2; exit 1; }
    volumes=()
    if [[ $Q45_FITQ2 == 0 ]]; then
        volumes+=(-v "$HF_REPO:$HF_REPO:ro" -v "$Q45_ROOT/models:$Q45_ROOT/models:ro")
    fi
    if [[ $Q45_PERSIST == 1 ]]; then
        # Only mount a private, versioned directory, never the entire cache.
        version=$(sha256sum runtime/{server,AllOpt.cubin} "$model/manifest.json" | sha256sum | cut -c1-32)
        session_dir="$PWD/runtime/sessions/$version/rank$rank"
        umask 077
        mkdir -p "$session_dir"
        [[ $(realpath "$session_dir") == "$session_dir" && -O "$session_dir" && $(stat -c %a "$session_dir") == 700 ]]
        [[ $(findmnt -no FSTYPE -T "$session_dir") =~ ^(ext4|xfs|btrfs)$ ]]
        (( $(df -Pk "$session_dir" | awk 'END{print $4}') >= 9*1048576 ))
        volumes+=(-v "$session_dir:/sessions:rw")
    fi
    ./memguard.sh start "$name" "$MEMGUARD_GIB" "$PWD/logs/guard.log" "$pidfile" 4 "$MEMGUARD_HARD_GIB"
    docker run -d --name "$name" --label "nemochonk.recipe=$PWD" \
      --label "nemochonk.persist=$Q45_PERSIST" -e Q45_IDLE -e Q45_DYNAMIC -e Q45_PERSIST "${volumes[@]}" \
      --network host --gpus all --device /dev/infiniband --cap-add IPC_LOCK \
      --ulimit memlock=-1 --ulimit stack=67108864 --user "$(id -u):$(id -g)" \
      --read-only --tmpfs /tmp:rw,size=256m --shm-size 512m -e HOME=/tmp \
      -e Q45_FITQ2 \
      -v "$model:$model:ro" -v "$PWD/runtime:/runtime:ro" -v "$PWD/q45/serve.sh:/serve.sh:ro" \
      -e NCCL_SOCKET_IFNAME="$iface" -e NCCL_IB_HCA="$hcas" -e NCCL_IB_GID_INDEX="$GID_INDEX" \
      -e MODEL="$model" -e PEER="$HEAD_IP:$PEER_PORT" -e PORT="$PORT" -e RANK="$rank" \
      -e TF_M5_HTTP_BIND="$API_HOST" -e REQUIRED_KIB="$need" -e BUDGET="$budget" \
      -e CONTEXT="$CONTEXT" -e PARALLEL="$PARALLEL" -e Q45_CACHE_MIB="$Q45_CACHE_MIB" -e Q45_CHUNK="$Q45_CHUNK" \
      --entrypoint bash "$IMAGE" /serve.sh
    ;;
*) exit 2 ;;
esac
