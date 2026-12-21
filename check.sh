#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./config.sh
if [[ $# == 0 ]]; then
    # Compare image content. Docker's classic and containerd stores can
    # report different image IDs for the same runtime and layers.
    a=$(sha256sum config.sh local.sh run-rank.sh stop-rank.sh memguard.sh check.sh tools/verify.py runtime/SHA256SUMS mtp-native/SHA256SUMS; docker image inspect --format '{{.Os}} {{.Architecture}} {{json .RootFS.Layers}} {{json .Config}}' "$IMAGE")
    b=$(ssh -o BatchMode=yes "$WORKER" "set -e; cd '$PWD'; sha256sum config.sh local.sh run-rank.sh stop-rank.sh memguard.sh check.sh tools/verify.py runtime/SHA256SUMS mtp-native/SHA256SUMS; docker image inspect --format '{{.Os}} {{.Architecture}} {{json .RootFS.Layers}} {{json .Config}}' '$IMAGE'")
    [[ "$a" == "$b" ]] || { echo "Host artifacts differ. Check both installations." >&2; exit 1; }
    if [[ $MTP_SHORTLIST == 1 ]]; then
        a=$(sha256sum runtime/SHORTLIST.sha256)
        b=$(ssh -o BatchMode=yes "$WORKER" "cd '$PWD' && sha256sum runtime/SHORTLIST.sha256")
        [[ "$a" == "$b" ]] || { echo 'Draft artifacts differ.' >&2; exit 1; }
    fi
    ./check.sh 0
    ssh -o BatchMode=yes "$WORKER" "cd '$PWD' && MTP_SHORTLIST='$MTP_SHORTLIST' ./check.sh 1"
    exit
fi
rank=$1
[[ "$rank" =~ ^[01]$ ]]
mkdir -p logs
sha256sum -c runtime/SHA256SUMS
manifest="/runtime/rank$rank-native-mtp.json"
if [[ $MTP_SHORTLIST == 1 ]]; then
    sha256sum -c runtime/SHORTLIST.sha256
    manifest="/runtime/rank$rank-shortlist.json"
fi
(cd mtp-native && sha256sum -c SHA256SUMS)
if [[ "$rank" == 0 ]]; then iface=$HEAD_IFACE; hcas=$HEAD_HCAS; address=$HEAD_IP
else iface=$WORKER_IFACE; hcas=$WORKER_HCAS; address=${WORKER#*@}; fi
ip -o -4 addr show dev "$iface" | awk '{print $4}' | cut -d/ -f1 | grep -Fx "$address"
IFS=, read -ra rails <<< "$hcas"
[[ ${#rails[@]} == 2 && "${rails[0]}" != "${rails[1]}" ]]
for rail in "${rails[@]}"; do
    grep -q ACTIVE "/sys/class/infiniband/$rail/ports/1/state"
    grep -qi 'RoCE v2' "/sys/class/infiniband/$rail/ports/1/gid_attrs/types/$GID_INDEX"
done
python3 tools/verify.py "$HF_REPO/snapshots/$MODEL_REVISION"
docker run --rm --network none --entrypoint /runtime/check-manifest \
    -v "$PWD/runtime:/runtime:ro" -v "$PWD/mtp-native:/mtp:ro" -v "$HF_REPO:/weights:ro" \
    "$IMAGE" "/weights/snapshots/$MODEL_REVISION" "$manifest" "$rank" 2>&1 | grep 'MTP compatible=true'
