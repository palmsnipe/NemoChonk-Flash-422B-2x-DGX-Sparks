#!/usr/bin/env bash
# Build a fresh, isolated tree. Never reset an existing engine checkout.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./config.sh
if [[ "$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/runtime"}}{{.Source}}{{end}}{{end}}' nemochonk-p24-rank0 2>/dev/null || true)" == "$PWD/runtime" ]]; then
    echo 'Build only with this deployment stopped.' >&2
    exit 1
fi
# Keep ABI-matched Zig and CUDA changes together in a single build.
case "$ENGINE:${MTP_SINGLE_GRAPH:-0}" in
    p25:0) patch_list=("$PWD"/patches/p25/*.patch); builder=p25/rebuild.sh ;;
    p24:0) patch_list=("$PWD"/patches/*.patch); builder=dual24/rebuild.sh ;;
    p24:1) patch_list=("$PWD"/patches/*.patch "$PWD/patches/optional/0005-single-graph-mtp-gdp.patch"); builder=dual24/rebuild.sh ;;
    *) echo 'MTP_SINGLE_GRAPH=1 requires ENGINE=p24.' >&2; exit 1 ;;
esac
upstream=https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark.git
pin=c37230ecdecabd834ff196c5a41b787caee57e8b
p25_pin=2636cf95f71efe5b12626c76ec565d8f9774d731
if [[ "$ENGINE" == p25 ]]; then pin=$p25_pin; fi
mkdir -p build runtime logs
dest=$(mktemp -d "$PWD/build/$ENGINE.XXXXXXXX")
echo "Build tree $dest"
git init -q "$dest"
git -C "$dest" fetch --depth=1 "$upstream" "$pin"
git -C "$dest" checkout -q --detach FETCH_HEAD
[[ "$(git -C "$dest" rev-parse HEAD)" == "$pin" ]]
for p in "${patch_list[@]}"; do
    git -C "$dest" apply --check "$p"
    git -C "$dest" apply "$p"
done
git -C "$dest" diff --check
docker run --rm --network none --user "$(id -u):$(id -g)" --memory 1536m --memory-swap 1536m \
    --entrypoint /bin/bash -v "$dest:/src" -w /src -e ZIG=/opt/zig/zig \
    "$IMAGE" "$builder"
out=("$dest"/replay-$ENGINE.*)
[[ ${#out[@]} == 1 ]]
install -m 755 "${out[0]}/"{mistral5-server-tp2.dual,check-manifest} runtime/
install -m 644 "${out[0]}/AllOpt.cubin" runtime/
cp "$dest"/tools/prepare.py runtime/
cp "$dest"/tools/checkpoint.json runtime/
echo "$ENGINE" > runtime/ENGINE
sha256sum runtime/{ENGINE,AllOpt.cubin,mistral5-server-tp2.dual,check-manifest} > runtime/SHA256SUMS
