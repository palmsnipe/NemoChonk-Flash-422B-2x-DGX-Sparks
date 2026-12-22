#!/usr/bin/env bash
# Compile the sharded v1.0 server from a pinned source tree. Reuse its verified sm_121a module.
set -euo pipefail
cd "$(dirname "$0")/.."
source config.sh
src=${Q45_ROOT:-"$HOME/mistral-5-flash-nemochonk-422b-2x-spark"}
commit=46f0bfc70d5faff733b2060b7492214d9a886881
[[ $(git -C "$src" rev-parse HEAD) == "$commit" ]]
zig=${ZIG:-"$src/.local/zig/zig"}
[[ $("$zig" version) == 0.17.0 ]]
mkdir -p build runtime
dest=$(mktemp -d "$PWD/build/q45.XXXXXXXX")
git -C "$src" archive "$commit" q45/src | tar -xC "$dest"
Z=$dest/q45/src/src/families/mistral5
T=$dest/q45/src/src/core/tokenizer/tekken.zig
cp q45/{plan,geometry}.zig "$Z/"
patch --batch --fuzz=0 "$Z/server.zig" < q45/lan.patch
export ZIG_GLOBAL_CACHE_DIR="$PWD/build/zig-global" ZIG_LOCAL_CACHE_DIR="$dest/cache"
export Q45_TEST_MODEL="$HF_REPO/snapshots/$MODEL_REVISION"
for f in geometry kv_pool sibling server cuda_prefix tp_plan; do
    "$zig" test -j3 -lc --dep tekken -Mroot="$Z/$f.zig" -Mtekken="$T"
done
for f in server plan; do
    "$zig" build-exe -j4 -O ReleaseFast -lc --dep tekken -Mroot="$Z/$f.zig" -Mtekken="$T" -femit-bin="$dest/$f"
done
echo "59104c612b44dcc35b18a129546f420dfa09a4dd8137114c1cab88bf923a8c39  $src/build/AllOpt.cubin" | sha256sum -c -
install -m 755 "$dest"/{server,plan} runtime/
install -m 644 "$src/build/AllOpt.cubin" runtime/
sha256sum runtime/{server,plan,AllOpt.cubin} >runtime/q45.sha256
