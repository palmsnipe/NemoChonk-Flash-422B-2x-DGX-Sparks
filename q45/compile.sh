#!/usr/bin/env bash
set -euo pipefail
zig=/opt/zig/zig
[[ $("$zig" version) == 0.17.0 ]]
Z=q45/src/src/families/mistral5
T=q45/src/src/core/tokenizer/tekken.zig
export ZIG_GLOBAL_CACHE_DIR="$PWD/global" ZIG_LOCAL_CACHE_DIR="$PWD/cache"
if [[ -f $Z/traffic_dispatch.zig ]]; then "$zig" test -j2 "$Z/traffic_dispatch.zig"; fi
if [[ -f $Z/w2_dispatch.zig ]]; then "$zig" test -j2 "$Z/w2_dispatch.zig"; fi
for f in pipeline serving entropy coupled affinity geometry chat kv_pool sibling retire scheduler server cuda_prefix tp_plan; do
    "$zig" test -j2 -lc --dep tekken -Mroot="$Z/$f.zig" -Mtekken="$T"
done
for f in server plan; do
    "$zig" build-exe -j2 -O ReleaseFast -lc --dep tekken -Mroot="$Z/$f.zig" -Mtekken="$T" -femit-bin="$PWD/$f"
done
