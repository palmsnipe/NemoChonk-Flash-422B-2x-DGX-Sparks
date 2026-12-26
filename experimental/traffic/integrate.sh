#!/usr/bin/env bash
set -euo pipefail
dest=${1:?pass the assembled Q45 build directory}
here=$(dirname "$0")
Z=$dest/q45/src/src/families/mistral5
bash "$here/build.sh" "$dest/q45/src/kernels/cuda/mistral5_exl3.cuh" "$dest/traffic"
cp "$dest/traffic/traffic.cubin" "$Z/"
cp "$here/dispatch.zig" "$Z/traffic_dispatch.zig"
patch --batch --fuzz=0 -d "$Z" -p1 < "$here/engine.patch"
