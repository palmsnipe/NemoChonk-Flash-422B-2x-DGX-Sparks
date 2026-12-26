#!/usr/bin/env bash
set -euo pipefail
dest=${1:?pass the assembled Q45 build directory}
here=$(dirname "$0")
Z=$dest/q45/src/src/families/mistral5
bash "$here/build.sh" "$dest/q45/src/kernels/cuda/mistral5_exl3.cuh" "$dest/w2"
cp "$dest/w2/w2.cubin" "$Z/"
cp "$here/dispatch.zig" "$Z/w2_dispatch.zig"
patch --batch --fuzz=0 -d "$Z" -p1 < "$here/engine.patch"
