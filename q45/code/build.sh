#!/usr/bin/env bash
set -euo pipefail
src=$1
dest=$2
here=$(cd "$(dirname "$0")" && pwd)
[[ $(sha256sum "$src" | cut -d' ' -f1) == 68e0f4331d18a5cd4aca4ab4f854b3295e4ae3875a53aa2e53f4317f47b4935f ]]
{
    printf '%s\n' '#include <cuda_bf16.h>' '#include <stdint.h>' '#include <math.h>'
    sed -n '4,17p;522,709p' "$src" | sed 's/^__global__ void tf_ml5_sample_topp_bf16/extern "C" __global__ void q45_certified/'
} >"$dest/certified.cu"
patch --batch --fuzz=0 "$dest/certified.cu" <"$here/certified.patch"
"${NVCC:-/usr/local/cuda-13.0/bin/nvcc}" -arch=sm_121a -O3 --use_fast_math -DTF_M5_TOPP_EARLY -cubin "$dest/certified.cu" -o "$dest/certified.cubin"
