#!/usr/bin/env bash
# Build an independent module. Leave the measured Q45 AllOpt image intact.
set -euo pipefail
src=$1
out=$2
recipe=$(cd "$(dirname "$0")" && pwd)
test "$(sha256sum "$src" | cut -d' ' -f1)" = 68e0f4331d18a5cd4aca4ab4f854b3295e4ae3875a53aa2e53f4317f47b4935f || {
    echo 'Unexpected Q45 sampler source revision' >&2
    exit 1
}
# Extract only ml5_hash32/u01, cutoff, sampling and parallel verification
# from the exact pinned Alexbob0 Q45 source. Compile the helper before its callers.
{
    printf '%s\n' '#include <cuda_bf16.h>' '#include <stdint.h>'
    sed -n '4,17p;711,817p' "$src"
    sed -n '522,709p;965,1122p' "$src"
} > "$out/sampling.cu"
patch --batch --fuzz=0 "$out/sampling.cu" < "$recipe/sampling.patch"
"${NVCC:-/usr/local/cuda-13.0/bin/nvcc}" -arch=sm_121a -O3 --use_fast_math -DTF_M5_TOPP_EARLY -cubin "$out/sampling.cu" -o "$out/sampling.cubin"
