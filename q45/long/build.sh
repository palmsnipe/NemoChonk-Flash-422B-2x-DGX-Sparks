#!/usr/bin/env bash
set -euo pipefail
K=$1
o=$2
here=$(cd "$(dirname "$0")" && pwd)
[[ $(sha256sum "$K/q17_select.cuh" | cut -d' ' -f1) == 4469d99206375d29a2b24fa0c0217cb9f74f478d7e5a1843c80977f99d6eeeaf ]]
[[ $(sha256sum "$K/mistral5_dsa.cuh" | cut -d' ' -f1) == e601b7086de5f97245d383023b54200dc285f7bc7641daba7f1d0800465be7e1 ]]
sed -n '465,469p' "$K/mistral5_dsa.cuh" >"$o/order.cuh"
sed -n '1,178p' "$K/q17_select.cuh" >"$o/finish.cuh"
patch --batch --fuzz=0 "$o/finish.cuh" < "$here/finish.patch"
"${NVCC:-/usr/local/cuda-13.0/bin/nvcc}" -I"$o" -I"$K" -O3 -arch=sm_121a --use_fast_math -cubin "$here/parallel.cu" -o "$o/parallel.cubin"
# Keep the released long-context cubin byte-for-byte identical.
cp "$here/parallel.cu" "$o/medium.cu"
patch --batch --fuzz=0 "$o/medium.cu" < "$here/../v09/medium.patch"
"${NVCC:-/usr/local/cuda-13.0/bin/nvcc}" -I"$o" -I"$K" -O3 -arch=sm_121a --use_fast_math -cubin "$o/medium.cu" -o "$o/medium.cubin"
