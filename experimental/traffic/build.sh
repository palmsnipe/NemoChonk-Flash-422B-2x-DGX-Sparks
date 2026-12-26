#!/usr/bin/env bash
set -euo pipefail
src=$(realpath "${1:?pinned mistral5_exl3.cuh}")
dest=$(realpath -m "${2:?build directory}")
mkdir -p "$dest"
cd "$(dirname "$0")"
echo "46a9a9b7eba17dd9a19cbbc37850f2779ce17bc1fe71d26293c3fd3d4a5344d2  $src" | sha256sum -c -
sed '/^\/\/ High-occupancy Self-Resetting/,$d' "$src" > "$dest/helpers.cuh"
echo '}' >> "$dest/helpers.cuh"
"${NVCC:-/usr/local/cuda-13.0/bin/nvcc}" -arch=sm_121a -std=c++17 --use_fast_math -O3 -Xptxas -v -I"$dest" --cubin traffic.cu -o "$dest/traffic.cubin"
