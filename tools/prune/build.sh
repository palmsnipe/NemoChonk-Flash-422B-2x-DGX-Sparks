#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
pin=4a6d9e2255f475bad2dee41a3e07c7e6783f3733
if [[ ! -d exllamav3 ]]; then
  git init -q exllamav3
  git -C exllamav3 fetch --depth 1 https://github.com/turboderp-org/exllamav3.git "$pin"
  git -C exllamav3 checkout -q --detach FETCH_HEAD
fi
[[ "$(git -C exllamav3 rev-parse HEAD)" == "$pin" ]]
torch_include=$(python3 -c 'import torch; print(torch.__path__[0]+"/include")')
nvcc -std=c++20 -arch=sm_121a --shared -Xcompiler=-fPIC -O3 -I"$torch_include" -Iexllamav3/exllamav3/exllamav3_ext k3.cu -o k3.so
