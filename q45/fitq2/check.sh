#!/bin/bash
set -euo pipefail
# 256 xorshift tiles per encoding. Expected SHA-256 from TensorFold PR 11425.
cd "$(dirname "$0")/../.."
mkdir -p build
/usr/local/cuda/bin/nvcc -O3 -arch=sm_121a q45/fitq2/check.cu -o build/check-fitq
build/check-fitq >build/tiles.bin
python3 - <<'PY'
import hashlib
from pathlib import Path
data=Path('build/tiles.bin').read_bytes()
assert len(data)==3*65536
expected=['34fbdf441716b3c82c141cd6d9e84a7d311984729bdf569d5b9cb09007153374',
          '7c6e451f62e23c4c25d4af4d51cebb0322a25122b18f75ce440932d8bfd4bfba',
          'be7c335ae67f6174274b5279b96172dbd51c64435f5eea4ae46796c92b6bf938']
for i,digest in enumerate(expected):
    if hashlib.sha256(data[i*65536:(i+1)*65536]).hexdigest()!=digest:
        raise SystemExit(f'Failed code {i}')
print('All 768 FITQ2 tiles match reference')
PY
