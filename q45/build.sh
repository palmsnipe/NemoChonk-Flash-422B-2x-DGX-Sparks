#!/usr/bin/env bash
# Build from the pinned Q45 sources. No model or GPU access is needed.
set -euo pipefail
cd "$(dirname "$0")/.."
source q45/profile.sh
[[ -z ${Q45_DEPLOYMENT:-} ]] || { echo 'Run this inside the Q45 deployment.' >&2; exit 1; }
if [[ $Q45_ROOT != "$PWD/engine/q45" ]]; then
    echo 'Use a fresh checkout for automated Q45 builds. External Q45_ROOT is for prebuilt deployments.' >&2
    exit 1
fi
if [[ $(docker inspect -f '{{index .Config.Labels "nemochonk.recipe"}}' nemo-sharded-q45-rank0 2>/dev/null || :) == "$PWD" ]]; then
    echo 'Stop this deployment before building.' >&2; exit 1
fi
mkdir -p build runtime logs engine
if [[ ! -e $Q45_ROOT ]]; then
    temp=$(mktemp -d "$PWD/engine/source.XXXXXXXX")
    git init -q "$temp"
    git -C "$temp" fetch --depth=1 https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark.git "$Q45_PIN"
    git -C "$temp" checkout -q --detach FETCH_HEAD
    mv -T "$temp" "$Q45_ROOT"
fi
[[ $(git -C "$Q45_ROOT" rev-parse HEAD) == "$Q45_PIN" ]]
git -C "$Q45_ROOT" diff --exit-code "$Q45_PIN" -- tools q45/src q45/prepare.py
dest=$(mktemp -d "$PWD/build/q45.XXXXXXXX")
git -C "$Q45_ROOT" archive "$Q45_PIN" q45/src | tar -xC "$dest"
Z=$dest/q45/src/src/families/mistral5
cp q45/{plan,geometry}.zig "$Z/"
patch --batch --fuzz=0 "$Z/server.zig" < q45/lan.patch
nvcc=${NVCC:-/usr/local/cuda-13.0/bin/nvcc}
if [[ ${Q45_VISION:-0} == 1 ]]; then
    cp vision/images.zig "$Z/"
    patch --batch --fuzz=0 -d "$Z" -p1 < vision/engine.patch
    "$nvcc" -O3 -arch=sm_121a vision/pixtral.cu -lcublas -Xlinker -rpath \
        -Xlinker "$(dirname "$nvcc")/../lib64" -o "$dest/pixtral"
    install -m 755 "$dest/pixtral" runtime/
fi
patch --batch --fuzz=0 -d "$Z" -p1 < q45/eight.patch
patch --batch --fuzz=0 -d "$Z" -p1 < q45/wide-mtp.patch
patch --batch --fuzz=0 -d "$Z" -p1 < q45/sampled-graph.patch
patch --batch --fuzz=0 -d "$Z" -p1 < q45/draft-tiles.patch
patch --batch --fuzz=0 -d "$Z" -p1 < q45/sampling-engine.patch
patch --batch --fuzz=0 -d "$Z" -p1 < q45/paired.patch
patch --batch --fuzz=0 -d "$Z" -p1 < q45/adaptive.patch
"$nvcc" -V | grep -F 'V13.0.88' || { echo 'Set NVCC to the CUDA 13.0.88 compiler' >&2; exit 1; }
bash q45/build-sampling.sh "$dest/q45/src/kernels/cuda/mistral5_prefill.cuh" "$dest"
cp "$dest/sampling.cubin" "$Z/"
bash q45/long/build.sh "$dest/q45/src/kernels/cuda" "$dest"
patch --batch --fuzz=0 -d "$Z" -p1 < q45/long/engine.patch
patch --batch --fuzz=0 -d "$Z" -p1 < q45/v09/engine.patch
patch --batch --fuzz=0 -d "$Z" -p1 < q45/v010/engine.patch
patch --batch --fuzz=0 -d "$Z" -p1 < q45/replay/engine.patch
"$nvcc" -arch=sm_121a -O3 --use_fast_math -cubin q45/replay/concentration.cu -o "$dest/concentration.cubin"
cp q45/replay/{coupled,entropy}.zig "$dest/concentration.cubin" "$Z/"
patch --batch --fuzz=0 -d "$Z" -p1 < q45/code/engine.patch
patch --batch --fuzz=0 -d "$Z" -p1 < q45/verify/engine.patch
cp q45/team/affinity.zig "$Z/"
patch --batch --fuzz=0 -d "$Z" -p1 < q45/team/engine.patch
bash q45/code/build.sh "$dest/q45/src/kernels/cuda/mistral5_prefill.cuh" "$dest"
cp "$dest/certified.cubin" "$Z/"
case ${Q45_TRAFFIC:-0} in
    0) ;;
    1)
        [[ ${Q45_W2:-0} == 0 ]] || { echo "Choose either Q45_TRAFFIC or Q45_W2" >&2; exit 1; }
        NVCC="$nvcc" bash experimental/traffic/integrate.sh "$dest" ;;
    *) echo 'Q45_TRAFFIC must be 0 or 1' >&2; exit 1 ;;
esac
case ${Q45_W2:-0} in
    0) ;;
    1) NVCC="$nvcc" bash experimental/w2/integrate.sh "$dest" ;;
    *) echo 'Q45_W2 must be 0 or 1' >&2; exit 1 ;;
esac
cp "$dest/medium.cubin" "$dest/parallel.cubin" q45/long/replay.zig "$Z/"
# Alexbob0 v1.0 q45/rebuild.sh settings, with upstream executable-section verification.
(
    cd "$dest"
    "$nvcc" -arch=sm_121a -O3 --use_fast_math -Xptxas=-v \
        -DTF_M5_MQA_PAD -DTF_M5_DSA_SINGLE_PASS -DTF_M5_L2=4 -DTF_M5_GDP_SKIP_LAST -DTF_M5_TOPP_EARLY \
        -cubin q45/src/kernels/cuda/mistral5_ops.cu -o AllOpt.cubin >ptxas.log 2>&1 || { tail -30 ptxas.log; exit 1; }
    # nvcc embeds build-specific symbols in the string table.
    PYTHONPATH="$Q45_ROOT/tools" python3 -B - <<'CHECK'
from pathlib import Path
from q26_elf import fingerprint
if fingerprint(Path('AllOpt.cubin')) != (222, '6d57eb766d0b2f0f4607e3995c9662e84a24f8a8f0479909cce84e6ab78560f9'):
    raise SystemExit('CUDA executable sections differ from Q45 v1.0')
print('All 222 Q45 CUDA executable sections match')
if fingerprint(Path('sampling.cubin')) != (2, '9944e35632495039d4a8c6227bbcd7e5d1f52d91f06a4f89c1a09408cc5b1419'):
    raise SystemExit('CUDA executable sections differ from the tested Q45 sampler')
print('Both local sampling kernels match')
traffic = Path('traffic/traffic.cubin')
if traffic.exists() and fingerprint(traffic) != (12, '622f3cc12c1675b535a1cb02deac61ac117752f1605607eb667152480b321fdc'):
    raise SystemExit('Grouped EXL3 kernels differ from the tested build')
w2 = Path('w2/w2.cubin')
if w2.exists() and fingerprint(w2) != (6, 'aa03ca5bc9d9bfab716780f83a6a48ffc9e99c2a3989e17ef72eb1842ad74d80'):
    raise SystemExit('Grouped W2 kernels differ from the tested build')
if fingerprint(Path('certified.cubin')) != (1, '7dc14152f11585649b9618c5fed961a63244e22c225fe18f0af1bc51ec84c2e4'):
    raise SystemExit('CUDA executable section differs from the tested certified sampler')
if fingerprint(Path('concentration.cubin')) != (1, '5adab5fa0228821680d9d5a90f4490bf225741be63d66924129ce7e54aee95f1'):
    raise SystemExit('Target entropy kernel differs from the tested module')
if fingerprint(Path('parallel.cubin')) != (6, 'e7d27d5d5e67b5debf2b031047b38fe0514fb472ec57caedac81b43b2d0d3a5a'):
    raise SystemExit('Long-context selector differs from the validated Q45 build')
if fingerprint(Path('medium.cubin')) != (6, '7053e71ab8c709a63ffaf2bcb7afde9708e250c9220b03cb6e08cbb74f5efda0'):
    raise SystemExit('Medium selector differs from the validated Q45 build')
print('Long-context CUDA executable sections match')
CHECK
)
docker run --rm --network none --user "$(id -u):$(id -g)" --memory 1536m --memory-swap 1536m \
    --entrypoint /bin/bash -v "$dest:/src" -w /src -v "$PWD/q45/compile.sh:/compile.sh:ro" "$IMAGE" /compile.sh
install -m 755 "$dest"/{server,plan} runtime/
install -m 644 "$dest/AllOpt.cubin" runtime/
cp "$Q45_ROOT/tools/checkpoint.json" runtime/
printf 'q45\n' >runtime/ENGINE
sha256sum runtime/{server,plan,AllOpt.cubin,checkpoint.json,ENGINE} >runtime/q45.sha256
if [[ ${Q45_VISION:-0} == 1 ]]; then
    sha256sum runtime/pixtral >>runtime/q45.sha256
fi
