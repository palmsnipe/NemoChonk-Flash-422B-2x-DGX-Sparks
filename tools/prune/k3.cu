// CUDA bridge to ExLlamaV3's K=3 mul1 Viterbi solver. Tile order matches P25.
#include <cuda_runtime.h>
#include <cstdint>
#include "quant/quantize_tiles_optimized.cuh"

__global__ void pack(const uint16_t *states, uint32_t *out, int tiles) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= 24 * tiles) return;
    int bit = (i % 24) * 32;
    const auto *p = states + (i / 24) * 256 + bit / 3;
    uint64_t w = 0;
    for (int j = 0; j < 12; j++) {
        w = (w << 3) | ((bit / 3 + j < 256) ? p[j] & 7 : 0);
    }
    out[i] = uint32_t(w >> (4 - bit % 3));
}
extern "C" int encode(float *in, float *q, uint32_t *out, uint16_t *states,
                      uint16_t *scratch, int tiles, cudaStream_t stream) {
    constexpr int wave = 96;
    for (int i = 0; i < tiles; i += wave) {
        int n = min(wave, tiles - i);
        quantize_tiles_optimized_kernel<3, 2, 256, true><<<n, 1024, 33472, stream>>>(
            in + 256*i, q + 256*i, states, nullptr, scratch, nullptr, 256);
        pack<<<(24*n + 127)/128, 128, 0, stream>>>(states, out + i * 24, n);
        auto err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    return 0;
}
