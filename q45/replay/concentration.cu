#include <cuda_bf16.h>
#include <stdint.h>

#include <math.h>
// One committed target distribution per active stream. The remaining verification
// rows may be discarded. This signal never influences logits or token selection.
static __device__ __forceinline__ void q45_insert(float (&x)[4], float v) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float bigger = fmaxf(v, x[i]);
        v = fminf(v, x[i]);
        x[i] = bigger;
    }
}

extern "C" __global__ void q45_concentration(
    const __nv_bfloat16* logits, float* prob, int width, int vocab) {
    int r = blockIdx.x, t = threadIdx.x;
    const __nv_bfloat16* row = logits + (int64_t)r * width * vocab;
    __shared__ float top[256][4], sums[256];
    float x[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    bool bad = false;
    for (int i = t; i < vocab; i += 256) {
        float v = __bfloat162float(row[i]);
        bad |= isnan(v) || v == INFINITY;
        if (v > x[3]) q45_insert(x, v);
    }
    int invalid = __syncthreads_or(bad);
    for (int j = 0; j < 4; ++j) top[t][j] = x[j];
    __syncthreads();
    for (int d = 128; d; d >>= 1) {
        if (t < d) {
            for (int j = 0; j < 4; ++j) q45_insert(x, top[t+d][j]);
            for (int j = 0; j < 4; ++j) top[t][j] = x[j];
        }
        __syncthreads();
    }
    float best = top[0][0], sum = 0;
    if (!invalid && isfinite(best)) {
        for (int i = t; i < vocab; i += 256)
            sum += __expf(__bfloat162float(row[i]) - best);
    }
    sums[t] = sum;
    __syncthreads();
    for (int d = 128; d; d >>= 1) {
        if (t < d) sums[t] += sums[t+d];
        __syncthreads();
    }
    if (t < 4) prob[4*r+t] = sums[0] > 0 ? __expf(top[0][t]-best) / sums[0] : 0;
}
