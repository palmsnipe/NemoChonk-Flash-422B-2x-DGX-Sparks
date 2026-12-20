// Uncached K5 prefill. Compare the production converter + Lt plan with direct MMA.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <vector>
#include <random>
#define OK(expr)                                                                                   \
  do {                                                                                             \
    int s_ = (expr);                                                                               \
    if (s_) {                                                                                      \
      fprintf(stderr, "%s:%d error %d\n", #expr, __LINE__, s_);                                    \
      exit(1);                                                                                     \
    }                                                                                              \
  } while (0)

template <class T> T *alloc(size_t n) {
  T *p;
  OK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}
__global__ void init(unsigned *p, int count, unsigned seed, unsigned mask) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= count)
    return;
  unsigned v = i + seed;
  v = (v ^ (v >> 16)) * 0x7feb352du;
  v = (v ^ (v >> 15)) * 0x846ca68bu;
  p[i] = (v ^ (v >> 16)) & mask;
}
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  OK(cudaSetDevice(0));
  CUmodule base, variant;
  CUfunction dq, fuse;
  OK(cuModuleLoad(&base, argv[1]));
  OK(cuModuleLoad(&variant, argv[2]));
  OK(cuModuleGetFunction(&dq, base, "tf_ml5_exl3_dequant_k5_to_fp8"));
  OK(cuModuleGetFunction(&fuse, variant, "tf_ml5_fused_k5_fp8"));
  cublasLtHandle_t handle;
  cublasLtMatmulDesc_t desc;
  cublasLtMatmulPreference_t pref;
  OK(cublasLtCreate(&handle));
  OK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t ta = CUBLAS_OP_T;
  OK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  OK(cublasLtMatmulPreferenceCreate(&pref));
  size_t bytes = 32u << 20;
  auto work = alloc<char>(bytes);
  OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes,
                                          sizeof(bytes)));
  const float one = 1, zero = 0;
  auto scale = alloc<float>(1);
  OK(cudaMemcpy(scale, &one, 4, cudaMemcpyHostToDevice));
  for (auto attr : {CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER})
    OK(cublasLtMatmulDescSetAttribute(desc, attr, &scale, sizeof(scale)));
  cudaEvent_t a, b;
  OK(cudaEventCreate(&a));
  OK(cudaEventCreate(&b));
  puts("m,n,k,n0,reference_us,fused_us,relative_rms,cosine,different,values");
  struct Shape {
    int n, k;
  };
  for (auto [n, k] : std::vector<Shape>{{256, 5632},
                                        {1280, 5632},
                                        {2560, 5632},
                                        {3840, 5632},
                                        {7680, 5632},
                                        {5632, 1280},
                                        {4096, 5632},
                                        {5632, 4096},
                                        {11264, 5632},
                                        {5632, 11264},
                                        {128, 128}}) {
    for (int m : {256, 2048, 6144}) {
      int off = n == 128 ? 128 : 0, nt = n + off, ld = n + off;
      int words = nt * k * 5 / 32;
      auto w = alloc<unsigned>(words);
      auto x = alloc<unsigned>(m * k / 4);
      init<<<(words + 255) / 256, 256>>>(w, words, 1313, 0xffffffff);
      init<<<(m * k / 4 + 255) / 256, 256>>>(x, m * k / 4, 71, 0xbfbfbfbf);
      auto fp = alloc<unsigned char>(n * k);
      auto y = alloc<__nv_bfloat16>(m * ld + 32);
      cublasLtMatrixLayout_t A, B, C;
      OK(cublasLtMatrixLayoutCreate(&A, CUDA_R_8F_E4M3, k, n, k));
      OK(cublasLtMatrixLayoutCreate(&B, CUDA_R_8F_E4M3, k, m, k));
      OK(cublasLtMatrixLayoutCreate(&C, CUDA_R_16BF, n, m, ld));
      cublasLtMatmulHeuristicResult_t h;
      int count = 0;
      OK(cublasLtMatmulAlgoGetHeuristic(handle, desc, A, B, C, C, pref, 1, &h, &count));
      if (count != 1)
        return 3;
      void *dargs[] = {&w, &fp, &off, &n, &nt, &k};
      void *fargs[] = {&w, &x, &y, &off, &nt, &k, &ld};
      auto run = [&](int mode) {
        if (mode == 0) {
          OK(cuLaunchKernel(dq, k / 16, n / 64, 1, 128, 1, 1, 0, nullptr, dargs, nullptr));
          OK(cublasLtMatmul(handle, desc, &one, fp, A, x, B, &zero, y, C, y, C, &h.algo, work,
                            bytes, nullptr));
        } else
          OK(cuLaunchKernel(fuse, n / 64, m / 64, 1, 128, 1, 1, 0, nullptr, fargs, nullptr));
      };
      std::vector<unsigned short> out[2];
      for (int i = 0; i < 2; i++) {
        OK(cudaMemset(y, 0x55, 2 * (m * ld + 32)));
        run(i);
        out[i].resize(m * ld + 32);
        OK(cudaMemcpy(out[i].data(), y, 2 * out[i].size(), cudaMemcpyDeviceToHost));
        for (int j = m * ld; j < m * ld + 32; ++j)
          if (out[i][j] != 0x5555)
            return 4;
        for (int j = 0; j < m; ++j)
          for (int z = n; z < ld; ++z)
            if (out[i][j * ld + z] != 0x5555)
              return 5;
      }
      double dot = 0, aa = 0, bb = 0, err = 0;
      int diff = 0;
      for (int j = 0; j < m * ld; ++j)
        if (j % ld < n) {
          double u = __bfloat162float(__ushort_as_bfloat16(out[0][j]));
          double v = __bfloat162float(__ushort_as_bfloat16(out[1][j]));
          if (!std::isfinite(u) || !std::isfinite(v))
            return 6;
          aa += u * u;
          bb += v * v;
          dot += u * v;
          err += (u - v) * (u - v);
          diff += out[0][j] != out[1][j];
        }
      std::vector<float> times[2];
      for (int rep = 0; rep < 11; ++rep)
        for (int idx = 0; idx < 2; ++idx) {
          int i = (rep + idx) & 1;
          OK(cudaEventRecord(a));
          run(i);
          OK(cudaEventRecord(b));
          OK(cudaEventSynchronize(b));
          float ms;
          OK(cudaEventElapsedTime(&ms, a, b));
          if (rep >= 2)
            times[i].push_back(ms * 1000);
        }
      for (auto &t : times)
        std::sort(t.begin(), t.end());
      printf("%d,%d,%d,%d,%.3f,%.3f,%.9g,%.10g,%d,%d\n", m, n, k, off, times[0][4], times[1][4],
             sqrt(err / aa), dot / sqrt(aa * bb), diff, n * m);
      fflush(stdout);
      OK(cublasLtMatrixLayoutDestroy(A));
      OK(cublasLtMatrixLayoutDestroy(B));
      OK(cublasLtMatrixLayoutDestroy(C));
      OK(cudaFree(w));
      OK(cudaFree(x));
      OK(cudaFree(fp));
      OK(cudaFree(y));
    }
  }
}
