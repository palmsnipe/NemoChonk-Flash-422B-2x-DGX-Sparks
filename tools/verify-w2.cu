// Compare W2 reduction on one idle device, including masked-off stale values.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <cstdlib>

#define OK(expr)                                                                                   \
  do {                                                                                             \
    int s_ = (expr);                                                                               \
    if (s_) {                                                                                      \
      fprintf(stderr, "%s:%d error %d\n", #expr, __LINE__, s_);                                    \
      exit(1);                                                                                     \
    }                                                                                              \
  } while (0)

template <class T> T *upload(const std::vector<T> &h) {
  T *p;
  OK(cudaMalloc(&p, h.size() * sizeof(T)));
  OK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  OK(cudaSetDevice(0));
  CUmodule mods[2];
  CUfunction kernels[2];
  for (int i = 0; i < 2; ++i) {
    OK(cuModuleLoad(&mods[i], argv[i + 1]));
    OK(cuModuleGetFunction(&kernels[i], mods[i], "tf_ml5_moe_reduce_slots_f32_to_bf16"));
  }
  cudaEvent_t a, b;
  OK(cudaEventCreate(&a));
  OK(cudaEventCreate(&b));
  std::mt19937 rng(4451);
  std::uniform_real_distribution<float> val(-0.5f, 0.5f);
  puts("rows,topk,cols,splits,local,reference_us,candidate_us");
  for (int m : {1, 2, 3, 4, 6, 8, 9, 12, 16, 24, 32})
    for (int n : {1536, 1027}) {
      if (n != 1536 && m != 3)
        continue;
      for (int local : {0, 1, 5, 9, 10}) {
        int k = n == 1536 ? 10 : 8, sk = n == 1536 ? 4 : 2;
        if (local > k)
          continue;
        std::vector<int> ids(m * k, -1);
        std::vector<float> part(m * k * sk * n, NAN);
        for (int t = 0; t < m; ++t) {
          for (int r = 0; r < local; ++r)
            ids[t * k + r] = r;
          std::shuffle(ids.begin() + t * k, ids.begin() + (t + 1) * k, rng);
        }
        for (size_t j = 0; j < part.size(); ++j)
          if (ids[j / (sk * n)] >= 0)
            part[j] = val(rng);
        int *di = upload(ids);
        float *dp = upload(part);
        std::vector<unsigned short> ref(m * n + 32, 0x5555), got(ref);
        auto *dy = upload(ref);
        for (int j = 0; j < m * n; ++j) {
          float sum = 0;
          for (int r = 0; r < k; ++r)
            if (ids[(j / n) * k + r] >= 0)
              for (int h = 0; h < sk; ++h)
                sum += part[(((j / n) * k + r) * sk + h) * n + j % n];
          ref[j] = __bfloat16_as_ushort(__float2bfloat16(sum));
        }
        void *args[] = {&dp, &di, &dy, &m, &k, &n, &sk};
        auto launch = [&](int i) {
          OK(cuLaunchKernel(kernels[i], (n + 255) / 256, m, 1, 256, 1, 1, 0, nullptr, args,
                            nullptr));
        };
        for (int i = 0; i < 2; ++i) {
          OK(cudaMemset(dy, 0xcb, 2 * m * n));
          launch(i);
          OK(cudaMemcpy(got.data(), dy, 2 * got.size(), cudaMemcpyDeviceToHost));
          if (got != ref) {
            fprintf(stderr, "mismatch module %d rows %d local %d\n", i, m, local);
            return 1;
          }
        }
        std::vector<float> samples[2];
        cudaStream_t stream;
        OK(cudaStreamCreate(&stream));
        cudaGraphExec_t exec[2];
        for (int i = 0; i < 2; ++i) {
          cudaGraph_t graph;
          OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
          for (int j = 0; j < 100; ++j)
            OK(cuLaunchKernel(kernels[i], (n + 255) / 256, m, 1, 256, 1, 1, 0, stream, args,
                              nullptr));
          OK(cudaStreamEndCapture(stream, &graph));
          OK(cudaGraphInstantiate(&exec[i], graph, 0));
          OK(cudaGraphDestroy(graph));
          OK(cudaGraphLaunch(exec[i], stream));
        }
        for (int rep = 0; rep < 21; ++rep)
          for (int idx = 0; idx < 2; ++idx) {
            int i = (rep + idx) & 1;
            OK(cudaEventRecord(a, stream));
            OK(cudaGraphLaunch(exec[i], stream));
            OK(cudaEventRecord(b, stream));
            OK(cudaEventSynchronize(b));
            float ms;
            OK(cudaEventElapsedTime(&ms, a, b));
            samples[i].push_back(ms * 10);
          }
        for (int i = 0; i < 2; ++i) {
          std::sort(samples[i].begin(), samples[i].end());
          OK(cudaGraphExecDestroy(exec[i]));
        }
        printf("%d,%d,%d,%d,%d,%.4f,%.4f\n", m, k, n, sk, local, samples[0][10], samples[1][10]);
        fflush(stdout);
        OK(cudaStreamDestroy(stream));
        OK(cudaFree(di));
        OK(cudaFree(dp));
        OK(cudaFree(dy));
      }
    }
}
