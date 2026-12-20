// Compare outputs before timing identical grouped EXL3 launches on an idle GPU.
// Run with the four-patch reference module followed by the five-patch candidate.
#include <array>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <vector>
#include <numeric>
#include <cstdio>
#include <cmath>
#include <random>
#include <cstdlib>
#include <cstring>
#include <cassert>
#include <string>

#define OK(x)                                                                                      \
  do {                                                                                             \
    int rc = (x);                                                                                  \
    if (rc) {                                                                                      \
      fprintf(stderr, "error %s at %d: %d\n", #x, __LINE__, rc);                                   \
      exit(1);                                                                                     \
    }                                                                                              \
  } while (0)
using namespace std;
template <class T> T *buf(size_t n) {
  T *d;
  OK(cudaMalloc(&d, n * sizeof(T)));
  return d;
}
template <class T> T *put(const vector<T> &v) {
  auto d = buf<T>(v.size());
  OK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}
struct Mod {
  CUfunction a, b;
  string name;
  vector<float> t1, t2;
  Mod(CUmodule m, string label, string x = "tf_ml5_exl3_moe_w1_k3_grouped_fused_rot",
      string y = "tf_ml5_exl3_moe_w2_k3_grouped_sk2")
      : name(label) {
    OK(cuModuleGetFunction(&a, m, x.c_str()));
    OK(cuModuleGetFunction(&b, m, y.c_str()));
  }
};
__global__ void rng(uint32_t *w, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    uint32_t a = i + 27583;
    a ^= a >> 16;
    a *= 0x7feb352du;
    a ^= a >> 15;
    a *= 0x846ca68bu;
    w[i] = a ^ (a >> 16);
  }
}
float med(vector<float> x) {
  sort(x.begin(), x.end());
  return x[x.size() / 2];
}
template <class T> vector<T> copyOut(T *d, size_t n) {
  vector<T> a(n);
  OK(cudaMemcpy(a.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return a;
}
int main(int argc, char **argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: bench reference.cubin candidate.cubin\n");
    return 2;
  }
  setbuf(stdout, nullptr);
  OK(cudaFree(nullptr));
  int E = 72, N = 7168, K = 1536, topk = 10;
  CUmodule orig, candidate;
  OK(cuModuleLoad(&orig, argv[1]));
  OK(cuModuleLoad(&candidate, argv[2]));
  vector<Mod> mods;
  mods.emplace_back(orig, "base");
  mods.emplace_back(candidate, "new");
  size_t words = size_t(E) * N * K * 3 / 32;
  auto w = buf<uint32_t>(2 * words), w2 = w + words;
  rng<<<(2 * words + 255) / 256, 256>>>(w, 2 * words);
  mt19937 r(34971);
  int maxrows = 320;
  auto makeh = [&](size_t n, float f) {
    vector<half> x(n);
    for (auto &v : x)
      v = __float2half(f * ((int)(r() % 2048) - 1024) / 1024.f);
    return put(x);
  };
  auto x = makeh(maxrows * K, 1.f), v1 = makeh(E * N, 0.05f), u2 = makeh(E * N, 0.5f),
       v2 = makeh(E * K, 0.03f);
  vector<float> wt(maxrows);
  for (auto &v : wt)
    v = (r() % 1024 + 1) / 2000.f;
  auto wp = put(wt);
  auto a = buf<half>(maxrows * N + 256);
  auto b = buf<float>(maxrows * K * 4 + 256);
  auto scrub = buf<uint32_t>(32u << 20);
  cudaEvent_t p, q;
  OK(cudaEventCreate(&p));
  OK(cudaEventCreate(&q));
  vector<int> order(mods.size());
  iota(order.begin(), order.end(), 0);
  int iters = getenv("REPS") ? atoi(getenv("REPS")) : 31;
  if (iters < 1 || iters % 2 == 0) {
    fprintf(stderr, "REPS must be a positive odd integer\n");
    return 2;
  }
  // Shape entries specify token rows, local expert tiles and routed pairs.
  printf("case,batch,tiles,routes,version,w1_us,w2_us,combined_us\n");
  for (auto shape : vector<array<int, 3>>{{1, 5, 5},
                                          {2, 10, 10},
                                          {4, 18, 20},
                                          {5, 21, 25},
                                          {6, 27, 30},
                                          {9, 38, 45},
                                          {12, 51, 60},
                                          {12, 29, 60},
                                          {16, 63, 80},
                                          {31, 16, 136},
                                          {12, 0, 0}}) {
    int batch = shape[0], tiles = shape[1], used = shape[2], rows = batch * topk;
    vector<int> e(E), st(E), cnt(E, 1), slots(rows), tok(rows);
    iota(e.begin(), e.end(), 0);
    shuffle(e.begin(), e.end(), r);
    if (batch == 31)
      iota(cnt.begin(), cnt.begin() + tiles, 1);
    else
      for (int j = tiles; j < used; j++)
        cnt[r() % tiles]++;
    for (int i = 1; i < tiles; i++)
      st[i] = st[i - 1] + cnt[i - 1];
    iota(tok.begin(), tok.end(), 0);
    shuffle(tok.begin(), tok.end(), r);
    for (int i = 0; i < rows; i++) {
      slots[i] = tok[i] % topk;
      tok[i] /= topk;
    }
    auto ep = put(e), sp = put(st), cp = put(cnt), np = put(vector<int>{tiles}), tp = put(tok),
         lp = put(slots);
    float cl = 7, ic = 1 / cl;
    void *args1[] = {&x, &w, &v1, &u2, &tp, &lp, &ep, &sp, &cp, &np, &a, &topk, &N, &K, &cl, &ic};
    void *args2[] = {&a, &w2, &v2, &tp, &lp, &ep, &sp, &cp, &np, &wp, &b, &topk, &K, &N};
    auto run1 = [&](Mod &m) {
      OK(cuLaunchKernel(m.a, N / 128, min(256, rows), 1, 128, 1, 1, 0, nullptr, args1, nullptr));
    };
    auto run2 = [&](Mod &m) {
      OK(cuLaunchKernel(m.b, K / 128, 4, min(256, rows), 128, 1, 1, 0, nullptr, args2, nullptr));
    };
    vector<half> ref1;
    vector<float> ref2;
    for (auto &m : mods) {
      m.t1.clear();
      m.t2.clear();
      int n1 = rows * N + 256, n2 = rows * K * 4 + 256;
      OK(cudaMemset(a, 0, n1 * 2));
      OK(cudaMemset(b, 0, n2 * 4));
      run1(m);
      run2(m);
      auto xx = copyOut(a, n1);
      auto yy = copyOut(b, n2);
      if (&m == mods.data()) {
        ref1 = xx;
        ref2 = yy;
      }
      if (memcmp(xx.data(), ref1.data(), n1 * 2) || memcmp(yy.data(), ref2.data(), n2 * 4)) {
        fprintf(stderr, "Mismatch at batch %d tiles %d version %s: W1=%d W2=%d\n", batch, tiles,
                m.name.c_str(), memcmp(xx.data(), ref1.data(), n1 * 2),
                memcmp(yy.data(), ref2.data(), n2 * 4));
        return 3;
      }
      for (int j = 0; j < n1; j++)
        assert(isfinite(float(xx[j])) && (j < rows * N || float(xx[j]) == 0));
      for (int j = 0; j < n2; j++)
        assert(isfinite(yy[j]) && (j < rows * K * 4 || yy[j] == 0));
      if (!tiles) {
        assert(all_of(xx.begin(), xx.end(), [](half h) { return float(h) == 0; }));
        assert(all_of(yy.begin(), yy.end(), [](float h) { return h == 0; }));
      } else {
        assert(any_of(xx.begin(), xx.end(), [](half h) { return float(h) != 0; }));
        assert(any_of(yy.begin(), yy.end(), [](float h) { return h != 0; }));
      }
    }
    for (int k = -6; k < iters; k++) {
      shuffle(order.begin(), order.end(), r);
      for (int i : order) {
        Mod &m = mods[i];
        // Stream 128 MiB outside the timed region to limit carryover across builds.
        rng<<<(32u << 20) / 256, 256>>>(scrub, 32u << 20);
        for (int t = 0; t < 2; t++) {
          OK(cudaEventRecord(p));
          if (t)
            run2(m);
          else
            run1(m);
          OK(cudaEventRecord(q));
          OK(cudaEventSynchronize(q));
          float ms;
          OK(cudaEventElapsedTime(&ms, p, q));
          if (k >= 0)
            (t ? m.t2 : m.t1).push_back(ms * 1000.f);
        }
      }
    }
    for (auto &m : mods)
      printf("b%d-t%d,%d,%d,%d,%s,%.3f,%.3f,%.3f\n", batch, tiles, batch, tiles, used,
             m.name.c_str(), med(m.t1), med(m.t2), med(m.t1) + med(m.t2));
    for (auto d : {ep, sp, cp, np, tp, lp})
      OK(cudaFree(d));
  }
}
