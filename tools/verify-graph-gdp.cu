// Regression test for the single-graph patch. Pass reference and candidate cubins.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <cstdint>

#define CHECK(x)                                                                                   \
  do {                                                                                             \
    int rc = (x);                                                                                  \
    if (rc) {                                                                                      \
      fprintf(stderr, "%s failed at line %d: %d\n", #x, __LINE__, rc);                             \
      exit(1);                                                                                     \
    }                                                                                              \
  } while (0)
using bf = __nv_bfloat16;
using std::vector;
std::mt19937 rng(72891);
template <typename T> struct Buffer {
  T *d;
  size_t n;
  explicit Buffer(size_t size) : n(size) {
    CHECK(cudaMalloc(&d, n * sizeof(T)));
    CHECK(cudaMemset(d, 0, n * sizeof(T)));
  }
  Buffer(const Buffer &) = delete;
  Buffer(Buffer &&b) noexcept : d(b.d), n(b.n) { b.d = nullptr; }
  explicit Buffer(const vector<T> &v) : Buffer(v.size()) { load(v); }
  void load(const vector<T> &v) {
    assert(v.size() == n);
    CHECK(cudaMemcpy(d, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  }
  vector<T> read() {
    vector<T> v(n);
    CHECK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
  void same(Buffer<T> &b) {
    auto x = read(), y = b.read();
    if (x.size() != y.size() || memcmp(x.data(), y.data(), n * sizeof(T))) {
      fprintf(stderr, "device output mismatch (%zu bytes)\n", n * sizeof(T));
      exit(2);
    }
  }
  ~Buffer() {
    if (d)
      CHECK(cudaFree(d));
  }
};
template <typename T> vector<T> randoms(size_t n) {
  vector<T> tmp(n);
  for (auto &v : tmp)
    v = T((int(rng() % 2001) - 1000) / 1313.f);
  return tmp;
}
struct Module {
  CUmodule m;
  explicit Module(const char *path) { CHECK(cuModuleLoad(&m, path)); }
  template <typename... Args> void launch(const char *name, dim3 grid, int threads, Args... args) {
    CUfunction fn;
    CHECK(cuModuleGetFunction(&fn, m, name));
    void *a[] = {&args...};
    CHECK(cuLaunchKernel(fn, grid.x, grid.y, grid.z, threads, 1, 1, 0, nullptr, a, nullptr));
  }
};
int decisions = 0, accepted = 0, rejected = 0;
void sample(Module &ref, Module &cand, int n, int depth, int trial) {
  const int V = trial % 2 ? 4099 : 16384;
  const int k = depth + 1;
  auto a = randoms<bf>(depth * n * V), b = randoms<bf>(k * n * V);
  vector<int> ids(n * k, 0);
  vector<float> temp(n), minp(n);
  vector<uint64_t> seeds(k * n);
  for (auto &seed : seeds)
    seed = (uint64_t(rng()) << 32) | rng();
  for (int i = 0; i < n; i++) {
    temp[i] = 0.4f + 0.25f * i;
    minp[i] = (i + trial) % 2 ? .005f : 0.f;
    for (int j = 0; j < depth; j++) {
      const int id = rng() % V;
      ids[i * k + 1 + j] = id;
      // Some rows force a rejection at a known step, others accept all.
      if (trial % 3 != 2) {
        a[(j * n + i) * V + id] = bf(25.f);
        b[(i * k + j) * V + id] = bf(trial % 3 == 0 && j == (i + trial) % depth ? -25.f : 25.f);
      }
    }
  }
  Buffer<bf> da(a), db(b);
  Buffer<int> in(ids), out(k * n), acc(n), oldout(k * n), oldacc(n);
  Buffer<float> t(temp), p(minp);
  Buffer<uint64_t> s(seeds);
  cand.launch("tf_ml5_mtp_verify_batch", n, 256, da.d, db.d, in.d, t.d, p.d, s.d, out.d, acc.d, V,
              depth);
  vector<bf> old(a.size());
  for (int i = 0; i < n; i++)
    for (int j = 0; j < depth; j++)
      std::copy_n(a.data() + (j * n + i) * V, V, old.data() + (i * depth + j) * V);
  Buffer<bf> oa(old);
  for (int i = 0; i < n; i++)
    ref.launch("tf_ml5_mtp_verify_sample", 1, 256, oa.d + i * depth * V, db.d + i * k * V,
               in.d + i * k + 1, temp[i], minp[i], seeds[depth * n + i], oldout.d + i * k,
               oldacc.d + i, V, depth);
  acc.same(oldacc);
  out.same(oldout);
  for (int x : acc.read()) {
    assert(x >= 0 && x <= depth);
    decisions++;
    if (x == depth)
      accepted++;
    else
      rejected++;
  }
}
using Table = std::array<void *, 8>;
int restores = 0, chains = 0;
void gdp(Module &ref, Module &cand, int n, int k, int sibling) {
  constexpr int H = 5, S = 4, L = 3;
  const int rows = n * k, Q = H * 128, K = Q * 3, V = H * 64 * 3, O = H * 64;
  vector<int> slots = {3, 1, 0, 2};
  Buffer<int> ids(slots);
  Buffer<bf> q(randoms<bf>(rows * Q)), key(randoms<bf>(rows * K)), v(randoms<bf>(rows * V)),
      gate(randoms<bf>(rows * O)), decay(randoms<bf>(rows * H)), beta(randoms<bf>(rows * H * 3)),
      qw(randoms<bf>(Q * 4)), kw(randoms<bf>(K * 4)), vw(randoms<bf>(V * 4)), al(randoms<bf>(H)),
      dt(randoms<bf>(H)), norm(randoms<bf>(O));
  vector<Buffer<unsigned char>> buffers[2];
  vector<Table> tab[2];
  int sizes[] = {H * 64 * 128 * 4, Q * 6, K * 6, V * 6};
  for (int l = 0; l < L; l++) {
    Table ptr[2];
    for (int j = 0; j < 8; j++) {
      int len = sizes[j % 4] * (j < 4 ? S : rows);
      vector<unsigned char> raw(len);
      if (j == 0) {
        auto values = randoms<float>(len / 4);
        memcpy(raw.data(), values.data(), len);
      } else if (j < 4) {
        auto values = randoms<bf>(len / 2);
        memcpy(raw.data(), values.data(), len);
      }
      for (int c = 0; c < 2; c++) {
        buffers[c].emplace_back(raw);
        ptr[c][j] = buffers[c].back().d;
      }
    }
    Buffer<bf> out0(rows * O), out1(rows * O);
    for (int c = 0; c < 2; c++) {
      auto &x = ptr[c];
      tab[c].push_back(x);
      (c ? cand : ref)
          .launch("tf_ml5_gdp_chain_fused", dim3(H, n), 512, x[0], x[1], x[2], x[3], x[4], x[5],
                  x[6], x[7], q.d, key.d, v.d, gate.d, decay.d, beta.d, qw.d, kw.d, vw.d, al.d,
                  dt.d, norm.d, c ? out1.d : out0.d, ids.d, n, k, H, 1.e-6f, -8.f, sibling);
    }
    out0.same(out1);
    chains++;
  }
  auto compare = [&]() {
    for (int i = 0; i < 8 * L; i++)
      buffers[0][i].same(buffers[1][i]);
  };
  compare();
  Buffer<Table> a(tab[0]), b(tab[1]);
  for (int shift = 0; shift < k; shift++) {
    uint32_t packed = 0;
    for (int i = 0; i < n; i++) {
      int take = (i + shift) % k;
      packed |= uint32_t(slots[i] * 16 + take) << (8 * i);
      if (take < k - 1)
        ref.launch("tf_ml5_gdp_rollback_all", dim3(H * 32, L), 256, a.d, slots[i], i, take, k, H);
    }
    cand.launch("tf_ml5_gdp_restore_batch", dim3(H * 8, L, n), 256, b.d, packed, k, H);
    compare();
    restores++;
  }
}
int main(int argc, char **argv) {
  if (argc != 3)
    return 3;
  CHECK(cudaFree(nullptr));
  Module ref(argv[1]), cand(argv[2]);
  for (int n = 1; n <= 4; n++)
    for (int depth = 1; depth <= (n == 1 ? 4 : 3); depth++) {
      for (int trial = 0; trial < 18; trial++)
        sample(ref, cand, n, depth, trial);
      for (int sib = 0; sib <= 1; sib++)
        gdp(ref, cand, n, depth + 1, sib);
    }
  gdp(ref, cand, 1, 8, 1);
  gdp(ref, cand, 4, 1, 0);
  assert(rejected && accepted);
  printf("Bit-exact matches: %d decisions (%d full, %d partial/rejected), %d GDP layer chains, %d "
         "multi-layer rollback batches\n",
         decisions, accepted, rejected, chains, restores);
}
