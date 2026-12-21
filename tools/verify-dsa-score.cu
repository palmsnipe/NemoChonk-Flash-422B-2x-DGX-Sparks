// Compare the production score + exact selection launch pair on identical inputs.
// Usage: verify-dsa-score reference.cubin candidate.cubin [more.cubin ...]
// DSA_SWEEP=1 adds a dense prefill timing grid for the 64-row path.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <random>
#include <vector>
#define CHECK(expr)                                                                                \
  do {                                                                                             \
    auto rc = (expr);                                                                              \
    if (rc != 0) {                                                                                 \
      std::fprintf(stderr, "%s line %d code %d\n", #expr, __LINE__, int(rc));                      \
      std::exit(2);                                                                                \
    }                                                                                              \
  } while (0)
constexpr int stride = 1048576, k = 2048, off = 17, capacity = 64;
template <typename T> T *allocate(size_t n) {
  T *p;
  CHECK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}
template <typename T> void send(T *p, const std::vector<T> &v) {
  CHECK(cudaMemcpy(p, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice));
}
__global__ void compare(const unsigned *ref, const unsigned *out, const int *pos, int *errors) {
  for (int t = blockIdx.x * 256 + threadIdx.x; t < stride; t += gridDim.x * 256) {
    int r = blockIdx.y;
    if (ref[r * stride + t] != out[r * stride + t] ||
        ((pos[off + r] < k || t > pos[off + r]) && out[r * stride + t] != 0xffffffffu))
      atomicAdd(errors, 1);
  }
}
unsigned ordered(float f) {
  if (!std::isfinite(f))
    f = f > 0 ? 3.4028234e38f : -3.4028234e38f;
  unsigned u = std::bit_cast<unsigned>(f);
  return u >> 31 ? ~u : u | 0x80000000u;
}
void oracle(float *scores, int pos, const int *out) {
  std::vector<float> a(pos + 1);
  CHECK(cudaMemcpy(a.data(), scores, a.size() * sizeof(float), cudaMemcpyDeviceToHost));
  std::vector<unsigned> keys(a.size());
  std::transform(a.begin(), a.end(), keys.begin(), ordered);
  std::nth_element(keys.begin(), keys.begin() + k - 1, keys.end(), std::greater<unsigned>());
  const unsigned threshold = keys[k - 1];
  // The downstream kernel consumes strict winners in chronological
  // order, followed by the most recent ties in descending position.
  std::vector<int> expected;
  for (int t = 0; t <= pos; ++t)
    if (ordered(a[t]) > threshold)
      expected.push_back(t);
  for (int t = pos; t >= 0 && expected.size() < k; --t)
    if (ordered(a[t]) == threshold)
      expected.push_back(t);
  if (expected.size() != k || !std::equal(expected.begin(), expected.end(), out)) {
    fprintf(stderr, "CPU reference failed at pos %d\n", pos);
    exit(1);
  }
}
int main(int argc, char **argv) {
  if (argc < 3)
    return 2;
  // Set both limits to the values compiled in cuda_types.zig. The reference
  // always uses its original symbol. Verify both sides of each boundary.
  const char *lo_arg = std::getenv("DSA_COMPACT_LO");
  const char *hi_arg = std::getenv("DSA_COMPACT_HI");
  const int lo = lo_arg ? std::atoi(lo_arg) : 0;
  const int hi = hi_arg ? std::atoi(hi_arg) : 0;
  if ((lo_arg || hi_arg) && !(lo > k && hi > lo && hi < 262144))
    return 2;
  CHECK(cudaFree(nullptr));
  int builds = argc - 1;
  std::vector<CUmodule> mod(builds);
  std::vector<CUfunction> tc(builds), scalar(builds), select(builds), hist_tc(builds),
      hist_select(builds);
  std::vector<CUfunction> compact(builds);
  for (int j = 0; j < builds; ++j) {
    CHECK(cuModuleLoad(&mod[j], argv[j + 1]));
    CHECK(cuModuleGetFunction(&tc[j], mod[j], "tf_ml5_dsa_index_score_tc_fp8"));
    if (j && lo)
      CHECK(cuModuleGetFunction(&compact[j], mod[j], "tf_ml5_dsa_index_score_tc_fp8_compact"));
    CHECK(cuModuleGetFunction(&scalar[j], mod[j], "tf_ml5_dsa_index_score_fp8"));
    CHECK(cuModuleGetFunction(&select[j], mod[j], "tf_ml5_dsa_topk_select"));
    const auto status =
        cuModuleGetFunction(&hist_tc[j], mod[j], "tf_ml5_dsa_index_score_tc_fp8_hist");
    if (status == CUDA_SUCCESS) {
      CHECK(cuModuleGetFunction(&hist_select[j], mod[j], "tf_ml5_dsa_topk_select_hist"));
    } else if (status != CUDA_ERROR_NOT_FOUND) {
      CHECK(status);
    }
  }
  auto histogram = allocate<unsigned>(capacity * 4096);
  constexpr int total = off + capacity + 1;
  std::mt19937 rng(94724);
  std::vector<__nv_bfloat16> qh(total * 1024);
  for (auto &f : qh)
    f = __float2bfloat16(float(int(rng())) * 1e-9f);
  std::vector<float> wh(total * 8), kh(stride);
  for (auto &f : kh)
    f = (1 + rng() % 97) * 0.0001f;
  // Keep the FP8 keys finite and exercise dense ties with all-zero head weights.
  std::vector<unsigned char> keys(stride * 128);
  for (auto &f : keys)
    f = rng() & 0xbf;
  auto q = allocate<__nv_bfloat16>(qh.size());
  send(q, qh);
  auto key = allocate<unsigned char>(keys.size());
  send(key, keys);
  auto scale = allocate<float>(kh.size());
  send(scale, kh);
  auto weights = allocate<float>(wh.size());
  auto slots = allocate<int>(total);
  CHECK(cudaMemset(slots, 0, total * sizeof(int)));
  auto pos = allocate<int>(total);
  auto idx = allocate<int>(total * k);
  auto gold = allocate<float>(stride * capacity);
  auto scratch = allocate<float>(stride * capacity);
  auto errors = allocate<int>(1);
  std::vector<int> p(total), ref(total * k), out(total * k), order(builds);
  std::iota(order.begin(), order.end(), 0);
  cudaEvent_t start, mid, end;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&mid));
  CHECK(cudaEventCreate(&end));
  printf("mode,length,rows,build,score_errors,index_errors,score_us,select_us,pair_us\n");
  // 64 rows model full prefill tiles. Exercise the new 16-row boundary
  // and the scalar fallback. All inputs here belong to the same slot.
  const bool sweep = std::getenv("DSA_SWEEP") != nullptr;
  std::vector<int> lengths = {2048, 2049, 2112, 32768, 131072, 262144, 524288, 1048576};
  if (sweep) {
    for (int n = 4096; n <= 98304; n += 2048)
      lengths.push_back(n);
  }
  if (lo)
    lengths.insert(lengths.end(), {lo - 1, lo, lo + 1, hi - 1, hi, hi + 1});
  if (sweep || lo) {
    std::sort(lengths.begin(), lengths.end());
    lengths.erase(std::unique(lengths.begin(), lengths.end()), lengths.end());
  }
  for (int mode : {0, 1, 2}) {
    for (auto &f : wh)
      f = mode == 2 ? 0.f : mode == 1 ? float(int(rng())) * 1e-9f : float(1 + rng() % 100) * 0.01f;
    send(weights, wh);
    for (int rows : {64, 63, 33, 31, 17, 16, 13, 8, 1, 2, 4}) {
      for (int n : lengths) {
        if (rows != 64 && rows <= 13 && n != 2049 && n != 131072 && n != 1048576)
          continue;
        if (rows > 13 && rows != 64 && n != 2112 && n != 32768)
          continue;
        if (mode && !(lo && (n == lo || n == hi)) && n != 2112 && n != 131072 && n != 1048576)
          continue;
        for (int i = 0; i < rows; ++i)
          p[off + i] = n - rows + i;
        send(pos, p);
        int offset = off, ms = stride, heads = 8, top = k;
        float *scores = scratch;
        void *sa[] = {&q,      &weights, &key, &scale, &slots, &pos,      &scores,
                      &offset, &rows,    &ms,  &heads, &top,   &histogram};
        void *ta[] = {&scores, &pos, &idx, &offset, &rows, &ms, &top, &histogram};
        auto run = [&](int j, bool measure) {
          if (measure)
            CHECK(cudaEventRecord(start));
          const bool fuse = hist_select[j] && rows == 64 && n >= 262144;
          if (fuse)
            CHECK(cudaMemsetAsync(histogram, 0, rows * 4096 * sizeof(unsigned)));
          if (rows >= 8) {
            const bool use_compact = j && lo && rows == 64 && n >= lo && n <= hi;
            CUfunction score = use_compact ? compact[j] : (fuse ? hist_tc[j] : tc[j]);
            CHECK(cuLaunchKernel(score, std::min((n + 63) / 64, 256),
                                 (rows + 7) / 8, 1, 256, 1, 1, 0, nullptr, sa, nullptr));
          } else {
            CHECK(cuLaunchKernel(scalar[j], 512, rows, 1, 256, 1, 1, 0, nullptr, sa, nullptr));
          }
          if (measure)
            CHECK(cudaEventRecord(mid));
          CHECK(cuLaunchKernel(fuse ? hist_select[j] : select[j], rows, 1, 1, 512, 1, 1, 0, nullptr,
                               ta, nullptr));
          if (measure)
            CHECK(cudaEventRecord(end));
        };
        for (int j = 0; j < builds; ++j) {
          scores = j ? scratch : gold;
          CHECK(cudaMemset(scores, 0xff, rows * stride * sizeof(float)));
          CHECK(cudaMemset(idx, 0xff, total * k * sizeof(int)));
          run(j, false);
          CHECK(cudaMemset(errors, 0, sizeof(int)));
          compare<<<dim3(256, rows), 256>>>((unsigned *)gold, (unsigned *)scores, pos, errors);
          int bad;
          CHECK(cudaMemcpy(&bad, errors, sizeof(int), cudaMemcpyDeviceToHost));
          CHECK(cudaMemcpy(out.data(), idx, total * k * sizeof(int), cudaMemcpyDeviceToHost));
          if (!j) {
            ref = out;
            if (n > k)
              oracle(gold + (rows - 1) * stride, n - 1, ref.data() + (off + rows - 1) * k);
          }
          int mismatches = 0;
          for (int i = 0; i < total * k; ++i) {
            int r = i / k;
            bool active = r >= off && r < off + rows && p[r] >= k;
            mismatches +=
                out[i] != ref[i] || (active ? (out[i] < 0 || out[i] > p[r]) : out[i] != -1);
          }
          if (bad || mismatches) {
            fprintf(stderr, "mode=%d n=%d rows=%d build=%d scores=%d indices=%d\n", mode, n, rows,
                    j, bad, mismatches);
            return 1;
          }
        }
        scores = scratch;
        int reps = mode == 0 && rows == 64 && sweep ? 51 : (mode == 0 && n >= 32768 ? 21 : 3);
        std::vector<std::vector<float>> timings(3 * builds);
        for (int r = 0; r < reps; ++r) {
          std::shuffle(order.begin(), order.end(), rng);
          for (int j : order) {
            run(j, true);
            CHECK(cudaEventSynchronize(end));
            float a, b, c;
            CHECK(cudaEventElapsedTime(&a, start, mid));
            CHECK(cudaEventElapsedTime(&b, mid, end));
            CHECK(cudaEventElapsedTime(&c, start, end));
            timings[j * 3].push_back(a * 1000);
            timings[j * 3 + 1].push_back(b * 1000);
            timings[j * 3 + 2].push_back(c * 1000);
          }
        }
        for (int j = 0; j < builds; ++j) {
          printf("%d,%d,%d,%d,0,0", mode, n, rows, j);
          for (int i = 0; i < 3; ++i) {
            auto &t = timings[j * 3 + i];
            std::sort(t.begin(), t.end());
            printf(",%.3f", t[reps / 2]);
          }
          puts("");
        }
        fflush(stdout);
      }
    }
  }
  for (auto m : mod)
    CHECK(cuModuleUnload(m));
}
