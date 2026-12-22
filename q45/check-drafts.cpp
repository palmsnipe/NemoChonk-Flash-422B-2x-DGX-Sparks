// Verify the two-tile Q21 draft dispatch against the pinned generic kernels.
// Run on an idle GPU with the recipe's unmodified AllOpt.cubin.
#include <cuda.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char *error = nullptr;
        cuGetErrorString(status, &error);
        std::fprintf(stderr, "CUDA error %d (%s)\n", int(status), error ? error : "?");
        std::exit(1);
    }
}
static CUdeviceptr allocate(size_t bytes) {
    CUdeviceptr p;
    check(cuMemAlloc(&p, bytes));
    return p;
}
template<class T> static CUdeviceptr upload(const std::vector<T> &v) {
    auto p = allocate(v.size() * sizeof(T));
    check(cuMemcpyHtoD(p, v.data(), v.size() * sizeof(T)));
    return p;
}
// Hold the logits fixed while changing seeds and sampler controls on every
// replay. Compare the previous per-step uploads with device seed rows.
static void checkSampler(CUmodule mod) {
    CUfunction fn;
    check(cuModuleGetFunction(&fn, mod, "tf_ml5_sample_topp_bf16"));
    int b = 8, v = 262144;
    std::mt19937_64 rng(3377);
    std::vector<uint16_t> values(b * v, 0xc61c);
    for (int i = 0; i < b; ++i)
        for (int j = 0; j < 256; ++j) values[i*v+j] = 0x3f00 + rng() % 400;
    auto l = upload(values), t = allocate(32), p = allocate(32), m = allocate(32);
    auto seeds = allocate(128), out = allocate(64);
    CUstream stream;
    check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    auto step = [&](int j, CUdeviceptr sd) {
        auto dst = out + 32*j;
        void *args[] = {&l,&t,&p,&m,&sd,&dst,&b,&v};
        check(cuLaunchKernel(fn, b,1,1, 256,1,1, 0,stream,args,nullptr));
    };
    CUgraph graph;
    CUgraphExec exec;
    check(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
    for (int j=0; j<2; ++j) step(j, seeds + j*64);
    check(cuStreamEndCapture(stream, &graph));
    check(cuGraphInstantiate(&exec, graph, 0));
    for (int rep=0; rep<32; ++rep) {
        float temp[8], top[8], low[8];
        uint64_t seed[2][8];
        for (int i=0; i<8; ++i) {
            temp[i] = ((i + rep) % 8) * .17f;
            top[i] = .75f + ((i + rep)%5)*.05f;
            low[i] = .01f * ((i + rep)%4);
            seed[0][i] = rng();
            seed[1][i] = seed[0][i] ^ 0x9E3779B97F4A7C15ULL;
        }
        check(cuMemcpyHtoD(t,temp,32));
        check(cuMemcpyHtoD(p,top,32));
        check(cuMemcpyHtoD(m,low,32));
        for (int j=0; j<2; ++j) {
            check(cuMemcpyHtoD(seeds,seed[j],64));
            step(j,seeds);
            check(cuStreamSynchronize(stream));
        }
        std::vector<int> eager(16), replay(16);
        check(cuMemcpyDtoH(eager.data(),out,64));
        check(cuMemsetD8(out,255,64));
        check(cuMemcpyHtoD(seeds,seed,128));
        check(cuGraphLaunch(exec,stream));
        check(cuStreamSynchronize(stream));
        check(cuMemcpyDtoH(replay.data(),out,64));
        if (eager != replay) std::exit(1);
    }
    std::puts("512/512 sampled IDs identical");
    check(cuGraphExecDestroy(exec));
    check(cuGraphDestroy(graph));
    check(cuStreamDestroy(stream));
    for (auto ptr : {l,t,p,m,seeds,out}) check(cuMemFree(ptr));
}
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    check(cuInit(0));
    CUdevice dev;
    CUcontext ctx;
    CUmodule mod;
    check(cuDeviceGet(&dev, 0));
    check(cuDevicePrimaryCtxRetain(&ctx, dev));
    check(cuCtxSetCurrent(ctx));
    check(cuModuleLoad(&mod, argv[1]));
    checkSampler(mod);
    int b = 8, k = 5632, n = 32768;  // Local shortlist rows per TP rank (q45/shortlist.py).
    std::mt19937 rng(55449);
    std::vector<uint8_t> codes(n * k / 2), scales(n * k / 32);
    std::vector<int> ids(n);
    std::vector<uint16_t> input(b * k);
    for (auto &v : codes) v = rng();
    for (auto &v : scales) v = 119 + rng() % 8;
    for (int i = 0; i < n; ++i) ids[i] = (n - i) * 2;
    for (auto &v : input) v = (rng() & 0x8000) | (0x3c00 + rng() % 1024);
    auto w = upload(codes), sc = upload(scales), token = upload(ids), x = upload(input);
    auto out = allocate(b * n * 2), index = allocate(b * 256 * 4);
    for (bool ties : {false, true}) {
        if (ties) check(cuMemsetD8(x, 0, b * k * 2));
        for (bool logits : {false, true}) {
            int parts = logits ? 128 : 256;
            void *g[] = {&w,&sc,&token,&x,&out,&index,&b,&n,&k,&parts};
            void *s[] = {&w,&sc,&x,&out,&b,&n,&k,&parts};
            const int bytes = logits ? b * n * 2 : b * parts * 4;
            std::vector<uint8_t> ref, result(logits ? bytes : 2 * bytes);
            for (bool tiled : {false, true}) {
                CUfunction fn;
                const char *name = logits
                    ? (tiled ? "q21_s4" : "tf_ml5_mxfp4_lm_head_logits")
                    : (tiled ? "q21_g4" : "tf_ml5_mxfp4_lm_head_argmax_part");
                check(cuModuleGetFunction(&fn, mod, name));
                check(cuMemsetD8(out, tiled ? 1 : 2, bytes));
                check(cuMemsetD8(index, tiled ? 1 : 2, b * 256 * 4));
                auto run = [&]() {
                    check(cuLaunchKernel(fn, parts, tiled ? 2 : 8, 1, tiled ? 512 : 128,
                                         1, 1, 0, nullptr, logits ? s : g, nullptr));
                };
                run();
                check(cuMemcpyDtoH(result.data(), out, bytes));
                if (!logits) check(cuMemcpyDtoH(result.data() + bytes, index, bytes));
                if (!tiled) ref = result;
                if (ref != result) {
                    std::fprintf(stderr, "%s mismatch at byte %zu\n", name,
                        size_t(std::mismatch(ref.begin(), ref.end(), result.begin()).first - ref.begin()));
                    return 1;
                }
                if (!ties) {
                    CUevent start, stop;
                    check(cuEventCreate(&start, 0));
                    check(cuEventCreate(&stop, 0));
                    check(cuEventRecord(start, nullptr));
                    for (int i = 0; i < 32; ++i) run();
                    check(cuEventRecord(stop, nullptr));
                    check(cuEventSynchronize(stop));
                    float ms;
                    check(cuEventElapsedTime(&ms, start, stop));
                    std::printf("%s %.3f ms\n", name, ms / 32);
                    check(cuEventDestroy(start));
                    check(cuEventDestroy(stop));
                }
            }
            std::printf("%s %s %zu bytes identical\n", logits ? "logits" : "argmax",
                        ties ? "ties" : "random", result.size());
        }
    }
    for (auto p : {w, sc, token, x, out, index}) check(cuMemFree(p));
    check(cuModuleUnload(mod));
    check(cuDevicePrimaryCtxRelease(dev));
}
