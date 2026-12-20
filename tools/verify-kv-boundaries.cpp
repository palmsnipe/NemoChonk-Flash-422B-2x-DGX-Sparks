// Exercise the installed cubin in a separate process without touching the live KV cache.
// Map only the ends of the four slots. Unintended access to the middle fails on device.
// g++ -std=c++17 -O2 -I/usr/local/cuda/include verify-kv-boundaries.cpp -lcuda -o verify-kv
#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(CUresult result, int line) {
    if (result == CUDA_SUCCESS) return;
    const char *msg = "unknown CUDA error";
    cuGetErrorString(result, &msg);
    std::fprintf(stderr, "CUDA line %d: %s\n", line, msg);
    std::exit(1);
}
#define CHECK(expr) check((expr), __LINE__)

constexpr int slots = 4, length = 1 << 20, active = 2048;
constexpr int dim = 256, idx_dim = 128, heads = 16;
using BF = uint16_t;
BF bf(float x) {
    uint32_t n;
    std::memcpy(&n, &x, sizeof(n));
    return n >> 16;  // Only exactly representable values are used.
}

template<class T> CUdeviceptr upload(const std::vector<T>& data) {
    CUdeviceptr ptr;
    CHECK(cuMemAlloc(&ptr, data.size()*sizeof(T)));
    CHECK(cuMemcpyHtoD(ptr, data.data(), data.size()*sizeof(T)));
    return ptr;
}

struct SparsePool {
    CUdeviceptr base;
    size_t span, page;
    std::vector<CUdeviceptr> mapped;
    explicit SparsePool(size_t width) : span(width*length*slots) {
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, 0};
        CHECK(cuMemGetAllocationGranularity(&page, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        const size_t stride = length*width;
        if (page > (2u<<20) || stride%page) std::exit(2);
        CHECK(cuMemAddressReserve(&base, span, 0, 0, 0));
        CUmemAccessDesc desc{};
        desc.location = prop.location;
        desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        const size_t edge = ((active/2 * width + page-1) / page) * page;
        for (int s=0; s<slots; ++s) {
            for (size_t off=0; off<stride; off+=page) {
                if (off>=edge && off<stride-edge) continue;
                CUmemGenericAllocationHandle h;
                CUdeviceptr addr = base+s*stride+off;
                CHECK(cuMemCreate(&h, page, &prop, 0));
                CHECK(cuMemMap(addr, page, 0, h, 0));
                CHECK(cuMemRelease(h));
                CHECK(cuMemSetAccess(addr, page, &desc, 1));
                CHECK(cuMemsetD8(addr, 0, page));
                mapped.push_back(addr);
            }
        }
    }
    ~SparsePool() {
        for (auto addr : mapped) CHECK(cuMemUnmap(addr, page));
        CHECK(cuMemAddressFree(base, span));
    }
};

void verify(CUmodule mod) {
    CUfunction store, decode, prefill;
    CHECK(cuModuleGetFunction(&store, mod, "tf_ml5_kv_idx_write_fp8_batch"));
    CHECK(cuModuleGetFunction(&decode, mod, "tf_ml5_mqa_decode"));
    CHECK(cuModuleGetFunction(&prefill, mod, "tf_ml5_mqa_strict_quad"));
    SparsePool k(dim), ks(4), v(dim), vs(4), index(idx_dim), is(4);
    int batch = slots*active, seq = length, hd = dim, id = idx_dim;
    std::vector<int> ids(batch), positions(batch);
    std::vector<BF> keys(batch*dim), values(batch*dim), indices(batch*idx_dim);
    for (int row=0; row<batch; ++row) {
        int s = ids[row] = row / active;
        int i = row%active;
        bool last = i >= active/2;
        positions[row] = last ? seq-active+i : i;
        std::fill_n(&keys[row*dim], dim, bf(s+2));
        std::fill_n(&values[row*dim], dim, bf((s+1)*(last?2:1)));
        std::fill_n(&indices[row*idx_dim], idx_dim, bf(s+3));
    }
    auto dk=upload(keys), dv=upload(values), di=upload(indices);
    auto sl=upload(ids), pos=upload(positions);
    void *write_args[] = {&dk,&dv,&di,&k.base,&ks.base,&v.base,&vs.base,&index.base,&is.base,
                          &sl,&pos,&batch,&seq,&hd,&id};
    CHECK(cuLaunchKernel(store,batch,1,1,256,1,1,0,nullptr,write_args,nullptr));
    CHECK(cuCtxSynchronize());
    for (int s=0; s<slots; ++s) for (int p : {0,seq-1}) {
        size_t row = size_t(s)*seq+p;
        float scale;
        uint8_t value;
        CHECK(cuMemcpyDtoH(&scale,is.base+row*4,4));
        CHECK(cuMemcpyDtoH(&value,index.base+row*idx_dim,1));
        if (std::fabs(scale*448-(s+3))>0.0001f || value!=0x7e) std::exit(3);
    }
    // With zero queries the exact answer is the mean of both ends, unique per slot.
    int n = heads, topk = active, sibling = 0;
    float scale = 0.0625f;
    for (bool cold : {false,true}) {
        batch = cold ? 32 : slots;
        std::vector<int> slot(batch), end(batch,seq-1), selected(batch*active);
        for (int b=0; b<batch; ++b) {
            slot[b] = (3*b+1)%slots;
            std::copy_n(&positions[slot[b]*active],active,&selected[b*active]);
        }
        std::vector<BF> result(batch*heads*dim);
        auto q=upload(result), dst=upload(result), ds=upload(slot), dp=upload(end), ix=upload(selected);
        void *args[] = {&q,&k.base,&ks.base,&v.base,&vs.base,&ix,&dst,&ds,&dp,
                        &batch,&seq,&n,&hd,&topk,&scale,&sibling};
        CHECK(cuLaunchKernel(cold ? prefill : decode,cold ? 1 : heads,batch,1,
                             cold ? 128 : 32,1,1,0,nullptr,args,nullptr));
        CHECK(cuMemcpyDtoH(result.data(),dst,result.size()*sizeof(BF)));
        for (size_t i=0; i<result.size(); ++i) {
            BF expected = bf(1.5f*(slot[i/(heads*dim)]+1));
            if (result[i]!=expected) {
                std::fprintf(stderr,"output %zu: got %04x expected %04x\n",i,result[i],expected);
                std::exit(4);
            }
        }
        std::printf("%s: %zu exact BF16 outputs, slots 0..3, positions 0..%d\n",
                    cold ? "prefill" : "decode",result.size(),seq-1);
        for (auto ptr : {q,dst,ds,dp,ix}) CHECK(cuMemFree(ptr));
    }
    for (auto ptr : {dk,dv,di,sl,pos}) CHECK(cuMemFree(ptr));
}

int main(int argc, char **argv) {
    if (argc!=2) return 2;
    CHECK(cuInit(0));
    CUdevice device;
    CUcontext ctx;
    CUmodule mod;
    CHECK(cuDeviceGet(&device,0));
    CHECK(cuDevicePrimaryCtxRetain(&ctx,device));
    CHECK(cuCtxSetCurrent(ctx));
    CHECK(cuModuleLoad(&mod,argv[1]));
    verify(mod);
    CHECK(cuModuleUnload(mod));
    CHECK(cuDevicePrimaryCtxRelease(device));
}
