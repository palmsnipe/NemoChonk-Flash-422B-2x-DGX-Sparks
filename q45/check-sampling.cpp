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
#include <cstring>
#include <array>

// Compare GPU proposal, packing, rejection/residual and bonus outputs against
// the pinned cubin at the deployed vocabulary size. No model weights required.
struct Params { uint64_t seeds[4]; float temps[4], top[4], low[4]; };
static_assert(sizeof(Params) == 80);
static uint16_t bf(float x) {
    uint32_t v;
    std::memcpy(&v, &x, 4);
    return v >> 16;
}
static CUfunction kernel(CUmodule m, const char* name) {
    CUfunction f;
    check(cuModuleGetFunction(&f,m,name));
    return f;
}
static void launch(CUfunction f, int x, int y, void** args) {
    check(cuLaunchKernel(f,x,y,1,256,1,1,0,nullptr,args,nullptr));
}
static void equal(CUdeviceptr a, CUdeviceptr b, size_t bytes, const char* label, int rep) {
    std::vector<unsigned char> old(bytes), now(bytes);
    check(cuMemcpyDtoH(old.data(),a,bytes));
    check(cuMemcpyDtoH(now.data(),b,bytes));
    if (old != now) {
        auto i = std::mismatch(old.begin(),old.end(),now.begin()).first - old.begin();
        std::fprintf(stderr,"%s mismatch rep=%d byte=%td old=%d new=%d\n",label,rep,i,old[i],now[i]);
        std::exit(1);
    }
}
int main(int argc,char** argv) {
    if (argc != 3) return 2;
    check(cuInit(0));
    CUdevice dev;
    CUcontext ctx;
    CUmodule old, updated;
    check(cuDeviceGet(&dev,0));
    check(cuDevicePrimaryCtxRetain(&ctx,dev));
    check(cuCtxSetCurrent(ctx));
    check(cuModuleLoad(&old,argv[1]));
    check(cuModuleLoad(&updated,argv[2]));
    auto sample=kernel(old,"tf_ml5_sample_topp_bf16");
    auto verify=kernel(old,"tf_ml5_mtp_verify_sample_parallel");
    auto propose=kernel(updated,"q45_propose");
    auto fused=kernel(updated,"q45_verify");
    int B=8,V=262144,D=2;
    const size_t row=V*2;
    auto input=allocate(row*16), target=allocate(row*24);
    auto ref=allocate(row*24), arena=allocate(row*24);
    auto temps=allocate(32), top=allocate(32), low=allocate(32), seeds=allocate(128);
    auto ids=allocate(96), out0=allocate(96),out1=allocate(96);
    auto p0=allocate(64),p1=allocate(64);
    std::mt19937_64 rng(190453);
    int accepted=0,rejected=0,bonus=0;
    Params params[2]{};
    auto step=[&](bool packed,int j) {
        auto l=input+row*8*j, sd=seeds+j*64, out=(packed?p1:p0)+j*32;
        void* args[]={&l,&temps,&top,&low,&sd,&out,&B,&V,&arena,&j};
        if (!packed)
            for (int i=0;i<8;++i)
                check(cuMemcpyDtoDAsync(ref+row*(2*i+j),l+i*row,row,nullptr));
        launch(packed?propose:sample,8,1,args);
    };
    auto decide=[&](bool packed) {
        for (int i=0; i<8; i+=packed?8:4) {
            auto d=(packed?arena:ref)+row*2*i, t=target+row*3*i;
            auto id=ids+12*i, output=(packed?out1:out0)+12*i;
            void* args[]={&d,&t,&id,&params[i/4],&output,&V,&D};
            launch(packed?fused:verify,3,packed?8:4,args);
        }
    };
    // Isolate proposal + verification on identical synthetic logits. Time
    // both launch orders and exclude host transfers, prefill and TP collectives.
    auto timed = [&](bool packed) {
        CUevent start, stop;
        check(cuEventCreate(&start,0));
        check(cuEventCreate(&stop,0));
        check(cuEventRecord(start,nullptr));
        for (int i=0;i<16;++i) {
            step(packed,0);
            step(packed,1);
            decide(packed);
        }
        check(cuEventRecord(stop,nullptr));
        check(cuEventSynchronize(stop));
        float ms;
        check(cuEventElapsedTime(&ms,start,stop));
        check(cuEventDestroy(start));
        check(cuEventDestroy(stop));
        return ms / 16;
    };
    // Exercise broad, tied, peaked, masked, overflow, and near-zero logits
    for (int r=0;r<48;++r) {
        float t[8],p[8],m[8];
        uint64_t sd[16];
        if (r%8==0) {
            std::vector<uint16_t> x(16*V),y(24*V);
            for (int i=0;i<8;++i) {
                int mode=r/8;
                auto draw=[&](int j) {
                    float noise=float(rng()%65536)/65536;
                    switch(mode) {
                        case 0:return bf(j%4 ? -9984.f : noise*5.f);
                        case 1:return bf(noise * .002f - .001f);
                        case 2:return bf(-float(j%8));
                        case 3:return bf(j%113==0 ? -1.f : -32.f);
                        case 4:return bf(j%2048==0 ? 11.f : 0.f);
                        default:return bf(noise*3.f-6.f);
                    }
                };
                for (int j=0;j<2;++j) {
                    auto a=x.data()+(j*8+i)*V;
                    for (int z=0;z<V;++z) a[z]=draw(z);
                    if (mode==0 || mode==5)
                        for (int z=0;z<32;++z) a[rng()%V]=bf(12.f - z*.21f);
                    auto dest=y.data()+(i*3+j)*V;
                    if ((i+j)%3==0) std::copy(a,a+V,dest);
                    else for (int z=0;z<V;++z) dest[z]=draw(z);
                }
                for (int z=0;z<V;++z) y[(i*3+2)*V+z]=draw(z);
            }
            check(cuMemcpyHtoD(input,x.data(),16*row));
            check(cuMemcpyHtoD(target,y.data(),24*row));
        }
        for (int i=0;i<8;++i) {
            int c=(r+i)%8;
            t[i]=c==0?0.f:(c==1?.001f:(.15f*c));
            p[i]=std::array<float,8>{1.f,.1f,.5f,.8f,.95f,.98f,.9999f,1.f}[c];
            m[i]=r%3==0?.02f:0.f;
            sd[i]=rng(); sd[8+i]=rng();
            auto &o=params[i/4];
            o.temps[i%4]=t[i]; o.top[i%4]=p[i]; o.low[i%4]=m[i]; o.seeds[i%4]=rng();
        }
        if (r%8==7) for (int i=0;i<8;++i) {
            auto &o=params[i/4];
            o.temps[i%4]=t[i]=.6f;
            o.top[i%4]=p[i]=.95f;
            o.low[i%4]=m[i]=0.f;
        }
        check(cuMemcpyHtoD(temps,t,32)); check(cuMemcpyHtoD(top,p,32));
        check(cuMemcpyHtoD(low,m,32)); check(cuMemcpyHtoD(seeds,sd,128));
        for(int j=0;j<2;++j) { step(false,j); step(true,j); }
        equal(ref,arena,row*16,"packed logits",r);
        equal(p0,p1,64,"proposals",r);
        int a[16], tokens[24]{};
        check(cuMemcpyDtoH(a,p0,64));
        for(int i=0;i<8;++i) for(int j=0;j<2;++j) tokens[3*i+j]=a[8*j+i];
        check(cuMemcpyHtoD(ids,tokens,96));
        check(cuMemsetD8(out0,0xca,96)); check(cuMemsetD8(out1,0xca,96));
        decide(false); decide(true);
        equal(out0,out1,96,"verification",r);
        if (r%8==7) {
            float a0=timed(false), a1=timed(true);
            float b1=timed(true), b0=timed(false);
            std::printf("profile %d old %.4f new %.4f ms\n", r/8,(a0+b0)/2,(a1+b1)/2);
        }
        check(cuMemcpyDtoH(tokens,out1,96));
        for(int i=0;i<8;++i) if(t[i]>0) {
            for(int j=0;j<2;++j) (tokens[3*i+j]<0 ? rejected : accepted)++;
            bonus++;
        }
    }
    if (!accepted || !rejected || !bonus) return 1;
    std::printf("768 proposals and packed rows identical, %d accept, %d residual, %d bonus decisions identical\n",accepted,rejected,bonus);
    for(auto ptr:{input,target,ref,arena,temps,top,low,seeds,ids,out0,out1,p0,p1}) check(cuMemFree(ptr));
    check(cuModuleUnload(updated)); check(cuModuleUnload(old));
    check(cuDevicePrimaryCtxRelease(dev));
}
