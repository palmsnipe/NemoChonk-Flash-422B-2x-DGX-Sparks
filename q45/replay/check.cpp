#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
// The same logits and effective variates must select the same token in the
// 8-wide proposal kernel and every row of the flat 24-row verifier.
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    check(cuInit(0));
    CUdevice dev; CUcontext ctx; CUmodule m, target;
    check(cuDeviceGet(&dev, 0)); check(cuDevicePrimaryCtxRetain(&ctx, dev));
    check(cuCtxSetCurrent(ctx));
    check(cuModuleLoad(&m, argv[1]));
    check(cuModuleLoad(&target, argv[2]));
    auto propose = kernel(m, "q45_propose");
    auto verify = kernel(target, "tf_ml5_sample_topp_bf16");
    int n=8, rows=24, v=262144, step=0;
    std::vector<uint16_t> logits(rows*v, bf(-100.f));
    float temps[24], ps[24], low[24];
    uint64_t seeds[24];
    int gold[8], ids[24];
    auto l=allocate(2*rows*v), t=allocate(sizeof temps), p=allocate(sizeof ps);
    auto mp=allocate(sizeof low), sd=allocate(sizeof seeds), out=allocate(sizeof ids);
    auto arena=allocate(2*rows*v);
    void* a[]={&l,&t,&p,&mp,&sd,&out,&n,&v,&arena,&step};
    void* b[]={&l,&t,&p,&mp,&sd,&out,&rows,&v};
    for(int r=0;r<rows;r++) for(int i=0;i<512;i++) logits[r*v+i]=bf(-.0123f*i);
    check(cuMemcpyHtoD(l,logits.data(),2*rows*v));
    int diff=0, control=0;
    for(int k=0;k<128;k++) {
        for(int r=0;r<rows;r++) {
            temps[r]=k%4==0?0.f:k%4==1?.6f:1.f;
            ps[r]=k%4==2?1.f:.95f;
            low[r]=k%4==3?.02f:0.f;
            seeds[r]=0x111232112ULL+31*k;
        }
        check(cuMemcpyHtoD(t,temps,sizeof temps));
        check(cuMemcpyHtoD(p,ps,sizeof ps));
        check(cuMemcpyHtoD(mp,low,sizeof low));
        check(cuMemcpyHtoD(sd,seeds,sizeof seeds));
        launch(propose,n,1,a); check(cuMemcpyDtoH(gold,out,sizeof gold));
        for(int id:gold) control+=id!=gold[0];
        for(int r=0;r<rows;r++) seeds[r]^=0x9e3779b97f4a7c15ULL*r;
        check(cuMemcpyHtoD(sd,seeds,sizeof seeds));
        launch(propose,n,1,a); check(cuMemcpyDtoH(gold,out,sizeof gold));
        launch(verify,rows,1,b); check(cuMemcpyDtoH(ids,out,sizeof ids));
        for(int r=0;r<rows;r++) diff+=ids[r]!=gold[r/3] || ids[r]!=gold[0] || ids[r]<0 || ids[r]>=512;
    }
    printf("control=%d/896 coupled=%d/3072 mismatches\n",control,diff);
    if (!control || diff) return 1;
    CUmodule signals;
    check(cuModuleLoad(&signals, argv[3]));
    auto concentration = kernel(signals, "q45_concentration");
    int width=3;
    auto probs=allocate(4*n*sizeof(float));
    void* c[]={&l,&probs,&width,&v};
    std::fill(logits.begin(), logits.end(), bf(-INFINITY));
    for (int i=0; i<n-1; ++i)
        for (int j=0; j<(1<<i); ++j) logits[i*width*v + j*257]=bf(1.f);
    logits[(n-1)*width*v]=bf(NAN);
    check(cuMemcpyHtoD(l,logits.data(),2*rows*v));
    launch(concentration,n,1,c);
    float actual[32];
    check(cuMemcpyDtoH(actual,probs,sizeof actual));
    for (int i=0; i<n; ++i) for (int j=0; j<4; ++j) {
        float expected = i==n-1 || j>=(1<<i) ? 0.f : 1.f/(1<<i);
        if (actual[i*4+j]!=expected) return 3;
    }
    puts("Top probabilities matched on 8 synthetic rows, including NaN fallback");
    return 0;
}
