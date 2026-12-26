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
#include <random>
#include <chrono>
static double time_us(CUfunction f,int rows,void**args) {
    for(int i=0;i<8;i++)launch(f,rows,1,args);
    check(cuCtxSynchronize());
    auto start=std::chrono::steady_clock::now();
    for(int i=0;i<128;i++)launch(f,rows,1,args);
    check(cuCtxSynchronize());
    return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/128;
}
int main(int argc,char**argv) {
    if (argc!=3) return 2;
    CUdevice dev; CUcontext ctx; CUmodule a,b;
    check(cuInit(0));check(cuDeviceGet(&dev,0));check(cuDevicePrimaryCtxRetain(&ctx,dev));
    check(cuCtxSetCurrent(ctx));check(cuModuleLoad(&a,argv[1]));check(cuModuleLoad(&b,argv[2]));
    auto ref=kernel(a,"tf_ml5_sample_topp_bf16"),test=kernel(b,"q45_certified");
    int n=24,v=262144;
    std::vector<uint16_t> logits(n*v);
    float temps[24], ps[24], low[24];
    uint64_t seeds[24];
    int gold[24],ids[24];
    auto l=allocate(2*n*v),t=allocate(sizeof temps),p=allocate(sizeof ps);
    auto mp=allocate(sizeof low),sd=allocate(sizeof seeds),out=allocate(sizeof ids);
    void* args[]={&l,&t,&p,&mp,&sd,&out,&n,&v};
    std::mt19937 gen(1145);
    int mismatch=0,total=0;
    for(int i=0;i<12;i++){
        for(int r=0;r<24;r++){
            auto row=logits.begin()+r*v;
            for(int j=0;j<v;j++) row[j]=bf(i==0&&j>=65536?-9984.f:float(int(gen()%3000)-2000)/100.f);
            if (i<3) for(int j=0;j<32;j++)row[gen()%v]=bf(23.f-0.25f*j);
            if (i==2) row[0]=bf(40);
            if (i==3) for(int j=0;j<32;j++)row[j*2048]=bf(24);
            if (i==4) std::fill(row,row+v,bf(-1));
            if (i==5) for(int j=0;j<12;j++) row[j]=bf(0.0f);
            if (i>5) for(int j=0;j<(i-5)*61;j++) row[gen()%v]=bf(17.f-(gen()%1200)*.01f);
        }
        check(cuMemcpyHtoD(l,logits.data(),2*24*v));
        for(int k=0;k<72;k++){
            for(int r=0;r<24;r++){
                temps[r]=k?float(gen()%201)*.01f:.6f;
                ps[r]=k?(k%4?float(1+gen()%9999)*.0001f:1.f):.95f;
                low[r]=k%3==0?0.f:float(gen()%201)*.001f;
                seeds[r]=uint64_t(gen())<<32|gen();
            }
            check(cuMemcpyHtoD(t,temps,sizeof temps));check(cuMemcpyHtoD(p,ps,sizeof ps));
            check(cuMemcpyHtoD(mp,low,sizeof low));check(cuMemcpyHtoD(sd,seeds,sizeof seeds));
            n=24;
            launch(ref,n,1,args);check(cuMemcpyDtoH(gold,out,sizeof gold));
            launch(test,n,1,args);check(cuMemcpyDtoH(ids,out,sizeof ids));
            for(int r=0;r<n;r++){mismatch+=ids[r]!=gold[r];total++;}
            if(!k&&i<=3){
                n=i==0?8:24;
                double first=time_us(ref,n,args),second=time_us(test,n,args);
                printf("case=%d rows=%d reference_us=%.2f new_us=%.2f\n",i,n,first,second);
            }
        }
    }
    printf("mismatches=%d/%d\n",mismatch,total);
    return mismatch!=0;
}
