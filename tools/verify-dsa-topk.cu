// Compare exact index order with the reference cubin, including recency ties.
// Usage: verify-dsa-topk reference.cubin candidate.cubin [more.cubin ...]
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
#define CHECK(expr) do { auto rc=(expr); if(rc!=0){std::fprintf(stderr,"%s line %d code %d\n",#expr,__LINE__,int(rc)); std::exit(2);} }while(0)

constexpr int rows=64, stride=1048576, topk=2048, offset=64;
template<class T> T* allocate(size_t n){
    T* p; CHECK(cudaMalloc(&p, n*sizeof(T))); return p;
}

int main(int argc, char** argv){
    if(argc<3) return 2;
    CHECK(cudaFree(nullptr));
    const int builds=argc-1;
    std::vector<CUmodule> modules(builds);
    std::vector<CUfunction> kernel(builds);
    for(int j=0;j<builds;++j){
        CHECK(cuModuleLoad(&modules[j],argv[j+1]));
        CHECK(cuModuleGetFunction(&kernel[j],modules[j],"tf_ml5_dsa_topk_select"));
    }
    float* scores=allocate<float>(size_t(rows)*stride);
    int* positions=allocate<int>(rows+offset);
    int* indices=allocate<int>((rows+offset)*topk);
    std::vector<int> pos(rows),gold(rows*topk),out(rows*topk),order(builds);
    std::iota(order.begin(),order.end(),0);
    std::vector<float> data(size_t(rows)*stride);
    std::mt19937 rng(78211);
    int ofs=offset, count=rows, ms=stride, k=topk;
    void* args[]={&scores,&positions,&indices,&ofs,&count,&ms,&k};
    auto launch=[&](int j){
        CHECK(cuLaunchKernel(kernel[j],count,1,1,512,1,1,0,nullptr,args,nullptr));
    };
    cudaEvent_t start,end;
    CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&end));
    std::puts("case,length,rows,build,mismatches,median_us");
    for(int mode=0;mode<5;++mode){
        for(auto& x:data){
            const unsigned z=rng();
            if(mode==4){
                // Raw IEEE bits include both signs, subnormals and nonfinite values.
                static_assert(sizeof(z)==sizeof(x));
                std::memcpy(&x,&z,sizeof(x));
                continue;
            }
            x=mode==0 ? int(z)*1e-8f : mode==1 ? float(z%8) : mode==2 ? 0.0f : 1.f+float(z%4)*1e-6f;
        }
        CHECK(cudaMemcpy(scores,data.data(),data.size()*sizeof(float),cudaMemcpyHostToDevice));
        for(int n:{2112,4097,8193,32768,131072,262144,524288,524287,622592,1048576}){
            for(int i=0;i<rows;++i) pos[i]=n-rows+i;
            CHECK(cudaMemcpy(positions+offset,pos.data(),rows*sizeof(int),cudaMemcpyHostToDevice));
            std::vector<std::vector<float>> times(builds);
            for(int j=0;j<builds;++j){
                CHECK(cudaMemset(indices,0xff,(rows+offset)*topk*sizeof(int)));
                launch(j);
                CHECK(cudaMemcpy(out.data(),indices+offset*topk,out.size()*sizeof(int),cudaMemcpyDeviceToHost));
                if(j==0)gold=out;
                int mismatch=0;
                for(size_t i=0;i<out.size();++i)
                    mismatch+=out[i]!=gold[i] || out[i]<0 || out[i]>pos[i/topk];
                if(mismatch){std::fprintf(stderr,"case=%d n=%d build=%d mismatch=%d\n",mode,n,j,mismatch);return 1;}
            }
            const int reps=mode==0?21:3;
            for(int r=0;r<reps;++r){
                std::shuffle(order.begin(),order.end(),rng);
                for(int j:order){
                    CHECK(cudaEventRecord(start)); launch(j); CHECK(cudaEventRecord(end));
                    CHECK(cudaEventSynchronize(end)); float elapsed;
                    CHECK(cudaEventElapsedTime(&elapsed,start,end)); times[j].push_back(1000*elapsed);
                }
            }
            for(int j=0;j<builds;++j){
                auto& t=times[j];std::sort(t.begin(),t.end());
                std::printf("%d,%d,%d,%d,0,%.3f\n",mode,n,rows,j,t[t.size()/2]);
            }
            std::fflush(stdout);
        }
    }
    for(auto m:modules) CHECK(cuModuleUnload(m));
    return 0;
}
