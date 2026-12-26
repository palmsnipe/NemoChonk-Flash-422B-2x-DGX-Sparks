// Offline feasibility probe. No service path calls this binary.
// Reference: FP64 dot products on the rotated, dequantized output matrix,
// NOT the production split-K accumulation. Never certify the latter with this bound.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include <random>
#include <stdexcept>
#define CK(x) do { if ((int)(x)!=0) {fprintf(stderr,"failure %s line %d\n",#x,__LINE__);exit(1);} } while(0)
constexpr int K=5632, R=131072, C=64, G=K/C;
constexpr int U=256;
using BF=__nv_bfloat16;
template<class T> T *buf(size_t n) {T *p; CK(cudaMalloc(&p,n*sizeof(T)));return p;}
void readpart(FILE *f,long offset,void *p,size_t bytes){
    if(fseek(f,offset,SEEK_SET)) throw std::runtime_error("seek");
    std::vector<char> data(4<<20);
    for(size_t i=0;i<bytes;i+=data.size()){
        size_t m=std::min(bytes-i,data.size());
        if(fread(data.data(),1,m,f)!=m) throw std::runtime_error("read");
        CK(cudaMemcpy((char*)p+i,data.data(),m,cudaMemcpyHostToDevice));
    }
}
// Rotate each output group so a certifying bound can be computed per vocabulary row.
__global__ void rotate(BF *w,const half *sv){
    __shared__ float t[128][33];
    int col=blockIdx.x*32+threadIdx.x, y=threadIdx.y;
    int base=blockIdx.y*128;
    float a[8];
    for(int j=0;j<8;j++) t[y+16*j][threadIdx.x]=__bfloat162float(w[(base+y+16*j)*K+col]);
    for(int step=1;step<128;step*=2){
        __syncthreads();
        for(int j=0;j<8;j++){
            int i=y+16*j;
            a[j]=t[i^step][threadIdx.x]+((i&step)?-1.f:1.f)*t[i][threadIdx.x];
        }
        __syncthreads();
        for(int j=0;j<8;j++) t[y+16*j][threadIdx.x]=a[j];
    }
    for(int j=0;j<8;j++){
        int r=base+y+16*j;
        w[r*K+col]=__float2bfloat16_rn(a[j]*0.08838834764831845f*__half2float(sv[r]));
    }
}
__global__ void pack(const BF *w,unsigned char *q, float *scale,double *err){
    int r=blockIdx.x,i=threadIdx.x;
    __shared__ double sum[128];
    double e=0;
    if(i<G){
        int p=r*K+i*C;
        float m=0;
        for(int j=0;j<C;j++)m=fmaxf(m,fabsf(__bfloat162float(w[p+j])));
        float s=m>0?m/7.f:1;
        scale[r*G+i]=s;
        for(int j=0;j<C;j+=2){
            int byte=0;
            for(int l=0;l<2;l++){
                float v=__bfloat162float(w[p+j+l]);
                int u=max(-7,min(7,__float2int_rn(v/s)));
                double diff=(double)v-(double)u*s;
                e+=diff*diff;
                byte|=(u+7)<<(4*l);
            }
            q[(p+j)/2]=byte;
        }
    }
    sum[i]=e;
    for(int step=64;step;step/=2){__syncthreads();if(i<step) sum[i]+=sum[i+step];}
    if(!i) err[r]=sqrt(sum[0])*(1.+1e-10);
}
template<bool proxy>
__global__ void score(const BF *w,const unsigned char *q,const float *scale,const float *x,double *out,const int *ids){
    int r=ids?ids[blockIdx.x]:blockIdx.x,i=threadIdx.x;
    double v=0;
    for(int j=i;j<K;j+=128){
        double a;
        if(proxy) a=(double)scale[r*G+j/C]*((int)((q[(r*K+j)/2]>>((j&1)*4))&15)-7);
        else a=__bfloat162float(w[r*K+j]);
        v+=x[j]*a;
    }
    __shared__ double tmp[128];
    tmp[i]=v;
    for(int step=64;step;step/=2){__syncthreads();if(i<step) tmp[i]+=tmp[i+step];}
    if(!i) out[r]=tmp[0];
}
int main(int argc,char **argv){
    if(argc!=6) return 2;
    const int rank=atoi(argv[1]); if(rank!=0&&rank!=1) return 2;
    FILE *file=fopen(argv[2],"rb");if(!file)return 2;
    auto trellis=buf<unsigned char>(size_t(K)*R*6/8);
    auto sv=buf<half>(R);
    auto w=buf<BF>(K*R);
    long rowBytes=R*16*6/8;
    for(int k=0;k<K/16;k++)readpart(file,atol(argv[3])+(2*k+rank)*rowBytes,trellis+k*rowBytes,rowBytes);
    readpart(file,atol(argv[4])+rank*R*2,sv,R*2);
    fclose(file);
    CUmodule mod;CUfunction fun;
    CK(cuModuleLoad(&mod,argv[5]));
    CK(cuModuleGetFunction(&fun,mod,"tf_ml5_exl3_dequant_k6_to_bf16"));
    int zero=0,n=R,d=K;
    void *args[]={&trellis,&w,&zero,&n,&n,&d};
    CK(cuLaunchKernel(fun,K/16,R/64,1,128,1,1,0,nullptr,args,nullptr));
    rotate<<<dim3(K/32,R/128),dim3(32,16)>>>(w,sv);
    CK(cudaDeviceSynchronize()); CK(cudaFree(trellis));
    auto q=buf<unsigned char>(R*K/2);
    auto sc=buf<float>(R*G);
    auto er=buf<double>(R);
    pack<<<R,128>>>(w,q,sc,er);
    std::vector<double> err(R),ref(R),proxy(R),test(R);
    std::vector<float> x(K);
    std::vector<int> ids;
    auto dx=buf<float>(K);auto out=buf<double>(R);auto di=buf<int>(U);
    CK(cudaMemcpy(err.data(),er,R*8,cudaMemcpyDeviceToHost));
    std::mt19937 gen(113);
    std::normal_distribution<float> normal;
    for(int a=0;a<16;a++){
        double norm=0;
        for(float &v:x){v=normal(gen);norm+=double(v)*v;}
        norm=sqrt(norm);
        CK(cudaMemcpy(dx,x.data(),4*K,cudaMemcpyHostToDevice));
        cudaEvent_t start,mid,end;
        CK(cudaEventCreate(&start)); CK(cudaEventCreate(&mid)); CK(cudaEventCreate(&end));
        CK(cudaEventRecord(start));
        score<false><<<R,128>>>(w,q,sc,dx,out,nullptr);
        CK(cudaEventRecord(mid));
        CK(cudaMemcpy(ref.data(),out,R*8,cudaMemcpyDeviceToHost));
        float full,approx;
        CK(cudaEventElapsedTime(&full,start,mid));
        CK(cudaEventRecord(mid));
        score<true><<<R,128>>>(w,q,sc,dx,out,nullptr);
        CK(cudaEventRecord(end));
        CK(cudaMemcpy(proxy.data(),out,R*8,cudaMemcpyDeviceToHost));
        CK(cudaEventElapsedTime(&approx,mid,end));
        int best=std::max_element(proxy.begin(),proxy.end())-proxy.begin();
        double cutoff=ref[best]; // an exact incumbent makes this screen optimistic
        ids.clear();
        for(int i=0;i<R;i++){
            double margin=norm*err[i]+1e-9*(1+fabs(proxy[i]));
            if(!std::isfinite(ref[i]+proxy[i]+margin)||fabs(ref[i]-proxy[i])>margin)return 3;
            if(proxy[i]+margin>=cutoff)ids.push_back(i);
        }
        if(ids.empty())return 4;
        bool fallback=ids.size()>U;
        if(!fallback) CK(cudaMemcpy(di,ids.data(),4*ids.size(),cudaMemcpyHostToDevice));
        CK(cudaMemset(out,0,R*8));
        score<false><<<fallback?R:ids.size(),128>>>(w,q,sc,dx,out,fallback?nullptr:di);
        CK(cudaMemcpy(test.data(),out,R*8,cudaMemcpyDeviceToHost));
        int winner=std::max_element(ref.begin(),ref.end())-ref.begin();
        if(!fallback&&!std::binary_search(ids.begin(),ids.end(),winner)) return 5;
        if(test[winner]!=ref[winner]||ref[winner]<=0||std::max_element(test.begin(),test.end())-test.begin()!=winner)return 6;
        printf("%d,%d,%zu,%d,%.4f,%.4f,%d\n",rank,a,ids.size(),int(fallback),full,approx,best==winner);
        CK(cudaEventDestroy(start)); CK(cudaEventDestroy(mid)); CK(cudaEventDestroy(end));
    }
}
