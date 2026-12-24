// Q45 FITQ2 conformance test. Compare the packed output to upstream golden
// hashes and the projections against an independent scalar A8 reference.
#include "kernels.cu"
#include <cstdio>
#include <cmath>
#include <vector>
#include <cstdlib>
#define CUDA(x) do {auto err=(x);if (err!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(err)); exit(1);}}while(0)
template<int W> __global__ void tiles(const u32 *p,u32 *out) {
    int i=blockIdx.x;
    out[i*64+threadIdx.x]=decode4<W>(p+i*W,threadIdx.x);
}
u32 next(u32 &x){ x^=x<<13;x^=x>>17;x^=x<<5;return x;}
template<class T> T *buf(size_t n){
    T *p;
    CUDA(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}
void fwht(float *x) {
    for(int s=1;s<128;s*=2) for(int i=0;i<128;i++) if(!(i&s)){
        float a=x[i], b=x[i+s];
        x[i]=a+b; x[i+s]=a-b;
    }
    for(int i=0;i<128;i++) x[i]/=sqrtf(128.f);
}
float sign(const u32 *x,int i){return x[i/32]&(1u<<(i%32))?-1.f:1.f;}
template<int W> void test(int mode) {
    constexpr int K=256,N=256,B=(W==28?10:5),nt=256;
    u32 *p=buf<u32>(nt*W), *q=buf<u32>(nt*64),*meta=buf<u32>(2*(N+(N+K)/32));
    auto x=buf<bf>(B*K),y=buf<bf>(B*N);
    auto a8=buf<Block>(B*K/128);
    auto z=buf<float>(B*N);
    auto ids=buf<int>(B);
    u32 seed=0x12345678;
    for(int i=0;i<nt*W;i++) p[i]=next(seed);
    for(int i=0;i<B*K;i++) x[i]=bf(float(int(next(seed)%201)-100)/64);
    for(int i=0;i<B;i++) ids[i]= i%3-1;
    for(int i=0;i<2;i++){
        auto m=meta+i*(N+(N+K)/32);
        for(int j=0;j<N;j++) ((float*)m)[j]=(1+(next(seed)%128))/2048.f;
        for(int j=N;j<N+(N+K)/32;j++)m[j]=next(seed);
    }
    tiles<W><<<nt,64>>>(p,q);
    CUDA(cudaDeviceSynchronize());
    if(mode==1 || mode==0 || mode==3) fwrite(q,1,nt*256,stdout);
    // The second expert reuses the stream with different row scales/signs.
    auto weights=buf<u32>(2*nt*W);
    for(int i=0;i<2*nt*W;i++) weights[i]=p[i%(nt*W)];
    auto sel=W==28?ids:nullptr;
    fitq_input<<<dim3(K/128,B),128>>>(x,meta,sel,a8,N,K,mode);
    if(W==28)fitq_35<<<dim3(N/16,B),128>>>(weights,meta,sel,a8,z,N,K,B);
    if(W==40)fitq_5x4<<<dim3(N/16,(B+3)/4),128>>>(weights,meta,sel,a8,z,N,K,B);
    if(W==48)fitq_6x4<<<dim3(N/16,(B+3)/4),128>>>(weights,meta,sel,a8,z,N,K,B);
    fitq_output<<<dim3(N/128,B),128>>>(z,meta,sel,y,N,K,mode);
    CUDA(cudaDeviceSynchronize());
    double err=0, norm=0;
    for(int row=0;row<B;row++){
        int e=sel?ids[row]:0;
        float a[K],out[N]={};
        auto m=meta+(e>0?e:0)*(N+(N+K)/32);
        if(e>=0){
            for(int j=0;j<K;j++)a[j]=float(x[(mode==1?row/10:row)*K+j])*sign(m+N,j);
            for(int j=0;j<K;j+=128){
                fwht(a+j);
                float mx=0;
                for(int c=0;c<128;c++)mx=fmaxf(mx,fabsf(a[j+c]));
                float scale=mx>0?mx/127:1;
                for(int c=0;c<128;c++) a[j+c]=nearbyintf(a[j+c]/scale)*scale;
            }
            for(int i=0;i<N;i++) {
                double sum=0;
                for(int j=0;j<K;j++){
                    int ix=(j/16*(N/16)+i/16)*256+(i%16)*16+j%16;
                    float w=float(((unsigned char*)q)[ix])-(W==28?21.f:W==40?114.5f:120.f);
                    sum+=w*a[j];
                }
                out[i]=sum*((float*)m)[i]*(W==28?0.14546477794647217f:W==40?0.033017490059137344f:0.0354977548122406f);
            }
            if(mode!=3) {
                for(int i=0;i<N;i+=128)fwht(out+i);
                for(int i=0;i<N;i++)out[i]*=sign(m+N+K/32,i);
            }
            if(mode==1)for(float &v:out){v=fmaxf(0,16*tanhf(v/16));v*=v;}
        }
        for(int i=0;i<N;i++){
            double d=double(float(y[row*N+i]))-out[i];
            err+=d*d; norm+=out[i]*out[i];
        }
    }
    fprintf(stderr,"W=%d mode=%d relative RMS = %.6f\n",W,mode,sqrt(err/norm));
    if(!(sqrt(err/norm)<0.005)) exit(1);
}
int main(){test<28>(1);test<28>(2);test<40>(0);test<48>(3);}
