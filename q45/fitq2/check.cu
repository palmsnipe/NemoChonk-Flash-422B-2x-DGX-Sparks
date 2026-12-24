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
    std::vector<bf> reference(y,y+B*N);
    auto map=buf<int>(1+9*(256+(B+7)/8));
    for(int split : {1,4}) {
        if(W==28) {
            if(split==4) continue;
            fitq_routes<<<1,256>>>(sel,map,B);
            fitq_m35<<<dim3(N/16,257),32>>>(weights,meta,map,a8,z,N,K,B);
        } else if(W==40) {
            if(split==4) fitq_s5<<<dim3(N/16,(B+7)/8),128>>>(weights,meta,nullptr,a8,z,N,K,B);
            else fitq_m5<<<dim3(N/16,(B+7)/8),32>>>(weights,meta,nullptr,a8,z,N,K,B);
        } else {
            if(split==4) fitq_s6<<<dim3(N/16,(B+7)/8),128>>>(weights,meta,nullptr,a8,z,N,K,B);
            else fitq_m6<<<dim3(N/16,(B+7)/8),32>>>(weights,meta,nullptr,a8,z,N,K,B);
        }
        fitq_output<<<dim3(N/128,B),128>>>(z,meta,sel,y,N,K,mode);
        CUDA(cudaDeviceSynchronize());
        double delta=0, magnitude=0;
        for(int j=0;j<B*N;j++){
            double v=float(reference[j]),d=float(y[j])-v;
            delta+=d*d;magnitude+=v*v;
        }
        fprintf(stderr,"MMA W=%d mode=%d split=%d delta RMS %.6f\n",W,mode,split,sqrt(delta/magnitude));
        if(!(sqrt(delta/magnitude)<0.001)) exit(2);
    }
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
// Non-uniform routing, remote experts, a partial tile and a full 512-token chunk.
void routing(int rows) {
    constexpr int N=128,K=1536,E=256;
    auto p=buf<u32>(E*N*K/256*28);
    auto m=buf<u32>(E*(N+(N+K)/32));
    auto x=buf<Block>(rows*K/128);
    auto ids=buf<int>(rows);
    auto map=buf<int>(1+9*(E+(rows+7)/8));
    auto z=buf<float>(rows*N), ref=buf<float>(rows*N);
    u32 seed=30887;
    for(int i=0;i<E*N*K/256*28;i++)p[i]=next(seed);
    for(int i=0;i<E*(N+(N+K)/32);i++)((float*)m)[i]=1.f;
    for(int i=0;i<rows;i++){
        ids[i]=(i%7==0)?255:int(next(seed)%512)-256;
        for(int j=0;j<K/128;j++){
            Block &a=x[i*(K/128)+j];
            for(int &v:a.q) v=next(seed);
            a.scale=float((next(seed)&4095)+1)*0.000001f;
        }
    }
    fitq_routes<<<1,256>>>(ids,map,rows);
    fitq_35<<<dim3(N/16,rows),128>>>(p,m,ids,x,ref,N,K,rows);
    fitq_m35<<<dim3(N/16,E+(rows+7)/8),32>>>(p,m,map,x,z,N,K,rows);
    CUDA(cudaDeviceSynchronize());
    double err=0,norm=0;
    std::vector<int> seen(rows);
    if (map[0]<0 || map[0]>E+(rows+7)/8) exit(3);
    for(int t=0;t<map[0];t++)for(int j=0;j<8;j++){
        int id=map[2+9*t+j];
        if(id<0)continue;
        if(id>=rows || ids[id]!=map[1+9*t] || ++seen[id]!=1) exit(4);
    }
    for(int i=0;i<rows;i++){
        if(seen[i]!=int(ids[i]>=0))exit(5);
        if(ids[i]<0)continue;
        for(int j=0;j<N;j++){
            double r=ref[i*N+j],v=z[i*N+j]-r;
            err+=v*v;norm+=r*r;
        }
    }
    fprintf(stderr,"Routed %d rows, reference delta RMS %.8f\n",rows,sqrt(err/norm));
    if(!(sqrt(err/norm)<0.00001))exit(6);
    for(void *v:std::vector<void*>{p,m,x,ids,map,z,ref}) CUDA(cudaFree(v));
}
int main(){
    test<28>(1);test<28>(2);test<40>(0);test<48>(3);
    routing(490);routing(5120);
}
