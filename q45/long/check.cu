// Build on both nodes with the exact same generated headers as the cubin.
#ifdef Q45_MEDIUM
#include "medium.cu"
#else
#include "parallel.cu"
#endif
#include <algorithm>
#include <vector>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define CHECK(x) do { auto err=(x); if(err!=cudaSuccess){fprintf(stderr,"%s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(err));exit(1);} } while(0)

constexpr int stride=524288;
constexpr int k=2048;
constexpr int offset=3;
struct Test {
    int *pos, *ref, *out;
    float *scores;
    Test() {
        CHECK(cudaMalloc(&scores,64ul*stride*4));
        CHECK(cudaMalloc(&pos,64*4));
        CHECK(cudaMalloc(&ref,64*k*4));
        CHECK(cudaMalloc(&out,64*k*4));
    }
    ~Test() {cudaFree(out);cudaFree(ref);cudaFree(pos);cudaFree(scores);}
    void run(int rows,bool split) {
        if (!split) tf_ml5_dsa_topk_select<<<rows,512>>>(scores,pos,ref,offset,rows,stride,k);
        else {
            chunked::lc_count<<<dim3(16,rows),256>>>(scores,pos,out,offset,rows,stride,k);
            chunked::lc_cut<<<rows,512>>>(scores,pos,out,offset,rows,stride,k);
            chunked::lc_pack<<<dim3(16,rows),256>>>(scores,pos,out,offset,rows,stride,k);
            chunked::lc_final<<<rows,512>>>(scores,pos,out,offset,rows,stride,k);
        }
    }
    float measure(int rows,bool split) {
        cudaStream_t stream;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
        if(split) {
            chunked::lc_count<<<dim3(16,rows),256,0,stream>>>(scores,pos,out,offset,rows,stride,k);
            chunked::lc_cut<<<rows,512,0,stream>>>(scores,pos,out,offset,rows,stride,k);
            chunked::lc_pack<<<dim3(16,rows),256,0,stream>>>(scores,pos,out,offset,rows,stride,k);
            chunked::lc_final<<<rows,512,0,stream>>>(scores,pos,out,offset,rows,stride,k);
        } else tf_ml5_dsa_topk_select<<<rows,512,0,stream>>>(scores,pos,ref,offset,rows,stride,k);
        CHECK(cudaStreamEndCapture(stream,&graph));
        CHECK(cudaGraphInstantiate(&exec,graph,0));
        cudaEvent_t a,b;
        CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
        for(int j=0;j<5;j++) CHECK(cudaGraphLaunch(exec,stream));
        CHECK(cudaEventRecord(a,stream));
        for(int j=0;j<60;j++) CHECK(cudaGraphLaunch(exec,stream));
        CHECK(cudaEventRecord(b,stream));CHECK(cudaEventSynchronize(b));
        float ms; CHECK(cudaEventElapsedTime(&ms,a,b));
        CHECK(cudaEventDestroy(a));CHECK(cudaEventDestroy(b));
        CHECK(cudaGraphExecDestroy(exec));CHECK(cudaGraphDestroy(graph));CHECK(cudaStreamDestroy(stream));
        return ms*1000/60;
    }
};

// Probe the actual 64K follow-up positions without model weights. Use
// concentrated scores to exercise the exact reservoir-overflow path too.
static void boundary(Test& t) {
    std::mt19937 rng(15);
    std::vector<int> p(64), a(64*k), b(64*k);
    std::vector<float> x(24*stride);
    for (int mode=0; mode<3; ++mode) {
        std::normal_distribution<float> normal(2.0f, 0.25f);
        for (int row=0; row<24; ++row) {
            for (int j=0; j<65696; ++j) {
                float u=float(rng()%100000)/100000.0f;
                x[row*stride+j]=mode==0 ? 10*u-5 : mode==1 ? normal(rng) : 2+u*0.0001f;
            }
        }
        CHECK(cudaMemcpy(t.scores+40*stride,x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice));
        for (int size : {65588,65680}) for (int rows : {1,4,8,16,24}) {
            CHECK(cudaMemcpy(t.scores,t.scores+40*stride,rows*stride*sizeof(float),cudaMemcpyDeviceToDevice));
            for (int i=0; i<rows; ++i) p[offset+i]=size-1+i%3;
            CHECK(cudaMemcpy(t.pos,p.data(),p.size()*sizeof(int),cudaMemcpyHostToDevice));
            CHECK(cudaMemset(t.ref,0xff,a.size()*sizeof(int)));
            CHECK(cudaMemset(t.out,0xff,b.size()*sizeof(int)));
            t.run(rows,false);
            t.run(rows,true);
            CHECK(cudaGetLastError());
            CHECK(cudaMemcpy(a.data(),t.ref,a.size()*sizeof(int),cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(b.data(),t.out,b.size()*sizeof(int),cudaMemcpyDeviceToHost));
            if (a!=b) {
                fprintf(stderr,"boundary mismatch: mode %d size %d rows %d\n",mode,size,rows);
                exit(1);
            }
            for(int rep=0;rep<5;rep++) {
                bool first=(rep&1)!=0;
                float us[2];
                us[first]=t.measure(rows,first);
                us[!first]=t.measure(rows,!first);
                printf("%d %d %d %d %.3f %.3f\n",mode,size,rows,rep,us[0],us[1]);
            }
        }
    }
}

int main(int argc,char** argv) {
    Test t;
    if (argc==2 && std::strcmp(argv[1],"--boundary")==0) { boundary(t); return 0; }
    std::vector<int> p(64), a(64*k), b(64*k);
    std::mt19937 rng(15);
    std::vector<float> x(24*stride);
    int tests=0;
    for(int mode=0;mode<4;mode++){
        for(int i=0;i<int(x.size());i++){
            auto v=rng();
            if(!mode) x[i]=float(int(v%100000)-50000)/10000.0f;
            if(mode==1) x[i]=(i%101==0)?2.f:1.f;
            if(mode==2) x[i]=(v%59==0)?NAN:(v%31==0)?INFINITY:(v%13==0)?-INFINITY:(v&1)?-0.f:0.f;
            if(mode==3) x[i]=i%stride<2050?7.0f:-3.f;
        }
        CHECK(cudaMemcpy(t.scores+40*stride,x.data(),x.size()*4,cudaMemcpyHostToDevice));
        for(int size:{2048,2049,4096,8191,8192,8193,8194,12288,16384,32767,32768,32769,65535,65536,65537,131072,262145,524288}){
            for(int rows:{1,2,4,5,8,12,16,24}){
                CHECK(cudaMemcpy(t.scores,t.scores+40*stride,rows*stride*4,cudaMemcpyDeviceToDevice));
                for(int i=0;i<rows;i++) p[offset+i]=size-1-(mode==0?i:i%3==0?0:i*33);
                CHECK(cudaMemcpy(t.pos,p.data(),256,cudaMemcpyHostToDevice));
                CHECK(cudaMemset(t.ref,0xff,a.size()*4));CHECK(cudaMemset(t.out,0xff,b.size()*4));
                t.run(rows,false); t.run(rows,true);
                CHECK(cudaGetLastError());
                CHECK(cudaMemcpy(a.data(),t.ref,a.size()*4,cudaMemcpyDeviceToHost));
                CHECK(cudaMemcpy(b.data(),t.out,b.size()*4,cudaMemcpyDeviceToHost));
                if(a!=b){
                    int i=std::mismatch(a.begin(),a.end(),b.begin()).first-a.begin();
                    fprintf(stderr,"mode %d length %d rows %d mismatch at %d: %d != %d\n",mode,size,rows,i,a[i],b[i]);return 1;
                }
                ++tests;
                if(!mode && argc==1 && size>=8193 && size!=32769){
                    float ref=t.measure(rows,false), opt=t.measure(rows,true);
                    printf("%d %d %.2f %.2f %.2f\n",size,rows,ref,opt,ref/opt);fflush(stdout);
                }
            }
        }
    }
    printf("%d exact selector comparisons passed\n",tests);
}
