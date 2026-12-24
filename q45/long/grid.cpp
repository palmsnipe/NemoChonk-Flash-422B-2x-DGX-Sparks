// Exercise Q45's installed FP8 grid-stride score kernels without model weights.
#include <cuda.h>
#include <algorithm>
#include <vector>
#include <random>
#include <cstdio>
#include <cstdlib>
#define CU(expr) do {CUresult code=(expr); if(code){const char *msg=nullptr;cuGetErrorString(code,&msg);fprintf(stderr,"%d: %s\n",__LINE__,msg);exit(1);}} while(0)
static CUdeviceptr alloc(size_t bytes) {
    CUdeviceptr p;
    CU(cuMemAlloc(&p,bytes));
    return p;
}
int main(int argc, char**argv){
    if(argc!=2)return 2;
    CU(cuInit(0)); CUdevice dev; CUcontext ctx;
    CU(cuDeviceGet(&dev,0));CU(cuDevicePrimaryCtxRetain(&ctx,dev));CU(cuCtxSetCurrent(ctx));
    CUmodule mod;CU(cuModuleLoad(&mod,argv[1]));
    CUstream stream;CU(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
    int offset=0, maxseq=524288, heads=8, top=2048;
    auto q=alloc(24*8*128*2),w=alloc(24*8*4),key=alloc(maxseq*128),sc=alloc(maxseq*4);
    auto slots=alloc(24*4),pos=alloc(24*4),out=alloc(24*maxseq*4);
    CU(cuMemsetD16(q,0x3e80,24*8*128));CU(cuMemsetD32(w,0x3f800000,24*8));
    CU(cuMemsetD32(sc,0x3f400000,maxseq));CU(cuMemsetD32(slots,0,24));
    std::vector<unsigned char> bytes(maxseq*128);
    std::mt19937 rng(70);
    for(auto &v:bytes) v=rng()%0x60;
    CU(cuMemcpyHtoD(key,bytes.data(),bytes.size())); CU(cuCtxSynchronize());
    int tests=0;
    for (int nq:{1,2,4}) for (int rows:{1,4,8,24}){
        CUfunction f;
        CU(cuModuleGetFunction(&f,mod,nq==4?"tf_ml5_dsa_index_score_fp8_nq4":nq==2?"tf_ml5_dsa_index_score_fp8_nq2":"tf_ml5_dsa_index_score_fp8"));
        int gy=(rows+nq-1)/nq;
        void *args[]={&q,&w,&key,&sc,&slots,&pos,&out,&offset,&rows,&maxseq,&heads,&top};
        CUgraph g; CUgraphExec exec;CUgraphNode node;
        CU(cuGraphCreate(&g,0));
        CUDA_KERNEL_NODE_PARAMS p={};p.func=f;p.gridDimX=512;p.gridDimY=gy;p.gridDimZ=1;
        p.blockDimX=256;p.blockDimY=1;p.blockDimZ=1;p.kernelParams=args;
        CU(cuGraphAddKernelNode(&node,g,nullptr,0,&p));
        CU(cuGraphInstantiateWithFlags(&exec,g,0));
        CUevent a,b;CU(cuEventCreate(&a,0));CU(cuEventCreate(&b,0));
        for (int len:{2049,4096,4097,32768,65536,65537,131072,524288,8193}){
            std::vector<int> positions(rows);
            for(int i=0;i<rows;i++) positions[i]=len-rows+i;
            CU(cuMemcpyHtoD(pos,positions.data(),rows*4));
            int gx=16;
            while(gx<512 && gx*256<len)gx*=2;
            std::vector<int> ref(rows*len),got(rows*len);
            float us[2];
            for(int opt=0;opt<2;opt++){
                CU(cuGraphKernelNodeGetParams(node,&p));
                p.gridDimX=opt?gx:512;
                CU(cuGraphExecKernelNodeSetParams(exec,node,&p));
                CU(cuMemsetD32Async(out,0xffffffff,rows*maxseq,stream));
                CU(cuGraphLaunch(exec,stream));CU(cuEventRecord(a,stream));
                int count=std::max(2,std::min(100,5000000/(rows*len)));
                for(int j=0;j<count;j++)CU(cuGraphLaunch(exec,stream));
                CU(cuEventRecord(b,stream));CU(cuEventSynchronize(b));float ms;
                CU(cuEventElapsedTime(&ms,a,b));us[opt]=ms*1000/count;
                for(int i=0;i<rows;i++) CU(cuMemcpyDtoH((opt?got:ref).data()+i*len,out+size_t(i)*maxseq*4,len*4));
            }
            if(ref!=got || ref.back()==-1){fprintf(stderr,"mismatch %d %d %d\n",nq,rows,len);return 1;}
            tests++;
            printf("%d %d %d %d %.3f %.3f\n",nq,rows,len,gx,us[0],us[1]);
        }
        CU(cuEventDestroy(a));CU(cuEventDestroy(b));CU(cuGraphExecDestroy(exec));CU(cuGraphDestroy(g));
    }
    for(auto p:{q,w,key,sc,slots,pos,out}) CU(cuMemFree(p));
    CU(cuModuleUnload(mod));CU(cuStreamDestroy(stream));CU(cuDevicePrimaryCtxRelease(dev));
    printf("%d exact grid comparisons passed\n",tests);
}
