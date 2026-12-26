// Q45 grouped W2, derived from the TensorFold kernels in Alexbob0's Q45
// (mistral5_turbo.cuh and mistral5_exl3.cuh, Apache-2.0).
// Modified here to transpose the MMA, pipeline weight loads and swizzle
// shared output. Keep four workers per split and the original FP32 order.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "helpers.cuh"

namespace {
using namespace ml5_exl3;
constexpr int K = 7168, N = 1536, routes = 10, stride = N/16*24;

template<bool shuffle>
__device__ __forceinline__ void fetch(const uint32_t* src, int lane,
                                      uint32_t (&raw)[shuffle ? 8 : 16],
                                      const CachePolicy<4>& policy) {
    if constexpr (shuffle) {
        int word, offset;
        lane_start<3>(lane, word, offset);
        #pragma unroll
        for (int j=0;j<8;j++)
            asm("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
                : "=r"(raw[j]) : "l"(src+j*24+word), "l"(policy.first));
    } else {
        load_step_words<3>(src, lane, raw, policy);
    }
}

template<bool shuffle, int minBlocks>
__device__ __forceinline__ void grouped(
    const half *x, const uint32_t *weights, const half *scale,
    const int *token, const int *slot, const int *expert, const int *start,
    const int *count, const int *num, const float *routing, float *partials) {
    int tile=blockIdx.z;
    if(tile>=*num) return;
    const int warp=threadIdx.x/32, lane=threadIdx.x%32, g=lane/4, t=lane%4;
    const int col=blockIdx.x*128, split=blockIdx.y;
    const int e=expert[tile], cnt=count[tile];
    const uint32_t *w=weights+int64_t(e)*(K/16)*stride+blockIdx.x*192;
    constexpr int steps=K/(16*4*4);
    const int begin=(split*4+warp)*steps;
    __shared__ __align__(16) float red[4][8][128];
    __shared__ int route[8];
    __shared__ float wt[8];
    CachePolicy<4> policy;
    if(cnt>8)policy.first=policy.last;
    for(int base=0;base<cnt;base+=8) {
        if(base) __syncthreads();
        const int nr=min(cnt-base,8);
        if(threadIdx.x<nr){
            int i=start[tile]+base+threadIdx.x;
            int id=token[i]*routes+slot[i];
            route[threadIdx.x]=id;
            wt[threadIdx.x]=routing[id];
        }
        constexpr int words=shuffle?8:16;
        uint32_t cur[words],next[words];
        fetch<shuffle>(w+begin*stride,lane,cur,policy);
        __syncthreads();
        const half *in=x+route[min(g,nr-1)]*K+2*t;
        float acc[8][4]={};
        #pragma unroll 1
        for(int i=0;i<steps;i++){
            int k=begin+i;
            if(i+1<steps)fetch<shuffle>(w+(k+1)*stride,lane,next,policy);
            const uint32_t act[2]={
                policy.activation(reinterpret_cast<const uint32_t*>(in+k*16)),
                policy.activation(reinterpret_cast<const uint32_t*>(in+k*16+8))};
            #pragma unroll
            for(int j=0;j<8;j++){
                uint32_t b0[2],b1[2];
                if constexpr (shuffle) {
                    // At three bits per state, lanes 2 and 3 of each quad
                    // share the first word. Skip the duplicate, wrap at 32.
                    uint32_t pair[16];
                    pair[0]=cur[j];
                    pair[1]=__shfl_sync(0xffffffffu,cur[j],(lane+1+(t==2))&31);
                    decode_lane_from_raw<3>(pair,0,lane,b0,b1);
                } else {
                    decode_lane_from_raw<3>(cur,j,lane,b0,b1);
                }
                const uint32_t a[4]={b0[0],b1[0],b0[1],b1[1]};
                mma16816_f16(acc[j],a,act);
            }
            if(i+1<steps){
                #pragma unroll
                for(int j=0;j<words;j++)cur[j]=next[j];
            }
        }
        if(2*t<nr){
            #pragma unroll
            for(int j=0;j<8;j++){
                #pragma unroll
                for(int h=0;h<2;h++){
                    int dest=(j*16+h*8+g)^(t*8);
                    red[warp][2*t][dest]=acc[j][2*h];
                    red[warp][2*t+1][dest]=acc[j][2*h+1];
                }
            }
        }
        __syncthreads();
        for(int r=warp;r<nr;r+=4) {
            const int at=(lane*4)^((r/2)*8);
            float4 sum=*reinterpret_cast<const float4*>(&red[0][r][at]);
            #pragma unroll
            for(int p=1;p<4;p++){
                float4 a=*reinterpret_cast<const float4*>(&red[p][r][at]);
                sum.x+=a.x;sum.y+=a.y;sum.z+=a.z;sum.w+=a.w;
            }
            float v[4]={sum.x,sum.y,sum.z,sum.w},sv[4];
            fwht128(v,lane);
            load4_f16(scale+e*N+col+lane*4,sv);
            const float factor=wt[r]*HAD_SCALE;
            float *dst=partials+(route[r]*4+split)*N+col+lane*4;
            *reinterpret_cast<float4*>(dst)=make_float4(v[0]*factor*sv[0],v[1]*factor*sv[1],
                                                        v[2]*factor*sv[2],v[3]*factor*sv[3]);
        }
    }
}
}

#define ENTRY(NAME, SHUFFLE, BLOCKS) \
extern "C" __global__ void __launch_bounds__(128,BLOCKS) NAME( \
    const half* x, const uint32_t* w, const half* sv, const int* tok, const int* sl, \
    const int* exp, const int* start, const int* cnt, const int* num, const float* wt, \
    float* out, int topk, int n, int k) { \
    grouped<SHUFFLE,BLOCKS>(x,w,sv,tok,sl,exp,start,cnt,num,wt,out); \
}
ENTRY(q45_w2_transpose,false,1)
ENTRY(q45_w2_shuffle,true,1)
ENTRY(q45_w2_compact,true,5)
ENTRY(q45_w2_plain5,false,5)
ENTRY(q45_w2_plain4,false,4)
ENTRY(q45_w2_shuffle4,true,4)
