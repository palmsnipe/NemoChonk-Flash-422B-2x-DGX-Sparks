// Derived from the Q45 TensorFold grouped kernels (Alexbob0, Apache-2.0).
// Warp exchange for packed words, optional 16-row reuse and streaming loads.
// Each warp still owns the same contiguous K quarter as the reference.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "helpers.cuh"

namespace {
using namespace ml5_exl3;
enum Policy { cached, streaming, unique24 };

template<Policy policy>
__device__ __forceinline__ void fetch(const uint32_t* src, int lane,
                                      uint32_t (&raw)[8], const CachePolicy<4>& p) {
    int word, offset;
    lane_start<3>(lane, word, offset);
    #pragma unroll
    for (int j=0; j<8; ++j) {
        if constexpr (policy == streaming) {
            raw[j] = p.weight(src+j*24+word);
        } else if constexpr (policy == unique24) {
            raw[j] = lane<24 ? p.weight(src+j*24+lane) : 0;
        } else {
            asm("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
                : "=r"(raw[j]) : "l"(src+j*24+word), "l"(p.first));
        }
    }
}

template<bool up, Policy policy, int batches>
__device__ __forceinline__ void project(
    const half *x, const uint32_t *weights, const half *scale, const half *su,
    const int *token, const int *slot, const int *expert, const int *start,
    const int *count, const int *num, const float *routing, void *output,
    float clamp, float inv) {
    constexpr int K=up?1536:7168, N=up?7168:1536, splits=up?1:4;
    constexpr int stride=N/16*24, steps=K/(16*splits*4);
    const int tile=up?blockIdx.y:blockIdx.z;
    if(tile>=*num) return;
    const int warp=threadIdx.x/32, lane=threadIdx.x%32, g=lane/4, t=lane%4;
    const int col=blockIdx.x*128, split=up?0:blockIdx.y;
    const int e=expert[tile], cnt=count[tile];
    const uint32_t *w=weights+int64_t(e)*(K/16)*stride+blockIdx.x*192;
    const int begin=(split*4+warp)*steps;
    __shared__ __align__(16) float red[4][8][128];
    __shared__ int route[8*batches];
    __shared__ float wt[8*batches];
    CachePolicy<4> p;
    if(cnt>8*batches) p.first=p.last;
    int word, off;
    lane_start<3>(lane, word, off);
    for(int base=0;base<cnt;base+=8*batches) {
        if(base) __syncthreads();
        const int nr=min(cnt-base,8*batches);
        if(threadIdx.x<nr){
            int i=start[tile]+base+threadIdx.x;
            int id=token[i]*10+slot[i];
            route[threadIdx.x]=id;
            if constexpr (!up) wt[threadIdx.x]=routing[id];
        }
        uint32_t cur[8],next[8];
        fetch<policy>(w+begin*stride,lane,cur,p);
        __syncthreads();
        const half *in[batches];
        #pragma unroll
        for(int b=0;b<batches;b++) in[b]=x+route[min(g+b*8,nr-1)]*K+2*t;
        float acc[batches][8][4]={};
        #pragma unroll 1
        for(int i=0;i<steps;i++) {
            int k=begin+i;
            if(i+1<steps) fetch<policy>(w+(k+1)*stride,lane,next,p);
            uint32_t act[batches][2];
            #pragma unroll
            for(int b=0;b<batches;b++) if(b==0 || nr>8){
                act[b][0]=p.activation(reinterpret_cast<const uint32_t*>(in[b]+k*16));
                act[b][1]=p.activation(reinterpret_cast<const uint32_t*>(in[b]+k*16+8));
            }
            #pragma unroll
            for(int j=0;j<8;j++){
                uint32_t pair[16],b0[2],b1[2];
                if constexpr (policy==unique24) {
                    pair[0]=__shfl_sync(0xffffffffu,cur[j],word);
                    pair[1]=__shfl_sync(0xffffffffu,cur[j],word==23?0:word+1);
                } else {
                    pair[0]=cur[j];
                    pair[1]=__shfl_sync(0xffffffffu,cur[j],(lane+1+(t==2))&31);
                }
                decode_lane_from_raw<3>(pair,0,lane,b0,b1);
                const uint32_t a[4]={b0[0],b1[0],b0[1],b1[1]};
                #pragma unroll
                for(int b=0;b<batches;b++) if(b==0 || nr>8) mma16816_f16(acc[b][j],a,act[b]);
            }
            if(i+1<steps){
                #pragma unroll
                for(int j=0;j<8;j++) cur[j]=next[j];
            }
        }
        // Reuse the same 16 KiB reduction scratch for each group of eight.
        #pragma unroll
        for(int b=0;b<batches;b++) if(b==0 || nr>8) {
            if(b) __syncthreads();
            const int rows=min(nr-8*b,8);
            if(2*t<rows){
                #pragma unroll
                for(int j=0;j<8;j++){
                    #pragma unroll
                    for(int h=0;h<2;h++){
                        int dest=(j*16+h*8+g)^(t*8);
                        red[warp][2*t][dest]=acc[b][j][2*h];
                        red[warp][2*t+1][dest]=acc[b][j][2*h+1];
                    }
                }
            }
            __syncthreads();
            for(int r=warp;r<rows;r+=4) {
                const int at=(lane*4)^((r/2)*8), idx=b*8+r;
                float4 sum=*reinterpret_cast<const float4*>(&red[0][r][at]);
                #pragma unroll
                for(int i=1;i<4;i++){
                    float4 a=*reinterpret_cast<const float4*>(&red[i][r][at]);
                    sum.x+=a.x;sum.y+=a.y;sum.z+=a.z;sum.w+=a.w;
                }
                float v[4]={sum.x,sum.y,sum.z,sum.w},sv[4];
                fwht128(v,lane);
                load4_f16(scale+e*N+col+lane*4,sv);
                if constexpr (up) {
                    float rot[4];
                    load4_f16(su+e*N+col+lane*4,rot);
                    #pragma unroll
                    for(int q=0;q<4;q++){
                        const float pre=v[q]*(HAD_SCALE*sv[q]);
                        const float c=clamp*tanhf(pre*inv);
                        const float rv=c>0.0f?c:0.0f;
                        v[q]=__bfloat162float(__float2bfloat16(rv*rv))*rot[q];
                    }
                    fwht128(v,lane);
                    #pragma unroll
                    for(int q=0;q<4;q++) v[q]*=HAD_SCALE;
                    store4_f16(static_cast<half*>(output)+route[idx]*N+col+lane*4,v);
                } else {
                    const float factor=wt[idx]*HAD_SCALE;
                    float *dst=static_cast<float*>(output)+(route[idx]*4+split)*N+col+lane*4;
                    *reinterpret_cast<float4*>(dst)=make_float4(v[0]*factor*sv[0],v[1]*factor*sv[1],
                                                                v[2]*factor*sv[2],v[3]*factor*sv[3]);
                }
            }
        }
    }
}
}

#define BOTH(NAME, MODE, B) \
extern "C" __global__ void __launch_bounds__(128) traffic_w1_##NAME( \
    const half* x, const uint32_t* w, const half* sv, const half* su, const int* tok, const int* sl, \
    const int* exp, const int* start, const int* cnt, const int* num, \
    void* out, int topk, int n, int k, float clamp, float inv) { \
    project<true,MODE,B>(x,w,sv,su,tok,sl,exp,start,cnt,num,nullptr,out,clamp,inv); \
} \
extern "C" __global__ void __launch_bounds__(128) traffic_w2_##NAME( \
    const half* x, const uint32_t* w, const half* sv, const int* tok, const int* sl, \
    const int* exp, const int* start, const int* cnt, const int* num, const float* wt, \
    float* out, int topk, int n, int k) { \
    project<false,MODE,B>(x,w,sv,nullptr,tok,sl,exp,start,cnt,num,wt,out,0,0); \
}
BOTH(cache8,cached,1)
BOTH(stream8,streaming,1)
BOTH(unique8,unique24,1)
BOTH(cache16,cached,2)
BOTH(stream16,streaming,2)
BOTH(unique16,unique24,2)
