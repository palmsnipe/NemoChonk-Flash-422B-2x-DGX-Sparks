// Exact Q45 2048-selection for small long-context decode batches.
// Each virtual row uses scratch in *unused rows* of the existing 64-row
// score tile. Stream order keeps the top-k output and score inputs disjoint.
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include "order.cuh"
#include "q17_select.cuh"

namespace chunked {
constexpr int parts = 16, bins = 4096, capacity = 3584, start = 65536;
struct Row {
    alignas(16) unsigned short counts[parts][bins];
    unsigned prefix, remaining, size;
    unsigned offsets[parts];
    uint2 entries[capacity];
};
static_assert(sizeof(Row) < (1 << 19));

// Monotone coarse bins keep seven mantissa bits around ordinary scores.
// Saturated bins are never used as a threshold. Q17 handles those rows.
__device__ inline unsigned bucket(unsigned key) {
    unsigned hi=key>>16;
    int base=120<<7;
    if (hi>=32768) return min(4095,2048+max(0,int(hi)-32768-base));
    return 4095-min(4095,2048+max(0,32767-int(hi)-base));
}
__device__ inline unsigned lower_bound_key(unsigned b) {
    unsigned base=120<<7;
    return (b>=2048 ? b-2048+32768+base : 32768-base-(2048-b))<<16;
}
#define ARGS const float *scores, const int *pos, int *out, int offset, int rows, int stride, int k
__device__ inline Row &scratch(const float *scores, int rows, int stride, int r) {
    return reinterpret_cast<Row *>(const_cast<float *>(scores) + size_t(rows)*stride)[r];
}
__device__ inline int span(int size) { return ((size+parts*256-1)/(parts*256))*256; }

// First radix digit. Each partition owns a contiguous interval, including
// when its last 256-element stripe runs past the causal tail.
extern "C" __global__ void lc_count(ARGS) {
    const int r=blockIdx.y, p=blockIdx.x, size=pos[r+offset]+1, t=threadIdx.x;
    if (size < start) return;
    __shared__ unsigned h[bins];
    for(int i=t;i<bins;i+=256) h[i]=0;
    __syncthreads();
    const int step=span(size), stop=min(size,(p+1)*step);
    for(int j=p*step+t;j<stop;j+=256) {
        const unsigned key=ml5_f32_to_ordered_u32(scores[r*stride+j]);
        atomicAdd(&h[bucket(key)],1u);
    }
    __syncthreads();
    Row &s=scratch(scores,rows,stride,r);
    for(int i=t;i<bins;i+=256) s.counts[p][i]=h[i];
}

__device__ __forceinline__ unsigned scan(unsigned v) {
    #pragma unroll
    for (int i=1;i<32;i*=2) {
        unsigned a=__shfl_up_sync(~0u,v,i);
        if ((threadIdx.x&31)>=i) v+=a;
    }
    return v;
}

// Find the unique coarse bin containing rank k, then compute a stable base
// for each partition. If the reservoir overflows, final uses stock Q17.
extern "C" __global__ void lc_cut(ARGS) {
    const int r=blockIdx.x, t=threadIdx.x, warp=t/32, lane=t%32;
    if (pos[r+offset]+1 < start) return;
    Row &s=scratch(scores,rows,stride,r);
    __shared__ unsigned sums[16], threshold, needed, count;
    unsigned v[8]={}, acc=0;
    #pragma unroll 4
    for(int p=0;p<parts;p++) {
        uint4 packed=reinterpret_cast<const uint4*>(s.counts[p])[511-t];
        unsigned d[4]={packed.x,packed.y,packed.z,packed.w};
        #pragma unroll
        for(int i=0;i<4;i++){
            v[7-2*i]+=d[i]&65535u;
            v[6-2*i]+=d[i]>>16;
        }
    }
    #pragma unroll
    for(int i=0;i<8;i++) acc+=v[i];
    unsigned base=scan(acc)-acc;
    if(lane==31) sums[warp]=base+acc;
    __syncthreads();
    for(int j=0;j<warp;j++) base+=sums[j];
    if(base<k && base+acc>=k) {
        for(int b=0;b<8;b++) {
            if(base+v[b]>=k) {
                threshold=bins-1-8*t-b;
                needed=k-base;
                count=base+v[b];
                break;
            }
            base+=v[b];
        }
    }
    __syncthreads();
    if(!t) {
        s.prefix=lower_bound_key(threshold);
        s.remaining=needed;
        s.size=(threshold==0 || threshold==4095 || threshold==2048 || threshold==2047)?capacity+1:count;
    }
    if(count>capacity) return;
    unsigned local=0;
    for(int b=threshold+lane;b<bins;b+=32) local+=s.counts[warp][b];
    unsigned total=scan(local);
    __syncthreads();
    if(lane==31) sums[warp]=total;
    __syncthreads();
    if(warp==0) {
        unsigned c=lane<parts?sums[lane]:0;
        const unsigned prefix=scan(c)-c;
        if(lane<parts) s.offsets[lane]=prefix;
    }
}

extern "C" __global__ void lc_pack(ARGS) {
    const int r=blockIdx.y, p=blockIdx.x, size=pos[r+offset]+1, t=threadIdx.x;
    if(size<start) return;
    Row &s=scratch(scores,rows,stride,r);
    if(s.size>capacity) return;
    const int step=span(size), stop=min(size,(p+1)*step), lane=t%32, warp=t/32;
    unsigned cur=s.offsets[p];
    const unsigned end=p==parts-1?s.size:s.offsets[p+1];
    if(cur==end) return;
    __shared__ unsigned prefix[8], total;
    for(int j=p*step;j<stop;j+=256) {
        const unsigned key=j+t<stop?ml5_f32_to_ordered_u32(scores[r*stride+j+t]):0;
        const bool hit=j+t<stop && key>=s.prefix;
        const unsigned bits=__ballot_sync(~0u,hit);
        if(!lane) prefix[warp]=__popc(bits);
        __syncthreads();
        if(!warp) {
            unsigned n=lane<8?prefix[lane]:0;
            unsigned v=scan(n);
            if(lane<8) prefix[lane]=v-n;
            if(lane==7) total=v;
        }
        __syncthreads();
        if(hit) s.entries[cur+prefix[warp]+__popc(bits&((1u<<lane)-1))]=make_uint2(key,j+t);
        cur+=total;
        __syncthreads();
        if(cur==end) break;
    }
}

// Pinned Q17 with its first pass populated by the three kernels above.
// Preserves the original two remaining radix passes and recency tie break.
#include "finish.cuh"
extern "C" __global__ void __launch_bounds__(512) lc_final(ARGS) {
    finish_select<4,12,3584,false,true,0>(scores,pos,out,offset,rows,stride,k);
}
#undef ARGS
}
