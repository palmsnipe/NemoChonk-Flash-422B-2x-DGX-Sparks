// FITQ 2.0 A8 operations for the pinned NemoChonk 3.5 bpw checkpoint.
// One 16x16 tile per ring. See Morrowmake/fitq and TensorFold #11425.
#include <cuda_bf16.h>
#include <stdint.h>
using bf = __nv_bfloat16;
using u32 = uint32_t;
static __device__ __constant__ u32 k0[] = {0xa4b0a0d3,0x56a38bfb,0x67bc822d,0xed744423};
static __device__ __constant__ u32 k1[] = {0xca260199,0xe0a3bae7,0x30541ca5,0x6764aa37};

__device__ __forceinline__ u32 nib(u32 x) {
    return (x & 0x0f0f0f0fu) + ((x >> 4) & 0x0f0f0f0fu);
}
template<int W> __device__ __forceinline__ u32 decode4(const u32 *p, int t) {
    constexpr int step = W == 28 ? 6 : 8;
    constexpr int count = step * 2;
    int end = (t+1)*step;
    int i = (end-1)/32;
    u32 x = __funnelshift_r(p[i], p[i == 0 ? count-1 : i-1], (32-end)&31);
    if (W == 28) x &= 0xffffffu;
    u32 c = nib(x*k0[t&3]);
    p += count;
    if (W == 28) return c + 4*((p[t/4] >> (2*(t&3))) & 0x03030303u);
    u32 b = x*k1[t&3];
    if (W == 48) return 3*(c+nib(b))+4*((p[t/2] >> (4*(t&1))) & 0x0f0f0f0fu);
    p += 3*(t/8);
    int s = t & 7;
    u32 f = s < 6 ? ((p[s/2] >> (3*(s&1))) & 0x07070707u)
        : s == 6 ? (((p[0]>>6)&0x03030303u) | ((p[1]>>4)&0x04040404u))
                 : (((p[1]>>7)&0x01010101u) | ((p[2]>>5)&0x06060606u));
    return 4*(c+(b & 0x0f0f0f0fu))+7*f;
}

// Unitary FWHT128. One CTA per input/output block, one value per lane.
__device__ __forceinline__ float rotate128(float v, float *s) {
    int j = threadIdx.x;
    #pragma unroll
    for(int bit=1;bit<=16;bit*=2) {
        float other = __shfl_xor_sync(~0u,v,bit);
        v = other + ((j&bit) ? -v : v);
    }
    s[j] = v;
    __syncthreads();
    float a = s[j^32] + ((j&32) ? -v : v);
    float b = s[j^96] + ((j&32) ? -s[j^64] : s[j^64]);
    return (b + ((j&64) ? -a : a)) * 0.08838834764831845f;
}
__device__ __forceinline__ float sign_of(const u32 *p, int i) {
    return (p[i/32] >> (i%32)) & 1 ? -1.f : 1.f;
}
struct Block { int q[32]; float scale; };
__device__ __forceinline__ int stride(int n, int k) {
    return n + (n+k)/32;
}
// mode 0 = dense, 1 = W1, 2 = W2, 3 = unrotated output head.
extern "C" __global__ void fitq_input(const bf *x, const u32 *meta, const int *ids,
                                      Block *out, int n, int k, int mode) {
    __shared__ float tmp[128];
    int row = blockIdx.y, t=threadIdx.x, i = blockIdx.x*128+t;
    int e = ids ? ids[row] : 0;
    if (e < 0) return;
    float v = float(x[(mode==1 ? row/10 : row)*k+i]) * sign_of(meta+e*stride(n,k)+n,i);
    v=rotate128(v,tmp);
    __syncthreads();
    float m = fabsf(v);
    for(int h=16;h;h/=2) m=fmaxf(m,__shfl_xor_sync(~0u,m,h));
    if (!(t&31)) tmp[t/32] = m;
    __syncthreads();
    m = fmaxf(fmaxf(tmp[0],tmp[1]),fmaxf(tmp[2],tmp[3]));
    float sc = m > 0.f ? m/127.f : 1.f;
    Block &dst=out[row*(k/128)+blockIdx.x];
    reinterpret_cast<signed char*>(dst.q)[t]=max(-127,min(127,__float2int_rn(v/sc)));
    if (!t) dst.scale=sc;
}

// A block handles one 16-row output tile. Each half covers alternating input tiles.
// Integer dot products are rescaled separately for every activation block.
template<int W,int Batch> __device__ void multiply(const u32 *p, const u32 *meta,
    const int *ids, const Block *x, float *z, int n, int k, int rows) {
    __shared__ float partial[Batch][16];
    int tid=threadIdx.x, t=tid&63, col=t&3, side=tid>>6;
    int b = blockIdx.y*Batch, r = blockIdx.x*16+t/4;
    int e = ids ? ids[b] : 0;
    if(e<0) return;
    p += size_t(e)*(k/16)*(n/16)*W;
    float sums[Batch]={};
    for(int g=0;g<k/128;g++){
        int acc[Batch]={};
        #pragma unroll
        for(int i=0;i<4;i++) {
            int tile=i*2+side;
            auto q=decode4<W>(p+((g*8+tile)*(n/16)+blockIdx.x)*W,t);
            // The fq5 centre is a half integer, handled as an exact correction.
            int centre = W==28 ? 21 : W==40 ? 115 : 120;
            int w = int((q ^ 0x80808080u));
            #pragma unroll
            for(int j=0;j<Batch;j++){
                int a = b+j<rows ? x[(b+j)*(k/128)+g].q[4*tile+col] : 0;
                int dot=__dp4a(w,a,0), total=__dp4a(0x01010101,a,0);
                acc[j] += (W==40 ? 2*dot+27*total : dot+(128-centre)*total);
            }
        }
        #pragma unroll
        for(int j=0;j<Batch;j++) if(b+j<rows)
            sums[j] += acc[j]*x[(b+j)*(k/128)+g].scale;
    }
    #pragma unroll
    for(int j=0;j<Batch;j++) {
        float v=sums[j];
        v += __shfl_xor_sync(~0u,v,2);
        v += __shfl_xor_sync(~0u,v,1);
        sums[j]=v;
        if(side && !col) partial[j][t/4]=v;
    }
    __syncthreads();
    if(!side && !col) {
        float sc = reinterpret_cast<const float*>(meta+e*stride(n,k))[r] *
            (W==28 ? 0.14546477794647217f : W==40 ? 0.016508745029568672f : 0.0354977548122406f);
        #pragma unroll
        for(int j=0;j<Batch;j++) if(b+j<rows)
            z[(b+j)*n+r] = (sums[j]+partial[j][t/4])*sc;
    }
}
#define MAT(name,W,B) extern "C" __global__ void name(const u32 *p, const u32 *meta, \
    const int *ids, const Block *x, float *z, int n, int k, int rows) { \
    multiply<W,B>(p,meta,ids,x,z,n,k,rows); }
MAT(fitq_35,28,1)
MAT(fitq_5,40,1)
MAT(fitq_6,48,1)
MAT(fitq_5x4,40,4)
MAT(fitq_6x4,48,4)
extern "C" __global__ void fitq_output(const float *z, const u32 *meta, const int *ids,
                                       bf *out, int n, int k, int mode) {
    __shared__ float tmp[128];
    int row=blockIdx.y, i=blockIdx.x*128+threadIdx.x;
    int e=ids ? ids[row] : 0;
    if (e<0) {out[row*n+i]=bf(0.f);return;}
    float v=z[row*n+i];
    if(mode!=3) v=rotate128(v,tmp)*sign_of(meta+e*stride(n,k)+n+k/32,i);
    if(mode==1){
        v=fmaxf(0.f,16.f*tanhf(v*(1.f/16.f)));
        v*=v;
    }
    out[row*n+i]=bf(v);
}
extern "C" __global__ void fitq_merge(const bf *partial, const float *weights, bf *y) {
    int row=blockIdx.y, i=blockIdx.x*128+threadIdx.x;
    float v=0;
    #pragma unroll
    for(int j=0;j<10;j++) v+=weights[row*10+j]*float(partial[(row*10+j)*1536+i]);
    y[row*1536+i]=bf(v);
}
#include "mma.cuh"
