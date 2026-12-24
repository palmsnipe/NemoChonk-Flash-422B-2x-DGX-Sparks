// A block of eight routes shares each expert tile. Build this map once for
// both W1 and W2, and scatter the FP32 sums back into the original row order.
// A negative ID is a remote expert. fitq_output zeroes its contribution.
extern "C" __global__ void fitq_routes(const int *ids, int *map, int rows) {
    __shared__ int counts[256], start[256];
    int t = threadIdx.x;
    counts[t] = 0;
    __syncthreads();
    for (int i=t;i<rows;i+=256) if (ids[i]>=0) atomicAdd(&counts[ids[i]],1);
    __syncthreads();
    if (!t) {
        int total=0;
        for (int i=0;i<256;i++) {
            start[i]=total;
            total+=(counts[i]+7)/8;
        }
        map[0]=total;
    }
    __syncthreads();
    for (int j=0;j<(counts[t]+7)/8;j++) {
        int *tile=map+1+9*(start[t]+j);
        tile[0]=t;
        #pragma unroll
        for (int k=1;k<=8;k++) tile[k]=-1;
    }
    counts[t]=0;
    __syncthreads();
    for (int i=t;i<rows;i+=256) {
        int e=ids[i];
        if (e<0) continue;
        int j=atomicAdd(&counts[e],1);
        map[2+9*(start[e]+j/8)+(j&7)]=i;
    }
}

// Each warp computes 16 output features for eight inputs. Apply each
// activation scale only after reducing the entire 128-element rotation.
template<int W,int Split>
__device__ __forceinline__ void tile8(const u32 *p, const u32 *meta, const int *map,
                                      const Block *x, float *z, int n,int k,int rows) {
    int warp=threadIdx.x>>5, lane=threadIdx.x&31;
    int by=blockIdx.y, bx=blockIdx.x;
    int group=lane>>2, c=lane&3;
    int e=0, idx=by*8+group;
    const int *list=nullptr;
    if constexpr (W==28) {
        if (by>=map[0]) return;
        list=map+1+by*9;
        e=list[0];
        idx=list[1+group];
        p+=size_t(e)*(k/16)*(n/16)*W;
    }
    bool valid=idx>=0 && idx<rows;
    int ng=k/128;
    const Block *in=x+(valid?idx:0)*ng;
    float sums[4]={};
    constexpr int center=W==28 ? 21 : W==40 ? 115 : 120;
    const int pitch=(n/16)*W;
    for(int g=warp;g<ng;g+=Split) {
        int d0=0,d1=0,d2=0,d3=0;
        int cor=0;
        const u32 *w=p+(8*g)*pitch+bx*W;
        #pragma unroll
        for (int h=0;h<4;h++) {
            u32 a0=__vsub4(decode4<W>(w+(2*h)*pitch,lane),center*0x01010101u);
            u32 a1=__vsub4(decode4<W>(w+(2*h)*pitch,lane+32),center*0x01010101u);
            u32 a2=__vsub4(decode4<W>(w+(2*h+1)*pitch,lane),center*0x01010101u);
            u32 a3=__vsub4(decode4<W>(w+(2*h+1)*pitch,lane+32),center*0x01010101u);
            int b0=in[g].q[h*8+c], b1=in[g].q[h*8+4+c];
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3)
                         : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            if constexpr (W==40) cor=__dp4a(b1,0x01010101,__dp4a(b0,0x01010101,cor));
        }
        if constexpr (W==40) {
            cor+=__shfl_xor_sync(~0u,cor,1);
            cor+=__shfl_xor_sync(~0u,cor,2);
            int ca=__shfl_sync(~0u,cor,8*c), cb=__shfl_sync(~0u,cor,8*c+4);
            d0=2*d0+ca; d1=2*d1+cb; d2=2*d2+ca; d3=2*d3+cb;
        }
        float scale=in[g].scale;
        float sa=__shfl_sync(~0u,scale,8*c),sb=__shfl_sync(~0u,scale,8*c+4);
        sums[0]+=sa*d0;sums[1]+=sb*d1;
        sums[2]+=sa*d2;sums[3]+=sb*d3;
    }
    if constexpr (Split>1) {
        __shared__ float partial[Split-1][4][32];
        if (warp) {
            #pragma unroll
            for(int j=0;j<4;j++) partial[warp-1][j][lane]=sums[j];
        }
        __syncthreads();
        if(warp) return;
        #pragma unroll
        for(int h=0;h<Split-1;h++) {
            #pragma unroll
            for(int j=0;j<4;j++) sums[j]+=partial[h][j][lane];
        }
    }
    #pragma unroll
    for(int j=0;j<4;j++){
        int r=16*bx+group+8*(j>>1);
        int s=2*c+(j&1);
        int b=W==28 ? list[1+s] : 8*by+s;
        float sc=reinterpret_cast<const float*>(meta+e*stride(n,k))[r] *
            (W==28 ? 0.14546477794647217f : W==40 ? 0.016508745029568672f : 0.0354977548122406f);
        if (b>=0 && b<rows) z[b*n+r]=sums[j]*sc;
    }
}

#define MM(name,W,S) extern "C" __global__ void name(const u32 *p, const u32 *meta, \
    const int *map, const Block *x, float *z, int n, int k, int rows) { \
    tile8<W,S>(p,meta,map,x,z,n,k,rows); }
MM(fitq_m35,28,1)
MM(fitq_m5,40,1)
MM(fitq_m6,48,1)
MM(fitq_s5,40,4)
MM(fitq_s6,48,4)
