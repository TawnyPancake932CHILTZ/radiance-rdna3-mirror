// Pinned libr4d/r4d_gemm_iqr.hip's MAD/row-F32 GEMV specialization:
// prefetch packed codes, dot the hash bytes directly, periodically remove the
// integer dot results, and reduce sixteen rows together. No expanded weights.
// The upstream biased-float shortcut exceeded the independent long-K error
// bound here, so retain exact int32 conversion at each scale block.
__device__ inline float iqr_red16(float (&a)[16],uint32_t lane){
    float b[8],c[4],d[2];
#pragma unroll
    for(int q=0;q<16;++q)a[q]+=__shfl_xor(a[q],1);
#pragma unroll
    for(int j=0;j<8;++j){float v=(lane&1)?float(a[8+j]):float(a[j]);b[j]=v+__shfl_xor(v,2);}
#pragma unroll
    for(int j=0;j<4;++j){float v=(lane&2)?float(b[4+j]):float(b[j]);c[j]=v+__shfl_xor(v,4);}
#pragma unroll
    for(int j=0;j<2;++j){float v=(lane&4)?float(c[2+j]):float(c[j]);d[j]=v+__shfl_xor(v,8);}
    float v=(lane&8)?float(d[1]):float(d[0]);return v+__shfl_xor(v,16);
}
__device__ inline uint32_t iqr_redrow(uint32_t lane){
    return (lane&1)<<3|(lane&2)<<1|(lane&4)>>1|(lane&8)>>3;
}
template<class F,uint32_t KW,bool GATED=false>
__global__ __launch_bounds__((GATED?2:1)*KW*32) void iqr_gemv(Ctx c,const int8_t* x,const float* xs,uint16_t* y,GatedOut go){
    using D=Dec<F,true>;
    static_assert(F::KIND==kTrellisMad && F::LRB==0 &&
                  (F::SC==kRowF32 || F::SC==kBf16), "specialized MAD scale path");
    const uint32_t tid=threadIdx.x,lane=tid&31,wave0=tid>>5;
    const uint32_t half=GATED?wave0/KW:0,wave=GATED?wave0%KW:wave0;
    const uint32_t rt=blockIdx.x+half*(c.N/32);
    __shared__ float sums[(GATED?2:1)*KW][16];
    float acc[16]={};
    typename D::Raw cur=D::fetch(c,rt,wave,lane,wave<c.nkb),next;
    for(uint32_t kb=wave;kb<c.nkb;kb+=KW){
        if(kb+KW<c.nkb)next=D::fetch(c,rt,kb+KW,lane,true);
        uint32_t xv=*(const uint32_t*)(x+kb*128+4*lane),xx[4],hash[16][4];
        D::hashes(cur,c,hash);
#pragma unroll
        for(int e=0;e<4;++e)xx[e]=__builtin_amdgcn_perm(0u,xv,e*0x01010101u);
        const int bias=-__builtin_amdgcn_sudot4(true,(int)xv,false,0x7e7e7e7e,0,false);
#pragma unroll
        for(int q=0;q<16;++q){
            int v=bias;
#pragma unroll
            for(int e=0;e<4;++e)v=__builtin_amdgcn_sudot4(false,(int)hash[q][e],true,(int)xx[e],v,false);
            const float scale=xs[kb>>c.scale_shift]*fold_f32<F>(c,rt*16+q,kb);
            acc[q]=fmaf(float(v),scale,acc[q]);
        }
        if(kb+KW<c.nkb)cur=next;
    }
    float v=iqr_red16(acc,lane);if(lane<16)sums[wave0][lane]=v;
    __syncthreads();
    if(tid<16){
        float total=0;
#pragma unroll
        for(uint32_t w=0;w<KW;++w)total+=sums[w][tid];
        const uint32_t row=rt*16+iqr_redrow(tid);
        if constexpr(GATED) {
            float up=0;
#pragma unroll
            for(uint32_t w=0;w<KW;++w)up+=sums[KW+w][tid];
            gated_put(go,0,row,total*row_scale<F>(c,row),up*row_scale<F>(c,row+go.n));
        } else y[row]=r3di_bf16(total*row_scale<F>(c,row));
    }
    if constexpr(GATED)gated_tail(go,1,2*KW);
}
