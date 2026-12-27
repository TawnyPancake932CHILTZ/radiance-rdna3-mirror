// RDNA3 form of RDNA4 IQR's narrow tile: decode a 16x128 weight unit into
// per-wave LDS, reuse it across sixteen activation rows, fold per K128 scale.
// gfx11's inputs replicate all sixteen K bytes; D holds interleaved weight rows.
template<class F,bool GATED=false>
__global__ __launch_bounds__(GATED?256:128) void iqr_narrow(Ctx c,const int8_t* x,const float* xs,
    uint16_t* y,uint32_t M,uint32_t N,uint32_t xld,uint32_t sld,uint32_t yld,GatedOut go){
    using D=Dec<F>;
    const uint32_t tid=threadIdx.x,lane=tid&31,wave0=tid>>5,r=lane&15,h=lane>>4;
    constexpr uint32_t waves=GATED?8:4;
    const uint32_t half=GATED?wave0/4:0,wave=GATED?wave0%4:wave0;
    const uint32_t rt=blockIdx.x+half*(N/32),m0=blockIdx.y*16;
    __shared__ __attribute__((aligned(16))) uint8_t tr[waves][kTrBytes];
    __shared__ float part[waves][256];
    r3di_fp8::f8v sum=r3di_fp8::acc_zero();
    typename D::Raw cur=D::fetch(c,rt,wave,lane,wave<c.nkb),next;
    for(uint32_t kb=wave;kb<c.nkb;kb+=4){
        if(kb+4<c.nkb)next=D::fetch(c,rt,kb+4,lane,true);
        uint32_t w[16];D::template rows<false>(cur,c,1.0f,w);
#pragma unroll
        for(uint32_t q=0;q<16;++q)*(uint32_t*)(tr[wave0]+q*kTrPitch+4*lane)=w[q];
        __builtin_amdgcn_fence(__ATOMIC_RELEASE,"wavefront","local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"wavefront","local");
        r3di_fp8::i8v acc={0,0,0,0,0,0,0,0};
#pragma unroll
        for(uint32_t ks=0;ks<8;++ks){
            auto wp=(const uint32_t*)(tr[wave0]+r*kTrPitch+ks*16);
            auto xp=(const uint32_t*)(x+(size_t)min(m0+r,M-1)*xld+kb*128+ks*16);
            r3di_fp8::i4v a={int(wp[0]),int(wp[1]),int(wp[2]),int(wp[3])};
            r3di_fp8::i4v b={int(xp[0]),int(xp[1]),int(xp[2]),int(xp[3])};
            acc=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a,true,b,acc,false);
        }
        const float act_scale=xs[(size_t)min(m0+r,M-1)*sld+(kb>>c.scale_shift)];
#pragma unroll
        for(int j=0;j<8;++j) {
            const float scale=act_scale*fold_f32<F>(c,rt*16+2*j+h,kb);
            sum[j]=fmaf(float(acc[j]),scale,sum[j]);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE,"wavefront","local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"wavefront","local");
        if(kb+4<c.nkb)cur=next;
    }
#pragma unroll
    for(int j=0;j<8;++j)part[wave0][r*16+2*j+h]=sum[j];
    __syncthreads();
    for(uint32_t i=tid;i<256 && (!GATED || tid<128);i+=128){
        const uint32_t m=m0+i/16,n=rt*16+i%16;
        float v=part[0][i]+part[1][i];v+=part[2][i];v+=part[3][i];
        if constexpr(GATED) {
            float u=part[4][i]+part[5][i];u+=part[6][i];u+=part[7][i];
            if(m<M)gated_put(go,m,n,v*row_scale<F>(c,n),u*row_scale<F>(c,n+go.n));
        } else if(m<M)y[(size_t)m*yld+n]=r3di_bf16(v*row_scale<F>(c,n));
    }
    if constexpr(GATED)gated_tail(go,M,waves);
}
