// Radiance v2 libr4d/r4d_gemm_iqr.hip's paired gate/up and last-arriver
// epilogue. gfx11 keeps its native GEMV / WMMA arithmetic; no device-name tuning.
struct GatedOut {
    uint16_t* H;
    int8_t* Q;
    float* S;
    uint16_t* Yb;
    unsigned* cnt;
    uint32_t n,q_ld,s_ld,y_ld;
    int act;
};
__device__ inline void gated_put(const GatedOut& go,uint32_t m,uint32_t col,float vg,float vu) {
    const float g=__uint_as_float(uint32_t(r3di_bf16(vg))<<16);
    const float u=__uint_as_float(uint32_t(r3di_bf16(vu))<<16);
    const float a=(go.act?1.0f:g)/(1.0f+expf(-g));
    const uint16_t h=r3di_bf16(a*u);
    go.H[(size_t)m*go.n+col]=h;
    if(go.Yb)go.Yb[(size_t)m*go.y_ld+col]=h;
}
__device__ inline void gated_tail(const GatedOut& go,uint32_t M,uint32_t nw) {
    __shared__ unsigned last;
    const uint32_t tid=threadIdx.x,lane=tid&31,wave=tid>>5,g=blockIdx.x/8;
    __threadfence();
    __syncthreads();
    if(!tid)last=__hip_atomic_fetch_add(go.cnt+g,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if(last!=7)return;
    if(!tid)__hip_atomic_store(go.cnt+g,0u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
    __threadfence();
    for(uint32_t m=wave;m<M;m+=nw) {
        const uint32_t col=g*128+lane*4;
        float v[4];
#pragma unroll
        for(uint32_t j=0;j<4;++j)v[j]=__uint_as_float(uint32_t(go.H[(size_t)m*go.n+col+j])<<16);
        r3di_hadamard(v,lane);
        float mx=0;
#pragma unroll
        for(float f:v)mx=fmaxf(mx,fabsf(f));
        for(int sh=16;sh;sh>>=1)mx=fmaxf(mx,__shfl_xor(mx,sh,32));
        const float sc=mx>0?mx*(1.0f/127.0f):1.0f,inv=1.0f/sc;
        if(!lane)go.S[(size_t)m*go.s_ld+g]=sc;
        uint32_t pk=0;
#pragma unroll
        for(uint32_t j=0;j<4;++j)pk|=(uint32_t(int(rintf(fminf(fmaxf(v[j]*inv,-127.0f),127.0f))))&255u)<<(j*8);
        *(uint32_t*)(go.Q+(size_t)m*go.q_ld+col)=pk;
    }
}
