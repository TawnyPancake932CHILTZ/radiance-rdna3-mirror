// IQR paths adapted from Radiance v2 libr4d: GEMV, narrow WMMA, and prefill
// with one cooperative decode into temporary fragment storage per invocation.
// Persistent weights retain their packed layout. See r3di_wmma.h for gfx11 ABI.
#include "r3di_device.h"
#include "r3di_wmma.h"
#include "r3di_args.h"
#include "r3di_iqr_dec.h"
#include "r3di_keyed.h"
#include <climits>
namespace {
using namespace r3di_iqr;
using namespace r3di_iqr_dev;
constexpr unsigned NW=4;
constexpr uint32_t kWave=32,kBlock=128;
using namespace r3di_fp8;
#include "r3di_prefill_body.h"
#include "r3di_frag_decode.h"
#include "r3di_prefill_decode.h"
#include "r3di_gated.h"
#include "r3di_narrow.h"
#include "r3di_gemv.h"
template<class F,bool HEAD>
__global__ __launch_bounds__(128) void product(Ctx c, const int8_t* x,
    const int8_t* lo, const float* xs, void* y, uint32_t xld,uint32_t sld,
    uint32_t yld,const int32_t* ids,int32_t off,uint32_t vocab) {
    using D=Dec<F>;
    const unsigned t=threadIdx.x,lane=t&31,wave=t>>5,rt=blockIdx.x,m=blockIdx.y;
    __shared__ float red[NW][16];
    float acc[16]={};
    for(unsigned kb=wave;kb<c.nkb;kb+=NW) {
        auto raw=D::fetch(c,rt,kb,lane,true);
        uint32_t w[16];D::template rows<false>(raw,c,1.0f,w);
        const uint32_t xv=*(const uint32_t*)(x+(size_t)m*xld+kb*128+4*lane);
        uint32_t lv=0;
        if constexpr(HEAD) lv=*(const uint32_t*)(lo+(size_t)m*xld+kb*128+4*lane);
#pragma unroll
        for(unsigned q=0;q<16;++q) {
            int d=__builtin_amdgcn_sudot4(true,(int)w[q],true,(int)xv,0,false);
            if constexpr(HEAD) d=d*128+__builtin_amdgcn_sudot4(true,(int)w[q],true,(int)lv,0,false);
            const float sc=xs[(size_t)m*sld+(kb>>c.scale_shift)]*fold_f32<F>(c,rt*16+q,kb);
            acc[q]=fmaf((float)d,sc,acc[q]);
        }
    }
#pragma unroll
    for(unsigned q=0;q<16;++q) {
        float v=acc[q];
#pragma unroll
        for(int h=16;h>0;h>>=1)v+=__shfl_down(v,h,32);
        if(lane==0)red[wave][q]=v;
    }
    __syncthreads();
    if(t<16) {
        float v=red[0][t]+red[1][t];v+=red[2][t];v+=red[3][t];
        v*=row_scale<F>(c,rt*16+t);
        if constexpr(HEAD) {
            const int64_t id=(int64_t)ids[rt*16+t]-off;
            if(id>=0 && id<vocab)((float*)y)[(size_t)m*yld+id]=v;
        } else ((uint16_t*)y)[(size_t)m*yld+rt*16+t]=r3di_bf16(v);
    }
}
template<class F,bool ROTATE>
__global__ __launch_bounds__(128) void logits_bf16(Ctx c, const uint16_t* x,
    float* y, uint32_t xld, uint32_t yld) {
    using D=Dec<F>;
    const unsigned t=threadIdx.x,lane=t&31,wave=t>>5,rt=blockIdx.x,m=blockIdx.y;
    __shared__ float red[NW][16];
    float acc[16]={};
    for(unsigned kb=wave;kb<c.nkb;kb+=NW) {
        auto raw=D::fetch(c,rt,kb,lane,true);
        uint32_t w[16];D::template rows<false>(raw,c,1.0f,w);
        const uint2 packed=*(const uint2*)(x+(size_t)m*xld+kb*128+4*lane);
        float v[4]={__uint_as_float(packed.x<<16),__uint_as_float(packed.x&0xFFFF0000u),
                    __uint_as_float(packed.y<<16),__uint_as_float(packed.y&0xFFFF0000u)};
        if constexpr(ROTATE) r3di_hadamard(v,lane);
#pragma unroll
        for(unsigned q=0;q<16;++q) {
            const int8_t* w8=(const int8_t*)&w[q];
            float dot=(float)w8[0]*v[0];
            dot=fmaf((float)w8[1],v[1],dot);
            dot=fmaf((float)w8[2],v[2],dot);
            dot=fmaf((float)w8[3],v[3],dot);
            acc[q]=fmaf(dot,fold_f32<F>(c,rt*16+q,kb),acc[q]);
        }
    }
#pragma unroll
    for(unsigned q=0;q<16;++q) {
        float v=acc[q];
#pragma unroll
        for(int h=16;h>0;h>>=1)v+=__shfl_down(v,h,32);
        if(lane==0)red[wave][q]=v;
    }
    __syncthreads();
    if(t<16) {
        float v=red[0][t]+red[1][t];v+=red[2][t];v+=red[3][t];
        y[(size_t)m*yld+rt*16+t]=v*row_scale<F>(c,rt*16+t);
    }
}
bool bounded(long long x){return x>0 && x<=INT_MAX;}
bool present(const RadTensor* t){return t && t->data;}
bool form_ok(const RadTensor* w,const RadTensor* s,long long n,long long k,Form* f) {
    if(!present(w)||!present(s)||!is_weight_dtype(w->dtype)||!is_scale_dtype(s->dtype))return false;
    if((w->dtype&kWordMask)!=(s->dtype&kWordMask))return false;
    *f=form(w->dtype&kWordMask);
    const bool run_ok=f->kind==kSigned?f->lrun==0:(f->lrun==8||f->lrun==9||f->lrun==10);
    if(!built(word(*f))||!run_ok||n%(1ll<<f->lrun))return false;
    return w->rank==2 && w->shape[0]==n && w->shape[1]==k && r3di_aligned(w->data,256) && r3di_aligned(s->data,4);
}
template<bool HEAD>
int issue(const RadTensor* w,const RadTensor* s,Form f,const int8_t* x,const int8_t* lo,
    const float* xs,void* y,uint32_t m,uint32_t n,uint32_t k,uint32_t group,uint32_t xld,uint32_t sld,
    uint32_t yld,const int32_t* ids,int32_t off,uint32_t vocab,RadStream stream,
    void* scratch=nullptr) {
    Ctx c{};c.W=(const uint8_t*)w->data;c.S=(const uint8_t*)s->data;c.N=n;c.nkb=k/128;
    c.snk=k/group;c.scale_shift=group==256;c.run_tiles=(1u<<f.lrun)/16;
#define GO(kind,b,lv,l,rb,sc) \
    if(kernel_word(word(f))==FormT<kind,b,lv,l,rb,sc>::word()) { \
        using F=FormT<kind,b,lv,l,rb,sc>; \
        if constexpr(!HEAD) { \
            if(m==1) { \
                if constexpr(F::KIND==kTrellisMad) { \
                    if(n>=4096)return R3DI_EMIT(stream,(iqr_gemv<F,4>),dim3(n/16),dim3(128),0,c,x,xs,(uint16_t*)y,GatedOut{}); \
                    return R3DI_EMIT(stream,(iqr_gemv<F,8>),dim3(n/16),dim3(256),0,c,x,xs,(uint16_t*)y,GatedOut{}); \
                } \
            } \
            if(m>64 && n%128==0 && yld==n) { \
                IqrPre<F> pre{};pre.c=c;pre.fragp=(uint8_t*)scratch; \
                pre.ctl=(unsigned int*)(pre.fragp+align256((int64_t)n*k));pre.nbm=(m+127)/128; \
                if(hipMemsetAsync(pre.ctl,0,(size_t)(n/128)*12,(hipStream_t)stream)!=hipSuccess)return RAD_E_DEVICE; \
                return R3DI_EMIT(stream,(iqr_prefill_kernel<F,(F::SC==kRowF32 ? 32 : 0)>),dim3(pre.nbm,n/128),dim3(256),0,pre, \
                    (const uint8_t*)x,xs,pre.fragp,(const uint16_t*)s->data,(uint16_t*)y,m,k,n,xld,sld,k/128); \
            } \
            if(m>1)return R3DI_EMIT(stream,(iqr_narrow<F>),dim3(n/16,(m+15)/16),dim3(128),0,c,x,xs,(uint16_t*)y,m,n,xld,sld,yld,GatedOut{}); \
        } \
        return R3DI_EMIT(stream,(product<F,HEAD>),dim3(n/16,m),dim3(128),0,c,x,lo,xs,y,xld,sld,yld,ids,off,vocab); \
    }
    R3DI_IQR_FORMS(GO)
#undef GO
    return RAD_E_DTYPE;
}
}
extern "C" int64_t r3di_gemm_scratch(const RadArgs* a) {
    const int64_t m=r3di_geti_or(a,"M",0),n=r3di_geti_or(a,"N",0),k=r3di_geti_or(a,"K",0);
    if(m<=64||m>65535||!bounded(n)||!bounded(k)||n%128||k%256)return 0;
    return align256(n*k)+align256((n/128)*12);
}
extern "C" int r3di_gemm(const RadArgs* a,RadStream stream) {
    if(!a||r3di_geti_or(a,"chain",0))return RAD_E_INVAL;
    auto x=r3di_opt(a,0),xs=r3di_opt(a,1),w=r3di_opt(a,2),ws=r3di_opt(a,3),y=r3di_opt(a,4);
    if(!present(x)||!present(xs)||!present(y)||!present(w))return RAD_E_INVAL;
    if(x->dtype!=RAD_I8||xs->dtype!=RAD_F32||y->dtype!=RAD_BF16)return RAD_E_DTYPE;
    if(x->rank!=2||xs->rank!=2||w->rank!=2||y->rank<2)return RAD_E_SHAPE;
    long long m=x->shape[0],k=w->shape[1],n=w->shape[0];
    const long long group=r3di_geti_or(a,"group",128);
    if((group!=128&&group!=256)||k%group)return RAD_E_SHAPE;
    if(!bounded(m)||m>65535||!bounded(n)||!bounded(k)||n%16||k%256||x->shape[1]!=k)return RAD_E_SHAPE;
    if(y->shape[0]!=m||r3di_numel(y)!=m*n||xs->shape[0]!=m||xs->shape[1]!=k/group)return RAD_E_SHAPE;
    long long xld=r3di_row_pitch(x),sld=r3di_row_pitch(xs),yld=r3di_row_pitch(y);
    if(xld<k||sld<k/group||yld<n||xld%4||!bounded(xld)||!bounded(sld)||!bounded(yld))return RAD_E_STRIDE;
    if(!r3di_aligned(x->data,4)||!r3di_aligned(xs->data,4)||!r3di_aligned(y->data,2))return RAD_E_ALIGN;
    Form f;if(!form_ok(w,ws,n,k,&f))return RAD_E_DTYPE;
    if(m>64 && n%128==0 && yld==n) {
        const int64_t need=align256(n*k)+align256((n/128)*12);
        if(!a->scratch||a->scratch_bytes<need||!r3di_aligned(a->scratch,256))return RAD_E_SHAPE;
        if(!r3di_aligned(y->data,16)||(f.scale==kBf16&&!r3di_aligned(ws->data,16)))return RAD_E_ALIGN;
    }
    return issue<false>(w,ws,f,(const int8_t*)x->data,nullptr,(const float*)xs->data,y->data,
        (uint32_t)m,(uint32_t)n,(uint32_t)k,(uint32_t)group,(uint32_t)xld,(uint32_t)sld,(uint32_t)yld,nullptr,0,0,stream,a->scratch);
}

extern "C" int r3di_logits(const RadArgs* a,RadStream stream) {
    if(!a||r3di_geti_or(a,"chain",0))return RAD_E_INVAL;
    const auto x=r3di_opt(a,0),w=r3di_opt(a,1),y=r3di_opt(a,2);
    if(!present(x)||!present(w)||!present(y))return RAD_E_INVAL;
    if(x->dtype!=RAD_BF16||y->dtype!=RAD_F32||!is_weight_dtype(w->dtype))return RAD_E_DTYPE;
    if(x->rank!=2||w->rank!=2||y->rank<2)return RAD_E_SHAPE;
    const long long m=x->shape[0],n=w->shape[0],k=w->shape[1];
    if(!bounded(m)||m>65535||!bounded(n)||!bounded(k)||n%16||k%128||
       x->shape[1]!=k||y->shape[0]!=m||r3di_numel(y)!=m*n)return RAD_E_SHAPE;
    const long long xld=r3di_row_pitch(x),yld=r3di_row_pitch(y);
    if(xld<k||yld<n||xld%4||!bounded(xld)||!bounded(yld))return RAD_E_STRIDE;
    if(!r3di_aligned(x->data,16)||!r3di_aligned(w->data,256)||!r3di_aligned(y->data,16))return RAD_E_ALIGN;
    const Form f=form(w->dtype&kWordMask);
    using F=FormT<kSigned,8,0,0,0,kBf16>;
    Form base=f;base.rot=0;
    if(kernel_word(word(base))!=F::word()||!built(word(base))||f.lrun!=0||f.rot>1)return RAD_E_DTYPE;
    const int64_t wb=weight_bytes(f,n,k);
    Ctx c{};c.W=(const uint8_t*)w->data;c.S=c.W+wb;c.N=(uint32_t)n;
    c.nkb=(uint32_t)k/128;c.snk=c.nkb;c.scale_shift=0;c.run_tiles=1;
    if(f.rot)return R3DI_EMIT(stream,(logits_bf16<F,true>),dim3((uint32_t)n/16,(uint32_t)m),dim3(128),0,
        c,(const uint16_t*)x->data,(float*)y->data,(uint32_t)xld,(uint32_t)yld);
    return R3DI_EMIT(stream,(logits_bf16<F,false>),dim3((uint32_t)n/16,(uint32_t)m),dim3(128),0,
        c,(const uint16_t*)x->data,(float*)y->data,(uint32_t)xld,(uint32_t)yld);
}

extern "C" int64_t r3di_gated_gemm_scratch(const RadArgs*);
extern "C" int r3di_gated_gemm_fallback(const RadArgs*,RadStream);
extern "C" int r3di_gated_gemm(const RadArgs* a,RadStream stream) {
    if(!a||a->n_t<6||r3di_geti_or(a,"chain",0))return RAD_E_INVAL;
    /* Keep IQ8R's first implementation on the qualified unfused composition: paired GEMM,
     * then one group-256 gated quantiser. The last-arriver fused epilogue stays group-128 only. */
    if(r3di_geti_or(a,"group",128)==256)return r3di_gated_gemm_fallback(a,stream);
    const auto x=r3di_opt(a,0),xs=r3di_opt(a,1),w=r3di_opt(a,2),ws=r3di_opt(a,3);
    const auto q=r3di_opt(a,4),sc=r3di_opt(a,5),yb=r3di_opt(a,6);
    if(!present(x)||!present(xs)||!present(w)||!present(q)||!present(sc))return RAD_E_INVAL;
    if(x->dtype!=RAD_I8||xs->dtype!=RAD_F32||q->dtype!=RAD_I8||sc->dtype!=RAD_F32||
       (present(yb)&&yb->dtype!=RAD_BF16))return RAD_E_DTYPE;
    const int64_t n=r3di_geti_or(a,"N",0),k=r3di_geti_or(a,"K",0),bytes=r3di_gated_gemm_scratch(a);
    if(!bytes||!a->scratch||a->scratch_bytes<bytes||!r3di_aligned(a->scratch,256))return RAD_E_SHAPE;
    if(x->rank!=2||xs->rank!=2||w->rank!=2||!bounded(k)||k%256||n%256)return RAD_E_SHAPE;
    const int64_t m=x->shape[0],h=n/2;
    if(m<1||m>16||m>r3di_geti_or(a,"M",0)||x->shape[1]!=k||xs->shape[0]!=m||xs->shape[1]!=k/128)
        return RAD_E_SHAPE;
    long long qm=0,sm=0,ym=0;
    const auto qld=r3di_rows_pitch(q,h,&qm),sld=r3di_rows_pitch(sc,h/128,&sm);
    const auto yld=present(yb)?r3di_rows_pitch(yb,h,&ym):h;
    const auto xld=r3di_row_pitch(x),xsld=r3di_row_pitch(xs);
    if(qm!=m||sm!=m||(present(yb)&&ym!=m))return RAD_E_SHAPE;
    if(qld<h||sld<h/128||yld<h||xld<k||xsld<k/128||xld%4||
       !bounded(qld)||!bounded(sld)||!bounded(yld)||!bounded(xld)||!bounded(xsld))return RAD_E_STRIDE;
    if(!r3di_aligned(x->data,4)||!r3di_aligned(xs->data,4)||!r3di_aligned(sc->data,4)||
       (present(yb)&&!r3di_aligned(yb->data,2)))return RAD_E_ALIGN;
    const char* act=r3di_gets(a,"act");
    if(!act||(strcmp(act,"silu")&&strcmp(act,"sigmoid")))return RAD_E_INVAL;
    Form f;if(!form_ok(w,ws,n,k,&f))return RAD_E_DTYPE;
    // The old pair also handles uncommon unaligned code rows and allocation failure.
    if(h/128>8192||qld%4||!r3di_aligned(q->data,4))return r3di_gated_gemm_fallback(a,stream);
    GatedOut go{};
    go.H=(uint16_t*)a->scratch;go.Q=(int8_t*)q->data;go.S=(float*)sc->data;
    go.Yb=present(yb)?(uint16_t*)yb->data:nullptr;
    go.n=(uint32_t)h;go.q_ld=(uint32_t)qld;go.s_ld=(uint32_t)sld;go.y_ld=(uint32_t)yld;
    go.act=!strcmp(act,"sigmoid");
    go.cnt=r3di::keyed_block(r3di::Keyed::SplitFp8,stream,q->data,8192*sizeof(unsigned));
    if(!go.cnt)return r3di_gated_gemm_fallback(a,stream);
    Ctx c{};c.W=(const uint8_t*)w->data;c.S=(const uint8_t*)ws->data;
    c.N=(uint32_t)n;c.nkb=(uint32_t)k/128;c.snk=c.nkb;c.scale_shift=0;c.run_tiles=(1u<<f.lrun)/16;
    const auto xp=(const int8_t*)x->data;const auto sp=(const float*)xs->data;
#define GO(kind,b,lv,l,rb,scf) \
    if(kernel_word(word(f))==FormT<kind,b,lv,l,rb,scf>::word()) { \
        using F=FormT<kind,b,lv,l,rb,scf>; \
        if(m==1) { \
            if constexpr(F::KIND==kTrellisMad) { \
                if(n>=4096)return R3DI_EMIT(stream,(iqr_gemv<F,4,true>),dim3(h/16),dim3(256),0,c,xp,sp,(uint16_t*)nullptr,go); \
                return R3DI_EMIT(stream,(iqr_gemv<F,8,true>),dim3(h/16),dim3(512),0,c,xp,sp,(uint16_t*)nullptr,go); \
            } else return r3di_gated_gemm_fallback(a,stream); \
        } \
        return R3DI_EMIT(stream,(iqr_narrow<F,true>),dim3(h/16),dim3(256),0,c,xp,sp,(uint16_t*)nullptr, \
            (uint32_t)m,(uint32_t)n,(uint32_t)xld,(uint32_t)xsld,0u,go); \
    }
    R3DI_IQR_FORMS(GO)
#undef GO
    return RAD_E_DTYPE;
}
