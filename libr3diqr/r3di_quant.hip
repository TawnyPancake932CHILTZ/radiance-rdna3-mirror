#include "r3di_device.h"
#include "r3di_args.h"
#include <climits>
namespace {
template<bool GATED,unsigned SUB=1>
__global__ __launch_bounds__(32) void quant(const uint16_t* x,int8_t* q,float* scale,
    uint16_t* out,uint32_t n,uint32_t xld,uint32_t qld,uint32_t sld,uint32_t old,int act) {
    const unsigned m=blockIdx.x,kb=blockIdx.y,lane=threadIdx.x;
    float v[SUB][4];
    float mx=0;
    for(unsigned b=0;b<SUB;++b) {
        const unsigned col=(kb*SUB+b)*128+4*lane;
        for(unsigned j=0;j<4;++j) {
            float g=__uint_as_float((uint32_t)x[(size_t)m*xld+col+j]<<16);
            if constexpr(GATED) {
                float u=__uint_as_float((uint32_t)x[(size_t)m*xld+n+col+j]<<16);
                float a=(act==0?g:1.0f)/(1.0f+expf(-g));
                uint16_t h=r3di_bf16(a*u);
                if(out)out[(size_t)m*old+col+j]=h;
                g=__uint_as_float((uint32_t)h<<16);
            }
            v[b][j]=g;
        }
        /* IQ8R rotates each 128-wide half independently, then shares one scale over both. */
        r3di_hadamard(v[b],lane);
        for(float f:v[b])mx=fmaxf(mx,fabsf(f));
    }
    for(int h=16;h;h>>=1)mx=fmaxf(mx,__shfl_xor(mx,h,32));
    float sc=mx>0?mx*(1.0f/127.0f):1.0f,inv=1.0f/sc;
    if(!lane)scale[(size_t)m*sld+kb]=sc;
    for(unsigned b=0;b<SUB;++b) {
        const unsigned col=(kb*SUB+b)*128+4*lane;
        for(unsigned j=0;j<4;++j)
            q[(size_t)m*qld+col+j]=(int8_t)fminf(fmaxf(rintf(v[b][j]*inv),-127.0f),127.0f);
    }
}
template<bool GATED> int launch(const RadArgs* a,RadStream stream) {
    if(!a||r3di_geti_or(a,"chain",0))return RAD_E_INVAL;
    auto x=r3di_opt(a,0),q=r3di_opt(a,1),s=r3di_opt(a,2),o=GATED?r3di_opt(a,3):nullptr;
    if(!x||!q||!s||!x->data||!q->data||!s->data)return RAD_E_INVAL;
    if(x->dtype!=RAD_BF16||q->dtype!=RAD_I8||s->dtype!=RAD_F32)return RAD_E_DTYPE;
    long long n=r3di_geti_or(a,"n",0),group=r3di_geti_or(a,"group",0);
    if(n<=0||n>INT_MAX||(group!=128&&group!=256)||n%group)return RAD_E_SHAPE;
    long long m=0,qr=0,sr=0,orr=0;
    long long xld=r3di_rows_pitch(x,n*(GATED?2:1),&m),qld=r3di_rows_pitch(q,n,&qr),sld=r3di_rows_pitch(s,n/group,&sr);
    bool has_o=o&&o->data;
    long long old=has_o?r3di_rows_pitch(o,n,&orr):n;
    if(m<=0||m>65535||qr!=m||sr!=m||(has_o&&orr!=m))return RAD_E_SHAPE;
    if(xld<n*(GATED?2:1)||qld<n||sld<n/group||old<n||xld>INT_MAX||qld>INT_MAX||sld>INT_MAX||old>INT_MAX)return RAD_E_STRIDE;
    if(has_o&&o->dtype!=RAD_BF16)return RAD_E_DTYPE;
    int act=0;
    if constexpr(GATED) {
        const char* av=r3di_gets(a,"act");
        if(av && std::strcmp(av,"silu") && std::strcmp(av,"sigmoid"))return RAD_E_UNSUPPORTED;
        act=av&&!std::strcmp(av,"sigmoid");
    }
    if(group==256)return R3DI_EMIT(stream,(quant<GATED,2>),dim3((uint32_t)m,(uint32_t)(n/256)),dim3(32),0,
        (const uint16_t*)x->data,(int8_t*)q->data,(float*)s->data,has_o?(uint16_t*)o->data:nullptr,
        (uint32_t)n,(uint32_t)xld,(uint32_t)qld,(uint32_t)sld,(uint32_t)old,act);
    return R3DI_EMIT(stream,(quant<GATED,1>),dim3((uint32_t)m,(uint32_t)(n/128)),dim3(32),0,
        (const uint16_t*)x->data,(int8_t*)q->data,(float*)s->data,has_o?(uint16_t*)o->data:nullptr,
        (uint32_t)n,(uint32_t)xld,(uint32_t)qld,(uint32_t)sld,(uint32_t)old,act);
}
}
extern "C" int r3di_rad_had_quant_act_i8g(const RadArgs* a,RadStream s){return launch<false>(a,s);}
extern "C" int r3di_rad_gated_had_quant_i8g(const RadArgs* a,RadStream s){return launch<true>(a,s);}

namespace {
template<unsigned SUB=1>
__global__ __launch_bounds__(256) void norm_had_quant(const uint16_t* x,uint16_t* residual,
 const void* w,int8_t* q,float* scale,uint16_t* out,int n,int xld,int rld,int qld,int sld,int old,
 float eps,float wadd,bool wf32) {
 extern __shared__ uint16_t values[];
 __shared__ float sums[8];
 const int row=blockIdx.x,lane=threadIdx.x&31,wave=threadIdx.x>>5;
 float ss=0;
 for(int j=threadIdx.x;j<n;j+=256){
  uint16_t h=x[(size_t)row*xld+j];
  if(residual){h=r3di_bf16(__uint_as_float((uint32_t)h<<16)+__uint_as_float((uint32_t)residual[(size_t)row*rld+j]<<16));residual[(size_t)row*rld+j]=h;}
  values[j]=h;float v=__uint_as_float((uint32_t)h<<16);ss+=v*v;
 }
 for(int h=16;h;h>>=1)ss+=__shfl_down(ss,h,32);
 if(!lane)sums[wave]=ss;__syncthreads();
 float total=0;for(int i=0;i<8;++i)total+=sums[i];
 float inv=rsqrtf(total/n+eps);
 for(int kb=wave;kb<n/(128*SUB);kb+=8){
  float v[SUB][4];float mx=0;
  for(unsigned b=0;b<SUB;++b) {
   for(int j=0;j<4;++j){int c=(kb*SUB+b)*128+4*lane+j;float gain=wf32?((const float*)w)[c]:__uint_as_float((uint32_t)((const uint16_t*)w)[c]<<16);
    uint16_t h=r3di_bf16(__uint_as_float((uint32_t)values[c]<<16)*inv*(gain+wadd));if(out)out[(size_t)row*old+c]=h;v[b][j]=__uint_as_float((uint32_t)h<<16);}
   r3di_hadamard(v[b],lane);
   for(float f:v[b])mx=fmaxf(mx,fabsf(f));
  }
  for(int h=16;h;h>>=1)mx=fmaxf(mx,__shfl_xor(mx,h,32));
  const float sc=mx>0?mx*(1.0f/127.0f):1.0f;
  if(!lane)scale[(size_t)row*sld+kb]=sc;
  for(unsigned b=0;b<SUB;++b)
   for(int j=0;j<4;++j)q[(size_t)row*qld+(kb*SUB+b)*128+4*lane+j]=(int8_t)fminf(fmaxf(rintf(v[b][j]/sc),-127.0f),127.0f);
 }
}
}
extern "C" int r3di_rad_rmsnorm_had_quant_i8g(const RadArgs* a,RadStream stream) {
 if(!a||r3di_geti_or(a,"chain",0))return RAD_E_UNSUPPORTED;
 auto x=r3di_opt(a,0),r=r3di_opt(a,1),w=r3di_opt(a,2),q=r3di_opt(a,3),s=r3di_opt(a,4),o=r3di_opt(a,5);
 if(!x||!w||!q||!s||!x->data||!w->data||!q->data||!s->data)return RAD_E_INVAL;
 bool res=r&&r->data,ob=o&&o->data;
 if(x->dtype!=RAD_BF16||(res&&r->dtype!=RAD_BF16)||(ob&&o->dtype!=RAD_BF16)||(w->dtype!=RAD_BF16&&w->dtype!=RAD_F32)||q->dtype!=RAD_I8||s->dtype!=RAD_F32)return RAD_E_DTYPE;
 const int64_t n=r3di_geti_or(a,"n",0),group=r3di_geti_or(a,"group",0);
 if(n<=0||n>16384||(group!=128&&group!=256)||n%group||r3di_numel(w)!=n||!r3di_contig(w))return RAD_E_SHAPE;
 long long m=0,rm=0,qm=0,sm=0,om=0;
 long long xl=r3di_rows_pitch(x,n,&m),rl=res?r3di_rows_pitch(r,n,&rm):n,ql=r3di_rows_pitch(q,n,&qm),sl=r3di_rows_pitch(s,n/group,&sm),ol=ob?r3di_rows_pitch(o,n,&om):n;
 if(m<=0||m>65535||qm!=m||sm!=m||(res&&rm!=m)||(ob&&om!=m))return RAD_E_SHAPE;
 if(xl<n||ql<n||rl<n||ol<n||sl<n/group||xl>INT_MAX||ql>INT_MAX||rl>INT_MAX||ol>INT_MAX||sl>INT_MAX)return RAD_E_STRIDE;
 float eps=(float)r3di_getf(a,"eps",1e-6),wadd=(float)r3di_getf(a,"wadd",0);
 if(!(eps>=0)||!std::isfinite(eps)||!std::isfinite(wadd))return RAD_E_INVAL;
 if(group==256)return R3DI_EMIT(stream,(norm_had_quant<2>),dim3((uint32_t)m),dim3(256),(size_t)n*2,
 (const uint16_t*)x->data,res?(uint16_t*)r->data:nullptr,w->data,(int8_t*)q->data,(float*)s->data,ob?(uint16_t*)o->data:nullptr,(int)n,(int)xl,(int)rl,(int)ql,(int)sl,(int)ol,eps,wadd,w->dtype==RAD_F32);
 return R3DI_EMIT(stream,(norm_had_quant<1>),dim3((uint32_t)m),dim3(256),(size_t)n*2,
 (const uint16_t*)x->data,res?(uint16_t*)r->data:nullptr,w->data,(int8_t*)q->data,(float*)s->data,ob?(uint16_t*)o->data:nullptr,(int)n,(int)xl,(int)rl,(int)ql,(int)sl,(int)ol,eps,wadd,w->dtype==RAD_F32);
}
