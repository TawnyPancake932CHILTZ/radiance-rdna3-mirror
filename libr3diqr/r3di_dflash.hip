// Radiance v2 RDNA4's fused vectorized two-tap DFlash2 convolution, gfx11 launch.
#include "r3di_device.h"
#include "r3di_args.h"
#include "r3di_dflash_conv_body.h"
#include <climits>
namespace {
__global__ __launch_bounds__(128) void dflash_conv(const uint16_t* x,const uint16_t* d,
    const uint16_t* b,uint16_t* y,int h,int pitch,int ng,int blockmask) {
    r3di_dflash_conv_body<2,16>(x,d,b,y,h,pitch,ng,h/8,blockmask,blockIdx.y,blockIdx.x*128+threadIdx.x);
}
}
extern "C" int r3di_dflash_conv(const RadArgs* a,RadStream stream) {
    if(!a||r3di_geti_or(a,"chain",0))return RAD_E_INVAL;
    auto x=r3di_opt(a,0),d=r3di_opt(a,1),b=r3di_opt(a,2),y=r3di_opt(a,3);
    if(!x||!d||!b||!y)return RAD_E_INVAL;
    if(x->dtype!=RAD_BF16||d->dtype!=RAD_BF16||b->dtype!=RAD_BF16||y->dtype!=RAD_BF16)return RAD_E_DTYPE;
    if(x->rank!=2||d->rank<2||y->rank!=2)return RAD_E_SHAPE;
    const int64_t t=x->shape[0],h=x->shape[1],ng=r3di_geti_or(a,"NG",0),bs=r3di_geti_or(a,"block_size",0);
    if(t<1||t>65535||h<128||h>8388608||h%128||ng!=h/16||bs<1||bs>INT_MAX||(bs&(bs-1)))return RAD_E_SHAPE;
    if(r3di_geti_or(a,"taps",0)!=2||r3di_geti_or(a,"group_size",0)!=16)return RAD_E_SHAPE;
    if(y->shape[0]!=t||y->shape[1]!=h||d->shape[0]!=t||r3di_numel(d)!=t*2*ng||r3di_numel(b)!=2*h)return RAD_E_SHAPE;
    if(!r3di_contig(x)||!r3di_contig(y)||!r3di_contig(b)||r3di_row_pitch(d)!=4*ng)return RAD_E_STRIDE;
    if(!r3di_aligned(x->data,16)||!r3di_aligned(y->data,16)||!r3di_aligned(b->data,16)||!r3di_aligned(d->data,2))return RAD_E_ALIGN;
    if(x->data==y->data)return RAD_E_INVAL;
    return R3DI_EMIT(stream,dflash_conv,dim3((h/8+127)/128,t),dim3(128),0,
        (const uint16_t*)x->data,(const uint16_t*)d->data,(const uint16_t*)b->data,(uint16_t*)y->data,
        (int)h,(int)(4*ng),(int)ng,(int)bs-1);
}
