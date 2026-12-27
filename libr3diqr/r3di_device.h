#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include "rad_abi.h"
// Emit through the HIP stream supplied by the Windows engine, with no allocation
// or synchronization on the launch path.
template<class K, class... A>
inline int r3di_emit(RadStream s, K k, dim3 grid, dim3 block, size_t lds, A... args) {
    void* argv[] = { (void*)&args... };
    return hipLaunchKernel((const void*)k,grid,block,argv,lds,(hipStream_t)s)==hipSuccess
        ? RAD_OK : RAD_E_DEVICE;
}
#define R3DI_EMIT(s,k,g,b,l,...) r3di_emit(s,k,g,b,l,__VA_ARGS__)
__device__ inline uint16_t r3di_bf16(float x) {
    uint32_t u=__float_as_uint(x);
    return (uint16_t)((u+0x7fffu+((u>>16)&1u))>>16);
}
namespace r3di_fp8 {
__device__ inline float bscale(uint32_t s) {return __uint_as_float(s<<16);}
__device__ inline float e4m3(uint32_t b) {
    uint32_t e=(b>>3)&15u,m=b&7u,sign=(b&128u)<<24;
    float x=e?__uint_as_float(((e+120u)<<23)|(m<<20)):(float)m*(1.0f/512.0f);
    return __uint_as_float(__float_as_uint(x)|sign);
}
}
// Unnormalised FWHT, in the same ascending butterfly order as libref and
// libquant. IQR's stored weight scale already includes the inverse transform.
__device__ inline void r3di_hadamard(float (&v)[4], uint32_t lane) {
    for(int h=1;h<4;h<<=1) for(int j=0;j<4;++j) if(!(j&h)) {
        float a=v[j],b=v[j+h];v[j]=a+b;v[j+h]=a-b;
    }
    for(int h=1;h<32;h<<=1) for(int j=0;j<4;++j) {
        float other=__shfl_xor(v[j],h,32);
        v[j]=(lane&h)?other-v[j]:v[j]+other;
    }
}
