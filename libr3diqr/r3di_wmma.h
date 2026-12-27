// RDNA3 adaptation of libr4d/r4d_fp8_wmma.h's int8 fragment interface.
// Keep the stored 8-byte-per-half fragment plane; replicate its two halves into
// gfx11's four-VGPR inputs. Accumulators stay in native interleaved row order
// until the final store. This header deliberately exposes no FP8 instruction.
#pragma once
#include "r3di_device.h"
#include "r3di_fp8_frag.h"
namespace r3di_fp8 {
typedef int i2v __attribute__((ext_vector_type(2)));
typedef int i4v __attribute__((ext_vector_type(4)));
typedef int i8v __attribute__((ext_vector_type(8)));
typedef float f8v __attribute__((ext_vector_type(8)));
constexpr uint32_t kK=16;
__device__ inline f8v acc_zero(){return f8v{0,0,0,0,0,0,0,0};}
__device__ inline uint32_t frag_c(uint32_t lane){return lane&15u;}
__device__ inline uint32_t frag_k0(uint32_t lane){return (lane>>4)*8u;}
// Output after contiguous_acc; the compute accumulator is deliberately different.
__device__ inline uint32_t acc_row(uint32_t lane,uint32_t j){return (lane>>4)*8u+j;}
template<bool I8>
__device__ inline f8v mma8(i2v a,i2v b,f8v c){
    static_assert(I8,"RDNA3 IQR uses native int8 WMMA");
    const int lane=threadIdx.x&31,lo=lane&15,hi=lo+16;
    i4v aa={__shfl(a[0],lo),__shfl(a[1],lo),__shfl(a[0],hi),__shfl(a[1],hi)};
    i4v bb={__shfl(b[0],lo),__shfl(b[1],lo),__shfl(b[0],hi),__shfl(b[1],hi)};
    return __builtin_bit_cast(f8v,__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
        true,aa,true,bb,__builtin_bit_cast(i8v,c),false));
}
template<bool I8> __device__ inline float acc_val(float x){
    if constexpr(I8)return (float)__builtin_bit_cast(int,x);else return x;
}
__device__ inline f8v contiguous_acc(f8v x,uint32_t lane){
    f8v y;
#pragma unroll
    for(int j=0;j<8;++j){
        const int from=(lane&15u)+16*(j&1);
        float low=__shfl(x[j/2],from),high=__shfl(x[4+j/2],from);
        y[j]=(lane&16u)?high:low;
    }
    return y;
}
template<uint32_t FK> __device__ constexpr uint32_t lds_pitch(){return FK+8;}
template<uint32_t FK>
__device__ inline i2v frag(const uint8_t* lds,uint32_t row0,uint32_t k0,uint32_t lane){
    uint2 v=*(const uint2*)(lds+(row0+frag_c(lane))*lds_pitch<FK>()+k0+frag_k0(lane));
    return i2v{(int)v.x,(int)v.y};
}
struct Stage8{uint4 v,w;};
__device__ inline i2v frag_of(const Stage8& s,uint32_t t){
    uint2 g[4]={make_uint2(s.v.x,s.v.y),make_uint2(s.v.z,s.v.w),make_uint2(s.w.x,s.w.y),make_uint2(s.w.z,s.w.w)};
    return i2v{(int)g[t].x,(int)g[t].y};
}
__device__ inline Stage8 stage8_load(const uint8_t* p,bool live){
    return live?Stage8{*(const uint4*)p,*(const uint4*)(p+16)}:Stage8{};
}
template<uint32_t FK> __device__ inline void stage8_store(uint8_t* p,uint32_t row,uint32_t k,Stage8 s){
    uint2 g[4]={make_uint2(s.v.x,s.v.y),make_uint2(s.v.z,s.v.w),make_uint2(s.w.x,s.w.y),make_uint2(s.w.z,s.w.w)};
#pragma unroll
    for(int j=0;j<4;++j)*(uint2*)(p+row*lds_pitch<FK>()+k+j*8)=g[j];
}
__device__ inline uint32_t bf16x2_rne(float a,float b){return (uint32_t)r3di_bf16(a)|((uint32_t)r3di_bf16(b)<<16);}
// Preserve full HIP ordering first; a gfx11 LDS-only fence can be tuned separately.
__device__ inline void lds_barrier(){__syncthreads();}
}
