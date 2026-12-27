/* RDNA3 U2 draft-head projection, derived from Radiance v2 libr4d's int8
 * WMMA strategy, with gfx11 fragment replication/interleaved output mapping.
 * Packed U2 weights are decoded in registers and reused across 16 token rows.
 * The activation uses quant_act_i8 step order; sums are group-major at Mpad16.
 * Integer dot products are exact. For each K128 group, in ascending order:
 *   acc += ((float(dot) - float(zero) * a_sum) * a_scale) * f16_weight_scale.
 * BF16 output, M1..16, arbitrary positive N, K divisible by128. No persistent
 * expanded weights, split-K reassociation, host metadata readback, or card-name
 * tuning. The old biased-F16 dot2 kernel remains an unregistered benchmark oracle.
 */

#include <hip/hip_runtime.h>

#include "r3d_common.h"
#include "r3d_codecs.h"
#include "r3d_launch.h"
#include "r3d_args.h"

#include "rad_planes.h"
#include "r3d_w2a8_planes.h"

namespace {

constexpr int kBlockThreads = 256;
constexpr int kWaves        = kBlockThreads / kWave;   /* 8 weight rows per block */
constexpr int kMTMax        = 16;                      /* the band's M */
constexpr int kTileQuads    = 512;        /* MT * CHUNK/4, constant over MT: 512 quads, 4 KiB */
constexpr int kGroup        = 128;                     /* the block size w2a8 is stored at */
constexpr int kMpad         = 16;                      /* the reference's (M+15)/16*16, M <= 16 */

/* Column c sits at byte step_pos(c): bits 2 and 3 of c swapped, a self-inverse map. On the dword
 * index it is a swap of bits 0 and 1 (the middle two dwords of a 16-byte step exchanged), so
 * dword d starts at byte dword_pos(d). Not 4 * step_pos(d), which swaps the wrong pair of bits. */
[[maybe_unused]] __device__ __forceinline__ int64_t step_pos(int64_t c)
{
    return (c & ~(int64_t)12) | ((c & 4) << 1) | ((c & 8) >> 1);
}
__device__ __forceinline__ int64_t dword_pos(int64_t d)
{
    return 4 * ((d & ~(int64_t)3) | ((d & 1) << 1) | ((d & 2) >> 1));
}

/* The LDS swizzle, at the tile's access granularity: a quad of four codes (two dwords) moved as one
 * 8-byte word. Quads are numbered q = r*(CHUNK/4) + c; p_ix XORs q's low four bits with bits 4..7,
 * a bijection on 16-quad groups and so on any tile whose quad count is a multiple of 16. A
 * wavefront reads q = m*(CHUNK/4) + kl*16 + u for fixed u; CHUNK/4 is a multiple of 16 at every MT,
 * so q ^ (q >> 4) mod 16 is u ^ (4m + kl) mod 16 over the 32 lanes: 16 distinct values, each an
 * 8-byte access spanning two banks, 32 banks with no conflict. The swizzle works on quad indices
 * so the two dwords of a quad stay adjacent; XORing bits 5..9 of the dword index would not. */
__device__ __forceinline__ int p_ix(int q) { return q ^ ((q >> 4) & 15); }

/* Four int8 codes -> two f16x2 dwords. Exact: an integer of |a| <= 127 needs no rounding. */
__device__ __forceinline__ void i8x4_to_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi)
{
    lo = f16x2_pack((float)(int32_t)(int8_t)(w & 0xffu), (float)(int32_t)(int8_t)((w >> 8) & 0xffu));
    hi = f16x2_pack((float)(int32_t)(int8_t)((w >> 16) & 0xffu),
                    (float)(int32_t)(int8_t)((w >> 24) & 0xffu));
}

/* Four U2 codes (one byte) -> two f16x2 dwords, biased by 128: each half is the f16 bits of
 * (128 + code). An f16 at exponent 2^7 steps its mantissa by 1/8, so 128 + code is 0x5800 + 8*code.
 * The dot returns is + 128 * (the activation's group sum), which the epilogue removes with a_sum.
 *
 * The bias sets the magnitude of the dot's partial sums: a * (B + q) is up to 128 * B, and a lane's
 * 64 of them reach 64 * 128 * (B + 3), about 2^23 at B = 1024 and 2^20 at B = 128. The dot unit
 * keeps about 22 bits of mantissa on integers, so its error grows with the magnitude: over 262144
 * sampled dots (probe below), the worst error is 1/8 at B = 1024 and 1/64 at B = 128. 128 is the
 * largest power of two that keeps a lane's partial sum under 2^21. */
__device__ __forceinline__ void u2x4_biased(uint32_t w, uint32_t& lo, uint32_t& hi)
{
    lo = 0x58005800u + ((w & 3u) << 3) + (((w >> 2) & 3u) << 19);
    hi = 0x58005800u + (((w >> 4) & 3u) << 3) + (((w >> 6) & 3u) << 19);
}

template <int MT>
__global__ void __launch_bounds__(kBlockThreads) R3D_WAVES(2)
gemm_w2a8_kernel(const int8_t* __restrict__ a, const float* __restrict__ sa, int sa_stride,
                 const uint8_t* __restrict__ b, const uint16_t* __restrict__ sb, int sb_rb,
                 const uint8_t* __restrict__ zq, int z_rb, const float* __restrict__ asum,
                 int asum_stride, uint16_t* __restrict__ y, int M, int N, int K, int chunk,
                 int a_pitch, int y_pitch)
{
    constexpr int KL = kWave / MT;                    /* k-lanes per activation row */
    constexpr int CG = (2048 / MT) / kGroup;          /* groups per chunk */
    constexpr int CL = (2048 / MT) / KL;              /* codes per lane per chunk: 64 */

    /* The tile: one quad of four codes (two f16x2 dwords) per slot, typed as the quad the staging
     * writes and the dot reads. It is a `uint2[]`, not a `uint32_t[]` written through a vector
     * pointer: an f32 tile written through `*(uint4*)&sA[]` at -O2 read back content that was never
     * written. */
    __shared__ __align__(16) uint2 sA[kTileQuads];       /* MT rows x CHUNK/2 f16, swizzled */
    __shared__ float sT[kWaves * 16];        /* each warp's chunk terms: warp*16 + m*CG + j */
    __shared__ float sSa[MT];

    const int lane = threadIdx.x & (kWave - 1);
    const int warp = (int)(threadIdx.x / kWave);
    const int n = blockIdx.x * kWaves + warp;
    /* A wavefront past the last row skips the dot but still stages its share of the block-wide
     * tile. Only a block whose eight rows are all past N returns early: that test is block-uniform
     * and cannot strand a barrier, whereas a per-row return would leave tile rows unstaged. The
     * store is guarded by `live`. */
    const bool live = n < N;
    if ((int)blockIdx.x * kWaves >= N) return;

    const int m = lane & (MT - 1);
    const int kl = lane / MT;
    const int row_bytes = K >> 2;                     /* rad_enc_row_bytes(RAD_U2, K), K % 16 == 0 */
    const int cq = chunk >> 2;                        /* the chunk's code bytes */
    const int nchunk = K / chunk;

    if (lane < MT) sSa[lane] = lane < M ? sa[(long long)lane * sa_stride] : 0.0f;
    __syncthreads();

    float acc = 0.0f;
    for (int ch = 0; ch < nchunk; ++ch) {
        /* Stage the chunk's activation rows, widened and step-unpermuted. Cells are four codes:
         * MT * CHUNK/4 = 512 at every MT, two per thread. */
        for (int i = threadIdx.x; i < MT * (chunk >> 2); i += kBlockThreads) {
            const int r = i / (chunk >> 2), c = i % (chunk >> 2);
            uint32_t w = 0;
            if (r < M)
                w = *(const uint32_t*)(a + (long long)r * a_pitch +
                                       dword_pos((int64_t)ch * (chunk >> 2) + c));
            const int q = r * (chunk >> 2) + c;
            uint32_t lo, hi;
            i8x4_to_f16x2(w, lo, hi);
            sA[p_ix(q)] = make_uint2(lo, hi);
        }
        __syncthreads();

        uint4 qw = make_uint4(0, 0, 0, 0);
        if (live)
            qw = *(const uint4*)(b + (long long)n * row_bytes + (long long)ch * cq + kl * (CL >> 2));
        const uint32_t w4[4] = { qw.x, qw.y, qw.z, qw.w };

        if (live) {
            const int qb = m * (chunk >> 2) + kl * (CL >> 2);
            float p = 0.0f;                            /* the lane's half-group, an exact integer */
#pragma unroll
            for (int v = 0; v < 4; ++v) {              /* four bytes, four quads, sixteen codes */
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    uint32_t ql, qh;
                    u2x4_biased((w4[v] >> (8 * b)) & 0xffu, ql, qh);
                    const uint2 av = sA[p_ix(qb + 4 * v + b)];
                    p = dot4_f16x4(av.x, av.y, ql, qh, p);
                }
            }
            /* Fold the pair: lanes l and l^MT are the same row, the two halves of one group. */
            const float isg = p + __shfl_xor(p, MT);

            const int g = ch * CG + (kl >> 1);
            const float as = asum[(long long)g * asum_stride + m];
            const float is = isg - 128.0f * as;                    /* exact: the de-bias */
            const float iz = (float)zq[(long long)n * z_rb + g];
            const float sc = f16_to_f32(sb[(long long)n * (sb_rb >> 1) + g]);
            const float term = ((is - iz * as) * sSa[m]) * sc;     /* gemm_zp's parentheses */
            /* One slot per (row, group-in-chunk); MT*CG is 16 at every MT (64 bytes). Both
             * half-lanes of a group write the same folded value. */
            sT[warp * 16 + m * CG + (kl >> 1)] = term;
        }
        __syncthreads();
        /* Groups ch*CG + j, j ascending, into the row's owner lane: f32 adds are not associative
         * and the reference walks g ascending. This gather is the only cross-k-lane step; a
         * barrier and a few 64-byte LDS reads are cheaper than a shuffle round-trip. */
        if (live && kl == 0) {

            /* Group ch*CG + j comes from k-lanes 2j and 2j+1, already folded. */
#pragma unroll
            for (int j = 0; j < CG; ++j)
                if (m < M) acc += sT[warp * 16 + m * CG + j];
        }
        __syncthreads();
    }

    if (live && kl == 0 && m < M) y[(long long)m * y_pitch + n] = f32_to_bf16(acc);
}

// RDNA4's draft-head strategy: int8 WMMA, shared packed weights across token
// rows, integer zero-point removal. gfx11 needs 16 input bytes replicated in
// both half waves and exposes interleaved output rows. Decode canonical U2 in
// registers, so the model's packed VRAM footprint and relayout stay unchanged.
// Walk K128 groups in order (no split-K reassociation) and retain the reference
// scale parentheses. Unlike the old biased dot2, the integer partial is exact.
using W2I4=int __attribute__((ext_vector_type(4)));
using W2I8=int __attribute__((ext_vector_type(8)));
__device__ inline uint32_t w2_expand4(uint32_t v) {
    return (v&3u)|((v&12u)<<6)|((v&48u)<<12)|((v&192u)<<18);
}
__global__ __launch_bounds__(128) void gemm_w2a8_wmma(
    const int8_t* a,const float* sa,const uint8_t* b,const uint16_t* sb,int sb_rb,
    const uint8_t* zq,int z_rb,const float* asum,uint16_t* y,int M,int N,int K,int a_ld,int y_ld) {
    const int lane=threadIdx.x&31,wave=threadIdx.x>>5,r=lane&15,half=lane>>4;
    const int n0=blockIdx.x*64+wave*16,n=min(n0+r,N-1);
    float total[8]={};
    const float as=r<M?sa[r]:0.0f;
    for(int g=0;g<K/128;++g) {
        W2I8 acc={0,0,0,0,0,0,0,0};
#pragma unroll
        for(int kk=0;kk<8;++kk) {
            const uint32_t packed=*(const uint32_t*)(b+(size_t)n*(K/4)+g*32+kk*4);
            W2I4 wf={int(w2_expand4(packed)),int(w2_expand4(packed>>8)),
                     int(w2_expand4(packed>>16)),int(w2_expand4(packed>>24))};
            W2I4 xf={0,0,0,0};
            if(r<M) {
                const auto xp=(const uint32_t*)(a+(size_t)r*a_ld+g*128+kk*16);
                // quant_act_i8 swaps dwords 1 and 2 within each 16-code step.
                xf=W2I4{int(xp[0]),int(xp[2]),int(xp[1]),int(xp[3])};
            }
            acc=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,wf,true,xf,acc,false);
        }
        const float sum=r<M?asum[g*16+r]:0.0f;
#pragma unroll
        for(int j=0;j<8;++j) {
            const int row=min(n0+2*j+half,N-1);
            const float z=zq[(size_t)row*z_rb+g],s=f16_to_f32(sb[(size_t)row*(sb_rb/2)+g]);
            const float sub=float(acc[j])-z*sum;
            total[j]+=(sub*as)*s;
        }
    }
#pragma unroll
    for(int j=0;j<8;++j)if(r<M&&n0+2*j+half<N)y[(size_t)r*y_ld+n0+2*j+half]=f32_to_bf16(total[j]);
}

int mt_for(int M) { return M <= 1 ? 1 : M <= 2 ? 2 : M <= 4 ? 4 : M <= 8 ? 8 : kMTMax; }

}   // namespace

/* ================================================================== the launcher
 *
 * Codes: 0, -1 a required pointer is null, -2 an unsupported shape, -3 an unreadable pitch, -4 HIP.
 * `nt` is accepted for signature uniformity and ignored: the work is one warp per weight row.
 *
 * `b_scale` is the joined operand's base. The launcher finds the two planes through its header
 * (rad_planes.h's rad_planes_find) and passes each plane's base and row pitch in bytes, so the
 * kernel reads the container's bytes in place. */

/* A probe of the dot's exactness: one 64-code sample per lane, the f32 the dot produces beside the
 * exact integer. The test driver runs it as `dot [n]`; it is what sizes the bias. Two extern "C"
 * symbols, no row, nothing at serve time. */
extern "C" __global__ void __launch_bounds__(256) probe_dot_kernel(const int8_t* a,
                                                                   const uint8_t* codes,
                                                                   float* out, long long* exact)
{
    const int g = blockIdx.x * 32 + (int)(threadIdx.x / kWave) * 4 + (int)(threadIdx.x & 3);
    const uint32_t* w4 = (const uint32_t*)(codes + (long long)g * 16);
    float p = 0.0f;
    long long ex = 0;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t aw = *(const uint32_t*)(a + (long long)g * 64 + 4 * (4 * v + b));
            uint32_t ql, qh;
            u2x4_biased((w4[v] >> (8 * b)) & 0xffu, ql, qh);
            uint32_t lo, hi;
            i8x4_to_f16x2(aw, lo, hi);
            p = dot4_f16x4(lo, hi, ql, qh, p);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                ex += (long long)(int)(int8_t)((aw >> (8 * j)) & 0xffu) *
                      (long long)(128 + ((w4[v] >> (8 * b + 2 * j)) & 3u));
        }
    }
    out[g] = p;
    exact[g] = ex;
}

extern "C" int r3d_w2a8_probe_launch(const int8_t* a, const uint8_t* codes, float* out,
                                     long long* exact, int n)
{
    probe_dot_kernel<<<(n + 31) / 32, 256, 0, 0>>>(a, codes, out, exact);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

static int w2a8_launch(int64_t a, int64_t a_scale, int64_t b, int64_t b_scale, int64_t a_sum, int64_t y,
                                  int M, int N, int K, int group, int a_ld, int y_ld, int nt,
                                  int64_t stream,bool wmma)
{
    (void)nt;
    if (!a || !a_scale || !b || !b_scale || !a_sum || !y) return -1;
    if (M < 1 || N < 1 || K < 1) return -2;
    if (M > kMTMax) return -2;                        /* as the row's C_LE("M", 16) */
    if (group != kGroup) return -2;                   /* chunk = 128*16/MT */
    if (K % kGroup) return -2;
    if (K % 16) return -2;                            /* the step order is a 16-byte step */
    int mt = mt_for(M);
    while (mt < kMTMax && K % (2048 / mt)) mt *= 2;
    const int chunk = 2048 / mt;
    if (K % chunk) return -2;                         /* ragged chunk: the tile would read past K */
    const int G = K / group;
    if (G < 1) return -2;
    if (!a_ld) a_ld = K;
    if (!y_ld) y_ld = N;
    if (a_ld % 4) return -3;                          /* four codes per dword, staged whole */
    if (((uintptr_t)b & 15u) || ((uintptr_t)a & 3u)) return -3;

#ifdef _WIN32
    // layout/relayout validate the canonical F16-scale/U8-zero form once on
    // the host. Reuse its deterministic offsets; no GPU readback or fence.
    RadPlanesEntry descriptor[2];
    if (r3d_w2a8_plan(N, K, descriptor) < 0) return -2;
    const RadPlanesEntry* es = &descriptor[0];
    const RadPlanesEntry* ez = &descriptor[1];
    const void* sp = (const uint8_t*)(uintptr_t)b_scale + es->offset;
    const void* zp = (const uint8_t*)(uintptr_t)b_scale + ez->offset;
#else
    const RadPlanesHeader* h = rad_planes_header((const void*)(uintptr_t)b_scale);
    if (!h) return -2;                                /* not the joined form: rad.planes is expected */
    const RadPlanesEntry* es = nullptr;
    const RadPlanesEntry* ez = nullptr;
    const void* sp = rad_planes_find((const void*)(uintptr_t)b_scale, "scale", &es);
    const void* zp = rad_planes_find((const void*)(uintptr_t)b_scale, "zero", &ez);
#endif
    if (!sp || !zp || !es || !ez) return -2;
    if (es->dtype != RAD_F16) return -2;              /* this kernel reads an f16 scale */
    if (ez->dtype != RAD_U8) return -2;               /* ...and a byte-wide zero; see the header */
    if (es->rows != N || es->cols != G || ez->rows != N || ez->cols != G) return -2;
    if ((es->row_bytes & 1) || es->row_bytes < 2 * G || ez->row_bytes < G) return -3;

    if(wmma) {
        R3D_KLAUNCH(R3D_KNAME(gemm_w2a8_wmma),dim3((N+63)/64),dim3(128),(hipStream_t)stream,
            (const int8_t*)a,(const float*)a_scale,(const uint8_t*)b,(const uint16_t*)sp,(int)es->row_bytes,
            (const uint8_t*)zp,(int)ez->row_bytes,(const float*)a_sum,(uint16_t*)y,M,N,K,a_ld,y_ld);
        return hipGetLastError()==hipSuccess?0:-4;
    }

#define R3D_W2A8_LAUNCH(MT)                                                                          \
    do {                                                                                             \
        const dim3 grid((N + kWaves - 1) / kWaves), block(kBlockThreads);                             \
        R3D_KLAUNCH(R3D_KNAME((gemm_w2a8_kernel<MT>)), grid, block, (hipStream_t)stream,             \
                    (const int8_t*)a, (const float*)a_scale, 1, (const uint8_t*)b,                   \
                    (const uint16_t*)sp, (int)es->row_bytes, (const uint8_t*)zp, (int)ez->row_bytes, \
                    (const float*)a_sum, kMpad, (uint16_t*)y, M, N, K, chunk, a_ld, y_ld);           \
    } while (0)

    switch (mt) {
        case 1:  R3D_W2A8_LAUNCH(1);  break;
        case 2:  R3D_W2A8_LAUNCH(2);  break;
        case 4:  R3D_W2A8_LAUNCH(4);  break;
        case 8:  R3D_W2A8_LAUNCH(8);  break;
        default: R3D_W2A8_LAUNCH(16); break;
    }
#undef R3D_W2A8_LAUNCH
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r3d_gemm_nt_q_w2a8(int64_t a,int64_t sa,int64_t b,int64_t sb,int64_t sum,int64_t y,
    int M,int N,int K,int group,int ald,int yld,int nt,int64_t stream) {
    return w2a8_launch(a,sa,b,sb,sum,y,M,N,K,group,ald,yld,nt,stream,true);
}
// Qualification oracle for interleaved same-buffer microbenchmarks; not registered.
extern "C" int r3d_gemm_nt_q_w2a8_dot2(int64_t a,int64_t sa,int64_t b,int64_t sb,int64_t sum,int64_t y,
    int M,int N,int K,int group,int ald,int yld,int nt,int64_t stream) {
    return w2a8_launch(a,sa,b,sb,sum,y,M,N,K,group,ald,yld,nt,stream,false);
}

/* ================================================================== the shim
 *
 * gemm_nt_q's slots, as gemm_ntq_impl takes them: 0 a (i8, step order), 1 a_scale (f32, one per
 * row), 2 b (the u2 codes), 3 b_scale (the joined scale+zero), 4 y (bf16), 5 a_sum (f32,
 * group-major, mpad = 16 columns). */
extern "C" int r3d_rad_gemm_nt_q_w2a8(const RadArgs* a, RadStream s)
{
    if (!a) return R3D_NO(RAD_E_INVAL);
    const char* dt = r3d_gets(a, "dtype");
    if (dt && std::strcmp(dt, "w2a8") != 0) return R3D_NO(RAD_E_DTYPE);   /* the row is w2a8 only */

    const RadTensor* A = r3d_opt(a, 0);
    const RadTensor* AS = r3d_opt(a, 1);
    const RadTensor* B = r3d_opt(a, 2);
    const RadTensor* BS = r3d_opt(a, 3);
    const RadTensor* Y = r3d_opt(a, 4);
    const RadTensor* ASUM = r3d_opt(a, 5);
    if (!r3d_p(A) || !r3d_p(AS) || !r3d_p(B) || !r3d_p(BS) || !r3d_p(Y) || !r3d_p(ASUM))
        return R3D_NO(RAD_E_INVAL);

    if (A->dtype != RAD_I8) return R3D_NO(RAD_E_DTYPE);       /* quant_act_i8's codes */
    if (B->dtype != RAD_U2) return R3D_NO(RAD_E_DTYPE);       /* the grid's codes */
    if (Y->dtype != RAD_BF16) return R3D_NO(RAD_E_DTYPE);
    if (!r3d_is_f32(AS) || !r3d_is_f32(ASUM)) return R3D_NO(RAD_E_DTYPE);

    const long long N = r3d_geti_or(a, "N", 0), K = r3d_geti_or(a, "K", 0);
    const long long group = r3d_geti_or(a, "group", 0);
    if (N < 1 || N > INT_MAX || K < 1 || K > INT_MAX) return R3D_NO(RAD_E_SHAPE);
    if (group != kGroup) return R3D_NO(RAD_E_SHAPE);          /* no defaulting: gemm_zp refuses 0 */
    if (K % group || K % 16) return R3D_NO(RAD_E_SHAPE);
    const long long G = K / group;

    const long long ynel = r3d_numel(Y);
    if (N < 1 || ynel % N) return R3D_NO(RAD_E_SHAPE);
    const long long M = ynel / N;
    if (M < 1 || M > kMTMax) return R3D_NO(RAD_E_SHAPE);      /* declined; see the header */
    if (r3d_numel(A) < M * K || r3d_numel(B) < N * K) return R3D_NO(RAD_E_SHAPE);
    if (r3d_numel(AS) < M) return R3D_NO(RAD_E_INVAL);        /* gemm_zp's code for this one */
    if (r3d_numel(ASUM) < G * kMpad) return R3D_NO(RAD_E_INVAL);

    const long long ap = r3d_row_pitch(A);
    if (ap < K || ap % 4) return R3D_NO(RAD_E_STRIDE);        /* step order: four codes a dword */
    if (!r3d_contig(B)) return R3D_NO(RAD_E_STRIDE);          /* gemm_zp: contiguous codes only */
    long long yrows = 0;
    const long long yp = r3d_rows_pitch(Y, N, &yrows);
    if (yp < N) return R3D_NO(RAD_E_STRIDE);
    if (!r3d_contig(ASUM)) return R3D_NO(RAD_E_STRIDE);

#ifndef _WIN32
    const RadPlanesHeader* h = rad_planes_header(r3d_p(BS));
    if (!h) return R3D_NO(RAD_E_DTYPE);                       /* the joined form is the operand */
    const RadPlanesEntry* es = nullptr;
    const RadPlanesEntry* ez = nullptr;
    const void* sp = rad_planes_find(r3d_p(BS), "scale", &es);
    const void* zp = rad_planes_find(r3d_p(BS), "zero", &ez);
    if (!sp || !zp || !es || !ez) return R3D_NO(RAD_E_DTYPE);
    if (es->dtype != RAD_F16) return R3D_NO(RAD_E_DTYPE);
    if (ez->dtype != RAD_U8)
        return R3D_NO(RAD_E_DTYPE);   /* declined: a sub-byte zero plane needs the bit-extract
                                       * path (rad_load_bits). U8 is w2a8's form. */
    if (es->rows != N || es->cols != G || ez->rows != N || ez->cols != G) return R3D_NO(RAD_E_SHAPE);
    if ((es->row_bytes & 1) || es->row_bytes < 2 * G || ez->row_bytes < G) return R3D_NO(RAD_E_STRIDE);
#else
    RadPlanesEntry expected[2];
    const int64_t bytes = r3d_w2a8_plan(N, K, expected);
    // Ctx::bind_weights preserves the declared logical view [N,K], even when
    // the loader stores a joined byte layout. A standalone driver may instead
    // supply that stored [bytes] view. Neither is a device-header read.
    const bool logical = BS->rank == 2 && BS->dtype == RAD_F16 &&
                         BS->shape[0] == N && BS->shape[1] == K && r3d_contig(BS);
    const bool stored = BS->rank == 1 && r3d_contig(BS) &&
                        (BS->dtype == RAD_U8 || BS->dtype == RAD_F16) && BS->shape[0] >= bytes;
    if (bytes < 0 || (!logical && !stored)) return R3D_NO(RAD_E_SHAPE);
#endif

    if (!r3d_aligned(r3d_p(A), 4) || !r3d_aligned(r3d_p(B), 16)) return R3D_NO(RAD_E_ALIGN);

    const int rc = r3d_gemm_nt_q_w2a8(
        r3d_addr(A), r3d_addr(AS), r3d_addr(B), r3d_addr(BS), r3d_addr(ASUM), r3d_addr(Y), (int)M,
        (int)N, (int)K, (int)group, (int)ap, (int)yp, 0, (int64_t)s);
    /* Launcher codes (null, shape, pitch, HIP) to RAD codes, as in the gated row. */
    if (rc == 0) return RAD_OK;
    return R3D_NO(rc == -1 ? RAD_E_INVAL : rc == -2 ? RAD_E_SHAPE
                            : rc == -3 ? RAD_E_STRIDE : RAD_E_DEVICE);
}

/* ================================================================== the layout hook
 *
 * One of libr3d's few layout hooks, transcribed from libref's `ref_layout_gemm_q` with the checks
 * and their order unchanged:
 *
 *     if (n < 2 || operand != 3) return RAD_E_UNSUPPORTED;
 *     const ZpGrid* zg = zp_grid(dtype);  group = param "group";
 *     if (!zg || group <= 0 || !rad_enc_is(enc, "affine")) return RAD_E_DTYPE;
 *     transform empty, or beginning "givens";
 *     sel_roles(enc, sel, n, "scale", "zero") && enc->n_planes >= 3;
 *     plane[0]: role "codes", dtype == zg->codes, block {1,1};
 *     scale:    RAD_PLANE_TILED, RAD_F16, block {1, group};
 *     zero:     RAD_PLANE_TILED, zero_dt(...), block {1, group};
 *     return rad_planes_layout(enc, sel, planes, n, out);
 *
 * zp_grid, zero_dt and sel_roles are libref-internal statics, inlined below for w2a8: the grid is
 * { "w2a8", RAD_U2, ZP_I8_ROW }, zero_dt is U8|U2|U4|U5, and the practical form is U8 (the kernel
 * declines a sub-byte zero at its site). The answer is rad_planes.h's: the tag "rad.planes", the
 * dtype the first plane's, the shape the byte count. The hook moves no bytes.
 */
/* The writer for the joined operand this hook names: codes, scale and zero as one `rad.planes`
 * weight, assembled by rad_planes_relayout (header, entries, each plane's rows, copied). A layout
 * query answering RAD_OK promises "out describes the stored form, and relayout will produce it"
 * (rad_abi.h). Only a weight with no hook can be read in place, so a joined weight is placed in
 * VRAM while a plain one can stay on the mapped tier. No code is transformed. */
extern "C" int r3d_relayout_gemm_nt_q_w2a8(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* planes, int n_planes, void* dst,
                                           int64_t dst_bytes)
{
    (void)p; (void)n_p;
    if (operand != 3) return RAD_E_UNSUPPORTED;
#ifdef _WIN32
    const char* dt = r3d_pgets(p, n_p, "dtype");
    if (dt && !std::strcmp(dt, "w2a8")) {
        const int rc = r3d_w2a8_validate_planes(enc, sel, planes, n_planes,
            r3d_pgeti_or(p, n_p, "N", 0), r3d_pgeti_or(p, n_p, "K", 0));
        if (rc != RAD_OK) return rc;
    }
#endif
    return rad_planes_relayout(enc, sel, planes, n_planes, dst, dst_bytes);
}

/* Under RAD_R3D_TRACE, prints each layout query (operand, band dtype, planes offered) and its
 * return code. Otherwise a model that fails to load reports only that two rows want one weight in
 * two forms. */
static int r3d_layout_trace(const char* who, int operand, const char* dt, int n_planes, int rc) {
    if (r3d_trace_on())
        std::fprintf(stderr, "[r3d] %s: operand %d dtype %s planes %d -> %d\n", who, operand,
                     dt ? dt : "(none)", n_planes, rc);
    return rc;
}

extern "C" int r3d_layout_gemm_nt_q_w2a8(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* planes, int n, RadLayout* out)
{
    if (n < 2 || operand != 3) return r3d_layout_trace("r3d_layout_gemm_nt_q_w2a8", operand, r3d_pgets(p, n_p, "dtype"), n, RAD_E_UNSUPPORTED);
    const char* dt = r3d_pgets(p, n_p, "dtype");
    /* The (scale, zero) pair joined on operand 3 describes the container, not the code width, and
     * every row that reads one weight must answer with one form. So both packed grids pass here;
     * the code width is checked by each shim (gemm_nt_q_w2a8_m16 reads U2 only,
     * gemm_nt_q_w2a8_tiled reads U2 and U4). */
    if (!dt || (std::strcmp(dt, "w2a8") != 0 && std::strcmp(dt, "w4a8_asym") != 0))
        return r3d_layout_trace("r3d_layout_gemm_nt_q_w2a8", operand, r3d_pgets(p, n_p, "dtype"), n, RAD_E_DTYPE);                                            /* the packed grids */
    const long long group = r3d_pgeti_or(p, n_p, "group", 0);
    if (group <= 0) return r3d_layout_trace("r3d_layout_gemm_nt_q_w2a8", operand, r3d_pgets(p, n_p, "dtype"), n, RAD_E_DTYPE);
    if (!enc || !rad_enc_is(enc, "affine")) return r3d_layout_trace("r3d_layout_gemm_nt_q_w2a8", operand, r3d_pgets(p, n_p, "dtype"), n, RAD_E_DTYPE);
    if (enc->transform[0] && std::strncmp(enc->transform, "givens", RAD_ENC_STR) != 0)
        return r3d_layout_trace("r3d_layout_gemm_nt_q_w2a8", operand, r3d_pgets(p, n_p, "dtype"), n, RAD_E_DTYPE);
    if (!enc || enc->n_planes < 3 || !sel) return r3d_layout_trace("r3d_layout_gemm_nt_q_w2a8", operand, r3d_pgets(p, n_p, "dtype"), n, RAD_E_DTYPE);

    /* sel_roles(enc, sel, n, "scale", "zero"): one role per selected plane, in order. */
    if (n != 2) return r3d_layout_trace("r3d_layout_gemm_nt_q_w2a8", operand, r3d_pgets(p, n_p, "dtype"), n, RAD_E_DTYPE);
    for (int i = 0; i < 2; ++i) {
        const char* want = i == 0 ? "scale" : "zero";
        if (sel[i] < 0 || sel[i] >= enc->n_planes) return r3d_layout_trace("r3d_layout_gemm_nt_q_w2a8", operand, r3d_pgets(p, n_p, "dtype"), n, RAD_E_DTYPE);
        if (std::strncmp(enc->plane[sel[i]].role, want, RAD_ENC_STR) != 0) return r3d_layout_trace("r3d_layout_gemm_nt_q_w2a8", operand, r3d_pgets(p, n_p, "dtype"), n, RAD_E_DTYPE);
    }
    /* The codes plane is not part of this operand: role "codes", the grid's dtype, block {1,1}.
     * libref finds it by role over enc->plane, not by sel. */
    int codes = -1;
    for (int i = 0; i < enc->n_planes; ++i)
        if (std::strncmp(enc->plane[i].role, "codes", RAD_ENC_STR) == 0) { codes = i; break; }
    if (codes < 0) return r3d_layout_trace("r3d_layout_gemm_nt_q_w2a8", operand, r3d_pgets(p, n_p, "dtype"), n, RAD_E_DTYPE);
    if (enc->plane[codes].block[0] != 1 || enc->plane[codes].block[1] != 1) return r3d_layout_trace("r3d_layout_gemm_nt_q_w2a8", operand, r3d_pgets(p, n_p, "dtype"), n, RAD_E_DTYPE);

    for (int i = 0; i < 2; ++i) {
        const RadEncPlane& q = enc->plane[sel[i]];
        const RadTensor& t = planes[i];
        if (q.kind != RAD_PLANE_TILED) return r3d_layout_trace("r3d_layout_gemm_nt_q_w2a8", operand, r3d_pgets(p, n_p, "dtype"), n, RAD_E_DTYPE);
        if (q.block[0] != 1 || q.block[1] != group) return r3d_layout_trace("r3d_layout_gemm_nt_q_w2a8", operand, r3d_pgets(p, n_p, "dtype"), n, RAD_E_DTYPE);
        if (i == 0) {
            if (t.dtype != RAD_F16) return r3d_layout_trace("r3d_layout_gemm_nt_q_w2a8", operand, r3d_pgets(p, n_p, "dtype"), n, RAD_E_DTYPE);               /* the scale is f16 */
        } else {
            const uint32_t zd = t.dtype;
            const bool ok = zd == RAD_U8 || zd == RAD_U2 || zd == RAD_U4 || zd == RAD_U5;
            if (!ok) return r3d_layout_trace("r3d_layout_gemm_nt_q_w2a8", operand, r3d_pgets(p, n_p, "dtype"), n, RAD_E_DTYPE);                              /* zero_dt: never signed */
        }
    }
#ifdef _WIN32
    if (!std::strcmp(dt, "w2a8")) {
        const int rc = r3d_w2a8_validate_planes(enc, sel, planes, n,
            r3d_pgeti_or(p, n_p, "N", 0), r3d_pgeti_or(p, n_p, "K", 0));
        if (rc != RAD_OK) return r3d_layout_trace("r3d_layout_gemm_nt_q_w2a8", operand, dt, n, rc);
    }
#endif
    return r3d_layout_trace("r3d_layout_gemm_nt_q_w2a8", operand, r3d_pgets(p, n_p, "dtype"), n, rad_planes_layout(enc, sel, planes, n, out));
}
