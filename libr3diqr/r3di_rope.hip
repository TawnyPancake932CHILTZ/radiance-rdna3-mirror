// Portable scalar RoPE imported from Radiance v2 ddcb9c69; see rope-import.json.
#include "r3di_device.h"
#include "r3di_args.h"
#include "rad_yarn.h"
#include <climits>
static constexpr uint32_t kThreads=256;
__device__ inline float bf16_to_f32(uint16_t h){return __uint_as_float((uint32_t)h<<16);}
__device__ inline uint16_t f32_to_bf16(float f){return r3di_bf16(f);}
static inline int dt_bf16(const RadTensor* t){return t&&t->dtype==RAD_BF16?RAD_OK:RAD_E_DTYPE;}
static inline int dt_i32(const RadTensor* t){return t&&(t->dtype==RAD_I32||t->dtype==RAD_U32)?RAD_OK:RAD_E_DTYPE;}
#define R3DI_NEED(x) do {const int c=(x);if(c!=RAD_OK)return R3DI_NO(c);}while(0)
__device__ __forceinline__ int rope_comp(int mode, uint32_t i, const int* sec, int n_sec,
                                         uint32_t* j) {
    *j = i;
    if (mode == 3) {
        if (i % 3 == 1 && (int)i < 3 * sec[1]) return 1;
        if (i % 3 == 2 && (int)i < 3 * sec[2]) return 2;
        return 0;
    }
    int c = 0, start = 0;
    while (c + 1 < n_sec && (int)i >= start + sec[c]) { start += sec[c]; ++c; }
    *j = i - (uint32_t)start;
    return c;
}

// This qualification entry uses ordinary HIP launches; chained requests are rejected.
#define R3DI_ROPE_PARAMS                                                                          \
    uint16_t* __restrict__ qkv, const int32_t* __restrict__ pos, uint32_t head_dim,              \
    uint32_t n_rope_heads, uint32_t rot, uint32_t nfreq, int den, int gptj, float theta,         \
    float rscale, uint32_t row_pitch, int mode, int s0, int s1, int s2, int n_sec,               \
    uint32_t plane, RadYarn yarn, RadLlama3 l3
#define R3DI_ROPE_ARGS                                                                            \
    qkv, pos, head_dim, n_rope_heads, rot, nfreq, den, gptj, theta, rscale, row_pitch, mode, s0, \
    s1, s2, n_sec, plane, yarn, l3
__device__ __forceinline__ void rope_body(R3DI_ROPE_PARAMS) {
    const uint32_t m = blockIdx.x;
    const uint32_t half = rot / 2;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float p0 = (float)pos[m] / div;
    const int sec[3] = { s0, s1, s2 };

    for (uint32_t t = threadIdx.x + blockIdx.y * kThreads; t < n_rope_heads * half;
         t += kThreads * gridDim.y) {
        const uint32_t h = t / half, i = t % half;
        uint16_t* __restrict__ hd = qkv + (size_t)m * row_pitch + (size_t)h * head_dim;
        float inv = 1.0f / powf(theta, (float)(2 * i) / (float)den);
        float p = p0;
        if (plane) {
            uint32_t j = i;
            const int c = rope_comp(mode, i, sec, n_sec, &j);
            p = (float)pos[(size_t)c * plane + m] / div;
            if (mode == 4)
                inv = 1.0f / powf(theta, (float)(2 * j) / (float)(2 * sec[c]));
        }
        inv = yarn.frequency(inv, (int)i);
        inv = l3.frequency(inv);
        /* The proportional ladder rotates the whole head with every frequency past nfreq zero
         * (HF's _compute_proportional_rope_parameters): pair i is (i, i + head_dim/2), and pairs
         * past nfreq turn by 0 (cos 1, sin 0), returning the value exactly. */
        if (i >= nfreq) inv = 0.0f;
        const float ang = p * inv;
        float c, s;
        sincosf(ang, &s, &c);
        if (yarn.factor != 0.0f) { c *= yarn.magnitude; s *= yarn.magnitude; }
        const uint32_t i0 = gptj ? 2 * i : i;
        const uint32_t i1 = gptj ? 2 * i + 1 : i + half;
        const float x0 = bf16_to_f32(hd[i0]), x1 = bf16_to_f32(hd[i1]);
        hd[i0] = f32_to_bf16(x0 * c - x1 * s);
        hd[i1] = f32_to_bf16(x0 * s + x1 * c);
    }
}
__global__ __launch_bounds__(kThreads) void rope_kernel(R3DI_ROPE_PARAMS) {
    rope_body(R3DI_ROPE_ARGS);
}
#undef R3DI_ROPE_ARGS
#undef R3DI_ROPE_PARAMS

// The same rotary at prefill row counts with each (token, pair) angle computed once. rope_kernel
// gives every (head, pair) its own thread, which recomputes powf and the accurate sincosf for every
// head; the angle depends on the token and the pair alone, so at 32 heads 31 of 32 evaluations are
// repeats (q at 408 tokens: ~50 us on gfx1200). Here a thread owns one pair of one token and turns
// that pair in every head. Byte-identical: the angle, cos and sin are rope_kernel's expressions on
// the same inputs, and each head's two stores are its.
__global__ __launch_bounds__(kThreads) void rope_rows_kernel(
    uint16_t* __restrict__ qkv, const int32_t* __restrict__ pos, uint32_t M,
    uint32_t head_dim, uint32_t n_rope_heads, uint32_t rot, uint32_t nfreq, int den, int gptj,
    float theta, float rscale, uint32_t row_pitch,
    int mode, int s0, int s1, int s2, int n_sec, uint32_t plane, RadYarn yarn, RadLlama3 l3) {
    const uint32_t half = rot / 2;
    const uint32_t rpb = kThreads / half;                 // rows a block; half <= kThreads
    const uint32_t m = blockIdx.x * rpb + threadIdx.x / half, i = threadIdx.x % half;
    if (threadIdx.x >= rpb * half || m >= M) return;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float p0 = (float)pos[m] / div;
    const int sec[3] = { s0, s1, s2 };

    float inv = 1.0f / powf(theta, (float)(2 * i) / (float)den);
    float p = p0;
    if (plane) {
        uint32_t j = i;
        const int c = rope_comp(mode, i, sec, n_sec, &j);
        p = (float)pos[(size_t)c * plane + m] / div;
        if (mode == 4)
            inv = 1.0f / powf(theta, (float)(2 * j) / (float)(2 * sec[c]));
    }
    inv = yarn.frequency(inv, (int)i);
    inv = l3.frequency(inv);
    if (i >= nfreq) inv = 0.0f;
    const float ang = p * inv;
    float c, s;
    sincosf(ang, &s, &c);
    if (yarn.factor != 0.0f) { c *= yarn.magnitude; s *= yarn.magnitude; }
    const uint32_t i0 = gptj ? 2 * i : i;
    const uint32_t i1 = gptj ? 2 * i + 1 : i + half;
    uint16_t* __restrict__ row = qkv + (size_t)m * row_pitch;
    for (uint32_t h = 0; h < n_rope_heads; ++h) {
        uint16_t* __restrict__ hd = row + (size_t)h * head_dim;
        const float x0 = bf16_to_f32(hd[i0]), x1 = bf16_to_f32(hd[i1]);
        hd[i0] = f32_to_bf16(x0 * c - x1 * s);
        hd[i1] = f32_to_bf16(x0 * s + x1 * c);
    }
}

static int rope_launch(int64_t qkv, int64_t pos, int M, int head_dim, int n_rope_heads, int rot, int den,
                       int gptj, float theta, float rscale, int row_pitch, int mode,
                       const int* sec, int n_sec, int plane, RadYarn yarn, int64_t stream,
                       int nfreq = -1, RadLlama3 l3 = RadLlama3{}, bool rows_form = false,
                       bool chain = false) {
    if (chain) return -3;
    if (!qkv || !pos) return -1;
    if (M <= 0 || head_dim <= 0 || n_rope_heads <= 0) return -2;
    if (rot <= 0 || rot > head_dim || (rot & 1)) return -3;
    if (n_sec < 0 || n_sec > 3 || (n_sec && !sec)) return -3;
    if (!row_pitch) row_pitch = n_rope_heads * head_dim;
    const uint32_t pairs = (uint32_t)n_rope_heads * (uint32_t)(rot / 2);
    const uint32_t gy = (pairs + kThreads - 1) / kThreads;
    const int s0 = n_sec > 0 ? sec[0] : 0, s1 = n_sec > 1 ? sec[1] : 0, s2 = n_sec > 2 ? sec[2] : 0;
    if (nfreq < 0) nfreq = rot / 2;
    /* Prefill rows with at least four heads: one angle a (token, pair), every head turned with it
     * (rope_rows_kernel, the same bytes). Decode rows keep a thread a (head, pair), which spreads a
     * single token over the card. Opt-in by op name (`rope_rows`): every other caller's launch is
     * the one it had. */
    if (rows_form && M >= 64 && n_rope_heads >= 4 && rot / 2 <= (int)kThreads) {
        const uint32_t rpb = kThreads / (uint32_t)(rot / 2);
        hipLaunchKernelGGL(rope_rows_kernel, dim3(((uint32_t)M + rpb - 1) / rpb), dim3(kThreads), 0,
                           (hipStream_t)stream, (uint16_t*)qkv, (const int32_t*)pos, (uint32_t)M,
                           (uint32_t)head_dim, (uint32_t)n_rope_heads, (uint32_t)rot,
                           (uint32_t)nfreq, (int)den, gptj, theta, rscale, (uint32_t)row_pitch, mode,
                           s0, s1, s2, n_sec, (uint32_t)plane, yarn, l3);
        return hipGetLastError() == hipSuccess ? 0 : -4;
    }
#define R3DI_ROPE(K_)                                                                             \
    hipLaunchKernelGGL(K_, dim3((uint32_t)M, gy), dim3(kThreads), 0, (hipStream_t)stream,        \
                       (uint16_t*)qkv, (const int32_t*)pos, (uint32_t)head_dim,                  \
                       (uint32_t)n_rope_heads, (uint32_t)rot, (uint32_t)nfreq, (int)den, gptj,   \
                       theta, rscale, (uint32_t)row_pitch, mode, s0, s1, s2, n_sec,              \
                       (uint32_t)plane, yarn, l3)
    R3DI_ROPE(rope_kernel);
#undef R3DI_ROPE
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

enum { RP_QKV = 0, RP_POS };

/* `rows_form`: the row is `rope_rows`, which may turn every head of a (token, pair) with the one
 * angle it computed (rope_rows_kernel). Every other caller passes false. */
static int rope_emit(const RadArgs* a, RadStream s, bool rows_form) {
    if (r3di_geti_or(a, "chain", 0)) return RAD_E_UNSUPPORTED;
    const RadTensor* qkv = r3di_opt(a, RP_QKV);
    const RadTensor* pos = r3di_opt(a, RP_POS);
    if (!qkv || !pos) return R3DI_NO(RAD_E_INVAL);
    R3DI_NEED(dt_bf16(qkv));
    R3DI_NEED(dt_i32(pos));
    if (!r3di_contig(pos)) return R3DI_NO(RAD_E_STRIDE);

    const long long head_dim  = r3di_geti_or(a, "head_dim", 0);
    const long long n_head    = r3di_geti_or(a, "n_head", 0);
    const long long n_head_kv = r3di_geti_or(a, "n_head_kv", 0);
    const long long rot       = r3di_geti_or(a, "rotary_dim", head_dim);
    if (head_dim <= 0 || n_head <= 0 || n_head_kv < 0) return R3DI_NO(RAD_E_SHAPE);
    if (rot <= 0 || rot > head_dim || (rot & 1)) return R3DI_NO(RAD_E_SHAPE);

    /* `ladder`: `rotary` (default) measures the base ladder in `rot`; `head` in `head_dim` (the
     * proportional variant). */
    const char* lad = r3di_gets(a, "ladder");
    long long den = rot;
    if (lad) {
        if (!std::strcmp(lad, "head")) den = head_dim;
        else if (std::strcmp(lad, "rotary")) return R3DI_NO(RAD_E_UNSUPPORTED);
    }
    /* `head` is HF's proportional RoPE: the rotation spans the whole head (pair i is
     * (i, i + head_dim/2)) and only the first rotary_dim/2 frequencies are non-zero. Pairing
     * (i, i + rot/2) instead turns the wrong channels (Gemma 4's global layers, 128 of 512) and
     * degrades long-range attention. */

    /* The mode sets how many components a position has. With [M] positions, mrope and imrope are
     * neox. With [C, M] positions and `sections`, each frequency reads its section's component
     * (docs/OPS.md, `rope`). */
    const char* mode = r3di_gets(a, "mode");
    int gptj = 0, mc = 0;
    if (mode) {
        if (!std::strcmp(mode, "gptj")) gptj = 1;
        else if (!std::strcmp(mode, "mrope")) mc = 2;
        else if (!std::strcmp(mode, "imrope")) mc = 3;
        else if (!std::strcmp(mode, "axial")) mc = 4;
        else if (std::strcmp(mode, "neox")) return R3DI_NO(RAD_E_SCHEMA);
    }
    int sec[3] = { 0, 0, 0 }, n_sec = 0;
    for (const char* v = r3di_gets(a, "sections"); v && *v;) {
        char* e = nullptr;
        const int64_t x = std::strtol(v, &e, 10);
        if (e == v) break;
        if (x <= 0 || n_sec >= 3) return R3DI_NO(RAD_E_SHAPE);
        sec[n_sec++] = (int)x;
        v = e;
    }

    const long long row = (n_head + 2 * n_head_kv) * head_dim;
    long long M = 0;
    const long long pitch = r3di_rows_pitch(qkv, row, &M);
    if (pitch < 0) return R3DI_NO(RAD_E_STRIDE);
    if (pos->rank < 1 || pos->rank > 2) return RAD_E_SHAPE;
    const bool multi = pos->rank == 2;
    const long long Mp = multi ? pos->shape[1] : r3di_numel(pos);
    if (Mp <= 0 || M < Mp) return R3DI_NO(RAD_E_SHAPE);
    int plane = 0;
    if (multi) {
        if (!mc || n_sec == 0) return R3DI_NO(RAD_E_SHAPE);
        if (pos->shape[0] < (mc == 3 ? 3 : n_sec)) return R3DI_NO(RAD_E_SHAPE);
        if (mc == 3 && n_sec != 3) return R3DI_NO(RAD_E_SHAPE);
        if (mc != 3 && [&] { int t = 0; for (int c = 0; c < n_sec; ++c) t += sec[c];
                             return t != (int)(rot / 2); }())
            return R3DI_NO(RAD_E_SHAPE);
        plane = (int)pos->shape[1];
    }

    const float theta  = (float)r3di_getf(a, "theta", 10000.0);
    const float rscale = (float)r3di_getf(a, "scale", 1.0);
    if (!(theta > 0.0f) || !std::isfinite(theta) || !std::isfinite(rscale) || rscale < 0.0f) return RAD_E_INVAL;
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return R3DI_NO(RAD_E_INVAL);
    /* No model uses YaRN with the axial vision rotary or a linear position divide. */
    if (yarn.factor != 0.0f && (mc == 4 || rscale != 1.0f)) return R3DI_NO(RAD_E_UNSUPPORTED);
    /* Llama 3's scaling: one-component positions only, and never beside YaRN (libref refuses
     * both alike). */
    const RadLlama3 l3 = rad_llama3_args(a);
    if (!rad_llama3_valid(l3) || (l3.factor != 0.0f && yarn.factor != 0.0f))
        return R3DI_NO(RAD_E_INVAL);
    if (l3.factor != 0.0f && (mc == 4 || multi)) return R3DI_NO(RAD_E_UNSUPPORTED);
    /* The Q and K heads rotate; the trailing V heads do not. */
    long long rot_l = rot, nfreq = rot / 2;
    if (den == head_dim && rot < head_dim && !multi && !gptj && mc == 0) rot_l = head_dim;
    return rope_launch(r3di_addr(qkv), r3di_addr(pos), (int)Mp, (int)head_dim,
                       (int)(n_head + n_head_kv), (int)rot_l, (int)den, gptj, theta, rscale,
                       (int)pitch, mc, sec, n_sec, plane, yarn, (int64_t)(uintptr_t)s,
                       (int)nfreq, l3, rows_form, r3di_geti_or(a, "chain", 0) != 0 && Mp <= 64) == 0
        ? RAD_OK
        : RAD_E_DEVICE;
}

extern "C" int r3di_rad_rope(const RadArgs* a, RadStream s) {
    return rope_emit(a, s, false);
}

/* `rope_rows`: the same rotation, whose launch may compute one angle a (token, pair) and turn every
 * head with it (rope_rows_kernel, the same bytes) at prefill row counts. */
extern "C" int r3di_rad_rope_rows(const RadArgs* a, RadStream s) {
    return rope_emit(a, s, true);
}

// Scalar body from v2 r4d_qk_norm_rope_gate.hip, ordinary HIP launch.
__global__ __launch_bounds__(64) void rope_table_kernel(const void* pos,void* cs,
    int64_t rows,int rot,int den,float theta,float scale,bool f32,bool i64,RadYarn yarn) {
 const int64_t p=i64?((const int64_t*)pos)[blockIdx.x]:((const int32_t*)pos)[blockIdx.x];
 if(p<0||p>=rows)return;
 const int half=rot/2;const float at=(float)p/(scale!=0?scale:1.0f);
 for(int i=threadIdx.x;i<half;i+=blockDim.x){
  const float inv=yarn.frequency(1.0f/powf(theta,(float)(2*i)/(float)den),i);
  float c,s;sincosf(at*inv,&s,&c);
  if(yarn.factor!=0){c*=yarn.magnitude;s*=yarn.magnitude;}
  const size_t o=(size_t)p*rot;
  if(f32){((float*)cs)[o+i]=c;((float*)cs)[o+half+i]=s;}
  else {((uint16_t*)cs)[o+i]=r3di_bf16(c);((uint16_t*)cs)[o+half+i]=r3di_bf16(s);}
 }
}
extern "C" int r3di_rad_rope_table(const RadArgs* a,RadStream stream) {
 if(!a||r3di_geti_or(a,"chain",0))return RAD_E_UNSUPPORTED;
 auto p=r3di_opt(a,0),c=r3di_opt(a,1);
 if(!p||!c||!p->data||!c->data)return RAD_E_INVAL;
 if(!r3di_contig(p)||!r3di_contig(c))return RAD_E_STRIDE;
 if((p->dtype!=RAD_I32&&p->dtype!=RAD_I64)||(c->dtype!=RAD_F32&&c->dtype!=RAD_BF16))return RAD_E_DTYPE;
 const int64_t m=r3di_numel(p),rot=r3di_geti_or(a,"rot",0),n=r3di_numel(c);
 if(m<=0||m>INT_MAX||rot<2||rot>INT_MAX||rot%2||n<=0||n%rot)return RAD_E_SHAPE;
 int64_t den=rot;const char* ladder=r3di_gets(a,"ladder");
 if(ladder){if(!strcmp(ladder,"head"))den=r3di_geti_or(a,"head_dim",0);else if(strcmp(ladder,"rotary"))return RAD_E_UNSUPPORTED;}
 if(den<=0||den>INT_MAX)return RAD_E_SHAPE;
 float theta=(float)r3di_getf(a,"theta",10000),scale=(float)r3di_getf(a,"scale",1);
 auto y=rad_yarn_args(a);
 if(!(theta>0)||!std::isfinite(theta)||!std::isfinite(scale)||scale<0||!rad_yarn_valid(y)||(y.factor!=0&&scale!=1))return RAD_E_INVAL;
 return R3DI_EMIT(stream,rope_table_kernel,dim3((uint32_t)m),dim3(64),0,p->data,c->data,n/rot,(int)rot,(int)den,theta,scale,c->dtype==RAD_F32,p->dtype==RAD_I64,y);
}

