// Adapted from pinned libr4d/r4d_gemm_iqr.hip, IqrPre and prefill kernel.
template <class F>
struct IqrPre {
    Ctx c;
    uint8_t* fragp;
    uint16_t* sc;          /* the fold scales the tile reads, or null where the scale buffer is */
    unsigned int* ctl;     /* three counters an N tile */
    uint32_t nbm;          /* the M bands: blocks an N tile */

    __device__ void begin(uint32_t bm, uint32_t bn, uint8_t* lds) const {
        (void)bm;
        using D = Dec<F>;
        static_assert(kPWaves * kTrBytes <= kPrefillLds, "a wave's transpose tile in the staging LDS");
        __shared__ __attribute__((aligned(16))) int8_t s_tab[D::kTab];
        __shared__ uint32_t s_part;
        const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
        unsigned int* const claimed = ctl + 3u * bn;
        unsigned int* const decoded = claimed + 1;
        Ctx cc = c;
        cc.tab = s_tab;
        uint8_t* const tr = lds + wave * kTrBytes;
        const uint32_t ksuper = c.nkb * 2u;
        bool staged = false;
        for (;;) {
            if (tid == 0)
                s_part = __hip_atomic_load(decoded, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >= 8u
                             ? 8u
                             : __hip_atomic_fetch_add(claimed, 1u, __ATOMIC_RELAXED,
                                                      __HIP_MEMORY_SCOPE_AGENT);
            __syncthreads();
            const uint32_t part = s_part;
            __syncthreads();
            if (part >= 8u) break;
            if (!staged) {
                D::stage(s_tab, cc, tid, kPWaves * kWave);
                __syncthreads();
                staged = true;
            }
            const uint32_t rt = bn * 8u + part;
            /* A unit's codes are fetched a unit ahead of its decode, so a wave's units do not
             * each wait out a memory round trip. */
            typename D::Raw cur = D::fetch(cc, rt, wave, lane, wave < c.nkb), nxt;
            for (uint32_t kb = wave; kb < c.nkb; kb += kPWaves) {
                if (kb + kPWaves < c.nkb) nxt = D::fetch(cc, rt, kb + kPWaves, lane, true);
                uint32_t w[16];
                D::template rows<false>(cur, cc, rb_ratio<F>(cc, rt * 16u + (lane & 15u), kb), w);
                if (kb + kPWaves < c.nkb) cur = nxt;
                D::unzero(cc, rt, kb, w);
                Stage8 s8[2];
                frag(w, tr, lane, s8);
#pragma unroll
                for (uint32_t h = 0; h < 2; ++h) {
                    uint8_t* d = fragp + ((size_t)rt * ksuper + 2u * kb + h) * kTileBytes +
                                 lane * kLaneBytes;
                    *(uint4*)d = s8[h].v;
                    *(uint4*)(d + 16) = s8[h].w;
                }
            }
            if (sc)
                for (uint32_t i = tid; i < 16u * c.nkb; i += kPWaves * kWave) {
                    const uint32_t kb = i / 16u;
                    sc[((size_t)rt * c.nkb + kb) * 16u + i % 16u] =
                        (uint16_t)fold_scale<F>(cc, rt * 16u + i % 16u, kb);
                }
            __threadfence();
            __syncthreads();
            if (tid == 0)
                __hip_atomic_fetch_add(decoded, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        if (tid == 0)
            while (__hip_atomic_load(decoded, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < 8u)
                __builtin_amdgcn_s_sleep(2);
        __syncthreads();
    }

    __device__ void end(uint32_t bn) const {
        if (threadIdx.x != 0) return;
        unsigned int* const claimed = ctl + 3u * bn;
        if (__hip_atomic_fetch_add(claimed + 2, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u ==
            nbm) {
            __hip_atomic_store(claimed, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(claimed + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(claimed + 2, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
};

template <class F, int RB>
__global__ __launch_bounds__(kPWaves * kWave) 
void iqr_prefill_kernel(IqrPre<F> pre, const uint8_t* __restrict__ A, const float* __restrict__ Sa,
                        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Sw,
                        uint16_t* __restrict__ C, uint32_t M, uint32_t K, uint32_t N, uint32_t a_ld,
                        uint32_t sa_ld, uint32_t sw_ld) {
    if constexpr (F::SC == kRowF32) {
        constexpr Form f{ F::KIND, F::B, F::LV, F::L, F::LRB, F::SC, 0 };
        const uint8_t* const sb = pre.c.S;
        gemm_8a8_prefill_body<true, 32, IqrPre<F>, true>(
            A, Sa, W, Sw, C, M, K, N, a_ld, sa_ld, sw_ld, pre, pre.c.scale_shift, (const float*)sb,
            (const float*)(sb + cf_off(f, N, K)));
    } else {
        gemm_8a8_prefill_body<true, RB>(A, Sa, W, Sw, C, M, K, N, a_ld, sa_ld, sw_ld, pre,
                                        pre.c.scale_shift);
    }
}

