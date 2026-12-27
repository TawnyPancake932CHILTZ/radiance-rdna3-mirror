// Same compressed-to-fragment transpose as the pinned RDNA4 IQR decoder.
/* The unit's int8 tile in fragment order, two 64-K supertiles, through this wave's LDS tile `tr`.
 * A wave's LDS accesses complete in order, so only the compiler must not move the reads above the
 * writes; the second fence keeps the next unit's writes below these reads. */
__device__ __forceinline__ void frag(const uint32_t (&w)[16], uint8_t* tr, uint32_t lane,
                                     Stage8 (&s)[2]) {
#pragma unroll
    for (uint32_t q = 0; q < 16; ++q) *(uint32_t*)(tr + q * kTrPitch + 4u * lane) = w[q];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
    const uint8_t* row = tr + (lane & 15u) * kTrPitch + (lane >> 4) * 8u;
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
        uint32_t o[8];
#pragma unroll
        for (uint32_t t = 0; t < 4; ++t) {
            const uint2 g = *(const uint2*)(row + h * 64u + t * 16u);
            o[2 * t] = g.x;
            o[2 * t + 1] = g.y;
        }
        s[h].v = make_uint4(o[0], o[1], o[2], o[3]);
        s[h].w = make_uint4(o[4], o[5], o[6], o[7]);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
}

