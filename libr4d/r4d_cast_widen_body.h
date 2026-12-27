#pragma once
// The encoder and the focused text profile share exactly the same widening
// implementation. A BF16 vocabulary head (the legacy MXFP4 RAD) needs this
// device cast even when the vision tower executes on the CPU.
#include <hip/hip_runtime.h>
#include "r4d.h"
#include "r4d_args.h"

namespace r4d_cast_widen_detail {
constexpr uint32_t kThreads = 256;
constexpr uint32_t kGridYMax = 65535;
static inline uint32_t grid_rows(int64_t M) {
    return (uint32_t)(M < (int64_t)kGridYMax ? M : (int64_t)kGridYMax);
}
__global__ __launch_bounds__(kThreads) void widen_kernel(
    const uint16_t* __restrict__ x, float* __restrict__ y, uint32_t n, uint32_t x_ld,
    uint32_t y_ld, uint32_t M) {
    const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) return;
    for (uint32_t m = blockIdx.y; m < M; m += gridDim.y)
        y[(size_t)m * y_ld + i] = __builtin_bit_cast(float, (uint32_t)x[(size_t)m * x_ld + i] << 16);
}
} // namespace r4d_cast_widen_detail

extern "C" int r4d_widen_bf16_f32(int64_t x, int64_t y, int M, int n, int x_ld, int y_ld, int64_t stream) {
    if (!x || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    hipLaunchKernelGGL(r4d_cast_widen_detail::widen_kernel,
                       dim3((uint32_t)((n + r4d_cast_widen_detail::kThreads - 1) / r4d_cast_widen_detail::kThreads),
                            r4d_cast_widen_detail::grid_rows(M)),
                       dim3(r4d_cast_widen_detail::kThreads), 0, (hipStream_t)stream, (const uint16_t*)x, (float*)y,
                       (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)M);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r4d_rad_cast_widen(const RadArgs* a, RadStream s) {
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* y = r4d_opt(a, 1);
    if (!x || !y) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || y->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", r4d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, Mx = 0;
    const long long y_ld = r4d_rows_pitch(y, n, &M);
    const long long x_ld = r4d_rows_pitch(x, n, &Mx);
    if (y_ld < 0 || x_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || Mx < M) return R4D_NO(RAD_E_SHAPE);
    const int rc = r4d_widen_bf16_f32(r4d_addr(x), r4d_addr(y), (int)M, (int)n, (int)x_ld,
                                    (int)y_ld, (int64_t)(uintptr_t)s);
    return rc == 0 ? RAD_OK : R4D_NO(rc == -4 ? RAD_E_DEVICE : RAD_E_SHAPE);
}
