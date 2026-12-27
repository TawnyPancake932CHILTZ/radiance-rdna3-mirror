/* Experimental gfx110x h256/gqa4 BF16 attention for Qwen3.5 siblings.
 * Reuses the audited h256 template bodies at GQA=4; no gqa6 constraint is widened.
 * Only ordinary causal launches, block 16 and BF16 KV are registered here. */
#define R3DA_ATTN_GQA 4
#define r3da_attn_dims r3da_attn_dims_gqa4
#define r3da_cfg_split r3da_cfg_split_gqa4
#include "r3d_attn_h256_contract.h"
#include "attn_h256/r3da_attn_args.h"
#include "attn_h256/r3da_attn_prefill_h256_gqa6.hip"
#include "attn_h256/r3da_attn_decode_h256_gqa6.hip"

extern "C" void r3da_attn_dims(int* hd, int* gqa, int* bs, int* rows) {
    if (hd) *hd = 256; if (gqa) *gqa = 4; if (bs) *bs = 16; if (rows) *rows = 64;
}
extern "C" void r3da_cfg_split(const RadArgs* a, R3daSplitCfg* out) {
    out->splits = (int)r3d_geti_or(a, "splits", 0);
}

namespace {
constexpr int kPrefillWarps = 24, kPrefillTile = 48, kPrefillOpt = 3954187;

template<bool Decode>
int launch_gqa4_bf16(const RadArgs* a, RadStream stream) {
    const int valid = r3d_attn_h256_validate(a, Decode, RAD_BF16, 4);
    if (valid != RAD_OK) return valid;
    R3daArgs r;
    int rc;
    if constexpr (Decode) {
        rc = decode_common<256, 4, 16, R3DA_D_OPT>(a, &r);
        if (rc != RAD_OK) return rc;
        return decode_launch<256, 4, 16, R3DA_D_OPT, 1>(&r, (hipStream_t)stream);
    } else {
        rc = fill_paged(a, &r, 256);
        if (rc != RAD_OK) return rc;
        r3da_prefill_split_setup<kPrefillWarps, kPrefillTile, 256, 4>(a, &r);
        return r3da_prefill_launch<kPrefillWarps, kPrefillTile, 256, 4, 16, 1, kPrefillOpt>(
            &r, (hipStream_t)stream);
    }
}
}

extern "C" int r3d_rad_attn_h256_gqa4_bf16_decode(const RadArgs* a, RadStream s) {
    return launch_gqa4_bf16<true>(a, s);
}
extern "C" int r3d_rad_attn_h256_gqa4_bf16_prefill(const RadArgs* a, RadStream s) {
    return launch_gqa4_bf16<false>(a, s);
}
extern "C" int64_t r3d_attn_h256_gqa4_decode_scratch(const RadArgs* a) {
    const int rc = r3d_attn_h256_scratch_contract(a, true, 4);
    if (rc != RAD_OK) return rc;
    return decode_scratch<256, 4, 16, R3DA_D_OPT>(a);
}
extern "C" int64_t r3d_attn_h256_gqa4_prefill_scratch(const RadArgs* a) {
    const int rc = r3d_attn_h256_scratch_contract(a, false, 4);
    if (rc != RAD_OK) return rc;
    return r3da_prefill_scratch<kPrefillWarps, kPrefillTile, 256, 4>(a);
}
