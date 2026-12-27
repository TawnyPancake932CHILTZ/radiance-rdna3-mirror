#include "r3di_hsimd.h"
extern "C" void r3di_hsimd_iqr_trellis_tile_sc(const uint8_t*,int64_t,int,int64_t,uint8_t*);
namespace r3di_hsimd {
void iqr_trellis_tile(const uint8_t* r,int64_t rb,int b,int64_t nkb,uint8_t* out) {
    r3di_hsimd_iqr_trellis_tile_sc(r,rb,b,nkb,out);
}
}
