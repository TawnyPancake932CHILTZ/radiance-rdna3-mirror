#pragma once
#include "../mem/kv.h"
#include <algorithm>
#include <cstdint>
#include <vector>
namespace rad {
struct HipPriorityRange { int64_t offset=0, bytes=0; int priority=0; };
// Derive byte ranges from the same group geometry used by carve(). This is an
// allocation preference only: never changes the block table, capacity or scores.
inline bool kv_allocation_priority(const KVManager& kv, int64_t pool_bytes,
                                   int64_t hot_tokens, std::vector<HipPriorityRange>& out) {
    out.clear();
    if(pool_bytes<=0 || hot_tokens<=0)return false;
    const int64_t tokens=kv.paged_tokens(pool_bytes);
    if(tokens<=0 || tokens==KVManager::kUnboundedTokens || hot_tokens>tokens)return false;
    int64_t offset=0;
    for(const auto& p:kv.plans()) {
        if(p.index==0 || p.zero)continue;
        if(p.kind!=RAD_KV_FULL && !p.stateful())return false; // windows need their capped split
        const int64_t blocks=p.paged()?tokens/p.block_size:0;
        const int64_t bytes=p.paged()?blocks*p.bytes_per_block:p.n_states*p.bytes_per_state;
        offset=(offset+RAD_ALIGN_UNIT-1)/RAD_ALIGN_UNIT*RAD_ALIGN_UNIT;
        if(p.n_layers<=0 || bytes<=0 || bytes>pool_bytes-offset || bytes%p.n_layers)return false;
        if(p.paged()) {
            const int64_t stride=bytes/p.n_layers;
            const int64_t hot_blocks=std::min(blocks,(hot_tokens+p.block_size-1)/p.block_size);
            const int64_t hot=hot_blocks*p.layer_bytes_per_block();
            for(int64_t layer=0;layer<p.n_layers;++layer)
                out.push_back({offset+layer*stride,hot,1});
        } else out.push_back({offset,bytes,2});
        offset+=bytes;
    }
    return !out.empty();
}
#if defined(_WIN32) && defined(RAD_USE_HIP_RUNTIME)
int hip_prioritize_next_allocation(int64_t bytes,const std::vector<HipPriorityRange>& ranges);
void hip_clear_allocation_priority();
#endif
}
