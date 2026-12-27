// Experimental deployment choice; default preserves Radiance's native U2 draft.
// The shared route reuses its existing full-head/greedy-sampler path. No change
// to target sampling, acceptance rules, KV selection, or speculative depth.
#pragma once
#include <cstring>
namespace rad { namespace arch {
// 1: dedicated U2; 0: shared target head; -1: invalid policy.
inline int mtp_head_choice(const char* policy, bool has_u2) {
    if (!policy || !*policy || std::strcmp(policy, "auto") == 0) return has_u2 ? 1 : 0;
    if (std::strcmp(policy, "shared") == 0) return 0;
    return -1;
}
}}
