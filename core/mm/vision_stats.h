#pragma once
#include <atomic>
#include <chrono>
namespace rad::mm {
inline int64_t vision_now_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct VisionStats {
    std::atomic<int64_t> decode_ns{0}, preprocess_ns{0}, queued_ns{0}, encode_ns{0};
    std::atomic<int64_t> cache_hits{0}, cache_misses{0};
    std::atomic<int64_t> encode_start_ns{0};
    std::atomic<int> phase{0}; // 0 prepared, 1 queued, 2 encoding, 3 ready, 4 cache hit
    std::atomic<int> status{0}; // negative: failed; publication stays on the scheduler thread
};
}
