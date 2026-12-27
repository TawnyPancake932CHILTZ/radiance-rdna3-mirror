/* directio.cpp -- see directio.h for why the page cache is not wanted here. */
#include "directio.h"
#include "../rad_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace rad {
namespace {

/* Bounce buffer size; allocated on first misaligned use only. */
constexpr int64_t kBounceBytes = 1 << 20;

int64_t align_down(int64_t v, int64_t a) { return v / a * a; }

/* Reads up to `bytes`, stopping at end of file. Returns the byte count, or a negative error. */
int64_t pread_some(const platform::File& file, void* dst, int64_t bytes, int64_t off) {
    int64_t done = 0;
    while (done < bytes) {
        int64_t r = file.read_at((uint8_t*)dst + done, bytes - done, off + done);
        if (r < 0) {
            return RAD_E_IO;
        }
        if (r == 0) break;
        done += r;
        // A short unbuffered read at EOF can end inside a sector. Retrying at
        // that offset violates direct-I/O alignment (Windows and O_DIRECT).
        // Callers verify that this short result still covers their exact slice.
        if (done < bytes && r % DirectFile::alignment() != 0) break;
    }
    return done;
}

/* Fill `bytes` exactly. A short pread inside the file is a torn read, not a smaller one: end of
 * file inside a range the caller said was there is an error. */
int pread_exact(const platform::File& file, void* dst, int64_t bytes, int64_t off) {
    const int64_t got = pread_some(file, dst, bytes, off);
    if (got < 0) return (int)got;
    if (got != bytes) return RAD_E_IO;
    dio_progress.fetch_add((uint64_t)bytes, std::memory_order_relaxed);
    return RAD_OK;
}

int pwrite_exact(const platform::File& file, const void* src, int64_t bytes, int64_t off) {
    int64_t done = 0;
    while (done < bytes) {
        int64_t w = file.write_at((const uint8_t*)src + done, bytes - done, off + done);
        if (w <= 0) {
            return RAD_E_IO;
        }
        done += w;
    }
    return RAD_OK;
}

}  /* namespace */

DirectFile::~DirectFile() { close(); }

int DirectFile::open(const char* path, int flags) {
    if (!path || !*path) return RAD_E_INVAL;
    close();

    const bool want_write = (flags & RAD_DIO_WRITE) != 0;
    /* O_RDWR whenever writing, even if the caller only said RAD_DIO_WRITE: a write that does not
     * cover a whole block has to read the block first (see write_at), and O_WRONLY would turn that
     * into an EBADF at the worst possible moment. */
    unsigned oflags = platform::File::Read | (want_write ? platform::File::Write : 0);
    if (flags & RAD_DIO_CREATE) oflags |= platform::File::Create;
    if (flags & RAD_DIO_TRUNC)  oflags |= platform::File::Truncate;
    std::string error;
    direct_ = file_.open(path, oflags | platform::File::Direct, &error);

    if (!file_.valid() && file_.direct_unavailable()) {
        /* The filesystem, not the file: tmpfs and some network mounts refuse O_DIRECT outright. */
        if (flags & RAD_DIO_ALLOW_BUFFERED) {
            file_.open(path, oflags, &error);
            direct_ = false;
            if (file_.valid())
                RAD_WARN("directio: %s does not support O_DIRECT; opened buffered. Reads will go "
                         "through the page cache, which is a second copy of every byte and evicts "
                         "the weight pool's own pages.", path);
        } else {
            RAD_ERR("directio: cannot open %s with O_DIRECT: %s. The tier directory must be on a "
                    "filesystem that supports it.", path, error.c_str());
            return RAD_E_IO;
        }
    }
    if (!file_.valid()) {
        RAD_ERR("directio: cannot open %s: %s", path, error.c_str());
        return RAD_E_IO;
    }
    return RAD_OK;
}

void DirectFile::close() {
    file_.close();
    direct_ = false;
#ifdef _WIN32
    _aligned_free(bounce_);
#else
    std::free(bounce_);
#endif
    bounce_ = nullptr;
    bounce_bytes_ = 0;
}

int64_t DirectFile::size() const {
    return file_.size();
}

int DirectFile::bounce_ready() {
    if (bounce_) return RAD_OK;
    void* p = nullptr;
#ifdef _WIN32
    p = _aligned_malloc((size_t)kBounceBytes, (size_t)alignment());
    if (!p) return RAD_E_NOMEM;
#else
    if (posix_memalign(&p, (size_t)alignment(), (size_t)kBounceBytes) != 0 || !p)
        return RAD_E_NOMEM;
#endif
    bounce_ = (uint8_t*)p;
    bounce_bytes_ = kBounceBytes;
    return RAD_OK;
}

/* ------------------------------------------------------------------ read */

int DirectFile::read_at(void* dst, int64_t off, int64_t bytes) {
    if (!file_.valid()) return RAD_E_STATE;
    if (!dst || off < 0 || bytes < 0) return RAD_E_INVAL;
    if (bytes == 0) return RAD_OK;

    const int64_t A = alignment();
    const bool aligned = (off % A) == 0 && (bytes % A) == 0 &&
                         ((uintptr_t)dst % (uintptr_t)A) == 0;

    /* Fast path: one pread straight into the caller's pinned buffer. Every .rad extent lands here
     * (movement units and rad_dev_alloc pools are both RAD_ALIGN_UNIT-aligned). */
    if (aligned) return pread_exact(file_, dst, bytes, off);

    /* O_DIRECT rejects unaligned transfers with EINVAL, so read an aligned superset through the
     * bounce and copy out. This serves file tails and header/footer reads, never the mover; a
     * step-path read landing here indicates a layout bug. */
    RAD_TRY(bounce_ready());

    const int64_t lo = align_down(off, A);
    const int64_t hi = align_up(off + bytes, A);
    for (int64_t base = lo; base < hi; base += bounce_bytes_) {
        const int64_t span = std::min(bounce_bytes_, hi - base);
        const int64_t s = std::max(off, base);
        const int64_t e = std::min(off + bytes, base + span);
        if (e <= s) continue;

        const int64_t got = pread_some(file_, bounce_, span, base);
        if (got < 0) return (int)got;
        /* A short read is fine only if it still covers the requested slice. */
        if (got < e - base) return RAD_E_IO;
        std::memcpy((uint8_t*)dst + (s - off), bounce_ + (s - base), (size_t)(e - s));
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ write */

/* Aligned writes go straight through; anything else is a read-modify-write of whole blocks. */
int DirectFile::write_at(const void* src, int64_t off, int64_t bytes) {
    if (!file_.valid()) return RAD_E_STATE;
    if (!src || off < 0 || bytes < 0) return RAD_E_INVAL;
    if (bytes == 0) return RAD_OK;

    const int64_t A = alignment();
    const bool aligned = (off % A) == 0 && (bytes % A) == 0 &&
                         ((uintptr_t)src % (uintptr_t)A) == 0;
    if (aligned) return pwrite_exact(file_, src, bytes, off);

    RAD_TRY(bounce_ready());
    const int64_t old_size = size();
    if (old_size < 0) return RAD_E_IO;

    const int64_t lo = align_down(off, A);
    const int64_t hi = align_up(off + bytes, A);
    for (int64_t base = lo; base < hi; base += bounce_bytes_) {
        const int64_t span = std::min(bounce_bytes_, hi - base);
        /* Read-modify-write the whole chunk, including fully covered interior blocks. The extra
         * reads are deliberate: this path is for correctness at boundaries, not throughput. */
        const int64_t got = pread_some(file_, bounce_, span, base);
        if (got < 0) return (int)got;
        if (got < span) std::memset(bounce_ + got, 0, (size_t)(span - got));

        const int64_t s = std::max(off, base);
        const int64_t e = std::min(off + bytes, base + span);
        if (e > s)
            std::memcpy(bounce_ + (s - base), (const uint8_t*)src + (s - off), (size_t)(e - s));
        RAD_TRY(pwrite_exact(file_, bounce_, span, base));
    }

    /* The last chunk padded the file to a block boundary; truncate back to the real end. */
    const int64_t want = std::max(old_size, off + bytes);
    if (size() > want && !file_.resize(want)) return RAD_E_IO;
    return RAD_OK;
}

}  /* namespace rad */
