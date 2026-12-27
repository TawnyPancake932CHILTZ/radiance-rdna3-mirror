#include "file.h"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace rad::platform {
bool File::open(const std::string& path, unsigned mode, std::string* error) {
    close();
    direct_unavailable_ = false;
    if (error) error->clear();
    if (!(mode & (Read|Write)) || (mode & ~(Read|Write|Create|Truncate|Direct)) ||
        ((mode & (Create|Truncate)) && !(mode & Write))) {
        if (error) *error = "invalid file access flags";
        return false;
    }
#ifdef _WIN32
    try {
        const auto p = std::filesystem::path(std::u8string(
            reinterpret_cast<const char8_t*>(path.data()), path.size()));
        DWORD access = ((mode & Read) ? GENERIC_READ : 0) | ((mode & Write) ? GENERIC_WRITE : 0);
        DWORD disposition = (mode & Truncate) ? ((mode & Create) ? CREATE_ALWAYS : TRUNCATE_EXISTING) :
                            ((mode & Create) ? OPEN_ALWAYS : OPEN_EXISTING);
        // OVERLAPPED makes every read/write offset independent of the file pointer.
        // Completion is waited locally before returning; other threads can still
        // issue another independent offset. Handles never inherit into children.
        HANDLE h = CreateFileW(p.c_str(), access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr, disposition, FILE_FLAG_OVERLAPPED | ((mode & Direct) ? FILE_FLAG_NO_BUFFERING : 0), nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            const DWORD code = GetLastError();
            direct_unavailable_ = (mode & Direct) &&
                (code == ERROR_INVALID_PARAMETER || code == ERROR_NOT_SUPPORTED || code == ERROR_INVALID_FUNCTION);
            if (error) *error = "CreateFileW error " + std::to_string(code);
            return false;
        }
        native_ = reinterpret_cast<intptr_t>(h);
    } catch (const std::exception& e) { if (error) *error = e.what(); return false; }
#else
    int flags = (mode & Write) ? ((mode & Read) ? O_RDWR : O_WRONLY) : O_RDONLY;
    if (mode & Create) flags |= O_CREAT;
    if (mode & Truncate) flags |= O_TRUNC;
    if (mode & Direct) flags |= O_DIRECT;
    native_ = ::open(path.c_str(), flags | O_CLOEXEC, 0600);
    if (native_ < 0) {
        const int code = errno;
        direct_unavailable_ = (mode & Direct) && (code == EINVAL || code == ENOTSUP || code == EOPNOTSUPP);
        if (error) *error = std::strerror(code);
        return false;
    }
#endif
    return true;
}
void File::close() {
    if (!valid()) return;
#ifdef _WIN32
    CloseHandle(reinterpret_cast<HANDLE>(native_));
#else
    ::close(static_cast<int>(native_));
#endif
    native_ = -1;
}
int64_t File::size() const {
    if (!valid()) return -1;
#ifdef _WIN32
    LARGE_INTEGER n{};
    return GetFileSizeEx(reinterpret_cast<HANDLE>(native_), &n) ? n.QuadPart : -1;
#else
    struct stat s{};
    return ::fstat(static_cast<int>(native_), &s) == 0 ? static_cast<int64_t>(s.st_size) : -1;
#endif
}
namespace {
int64_t io(intptr_t native, void* data, int64_t bytes, int64_t off, bool write) {
    if (native == -1 || bytes < 0 || off < 0 || off > INT64_MAX-bytes || (bytes && !data)) return -1;
    if (!bytes) return 0;
#ifdef _WIN32
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(off); ov.OffsetHigh = static_cast<DWORD>(static_cast<uint64_t>(off)>>32);
    ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ov.hEvent) return -1;
    DWORD got = 0;
    // One bounded transfer; short results are retried by the exact-I/O caller.
    DWORD n = static_cast<DWORD>(std::min<int64_t>(bytes, 1ll<<30));
    HANDLE h = reinterpret_cast<HANDLE>(native);
    BOOL ok = write ? WriteFile(h, data, n, &got, &ov) : ReadFile(h, data, n, &got, &ov);
    DWORD err = ok ? ERROR_SUCCESS : GetLastError();
    if (!ok && err == ERROR_IO_PENDING) {
        ok = GetOverlappedResult(h, &ov, &got, TRUE);
        err = ok ? ERROR_SUCCESS : GetLastError();
    }
    CloseHandle(ov.hEvent);
    if (!ok && !write && err == ERROR_HANDLE_EOF) return 0;
    return ok ? static_cast<int64_t>(got) : -1;
#else
    ssize_t got;
    do {
        auto n = static_cast<size_t>(std::min<int64_t>(bytes, 1ll<<30));
        got = write ? ::pwrite(static_cast<int>(native), data, n, off) :
                      ::pread(static_cast<int>(native), data, n, off);
    } while (got < 0 && errno == EINTR);
    return got;
#endif
}
}
int64_t File::read_at(void* p, int64_t n, int64_t off) const { return io(native_,p,n,off,false); }
int64_t File::write_at(const void* p, int64_t n, int64_t off) const { return io(native_,const_cast<void*>(p),n,off,true); }
bool File::resize(int64_t n) {
    if (!valid() || n < 0) return false;
#ifdef _WIN32
    LARGE_INTEGER off{}; off.QuadPart = n;
    return SetFilePointerEx(reinterpret_cast<HANDLE>(native_), off, nullptr, FILE_BEGIN) &&
           SetEndOfFile(reinterpret_cast<HANDLE>(native_));
#else
    return ::ftruncate(static_cast<int>(native_),n) == 0;
#endif
}
bool File::flush() {
    if (!valid()) return false;
#ifdef _WIN32
    return FlushFileBuffers(reinterpret_cast<HANDLE>(native_)) != 0;
#else
    return ::fsync(static_cast<int>(native_)) == 0;
#endif
}
bool FileView::open(const File& file, int64_t offset, int64_t bytes) {
    close();
    const int64_t total = file.size();
    if (offset < 0 || bytes <= 0 || offset > total || bytes > total-offset) return false;
#ifdef _WIN32
    SYSTEM_INFO s{}; GetSystemInfo(&s);
    const int64_t granule = s.dwAllocationGranularity;
#else
    const int64_t granule = ::sysconf(_SC_PAGESIZE);
    if (granule <= 0) return false;
#endif
    const int64_t aligned = offset/granule*granule;
    const int64_t length = bytes+(offset-aligned);
#ifdef _WIN32
    HANDLE mapping = CreateFileMappingW(reinterpret_cast<HANDLE>(file.native_handle()), nullptr, PAGE_READONLY,0,0,nullptr);
    if (!mapping) return false;
    void* p = MapViewOfFile(mapping, FILE_MAP_READ, static_cast<DWORD>(static_cast<uint64_t>(aligned)>>32),
                           static_cast<DWORD>(aligned), static_cast<SIZE_T>(length));
    CloseHandle(mapping);
    if (!p) return false;
#else
    void* p = ::mmap(nullptr,length,PROT_READ,MAP_PRIVATE,static_cast<int>(file.native_handle()),aligned);
    if (p == MAP_FAILED) return false;
#endif
    raw_ = p; mapped_ = length; bytes_ = bytes;
    data_ = static_cast<const uint8_t*>(raw_)+(offset-aligned);
    return true;
}
void FileView::close() {
    if (raw_) {
#ifdef _WIN32
        UnmapViewOfFile(raw_);
#else
        ::munmap(raw_,mapped_);
#endif
    }
    raw_ = nullptr; data_ = nullptr; bytes_ = mapped_ = 0;
}
}
