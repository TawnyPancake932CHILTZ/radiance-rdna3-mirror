#pragma once
#include <cstdint>
#include <string>

namespace rad::platform {
// OS file ownership and 64-bit positional I/O, separate from tensor/container
// validation. A short read is returned as such; callers decide whether EOF is legal.
class File {
public:
    enum : unsigned { Read=1, Write=2, Create=4, Truncate=8, Direct=16 };
    File() = default;
    ~File() { close(); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    bool open(const std::string& utf8_path, unsigned mode, std::string* error);
    void close();
    bool valid() const { return native_ != -1; }
    bool direct_unavailable() const { return direct_unavailable_; }
    int64_t size() const;
    int64_t read_at(void* dst, int64_t bytes, int64_t offset) const;
    int64_t write_at(const void* src, int64_t bytes, int64_t offset) const;
    // Call only with exclusive ownership: resizing while another thread reads
    // or maps the file is not an engine-supported operation.
    bool resize(int64_t bytes);
    bool flush();
    intptr_t native_handle() const { return native_; }
private:
    intptr_t native_ = -1;
    bool direct_unavailable_ = false;
};

class FileView {
public:
    FileView() = default;
    ~FileView() { close(); }
    FileView(const FileView&) = delete;
    FileView& operator=(const FileView&) = delete;
    bool open(const File& file, int64_t offset, int64_t bytes);
    void close();
    const uint8_t* data() const { return data_; }
    int64_t size() const { return bytes_; }
private:
    void* raw_ = nullptr;
    const uint8_t* data_ = nullptr;
    int64_t mapped_ = 0, bytes_ = 0;
};
}
