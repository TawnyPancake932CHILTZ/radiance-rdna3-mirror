#include "module.h"
#include <filesystem>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace rad::platform {
void* module_open(const std::string& path, std::string* error) {
    if (error) error->clear();
#ifdef _WIN32
    try {
        // DLL_LOAD_DIR is valid only for an absolute path. Do not search the
        // working directory for dependencies or alter process-wide DLL policy.
        const auto absolute = std::filesystem::absolute(std::filesystem::path(
            std::u8string(reinterpret_cast<const char8_t*>(path.data()), path.size())));
        auto h = LoadLibraryExW(absolute.c_str(), nullptr,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!h && error) *error = "LoadLibraryExW error " + std::to_string(GetLastError());
        return reinterpret_cast<void*>(h);
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return nullptr;
    }
#else
    dlerror();
    auto* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h && error) { const char* e = dlerror(); *error = e ? e : "dlopen failed"; }
    return h;
#endif
}
void* module_symbol(void* handle, const char* name) {
    if (!handle || !name) return nullptr;
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(handle), name));
#else
    dlerror();
    return dlsym(handle, name);
#endif
}
void module_close(void* handle) {
    if (!handle) return;
#ifdef _WIN32
    FreeLibrary(reinterpret_cast<HMODULE>(handle));
#else
    dlclose(handle);
#endif
}
}
