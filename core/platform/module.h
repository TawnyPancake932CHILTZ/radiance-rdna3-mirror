#pragma once
#include <string>

namespace rad::platform {
// All paths are UTF-8. Handles remain local to one plugin: no global symbol
// lookup that could resolve another plugin's identically named entry points.
void* module_open(const std::string& path, std::string* error);
void* module_symbol(void* handle, const char* name);
void module_close(void* handle);
#ifdef _WIN32
inline constexpr const char* module_suffix = ".dll";
#else
inline constexpr const char* module_suffix = ".so";
#endif
}
