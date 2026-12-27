#pragma once
#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#endif
namespace rad::platform {
inline void set_thread_name(const char* name) {
#ifdef _WIN32
    wchar_t wide[64]{};
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, name, -1, wide, 64))
        (void)SetThreadDescription(GetCurrentThread(), wide);
#else
    (void)pthread_setname_np(pthread_self(), name);
#endif
}
}
