#pragma once
#ifdef _WIN32
#include <dxgi.h>
#include <cwchar>
// Inventory without HIP initialization during DLL loading. Do not restrict a
// kernel family by product name: build_target and embedded code objects describe
// the compiled architectures. An AMD adapter here is only an inventory check.
inline int r3d_windows_device_open() {
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**)&factory)))
        return RAD_E_UNSUPPORTED;
    bool found = false;
    IDXGIAdapter1* adapter = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) == S_OK; ++i) {
        DXGI_ADAPTER_DESC1 d{};
        if (SUCCEEDED(adapter->GetDesc1(&d)) && d.VendorId == 0x1002) found = true;
        adapter->Release();
    }
    factory->Release();
    return found ? RAD_OK : RAD_E_UNSUPPORTED;
}
#endif
