// Portable HIP submission backend. Linux AQL keeps its own implementation.
// Model kernels, KVMem policy and tensor layouts are unchanged. Optional tape
// and elastic-VA entries are absent until independently qualified on this path.
#include "device.h"
#include "cpu_span.h"
#include "hip_allocation_priority.h"
#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP && defined(RAD_USE_HIP_RUNTIME)
#include "aql.h" // existing, ordinary HIP blit kernel launchers
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <new>
#include <vector>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <map>
#include <algorithm>
#include <thread>
#ifdef _WIN32
#include <dxgi1_4.h>
#endif

namespace rad {
extern "C" int rad_diag_clock_stamp(void*,int,void*);
#include "hip_pass_span.h"
#include "hip_small_d2h.h"
struct OpClockProbe {
    static constexpr int capacity = 4096;
    unsigned long long* ticks = nullptr;
    int khz = 0, count = 0;
    bool active = false, used = false;
    struct Entry { unsigned op; std::string name, kernel; int64_t m, n, k; };
    std::vector<Entry> entries;
    ~OpClockProbe() { if(ticks) hipFree(ticks); }
};
static thread_local OpClockProbe op_clock;
// Diagnostic only: one main pass, completed host wall clocks, no marker kernels
// or extra device allocation. Synchronization changes overlap, so this is not
// uninstrumented serving throughput. Keep the failed marker method separate.
struct OpWallProbe {
    bool active=false, used=false;
    std::chrono::steady_clock::time_point start;
    struct Entry { unsigned op; std::string name, kernel; double us; };
    std::vector<Entry> entries;
};
static thread_local OpWallProbe op_wall;
static int hip_op_wall_pass(bool begin,int step,int64_t tokens,int draft,RadStream stream) {
    static const bool enabled=[] {const char* p=std::getenv("RADIANCE_HIP_OP_WALL");return p&&p[0]=='1';}();
    if(!enabled)return RAD_OK;
    auto& w=op_wall;
    if(begin){
        w.active=false;
        if(w.used||step!=20||tokens!=4||draft!=0)return RAD_OK;
        if(std::getenv("RADIANCE_HIP_OP_CLOCK"))return RAD_E_INVAL;
        if(hipStreamSynchronize(reinterpret_cast<hipStream_t>(stream))!=hipSuccess)return RAD_E_DEVICE;
        w.entries.reserve(4096);w.used=true;w.active=true;
    }else if(w.active){
        w.active=false;
        fprintf(stderr,"HIP_OP_WALL_BEGIN step=%d entries=%zu\n",step,w.entries.size());
        for(const auto& e:w.entries)fprintf(stderr,"HIP_OP_WALL op=%u name=%s kernel=%s completed_us=%.3f\n",e.op,e.name.c_str(),e.kernel.c_str(),e.us);
        fprintf(stderr,"HIP_OP_WALL_END step=%d\n",step);
    }
    return RAD_OK;
}
int hip_op_clock_issue(bool begin,unsigned op,const char* name,const char* kernel,
                       const RadArgs* args,RadStream stream) {
    if(op_wall.active){
        auto& w=op_wall;
        if(begin){
            if(w.entries.size()>=4096)return RAD_E_FULL;
            if(hipStreamSynchronize(reinterpret_cast<hipStream_t>(stream))!=hipSuccess)return RAD_E_DEVICE;
            w.entries.push_back({op,name?name:"?",kernel?kernel:"?",0});
            w.start=std::chrono::steady_clock::now();
        }else{
            if(w.entries.empty())return RAD_E_STATE;
            if(hipStreamSynchronize(reinterpret_cast<hipStream_t>(stream))!=hipSuccess)return RAD_E_DEVICE;
            w.entries.back().us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-w.start).count();
        }
        return RAD_OK;
    }
    auto& c=op_clock;
    if(!c.active)return RAD_OK;
    if(begin) {
        if(c.count>=OpClockProbe::capacity)return RAD_E_FULL;
        int64_t m=0,n=0,k=0;
        if(args&&args->n_t>0&&args->t[0].rank==2){m=args->t[0].shape[0];k=args->t[0].shape[1];}
        if(args&&args->n_t>4&&args->t[4].rank==2)n=args->t[4].shape[1];
        c.entries.push_back({op,name?name:"?",kernel?kernel:"?",m,n,k});
    }
    const int rc=rad_diag_clock_stamp(c.ticks,2+c.count*2+(begin?0:1),stream);
    if(!begin)++c.count;
    return rc;
}
static int hip_op_clock_pass(bool begin,int step,int64_t tokens,int draft,RadStream stream) {
    static const bool enabled=[] {const char* p=std::getenv("RADIANCE_HIP_OP_CLOCK");return p&&p[0]=='1';}();
    if(!enabled)return RAD_OK;
    auto& c=op_clock;
    if(begin) {
        c.active=false;
        if(c.used||step!=20||tokens!=4||draft!=0)return RAD_OK;
        if(hipDeviceGetAttribute(&c.khz,hipDeviceAttributeWallClockRate,0)!=hipSuccess||c.khz<=0)return RAD_E_DEVICE;
        if(hipMalloc(&c.ticks,(2+2*OpClockProbe::capacity)*sizeof(unsigned long long))!=hipSuccess)return RAD_E_NOMEM;
        c.entries.reserve(OpClockProbe::capacity);c.count=0;c.used=true;c.active=true;
        if(rad_diag_clock_stamp(c.ticks,0,stream)<0||rad_diag_clock_stamp(c.ticks,1,stream)<0)return RAD_E_DEVICE;
        return RAD_OK;
    }
    if(!c.active)return RAD_OK;
    c.active=false;
    if(hipStreamSynchronize(reinterpret_cast<hipStream_t>(stream))!=hipSuccess)return RAD_E_DEVICE;
    std::vector<unsigned long long> t(2+c.count*2);
    if(hipMemcpy(t.data(),c.ticks,t.size()*sizeof(t[0]),hipMemcpyDeviceToHost)!=hipSuccess)return RAD_E_DEVICE;
    if(t[1]<t[0])return RAD_E_STATE;
    std::fprintf(stderr,"HIP_OP_CLOCK_BEGIN step=%d entries=%d khz=%d blank_us=%.3f\n",step,c.count,c.khz,double(t[1]-t[0])*1000/c.khz);
    for(int i=0;i<c.count;i++) {
        if(t[3+i*2]<t[2+i*2])return RAD_E_STATE;
        auto& e=c.entries[i];
        std::fprintf(stderr,"HIP_OP_CLOCK op=%u name=%s kernel=%s m=%lld n=%lld k=%lld steady_us=%.3f\n",e.op,e.name.c_str(),e.kernel.c_str(),(long long)e.m,(long long)e.n,(long long)e.k,double(t[3+i*2]-t[2+i*2])*1000/c.khz);
    }
    std::fprintf(stderr,"HIP_OP_CLOCK_END step=%d\n",step);
    return RAD_OK;
}
// Bounded, opt-in pass timing. Two events per forward pass, no extra wait,
// no per-op events, no changed ordering. GPU spans include any supply gaps;
// they are NOT the sum of kernel execution times. Sample decode-sized passes.
int hip_pass_timing(bool begin, int step, int64_t tokens, int draft, RadStream stream) {
    const int span_rc=hip_pass_span(begin,step,tokens,draft,stream);
    if(span_rc<0)return span_rc;
    const int wall_rc=hip_op_wall_pass(begin,step,tokens,draft,stream);
    if(wall_rc<0)return wall_rc;
    const int clock_rc=hip_op_clock_pass(begin,step,tokens,draft,stream);
    if(clock_rc<0)return clock_rc;
    static const bool wall=[] {const char* p=std::getenv("RADIANCE_HIP_PASS_WALL");return p&&p[0]=='1';}();
    if(wall&&tokens>=1&&tokens<=4){
        // Diagnostic ONLY: synchronized wall clock bypasses unreliable PAL event
        // timestamps. This deliberately removes overlap, not a serving change.
        static thread_local std::chrono::steady_clock::time_point start;
        static thread_local double drain_us=0;
        auto s=reinterpret_cast<hipStream_t>(stream);
        if(begin){auto t=std::chrono::steady_clock::now();if(hipStreamSynchronize(s)!=hipSuccess)return RAD_E_DEVICE;start=std::chrono::steady_clock::now();drain_us=std::chrono::duration<double,std::micro>(start-t).count();}
        else {if(hipStreamSynchronize(s)!=hipSuccess)return RAD_E_DEVICE;double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            std::fprintf(stderr,"HIP_PASS_WALL step=%d tokens=%lld draft=%d forward_ms=%.6f preceding_drain_us=%.3f\n",step,(long long)tokens,draft,ms,drain_us);}
        return RAD_OK;
    }
    static const bool enabled=[] {const char* p=std::getenv("RADIANCE_HIP_PASS_TIMING");return p&&p[0]=='1';}();
    if(!enabled||tokens<1||tokens>4)return RAD_OK;
    struct Slot {hipEvent_t a=nullptr,b=nullptr;bool pending=false;int step=0,draft=0;int64_t tokens=0;double cpu_us=0;std::chrono::steady_clock::time_point start;};
    struct Ring {Slot slots[32];int next=0,active=-1;bool initialized=false;
        ~Ring(){for(auto& s:slots){if(s.a)hipEventDestroy(s.a);if(s.b)hipEventDestroy(s.b);}}};
    static thread_local Ring ring;
    auto s=reinterpret_cast<hipStream_t>(stream);
    if(begin){
        if(!ring.initialized){for(auto& q:ring.slots)if(hipEventCreate(&q.a)!=hipSuccess||hipEventCreate(&q.b)!=hipSuccess)return RAD_E_DEVICE;ring.initialized=true;}
        for(auto& q:ring.slots)if(q.pending){
            auto rc=hipEventQuery(q.b);if(rc==hipErrorNotReady)continue;if(rc!=hipSuccess)return RAD_E_DEVICE;
            float ms=0;if(hipEventElapsedTime(&ms,q.a,q.b)!=hipSuccess)return RAD_E_DEVICE;
            std::fprintf(stderr,"HIP_PASS_TIMING step=%d tokens=%lld draft=%d gpu_ms=%.6f submit_us=%.3f\n",q.step,(long long)q.tokens,q.draft,(double)ms,q.cpu_us);q.pending=false;
        }
        auto& q=ring.slots[ring.next];ring.active=-1;
        if(q.pending){std::fprintf(stderr,"HIP_PASS_TIMING skipped_full_ring\n");return RAD_OK;}
        q.step=step;q.tokens=tokens;q.draft=draft;
        if(hipEventRecord(q.a,s)!=hipSuccess)return RAD_E_DEVICE;
        q.start=std::chrono::steady_clock::now();ring.active=ring.next;ring.next=(ring.next+1)%32;
    }else if(ring.active>=0){
        auto& q=ring.slots[ring.active];q.cpu_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-q.start).count();
        if(hipEventRecord(q.b,s)!=hipSuccess)return RAD_E_DEVICE;
        q.pending=true;ring.active=-1;
    }
    return RAD_OK;
}
// Opt-in model-resident GEMM microtest. Deliberately synchronizes/repeats a pure
// matrix op, so this run is NOT a throughput baseline. No new device allocation.
int hip_gemm_wall_probe(unsigned op,const char* kernel,RadLaunchFn launch,const RadArgs* a,RadStream stream) {
    static const bool on=[] {const char*v=std::getenv("RADIANCE_HIP_GEMM_WALL");return v&&v[0]=='1';}();
    if(!on||!kernel||std::strncmp(kernel,"gemm_mxfp4a8",12)!=0||!a||a->n_t<5)return RAD_OK;
    const auto& x=a->t[0];const auto& y=a->t[4];
    if(x.rank!=2||y.rank!=2||y.dtype!=RAD_BF16||x.shape[0]<1||x.shape[0]>4)return RAD_OK;
    if(y.data==x.data||y.data==a->t[1].data||y.data==a->t[2].data||y.data==a->t[3].data)return RAD_E_STATE;
    char key[160];std::snprintf(key,sizeof(key),"%s M=%lld N=%lld K=%lld",kernel,(long long)x.shape[0],(long long)y.shape[1],(long long)x.shape[1]);
    static thread_local std::map<std::string,bool> seen;
    if(seen[key])return RAD_OK;seen[key]=true;
    const size_t bytes=(size_t)y.shape[0]*(size_t)y.shape[1]*2;
    if(bytes>8ull*1024*1024)return RAD_E_INVAL;
    std::vector<unsigned char> before(bytes),after(bytes);
    auto s=reinterpret_cast<hipStream_t>(stream);
    if(hipStreamSynchronize(s)!=hipSuccess||hipMemcpy(before.data(),y.data,bytes,hipMemcpyDeviceToHost)!=hipSuccess)return RAD_E_DEVICE;
    for(int batch=0;batch<3;batch++){
        auto begin=std::chrono::steady_clock::now();
        for(int i=0;i<16;i++){int rc=launch(a,stream);if(rc<0)return rc;}
        if(hipStreamSynchronize(s)!=hipSuccess)return RAD_E_DEVICE;
        double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count()/16;
        if(hipMemcpy(after.data(),y.data,bytes,hipMemcpyDeviceToHost)!=hipSuccess)return RAD_E_DEVICE;
        bool same=before==after;
        std::fprintf(stderr,"GEMM_WALL op=%u %s repeat=%d wall_us=%.3f output_equal=%d\n",op,key,batch,us,int(same));std::fflush(stderr);
        if(!same)return RAD_E_STATE;
    }
    return RAD_OK;
}
// Read-only per-process WDDM telemetry. A separate helper's CurrentUsage is not ours.
static void trace_residency_budget(const char* phase) {
#ifdef _WIN32
    if (!std::getenv("RADIANCE_HIP_DXGI_TRACE")) return;
    static HMODULE dll=LoadLibraryW(L"dxgi.dll");
    using Create=HRESULT(WINAPI*)(REFIID,void**);
    auto create=dll?reinterpret_cast<Create>(GetProcAddress(dll,"CreateDXGIFactory1")):nullptr;
    IDXGIFactory1* factory=nullptr;
    if(!create||FAILED(create(__uuidof(IDXGIFactory1),(void**)&factory)))return;
    for(UINT i=0;;++i){
        IDXGIAdapter1* adapter=nullptr;
        if(factory->EnumAdapters1(i,&adapter)==DXGI_ERROR_NOT_FOUND)break;
        if(!adapter)break;
        DXGI_ADAPTER_DESC1 desc{};adapter->GetDesc1(&desc);
        IDXGIAdapter3* query=nullptr;
        if(desc.VendorId==0x1002&&SUCCEEDED(adapter->QueryInterface(__uuidof(IDXGIAdapter3),(void**)&query))){
            for(int segment=0;segment<2;++segment){
                DXGI_QUERY_VIDEO_MEMORY_INFO info{};
                HRESULT hr=query->QueryVideoMemoryInfo(0,static_cast<DXGI_MEMORY_SEGMENT_GROUP>(segment),&info);
                fprintf(stderr,"DXGI_PROCESS phase=%s luid=%08x:%08x segment=%d hr=%08x budget=%llu usage=%llu reservation=%llu\n",phase,unsigned(desc.AdapterLuid.HighPart),unsigned(desc.AdapterLuid.LowPart),segment,unsigned(hr),(unsigned long long)info.Budget,(unsigned long long)info.CurrentUsage,(unsigned long long)info.CurrentReservation);
            }query->Release();
        }adapter->Release();
    }factory->Release();fflush(stderr);
#endif
}
// Opt-in diagnostic only: replay one read-only attention op against an exact
// temporary copy of its KV layer. Not a production placement policy.
namespace {
std::mutex allocation_probe_mutex;
std::map<void*,size_t> allocation_probe_ranges;
void record_probe_allocation(void* p,size_t bytes) {
    if(!p||bytes<64ull*1024*1024||!std::getenv("RADIANCE_HIP_ALLOCATION_SCAN"))return;
    std::lock_guard<std::mutex> lock(allocation_probe_mutex);
    allocation_probe_ranges[p]=bytes;
}
int scan_probe_allocations(RadStream stream) {
    if(!std::getenv("RADIANCE_HIP_ALLOCATION_SCAN"))return RAD_OK;
    auto s=reinterpret_cast<hipStream_t>(stream);
    if(hipStreamSynchronize(s)!=hipSuccess)return RAD_E_DEVICE;
    std::vector<std::pair<void*,size_t>> ranges;
    {std::lock_guard<std::mutex> lock(allocation_probe_mutex);
     for(auto r:allocation_probe_ranges)ranges.push_back(r);}
    constexpr size_t sample=8ull*1024*1024;
    size_t available=0,total=0;
    if(hipMemGetInfo(&available,&total)!=hipSuccess||available<sample+128ull*1024*1024)return RAD_E_NOMEM;
    void* scratch=nullptr;
    if(hipMalloc(&scratch,sample)!=hipSuccess)return RAD_E_NOMEM;
    int status=RAD_OK;
    // Completed wall time, not PAL event timestamps. Read-only samples; this
    // intentionally perturbs residency and must never be a throughput baseline.
    for(auto r:ranges) {
        const size_t stride=r.second>3ull*1024*1024*1024?256ull*1024*1024:32ull*1024*1024;
        // Always include the physical tail: a smaller mapping can leave less
        // than one sampling stride on the slow path.
        for(size_t off=0;;off=(std::min)(off+stride,r.second-sample)) {
            auto begin=std::chrono::steady_clock::now();
            for(int repeat=0;repeat<2;repeat++) {
                if(hipMemcpyAsync(scratch,static_cast<char*>(r.first)+off,sample,hipMemcpyDeviceToDevice,s)!=hipSuccess){status=RAD_E_DEVICE;break;}
            }
            if(hipStreamSynchronize(s)!=hipSuccess)status=RAD_E_DEVICE;
            double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count()/2;
            fprintf(stderr,"ALLOCATION_SCAN base=%p bytes=%zu offset=%zu sample=%zu wall_us=%.3f\n",r.first,r.second,off,sample,us);
            if(status<0||off==r.second-sample)break;
        }
        if(status<0)break;
    }
    fflush(stderr);
    if(hipFree(scratch)!=hipSuccess)status=RAD_E_DEVICE;
    return status;
}
}
int hip_attention_copy_probe(unsigned op, RadLaunchFn launch, const RadArgs* a, RadStream stream) {
    static thread_local bool budget_seen=false;
    if(!budget_seen){trace_residency_budget("first-attention");budget_seen=true;int rc=scan_probe_allocations(stream);if(rc<0)return rc;}
    static const bool enabled=std::getenv("RADIANCE_HIP_ATTN_COPY_PROBE")!=nullptr;
    static thread_local unsigned selected=0;
    static thread_local bool short_done=false,long_done=false;
    if(!enabled||!a||a->n_t<8||a->t[0].shape[0]>4||a->t[1].dtype!=RAD_F8E4M3)return RAD_OK;
    if(!selected)selected=op;
    if(op!=selected||long_done)return RAD_OK;
    auto s=reinterpret_cast<hipStream_t>(stream);
    int ctx=0;
    if(hipMemcpyAsync(&ctx,a->t[3].data,4,hipMemcpyDeviceToHost,s)!=hipSuccess||hipStreamSynchronize(s)!=hipSuccess)return RAD_E_DEVICE;
    if((ctx<8000&&short_done)||ctx<1)return RAD_OK;
    const auto& kv=a->t[1];size_t bytes=1;
    for(unsigned i=0;i<kv.rank;i++)bytes+=size_t(kv.shape[i]-1)*size_t(kv.stride[i]);
    size_t free=0,total=0;
    if(bytes>128ull*1024*1024||hipMemGetInfo(&free,&total)!=hipSuccess||free<bytes+128ull*1024*1024)return RAD_E_NOMEM;
    size_t outbytes=2;for(unsigned i=0;i<a->t[7].rank;i++)outbytes*=size_t(a->t[7].shape[i]);
    std::vector<unsigned char> expected(outbytes),actual(outbytes);
    if(hipMemcpy(expected.data(),a->t[7].data,outbytes,hipMemcpyDeviceToHost)!=hipSuccess)return RAD_E_DEVICE;
    void* copy=nullptr;hipEvent_t begin=nullptr,end=nullptr;
    int status=RAD_OK;
    auto run=[&]()->int {
        if(hipMalloc(&copy,bytes)!=hipSuccess||hipEventCreate(&begin)!=hipSuccess||hipEventCreate(&end)!=hipSuccess)return RAD_E_DEVICE;
        hipEventRecord(begin,s);
        if(hipMemcpyAsync(copy,kv.data,bytes,hipMemcpyDeviceToDevice,s)!=hipSuccess)return RAD_E_DEVICE;
        hipEventRecord(end,s);if(hipEventSynchronize(end)!=hipSuccess)return RAD_E_DEVICE;
        float copy_ms=0;hipEventElapsedTime(&copy_ms,begin,end);
        std::vector<RadTensor> ts(a->t,a->t+a->n_t);RadArgs args=*a;args.t=ts.data();
        for(int pass=0;pass<4;pass++) {
            int path=(pass==0||pass==3)?1:0;
            ts[1].data=path?copy:kv.data;
            auto wall_start=std::chrono::steady_clock::now();
            hipEventRecord(begin,s);
            for(int i=0;i<3;i++){int rc=launch(&args,stream);if(rc<0)return rc;}
            hipEventRecord(end,s);if(hipEventSynchronize(end)!=hipSuccess)return RAD_E_DEVICE;
            double wall_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-wall_start).count()/3;
            float ms=0;hipEventElapsedTime(&ms,begin,end);
            if(hipMemcpy(actual.data(),a->t[7].data,outbytes,hipMemcpyDeviceToHost)!=hipSuccess)return RAD_E_DEVICE;
            const bool same=actual==expected;
            fprintf(stderr,"ATTN_COPY_PROBE op=%u ctx=%d q=%lld bytes=%zu copy_ms=%.3f pass=%d path=%s us=%.3f wall_us=%.3f output_equal=%d\n",op,ctx,(long long)a->t[0].shape[0],bytes,copy_ms,pass,path?"copy":"original",ms*1000/3,wall_us,int(same));fflush(stderr);
            if(!same)return RAD_E_STATE;
        }
        return RAD_OK;
    };
    status=run();
    hipStreamSynchronize(s);
    if(begin)hipEventDestroy(begin);if(end)hipEventDestroy(end);if(copy)hipFree(copy);
    if(ctx>=8000)long_done=true;else short_done=true;
    return status;
}
namespace {
const DeviceBackend* base = nullptr;
DeviceBackend runtime{};
std::once_flag once;

// Opt-in CPU wall-time attribution. These durations include waiting for queued
// GPU work; they must NOT be reported as pure driver overhead or kernel time.
// No extra GPU events, synchronization, altered fence scope or launch ordering.
enum HostOp { HS_SYNC, HE_RECORD, HE_WAIT, HE_QUERY, HE_SYNC, HC_COPY,
              HC_COPY2D, HC_FILL, HC_RANGES, HOST_OPS };
struct HostCallTrace {
    using Clock = std::chrono::steady_clock;
    HostOp op;
    bool enabled;
    Clock::time_point start;
    explicit HostCallTrace(HostOp value) : op(value) {
        static const bool on = [] { const char* v=std::getenv("RADIANCE_HIP_HOST_TRACE");
                                  return v && v[0]=='1'; }();
        enabled=on;
        if(enabled) start=Clock::now();
    }
    ~HostCallTrace() {
        if(!enabled) return;
        auto end=Clock::now();
        struct Stats { uint64_t n[HOST_OPS]{}; double us[HOST_OPS]{}, peak[HOST_OPS]{};
                       Clock::time_point since=Clock::now(); };
        static thread_local Stats st;
        double us=std::chrono::duration<double,std::micro>(end-start).count();
        ++st.n[op];st.us[op]+=us;st.peak[op]=(std::max)(st.peak[op],us);
        if(std::chrono::duration<double>(end-st.since).count()<1.0) return;
        static const char* names[]={"stream_sync","event_record","event_wait",
            "event_query","event_sync","copy","copy2d","fill","ranges"};
        const auto thread=std::hash<std::thread::id>{}(std::this_thread::get_id());
        for(int i=0;i<HOST_OPS;i++) if(st.n[i])
            std::fprintf(stderr,"HIP_HOST_TRACE thread=%zu op=%s calls=%llu total_us=%.3f max_us=%.3f\n",
                thread,names[i],(unsigned long long)st.n[i],st.us[i],st.peak[i]);
        std::fflush(stderr);
        st=Stats{};
    }
};

int result(hipError_t e, const char* op) {
    if (e == hipSuccess) return RAD_OK;
    device_set_error("%s: %s", op, hipGetErrorString(e));
    if (e == hipErrorOutOfMemory) return RAD_E_NOMEM;
    if (e == hipErrorNotSupported) return RAD_E_UNSUPPORTED;
    if (e == hipErrorInvalidValue || e == hipErrorInvalidHandle) return RAD_E_INVAL;
    return RAD_E_DEVICE;
}
static thread_local int64_t priority_allocation_bytes=0;
static thread_local std::vector<HipPriorityRange> priority_allocation_ranges;
struct FixedVaAllocation { size_t bytes; std::vector<hipMemGenericAllocationHandle_t> handles; };
std::mutex fixed_va_mutex;
std::map<void*,FixedVaAllocation> fixed_va_allocations;
void* alloc_fixed_va(size_t bytes) {
    int dev=0; if(result(hipGetDevice(&dev),"fixed-va device")<0)return nullptr;
    hipMemAllocationProp prop{};prop.type=hipMemAllocationTypePinned;
    prop.location.type=hipMemLocationTypeDevice;prop.location.id=dev;
    size_t granule=0;
    if(result(hipMemGetAllocationGranularity(&granule,&prop,hipMemAllocationGranularityMinimum),"fixed-va granule")<0||!granule)return nullptr;
    const char* mode=std::getenv("RADIANCE_HIP_FIXED_VA");
    const bool segmented=mode&&mode[0]=='2';
    size_t chunk_mib=64;
    if(segmented)if(const char* value=std::getenv("RADIANCE_HIP_KV_CHUNK_MIB")) {
        char* end=nullptr;const auto requested=std::strtoull(value,&end,10);
        if(!end||*end||requested<1||requested>64||(requested&(requested-1))) {
            device_set_error("KV physical chunk must be a power of two from1 to64MiB");return nullptr;
        }
        chunk_mib=static_cast<size_t>(requested);
    }
    size_t rounded=((bytes+granule-1)/granule)*granule;
    size_t chunk=segmented?((chunk_mib*1024*1024+granule-1)/granule)*granule:rounded;
    // Equal-sized mappings satisfy HIP's sub-buffer check and PAL's single-object
    // size check. Explicitly report padding; never expose it as extra KV capacity.
    if(segmented)rounded=((rounded+chunk-1)/chunk)*chunk;
    void* address=nullptr;
    if(result(hipMemAddressReserve(&address,rounded,0,nullptr,0),"fixed-va reserve")<0)return nullptr;
    FixedVaAllocation allocation{rounded,{}};size_t mapped=0;bool access_ok=true;
    hipMemAccessDesc access{};access.location=prop.location;access.flags=hipMemAccessFlagsProtReadWrite;
    if(priority_allocation_bytes) {
        if(!segmented || bytes!=static_cast<size_t>(priority_allocation_bytes)) {
            (void)hipMemAddressFree(address,rounded);
            device_set_error("KV priority requires matching complete segmented allocation");return nullptr;
        }
        const size_t count=rounded/chunk;
        std::vector<size_t> order(count);std::vector<int> priority(count,0);
        for(size_t i=0;i<count;++i) {
            order[i]=i;
            for(const auto& range:priority_allocation_ranges)
                if(i*chunk<static_cast<size_t>(range.offset+range.bytes) &&
                   (i+1)*chunk>static_cast<size_t>(range.offset))
                    priority[i]=(std::max)(priority[i],range.priority);
        }
        std::stable_sort(order.begin(),order.end(),[&](size_t a,size_t b){return priority[a]>priority[b];});
        allocation.handles.resize(count);
        bool created=true;
        for(size_t index:order) {
            if(result(hipMemCreate(&allocation.handles[index],chunk,&prop,0),"priority physical create")<0) {
                created=false;break;
            }
        }
        if(created)for(size_t i=0;i<count;++i) {
            if(result(hipMemMap(static_cast<char*>(address)+i*chunk,chunk,0,allocation.handles[i],0),"priority sequential map")<0)break;
            mapped+=chunk;
            if(result(hipMemSetAccess(static_cast<char*>(address)+i*chunk,chunk,&access,1),"priority segment access")<0){access_ok=false;break;}
        }
        const size_t hot=std::count_if(priority.begin(),priority.end(),[](int p){return p>0;});
        fprintf(stderr,"HIP_KV_PRIORITY hot_bytes=%zu cold_bytes=%zu complete_bytes=%zu\n",hot*chunk,(count-hot)*chunk,rounded);fflush(stderr);
        if(!created)access_ok=false;
    } else
    while(mapped<rounded){
        size_t count=(std::min)(chunk,rounded-mapped);hipMemGenericAllocationHandle_t handle{};
        if(result(hipMemCreate(&handle,count,&prop,0),"fixed-va create")<0)break;
        if(result(hipMemMap(static_cast<char*>(address)+mapped,count,0,handle,0),"fixed-va map")<0){(void)hipMemRelease(handle);break;}
        allocation.handles.push_back(handle);mapped+=count;
        if(segmented&&result(hipMemSetAccess(static_cast<char*>(address)+mapped-count,count,&access,1),"fixed-va equal segment access")<0){access_ok=false;break;}
    }
    // SetAccess validates a complete set of mapped sub-buffers in HIP 7.2.
    // Apply it once to the whole reservation, not to partial/tail mappings.
    bool good=access_ok&&mapped==rounded&&(segmented||result(hipMemSetAccess(address,rounded,&access,1),"fixed-va whole access")==RAD_OK);
    if(!good){
        if(mapped)(void)hipMemUnmap(address,mapped);
        for(auto h:allocation.handles)if(h)(void)hipMemRelease(h);
        (void)hipMemAddressFree(address,rounded);return nullptr;
    }
    fprintf(stderr,"HIP_FIXED_VA bytes=%zu rounded=%zu padding=%zu chunks=%zu segmented=%d chunk_bytes=%zu\n",bytes,rounded,rounded-bytes,allocation.handles.size(),int(segmented),chunk);fflush(stderr);
    std::lock_guard<std::mutex> lock(fixed_va_mutex);
    fixed_va_allocations.emplace(address,std::move(allocation));return address;
}
bool free_fixed_va(void* p) {
    std::lock_guard<std::mutex> lock(fixed_va_mutex);auto it=fixed_va_allocations.find(p);
    if(it==fixed_va_allocations.end())return false;
    if(result(hipDeviceSynchronize(),"fixed-va free sync")<0)return true;
    if(result(hipMemUnmap(p,it->second.bytes),"fixed-va whole unmap")<0)return true;
    for(auto h:it->second.handles)if(result(hipMemRelease(h),"fixed-va release")<0)return true;
    if(result(hipMemAddressFree(p,it->second.bytes),"fixed-va address free")<0)return true;
    fixed_va_allocations.erase(it);return true;
}
// Diagnostic alternative to manual virtual mappings: HIP owns the complete
// allocation and backing. Synchronous allocation/free at the adapter boundary
// preserves the existing contract for all compute and transfer streams.
struct NativePoolAllocation { hipMemPool_t pool{}; hipStream_t stream{}; size_t live=0; };
static std::mutex native_pool_mutex;
static std::map<int,NativePoolAllocation> native_pools;
static std::map<void*,int> native_pool_pointers;
static void* alloc_native_pool(size_t bytes) {
    std::lock_guard<std::mutex> lock(native_pool_mutex);
    int device=0, supported=0;
    if(result(hipGetDevice(&device),"native-pool device")<0 ||
       result(hipDeviceGetAttribute(&supported,hipDeviceAttributeMemoryPoolsSupported,device),"native-pool support")<0) return nullptr;
    if(!supported) {device_set_error("native stream-ordered memory pools unsupported");return nullptr;}
    auto& entry=native_pools[device];
    if(!entry.pool) {
        hipMemPoolProps props{};props.allocType=hipMemAllocationTypePinned;
        props.location.type=hipMemLocationTypeDevice;props.location.id=device;
        if(result(hipMemPoolCreate(&entry.pool,&props),"native-pool create")<0)return nullptr;
        if(result(hipStreamCreateWithFlags(&entry.stream,hipStreamNonBlocking),"native-pool stream")<0) {
            hipMemPoolDestroy(entry.pool);native_pools.erase(device);return nullptr;
        }
    }
    void* p=nullptr;
    if(result(hipMallocFromPoolAsync(&p,bytes,entry.pool,entry.stream),"native-pool alloc")<0)return nullptr;
    if(result(hipStreamSynchronize(entry.stream),"native-pool alloc complete")<0)return nullptr;
    native_pool_pointers.emplace(p,device);++entry.live;
    fprintf(stderr,"HIP_NATIVE_POOL bytes=%zu device=%d live=%zu\n",bytes,device,entry.live);fflush(stderr);
    return p;
}
static bool free_native_pool(void* p) {
    std::lock_guard<std::mutex> lock(native_pool_mutex);
    auto found=native_pool_pointers.find(p);
    if(found==native_pool_pointers.end())return false;
    int previous=0;
    if(result(hipGetDevice(&previous),"native-pool free device")<0)return true;
    const int device=found->second;
    if(result(hipSetDevice(device),"native-pool free select")<0)return true;
    auto& entry=native_pools.at(device);
    // Match hipFree's synchronization; never recycle a buffer still in use.
    int rc=result(hipDeviceSynchronize(),"native-pool free wait");
    if(rc==RAD_OK)rc=result(hipFreeAsync(p,entry.stream),"native-pool free");
    if(rc==RAD_OK)rc=result(hipStreamSynchronize(entry.stream),"native-pool free complete");
    if(rc==RAD_OK) {
        native_pool_pointers.erase(found);
        if(--entry.live==0) {
            result(hipMemPoolDestroy(entry.pool),"native-pool destroy");
            result(hipStreamDestroy(entry.stream),"native-pool stream destroy");
            native_pools.erase(device);
        }
    }
    if(previous!=device)result(hipSetDevice(previous),"native-pool restore device");
    return true;
}
void* alloc_impl(int64_t bytes, int kind) {
    if (bytes <= 0) return nullptr;
    const char* native_pool=std::getenv("RADIANCE_HIP_NATIVE_POOL");
    if(kind==RAD_MEM_DEVICE && bytes>=64ll*1024*1024 && native_pool && std::strcmp(native_pool,"1")==0) {
        void* p=alloc_native_pool(static_cast<size_t>(bytes));
        record_probe_allocation(p,static_cast<size_t>(bytes));return p;
    }
    const char* fixed=std::getenv("RADIANCE_HIP_FIXED_VA");
    // Opt-in allocation experiment: segment large workspace allocations too.
    // Segmenting KV alone can leave the later activation arena on a slow heap.
    // This size-based switch is diagnostic, not a production allocation-role API.
    // Keep weights (>3GiB), host buffers, sizes and all logical offsets unchanged.
    const char* workspace=std::getenv("RADIANCE_HIP_SEGMENT_WORKSPACE");
    const bool segment_workspace=workspace&&std::strcmp(workspace,"1")==0;
    const char* all_large=std::getenv("RADIANCE_HIP_SEGMENT_ALL_LARGE");
    const bool segment_all=all_large&&std::strcmp(all_large,"1")==0;
    const int64_t fixed_min=(segment_workspace||segment_all)?64ll*1024*1024:1024ll*1024*1024;
    if((segment_workspace||segment_all)&&(!fixed||std::strcmp(fixed,"2")!=0)) {
        device_set_error("segmented workspace/weights requires RADIANCE_HIP_FIXED_VA=2");
        return nullptr;
    }
    if(kind==RAD_MEM_DEVICE&&bytes>=fixed_min&&(segment_all||bytes<=3ll*1024*1024*1024)&&fixed&&(fixed[0]=='1'||fixed[0]=='2')) {
        void* p=alloc_fixed_va(static_cast<size_t>(bytes));
        record_probe_allocation(p,static_cast<size_t>(bytes));return p;
    }
    if (kind != RAD_MEM_HOST_PINNED && kind != RAD_MEM_HOST_MAPPED) {
        void* allocated=base->alloc(bytes, kind);
        if(kind==RAD_MEM_DEVICE)record_probe_allocation(allocated,static_cast<size_t>(bytes));
        if(kind==RAD_MEM_DEVICE&&bytes>64*1024*1024)trace_residency_budget("device-allocation");
        return allocated;
    }
    void* p = nullptr;
    // Both classes must be GPU accessible; the pinned class is used by ranged
    // copies as well as DMA. hipHostMalloc owns both the pinning and lifetime.
    if (result(hipHostMalloc(&p, static_cast<size_t>(bytes),
                            hipHostMallocPortable | hipHostMallocMapped), "hipHostMalloc") < 0)
        return nullptr;
    return p;
}
void free_mem(void* p, int kind) {
    if (!p) return;
    small_d2h_forget(p);
    if(kind==RAD_MEM_DEVICE&&std::getenv("RADIANCE_HIP_ALLOCATION_SCAN")){
        std::lock_guard<std::mutex> lock(allocation_probe_mutex);allocation_probe_ranges.erase(p);
    }
    if(kind==RAD_MEM_DEVICE&&free_native_pool(p))return;
    if(kind==RAD_MEM_DEVICE&&free_fixed_va(p))return;
    if (kind == RAD_MEM_HOST_PINNED || kind == RAD_MEM_HOST_MAPPED)
        result(hipHostFree(p), "hipHostFree");
    else base->free(p, kind);
}
void* alloc(int64_t bytes, int kind) {
    void* p=alloc_impl(bytes,kind);
    if(p && small_d2h_register(p,bytes,kind)!=RAD_OK) {
        free_mem(p,kind);
        device_set_error("small D2H allocation alias registration failed");
        return nullptr;
    }
    return p;
}
int stream_create(RadStream* out, int high) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    int least = 0, greatest = 0;
    if (high) {
        int rc = result(hipDeviceGetStreamPriorityRange(&least, &greatest), "stream priority");
        if (rc < 0) return rc;
    }
    hipStream_t s = nullptr;
    int rc = result(hipStreamCreateWithPriority(&s, hipStreamNonBlocking, high ? greatest : 0),
                    "hipStreamCreateWithPriority");
    if (rc == RAD_OK) *out = reinterpret_cast<RadStream>(s);
    return rc;
}
void stream_destroy(RadStream s) {
    if (s) result(hipStreamDestroy(reinterpret_cast<hipStream_t>(s)), "hipStreamDestroy");
}
int stream_sync(RadStream s) {
    CpuSpan cpu_span("hip_stream_sync");
    HostCallTrace trace(HS_SYNC);
    return s ? result(hipStreamSynchronize(reinterpret_cast<hipStream_t>(s)), "hipStreamSynchronize") : RAD_E_INVAL;
}
struct Event { hipEvent_t handle = nullptr; unsigned flags = 0; };
int event_create(RadEvent* out, unsigned flags) {
    if (!out || (flags & ~(RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT))) return RAD_E_INVAL;
    *out = nullptr;
    auto* e = new(std::nothrow) Event;
    if (!e) return RAD_E_NOMEM;
    // Deliberately retain system visibility even for local events. A stronger
    // fence is safe; do not claim AQL's cheaper agent-only scope on this path.
    unsigned hip_flags = hipEventDefault;
    // Opt-in diagnostic matching RAD_EVENT_LOCAL's existing single-card
    // contract. Never weaken host-readback/host-wait events.
    const char* local_release = std::getenv("RADIANCE_HIP_LOCAL_RELEASE");
    if (flags == RAD_EVENT_LOCAL && local_release && local_release[0] == '1')
        hip_flags |= hipEventDisableSystemFence;
    int rc = result(hipEventCreateWithFlags(&e->handle, hip_flags), "hipEventCreate");
    if (rc < 0) { delete e; return rc; }
    e->flags = flags;
    *out = e;
    return RAD_OK;
}
void event_destroy(RadEvent p) {
    auto* e = static_cast<Event*>(p);
    if (e) { result(hipEventDestroy(e->handle), "hipEventDestroy"); delete e; }
}
int event_record(RadEvent e, RadStream s) {
    CpuSpan cpu_span("hip_event_record");
    HostCallTrace trace(HE_RECORD);
    return e && s ? result(hipEventRecord(static_cast<Event*>(e)->handle,
        reinterpret_cast<hipStream_t>(s)), "hipEventRecord") : RAD_E_INVAL;
}
int event_wait(RadStream s, RadEvent e) {
    CpuSpan cpu_span("hip_event_wait");
    HostCallTrace trace(HE_WAIT);
    return e && s ? result(hipStreamWaitEvent(reinterpret_cast<hipStream_t>(s),
        static_cast<Event*>(e)->handle, 0), "hipStreamWaitEvent") : RAD_E_INVAL;
}
int event_query(RadEvent e) {
    HostCallTrace trace(HE_QUERY);
    if (!e) return RAD_E_INVAL;
    auto rc = hipEventQuery(static_cast<Event*>(e)->handle);
    if (rc == hipSuccess) return 1;
    if (rc == hipErrorNotReady) return 0;
    return result(rc, "hipEventQuery");
}
int event_sync(RadEvent e) {
    CpuSpan cpu_span("hip_event_sync");
    HostCallTrace trace(HE_SYNC);
    if (!e || !(static_cast<Event*>(e)->flags & RAD_EVENT_HOST_WAIT)) return RAD_E_INVAL;
    return result(hipEventSynchronize(static_cast<Event*>(e)->handle), "hipEventSynchronize");
}
int elapsed(RadEvent a, RadEvent b, float* out) {
    if (!a || !b || !out) return RAD_E_INVAL;
    return result(hipEventElapsedTime(out, static_cast<Event*>(a)->handle,
                                      static_cast<Event*>(b)->handle), "hipEventElapsedTime");
}
void host_wrote() { std::atomic_thread_fence(std::memory_order_seq_cst); }
int copy(void* dst, const void* src, int64_t bytes, RadStream s) {
    HostCallTrace trace(HC_COPY);
    if (!s || bytes < 0 || (bytes && (!dst || !src))) return RAD_E_INVAL;
    if (!bytes) return RAD_OK;
    return result(hipMemcpyAsync(dst, src, bytes, hipMemcpyDefault,
                                reinterpret_cast<hipStream_t>(s)), "hipMemcpyAsync");
}
int copy2d(void* dst, int64_t dp, const void* src, int64_t sp,
           int64_t w, int64_t h, RadStream s) {
    HostCallTrace trace(HC_COPY2D);
    if (!s || w < 0 || h < 0 || dp < w || sp < w || (w && h && (!dst || !src))) return RAD_E_INVAL;
    if (!w || !h) return RAD_OK;
    bool handled=false;
    const int small_rc=small_d2h_try(dst,dp,src,sp,w,h,s,handled);
    if(handled||small_rc!=RAD_OK)return small_rc;
    return result(hipMemcpy2DAsync(dst, dp, src, sp, w, h, hipMemcpyDefault,
                                  reinterpret_cast<hipStream_t>(s)), "hipMemcpy2DAsync");
}
int fill(void* dst, int v, int64_t bytes, RadStream s) {
    HostCallTrace trace(HC_FILL);
    if (!s || bytes < 0 || (bytes && !dst)) return RAD_E_INVAL;
    if (!bytes) return RAD_OK;
    return result(hipMemsetAsync(dst, v, bytes, reinterpret_cast<hipStream_t>(s)), "hipMemsetAsync");
}
int ranges(void* dst, const void* src, int64_t prefix, const RadCopyRange* r, int n, RadStream s) {
    HostCallTrace trace(HC_RANGES);
    if (!s || prefix < 0 || prefix % 16 || n < 0 || (n && !r) ||
        ((n || prefix) && (!dst || !src))) return RAD_E_INVAL;
    if ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15) return RAD_E_ALIGN;
    // Reuse upstream's GPU gather kernel: ranges are consumed in stream order,
    // never copied early on the CPU or emulated with synchronizing host loops.
    if (rad_aql_blit_ranges(dst, src, prefix, r, n, s) != 0) {
        device_set_error("HIP ranged-copy kernel launch failed");
        return RAD_E_DEVICE;
    }
    return RAD_OK;
}
}
int hip_prioritize_next_allocation(int64_t bytes,const std::vector<HipPriorityRange>& ranges) {
    const char* fixed=std::getenv("RADIANCE_HIP_FIXED_VA");
    if(bytes<=0 || ranges.empty() || priority_allocation_bytes || !fixed || std::strcmp(fixed,"2")!=0 ||
       std::getenv("RADIANCE_HIP_NATIVE_POOL"))return RAD_E_INVAL;
    for(const auto& range:ranges)
        if(range.offset<0 || range.bytes<=0 || range.offset>bytes || range.bytes>bytes-range.offset || range.priority<1)
            return RAD_E_INVAL;
    priority_allocation_bytes=bytes;priority_allocation_ranges=ranges;return RAD_OK;
}
void hip_clear_allocation_priority() { priority_allocation_bytes=0;priority_allocation_ranges.clear(); }
const DeviceBackend* hip_runtime_backend_if_present() {
    std::call_once(once, [] {
        base = hip_backend_if_present();
        if (!base) return;
        runtime = *base;
        runtime.name = "hip-runtime";
        runtime.alloc = alloc; runtime.free = free_mem;
        runtime.stream_create = stream_create; runtime.stream_destroy = stream_destroy;
        runtime.stream_sync = stream_sync;
        runtime.event_create = event_create; runtime.event_destroy = event_destroy;
        runtime.event_record = event_record; runtime.event_wait = event_wait;
        runtime.event_query = event_query; runtime.event_sync = event_sync;
        runtime.event_elapsed_ms = elapsed; runtime.host_wrote = host_wrote;
        runtime.memcpy_async = copy; runtime.memcpy_2d_async = copy2d;
        runtime.memset_async = fill; runtime.memcpy_ranges_async = ranges;
    });
    return base ? &runtime : nullptr;
}
}
#endif
