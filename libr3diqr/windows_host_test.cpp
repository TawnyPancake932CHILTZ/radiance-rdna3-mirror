// Focused checks for the Windows boundaries changed during this ABI39 port.
#include "device/device.h"
#include "platform/file.h"
#include "util/json.h"
#include <windows.h>
#include <winioctl.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <thread>
#include <vector>
void need(bool v,const char* s){if(!v)throw std::runtime_error(s);}
int main(){try {
 auto* h=rad::host_backend();need(h&&h->set(0)==RAD_OK,"host backend");
 const int64_t g=h->vmem_granularity();need(g>=65536,"virtual-memory granule");
 int64_t before=0,after=0;need(h->vram_used(0,&before)==RAD_OK,"accounting read");
 auto* a=(uint8_t*)h->vmem_reserve(2*g,g);auto* b=(uint8_t*)h->vmem_reserve(g,g);
 need(a&&b&&(uintptr_t)a%g==0&&(uintptr_t)b%g==0,"aligned reservations");
 need(h->vmem_commit_units(a,g,g)==RAD_OK&&h->vmem_commit_host(b,g)==RAD_OK,"commit kinds");
 std::fill(a,a+g,0x31);std::fill(b,b+g,0x92);
 need(h->vmem_swap(a,b,g)==RAD_OK,"swap");
 need(std::all_of(a,a+g,[](uint8_t x){return x==0x92;})&&std::all_of(b,b+g,[](uint8_t x){return x==0x31;}),"swap bytes");
 need(h->vmem_swap(a,a+g/2,g)==RAD_E_INVAL,"overlap rejection");
 need(h->vmem_decommit(a,g)==RAD_OK&&h->vmem_decommit(b,g)==RAD_OK,"decommit");
 need(h->vmem_commit_units(a+g,g,g)==RAD_OK,"second subrange commit");a[g]=41;
 need(h->vmem_decommit(a+g,g)==RAD_OK,"subrange decommit");
 h->vmem_release(a,2*g);h->vmem_release(b,g);
 need(h->vram_used(0,&after)==RAD_OK&&after==before,"accounting restored");
 puts("PASS Windows virtual-memory alignment, subranges, swap, kinds and accounting");
 const std::string path="windows-host-"+std::to_string(GetCurrentProcessId())+"-io.tmp";
 {rad::platform::File f;std::string err;
 need(f.open(path,rad::platform::File::Read|rad::platform::File::Write|rad::platform::File::Create|rad::platform::File::Truncate,&err),"file open");
 DWORD got=0;need(DeviceIoControl((HANDLE)f.native_handle(),FSCTL_SET_SPARSE,nullptr,0,nullptr,0,&got,nullptr)!=0,"sparse test file");
 const int64_t off=(1ll<<32)+12345;std::array<uint8_t,257> data{};for(int i=0;i<257;++i)data[i]=(uint8_t)(i*13);
 need(f.write_at(data.data(),data.size(),off)==257&&f.flush(),"64-bit positioned write");
 need(f.size()==off+257,"64-bit file size");std::atomic<bool> ok{true};std::vector<std::thread> workers;
 for(int t=0;t<4;++t)workers.emplace_back([&]{for(int k=0;k<100;++k){std::array<uint8_t,257> buf{};if(f.read_at(buf.data(),buf.size(),off)!=257||buf!=data)ok=false;}});
 for(auto& w:workers)w.join();need(ok,"concurrent positional reads");
 rad::platform::FileView v;need(v.open(f,off,257)&&std::equal(data.begin(),data.end(),v.data()),"unaligned 64-bit mapping");v.close();
 std::array<uint8_t,512> tail{};need(f.read_at(tail.data(),512,off)==257&&f.read_at(tail.data(),1,off+257)==0,"short read and EOF");
 need(f.read_at(tail.data(),1,-1)<0&&!v.open(f,off+256,2),"invalid spans");
 }
 need(std::filesystem::remove(path),"remove own test file");puts("PASS Windows >4GiB file offsets, concurrent reads, mapping, EOF and bounds");
 const int64_t lo=INT64_MIN+19;const uint64_t hi=UINT64_MAX-37;
 rad::Json j=rad::Json::object();j["s"]=lo;j["u"]=hi;j["l"]=(long)-2147483647;j["ul"]=(unsigned long)4294967295u;
 auto p=rad::Json::parse(j.dump());need(p["s"].get<int64_t>()==lo&&p["u"].get<uint64_t>()==hi&&p["l"].get<long>()==-2147483647&&p["ul"].get<unsigned long>()==4294967295u,"LLP64 JSON integer round trip");
 puts("PASS LLP64 JSON signed/unsigned integer round trip");puts("WINDOWS_HOST_QUALIFICATION_PASS");return 0;
 }catch(const std::exception& e){fprintf(stderr,"FAIL: %s\n",e.what());return 1;}}
