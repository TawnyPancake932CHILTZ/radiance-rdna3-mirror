// Independent numerical qualification of the loaded GPU plugin. Canonical
// codes are kept separately; the oracle walks the mathematical tail-biting
// trellis, never the imported packed decoder or its fragment addressing.
#include "rad_abi.h"
#include "rad_plugin.h"
#include "rad_encoding.h"
#include "r3di_args.h"
#include <hip/hip_runtime.h>
#ifdef _WIN32
#include <windows.h>
static constexpr const char* generic_plugin = "libr3d.dll";
#else
#include <dlfcn.h>
using HMODULE = void*;
static HMODULE LoadLibraryA(const char* p) { return dlopen(p, RTLD_NOW | RTLD_LOCAL); }
static void* GetProcAddress(HMODULE m, const char* n) { return dlsym(m, n); }
static constexpr const char* generic_plugin = "libr3d.so";
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <limits>
#include <stdexcept>
#include <vector>
#include <string>
void req(bool v,const char* msg){if(!v)throw std::runtime_error(msg);}
void hc(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
void rc(int s,const char* what){if(s){printf("%s status=%d\n",what,s);throw std::runtime_error(what);}}
uint32_t seed=0x853ac019;
uint32_t rng(){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;}
uint16_t bf(float x){uint32_t u;memcpy(&u,&x,4);return(uint16_t)((u+0x7fff+((u>>16)&1))>>16);}
float fl(uint16_t h){uint32_t u=(uint32_t)h<<16;float f;memcpy(&f,&u,4);return f;}
float fp8(uint8_t b){unsigned e=(b>>3)&15,m=b&7;float f=e?std::ldexp(1.0f+m/8.0f,(int)e-7):m/512.0f;return b&128?-f:f;}
RadTensor tensor(void* p,uint32_t dt,std::initializer_list<int64_t> dims){RadTensor t{};t.data=p;t.dtype=dt;for(auto d:dims)t.shape[t.rank++]=d;rad_tensor_pack(&t);return t;}
struct Dev {
 std::vector<void*> ptr;
 ~Dev(){for(auto p:ptr)hipFree(p);}
 void* put(size_t n,const void* src=nullptr){void* p;hc(hipMalloc(&p,n));ptr.push_back(p);if(src)hc(hipMemcpy(p,src,n,hipMemcpyHostToDevice));else hc(hipMemset(p,0,n));return p;}
};
template<class T>T sym(HMODULE dll,const char* name){auto p=GetProcAddress(dll,name);req(p!=nullptr,name);return reinterpret_cast<T>(p);}
struct Api {
 RadLayoutFn layout,embed_layout,signed_logits_layout;RadRelayoutFn relayout,embed_relayout,signed_logits_relayout;RadUnrelayoutFn inverse,signed_logits_inverse;
 RadLaunchFn gemm,embed,vocab,quant,gated,signed_logits;RadScratchFn scratch,gemm_scratch;
 Api(HMODULE d):layout(sym<RadLayoutFn>(d,"r3di_rad_layout_iqr")),embed_layout(sym<RadLayoutFn>(d,"r3di_rad_layout_iqr_embed")),
 relayout(sym<RadRelayoutFn>(d,"r3di_rad_relayout_iqr")),embed_relayout(sym<RadRelayoutFn>(d,"r3di_rad_relayout_iqr_embed")),
 inverse(sym<RadUnrelayoutFn>(d,"r3di_rad_unrelayout_iqr")),gemm(sym<RadLaunchFn>(d,"r3di_gemm")),embed(sym<RadLaunchFn>(d,"r3di_rad_embed_lookup_iqr")),
 vocab(sym<RadLaunchFn>(d,"r3di_vocab")),quant(sym<RadLaunchFn>(d,"r3di_rad_had_quant_act_i8g")),gated(sym<RadLaunchFn>(d,"r3di_rad_gated_had_quant_i8g")),signed_logits(sym<RadLaunchFn>(d,"r3di_logits")),scratch(sym<RadScratchFn>(d,"r3di_vocab_scratch")),gemm_scratch((RadScratchFn)GetProcAddress(d,"r3di_gemm_scratch")),
 signed_logits_layout(sym<RadLayoutFn>(d,"r3di_rad_layout_iqr_signed_logits")),signed_logits_relayout(sym<RadRelayoutFn>(d,"r3di_rad_relayout_iqr_signed_logits")),signed_logits_inverse(sym<RadUnrelayoutFn>(d,"r3di_rad_unrelayout_iqr_signed_logits")){}
};
struct Weight {
 int n,k,b,l,run,group;bool emb,group_bf16,signed8;RadEncoding enc{};
 std::vector<std::vector<uint8_t>> planes;
 std::vector<RadTensor> t;
 std::vector<uint8_t> codes;
 std::vector<float> row,col;
 uint32_t A=0x05bd1e99,Bc=0x7ac395f1;
 int find(const char* role){return rad_enc_find(&enc,role);}
 Weight(int N,int K,int bits,int L,int R,bool E=false,bool G=false,int Group=128,bool Signed128=false):n(N),k(K),b(bits),l(L),run(R),group(Group),emb(E),group_bf16(G),signed8(Group==256||Signed128) {
  req(!signed8||(!emb&&!group_bf16),"IQ8R signed8 is a standalone group256 form");
  req(!emb || !group_bf16,"embedding and grouped BF16 forms are distinct");
  uint32_t types[]={0,RAD_U1,RAD_U2,RAD_U3,RAD_U4,RAD_U5,RAD_U6};
  rad_enc_copy_str(enc.scheme,signed8?"affine":"trellis");rad_enc_copy_str(enc.transform,"fwht128");
  rad_enc_add_plane(&enc,"codes",signed8?RAD_I8:types[b],1,1);
  if(signed8) {
   rad_enc_add_plane(&enc,"scale",group==256?RAD_U8:RAD_BF16,1,group);
   if(group==256)rad_enc_add_plane(&enc,"scale.1",RAD_BF16,1,0);
  } else {
   rad_enc_add_plane(&enc,"scale",emb?RAD_F8E4M3:(group_bf16?RAD_BF16:RAD_F32),1,(emb||group_bf16)?128:0);
   if(emb)rad_enc_add_plane(&enc,"scale.1",RAD_F32,0,0);
   else if(!group_bf16)rad_enc_add_plane(&enc,"scale.col",RAD_F32,0,128);
  }
  int ti=-1;
  if(!signed8) {
   ti=rad_enc_add_table(&enc,"trellis",RAD_I8,1ll<<l,1);enc.plane[ti].block[0]=run;
   if(!emb)rad_enc_add_table(&enc,"trellis.mad",RAD_U32,2,1);
  }
  planes.resize(enc.n_planes);t.resize(enc.n_planes);
  for(int i=0;i<enc.n_planes;++i){int64_t r,c;rad_enc_plane_dims(&enc.plane[i],n,k,&r,&c);planes[i].resize(r*rad_enc_row_bytes(enc.plane[i].dtype,c));t[i]=tensor(planes[i].data(),enc.plane[i].dtype,{r,c});}
  codes.resize((size_t)n*k);
  auto& packed=planes[find("codes")];
  for(size_t i=0;i<codes.size();++i){unsigned v=rng()%(signed8?255u:(1u<<b));if(signed8&&v>=128)++v;codes[i]=(uint8_t)v;for(int bit=0;bit<b;++bit)if(v&(1u<<bit)){size_t at=i*b+bit;packed[at/8]|=1u<<(at%8);}}
  if(!signed8) {
   auto& tab=planes[ti];
   for(unsigned s=0;s<tab.size();++s){unsigned h=(s*(A&0xffffffu)+Bc)&0x3f3f3f3f;int v=int((h&255)+((h>>8)&255)+((h>>16)&255)+(h>>24))-126;tab[s]=(uint8_t)(int8_t)(emb?(int)(rng()%17)-8:v);}
  }
  if(signed8) {
   if(group==256) {
    row.resize(n);
    for(int r=0;r<n;++r){row[r]=fl(bf((1+rng()%31)/4096.0f));uint16_t h=bf(row[r]);memcpy(planes[find("scale.1")].data()+2*r,&h,2);}
    for(auto& v:planes[find("scale")])v=1+rng()%255;
   } else {
    for(int r=0;r<n;++r)for(int g=0;g<k/128;++g){uint16_t h=bf((1+rng()%63)/4096.0f);memcpy(planes[find("scale")].data()+2*((size_t)r*(k/128)+g),&h,2);}
   }
  }
  else if(emb){std::fill(planes[find("scale")].begin(),planes[find("scale")].end(),0x30);float f=.03125f;memcpy(planes[find("scale.1")].data(),&f,4);}
  else if(group_bf16) {
   memcpy(planes[find("trellis.mad")].data(),&A,4);memcpy(planes[find("trellis.mad")].data()+4,&Bc,4);
   for(int r=0;r<n;++r)for(int g=0;g<k/128;++g){
    const uint16_t v=bf((1+rng()%63)/4096.0f);
    memcpy(planes[find("scale")].data()+2*((size_t)r*(k/128)+g),&v,2);
   }
  } else {
   memcpy(planes[find("trellis.mad")].data(),&A,4);memcpy(planes[find("trellis.mad")].data()+4,&Bc,4);
   row.resize(n);col.resize(k/128);
   for(auto& f:row)f=(1+rng()%31)/4096.0f;
   for(auto& f:col)f=(1+rng()%15)/16.0f;
   memcpy(planes[find("scale")].data(),row.data(),n*4);memcpy(planes[find("scale.col")].data(),col.data(),col.size()*4);
  }
 }
 float scale(int r,int g) const {
  if(signed8&&group==256){uint16_t h;memcpy(&h,planes[rad_enc_find(&enc,"scale.1")].data()+2*r,2);float x=planes[rad_enc_find(&enc,"scale")][(size_t)r*(k/group)+g]*fl(h);return fl(bf(x));}
  if(signed8){uint16_t h;memcpy(&h,planes[rad_enc_find(&enc,"scale")].data()+2*((size_t)r*(k/128)+g),2);return fl(h);}
  if(!group_bf16)return row[r]*col[g];
  uint16_t v;memcpy(&v,planes[rad_enc_find(&enc,"scale")].data()+2*((size_t)r*(k/128)+g),2);
  return fl(v);
 }
 int value(int r,int c) const {
  if(signed8)return(int8_t)codes[(size_t)r*k+c];
  unsigned state=0;int r0=(r/run)*run;
  for(int j=0;j<(l+b-1)/b;++j){int rr=r0+(r-r0+run-j)%run;state|=(unsigned)codes[(size_t)rr*k+c]<<(j*b);}
  state&=(1u<<l)-1;
  int ti=rad_enc_find(&enc,"trellis");return(int8_t)planes[ti][state];
 }
 struct Stored{RadLayout desc{};std::vector<uint8_t> data;};
 Stored store(Api& api,int operand,std::vector<RadParam>& p) {
  std::vector<int> sel;std::vector<RadTensor> pt;
  for(int i=0;i<enc.n_planes;++i){std::string role=enc.plane[i].role;bool scale=role.rfind("scale",0)==0;
   if(emb || (operand==3?scale:!scale)){sel.push_back(i);pt.push_back(t[i]);}}
  Stored out;auto layout=emb?api.embed_layout:api.layout;auto relayout=emb?api.embed_relayout:api.relayout;
  rc(layout(p.data(),(int)p.size(),operand,&enc,sel.data(),pt.data(),(int)pt.size(),&out.desc),"layout");
  out.data.resize(out.desc.bytes);
  rc(relayout(p.data(),(int)p.size(),operand,&enc,sel.data(),pt.data(),(int)pt.size(),out.data.data(),(int64_t)out.data.size()),"relayout");
  if(!emb) {
   std::vector<std::vector<uint8_t>> back;
   for(size_t j=0;j<pt.size();++j)back.emplace_back(planes[sel[j]].size(),0);
   std::vector<RadTensor> bt=pt;for(size_t j=0;j<bt.size();++j)bt[j].data=back[j].data();
   int urc=api.inverse(p.data(),(int)p.size(),operand,&enc,sel.data(),out.data.data(),out.data.size(),bt.data(),(int)bt.size());
   if(signed8&&operand==3)req(urc==RAD_E_UNSUPPORTED,"folded IQ8R scale unexpectedly claimed a reversible round-trip");
   else {rc(urc,"unrelayout");for(size_t j=0;j<bt.size();++j)req(back[j]==planes[sel[j]],"packed layout failed exact round-trip");}
  }
  return out;
 }
 Stored store_signed_logits(Api& api,std::vector<RadParam>& p) {
  std::vector<int> sel(enc.n_planes);for(int i=0;i<enc.n_planes;++i)sel[i]=i;
  Stored out;rc(api.signed_logits_layout(p.data(),(int)p.size(),1,&enc,sel.data(),t.data(),(int)t.size(),&out.desc),"signed logits layout");
  out.data.resize(out.desc.bytes);
  rc(api.signed_logits_relayout(p.data(),(int)p.size(),1,&enc,sel.data(),t.data(),(int)t.size(),out.data.data(),(int64_t)out.data.size()),"signed logits relayout");
  std::vector<std::vector<uint8_t>> back;
  for(size_t j=0;j<t.size();++j)back.emplace_back(planes[j].size(),0);
  std::vector<RadTensor> bt=t;for(size_t j=0;j<bt.size();++j)bt[j].data=back[j].data();
  rc(api.signed_logits_inverse(p.data(),(int)p.size(),1,&enc,sel.data(),out.data.data(),out.data.size(),bt.data(),(int)bt.size()),"signed logits unrelayout");
  for(size_t j=0;j<bt.size();++j)req(back[j]==planes[j],"signed logits layout failed exact round-trip");
  return out;
 }
};
void compare_bf(const std::vector<uint16_t>& got,const std::vector<double>& ref,double rel=.007,double abs=.0003) {
 double mx=0;for(size_t i=0;i<ref.size();++i){double e=std::abs(fl(got[i])-ref[i]);mx=std::max(mx,e);if(!std::isfinite(fl(got[i]))||e>abs+rel*std::abs(ref[i])){printf("bad[%zu] got=%g ref=%g error=%g\n",i,fl(got[i]),ref[i],e);throw std::runtime_error("BF16 numerical mismatch");}}
 for(size_t i=ref.size();i<got.size();++i)req(got[i]==0x7fc1,"output guard overwritten");
 printf("max_abs=%.8g ",mx);
}
void gemm_test(Api& api,int b,int l,int run,int m,int k,bool group_bf16=false,int rows=0,int group=128) {
 int n=rows?rows:run;Weight w(n,k,b,l,run,false,group_bf16,group);
 std::vector<RadParam> p={RAD_INT("M",m),RAD_INT("N",n),RAD_INT("K",k),RAD_INT("group",group),RAD_STR("dtype","i8a8h")};
 auto pw=w.store(api,2,p),ps=w.store(api,3,p);
 std::vector<int8_t> x(m*k);std::vector<float> sc(m*(k/group));
 for(auto& v:x)v=(int8_t)((int)(rng()%255)-127);for(auto& f:sc)f=(1+rng()%13)/512.0f;
 std::vector<double> ref(m*n),absolute_sum(m*n);
 for(int r=0;r<n;++r)for(int mm=0;mm<m;++mm){double val=0,asum=0;for(int kb=0;kb<k/128;++kb){int64_t dot=0;for(int j=0;j<128;++j)dot+=(int)x[mm*k+kb*128+j]*w.value(r,kb*128+j);int sg=kb*128/group;double term=dot*(double)sc[mm*(k/group)+sg]*w.scale(r,sg);val+=term;asum+=std::abs(term);}ref[mm*n+r]=val;absolute_sum[mm*n+r]=asum;}
 std::vector<uint16_t> out(m*n+64,0x7fc1);Dev d;RadTensor t[]={
 tensor(d.put(x.size(),x.data()),RAD_I8,{m,k}),tensor(d.put(sc.size()*4,sc.data()),RAD_F32,{m,k/group}),
 tensor(d.put(pw.data.size(),pw.data.data()),pw.desc.dtype,{n,k}),tensor(d.put(ps.data.size(),ps.data.data()),ps.desc.dtype,{n,k/group}),
 tensor(d.put(out.size()*2,out.data()),RAD_BF16,{m,n})};
 RadArgs a{};a.t=t;a.n_t=5;a.p=p.data();a.n_p=p.size();
 if(api.gemm_scratch){a.scratch_bytes=api.gemm_scratch(&a);if(a.scratch_bytes){
  a.scratch=d.put(a.scratch_bytes+256);hc(hipMemset((uint8_t*)a.scratch+a.scratch_bytes,0xa5,256));
  auto bytes=a.scratch_bytes;--a.scratch_bytes;req(api.gemm(&a,nullptr)==RAD_E_SHAPE,"undersized prefill scratch accepted");a.scratch_bytes=bytes;
  void* saved=a.scratch;a.scratch=nullptr;req(api.gemm(&a,nullptr)==RAD_E_SHAPE,"missing prefill scratch accepted");a.scratch=saved;
 }}
 hipStream_t stream;hc(hipStreamCreate(&stream));
 for(int repeat=0;repeat<3;++repeat)rc(api.gemm(&a,(RadStream)stream),"gemm");
 hc(hipStreamSynchronize(stream));hc(hipStreamDestroy(stream));hc(hipMemcpy(out.data(),t[4].data,out.size()*2,hipMemcpyDeviceToHost));
 if(a.scratch_bytes){uint8_t guard[256];hc(hipMemcpy(guard,(uint8_t*)a.scratch+a.scratch_bytes,256,hipMemcpyDeviceToHost));for(auto byte:guard)req(byte==0xa5,"prefill scratch guard overwritten");}
 if(group==256){
  double mx=0;for(size_t i=0;i<ref.size();++i){double e=std::abs(fl(out[i])-ref[i]);mx=std::max(mx,e);double limit=.0003+.007*std::abs(ref[i])+(k/128+5)*std::numeric_limits<float>::epsilon()*absolute_sum[i];if(!std::isfinite(fl(out[i]))||e>limit){printf("bad[%zu] got=%g ref=%g error=%g f32_bound=%g sumabs=%g\n",i,fl(out[i]),ref[i],e,limit,absolute_sum[i]);throw std::runtime_error("IQ8R GEMM numerical mismatch");}}
  for(size_t i=ref.size();i<out.size();++i)req(out[i]==0x7fc1,"output guard overwritten");printf("max_abs=%.8g ",mx);
 } else compare_bf(out,ref);
 printf("PASS gemm B%d L%d run%d M%d N%d K%d group%d scale=%s\n",b,l,run,m,n,k,group,group==256?"iq8r-folded":(group_bf16?"bf16-group":"f32-row"));
 auto saved=t[3].dtype;t[3].dtype^=16;req(api.gemm(&a,nullptr)<0,"mismatched scale word accepted");t[3].dtype=saved;
}
void fwht(float* v){for(int h=1;h<128;h<<=1)for(int i=0;i<128;++i)if(!(i&h)){float a=v[i],b=v[i+h];v[i]=a+b;v[i+h]=a-b;}}
void signed_logits_test(Api& api,int m,int k,bool rotated=true,int vocabulary=256) {
 const int n=vocabulary,xld=k+16,yld=n+12;Weight w(n,k,8,0,16,false,false,128,true);
 if(!rotated)rad_enc_copy_str(w.enc.transform,"");
 std::vector<RadParam> p={RAD_INT("M",m),RAD_INT("n_vocab",n),RAD_INT("n_embd",k),RAD_STR("dtype","bf16")};
 auto pw=w.store_signed_logits(api,p);
 std::vector<uint16_t> x((size_t)m*xld+64,0x7fc1);for(int r=0;r<m;++r)for(int j=0;j<k;++j)x[(size_t)r*xld+j]=bf(((int)(rng()%257)-128)/64.0f);
 std::vector<double> ref((size_t)m*n),absolute_sum((size_t)m*n);
 for(int mm=0;mm<m;++mm)for(int kb=0;kb<k/128;++kb){float v[128];for(int j=0;j<128;++j)v[j]=fl(x[(size_t)mm*xld+kb*128+j]);if(rotated)fwht(v);
  for(int r=0;r<n;++r){float dot=0;for(int j=0;j<128;++j)dot=std::fma((float)w.value(r,kb*128+j),v[j],dot);double term=dot*(double)w.scale(r,kb);ref[(size_t)mm*n+r]+=term;absolute_sum[(size_t)mm*n+r]+=std::abs(term);}}
 std::vector<float> out((size_t)m*yld+64,NAN);Dev d;RadTensor t[]={tensor(d.put(x.size()*2,x.data()),RAD_BF16,{m,k}),tensor(d.put(pw.data.size(),pw.data.data()),pw.desc.dtype,{n,k}),tensor(d.put(out.size()*4,out.data()),RAD_F32,{m,n})};
 t[0].stride[0]=xld;t[2].stride[0]=yld;RadArgs a{};a.t=t;a.n_t=3;a.p=p.data();a.n_p=p.size();
 hipStream_t stream;hc(hipStreamCreate(&stream));for(int repeat=0;repeat<2;++repeat)rc(api.signed_logits(&a,(RadStream)stream),"signed logits");hc(hipStreamSynchronize(stream));hc(hipStreamDestroy(stream));
 hc(hipMemcpy(out.data(),t[2].data,out.size()*4,hipMemcpyDeviceToHost));double mx=0;
 for(int mm=0;mm<m;++mm)for(int r=0;r<n;++r){size_t i=(size_t)mm*n+r;double e=std::abs(out[(size_t)mm*yld+r]-ref[i]);mx=std::max(mx,e);double limit=1e-4+1e-5*std::abs(ref[i])+(k/128+5)*std::numeric_limits<float>::epsilon()*absolute_sum[i];if(!std::isfinite(out[(size_t)mm*yld+r])||e>limit){printf("signed logits bad M%d K%d row%d col%d got=%.9g ref=%.12g error=%.9g limit=%.9g\n",m,k,mm,r,out[(size_t)mm*yld+r],ref[i],e,limit);throw std::runtime_error("signed logits numerical mismatch");}}
 for(int mm=0;mm<m;++mm)for(int j=n;j<yld;++j)req(std::isnan(out[(size_t)mm*yld+j]),"signed logits row padding overwritten");for(size_t i=(size_t)m*yld;i<out.size();++i)req(std::isnan(out[i]),"signed logits guard overwritten");
 auto dt=t[2].dtype;t[2].dtype=RAD_BF16;req(api.signed_logits(&a,nullptr)==RAD_E_DTYPE,"signed logits BF16 output accepted");t[2].dtype=dt;
 RadEncoding bad=w.enc;rad_enc_copy_str(bad.transform,"fwht64");std::vector<int> sel(bad.n_planes);for(int i=0;i<bad.n_planes;++i)sel[i]=i;RadLayout desc{};req(api.signed_logits_layout(p.data(),(int)p.size(),1,&bad,sel.data(),w.t.data(),(int)w.t.size(),&desc)<0,"signed logits accepted an unknown transform");
 printf("max_abs=%.8g PASS signed %s logits M%d N%d K%d padded pitches, exact layout round-trip, guards\n",mx,rotated?"FWHT128":"unrotated",m,n,k);
}
void quant_test(Api& api,int m,int n,bool gated,int group=128) {
 const int xc=n*(gated?2:1),xld=xc+(group==256?16:0),qld=n+(group==256?12:0),sld=n/group+(group==256?3:0),old=n+(group==256?8:0);
 std::vector<uint16_t> x((size_t)m*xld+64,0x7fc1);for(auto& v:x)v=bf(((int)(rng()%1025)-512)/128.0f);
 // An exactly zero group must retain a finite scale and zero codes.
 std::fill(x.begin(),x.begin()+group,0);
 std::vector<int8_t> ref((size_t)m*n),got((size_t)m*qld+64,107);std::vector<float> scale((size_t)m*n/group),sc((size_t)m*sld+64,NAN);std::vector<uint16_t> bfout((size_t)m*old+64,0x7fc1);
 for(int r=0;r<m;++r)for(int g=0;g<n/group;++g){float v[256];float mx=0;
  for(int j=0;j<group;++j){int c=g*group+j;float a=fl(x[(size_t)r*xld+c]);if(gated)a=fl(bf((a/(1.0f+std::exp(-a)))*fl(x[(size_t)r*xld+n+c])));v[j]=a;}
  for(int base=0;base<group;base+=128)fwht(v+base);for(int j=0;j<group;++j)mx=std::max(mx,std::abs(v[j]));float s=mx>0?mx*(1.0f/127):1;scale[r*(n/group)+g]=s;
  for(int j=0;j<group;++j)ref[(size_t)r*n+g*group+j]=(int8_t)std::clamp(std::nearbyint(v[j]/s),-127.0f,127.0f);
 }
 Dev d;RadTensor t[]={tensor(d.put(x.size()*2,x.data()),RAD_BF16,{m,xc}),tensor(d.put(got.size(),got.data()),RAD_I8,{m,n}),tensor(d.put(sc.size()*4,sc.data()),RAD_F32,{m,n/group}),tensor(d.put(bfout.size()*2,bfout.data()),RAD_BF16,{m,n})};
 t[0].stride[0]=xld;t[1].stride[0]=qld;t[2].stride[0]=sld;t[3].stride[0]=old;
 RadParam p[]={RAD_INT("M",m),RAD_INT("n",n),RAD_INT("group",group),RAD_STR("dtype","bf16"),RAD_STR("act","silu")};RadArgs a{};a.t=t;a.n_t=gated?4:3;a.p=p;a.n_p=5;
 for(int slot=0;slot<a.n_t;++slot){auto pitch=t[slot].stride[0];t[slot].stride[0]=1;req((gated?api.gated:api.quant)(&a,nullptr)==RAD_E_STRIDE,"quant overlapping rows accepted");t[slot].stride[0]=pitch;}
 rc((gated?api.gated:api.quant)(&a,nullptr),"quant");hc(hipDeviceSynchronize());hc(hipMemcpy(got.data(),t[1].data,got.size(),hipMemcpyDeviceToHost));hc(hipMemcpy(sc.data(),t[2].data,sc.size()*4,hipMemcpyDeviceToHost));
 if(gated)hc(hipMemcpy(bfout.data(),t[3].data,bfout.size()*2,hipMemcpyDeviceToHost));
 for(int r=0;r<m;++r)for(int j=0;j<n;++j)req(std::abs((int)got[(size_t)r*qld+j]-ref[(size_t)r*n+j])<=1,"quant code mismatch");
 for(int r=0;r<m;++r)for(int g=0;g<n/group;++g){size_t i=(size_t)r*sld+g;size_t j=(size_t)r*(n/group)+g;req(std::isfinite(sc[i])&&std::abs(sc[i]-scale[j])<=1e-6f+3e-5f*scale[j],"quant scale mismatch");}
 for(int r=0;r<m;++r){for(int j=n;j<qld;++j)req(got[(size_t)r*qld+j]==107,"quant row padding overwritten");for(int g=n/group;g<sld;++g)req(std::isnan(sc[(size_t)r*sld+g]),"quant scale padding overwritten");}
 for(size_t i=(size_t)m*qld;i<got.size();++i)req(got[i]==107,"quant guard overwritten");for(size_t i=(size_t)m*sld;i<sc.size();++i)req(std::isnan(sc[i]),"quant scale guard overwritten");
 if(gated)for(int r=0;r<m;++r){for(int j=n;j<old;++j)req(bfout[(size_t)r*old+j]==0x7fc1,"gated BF16 padding overwritten");}
 printf("PASS quant gated%d M%d N%d group%d padded-pitches\n",gated,m,n,group);
}
void embed_test(Api& api,int bits,bool extreme=false) {
 const int n=512,k=256;Weight w(n,k,bits,12,256,true);std::vector<RadParam> p={RAD_INT("M",8),RAD_INT("n_vocab",n),RAD_INT("n_embd",k),RAD_STR("dtype","bf16"),RAD_INT("vocab_offset",7)};
 const int32_t offset=extreme?INT32_MAX:7;p.back().ival=offset;
 auto pw=w.store(api,1,p);int32_t ids[]={7,22,262,263,518,6,-1,519};std::vector<double> ref(8*k);
 if(extreme){ids[0]=INT32_MIN;ids[1]=INT32_MAX;ids[2]=INT32_MIN+1;}
 for(int i=0;i<8;++i){int64_t r=(int64_t)ids[i]-offset;if(r<0||r>=n)continue;for(int kb=0;kb<k/128;++kb){float v[128];float s=fl(bf(fp8(0x30)*.03125f));for(int j=0;j<128;++j)v[j]=w.value((int)r,kb*128+j)*s;fwht(v);for(int j=0;j<128;++j)ref[i*k+kb*128+j]=fl(bf(v[j]));}}
 std::vector<uint16_t> out(8*k+64,0x7fc1);Dev d;RadTensor t[]={tensor(d.put(sizeof ids,ids),RAD_I32,{8}),tensor(d.put(pw.data.size(),pw.data.data()),pw.desc.dtype,{n,k}),tensor(d.put(out.size()*2,out.data()),RAD_BF16,{8,k})};RadArgs a{};a.t=t;a.n_t=3;a.p=p.data();a.n_p=p.size();rc(api.embed(&a,nullptr),"embed");hc(hipDeviceSynchronize());hc(hipMemcpy(out.data(),t[2].data,out.size()*2,hipMemcpyDeviceToHost));compare_bf(out,ref,0,0);printf("PASS embedding B%d wrap/padding\n",bits);
}
void vocab_test(Api& api,int m,int k) {
 const int n=256,nv=1024,off=17;Dev d;
 std::vector<uint16_t> x(m*k);for(auto& h:x)h=bf(((int)(rng()%257)-128)/64.0f);
 if(m>1)std::fill_n(x.begin(),k,uint16_t(0)); // zero-scale row alongside nonzero rows
 std::vector<int> q(m*k);std::vector<float> sc(m*k/128);
 for(int r=0;r<m;++r)for(int g=0;g<k/128;++g){float v[128],mx=0;for(int j=0;j<128;++j)v[j]=fl(x[r*k+g*128+j]);fwht(v);for(float f:v)mx=std::max(mx,std::abs(f));
  float inv=mx>0?16256.0f/mx:0;sc[r*(k/128)+g]=mx/16256.0f;
  for(int j=0;j<128;++j)q[r*k+g*128+j]=(int)std::clamp(std::nearbyint(v[j]*inv),-16256.0f,16256.0f);
 }
 std::vector<float> out(m*nv+64,NAN),ref32(m*nv);std::vector<double> ref(m*nv),absolute_sum(m*nv);std::vector<int32_t> vrow(nv);
 std::vector<std::unique_ptr<Weight>> weights;
 RadTensor t[15]{};t[0]=tensor(d.put(x.size()*2,x.data()),RAD_BF16,{m,k});
 for(int i=0;i<4;++i){weights.emplace_back(new Weight(n,k,i+3,16,256));Weight& w=*weights.back();std::vector<RadParam> p={RAD_INT("N",n),RAD_INT("K",k),RAD_INT("group",128),RAD_STR("dtype","i8a8h")};auto pw=w.store(api,2,p),ps=w.store(api,3,p);std::vector<int32_t> ids(n);
  for(int r=0;r<n;++r){int id=((i*n+r)*17)%nv;ids[r]=id+off;vrow[id]=((i+3)<<28)|r;
   for(int mm=0;mm<m;++mm){double sum=0;for(int g=0;g<k/128;++g){int64_t dot=0;for(int j=0;j<128;++j)dot+=(int64_t)q[mm*k+g*128+j]*w.value(r,g*128+j);sum+=dot*(double)sc[mm*(k/128)+g]*w.col[g];}ref[mm*nv+id]=sum*w.row[r];}}
  t[1+3*i]=tensor(d.put(pw.data.size(),pw.data.data()),pw.desc.dtype,{n,k});t[2+3*i]=tensor(d.put(ps.data.size(),ps.data.data()),ps.desc.dtype,{n,k/128});t[3+3*i]=tensor(d.put(ids.size()*4,ids.data()),RAD_I32,{n});
 }
 t[13]=tensor(d.put(vrow.size()*4,vrow.data()),RAD_I32,{nv});t[14]=tensor(d.put(out.size()*4,out.data()),RAD_F32,{m,nv});
 RadParam p[]={RAD_INT("M",m),RAD_INT("n_embd",k),RAD_INT("n_vocab",nv),RAD_INT("vocab_offset",off),RAD_INT("rows0",n),RAD_INT("rows1",n),RAD_INT("rows2",n),RAD_INT("rows3",n),RAD_STR("dtype","bf16")};RadArgs a{};a.t=t;a.n_t=15;a.p=p;a.n_p=9;
 int64_t need=api.scratch(&a);req(need>0,"vocab scratch missing");req(api.vocab(&a,nullptr)<0,"vocab missing scratch accepted");a.scratch=d.put(need);a.scratch_bytes=need-1;req(api.vocab(&a,nullptr)<0,"vocab short scratch accepted");a.scratch_bytes=need;
 RadTensor map=t[13];t[13]={};req(api.vocab(&a,nullptr)<0,"vocab absent inverse map accepted");t[13]=map;
 hipStream_t stream;hc(hipStreamCreate(&stream));rc(api.vocab(&a,(RadStream)stream),"vocab");hc(hipStreamSynchronize(stream));hc(hipStreamDestroy(stream));hc(hipMemcpy(out.data(),t[14].data,out.size()*4,hipMemcpyDeviceToHost));double mx=0;
 // Compare the activation quantizer to the independent CPU FWHT/rounding first. A hardware
 // reciprocal can round one quantized code differently near a half-integer. Then evaluate the
 // canonical trellis against the actual quantized bytes, independently of the GPU GEMM.
 const size_t packed=((size_t)m*k+255)&~size_t(255);
 std::vector<int8_t> hi(m*k),lo(m*k);std::vector<float> gpu_sc(sc.size());
 hc(hipMemcpy(hi.data(),a.scratch,hi.size(),hipMemcpyDeviceToHost));
 hc(hipMemcpy(lo.data(),(uint8_t*)a.scratch+packed,lo.size(),hipMemcpyDeviceToHost));
 hc(hipMemcpy(gpu_sc.data(),(uint8_t*)a.scratch+2*packed,gpu_sc.size()*4,hipMemcpyDeviceToHost));
 for(size_t i=0;i<q.size();++i)req(std::abs((128*(int)hi[i]+(int)lo[i])-q[i])<=1,"vocab activation quantizer mismatch");
 for(size_t i=0;i<sc.size();++i)req(std::abs(gpu_sc[i]-sc[i])<=1e-9f+1e-5f*std::abs(sc[i]),"vocab activation scale mismatch");
 for(int i=0;i<4;++i){const Weight& w=*weights[i];
  for(int r=0;r<n;++r){int id=((i*n+r)*17)%nv;
   for(int mm=0;mm<m;++mm){double sum=0,asum=0;float sum32=0;for(int g=0;g<k/128;++g){int64_t dot=0;
    for(int j=0;j<128;++j){size_t xidx=(size_t)mm*k+g*128+j;dot+=(int64_t)(128*(int)hi[xidx]+(int)lo[xidx])*w.value(r,g*128+j);}
    float fs=gpu_sc[mm*(k/128)+g]*w.col[g];sum32=std::fma((float)dot,fs,sum32);
    double term=dot*(double)gpu_sc[mm*(k/128)+g]*w.col[g];sum+=term;asum+=std::abs(term);}
    ref[mm*nv+id]=sum*w.row[r];ref32[mm*nv+id]=sum32*w.row[r];absolute_sum[mm*nv+id]=asum*std::abs(w.row[r]);}}
 }
 for(size_t i=0;i<ref.size();++i){
  double e=std::abs(out[i]-ref[i]),e32=std::abs(out[i]-ref32[i]);mx=std::max(mx,e);
  // Bound F32 accumulation against the sum of absolute block contributions: a fixed absolute
  // tolerance rejects correct results when large positive and negative blocks nearly cancel.
  const double limit=2e-5+(k/128+5)*std::numeric_limits<float>::epsilon()*absolute_sum[i];
  const double limit32=2e-6+2e-6*std::abs(ref32[i]);
  if(!std::isfinite(out[i])||e>limit||e32>limit32)
   printf("vocab mismatch M%d K%d index%zu got=%.9g ref=%.12g f32ref=%.9g sumabs=%.9g abs=%.9g limits=%.9g/%.9g seed=%u\n",
          m,k,i,out[i],ref[i],ref32[i],absolute_sum[i],e,limit,limit32,seed);
  req(std::isfinite(out[i])&&e<=limit&&e32<=limit32,"vocab numerical mismatch");}
 for(size_t i=ref.size();i<out.size();++i)req(std::isnan(out[i]),"vocab guard overwritten");
 printf("max_abs=%.8g PASS vocab M%d K%d B3/B4/B5/B6 shuffled IDs, zero row, inverse map, nondefault stream\n",mx,m,k);
}
void rope_test(HMODULE dll,int m,const char* mode,bool multi) {
 const int hd=256,rot=64,nh=6,nk=1,width=(nh+2*nk)*hd,pitch=width+16;
 const bool gptj=std::string(mode)=="gptj",inter=std::string(mode)=="imrope",axial=std::string(mode)=="axial";
 std::vector<uint16_t> x((size_t)(m+1)*pitch+64,0x7fc1);
 for(int r=0;r<=m;++r)for(int j=0;j<width;++j)x[(size_t)r*pitch+j]=bf(((int)(rng()%257)-128)/128.0f);
 auto expected=x;std::vector<int32_t> pos(m*(multi?3:1));
 for(int c=0;c<(multi?3:1);++c)for(int r=0;r<m;++r)pos[c*m+r]=r*3+c*13;
 for(int r=0;r<m;++r)for(int h=0;h<nh+nk;++h)for(int i=0;i<rot/2;++i){
  int comp=0,local=i;if(multi){if(inter)comp=i%3;else {comp=i<11?0:i<22?1:2;local=i-(comp==0?0:comp==1?11:22);}}
  double inv=std::pow(10000.0,-2.0*(axial&&multi?local:i)/(axial&&multi?(comp==2?20.0:22.0):rot));
  double angle=pos[comp*m+r]*inv;int a=(size_t)r*pitch+h*hd+(gptj?2*i:i),b=a+(gptj?1:rot/2);
  double u=fl(x[a]),v=fl(x[b]);expected[a]=bf(float(u*std::cos(angle)-v*std::sin(angle)));expected[b]=bf(float(u*std::sin(angle)+v*std::cos(angle)));
 }
 Dev d;RadTensor t[]={tensor(d.put(x.size()*2,x.data()),RAD_BF16,{m+1,width}),tensor(d.put(pos.size()*4,pos.data()),RAD_I32,{m})};t[0].stride[0]=pitch;
 if(multi)t[1]=tensor(t[1].data,RAD_I32,{3,m});
 RadParam p[]={RAD_INT("M",m),RAD_INT("head_dim",hd),RAD_INT("n_head",nh),RAD_INT("n_head_kv",nk),RAD_INT("rotary_dim",rot),RAD_F64("theta",10000.0),RAD_F64("scale",1.0),RAD_STR("mode",mode),RAD_STR("sections","11 11 10")};
 RadArgs a{};a.t=t;a.n_t=2;a.p=p;a.n_p=9;auto fn=sym<RadLaunchFn>(dll,"r3di_rad_rope");
 rc(fn(&a,nullptr),"rope");hc(hipDeviceSynchronize());hc(hipMemcpy(x.data(),t[0].data,x.size()*2,hipMemcpyDeviceToHost));
 for(size_t j=0;j<x.size();++j){if(expected[j]==0x7fc1)req(x[j]==expected[j],"rope guard overwritten");else req(std::isfinite(fl(x[j]))&&std::abs(fl(x[j])-fl(expected[j]))<=.008f,"rope numerical mismatch");}
 t[1].dtype=RAD_F32;req(fn(&a,nullptr)<0,"rope invalid position dtype accepted");
 printf("PASS rope %s components%d M%d, head256 rotary64, padded rows/V/tail guards\n",mode,multi?3:1,m);
}
void rope_table_test(HMODULE dll,bool i64,bool bfout){
 constexpr int rows=512,rot=64;int64_t ids64[]={-1,0,1,255,511,512,1ll<<33};int32_t ids32[]={-1,0,1,255,511,512,INT32_MAX};
 std::vector<float> out(rows*rot+64,NAN);std::vector<uint16_t> bo(rows*rot+64,0x7fc1);Dev d;
 RadTensor t[]={tensor(i64?d.put(sizeof ids64,ids64):d.put(sizeof ids32,ids32),i64?RAD_I64:RAD_I32,{7}),
 tensor(bfout?d.put(bo.size()*2,bo.data()):d.put(out.size()*4,out.data()),bfout?RAD_BF16:RAD_F32,{rows,rot})};
 RadParam p[]={RAD_INT("M",7),RAD_INT("rot",rot),RAD_F64("theta",1e7),RAD_F64("scale",1.0),RAD_STR("dtype",bfout?"bf16":"f32")};
 RadArgs a{};a.t=t;a.n_t=2;a.p=p;a.n_p=5;rc(sym<RadLaunchFn>(dll,"r3di_rad_rope_table")(&a,nullptr),"rope table");hc(hipDeviceSynchronize());
 if(bfout)hc(hipMemcpy(bo.data(),t[1].data,bo.size()*2,hipMemcpyDeviceToHost));else hc(hipMemcpy(out.data(),t[1].data,out.size()*4,hipMemcpyDeviceToHost));
 for(int r=0;r<rows+1;++r)for(int j=0;j<rot;++j){int at=r*rot+j;bool used=r==0||r==1||r==255||r==511;
  float got=bfout?fl(bo[at]):out[at];if(!used){req(std::isnan(got),"rope table unwritten row/guard changed");continue;}
  double angle=r*std::pow(1e7,-2.0*(j%(rot/2))/rot);double ref=j<rot/2?std::cos(angle):std::sin(angle);
  req(std::isfinite(got)&&std::abs(got-ref)<(bfout?.0021:2e-5),"rope table numerical mismatch");
 }
 printf("PASS rope_table pos%d output%s sparse/negative/out-of-range/guard\n",i64?64:32,bfout?"bf16":"f32");
}
void norm_test(HMODULE dll,int m,bool residual,bool wf32,float wadd,int group=128) {
 const int n=5120;std::vector<uint16_t> x(m*n),res(m*n),wbf(n),out(m*n+64,0x7fc1);std::vector<float> w(n),sc(m*n/group+64,NAN),sr(m*n/group);std::vector<int8_t> codes(m*n+64,107),qr(m*n);std::vector<double> ref(m*n);
 for(auto& h:x)h=bf(((int)(rng()%1025)-512)/256.0f);for(auto& h:res)h=bf(((int)(rng()%1025)-512)/128.0f);
 for(int j=0;j<n;++j){wbf[j]=bf(.5f+(rng()%127)/128.0f);w[j]=fl(wbf[j]);}
 if(group==256)for(int j=0;j<256;++j){wbf[j]=0;w[j]=0;} // includes an exactly zero normalized group at wadd=0
 auto rr=res;
 for(int r=0;r<m;++r){double ss=0;std::vector<float> norm(n);
  for(int j=0;j<n;++j){float a=fl(x[r*n+j]);if(residual){rr[r*n+j]=bf(a+fl(rr[r*n+j]));a=fl(rr[r*n+j]);}norm[j]=a;ss+=(double)a*a;}
  double inv=1/std::sqrt(ss/n+1e-6);for(int j=0;j<n;++j){ref[r*n+j]=norm[j]*inv*(w[j]+wadd);norm[j]=fl(bf((float)ref[r*n+j]));}
  for(int g=0;g<n/group;++g){float v[256],mx=0;std::copy_n(norm.data()+g*group,group,v);for(int base=0;base<group;base+=128)fwht(v+base);for(int j=0;j<group;++j)mx=std::max(mx,std::abs(v[j]));float scale=mx>0?mx/127:1;sr[r*n/group+g]=scale;for(int j=0;j<group;++j)qr[r*n+g*group+j]=(int8_t)std::clamp(std::nearbyint(v[j]/scale),-127.0f,127.0f);}
 }
 Dev d;RadTensor t[]={tensor(d.put(x.size()*2,x.data()),RAD_BF16,{m,n}),{},tensor(wf32?d.put(w.size()*4,w.data()):d.put(wbf.size()*2,wbf.data()),wf32?RAD_F32:RAD_BF16,{n}),tensor(d.put(codes.size(),codes.data()),RAD_I8,{m,n}),tensor(d.put(sc.size()*4,sc.data()),RAD_F32,{m,n/group}),tensor(d.put(out.size()*2,out.data()),RAD_BF16,{m,n})};
 if(residual)t[1]=tensor(d.put(res.size()*2,res.data()),RAD_BF16,{m,n});
 RadParam p[]={RAD_INT("M",m),RAD_INT("n",n),RAD_INT("group",group),RAD_STR("dtype","bf16"),RAD_F64("eps",1e-6),RAD_F64("wadd",wadd)};RadArgs a{};a.t=t;a.n_t=6;a.p=p;a.n_p=6;
 rc(sym<RadLaunchFn>(dll,"r3di_rad_rmsnorm_had_quant_i8g")(&a,nullptr),"norm had quant");hc(hipDeviceSynchronize());hc(hipMemcpy(out.data(),t[5].data,out.size()*2,hipMemcpyDeviceToHost));
 // Compare to the unrounded FP64 invariant. Comparing two BF16 roundings with a
 // relative threshold rejects legitimate adjacent values at a rounding tie.
 // Allow one half BF16 ULP plus a small F32 arithmetic bound, not one whole ULP.
 double norm_error=0;
 for(size_t i=0;i<ref.size();++i){double mag=std::abs(ref[i]),half_ulp=mag>0?std::ldexp(1.0,std::ilogb(mag)-8):0;double e=std::abs(fl(out[i])-ref[i]);norm_error=std::max(norm_error,e);req(std::isfinite(fl(out[i]))&&e<=half_ulp+2e-6*mag+1e-6,"norm BF16 rounding bound exceeded");}
 for(size_t i=ref.size();i<out.size();++i)req(out[i]==0x7fc1,"norm BF16 guard overwritten");
 printf("fp64_norm_max_abs=%.8g ",norm_error);
 hc(hipMemcpy(codes.data(),t[3].data,codes.size(),hipMemcpyDeviceToHost));hc(hipMemcpy(sc.data(),t[4].data,sc.size()*4,hipMemcpyDeviceToHost));
 if(residual){hc(hipMemcpy(res.data(),t[1].data,res.size()*2,hipMemcpyDeviceToHost));req(res==rr,"norm residual BF16 sum mismatch");}
 int maxcode=0;double maxscale=0;for(size_t i=0;i<qr.size();++i){maxcode=std::max(maxcode,std::abs((int)codes[i]-qr[i]));req(std::abs((int)codes[i]-qr[i])<=1,"norm quant code mismatch");}
 for(size_t i=0;i<sr.size();++i){maxscale=std::max(maxscale,(double)std::abs(sc[i]-sr[i]));req(std::isfinite(sc[i])&&std::abs(sc[i]-sr[i])<=2e-5+.003*sr[i],"norm quant scale mismatch");}
 for(size_t i=qr.size();i<codes.size();++i)req(codes[i]==107,"norm code guard overwritten");for(size_t i=sr.size();i<sc.size();++i)req(std::isnan(sc[i]),"norm scale guard overwritten");
 printf("PASS norm M%d residual%d wf32%d wadd%.0f group%d code_delta=%d scale_abs=%.8g\n",m,residual,wf32,wadd,group,maxcode,maxscale);
}
void gated_gemm_test(Api& api,HMODULE dll,int m,int bits,bool group_bf16=false,int group=128){
 const int n=512,k=256,half=n/2;Weight w(n,k,bits,bits==2?15:16,256,false,group_bf16,group);
 std::vector<RadParam> p={RAD_INT("M",16),RAD_INT("N",n),RAD_INT("K",k),RAD_INT("group",group),RAD_STR("dtype","i8a8h"),RAD_STR("act","silu")};auto pw=w.store(api,2,p),ps=w.store(api,3,p);
 std::vector<int8_t> x(m*k),q(m*half+64,107),qr(m*half);std::vector<float> xs(m*k/group),sc(m*half/group+64,NAN),sr(m*half/group);std::vector<uint16_t> ob(m*half+64,0x7fc1);std::vector<double> ref(m*half);
 for(auto& v:x)v=(int8_t)((int)(rng()%255)-127);for(auto& s:xs)s=(1+rng()%13)/512.0f;
 for(int mm=0;mm<m;++mm){std::vector<float> prod(n);
  for(int r=0;r<n;++r){double sum=0;for(int g=0;g<k/128;++g){int64_t dot=0;for(int j=0;j<128;++j)dot+=(int)x[mm*k+g*128+j]*w.value(r,g*128+j);int sg=g*128/group;sum+=dot*(double)xs[mm*k/group+sg]*w.scale(r,sg);}prod[r]=fl(bf((float)sum));}
  for(int j=0;j<half;++j)ref[mm*half+j]=fl(bf((prod[j]/(1+std::exp(-prod[j])))*prod[j+half]));
  for(int g=0;g<half/group;++g){float v[256],mx=0;for(int j=0;j<group;++j)v[j]=(float)ref[mm*half+g*group+j];for(int base=0;base<group;base+=128)fwht(v+base);for(int j=0;j<group;++j)mx=std::max(mx,std::abs(v[j]));float s=mx>0?mx/127:1;sr[mm*half/group+g]=s;for(int j=0;j<group;++j)qr[mm*half+g*group+j]=(int8_t)std::clamp(std::nearbyint(v[j]/s),-127.0f,127.0f);}
 }
 Dev d;RadTensor t[]={tensor(d.put(x.size(),x.data()),RAD_I8,{m,k}),tensor(d.put(xs.size()*4,xs.data()),RAD_F32,{m,k/group}),tensor(d.put(pw.data.size(),pw.data.data()),pw.desc.dtype,{n,k}),tensor(d.put(ps.data.size(),ps.data.data()),ps.desc.dtype,{n,k/group}),tensor(d.put(q.size(),q.data()),RAD_I8,{m,half}),tensor(d.put(sc.size()*4,sc.data()),RAD_F32,{m,half/group}),tensor(d.put(ob.size()*2,ob.data()),RAD_BF16,{m,half})};
 RadArgs a{};a.t=t;a.n_t=7;a.p=p.data();a.n_p=p.size();auto fn=sym<RadLaunchFn>(dll,"r3di_gated_gemm");int64_t bytes=sym<RadScratchFn>(dll,"r3di_gated_gemm_scratch")(&a);req(bytes>0&&fn(&a,nullptr)<0,"gated GEMM missing scratch accepted");a.scratch=d.put(bytes);a.scratch_bytes=bytes-1;req(fn(&a,nullptr)<0,"gated GEMM short scratch accepted");a.scratch_bytes=bytes;
 if(m>1){p[0].ival=1;req(fn(&a,nullptr)<0,"gated GEMM mismatched scratch row count accepted");p[0].ival=m;}
 rc(fn(&a,nullptr),"gated GEMM");hc(hipDeviceSynchronize());hc(hipMemcpy(q.data(),t[4].data,q.size(),hipMemcpyDeviceToHost));hc(hipMemcpy(sc.data(),t[5].data,sc.size()*4,hipMemcpyDeviceToHost));hc(hipMemcpy(ob.data(),t[6].data,ob.size()*2,hipMemcpyDeviceToHost));compare_bf(ob,ref,.008,1e-5);
 for(size_t i=0;i<qr.size();++i)req(std::abs((int)q[i]-qr[i])<=1,"gated GEMM quant code mismatch");for(size_t i=qr.size();i<q.size();++i)req(q[i]==107,"gated GEMM code guard");for(size_t i=0;i<sr.size();++i)req(std::isfinite(sc[i])&&std::abs(sc[i]-sr[i])<2e-5+.003*sr[i],"gated GEMM scale mismatch");for(size_t i=sr.size();i<sc.size();++i)req(std::isnan(sc[i]),"gated GEMM scale guard");
 printf("PASS gated GEMM B%d M%d group%d scale=%s independent CPU pipeline\n",bits,m,group,group==256?"iq8r-fallback":(group_bf16?"bf16-group":"f32-row"));
}
void plain_bf16_test(HMODULE dll,int m,bool logits) {
 const int n=96,k=5120;std::vector<uint16_t> x(m*k),w(n*k),out(m*n+64,0x7fc1);std::vector<float> fout(m*n+64,NAN);std::vector<double> ref(m*n);
 for(auto& v:x)v=bf(((int)(rng()%129)-64)/128.0f);for(auto& v:w)v=bf(((int)(rng()%129)-64)/128.0f);
 for(int r=0;r<m;++r)for(int c=0;c<n;++c){double s=0;for(int j=0;j<k;++j)s+=(double)fl(x[r*k+j])*fl(w[c*k+j]);ref[r*n+c]=s;}
 Dev d;RadTensor t[]={tensor(d.put(x.size()*2,x.data()),RAD_BF16,{m,k}),tensor(d.put(w.size()*2,w.data()),RAD_BF16,{n,k}),tensor(logits?d.put(fout.size()*4,fout.data()):d.put(out.size()*2,out.data()),logits?RAD_F32:RAD_BF16,{m,n})};
 RadParam p[]={RAD_INT("M",m),RAD_INT(logits?"n_vocab":"N",n),RAD_INT(logits?"n_embd":"K",k),RAD_STR("dtype","bf16")};RadArgs a{};a.t=t;a.n_t=3;a.p=p;a.n_p=4;
 hipStream_t stream;hc(hipStreamCreate(&stream));rc(sym<RadLaunchFn>(dll,logits?"r3d_rad_logits_gemm_bf16":"r3d_rad_gemm_nt_bf16_tiled")(&a,(RadStream)stream),"plain BF16 device weight");hc(hipStreamSynchronize(stream));hc(hipStreamDestroy(stream));
 if(logits){hc(hipMemcpy(fout.data(),t[2].data,fout.size()*4,hipMemcpyDeviceToHost));for(size_t i=0;i<ref.size();++i)req(std::isfinite(fout[i])&&std::abs(fout[i]-ref[i])<1e-4,"plain BF16 logits numerical mismatch");for(size_t i=ref.size();i<fout.size();++i)req(std::isnan(fout[i]),"plain logits guard");}
 else {hc(hipMemcpy(out.data(),t[2].data,out.size()*2,hipMemcpyDeviceToHost));compare_bf(out,ref,.004,1e-4);}
 printf("PASS plain BF16 %s M%d N96 K5120 device-only weights, nondefault stream, guards\n",logits?"logits":"gemm",m);
}
#include "iqr_bench.inc"
#include "dflash_gpu_test.inc"
#include "fusion_gpu_test.inc"
#include "w2_bench.inc"
#include "audit_gpu_test.inc"
int main(int argc,char** argv) {
 try {
  req(argc==2||argc==3||(argc==4&&std::string(argv[1])=="--bench"),"pass IQR DLL path [--dflash] or --bench BASE CANDIDATE");hipDeviceProp_t prop{};hc(hipGetDeviceProperties(&prop,0));
  req((!strncmp(prop.gcnArchName,"gfx110",6) && prop.gcnArchName[6]>='0' && prop.gcnArchName[6]<='3'),"test requires RDNA3 gfx1100..gfx1103");
  char pci[32];hc(hipDeviceGetPCIBusId(pci,sizeof pci,0));size_t free,total;hc(hipMemGetInfo(&free,&total));printf("GPU=%s arch=%s PCI=%s free=%zu total=%zu\n",prop.name,prop.gcnArchName,pci,free,total);
  req(free>total-total/10,"GPU memory occupancy exceeds idle qualification threshold");
  if(argc==4){benchmark(argv[2],argv[3]);return 0;}
  HMODULE dll=LoadLibraryA(argv[1]);req(dll!=nullptr,"LoadLibrary IQR failed");req(sym<uint32_t(*)()>(dll,"rad_plugin_abi_version")()==RAD_ABI_VERSION,"ABI mismatch");rc(sym<int(*)()>(dll,"rad_plugin_open")(),"plugin_open");Api api(dll);
  std::string generic=argv[1];generic.replace(generic.find_last_of("/\\")+1,std::string::npos,generic_plugin);HMODULE r3d=LoadLibraryA(generic.c_str());req(r3d!=nullptr,"LoadLibrary libr3d failed");
  if(argc==3){
   if(std::string(argv[2])=="--audit"){audit_tests(api);return 0;}
   if(std::string(argv[2])=="--w2bench"){w2_benchmark(r3d);return 0;}
   if(std::string(argv[2])=="--fusionbench"){for(int m:{1,8})fusion_gated_test(api,dll,m,34816,5120,2,false,false);return 0;}
   if(std::string(argv[2])=="--iq8r"){
    for(int m:{1,2,16,17,64,65,129,256})gemm_test(api,8,0,16,m,256,false,256,256);
    for(int m:{1,65,129,256})gemm_test(api,8,0,16,m,5120,false,256,256);
    for(bool g:{false,true})for(int m:{1,17,256})quant_test(api,m,5120,g,256);
    norm_test(dll,1,false,false,0.0f,256);norm_test(dll,25,true,true,0.0f,256);norm_test(dll,256,true,false,1.0f,256);
    for(int m:{1,16})gated_gemm_test(api,dll,m,8,false,256);
    signed_logits_test(api,1,2048);signed_logits_test(api,2,256);signed_logits_test(api,17,5120);
  signed_logits_test(api,1,2048,false);signed_logits_test(api,17,5120,false);
  signed_logits_test(api,1,2048,false,130560);
    puts("IQ8R_GROUP256_NUMERICAL_PASS");return 0;
   }
   req(std::string(argv[2])=="--dflash","unknown test mode");dflash_tests(dll,r3d);return 0;
  }
  for(int m:{1,16,17,25,256})plain_bf16_test(r3d,m,false);for(int m:{1,25})plain_bf16_test(r3d,m,true);
  for(int b=2;b<=6;++b)for(int run:{256,512})for(int m:{1,2,16,17,64,65,129})gemm_test(api,b,b==2?15:16,run,m,256);
  gemm_test(api,2,15,512,256,512);gemm_test(api,3,16,256,1,5120);
  gemm_test(api,2,15,512,65,5120);gemm_test(api,4,16,256,129,5120);
  for(int run:{256,512})for(int m:{1,2,16,17,64,65,129,256})gemm_test(api,5,16,run,m,256,true);
  gemm_test(api,5,16,256,1,5120,true);gemm_test(api,5,16,256,65,5120,true);
  for(int m:{1,2,16,17,64,65,129,256})gemm_test(api,8,0,16,m,256,false,256,256);
  for(int m:{1,65,129,256})gemm_test(api,8,0,16,m,5120,false,256,256);
  for(int bits:{3,4})for(int m:{1,16,65,129})gemm_test(api,bits,16,1024,m,256);
  for(bool g:{false,true})for(int m:{1,17,256})quant_test(api,m,5120,g);
  for(bool g:{false,true})for(int m:{1,17,256})quant_test(api,m,5120,g,256);
  for(int bits:{2,3,4})embed_test(api,bits);
  for(int m:{1,2,7,8,16,17,32,33,48,49,64,65})vocab_test(api,m,256);
  vocab_test(api,8,5120);
  for(int m:{1,65,256}) {
   for(const char* mode:{"neox","gptj","mrope","imrope"})rope_test(dll,m,mode,false);
   for(const char* mode:{"mrope","imrope","axial"})rope_test(dll,m,mode,true);
  }
  for(bool i64:{false,true})for(bool b:{false,true})rope_table_test(dll,i64,b);
  for(int m:{1,25,256})for(bool r:{false,true})for(bool w:{false,true})for(float add:{0.0f,1.0f})norm_test(dll,m,r,w,add);
  norm_test(dll,1,false,false,0.0f,256);norm_test(dll,25,true,true,0.0f,256);norm_test(dll,256,true,false,1.0f,256);
  for(int m:{1,16})for(int b:{2,3,4})gated_gemm_test(api,dll,m,b);
  for(int m:{1,16})gated_gemm_test(api,dll,m,5,true);
  for(int m:{1,16})gated_gemm_test(api,dll,m,8,false,256);
  signed_logits_test(api,1,2048);signed_logits_test(api,2,256);signed_logits_test(api,17,5120);
  signed_logits_test(api,1,2048,false);signed_logits_test(api,17,5120,false);
  signed_logits_test(api,1,2048,false,130560);
  fusion_tests(api,dll,r3d);
  puts("IQR_GPU_QUALIFICATION_PASS");return 0;
 }catch(const std::exception& e){fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}

