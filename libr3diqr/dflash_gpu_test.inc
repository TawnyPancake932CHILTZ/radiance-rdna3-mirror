// Independent CPU fixtures for newly enabled DFlash2 kernel math.
#include "rad_planes.h"
void dflash_conv_test(HMODULE dll,int m,int block,int half){
 const int h=5120,ng=h/16,pitch=4*ng;
 std::vector<uint16_t> x(m*h),d(m*pitch),base(4*h),out(m*h+32,0x7fc1);
 for(auto* v:{&x,&d,&base})for(auto& z:*v)z=bf((int(rng()%255)-127)/128.0f);
 std::vector<double> ref(m*h);
 for(int t=0;t<m;++t)for(int j=0;j<h;++j){float a=(fl(base[half*2*h+j])+fl(d[t*pitch+half*2*ng+j/16]))*fl(x[t*h+j]);
  if(t%block)a+=(fl(base[half*2*h+h+j])+fl(d[t*pitch+half*2*ng+ng+j/16]))*fl(x[(t-1)*h+j]);ref[t*h+j]=a;}
 Dev dev;auto dp=(uint16_t*)dev.put(d.size()*2,d.data());auto bp=(uint16_t*)dev.put(base.size()*2,base.data());
 RadTensor ts[]={tensor(dev.put(x.size()*2,x.data()),RAD_BF16,{m,h}),tensor(dp+half*2*ng,RAD_BF16,{m,2*ng}),
  tensor(bp+half*2*h,RAD_BF16,{1,2,h}),tensor(dev.put(out.size()*2,out.data()),RAD_BF16,{m,h})};ts[1].stride[0]=pitch;
 RadParam p[]={RAD_INT("T",m),RAD_INT("hidden_size",h),RAD_INT("taps",2),RAD_INT("group_size",16),RAD_INT("NG",ng),RAD_INT("block_size",block),RAD_STR("dtype","bf16")};
 RadArgs a{};a.t=ts;a.n_t=4;a.p=p;a.n_p=7;
 auto fn=sym<RadLaunchFn>(dll,"r3di_dflash_conv");hipStream_t stream;hc(hipStreamCreate(&stream));
 for(int i=0;i<3;++i)rc(fn(&a,(RadStream)stream),"dflash conv");hc(hipStreamSynchronize(stream));hc(hipStreamDestroy(stream));
 hc(hipMemcpy(out.data(),ts[3].data,out.size()*2,hipMemcpyDeviceToHost));
 for(size_t i=0;i<ref.size();++i)req(out[i]==bf(float(ref[i])),"dflash conv CPU result mismatch");
 for(size_t i=ref.size();i<out.size();++i)req(out[i]==0x7fc1,"dflash conv output guard");
 auto saved=ts[3].data;ts[3].data=ts[0].data;req(fn(&a,nullptr)==RAD_E_INVAL,"dflash conv alias accepted");ts[3].data=saved;
 p[5].ival=3;req(fn(&a,nullptr)==RAD_E_SHAPE,"dflash conv non-power block accepted");
 printf("PASS dflash conv M%d block%d half%d exact CPU, pitched coefficient, guard, nondefault stream\n",m,block,half);
}
void dflash_mx_test(HMODULE dll,int m,int k,int impl){
 const int n=128;float mag[]={0,.5f,1,1.5f,2,3,4,6};
 std::vector<uint8_t>x(m*k),w(n*k/2),e(n*k/32);std::vector<float> sc(m*k/128);
 for(auto& v:x)v=uint8_t(16+rng()%80)|((rng()&1)?128:0);
 for(auto& v:w)v=rng()&255;for(auto& v:e)v=123+rng()%7;for(auto& v:sc)v=std::ldexp(1.0f,-5-int(rng()%3));
 std::vector<double>ref(m*n);std::vector<uint16_t>out(m*n+32,0x7fc1);
 for(int i=0;i<m;++i)for(int j=0;j<n;++j){double sum=0;for(int q=0;q<k;++q){unsigned code=(w[(j*k+q)/2]>>(4*(q&1)))&15;
  sum+=double(fp8(x[i*k+q]))*sc[i*(k/128)+q/128]*mag[code&7]*((code&8)?-1:1)*std::ldexp(1.0,int(e[j*(k/32)+q/32])-127);}ref[i*n+j]=sum;}
 Dev dev;RadTensor t[]={tensor(dev.put(x.size(),x.data()),RAD_F8E4M3,{m,k}),tensor(dev.put(sc.size()*4,sc.data()),RAD_F32,{m,k/128}),
  tensor(dev.put(w.size(),w.data()),RAD_FP4E2M1,{n,k}),tensor(dev.put(e.size(),e.data()),RAD_E8M0,{n,k/32}),
  tensor(dev.put(out.size()*2,out.data()),RAD_BF16,{m,n})};
 RadParam p[]={RAD_INT("M",m),RAD_INT("N",n),RAD_INT("K",k),RAD_INT("group",128),RAD_STR("dtype","mxfp4a8"),RAD_INT("impl",impl)};
 RadArgs a{};a.t=t;a.n_t=5;a.p=p;a.n_p=6;
 auto fn=sym<RadLaunchFn>(dll,m<=16?"r3d_rad_gemm_nt_q_mxfp4a8_m16":"r3d_rad_gemm_nt_q_mxfp4a8_tiled");
 hipStream_t stream;hc(hipStreamCreate(&stream));rc(fn(&a,(RadStream)stream),"draft MXFP4 GEMM");hc(hipStreamSynchronize(stream));hc(hipStreamDestroy(stream));
 hc(hipMemcpy(out.data(),t[4].data,out.size()*2,hipMemcpyDeviceToHost));compare_bf(out,ref,.004,1e-4);
 printf("PASS draft MXFP4 M%d N%d K%d impl%d CPU reference\n",m,n,k,impl);
}
void dflash_select_test(HMODULE dll,int steps,bool hidden){
 const int m=2,nv=101,k=16,r=256,rows=m*steps;
 std::vector<int32_t>cand(rows*k),anc={7,19},got(m*steps+16,-999),ref(m*steps);
 std::vector<float>un(rows*k);std::vector<uint16_t>hp(rows*r),pred(nv*r),succ(nv*r);
 for(auto& v:cand)v=rng()%nv;for(auto& v:un)v=(int(rng()%255)-127)/64.0f;
 for(auto* vec:{&hp,&pred,&succ})for(auto& v:*vec)v=bf((int(rng()%255)-127)/128.0f);
 for(int s=0;s<m;++s){int prev=anc[s];for(int step=0;step<steps;++step){int row=s*steps+step,best=0;float bs=-INFINITY;
  for(int j=0;j<k;++j){int id=cand[row*k+j];float score=un[row*k+j];for(int q=0;q<r;++q){float a=fl(pred[prev*r+q])*(hidden?fl(hp[row*r+q]):1.0f);score+=a*fl(succ[id*r+q]);}if(score>bs){bs=score;best=j;}}
  prev=ref[row]=cand[row*k+best];}}
 Dev dev;RadTensor t[]={tensor(dev.put(cand.size()*4,cand.data()),RAD_I32,{rows,k}),tensor(dev.put(un.size()*4,un.data()),RAD_F32,{rows,k}),
  tensor(hidden?dev.put(hp.size()*2,hp.data()):nullptr,RAD_BF16,{rows,r}),tensor(dev.put(anc.size()*4,anc.data()),RAD_I32,{m}),
  tensor(dev.put(pred.size()*2,pred.data()),RAD_BF16,{nv,r}),tensor(dev.put(succ.size()*2,succ.data()),RAD_BF16,{nv,r}),
  tensor(dev.put(got.size()*4,got.data()),RAD_I32,{m,steps})};
 RadParam p[]={RAD_INT("M",m),RAD_INT("steps",steps),RAD_INT("top_k",k),RAD_INT("rank",r),RAD_INT("n_vocab",nv),RAD_STR("dtype","bf16")};
 RadArgs a{};a.t=t;a.n_t=7;a.p=p;a.n_p=6;hipStream_t stream;hc(hipStreamCreate(&stream));
 rc(sym<RadLaunchFn>(dll,"r3d_rad_dflash_select")(&a,(RadStream)stream),"draft selector");hc(hipStreamSynchronize(stream));hc(hipStreamDestroy(stream));
 hc(hipMemcpy(got.data(),t[6].data,got.size()*4,hipMemcpyDeviceToHost));
 for(size_t i=0;i<ref.size();++i)req(got[i]==ref[i],"draft selector CPU mismatch");
 for(size_t i=ref.size();i<got.size();++i)req(got[i]==-999,"draft selector guard");
 printf("PASS draft selector steps%d hidden%d exact CPU chain, guard, nondefault stream\n",steps,hidden);
}
void dflash_head_test(HMODULE dll,int m,bool logical,int n=64,int k=5120){
 const int g=k/128;
 std::vector<int8_t>x(m*k);std::vector<uint8_t>w(n*k/4),z(n*g);std::vector<uint16_t>sc(n*g),out(m*n+32,0x7fc1);
 std::vector<float>as(m),sum(g*16),sf(n*g);std::vector<double>ref(m*n);
 for(auto& v:x)v=int(rng()%255)-127;for(auto& v:w)v=rng()&255;for(auto& v:z)v=rng()%4;
 for(int i=0;i<n*g;++i){sf[i]=std::ldexp(1.0f,-4-int(rng()%5));sc[i]=rad_f32_to_f16(sf[i]);}
 for(auto& v:as)v=(1+rng()%19)/1731.0f;
 auto pos=[](int q){return(q&~12)|((q&4)<<1)|((q&8)>>1);};
 for(int i=0;i<m;++i)for(int q=0;q<k;++q)sum[(q/128)*16+i]+=x[i*k+pos(q)];
 std::vector<uint16_t> exact(m*n);
 for(int i=0;i<m;++i)for(int j=0;j<n;++j){float acc=0;for(int gg=0;gg<g;++gg){int dot=0;
  for(int q=gg*128;q<(gg+1)*128;++q){int code=(w[(j*k+q)/4]>>(2*(q&3)))&3;dot+=int(x[i*k+pos(q)])*code;}
  float sub=float(dot)-float(z[j*g+gg])*sum[gg*16+i];acc+=(sub*as[i])*sf[j*g+gg];}
  exact[i*n+j]=bf(acc);ref[i*n+j]=acc;}
 RadEncoding enc{};rad_enc_copy_str(enc.scheme,"affine");enc.n_planes=3;
 const char* roles[]={"codes","scale","zero"};uint32_t dt[]={RAD_U2,RAD_F16,RAD_U8};
 for(int i=0;i<3;++i){rad_enc_copy_str(enc.plane[i].role,roles[i]);enc.plane[i].dtype=dt[i];enc.plane[i].kind=RAD_PLANE_TILED;enc.plane[i].block[0]=1;enc.plane[i].block[1]=i?128:1;}
 int sel[]={1,2};RadTensor planes[]={tensor(sc.data(),RAD_F16,{n,g}),tensor(z.data(),RAD_U8,{n,g})};RadPlanesEntry entries[2];
 int64_t bytes=rad_planes_plan(&enc,sel,planes,2,entries);req(bytes>0,"draft head joined plan");std::vector<uint8_t>joined(bytes);
 rc(rad_planes_relayout(&enc,sel,planes,2,joined.data(),bytes),"draft head relayout");
 Dev dev;RadTensor t[]={tensor(dev.put(x.size(),x.data()),RAD_I8,{m,k}),tensor(dev.put(as.size()*4,as.data()),RAD_F32,{m}),
  tensor(dev.put(w.size(),w.data()),RAD_U2,{n,k}),tensor(dev.put(joined.size(),joined.data()),RAD_U8,{bytes}),
  tensor(dev.put(out.size()*2,out.data()),RAD_BF16,{m,n}),tensor(dev.put(sum.size()*4,sum.data()),RAD_F32,{g,16})};
 if(logical)t[3]=tensor(t[3].data,RAD_F16,{n,k}); // actual engine's declared view, not stored byte shape
 RadParam p[]={RAD_INT("M",m),RAD_INT("N",n),RAD_INT("K",k),RAD_INT("group",128),RAD_STR("dtype","w2a8")};
 RadArgs a{};a.t=t;a.n_t=6;a.p=p;a.n_p=5;hipStream_t stream;hc(hipStreamCreate(&stream));
 auto saved=t[3];t[3]=tensor(t[3].data,RAD_F16,{n,k+1});
 req(sym<RadLaunchFn>(dll,"r3d_rad_gemm_nt_q_w2a8")(&a,(RadStream)stream)<0,"draft head wrong logical view accepted");
 t[3]=tensor(saved.data,RAD_U8,{bytes-1});
 req(sym<RadLaunchFn>(dll,"r3d_rad_gemm_nt_q_w2a8")(&a,(RadStream)stream)<0,"draft head short stored view accepted");t[3]=saved;
 rc(sym<RadLaunchFn>(dll,"r3d_rad_gemm_nt_q_w2a8")(&a,(RadStream)stream),"draft U2 head");hc(hipStreamSynchronize(stream));hc(hipStreamDestroy(stream));
 hc(hipMemcpy(out.data(),t[4].data,out.size()*2,hipMemcpyDeviceToHost));compare_bf(out,ref,.007,.0003);req(std::equal(exact.begin(),exact.end(),out.begin()),"U2 WMMA differs from reference-order CPU bytes");
 printf("PASS draft U2 head M%d N%d K%d logical_view%d exact CPU bytes, device-only metadata, invalid views, guard\n",m,n,k,logical);
}
void dflash_state_test(HMODULE dll,int heads,int fp16,int accepted){
 const int width=128*128,slot=heads*width,fstr=648,mark=16*fstr;
 const int count=2*slot+32;
 std::vector<float> input(count,0);std::vector<uint16_t> halves(count);
 for(int i=0;i<slot;++i)input[i]=(int(rng()%255)-127)/4096.0f;
 for(int h=0;h<heads;++h){int base=slot+h*width;
  for(int t=0;t<16;++t){int f=base+t*fstr;
   for(int k=0;k<128;++k){float v=(int(rng()%127)-63)/1024.0f;for(int g=0;g<4;++g)input[f+g*128+k]=v;}
   for(int v=0;v<128;++v)input[f+512+v]=(int(rng()%127)-63)/512.0f;
   for(int g=0;g<4;++g){input[f+640+2*g]=-.03125f*(1+t%3);input[f+641+2*g]=.125f*(1+t%4);}
  }input[base+mark]=2;
 }
 for(int i=2*slot;i<count;++i)input[i]=17;
 if(fp16)for(int i=0;i<count;++i){halves[i]=rad_f32_to_f16(input[i]);input[i]=rad_f16_to_f32(halves[i]);}
 std::vector<double> ref(input.begin(),input.begin()+slot);
 for(int h=0;h<heads;++h)for(int v=0;v<128;++v)for(int t=0;t<accepted;++t){
  int f=slot+h*width+t*fstr,g=v/32;double decay=std::exp(double(input[f+640+2*g])),dot=0;
  for(int k=0;k<128;++k){auto& x=ref[h*width+v*128+k];x*=decay;dot+=x*input[f+g*128+k];}
  double delta=(input[f+512+v]-dot)*input[f+641+2*g];
  for(int k=0;k<128;++k)ref[h*width+v*128+k]+=delta*input[f+g*128+k];
 }
 Dev dev;void* state=dev.put(count*(fp16?2:4),fp16?(void*)halves.data():(void*)input.data());
 auto fn=sym<int(*)(void*,int,int,int)>(dll,"rad_gdn_materialize_v1");
 req(fn(state,heads,fp16,17)!=0,"materializer accepted invalid prefix");
 rc(fn(state,heads,fp16,accepted),"accepted GDN state materialization");
 std::vector<float> got(count);if(fp16){hc(hipMemcpy(halves.data(),state,count*2,hipMemcpyDeviceToHost));for(int i=0;i<count;++i)got[i]=rad_f16_to_f32(halves[i]);}
 else hc(hipMemcpy(got.data(),state,count*4,hipMemcpyDeviceToHost));
 double maxerr=0;for(int i=0;i<slot;++i){double err=std::abs(got[i]-ref[i]);maxerr=std::max(maxerr,err);
  req(std::isfinite(got[i]) && err<(fp16?2e-6:2e-7)+(fp16?6e-4:1e-5)*std::abs(ref[i]),"accepted-state CPU mismatch");}
 for(int i=slot;i<count;++i)if(i<2*slot && (i-slot)%width==mark)req(got[i]==3,"materializer marker");else req(got[i]==input[i],"materializer factor or guard overwritten");
 printf("PASS GDN accepted-state heads%d fp16%d prefix%d independent CPU max_abs=%g\n",heads,fp16,accepted,maxerr);
}
void dflash_tests(HMODULE dll,HMODULE r3d){
 for(int m:{1,8,17})for(int block:{2,4,8})for(int half:{0,1})dflash_conv_test(dll,m,block,half);
 for(int m:{1,8,65})for(int k:{256,5120})dflash_mx_test(r3d,m,k,0);
 for(int steps:{1,3,7})for(bool hidden:{false,true})dflash_select_test(r3d,steps,hidden);
 for(int m:{1,2,3,7,8,16})for(bool logical:{false,true})dflash_head_test(r3d,m,logical);
 for(int n:{1,15,16,17,63,65,127})for(int m:{1,8})dflash_head_test(r3d,m,true,n,128);
 for(int h:{1,3})for(int fp16:{0,1})for(int accepted:{0,1,4,8,16})dflash_state_test(r3d,h,fp16,accepted);
 puts("DFLASH_GPU_QUALIFICATION_PASS");
}
