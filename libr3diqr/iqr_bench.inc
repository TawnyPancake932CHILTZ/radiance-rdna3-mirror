// Same device buffers, stream and packed weights; interleaved baseline/candidate
// launches measured by HIP events. Large shapes are compared numerically as well
// as the independent canonical-trellis reference in the ordinary test suite.
void benchmark(const char* baseline,const char* candidate){
 HMODULE handles[2]={LoadLibraryA(baseline),LoadLibraryA(candidate)};
 req(handles[0]&&handles[1],"benchmark DLL load");
 for(auto h:handles)rc(sym<int(*)()>(h,"rad_plugin_open")(),"benchmark plugin_open");
 Api api[2]={Api(handles[0]),Api(handles[1])};
 hipStream_t stream;hc(hipStreamCreate(&stream));hipEvent_t start,stop;
 hc(hipEventCreate(&start));hc(hipEventCreate(&stop));
 for(int bits:{2,4}){
  const int n=5120,k=5120;Weight w(n,k,bits,bits==2?15:16,512);
  for(int m:{1,16,256}){
   std::vector<RadParam> p={RAD_INT("M",m),RAD_INT("N",n),RAD_INT("K",k),RAD_INT("group",128),RAD_STR("dtype","i8a8h")};
   auto pw=w.store(api[0],2,p),ps=w.store(api[0],3,p);
   std::vector<int8_t> x(m*k);std::vector<float> xs(m*k/128);
   for(auto& v:x)v=int8_t(int(rng()%255)-127);for(auto& v:xs)v=(1+rng()%13)/512.0f;
   Dev dev;RadTensor t[]={tensor(dev.put(x.size(),x.data()),RAD_I8,{m,k}),tensor(dev.put(xs.size()*4,xs.data()),RAD_F32,{m,k/128}),
    tensor(dev.put(pw.data.size(),pw.data.data()),pw.desc.dtype,{n,k}),tensor(dev.put(ps.data.size(),ps.data.data()),ps.desc.dtype,{n,k/128}),
    tensor(dev.put((size_t)m*n*2),RAD_BF16,{m,n})};
   RadArgs args[2]{};std::vector<uint16_t> output[2];
   for(int id=0;id<2;++id){
    auto& a=args[id];a.t=t;a.n_t=5;a.p=p.data();a.n_p=p.size();
    if(api[id].gemm_scratch){a.scratch_bytes=api[id].gemm_scratch(&a);if(a.scratch_bytes)a.scratch=dev.put(a.scratch_bytes);}
    for(int i=0;i<2;++i)rc(api[id].gemm(&a,(RadStream)stream),"benchmark warmup");hc(hipStreamSynchronize(stream));
    output[id].resize(m*n);hc(hipMemcpy(output[id].data(),t[4].data,(size_t)m*n*2,hipMemcpyDeviceToHost));
   }
   double err=0,norm=0,maxabs=0;
   for(size_t i=0;i<output[0].size();++i){double a=fl(output[0][i]),b=fl(output[1][i]);req(std::isfinite(b),"benchmark nonfinite");err+=(a-b)*(a-b);norm+=a*a;maxabs=std::max(maxabs,std::abs(a-b));}
   double rel=std::sqrt(err/std::max(norm,1e-30));req(rel<.004,"large-shape candidate disagrees with baseline");
   std::vector<float> times[2];
   for(int round=0;round<7;++round)for(int turn=0;turn<2;++turn){int id=(round+turn)%2;
    hc(hipEventRecord(start,stream));for(int i=0;i<3;++i)rc(api[id].gemm(&args[id],(RadStream)stream),"benchmark launch");
    hc(hipEventRecord(stop,stream));hc(hipEventSynchronize(stop));float ms;hc(hipEventElapsedTime(&ms,start,stop));times[id].push_back(ms/3);
   }
   for(auto& v:times)std::sort(v.begin(),v.end());
   printf("BENCH B%d M%d N%d K%d baseline_ms=%.6f candidate_ms=%.6f speedup=%.3f rel_l2=%.8g max_abs=%.8g scratch_bytes=%lld\n",
    bits,m,n,k,times[0][3],times[1][3],times[0][3]/times[1][3],rel,maxabs,(long long)args[1].scratch_bytes);fflush(stdout);
  }
 }
 hc(hipEventDestroy(start));hc(hipEventDestroy(stop));hc(hipStreamDestroy(stream));
 puts("IQR_BENCH_PASS");
}
