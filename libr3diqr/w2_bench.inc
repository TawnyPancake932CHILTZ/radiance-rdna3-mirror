void w2_benchmark(HMODULE dll) {
    using Raw=int(*)(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int,int,int,int,int,int,int,int64_t);
    Raw fn[]={sym<Raw>(dll,"r3d_gemm_nt_q_w2a8_dot2"),sym<Raw>(dll,"r3d_gemm_nt_q_w2a8")};
    const int N=248320,K=5120,G=K/128;
    std::vector<uint8_t> w((size_t)N*K/4),z(N*G);std::vector<uint16_t> scales(N*G);
    for(auto& v:w)v=uint8_t(rng());for(auto& v:z)v=rng()%4;
    for(auto& v:scales)v=rad_f32_to_f16((1+rng()%7)/256.0f);
    RadEncoding enc{};rad_enc_copy_str(enc.scheme,"affine");enc.n_planes=3;
    const char* roles[]={"codes","scale","zero"};uint32_t dt[]={RAD_U2,RAD_F16,RAD_U8};
    for(int i=0;i<3;++i){rad_enc_copy_str(enc.plane[i].role,roles[i]);enc.plane[i].dtype=dt[i];enc.plane[i].kind=RAD_PLANE_TILED;enc.plane[i].block[0]=1;enc.plane[i].block[1]=i?128:1;}
    int sel[]={1,2};RadTensor planes[]={tensor(scales.data(),RAD_F16,{N,G}),tensor(z.data(),RAD_U8,{N,G})};RadPlanesEntry ent[2];
    int64_t bytes=rad_planes_plan(&enc,sel,planes,2,ent);req(bytes>0,"bench U2 plan");std::vector<uint8_t> joined(bytes);
    rc(rad_planes_relayout(&enc,sel,planes,2,joined.data(),bytes),"bench U2 planes");
    Dev d;auto dw=d.put(w.size(),w.data()),ds=d.put(joined.size(),joined.data());
    hipStream_t stream;hc(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    hipEvent_t begin,end;hc(hipEventCreate(&begin));hc(hipEventCreate(&end));
    for(int M:{1,8,16}){
        std::vector<int8_t> x(M*K);std::vector<float> as(M,1.0f/128),sum(G*16);
        for(auto& v:x)v=int(rng()%255)-127;
        for(int m=0;m<M;++m)for(int k=0;k<K;++k)sum[k/128*16+m]+=x[m*K+((k&~12)|((k&4)<<1)|((k&8)>>1))];
        Dev a;auto dx=a.put(x.size(),x.data()),da=a.put(as.size()*4,as.data()),du=a.put(sum.size()*4,sum.data()),dy=a.put((size_t)M*N*2);
        // Dev::put zeroes dy on the default stream. A nonblocking test stream
        // must not race that memset and have its first measured output erased.
        hc(hipDeviceSynchronize());
        auto launch=[&](int i){rc(fn[i]((int64_t)dx,(int64_t)da,(int64_t)dw,(int64_t)ds,(int64_t)du,(int64_t)dy,M,N,K,128,K,N,0,(int64_t)stream),"U2 bench");};
        std::vector<uint16_t> old(M*N),now(M*N);
        for(int i=0;i<2;++i){for(int rep=0;rep<4;++rep)launch(i);hc(hipStreamSynchronize(stream));hc(hipMemcpy((i?now:old).data(),dy,(size_t)M*N*2,hipMemcpyDeviceToHost));}
        double err=0,norm=0;size_t differences=0;
        for(size_t i=0;i<old.size();++i){double v=fl(old[i]),u=fl(now[i]);req(std::isfinite(u),"U2 bench nonfinite");err+=(v-u)*(v-u);norm+=v*v;differences+=old[i]!=now[i];}
        printf("W2_COMPARE M%d rel=%.9g differences=%zu norm=%.9g error=%.9g first_old=%g first_new=%g\n",M,std::sqrt(err/std::max(norm,1e-30)),differences,norm,err,fl(old[0]),fl(now[0]));
        req(std::sqrt(err/std::max(norm,1e-30))<.007,"U2 large shape disagreement");
        for(int m=0;m<M;++m)for(int r=0;r<32;++r){
            int n=(int)((int64_t)r*(N-1)/31);float expected=0;
            for(int g=0;g<G;++g){int dot=0;for(int k=g*128;k<(g+1)*128;++k){
                int pos=(k&~12)|((k&4)<<1)|((k&8)>>1);
                dot+=int(x[m*K+pos])*((w[(size_t)n*K/4+k/4]>>(2*(k&3)))&3);}
                float sub=float(dot)-float(z[n*G+g])*sum[g*16+m];
                expected+=(sub*as[m])*rad_f16_to_f32(scales[n*G+g]);}
            if(now[(size_t)m*N+n]!=bf(expected))printf("W2_SAMPLE row%d col%d old%g new%g expected%g\n",m,n,fl(old[(size_t)m*N+n]),fl(now[(size_t)m*N+n]),fl(bf(expected)));
            req(now[(size_t)m*N+n]==bf(expected),"U2 full-vocab sampled CPU mismatch");
        }
        std::vector<float> timings[2];
        for(int rep=0;rep<7;++rep)for(int turn=0;turn<2;++turn){int i=(rep+turn)&1;
            hc(hipEventRecord(begin,stream));for(int k=0;k<8;++k)launch(i);hc(hipEventRecord(end,stream));hc(hipEventSynchronize(end));float ms;hc(hipEventElapsedTime(&ms,begin,end));timings[i].push_back(ms/8);}
        for(auto& t:timings)std::sort(t.begin(),t.end());
        printf("W2_BENCH M%d N%d K%d dot2_ms=%.6f wmma_ms=%.6f speedup=%.4f different_bf16=%zu relative_l2=%.9g\n",M,N,K,timings[0][3],timings[1][3],timings[0][3]/timings[1][3],differences,std::sqrt(err/std::max(norm,1e-30)));fflush(stdout);
    }
    hc(hipEventDestroy(begin));hc(hipEventDestroy(end));hc(hipStreamDestroy(stream));
    puts("W2_BENCH_PASS");
}
