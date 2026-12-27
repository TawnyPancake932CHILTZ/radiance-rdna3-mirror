// Compare fused paths with their previously qualified unfused compositions.
// Repetition, independent streams, graph replay, optional BF16 output and padded
// row strides exercise the arrival protocol and the engine's band-M contract.
void fusion_gated_test(Api& api,HMODULE dll,int m,int n,int k,int bits,bool sigmoid,bool has_y) {
    Weight w(n,k,bits,bits==2?15:16,512);
    std::vector<RadParam> p={RAD_INT("M",16),RAD_INT("N",n),RAD_INT("K",k),RAD_INT("group",128),RAD_STR("dtype","i8a8h"),RAD_STR("act",sigmoid?"sigmoid":"silu")};
    auto pw=w.store(api,2,p),ps=w.store(api,3,p);
    const int h=n/2,xld=k+16,xsld=k/128+4,qld=h+16,sld=h/128+4,yld=h+8;
    std::vector<int8_t> x(m*xld),q(m*qld+64,107);
    std::vector<float> xs(m*xsld,0),sc(m*sld+64,-9.0f);
    std::vector<uint16_t> ob(m*yld+64,0x7fc1);
    for(auto& v:x)v=(int8_t)((int)(rng()%255)-127);
    for(auto& v:xs)v=(1+rng()%13)/512.0f;
    std::fill(x.begin(),x.begin()+k,0); // exercises the zero scale convention
    Dev d;
    RadTensor common[]={tensor(d.put(x.size(),x.data()),RAD_I8,{m,k}),tensor(d.put(xs.size()*4,xs.data()),RAD_F32,{m,k/128}),
        tensor(d.put(pw.data.size(),pw.data.data()),pw.desc.dtype,{n,k}),tensor(d.put(ps.data.size(),ps.data.data()),ps.desc.dtype,{n,k/128})};
    common[0].stride[0]=xld;common[1].stride[0]=xsld;
    RadTensor t[3][7]{};RadArgs args[3]{};
    auto fused=sym<RadLaunchFn>(dll,"r3di_gated_gemm"),plain=sym<RadLaunchFn>(dll,"r3di_gated_gemm_fallback");
    for(int i=0;i<3;++i){
        std::copy(common,common+4,t[i]);
        t[i][4]=tensor(d.put(q.size(),q.data()),RAD_I8,{m,h});t[i][4].stride[0]=qld;
        t[i][5]=tensor(d.put(sc.size()*4,sc.data()),RAD_F32,{m,h/128});t[i][5].stride[0]=sld;
        if(has_y){t[i][6]=tensor(d.put(ob.size()*2,ob.data()),RAD_BF16,{m,h});t[i][6].stride[0]=yld;}
        auto& a=args[i];a.t=t[i];a.n_t=7;a.p=p.data();a.n_p=p.size();
        a.scratch_bytes=sym<RadScratchFn>(dll,"r3di_gated_gemm_scratch")(&a);a.scratch=d.put(a.scratch_bytes);
    }
    hipStream_t streams[2];for(auto& s:streams)hc(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
    rc(plain(args,nullptr),"gated reference");hc(hipDeviceSynchronize());
    // Warm allocations before capture, then overlap independent outputs.
    for(int i=0;i<2;++i)rc(fused(&args[i+1],(RadStream)streams[i]),"gated warmup");
    for(auto s:streams)hc(hipStreamSynchronize(s));
    for(int rep=0;rep<32;++rep)for(int i=0;i<2;++i)rc(fused(&args[i+1],(RadStream)streams[i]),"gated repeated");
    for(auto s:streams)hc(hipStreamSynchronize(s));
    hipGraph_t graph;hipGraphExec_t executable;
    hc(hipStreamBeginCapture(streams[0],hipStreamCaptureModeThreadLocal));
    rc(fused(&args[1],(RadStream)streams[0]),"gated capture");
    hc(hipStreamEndCapture(streams[0],&graph));hc(hipGraphInstantiate(&executable,graph,nullptr,nullptr,0));
    for(int i=0;i<8;++i)hc(hipGraphLaunch(executable,streams[0]));
    hc(hipStreamSynchronize(streams[0]));hc(hipGraphExecDestroy(executable));hc(hipGraphDestroy(graph));
    for(int slot=4;slot<=6;++slot){
        if(slot==6&&!has_y)continue;
        size_t bytes=slot==4?q.size():slot==5?sc.size()*4:ob.size()*2;
        std::vector<uint8_t> expected(bytes),actual(bytes);
        hc(hipMemcpy(expected.data(),t[0][slot].data,bytes,hipMemcpyDeviceToHost));
        for(int i=1;i<3;++i){hc(hipMemcpy(actual.data(),t[i][slot].data,bytes,hipMemcpyDeviceToHost));req(actual==expected,"fused gate differs from unfused bytes/padding");}
    }
    if(n>4096) {
        hipEvent_t begin,end;hc(hipEventCreate(&begin));hc(hipEventCreate(&end));
        std::vector<float> timings[2];RadLaunchFn fn[]={plain,fused};
        for(int rep=0;rep<7;++rep)for(int turn=0;turn<2;++turn){int i=(rep+turn)&1;
            hc(hipEventRecord(begin,streams[0]));for(int j=0;j<8;++j)rc(fn[i](&args[1],(RadStream)streams[0]),"gate bench");
            hc(hipEventRecord(end,streams[0]));hc(hipEventSynchronize(end));float ms;hc(hipEventElapsedTime(&ms,begin,end));timings[i].push_back(ms/8);}
        for(auto& v:timings)std::sort(v.begin(),v.end());
        printf("FUSION_BENCH M%d N%d K%d unfused_ms=%.6f fused_ms=%.6f speedup=%.4f\n",m,n,k,timings[0][3],timings[1][3],timings[0][3]/timings[1][3]);fflush(stdout);
        hc(hipEventDestroy(begin));hc(hipEventDestroy(end));
    }
    for(auto s:streams)hc(hipStreamDestroy(s));
    for(int i=1;i<3;++i)sym<void(*)(const void*,int64_t)>(dll,"rad_plugin_freed")(t[i][4].data,q.size());
    printf("PASS fused gate B%d M%d N%d K%d sigmoid%d optional%d exact bytes, pitch, streams, graph\n",bits,m,n,k,sigmoid,has_y);
}

void fusion_gdn_test(Api& api,HMODULE dll,int m,bool anchor,int group=128) {
    constexpr int H=4,Hg=2,K=128,V=128,C=2*Hg*K+H*V,SL=10,COLS=8;
    req((group==128||group==256)&&H*V%group==0,"invalid GDN test group");
    Dev d;
    auto random_bf=[](int n){std::vector<uint16_t> v(n);for(auto& z:v)z=bf(((int)(rng()%257)-128)/256.0f);return v;};
    auto in=random_bf(m*(C+H*V)),ab=random_bf(m*H*2),cw=random_bf(C*4),cs=random_bf(C*SL);
    std::vector<float> state(COLS*H*V*K,0.0f),alog(H,-2.0f),dtb(H,-1.0f),nw(V,1.0f);
    std::vector<uint16_t> out(m*H*V+64,0x7fc1);
    std::vector<int8_t> codes(m*H*V+64,107);std::vector<float> scales(m*(H*V/group)+64,-9.0f);
    int ci=0,na=1,cu[2]={0,m},si[COLS];for(int i=0;i<COLS;++i)si[i]=i;
    auto dx=(uint16_t*)d.put(in.size()*2,in.data()),da=(uint16_t*)d.put(ab.size()*2,ab.data());
    auto x=tensor(dx,RAD_BF16,{m,C});x.stride[0]=C+H*V;
    auto z=tensor(dx+C,RAD_BF16,{m,H*V});z.stride[0]=C+H*V;
    auto a=tensor(da,RAD_BF16,{m,H});a.stride[0]=H*2;
    auto b=tensor(da+H,RAD_BF16,{m,H});b.stride[0]=H*2;
    RadTensor t[2][18]{};
    t[0][0]=x;t[0][1]=tensor(d.put(cw.size()*2,cw.data()),RAD_BF16,{C,4});
    t[0][4]=tensor(d.put(4,&ci),RAD_I32,{1});t[0][5]=a;t[0][6]=b;
    t[0][7]=tensor(d.put(H*4,alog.data()),RAD_F32,{H});t[0][8]=tensor(d.put(H*4,dtb.data()),RAD_F32,{H});
    t[0][10]=tensor(d.put(sizeof(si),si),RAD_I32,{1,COLS});t[0][11]=tensor(d.put(4,&na),RAD_I32,{1});
    t[0][12]=tensor(d.put(sizeof(cu),cu),RAD_I32,{2});t[0][13]=z;t[0][14]=tensor(d.put(V*4,nw.data()),RAD_F32,{V});
    std::copy(t[0],t[0]+18,t[1]);
    std::vector<RadParam> p={RAD_INT("q_len",8),RAD_INT("head_k",K),RAD_INT("head_v",V),RAD_INT("conv_width",4),RAD_INT("n_head_v",H),RAD_F64("scale",.088388),RAD_F64("eps",1e-6),RAD_STR("act","silu"),RAD_STR("state_form",anchor?"anchor":"per_candidate")};
    if(group!=128)p.push_back(RAD_INT("group",group));
    RadArgs args[2]{};
    for(int i=0;i<2;++i){
        t[i][3]=tensor(d.put(cs.size()*2,cs.data()),RAD_BF16,{1,C,SL});t[i][9]=tensor(d.put(state.size()*4,state.data()),RAD_F32,{COLS,H,V,K});
        t[i][15]=tensor(d.put(out.size()*2,out.data()),RAD_BF16,{m,H,V});
        t[i][16]=tensor(d.put(codes.size(),codes.data()),RAD_I8,{m,H*V});t[i][17]=tensor(d.put(scales.size()*4,scales.data()),RAD_F32,{m,H*V/group});
        args[i].t=t[i];args[i].n_t=18;args[i].p=p.data();args[i].n_p=p.size();
    }
    auto plain=sym<RadLaunchFn>(dll,"r3dh_rad_gdn_conv_recurrent_update"),fused=sym<RadLaunchFn>(dll,"r3dh_rad_gdn_conv_recurrent_update_had");
    if(group==256){
        p.back().ival=512;
        req(fused(&args[1],nullptr)==RAD_E_UNSUPPORTED,"GDN accepted unsupported group512");
        p.back().ival=group;
    }
    double fp64_max_scale_abs=0;int fp64_max_code_delta=0;
    hipStream_t stream;hc(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    for(int step=0;step<4;++step){
        args[0].n_t=16;rc(plain(&args[0],(RadStream)stream),"GDN reference");
        RadTensor qt[]={tensor(t[0][15].data,RAD_BF16,{m,H*V}),t[0][16],t[0][17]};
        RadParam qp[]={RAD_INT("M",m),RAD_INT("n",H*V),RAD_INT("group",group),RAD_STR("dtype","bf16")};
        RadArgs qa{};qa.t=qt;qa.n_t=3;qa.p=qp;qa.n_p=4;rc(api.quant(&qa,(RadStream)stream),"GDN reference quant");
        rc(fused(&args[1],(RadStream)stream),"GDN fused");hc(hipStreamSynchronize(stream));
        for(int slot:{3,9,15,16,17}){
            size_t bytes=slot==3?cs.size()*2:slot==9?state.size()*4:slot==15?out.size()*2:slot==16?codes.size():scales.size()*4;
            std::vector<uint8_t> l(bytes),r(bytes);hc(hipMemcpy(l.data(),t[0][slot].data,bytes,hipMemcpyDeviceToHost));hc(hipMemcpy(r.data(),t[1][slot].data,bytes,hipMemcpyDeviceToHost));
            if(l!=r)printf("GDN mismatch M%d anchor%d group%d slot%d step%d\n",m,anchor,group,slot,step);
            req(l==r,"fused GDN differs from reference bytes/state/guards");
        }
        // Independent FP64 Hadamard + amax + int8 oracle. It reads the unfused BF16 output,
        // never the device quantiser; exact fused/unfused bytes above cover state and guards.
        std::vector<uint16_t> ho(m*H*V);std::vector<int8_t> hq(m*H*V);std::vector<float> hs(m*(H*V/group));
        hc(hipMemcpy(ho.data(),t[0][15].data,ho.size()*2,hipMemcpyDeviceToHost));
        hc(hipMemcpy(hq.data(),t[1][16].data,hq.size(),hipMemcpyDeviceToHost));
        hc(hipMemcpy(hs.data(),t[1][17].data,hs.size()*4,hipMemcpyDeviceToHost));
        for(int tok=0;tok<m;++tok)for(int g=0;g<H*V/group;++g){
            double v[256],mx=0;
            for(int j=0;j<group;++j)v[j]=fl(ho[(size_t)tok*H*V+g*group+j]);
            for(int base=0;base<group;base+=128)for(int width=1;width<128;width<<=1)
                for(int j=0;j<128;++j)if(!(j&width)){double a=v[base+j],b=v[base+j+width];v[base+j]=a+b;v[base+j+width]=a-b;}
            for(int j=0;j<group;++j)mx=std::max(mx,std::abs(v[j]));
            const double qs=mx>0?mx*(1.0/127.0):1.0;
            const int si=tok*(H*V/group)+g;
            fp64_max_scale_abs=std::max(fp64_max_scale_abs,std::abs((double)hs[si]-qs));
            req(std::isfinite(hs[si])&&std::abs((double)hs[si]-qs)<=2e-5+.003*qs,"GDN FP64 scale mismatch");
            for(int j=0;j<group;++j){
                const int want=(int)std::clamp(std::nearbyint(v[j]/qs),-127.0,127.0);
                const int delta=std::abs((int)hq[(size_t)tok*H*V+g*group+j]-want);
                fp64_max_code_delta=std::max(fp64_max_code_delta,delta);
                req(delta<=1,"GDN FP64 code mismatch");
            }
        }
    }
    hc(hipStreamDestroy(stream));
    for(int i=0;i<2;++i)sym<void(*)(const void*,int64_t)>(dll,"rad_plugin_freed")(t[i][15].data,out.size()*2);
    printf("PASS fused GDN M%d anchor%d group%d exact output/codes/scales/state/conv, four steps; FP64 code_delta=%d scale_abs=%.8g\n",m,anchor,group,fp64_max_code_delta,fp64_max_scale_abs);
}

void fusion_tests(Api& api,HMODULE iqr,HMODULE r3d) {
    for(int m:{1,2,7,8,16})for(int bits:{2,3,4,5,6})fusion_gated_test(api,iqr,m,512,256,bits,m%2==0,m%2!=0);
    fusion_gated_test(api,iqr,1,512,5120,2,false,true);
    fusion_gated_test(api,iqr,8,512,5120,3,false,true);
    fusion_gated_test(api,iqr,1,4096,256,2,false,false);
    for(int group:{128,256})for(int m:{1,2,7,8})for(bool anchor:{false,true})fusion_gdn_test(api,r3d,m,anchor,group);
}
