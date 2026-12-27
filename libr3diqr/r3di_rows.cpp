#include "r3di_plugin.h"
#include "r3di_args.h"
#include <climits>
#include "r3d_plugin.h"
#include "rad_abi_layout.h"
#ifdef _WIN32
#include "r3d_windows_device.h"
#else
#include <dirent.h>
#include <cstdio>
#include <cstring>
#include <string>
#endif
#define ROW(a) (a),int(sizeof(a)/sizeof(a[0]))
#define P_INT(k) {k,RAD_P_INT,RAD_REQUIRED}
#define P_STR(k) {k,RAD_P_STR,RAD_REQUIRED}
#define P_STRO(k) {k,RAD_P_STR,RAD_OPTIONAL}
#define C_GE(k,v) {k,RAD_C_GE,v,nullptr}
#define C_DIV(k,v) {k,RAD_C_DIV,v,nullptr}
#define C_EQ(k,v) {k,RAD_C_EQ,v,nullptr}
#define C_IN(k,v) {k,RAD_C_IN,0,v}
#include "r3di_schemas.inc"
#define P_INTO(k) {k,RAD_P_INT,RAD_OPTIONAL}
#define P_F64(k) {k,RAD_P_F64,RAD_REQUIRED}
#define P_F64O(k) {k,RAD_P_F64,RAD_OPTIONAL}
static const RadParamSpec pRope[] = { P_INT("M"), P_INT("head_dim"), P_INT("n_head"),
                                      P_INT("n_head_kv"), P_F64("theta"), P_F64("scale"),
                                      P_STR("mode"), P_INTO("rotary_dim"), P_STRO("sections"),
                                      P_F64O("yarn_factor"), P_F64O("yarn_low"),
                                      P_F64O("yarn_high"), P_F64O("yarn_magnitude"),
                                      P_STRO("ladder"), P_F64O("llama3_factor"),
                                      P_F64O("llama3_low"), P_F64O("llama3_high"),
                                      P_F64O("llama3_orig") };
static const RadOperandSpec oRope[] = { { "qkv", RAD_OPD_INOUT, 0 },
                                        { "positions", RAD_OPD_IN, 0 } };


static const RadParamSpec pQuant[]={P_INT("M"),P_INT("n"),P_INT("group"),P_STR("dtype")};
static const RadParamSpec pGatedQuant[]={P_INT("M"),P_INT("n"),P_INT("group"),P_STR("dtype"),P_STRO("act")};
static const RadOperandSpec oQuant[]={{"x",RAD_OPD_IN,0},{"q",RAD_OPD_OUT,0},{"scale",RAD_OPD_OUT,0}};
static const RadOperandSpec oGatedQuant[]={{"gate_up",RAD_OPD_IN,0},{"q",RAD_OPD_OUT,0},{"scale",RAD_OPD_OUT,0},{"out_bf16",RAD_OPD_OUT,1}};
static const RadParamSpec pRopeTable[] = {
    { "M",     RAD_P_INT, RAD_REQUIRED },
    { "rot",   RAD_P_INT, RAD_REQUIRED },
    P_F64("theta"),
    P_F64("scale"),
    { "dtype",        RAD_P_STR, RAD_REQUIRED },
    { "yarn_factor",  RAD_P_F64, RAD_OPTIONAL },
    { "yarn_low",     RAD_P_F64, RAD_OPTIONAL },
    { "yarn_high",    RAD_P_F64, RAD_OPTIONAL },
    { "yarn_magnitude", RAD_P_F64, RAD_OPTIONAL },
    { "head_dim",     RAD_P_INT, RAD_OPTIONAL },   /* needed only by the `head` ladder */
    { "ladder",       RAD_P_STR, RAD_OPTIONAL },   /* the base ladder's width: rotary|head */
};
static const RadOperandSpec oRopeTable[] = {
    { "positions", RAD_OPD_IN,  0 },
    { "cos_sin",   RAD_OPD_OUT, 0 },
};


static const RadParamSpec pRmsNormQuantFp8[] = {
    { "M",     RAD_P_INT, RAD_REQUIRED },
    { "n",     RAD_P_INT, RAD_REQUIRED },
    P_F64("eps"),
    { "group", RAD_P_INT, RAD_REQUIRED },
    { "dtype", RAD_P_STR, RAD_REQUIRED },
    P_F64O("wadd"),
};
static const RadOperandSpec oRmsNormQuantFp8[] = {
    { "x",        RAD_OPD_IN,     0 },
    { "residual", RAD_OPD_INOUT,  1 },   /* present = the fused_add_rms_norm form */
    { "w",        RAD_OPD_WEIGHT, 0 },
    { "q",        RAD_OPD_OUT,    0 },
    { "scale",    RAD_OPD_OUT,    0 },
    { "out_bf16", RAD_OPD_OUT,    1 },   /* layers with a bf16 consumer of the post-norm tensor */
};


static const RadParamSpec pGatedGemm[]={P_INT("M"),P_INT("N"),P_INT("K"),P_INT("group"),P_STR("dtype"),P_STR("act")};
static const RadOperandSpec oGatedGemm[]={{"a",RAD_OPD_IN,0},{"a_scale",RAD_OPD_IN,0},{"b",RAD_OPD_WEIGHT,0},{"b_scale",RAD_OPD_WEIGHT,0},{"q",RAD_OPD_OUT,0},{"scale",RAD_OPD_OUT,0},{"out_bf16",RAD_OPD_OUT,1}};

static const RadParamSpec pDflashConv[]={P_INT("T"),P_INT("hidden_size"),P_INT("taps"),P_INT("group_size"),P_INT("NG"),P_INT("block_size"),P_STR("dtype")};
static const RadOperandSpec oDflashConv[]={{"x",RAD_OPD_IN,0},{"delta",RAD_OPD_IN,0},{"base",RAD_OPD_WEIGHT,0},{"out",RAD_OPD_OUT,0}};
static const RadOpSchema schemas[]={
 {"dflash_conv",ROW(pDflashConv),ROW(oDflashConv),"DFlash2 fused grouped dynamic depthwise convolution"},
 {"gemm_nt_q_gated",ROW(pGatedGemm),ROW(oGatedGemm),"Fused IQR product, BF16 gate and Hadamard quantization"},
 {"rmsnorm_had_quant_i8g",ROW(pRmsNormQuantFp8),ROW(oRmsNormQuantFp8),"v2 residual RMS norm and unnormalised FWHT128 int8"},
 {"rope_table",ROW(pRopeTable),ROW(oRopeTable),"v2 cos/sin table"},
 {"rope",ROW(pRope),ROW(oRope),"v2 multi-component rotary"},
 {"gemm_nt_q",ROW(pGemmNtQ),ROW(oGemmNtQ),"v2 IQR packed matrix product"},
 {"embed_lookup",ROW(pEmbedM),ROW(oEmbed),"v2 IQR compressed embedding"},
 {"logits_gemm",ROW(pSignedLogits),ROW(oSignedLogits),"Signed int8 vocabulary projection, plain or FWHT128"},
 {"logits_gemm_vocab",ROW(pLogitsVocab),ROW(oLogitsVocab),"v2 width-class IQR vocabulary"},
 {"had_quant_act_i8g",ROW(pQuant),ROW(oQuant),"Unnormalised 128-wide Hadamard then grouped int8"},
 {"gated_had_quant_i8g",ROW(pGatedQuant),ROW(oGatedQuant),"BF16 gated product then Hadamard and grouped int8"},
};
extern "C" int r3di_rad_rmsnorm_had_quant_i8g(const RadArgs*,RadStream);
static const RadConstraint crn[]={C_GE("M",1),C_GE("n",128),{ "n",RAD_C_LE,16384,nullptr },C_DIV("n",128),C_IN("group","128 256"),C_IN("dtype","bf16")};
extern "C" int r3di_rad_rope(const RadArgs*,RadStream);
extern "C" int r3di_rad_rope_table(const RadArgs*,RadStream);
static const RadConstraint crt[]={C_GE("M",1),C_GE("rot",2),C_DIV("rot",2),C_IN("dtype","f32 bf16")};
static const RadConstraint cr[]={C_DIV("head_dim",2),C_IN("mode","neox gptj mrope imrope axial")};
extern "C" int r3di_gemm(const RadArgs*,RadStream);
extern "C" int64_t r3di_gemm_scratch(const RadArgs*);
extern "C" int r3di_gated_gemm(const RadArgs*,RadStream);
extern "C" int64_t r3di_gated_gemm_scratch(const RadArgs*);
static const RadConstraint cgg[]={C_GE("M",1),{"M",RAD_C_LE,16,nullptr},C_DIV("N",256),C_DIV("K",256),C_IN("group","128 256"),C_IN("dtype","i8a8h"),C_IN("act","silu sigmoid")};
extern "C" int r3di_vocab(const RadArgs*,RadStream);
extern "C" int64_t r3di_vocab_scratch(const RadArgs*);
extern "C" int r3di_logits(const RadArgs*,RadStream);
extern "C" int r3di_rad_layout_iqr_signed_logits(const RadParam*,int,int,const RadEncoding*,const int*,const RadTensor*,int,RadLayout*);
extern "C" int r3di_rad_relayout_iqr_signed_logits(const RadParam*,int,int,const RadEncoding*,const int*,const RadTensor*,int,void*,int64_t);
extern "C" int r3di_rad_unrelayout_iqr_signed_logits(const RadParam*,int,int,const RadEncoding*,const int*,const void*,int64_t,const RadTensor*,int);
static const RadConstraint csl[]={C_GE("M",1),C_GE("n_vocab",16),C_DIV("n_vocab",16),C_DIV("n_embd",128),C_IN("dtype","bf16")};
static const RadConstraint cg[]={C_GE("M",1),C_DIV("N",16),C_DIV("K",256),C_IN("group","128 256"),C_IN("dtype","i8a8 i8a8h")};
static const RadConstraint ce[]={C_DIV("n_embd",128),C_IN("dtype","bf16")};
static const RadConstraint cv[]={C_DIV("n_embd",256),C_IN("dtype","bf16")};
static const RadConstraint cq[]={C_DIV("n",128),C_IN("group","128 256"),C_IN("dtype","bf16")};
static const RadConstraint cgate[]={C_DIV("n",128),C_IN("group","128 256"),C_IN("dtype","bf16"),C_IN("act","silu sigmoid")};
#define NT nullptr,0,nullptr
extern "C" int r3di_dflash_conv(const RadArgs*,RadStream);
static const RadConstraint cDflashConv[]={C_EQ("taps",2),C_EQ("group_size",16),C_DIV("hidden_size",128),C_IN("dtype","bf16")};
static const RadKernelInfo rows[]={
 {"r3di_dflash_conv","dflash_conv","draft","RDNA4-derived fused two-tap grouped convolution","Vectorized 8 channels per lane; block boundary mask","BF16 inputs/output, F32 accumulation",RAD_DOMAIN_DEVICE,60,
 ROW(cDflashConv),NT,nullptr,nullptr,r3di_dflash_conv},
 {"r3di_gated_gemm","gemm_nt_q_gated","gemm","RDNA4-derived paired gate/up tiles and last-arriver Hadamard epilogue","M 1..16; packed weights stay packed","BF16 intermediate matches the unfused pair",RAD_DOMAIN_DEVICE,60,
 ROW(cgg),NT,nullptr,nullptr,r3di_gated_gemm,r3di_gated_gemm_scratch,r3di_rad_layout_iqr,r3di_rad_relayout_iqr,nullptr,r3di_rad_unrelayout_iqr},
 {"r3di_rmsnorm_had_quant","rmsnorm_had_quant_i8g","quant","Residual RMSNorm, BF16 round trip, FWHT128 int8","Optional residual independent of weight offset","Group scale max/127",RAD_DOMAIN_DEVICE,60,
 ROW(crn),NT,nullptr,nullptr,r3di_rad_rmsnorm_had_quant_i8g},
 {"r3di_rope_table","rope_table","attn","Portable v2 cos/sin table","Only addressed valid position rows are written","FP32 angles",RAD_DOMAIN_DEVICE,60,
 ROW(crt),NT,nullptr,nullptr,r3di_rad_rope_table},
 {"r3di_rope","rope","attn","Portable v2 rotary math","BF16, one or three position components","FP32 angles",RAD_DOMAIN_DEVICE,60,
 ROW(cr),NT,nullptr,nullptr,r3di_rad_rope,nullptr,nullptr,nullptr,r3d_shape_rope},
 {"r3di_gemm","gemm_nt_q","gemm","RDNA4-derived GEMV, gfx11 narrow WMMA and tiled prefill","Packed persistent weights; prefill uses caller-owned fragment scratch","Exact int32 dot conversion, F32 scale fold, BF16 store",RAD_DOMAIN_DEVICE,60,
 ROW(cg),NT,nullptr,nullptr,r3di_gemm,r3di_gemm_scratch,r3di_rad_layout_iqr,r3di_rad_relayout_iqr,nullptr,r3di_rad_unrelayout_iqr},
 {"r3di_embed","embed_lookup","vocab","Packed U2 L12 trellis gather","128-wide unnormalised inverse Hadamard","BF16 RTNE",RAD_DOMAIN_DEVICE,60,
 ROW(ce),NT,nullptr,nullptr,r3di_rad_embed_lookup_iqr,nullptr,r3di_rad_layout_iqr_embed,r3di_rad_relayout_iqr_embed,r3d_shape_embed_lookup},
 {"r3di_signed_logits","logits_gemm","vocab","Signed int8 vocabulary projection, plain or FWHT128","BF16 activation with the head's declared transform; packed codes and scales in one weight","F32 logits, no BF16 weight expansion",RAD_DOMAIN_DEVICE,70,
 ROW(csl),NT,nullptr,nullptr,r3di_logits,nullptr,r3di_rad_layout_iqr_signed_logits,r3di_rad_relayout_iqr_signed_logits,r3d_shape_logits_gemm_bf16,r3di_rad_unrelayout_iqr_signed_logits},
 {"r3di_vocab","logits_gemm_vocab","vocab","Packed MAD width-class output head","3-6 bits, L16, run256","Upstream 16-bit activation quantization, F32 output",RAD_DOMAIN_DEVICE,60,
 ROW(cv),NT,nullptr,nullptr,r3di_vocab,r3di_vocab_scratch,r3di_rad_layout_iqr_vocab,r3di_rad_relayout_iqr_vocab,nullptr,r3di_rad_unrelayout_iqr_vocab},
 {"r3di_had_quant","had_quant_act_i8g","quant","Unnormalised FWHT128 then int8","Every group of every row","Scale max/127, all-zero scale1",RAD_DOMAIN_DEVICE,60,
 ROW(cq),NT,nullptr,nullptr,r3di_rad_had_quant_act_i8g,nullptr,nullptr,nullptr,r3d_shape_had_quant_act_i8g},
 {"r3di_gated_quant","gated_had_quant_i8g","quant","BF16 gated product then FWHT128 and int8","Every group of every row","Scale max/127, optional unrotated BF16 product",RAD_DOMAIN_DEVICE,60,
 ROW(cgate),NT,nullptr,nullptr,r3di_rad_gated_had_quant_i8g,nullptr,nullptr,nullptr,r3d_shape_gated_had_quant_i8g},
};
extern "C" int rad_kernel_schema_count(){return sizeof(schemas)/sizeof(schemas[0]);}
extern "C" const RadOpSchema* rad_kernel_schema_at(int i){return i>=0&&i<rad_kernel_schema_count()?schemas+i:nullptr;}
extern "C" int rad_kernel_count(){return sizeof(rows)/sizeof(rows[0]);}
extern "C" const RadKernelInfo* rad_kernel_at(int i){return i>=0&&i<rad_kernel_count()?rows+i:nullptr;}
extern "C" int rad_kernel_concurrent(int i){return i>=0&&i<rad_kernel_count()&&!rows[i].scratch;}
static const RadPluginInfo info={RAD_PLUGIN_KERNEL,"libr3diqr","0.5.0-rdna3-fusion","RDNA3 IQR tiled WMMA including width-class vocabulary and DFlash2 subset",R3DI_BUILD_TARGET};
extern "C" uint32_t rad_plugin_abi_version(){return RAD_ABI_VERSION;}
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(){return &info;}
extern "C" int rad_plugin_open(){
#ifdef _WIN32
 return r3d_windows_device_open();
#else
 // Use the same runtime-free KFD topology check as libr3d.
 const char* root="/sys/class/kfd/kfd/topology/nodes";
 DIR* d=opendir(root);
 if(!d)return RAD_E_UNSUPPORTED;
 bool found=false;
 while(const dirent* e=readdir(d)){
  if(e->d_name[0]=='.')continue;
  const std::string path=std::string(root)+"/"+e->d_name+"/properties";
  FILE* f=std::fopen(path.c_str(),"r");
  if(!f)continue;
  char key[64];unsigned long long v=0;
  while(std::fscanf(f,"%63s %llu",key,&v)==2)
   if(!std::strcmp(key,"gfx_target_version")&&v>=110000ull&&v<120000ull)found=true;
  std::fclose(f);
 }
 closedir(d);
 return found?RAD_OK:RAD_E_UNSUPPORTED;
#endif
}

extern "C" int64_t r3di_gated_gemm_scratch(const RadArgs* a){
 int64_t m=r3di_geti_or(a,"M",0),n=r3di_geti_or(a,"N",0);
 if(m<=0||m>16||n<=0||n>INT_MAX||n%256)return 0;
 return (m*n*2+255)&~int64_t(255);
}
extern "C" int r3di_gated_gemm_fallback(const RadArgs* a,RadStream stream){
 if(!a||a->n_t<6||r3di_geti_or(a,"chain",0))return RAD_E_INVAL;
 const auto &x=a->t[0],&w=a->t[2],&q=a->t[4],&s=a->t[5];
 int64_t m=x.rank?x.shape[0]:0,n=r3di_geti_or(a,"N",0),k=r3di_geti_or(a,"K",0);
 int64_t bytes=r3di_gated_gemm_scratch(a);
 // M is the selected band's upper bound (for example 16 at actual M=1).
 if(!bytes||!a->scratch||a->scratch_bytes<bytes||!r3di_aligned(a->scratch,256)||m<1||m>16||m>r3di_geti_or(a,"M",0)||w.rank!=2||w.shape[0]!=n||w.shape[1]!=k)return RAD_E_SHAPE;
 if(!q.data||!s.data||q.dtype!=RAD_I8||s.dtype!=RAD_F32)return RAD_E_DTYPE;
 const int64_t group=r3di_geti_or(a,"group",128);
 if((group!=128&&group!=256)||k%group)return RAD_E_SHAPE;
 long long qm=0,sm=0;
 if(r3di_rows_pitch(&q,n/2,&qm)<n/2||qm!=m||r3di_rows_pitch(&s,n/(2*group),&sm)<n/(2*group)||sm!=m)return RAD_E_SHAPE;
 const char* act=r3di_gets(a,"act");if(!act|| (strcmp(act,"silu")&&strcmp(act,"sigmoid")))return RAD_E_INVAL;
 RadTensor tmp{};tmp.data=a->scratch;tmp.dtype=RAD_BF16;tmp.rank=2;tmp.shape[0]=m;tmp.shape[1]=n;rad_tensor_pack(&tmp);
 RadTensor gt[]={a->t[0],a->t[1],a->t[2],a->t[3],tmp};RadArgs ga=*a;ga.t=gt;ga.n_t=5;
 int rc=r3di_gemm(&ga,stream);if(rc)return rc;
 RadTensor qt[]={tmp,q,s,a->n_t>6?a->t[6]:RadTensor{}};
 RadParam p[]={RAD_INT("M",m),RAD_INT("n",n/2),RAD_INT("group",group),RAD_STR("dtype","bf16"),RAD_STR("act",act)};
 RadArgs qa{};qa.t=qt;qa.n_t=4;qa.p=p;qa.n_p=5;
 return r3di_rad_gated_had_quant_i8g(&qa,stream);
}

