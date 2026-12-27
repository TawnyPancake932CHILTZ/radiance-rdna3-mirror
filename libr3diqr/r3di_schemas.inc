static const RadParamSpec pGemmNtQ[] = {
    { "M",     RAD_P_INT, RAD_REQUIRED },
    { "N",     RAD_P_INT, RAD_REQUIRED },
    { "K",     RAD_P_INT, RAD_REQUIRED },
    { "group", RAD_P_INT, RAD_REQUIRED },
    { "dtype", RAD_P_STR, RAD_REQUIRED },
    { "pb1",   RAD_P_INT, RAD_OPTIONAL },
    { "pb2",   RAD_P_INT, RAD_OPTIONAL },
    /* The width whose K split a row slice of a wider linear takes (docs/OPS.md); only the narrow
     * fp8a8 / i8a8 rows split K by N, and they read it. */
    { "split_n", RAD_P_INT, RAD_OPTIONAL },
    /* The weight rows one int8 scale covers, when the weight's form makes it more than one (a
     * trellis on libquant's tcq_rb grid); the rb8 tile reads it (docs/OPS.md). */
    { "w_rb", RAD_P_INT, RAD_OPTIONAL },
};
static const RadOperandSpec oGemmNtQ[] = {
    { "a",       RAD_OPD_IN,     0 },
    { "a_scale", RAD_OPD_IN,     1 },   /* absent for the f16-activation grids (w4a16, w8a16) */
    { "b",       RAD_OPD_WEIGHT, 0 },
    { "b_scale", RAD_OPD_WEIGHT, 0 },
    { "y",       RAD_OPD_OUT,    0 },
    { "a_sum",   RAD_OPD_IN,     1 },
    { "b_ref",   RAD_OPD_WEIGHT, 1 },
};
static const RadParamSpec pSignedLogits[] = {
    { "M",       RAD_P_INT, RAD_REQUIRED },
    { "n_vocab", RAD_P_INT, RAD_REQUIRED },
    { "n_embd",  RAD_P_INT, RAD_REQUIRED },
    { "dtype",   RAD_P_STR, RAD_REQUIRED },
};
static const RadOperandSpec oSignedLogits[] = {
    { "x",      RAD_OPD_IN,     0 },
    { "lm_head", RAD_OPD_WEIGHT, 0 },
    { "logits", RAD_OPD_OUT,    0 },
};
static const RadParamSpec pEmbedM[] = {
    { "M",       RAD_P_INT, RAD_REQUIRED },
    { "n_embd",  RAD_P_INT, RAD_REQUIRED },
    { "n_vocab", RAD_P_INT, RAD_REQUIRED },
    { "dtype",   RAD_P_STR, RAD_REQUIRED },
    { "vocab_offset", RAD_P_INT, RAD_OPTIONAL },
    { "wscale",  RAD_P_F64, RAD_OPTIONAL },
    { "mult",    RAD_P_F64, RAD_OPTIONAL },
};
static const RadOperandSpec oEmbed[] = {
    { "tokens", RAD_OPD_IN,     0 },
    { "wte",    RAD_OPD_WEIGHT, 0 },
    { "x",      RAD_OPD_OUT,    0 },
};
static const RadParamSpec pLogitsVocab[] = {
    { "M",            RAD_P_INT, RAD_REQUIRED },
    { "n_vocab",      RAD_P_INT, RAD_REQUIRED },
    { "n_embd",       RAD_P_INT, RAD_REQUIRED },
    { "dtype",        RAD_P_STR, RAD_REQUIRED },
    { "vocab_offset", RAD_P_INT, RAD_REQUIRED },
    { "rows0",        RAD_P_INT, RAD_REQUIRED },
    { "rows1",        RAD_P_INT, RAD_OPTIONAL },
    { "rows2",        RAD_P_INT, RAD_OPTIONAL },
    { "rows3",        RAD_P_INT, RAD_OPTIONAL },
};
static const RadOperandSpec oLogitsVocab[] = {
    { "x",      RAD_OPD_IN,     0 },
    { "w0",     RAD_OPD_WEIGHT, 0 },
    { "s0",     RAD_OPD_WEIGHT, 0 },
    { "ids0",   RAD_OPD_WEIGHT, 0 },
    { "w1",     RAD_OPD_WEIGHT, 1 },
    { "s1",     RAD_OPD_WEIGHT, 1 },
    { "ids1",   RAD_OPD_WEIGHT, 1 },
    { "w2",     RAD_OPD_WEIGHT, 1 },
    { "s2",     RAD_OPD_WEIGHT, 1 },
    { "ids2",   RAD_OPD_WEIGHT, 1 },
    { "w3",     RAD_OPD_WEIGHT, 1 },
    { "s3",     RAD_OPD_WEIGHT, 1 },
    { "ids3",   RAD_OPD_WEIGHT, 1 },
    { "vrow",   RAD_OPD_WEIGHT, 0 },
    { "logits", RAD_OPD_OUT,    0 },
};
