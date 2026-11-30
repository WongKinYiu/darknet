// C++ TensorRT export of darknet networks (TensorRT 10.x and 11.x; usage: docs/XVER_GUIDE.md).
//
//   darknet trt build <cfg> <weights> <engine> [-precision fp32|tf32|fp16|int8] [-maxbatch N] [-calib <scales>]
//   darknet detector valid ... -trt <engine>      (the engine runs the network, darknet's detection layers decode)
//
// The engine is built layer by layer from the parsed darknet network (INetworkDefinition, strongly typed: the
// precision is the tensor data type, the same way for TensorRT 10 and 11, which has no weakly typed precision API).
// It ends at the inputs of the detection layers ([yolo], [yolo_af], [xv_detr]): those tensors are the engine outputs,
// bound at run time to the darknet layers' output_gpu buffers; darknet then runs the detection layers as usual.
// FP16: convolutions, matmuls, attention, element-wise layers in FP16; layer / RMS / group norm statistics, softmax
// of [xv_softmax], the DETR box arithmetic ([xv_eltwise] sigmoid / inv_sigmoid / exp / sin, [xv_topk] scores) and
// the [xv_msda] / [xv_moe] plugins in FP32. INT8: explicit Q / DQ (per-tensor activation scales from `-calib`,
// per-channel weight scales) in front of every convolution, the rest as FP16.
// TensorRT 10: the implicit INT8 fallback deliberately uses setDynamicRange / setPrecision / kFP16 / kINT8 /
// kOBEY_PRECISION_CONSTRAINTS (deprecated in 10.x, removed in 11.x; the TensorRT 11 build does not compile that code)
#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <cfloat>
#define XV_TRT_OUTLIER_RATIO (getenv("XV_TRT_OUTLIER_RATIO") ? (float)atof(getenv("XV_TRT_OUTLIER_RATIO")) : 1e30f)
#define XV_TRT_CONCAT_RATIO (getenv("XV_TRT_CONCAT_RATIO") ? (float)atof(getenv("XV_TRT_CONCAT_RATIO")) : 8.f)
#include <memory>
#include <string>
#include <vector>

#include "dark_cuda.h"
extern "C" {
#include "darknet.h"
#include "network.h"
#include "parser.h"
#include "utils.h"
#include "xv_ops_layer.h"
#include "xv_attention_layer.h"
#include "xv_trt.h"
#include "xv_preproc.h"
float dn_bn_eps(const layer *l);
void xv_msda_launch(const float *val, const float *off, const float *att, const float *ref, float *out, int C, int L, int Q,
                    int heads, int nlev, const int *npts, const int *lh, const int *lw, int ref_dims, float osc, int discrete,
                    int batch, cudaStream_t st);
void xv_moe_weights_launch(const float *logits, int E, float clamp, int topk, float thr, float *w, int batch, cudaStream_t st);
void forward_maxpool_layer_xv_zero_pad(const layer l, network_state state);
}

using namespace nvinfer1;

namespace {

class Logger : public ILogger {
public:
    int verbose = 0;
    void log(Severity s, const char *msg) noexcept override
    {
        if (s <= Severity::kWARNING || (verbose && s <= Severity::kINFO)) fprintf(stderr, "[trt] %s\n", msg);
    }
};
Logger g_log;

// ------------------------------------------------------------------------------------------------ plugins
// Shared base: FP32 linear tensors in and out, the parameters as a small int / float record (serialised as one blob).
struct XvPluginBase : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    std::vector<int> pi;            // integer parameters
    std::vector<float> pf;          // float parameters
    std::vector<PluginField> fields;
    PluginFieldCollection fc{};
    XvPluginBase(std::vector<int> i, std::vector<float> f) : pi(std::move(i)), pf(std::move(f)) {}
    IPluginCapability *getCapabilityInterface(PluginCapabilityType t) noexcept override
    {
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild *>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime *>(this);
        return static_cast<IPluginV3OneCore *>(this);
    }
    char const *getPluginNamespace() const noexcept override { return ""; }
    char const *getPluginVersion() const noexcept override { return "1"; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const *io, int32_t, int32_t) noexcept override
    {
        return io[pos].desc.type == DataType::kFLOAT && io[pos].desc.format == TensorFormat::kLINEAR;
    }
    int32_t getOutputDataTypes(DataType *o, int32_t, DataType const *, int32_t) const noexcept override { o[0] = DataType::kFLOAT; return 0; }
    int32_t configurePlugin(DynamicPluginTensorDesc const *, int32_t, DynamicPluginTensorDesc const *, int32_t) noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const *, int32_t, PluginTensorDesc const *, int32_t) noexcept override { return 0; }
    IPluginV3 *attachToContext(IPluginResourceContext *) noexcept override { return clone(); }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const *, int32_t, DynamicPluginTensorDesc const *, int32_t) const noexcept override { return 0; }
    PluginFieldCollection const *getFieldsToSerialize() noexcept override
    {
        fields = { PluginField("pi", pi.data(), PluginFieldType::kINT32, (int32_t)pi.size()),
                   PluginField("pf", pf.data(), PluginFieldType::kFLOAT32, (int32_t)pf.size()) };
        fc.nbFields = (int32_t)fields.size(); fc.fields = fields.data();
        return &fc;
    }
};

// [xv_msda]: inputs value (B, C, 1, L), offsets (B, heads P 2, 1, Q), attention logits (B, heads P, 1, Q), ref (B, rd, 1, Q)
// pi = { C, L, Q, heads, nlev, ref_dims, discrete, npts[8], lh[8], lw[8] }, pf = { offset scale }
struct XvMsda : XvPluginBase {
    using XvPluginBase::XvPluginBase;
    char const *getPluginName() const noexcept override { return "XvMsda"; }
    IPluginV3 *clone() noexcept override { return new XvMsda(pi, pf); }
    int32_t getOutputShapes(DimsExprs const *in, int32_t, DimsExprs const *, int32_t, DimsExprs *out, int32_t, IExprBuilder &) noexcept override
    {
        out[0] = in[0]; out[0].d[3] = in[1].d[3];       // (B, C, 1, Q)
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const *in, PluginTensorDesc const *, void const *const *x, void *const *y, void *, cudaStream_t st) noexcept override
    {
        const int B = (int)in[0].dims.d[0];
        xv_msda_launch((const float *)x[0], (const float *)x[1], (const float *)x[2], (const float *)x[3], (float *)y[0], pi[0], pi[1], pi[2],
                       pi[3], pi[4], &pi[7], &pi[15], &pi[23], pi[5], pf[0], pi[6], B, st);
        return 0;
    }
};

// [xv_moe] routing: input mean router logits (B, E, 1, 1) -> weights (B, E, 1, 1); pi = { E, topk }, pf = { clamp, threshold }
struct XvMoe : XvPluginBase {
    using XvPluginBase::XvPluginBase;
    char const *getPluginName() const noexcept override { return "XvMoe"; }
    IPluginV3 *clone() noexcept override { return new XvMoe(pi, pf); }
    int32_t getOutputShapes(DimsExprs const *in, int32_t, DimsExprs const *, int32_t, DimsExprs *out, int32_t, IExprBuilder &) noexcept override
    {
        out[0] = in[0];
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const *in, PluginTensorDesc const *, void const *const *x, void *const *y, void *, cudaStream_t st) noexcept override
    {
        xv_moe_weights_launch((const float *)x[0], pi[0], pf[0], pi[1], pf[1], (float *)y[0], (int)in[0].dims.d[0], st);
        return 0;
    }
};

template <class P>
struct XvCreator : public IPluginCreatorV3One {
    std::string name;
    PluginFieldCollection fc{};
    explicit XvCreator(const char *n) : name(n) {}
    char const *getPluginName() const noexcept override { return name.c_str(); }
    char const *getPluginVersion() const noexcept override { return "1"; }
    char const *getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const *getFieldNames() noexcept override { return &fc; }
    IPluginV3 *createPlugin(char const *, PluginFieldCollection const *f, TensorRTPhase) noexcept override
    {
        std::vector<int> i; std::vector<float> fl;
        for (int k = 0; k < f->nbFields; ++k) {
            const PluginField &pf = f->fields[k];
            if (!strcmp(pf.name, "pi")) i.assign((const int *)pf.data, (const int *)pf.data + pf.length);
            if (!strcmp(pf.name, "pf")) fl.assign((const float *)pf.data, (const float *)pf.data + pf.length);
        }
        return new P(i, fl);
    }
};

void register_plugins()
{
    static bool done = false;
    if (done) return;
    done = true;
    static XvCreator<XvMsda> c1("XvMsda");
    static XvCreator<XvMoe> c2("XvMoe");
    getPluginRegistry()->registerCreator(c1, "");
    getPluginRegistry()->registerCreator(c2, "");
}

// ------------------------------------------------------------------------------------------------ builder
struct Builder {
    network *net;
    INetworkDefinition *nw;
    DataType act;                                   // the activation type: kFLOAT or kHALF
    int int8 = 0;
    std::map<std::string, float> amax;              // INT8: per-layer activation |max| (layer index -> amax), from -calib
    std::vector<ITensor *> out;                     // darknet layer index -> its output tensor
    std::set<int> q_ok;                             // INT8: the convolutions that are quantized
    std::set<int> qk_src;                           // FP16 engines: the [attention] q / k source layers (built in FP32)
    std::map<int, ITensor *> out32;                 // their FP32 outputs (the attention reads these)
    bool split_all = false;                         // every strided convolution as stride 1 + strided slice (build fallback)
    bool implicit = false;                          // TensorRT 10 implicit INT8: no Q / DQ, dynamic ranges on the tensors
    std::vector<std::pair<ITensor *, float>> ranges;
    std::set<ILayer *> qconv;                       // implicit: the convolution layers allowed to run in INT8
    std::vector<std::shared_ptr<std::vector<char>>> keep;   // weight storage alive until the build finishes
    ITensor *input = nullptr;

    // ---- small helpers
    Weights wts(const float *p, size_t n, DataType t)
    {
        auto buf = std::make_shared<std::vector<char>>(n * (t == DataType::kHALF ? 2 : 4));
        // FP16: values clamped to the half range (DETR anchor constants can hold inf / FLT_MAX at the invalid
        // positions: inf x the 0 mask = NaN); +-65504 keeps sigmoid / masking unchanged
        if (t == DataType::kHALF) { __half *h = (__half *)buf->data(); for (size_t i = 0; i < n; ++i) h[i] = __float2half(fminf(fmaxf(p[i], -65504.f), 65504.f)); }
        else memcpy(buf->data(), p, n * 4);
        keep.push_back(buf);
        return Weights{ t, buf->data(), (int64_t)n };
    }
    ITensor *cast(ITensor *t, DataType dt) { return t->getType() == dt ? t : nw->addCast(*t, dt)->getOutput(0); }
    ITensor *constant(const std::vector<float> &v, Dims d, DataType t) { return nw->addConstant(d, wts(v.data(), v.size(), t))->getOutput(0); }
    ITensor *scalar(float v, DataType t, int nb = 4) { Dims d; d.nbDims = nb; for (int i = 0; i < nb; ++i) d.d[i] = 1; return constant({ v }, d, t); }
    ITensor *ew(ITensor *a, ITensor *b, ElementWiseOperation op) { return nw->addElementWise(*a, *b, op)->getOutput(0); }
    ITensor *unary(ITensor *a, UnaryOperation op) { return nw->addUnary(*a, op)->getOutput(0); }
    ITensor *actv(ITensor *a, ActivationType t, float al = 0, float be = 0)
    {
        auto *l = nw->addActivation(*a, t); l->setAlpha(al); l->setBeta(be); return l->getOutput(0);
    }
    ITensor *shape(ITensor *t) { return nw->addShape(*t)->getOutput(0); }      // int64 shape tensor
    ITensor *i64(std::vector<int64_t> v)
    {
        auto buf = std::make_shared<std::vector<char>>(v.size() * 8); memcpy(buf->data(), v.data(), v.size() * 8); keep.push_back(buf);
        Dims d; d.nbDims = 1; d.d[0] = (int64_t)v.size();
        return nw->addConstant(d, Weights{ DataType::kINT64, buf->data(), (int64_t)v.size() })->getOutput(0);
    }
    ITensor *reshape(ITensor *t, std::vector<int64_t> d)        // 0 = copy the input dim, -1 = infer
    {
        auto *s = nw->addShuffle(*t); Dims D; D.nbDims = (int)d.size(); for (size_t i = 0; i < d.size(); ++i) D.d[i] = d[i];
        s->setReshapeDimensions(D); return s->getOutput(0);
    }
    ITensor *transpose(ITensor *t, std::vector<int> perm)
    {
        auto *s = nw->addShuffle(*t); Permutation p; for (size_t i = 0; i < perm.size(); ++i) p.order[i] = perm[i];
        s->setFirstTranspose(p); return s->getOutput(0);
    }
    // slice [start, start + size) along `axis` (other dims whole), dynamic shapes
    ITensor *slice(ITensor *t, int axis, int64_t start, int64_t size, bool fill = false)
    {
        const int nb = t->getDimensions().nbDims;
        Dims st, sz, sd; st.nbDims = sz.nbDims = sd.nbDims = nb;
        std::vector<int64_t> mul(nb, 1), add(nb, 0);
        for (int i = 0; i < nb; ++i) { st.d[i] = i == axis ? start : 0; sz.d[i] = 1; sd.d[i] = 1; }
        mul[axis] = 0; add[axis] = size;
        auto *l = nw->addSlice(*t, st, sz, sd);
        l->setInput(2, *ew(ew(shape(t), i64(mul), ElementWiseOperation::kPROD), i64(add), ElementWiseOperation::kSUM));
        if (fill) { l->setMode(SampleMode::kFILL); l->setInput(4, *scalar(0.f, t->getType(), 0)); }   // zeros past the end
        return l->getOutput(0);
    }
    // zero padding (left, right, top, bottom) of a 4-D tensor (slice in fill mode)
    ITensor *pad4(ITensor *t, int l_, int r_, int t_, int b_, float value = 0)
    {
        Dims st, sz, sd; st.nbDims = sz.nbDims = sd.nbDims = 4;
        st.d[0] = 0; st.d[1] = 0; st.d[2] = -t_; st.d[3] = -l_;
        for (int i = 0; i < 4; ++i) { sz.d[i] = 1; sd.d[i] = 1; }
        auto *l = nw->addSlice(*t, st, sz, sd);
        l->setInput(2, *ew(shape(t), i64({ 0, 0, t_ + b_, l_ + r_ }), ElementWiseOperation::kSUM));
        l->setMode(SampleMode::kFILL);
        l->setInput(4, *scalar(value, t->getType(), 0));
        return l->getOutput(0);
    }
    // a (1, ...) constant broadcast to the batch of `ref` (needed by concatenation)
    ITensor *batch_like(ITensor *c, ITensor *ref)
    {
        const int nb = c->getDimensions().nbDims;
        Dims st, sz, sd; st.nbDims = sz.nbDims = sd.nbDims = nb;
        for (int i = 0; i < nb; ++i) { st.d[i] = 0; sz.d[i] = 1; sd.d[i] = 1; }
        auto *l = nw->addSlice(*c, st, sz, sd);
        Dims s0, s1, s2; s0.nbDims = s1.nbDims = s2.nbDims = 1; s0.d[0] = 0; s1.d[0] = 1; s2.d[0] = 1;
        ITensor *bsz = nw->addSlice(*shape(ref), s0, s1, s2)->getOutput(0);          // (batch)
        std::vector<int64_t> cdims; for (int i = 1; i < nb; ++i) cdims.push_back(c->getDimensions().d[i]);
        ITensor *parts[2] = { bsz, i64(cdims) };
        auto *cc = nw->addConcatenation(parts, 2); cc->setAxis(0);
        l->setInput(2, *cc->getOutput(0));
        l->setMode(SampleMode::kWRAP);
        return l->getOutput(0);
    }
    // reshape t to ref's (B, *, H, W) with c channels (dynamic H / W)
    ITensor *like_hw(ITensor *t, ITensor *ref, int c)
    {
        auto *sh = nw->addShuffle(*t);
        sh->setInput(1, *ew(ew(shape(ref), i64({ 1, 0, 1, 1 }), ElementWiseOperation::kPROD), i64({ 0, c, 0, 0 }), ElementWiseOperation::kSUM));
        return sh->getOutput(0);
    }
    ITensor *activation(ITensor *x, ACTIVATION a)
    {
        switch (a) {
        case LINEAR: return x;
        case LOGISTIC: return actv(x, ActivationType::kSIGMOID);
        case RELU: return actv(x, ActivationType::kRELU);
        case LEAKY: return actv(x, ActivationType::kLEAKY_RELU, 0.1f);
        case TANH: return actv(x, ActivationType::kTANH);
        case SWISH: return ew(x, actv(x, ActivationType::kSIGMOID), ElementWiseOperation::kPROD);
        case MISH: return ew(x, actv(actv(x, ActivationType::kSOFTPLUS, 1.f, 1.f), ActivationType::kTANH), ElementWiseOperation::kPROD);
        case GELU_ERF: return actv(x, ActivationType::kGELU_ERF);
        case HARD_SIGMOID: return actv(x, ActivationType::kHARD_SIGMOID, 1.f / 6, 0.5f);
        case HARD_SWISH: return ew(x, actv(x, ActivationType::kHARD_SIGMOID, 1.f / 6, 0.5f), ElementWiseOperation::kPROD);
        case RELU6: return actv(x, ActivationType::kCLIP, 0.f, 6.f);
        default: error("trt: unsupported activation", DARKNET_LOC);
        }
        return x;
    }
    // a plugin output consumed by TensorRT's own kernels only: the plugin writes dense tensors, while TensorRT may give a
    // concatenation's input buffer (a strided view of the concat output) to the producer of that input
    ITensor *plugin_out(ITensor *y) { return actv(y, ActivationType::kCLIP, -FLT_MAX, FLT_MAX); }
    // INT8 explicit quantization of a tensor with |max| a; one Q / DQ pair per tensor, shared by all the convolutions that
    // read it ([route] of one layer = the same tensor; separate Q / DQ pairs on one tensor crash TensorRT 10's compiler)
    std::map<ITensor *, ITensor *> qcache;
    ITensor *q_dq(ITensor *x, float a)
    {
        auto it = qcache.find(x);
        if (it != qcache.end()) return it->second;
        ITensor *s = scalar(a / 127.f, DataType::kFLOAT, 0);
        auto *q = nw->addQuantize(*x, *s, DataType::kINT8);
        return qcache[x] = nw->addDequantize(*q->getOutput(0), *s, x->getType())->getOutput(0);
    }
    // a constant feeding a binary op with a tensor of the activation type
    ITensor *src(int i) { if (i < 0) return input; if (!out[i]) error("trt: missing source layer", DARKNET_LOC); return out[i]; }

    // ---- layers
    ITensor *conv(const layer &l, ITensor *x, int index)
    {
        const int ci = l.c / l.groups, n = l.n, k = l.size;
        std::vector<float> w(l.weights, l.weights + (size_t)n * ci * k * k), b(l.biases, l.biases + n);
        if (l.batch_normalize) error("trt: unfused batch norm (call fuse_conv_batchnorm first)", DARKNET_LOC);
        // FP16 engines: the q / k projections in FP32 - attention logits can be large (a near one-hot
        // softmax), where the FP16 rounding of q / k alone can flip the attended token
        if (act == DataType::kHALF && qk_src.count(index) && !(int8 && q_ok.count(index))) {
            auto *c = nw->addConvolutionNd(*cast(x, DataType::kFLOAT), n, Dims{ 2, { k, k } }, wts(w.data(), w.size(), DataType::kFLOAT), wts(b.data(), n, DataType::kFLOAT));
            c->setStrideNd(Dims{ 2, { l.stride_y, l.stride_x } }); c->setPaddingNd(Dims{ 2, { l.pad, l.pad } });
            c->setDilationNd(Dims{ 2, { l.dilation, l.dilation } }); c->setNbGroups(l.groups);
            ITensor *y32 = activation(c->getOutput(0), l.activation);
            out32[index] = y32;
            return cast(y32, act);
        }
        if (implicit && q_ok.count(index) && amax.count(std::to_string(index)) && amax.count("o" + std::to_string(index)) &&
            (l.activation == LINEAR || l.activation == RELU || l.activation == LEAKY || l.activation == SWISH || l.activation == MISH)) {
            // TensorRT 10 implicit INT8 (fallback when the explicit Q / DQ graph has no implementation): ranges on the
            // input (calibrated amax) and on the raw / activated output (max |output|; swish / mish ~ identity above 0)
            auto *c = nw->addConvolutionNd(*x, n, Dims{ 2, { k, k } }, wts(w.data(), w.size(), act), wts(b.data(), n, act));
            c->setStrideNd(Dims{ 2, { l.stride_y, l.stride_x } }); c->setPaddingNd(Dims{ 2, { l.pad, l.pad } });
            c->setDilationNd(Dims{ 2, { l.dilation, l.dilation } }); c->setNbGroups(l.groups);
            const float ai = amax[std::to_string(index)], ao = amax["o" + std::to_string(index)];
            ranges.push_back({ x, ai }); ranges.push_back({ c->getOutput(0), ao });
            qconv.insert(c);
            ITensor *y = activation(c->getOutput(0), l.activation);
            ranges.push_back({ y, ao });
            return y;
        }
        if (int8 && q_ok.count(index)) {               // per-channel weight quantization, activation scale from the calibration
            auto it = amax.find(std::to_string(index));
            if (it != amax.end()) {
                x = q_dq(x, it->second);
                std::vector<float> ws(n);
                for (int o = 0; o < n; ++o) { float m = 0; for (int j = 0; j < ci * k * k; ++j) m = fmaxf(m, fabsf(w[(size_t)o * ci * k * k + j])); ws[o] = m > 0 ? m / 127.f : 1.f; }
                Dims d; d.nbDims = 1; d.d[0] = n;
                ITensor *wt = constant(w, Dims4{ n, ci, k, k }, DataType::kFLOAT);
                ITensor *sc = constant(ws, d, DataType::kFLOAT);
                auto *q = nw->addQuantize(*wt, *sc, DataType::kINT8); q->setAxis(0);
                auto *dq = nw->addDequantize(*q->getOutput(0), *sc, act); dq->setAxis(0);
                auto *c = nw->addConvolutionNd(*x, n, Dims{ 2, { k, k } }, Weights{ act, nullptr, 0 }, wts(b.data(), n, act));
                c->setInput(1, *dq->getOutput(0));
                c->setStrideNd(Dims{ 2, { l.stride_y, l.stride_x } }); c->setPaddingNd(Dims{ 2, { l.pad, l.pad } });
                c->setDilationNd(Dims{ 2, { l.dilation, l.dilation } }); c->setNbGroups(l.groups);
                return activation(c->getOutput(0), l.activation);
            }
        }
        // grouped strided convolution: stride-1 convolution + every s-th row / column (the same outputs: out[i] = conv_1[s i]);
        // TensorRT's compiler backend has no dynamic-shape kernel for the per-channel strided form (YOLOv13 DSConv)
        const bool split_stride = (l.groups > 1 || split_all) && (l.stride_x > 1 || l.stride_y > 1) && l.dilation == 1 && 2 * l.pad == k - 1;
        auto *c = nw->addConvolutionNd(*x, n, Dims{ 2, { k, k } }, wts(w.data(), w.size(), act), wts(b.data(), n, act));
        c->setStrideNd(Dims{ 2, { split_stride ? 1 : l.stride_y, split_stride ? 1 : l.stride_x } });
        c->setPaddingNd(Dims{ 2, { l.pad, l.pad } });
        c->setDilationNd(Dims{ 2, { l.dilation, l.dilation } });
        c->setNbGroups(l.groups);
        ITensor *y = c->getOutput(0);
        if (split_stride) {
            Dims st, sz, sd; st.nbDims = sz.nbDims = sd.nbDims = 4;
            for (int i = 0; i < 4; ++i) { st.d[i] = 0; sz.d[i] = 1; sd.d[i] = 1; }
            sd.d[2] = l.stride_y; sd.d[3] = l.stride_x;
            auto *sl = nw->addSlice(*y, st, sz, sd);
            // size = (B, C, ceil(H / sy), ceil(W / sx)) = (shape + (s - 1)) / s
            ITensor *num = ew(shape(y), i64({ 0, 0, l.stride_y - 1, l.stride_x - 1 }), ElementWiseOperation::kSUM);
            sl->setInput(2, *ew(num, i64({ 1, 1, l.stride_y, l.stride_x }), ElementWiseOperation::kFLOOR_DIV));
            y = sl->getOutput(0);
        }
        return activation(y, l.activation);
    }
    ITensor *route(const layer &l)
    {
        std::vector<ITensor *> ins;
        for (int i = 0; i < l.n; ++i) {
            ITensor *t = src(l.input_layers[i]);
            if (l.groups > 1) {
                const int c = net->layers[l.input_layers[i]].out_c / l.groups;
                t = slice(t, 1, (int64_t)c * l.group_id, c);
            }
            ins.push_back(t);
        }
        if (ins.size() == 1) return ins[0];
        auto *c = nw->addConcatenation(ins.data(), (int)ins.size()); c->setAxis(1); return c->getOutput(0);
    }
    ITensor *pool(const layer &l, ITensor *x, bool avg)
    {
        if (l.maxpool_depth || l.antialiasing) error("trt: maxpool_depth / antialiasing not supported", DARKNET_LOC);
        const int pre = l.pad / 2, post = l.pad - l.pad / 2;
        const bool zpad = !avg && l.forward == forward_maxpool_layer_xv_zero_pad;   /* [maxpool] xv_zero_pad=1 */
        if (zpad) { x = pad4(x, pre, post, pre, post); }
        auto *p = nw->addPoolingNd(*x, avg ? PoolingType::kAVERAGE : PoolingType::kMAX, Dims{ 2, { l.size, l.size } });
        p->setStrideNd(Dims{ 2, { l.stride_y, l.stride_x } });
        if (!zpad) { p->setPrePadding(Dims{ 2, { pre, pre } }); p->setPostPadding(Dims{ 2, { post, post } }); }
        if (avg) p->setAverageCountExcludesPadding(true);
        return p->getOutput(0);
    }
    // one dimension of a tensor's runtime shape (a 1-element INT64 tensor), optionally divided / multiplied by k
    ITensor *dim(ITensor *t, int i, int div = 1, int mul = 1)
    {
        Dims st, sz, sd; st.nbDims = sz.nbDims = sd.nbDims = 1; st.d[0] = i; sz.d[0] = 1; sd.d[0] = 1;
        ITensor *d = nw->addSlice(*shape(t), st, sz, sd)->getOutput(0);
        if (div != 1) d = ew(d, i64({ div }), ElementWiseOperation::kFLOOR_DIV);
        if (mul != 1) d = ew(d, i64({ mul }), ElementWiseOperation::kPROD);
        return d;
    }
    ITensor *reshape_dyn(ITensor *t, std::vector<ITensor *> dims)
    {
        auto *c = nw->addConcatenation(dims.data(), (int)dims.size()); c->setAxis(0);
        auto *sh = nw->addShuffle(*t); sh->setInput(1, *c->getOutput(0)); return sh->getOutput(0);
    }
    ITensor *space_to_depth(const layer &l, ITensor *x)
    {
        // out channel g * C + k, g = dx * 2 + dy (DY {0, 1, 0, 1}, DX {0, 0, 1, 1}); H / W from the runtime shape (rect)
        if (!l.reverse) {
            const int C = l.c;
            ITensor *B = dim(x, 0), *h2 = dim(x, 2, 2), *w2 = dim(x, 3, 2);
            ITensor *t = reshape_dyn(x, { B, i64({ C }), h2, i64({ 2 }), w2, i64({ 2 }) });   // b c y dy x dx
            t = transpose(t, { 0, 5, 3, 1, 2, 4 });                                        // b dx dy c y x
            return reshape_dyn(t, { B, i64({ 4 * C }), h2, w2 });
        }
        const int C = l.out_c;
        ITensor *B = dim(x, 0), *h = dim(x, 2), *w = dim(x, 3);
        ITensor *t = reshape_dyn(x, { B, i64({ 2 }), i64({ 2 }), i64({ C }), h, w });    // b dx dy c y x
        t = transpose(t, { 0, 3, 4, 2, 5, 1 });                                            // b c y dy x dx
        return reshape_dyn(t, { B, i64({ C }), dim(x, 2, 1, 2), dim(x, 3, 1, 2) });
    }
    ITensor *attention(const layer &l)
    {
        const xv_attn *a = (const xv_attn *)l.xv_ext;
        auto heads_of = [&](int which, int dim) {
            ITensor *t = out32.count(a->src[which]) ? out32[a->src[which]] : src(a->src[which]);
            // channels off + h * hs + d -> (B, heads, dim, N)
            if (a->hs[which] != dim) {     // strided heads: heads x hs channels (zeros past the source), the first dim of each
                t = slice(t, 1, a->off[which], (int64_t)a->heads * a->hs[which], true);
                t = reshape(t, { 0, a->heads, a->hs[which], -1 });
                t = slice(t, 2, 0, dim);
            } else t = reshape(slice(t, 1, a->off[which], (int64_t)a->heads * dim), { 0, a->heads, dim, -1 });
            return t;
        };
        ITensor *q = heads_of(0, a->head_dim), *k = heads_of(1, a->head_dim), *v = heads_of(2, a->v_dim);
        if (a->area > 1) {                // (B, heads, d, area * na) -> (B, heads * area, d, na)
            auto split = [&](ITensor *t, int d) { t = reshape(t, { 0, a->heads, d, a->area, -1 }); t = transpose(t, { 0, 1, 3, 2, 4 }); return reshape(t, { 0, a->heads * a->area, d, -1 }); };
            q = split(q, a->head_dim); k = split(k, a->head_dim); v = split(v, a->v_dim);
        }
        // S = (q^T k) * scale: (B, H', N, d) x (B, H', d, N)
        // FP16 engines: logits and softmax in FP32 (q^T k can overflow FP16, e.g. in DETR decoder self-attention,
        // giving inf - inf = NaN in the softmax); the probabilities back in FP16 for v p^T.
        // XV_TRT_ATTN_HALF=1: everything in FP16 (faster where the logits are known to be small)
        const bool f32 = act == DataType::kHALF && !getenv("XV_TRT_ATTN_HALF");
        ITensor *qs = ew(f32 ? cast(q, DataType::kFLOAT) : q, scalar(a->scale, f32 ? DataType::kFLOAT : q->getType()), ElementWiseOperation::kPROD);
        ITensor *s = nw->addMatrixMultiply(*qs, MatrixOperation::kTRANSPOSE, f32 ? *cast(k, DataType::kFLOAT) : *k, MatrixOperation::kNONE)->getOutput(0);
        auto *sm = nw->addSoftMax(*s); sm->setAxes(1u << 3);
        ITensor *p = f32 ? cast(sm->getOutput(0), act) : sm->getOutput(0);
        // O^T = v p^T: (B, H', dv, N)
        ITensor *o = nw->addMatrixMultiply(*v, MatrixOperation::kNONE, *p, MatrixOperation::kTRANSPOSE)->getOutput(0);
        if (a->area > 1) { o = reshape(o, { 0, a->heads, a->area, a->v_dim, -1 }); o = transpose(o, { 0, 1, 3, 2, 4 }); }
        o = reshape(o, { 0, a->heads * a->v_dim, -1 });
        // back to (B, heads dv, H, W) of the query source
        ITensor *ref = src(a->src[0]);
        auto *sh = nw->addShuffle(*o);
        sh->setInput(1, *ew(ew(shape(ref), i64({ 1, 0, 1, 1 }), ElementWiseOperation::kPROD), i64({ 0, a->heads * a->v_dim, 0, 0 }), ElementWiseOperation::kSUM));
        return sh->getOutput(0);
    }
    ITensor *xv(const layer &l, int index)
    {
        const xv_op *o = (const xv_op *)l.xv_ext;
        const layer *L = net->layers;
        ITensor *x = o->nsrc ? src(o->src[0]) : nullptr;
        switch (o->kind) {
        case XV_K_CONST: {           // with the network's batch: no layer mixes batch-1 and batch-B tensors
            std::vector<float> v(l.output, l.output + l.outputs);
            return batch_like(constant(v, Dims4{ 1, l.out_c, l.out_h, l.out_w }, act), input);
        }
        case XV_K_MATMUL: {
            const layer &A = L[o->src[0]], &B = L[o->src[1]];
            const int ar = o->a_rows ? o->a_rows : A.out_c, br = o->b_rows ? o->b_rows : B.out_c;
            ITensor *ta = reshape(x, { 0, ar, -1 }), *tb = reshape(src(o->src[1]), { 0, br, -1 });   // dynamic H / W
            ITensor *m = nw->addMatrixMultiply(*ta, o->ta ? MatrixOperation::kTRANSPOSE : MatrixOperation::kNONE, *tb,
                                              o->tb ? MatrixOperation::kTRANSPOSE : MatrixOperation::kNONE)->getOutput(0);
            if (o->alpha != 1.f) m = ew(m, scalar(o->alpha, m->getType(), 3), ElementWiseOperation::kPROD);
            if (o->shape_from >= 0 && L[o->shape_from].out_w * L[o->shape_from].out_h == o->N) return like_hw(m, src(o->shape_from), l.out_c);
            return reshape(m, { 0, l.out_c, l.out_h, l.out_w });
        }
        case XV_K_SOFTMAX: {
            ITensor *t = cast(x, DataType::kFLOAT);
            if (o->clamp > 0) t = actv(t, ActivationType::kCLIP, -o->clamp, o->clamp);
            if (o->axis) {               // per channel over the positions
                t = reshape(t, { 0, 0, -1 });
                auto *s = nw->addSoftMax(*t); s->setAxes(1u << 2);
                return cast(like_hw(s->getOutput(0), x, l.out_c), act);
            }
            const int G = o->groups > 0 ? o->groups : 1, C = L[o->src[0]].out_c;
            t = reshape(t, { 0, G, C / G, -1 });
            auto *s = nw->addSoftMax(*t); s->setAxes(1u << 2);
            return cast(like_hw(s->getOutput(0), x, l.out_c), act);
        }
        case XV_K_CTOPK: {
            const int G = o->groups, C = L[o->src[0]].out_c;
            ITensor *t = reshape(cast(x, DataType::kFLOAT), { 0, G, C / G, -1 });
            ITensor *v = nw->addTopK(*t, TopKOperation::kMAX, o->k, 1u << 2, DataType::kINT32)->getOutput(0);
            return cast(reshape(v, { 0, G * o->k, L[o->src[0]].out_h, L[o->src[0]].out_w }), act);
        }
        case XV_K_REDUCE:
            return cast(nw->addReduce(*cast(x, DataType::kFLOAT), o->op ? ReduceOperation::kMAX : ReduceOperation::kAVG, (1u << 2) | (1u << 3), true)->getOutput(0), act);
        case XV_K_NORM: {
            ITensor *t = cast(x, DataType::kFLOAT);
            const int C = L[o->src[0]].out_c;
            uint32_t axes = 1u << 1;
            if (o->norm == 2) { t = reshape(t, { 0, o->groups, -1 }); axes = 1u << 2; }
            ITensor *d = t;
            if (o->norm != 1) {          // layer / group: subtract the mean
                ITensor *m = nw->addReduce(*t, ReduceOperation::kAVG, axes, true)->getOutput(0);
                d = ew(t, m, ElementWiseOperation::kSUB);
            }
            ITensor *var = nw->addReduce(*ew(d, d, ElementWiseOperation::kPROD), ReduceOperation::kAVG, axes, true)->getOutput(0);
            ITensor *is = unary(unary(ew(var, scalar(o->eps, DataType::kFLOAT, var->getDimensions().nbDims), ElementWiseOperation::kSUM), UnaryOperation::kSQRT), UnaryOperation::kRECIP);
            ITensor *y = ew(d, is, ElementWiseOperation::kPROD);
            if (o->norm == 2) y = like_hw(y, x, C);
            return cast(y, act);
        }
        case XV_K_MOE: {
            const int E = o->nsrc - 1;
            ITensor *lg = nw->addReduce(*cast(x, DataType::kFLOAT), ReduceOperation::kAVG, (1u << 2) | (1u << 3), true)->getOutput(0);
            auto *p = new XvMoe({ E, o->topk }, { o->clamp, o->threshold });
            ITensor *ins[] = { lg };
            ITensor *w = cast(plugin_out(nw->addPluginV3(ins, 1, nullptr, 0, *p)->getOutput(0)), act);   // (B, E, 1, 1)
            ITensor *acc = nullptr;
            for (int j = 0; j < E; ++j) {
                ITensor *t = ew(src(o->src[1 + j]), slice(w, 1, j, 1), ElementWiseOperation::kPROD);
                acc = acc ? ew(acc, t, ElementWiseOperation::kSUM) : t;
            }
            return acc;
        }
        case XV_K_PAD: return pad4(x, o->pad[0], o->pad[1], o->pad[2], o->pad[3]);
        case XV_K_ELTWISE: {
            if (o->nsrc == 2) {
                ITensor *b = cast(src(o->src[1]), x->getType());
                const layer &S = L[o->src[0]], &Bl = L[o->src[1]];
                if (Bl.outputs != S.outputs) {          // broadcast: 1 position (C, 1, 1) or 1 channel (1, H, W) of the same total
                    if (Bl.out_c == S.out_c) b = reshape(b, { 0, S.out_c, 1, 1 });
                    else b = reshape(b, { 0, 1, S.out_h, S.out_w });
                } else if (Bl.out_c != S.out_c || Bl.out_h != S.out_h) b = reshape(b, { 0, S.out_c, S.out_h, S.out_w });
                const ElementWiseOperation op = o->eop == XV_E_ADD ? ElementWiseOperation::kSUM : o->eop == XV_E_SUB ? ElementWiseOperation::kSUB : ElementWiseOperation::kPROD;
                return ew(x, b, op);
            }
            ITensor *t = cast(x, DataType::kFLOAT);
            switch (o->eop) {
            case XV_E_SIGMOID: t = actv(t, ActivationType::kSIGMOID); break;
            case XV_E_EXP: t = unary(t, UnaryOperation::kEXP); break;
            case XV_E_SIN: t = unary(t, UnaryOperation::kSIN); break;
            case XV_E_CLAMP: t = ew(ew(t, scalar(o->emin, DataType::kFLOAT), ElementWiseOperation::kMAX), scalar(o->emax, DataType::kFLOAT), ElementWiseOperation::kMIN); break;
            case XV_E_INV_SIGMOID: {
                ITensor *c = actv(t, ActivationType::kCLIP, 0.f, 1.f);
                ITensor *e = scalar(o->emin, DataType::kFLOAT);
                ITensor *num = ew(c, e, ElementWiseOperation::kMAX);
                ITensor *den = ew(ew(scalar(1.f, DataType::kFLOAT), c, ElementWiseOperation::kSUB), e, ElementWiseOperation::kMAX);
                t = unary(ew(num, den, ElementWiseOperation::kDIV), UnaryOperation::kLOG); break;
            }
            }
            return cast(t, act);
        }
        case XV_K_FLATCAT: {
            std::vector<ITensor *> ins;
            for (int i = 0; i < o->nsrc; ++i) ins.push_back(reshape(src(o->src[i]), { 0, L[o->src[0]].out_c, 1, -1 }));
            if (ins.size() == 1) return ins[0];
            auto *c = nw->addConcatenation(ins.data(), (int)ins.size()); c->setAxis(3); return c->getOutput(0);
        }
        case XV_K_TOPK: {               // max over the channels, top k positions -> int32 indices (B, k)
            ITensor *t = nw->addReduce(*cast(x, DataType::kFLOAT), ReduceOperation::kMAX, 1u << 1, false)->getOutput(0);   // (B, 1, N) -> (B, 1 or H, W)
            t = reshape(t, { 0, -1 });
            return nw->addTopK(*t, TopKOperation::kMAX, o->k, 1u << 1, DataType::kINT32)->getOutput(1);        // indices (B, k)
        }
        case XV_K_GATHER: {
            ITensor *t = reshape(x, { 0, L[o->src[0]].out_c, -1 });
            ITensor *idx = src(o->src[1]);
            if (idx->getType() != DataType::kINT32) idx = reshape(cast(cast(idx, DataType::kFLOAT), DataType::kINT32), { 0, -1 });   // [xv_const] float indices -> (B, k)
            auto *g = nw->addGatherV2(*t, *idx, GatherMode::kDEFAULT); g->setGatherAxis(2); g->setNbElementWiseDims(1);
            return reshape(g->getOutput(0), { 0, l.out_c, 1, o->k });
        }
        case XV_K_RESIZE: {
            auto *r = nw->addResize(*x);
            r->setResizeMode(InterpolationMode::kLINEAR);
            r->setCoordinateTransformation(ResizeCoordinateTransformation::kHALF_PIXEL);
            r->setSelectorForSinglePixel(ResizeSelector::kFORMULA);
            auto *sh = ew(ew(shape(x), i64({ 1, 1, 0, 0 }), ElementWiseOperation::kPROD), i64({ 0, 0, l.out_h, l.out_w }), ElementWiseOperation::kSUM);
            r->setInput(1, *sh);
            return r->getOutput(0);
        }
        case XV_K_SLICE: {
            ITensor *t = reshape(x, { 0, L[o->src[0]].out_c, 1, -1 });
            t = slice(t, 3, o->k, (int64_t)l.out_h * l.out_w);
            return reshape(t, { 0, l.out_c, l.out_h, l.out_w });
        }
        case XV_K_MSDA: {
            const layer &V = L[o->src[0]], &Of = L[o->src[1]];
            const int C = V.out_c, Ln = V.out_w * V.out_h, Q = Of.out_w * Of.out_h;
            std::vector<int> pi = { C, Ln, Q, o->heads, o->nlev, o->ref_dims, o->discrete };
            for (int i = 0; i < 8; ++i) pi.push_back(o->npts[i]);
            for (int i = 0; i < 8; ++i) pi.push_back(o->lev_h[i]);
            for (int i = 0; i < 8; ++i) pi.push_back(o->lev_w[i]);
            auto *p = new XvMsda(pi, { o->off_scale });
            ITensor *ins[4];
            for (int i = 0; i < 4; ++i) ins[i] = reshape(cast(src(o->src[i]), DataType::kFLOAT), { 0, L[o->src[i]].out_c, 1, -1 });
            ITensor *y = plugin_out(nw->addPluginV3(ins, 4, nullptr, 0, *p)->getOutput(0));
            if (l.out_h == 1) return cast(y, act);        // (B, C, 1, Q) already
            return cast(reshape(y, { 0, l.out_c, l.out_h, l.out_w }), act);
        }
        default: break;
        }
        error("trt: unsupported xv op", DARKNET_LOC);
        return nullptr;
    }

    // which layer outputs feed the detection layers (the engine outputs)
    static std::vector<int> det_sources(network *net)
    {
        std::vector<int> s;
        for (int i = 0; i < net->n; ++i) {
            const layer &l = net->layers[i];
            if (l.type == YOLO || l.type == YOLO_AF) s.push_back(i - 1);
            else if (l.type == XV_OP && xv_op_is_detr(&l)) { const xv_op *o = (const xv_op *)l.xv_ext; s.push_back(o->src[0]); s.push_back(o->src[1]); }
        }
        return s;
    }

    // INT8 quantizes the CNN convolutions: spatial maps (H, W > 1), not the q / k / v sources or the output projection of an
    // [attention] layer; token-map convolutions (DETR decoders, ViT blocks) and attention projections stay FP16
    // qlevel (INT8 build fallbacks): 0 all the rules below, 1 also no grouped convolutions, 2 the CNN backbone only (before
    // the first [attention] / xv layer), 3 the first half of the level-2 set
    int qlevel = 0;
    void choose_quantized()
    {
        int first_t = net->n;
        for (int i = 0; i < net->n; ++i) if (net->layers[i].type == XV_ATTENTION || net->layers[i].type == XV_OP) { first_t = i; break; }
        std::set<int> attn_adj;
        for (int i = 0; i < net->n; ++i) if (net->layers[i].type == XV_ATTENTION) {
            const xv_attn *a = (const xv_attn *)net->layers[i].xv_ext;
            for (int k = 0; k < 3; ++k) attn_adj.insert(a->src[k]);
            if (i + 1 < net->n) attn_adj.insert(i + 1);
        }
        // the prediction convolutions (their outputs feed the detection layers directly or through a [route]): FP16
        std::set<int> pred;
        for (int d : det_sources(net)) {
            if (d < 0) continue;
            const layer &r = net->layers[d];
            if (r.type == ROUTE) for (int k = 0; k < r.n; ++k) pred.insert(r.input_layers[k]);
            else pred.insert(d);
        }
        for (int i = 0; i < net->n; ++i) {
            const layer &l = net->layers[i];
            if (pred.count(i)) continue;
            if (l.type == CONVOLUTIONAL && l.groups > 1 && l.size == 1) continue;   // per-channel 1x1 (affine, e.g. HGNetv2 LAB): FP16
            if (qlevel >= 1 && l.type == CONVOLUTIONAL && l.groups > 1) continue;
            {   // a concatenation of sources with very different ranges (one per-tensor scale loses the small ones): FP16
                auto r = amax.find("r" + std::to_string(i));
                if (r != amax.end() && r->second > XV_TRT_CONCAT_RATIO) continue;
                // outlier activations (ViT "massive activations": a few channels far above the rest): clipping them to
                // the 99.99th percentile loses them, a scale that keeps them loses the rest -> FP16
                auto m = amax.find("m" + std::to_string(i)), a = amax.find(std::to_string(i));
                if (m != amax.end() && a != amax.end() && a->second > 0 && m->second / a->second > XV_TRT_OUTLIER_RATIO) continue;
            }
            if (qlevel >= 2 && i >= first_t) continue;
            if (l.type != CONVOLUTIONAL || l.h <= 1 || l.w <= 1 || attn_adj.count(i)) continue;
            if (i > 0) {      // a padded input (F.pad / ZeroPad2d before the convolution): FP16 (the INT8 fusion fails)
                const layer &p = net->layers[i - 1];
                if ((p.type == XV_OP && ((const xv_op *)p.xv_ext)->kind == XV_K_PAD) ||
                    (p.type == MAXPOOL && p.forward == forward_maxpool_layer_xv_zero_pad)) continue;
            }
            if (getenv("XV_TRT_QRANGE")) {      // debug: quantize only layers in [a, b)
                int a = 0, b = 1 << 30; sscanf(getenv("XV_TRT_QRANGE"), "%d,%d", &a, &b);
                if (i < a || i >= b) continue;
            }
            q_ok.insert(i);
        }
        if (qlevel >= 3) { std::vector<int> v(q_ok.begin(), q_ok.end()); q_ok = std::set<int>(v.begin(), v.begin() + v.size() / 2); }
    }

    void build()
    {
        if (int8) choose_quantized();
        if (act == DataType::kHALF && !getenv("XV_TRT_ATTN_HALF"))
            for (int i = 0; i < net->n; ++i) if (net->layers[i].type == XV_ATTENTION) {
                const xv_attn *a = (const xv_attn *)net->layers[i].xv_ext;
                qk_src.insert(a->src[0]); qk_src.insert(a->src[1]);
            }
        input = nw->addInput("data", DataType::kFLOAT, Dims4{ -1, net->c, -1, -1 });
        ITensor *x0 = cast(input, act);
        out.assign(net->n, nullptr);
        ITensor *prev = x0;
        for (int i = 0; i < net->n; ++i) {
            layer &l = net->layers[i];
            ITensor *x = i == 0 ? x0 : prev;
            ITensor *y = nullptr;
            const int nl0 = nw->getNbLayers();
            switch (l.type) {
            case CONVOLUTIONAL: y = conv(l, x, i); break;
            case ROUTE: y = route(l); break;
            case SHORTCUT: {
                if (l.weights_type != NO_WEIGHTS) error("trt: [shortcut] with weights", DARKNET_LOC);
                // darknet: out = in + every source (YOLOv9-E / GELAN-E CBFuse: several sources); a source with fewer
                // channels (same H / W) adds to the first channels
                y = x;
                for (int k = 0; k < l.n; ++k) {
                    const int j = l.input_layers[k];
                    const layer &sl = net->layers[j];
                    ITensor *t = cast(src(j), act);
                    if (sl.out_w != l.out_w || sl.out_h != l.out_h || sl.out_c > l.out_c) error("trt: [shortcut] source of another size", DARKNET_LOC);
                    if (sl.out_c < l.out_c) t = slice(t, 1, 0, l.out_c, true);
                    y = ew(y, t, ElementWiseOperation::kSUM);
                }
                y = activation(y, l.activation); break;
            }
            case MAXPOOL: y = pool(l, x, false); break;
            case LOCAL_AVGPOOL: y = pool(l, x, true); break;
            case UPSAMPLE: {
                if (l.reverse || l.scale != 1) error("trt: [upsample] reverse / scale", DARKNET_LOC);
                // nearest x s, output size from the runtime shape; the input goes through an identity CLIP first:
                // otherwise TensorRT 11 can fuse conv + mish + resize into a kernel with wrong results
                auto *r = nw->addResize(*plugin_out(x)); r->setResizeMode(InterpolationMode::kNEAREST);
                r->setInput(1, *ew(shape(x), i64({ 1, 1, l.stride, l.stride }), ElementWiseOperation::kPROD));
                r->setCoordinateTransformation(ResizeCoordinateTransformation::kASYMMETRIC); r->setNearestRounding(ResizeRoundMode::kFLOOR);
                y = r->getOutput(0); break;
            }
            case ACTIVE: y = activation(x, l.activation); break;
            case EMPTY: y = (i == 0 || l.af_silence_input) ? x0 : x; break;
            case SPACE_TO_DEPTH: y = space_to_depth(l, x); break;
            case XV_ATTENTION: y = attention(l); break;
            case XV_OP: if (xv_op_is_detr(&l)) { y = nullptr; break; } y = xv(l, i); break;
            case YOLO: case YOLO_AF: y = nullptr; break;
            default: error(("trt: unsupported layer type " + std::string(get_layer_string(l.type))).c_str(), DARKNET_LOC);
            }
            for (int k = nl0; k < nw->getNbLayers(); ++k) {     // TensorRT layer names: darknet layer index and type
                const std::string nm = "L" + std::to_string(i) + "_" + get_layer_string(l.type) + "_" + std::to_string(k - nl0);
                nw->getLayer(k)->setName(nm.c_str());
            }
            out[i] = y;
            if (y) prev = y;
        }
        std::vector<int> outs_ = det_sources(net);
        if (const char *ex = getenv("XV_TRT_EXTRA")) {      // debugging: more darknet layers as engine outputs (comma list)
            std::string e(ex); size_t p0 = 0;
            while (p0 < e.size()) { size_t p1 = e.find(',', p0); if (p1 == std::string::npos) p1 = e.size(); outs_.push_back(atoi(e.substr(p0, p1 - p0).c_str())); p0 = p1 + 1; }
        }
        for (int s : outs_) {
            if (!out[s]) error("trt: a detection layer source is not a tensor", DARKNET_LOC);
            std::string nm = "L" + std::to_string(s);
            bool seen = false;
            for (int k = 0; k < nw->getNbOutputs(); ++k) if (nm == nw->getOutput(k)->getName()) seen = true;
            if (seen) continue;
            ITensor *t = cast(out[s], DataType::kFLOAT);
            if (t == out[s]) t = nw->addIdentity(*t)->getOutput(0);    // a distinct tensor per output
            t->setName(nm.c_str());
            nw->markOutput(*t);
        }
    }
};

std::vector<char> read_file(const char *p)
{
    std::ifstream f(p, std::ios::binary);
    if (!f) error((std::string("trt: cannot open ") + p).c_str(), DARKNET_LOC);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

struct Engine {
    IRuntime *rt = nullptr;
    ICudaEngine *eng = nullptr;
    IExecutionContext *ctx = nullptr;
    std::vector<int> outs;            // darknet layer index of each engine output
    int max_batch = 1, min_hw = 0, max_hw = 0;
};

}  // namespace

extern "C" int xv_trt_build(const char *cfg, const char *weights, const char *engine_path, const char *precision, int max_batch,
                            const char *calib, int verbose)
{
    g_log.verbose = verbose;
    register_plugins();
    initLibNvInferPlugins(&g_log, "");
    network *net = load_network_custom((char *)cfg, (char *)weights, 1, 1);
    fuse_conv_batchnorm(*net);
    const std::string prec = precision ? precision : "fp16";
    std::map<std::string, float> amax;
    if (prec == "int8") {
        if (!calib) error("trt: -precision int8 needs -calib <amax file> (darknet trt calib)", DARKNET_LOC);
        FILE *f = fopen(calib, "r");
        if (!f) error("trt: cannot open the calibration file", DARKNET_LOC);
        char ln[4096];
        while (fgets(ln, sizeof(ln), f)) {
            int li; float a;
            if (ln[0] == 'r') {                       // per-source ranges of a concatenated input: the max / min ratio
                char *p = ln + 1; int nc = 0;
                if (sscanf(p, "%d%n", &li, &nc) != 1) continue;
                p += nc;
                float lo = FLT_MAX, hi = 0;
                while (sscanf(p, "%f%n", &a, &nc) == 1) { p += nc; lo = fminf(lo, a); hi = fmaxf(hi, a); }
                amax["r" + std::to_string(li)] = lo > 0 ? hi / lo : 1e9f;
            } else if (ln[0] == 'm' || ln[0] == 'o') {
                if (sscanf(ln + 1, "%d %f", &li, &a) == 2) amax[std::string(1, ln[0]) + std::to_string(li)] = a;
            } else if (sscanf(ln, "%d %f", &li, &a) == 2) amax[std::to_string(li)] = a;
        }
        fclose(f);
    }
    // shapes: fixed for the DETR / ViT graphs (constants of the conversion size), rect range for the YOLO families
    bool fixed = false;
    for (int i = 0; i < net->n; ++i) if (net->layers[i].type == XV_OP) {
        const int k = ((const xv_op *)net->layers[i].xv_ext)->kind;   // constants / token layouts of the conversion size
        if (k == XV_K_CONST || k == XV_K_FLATCAT || k == XV_K_SLICE || k == XV_K_MSDA || k == XV_K_TOPK || k == XV_K_GATHER ||
            k == XV_K_RESIZE || k == XV_K_DETR || k == XV_K_CTOPK) fixed = true;
    }
    if (net->xv.mode == 1 || net->xv.square || getenv("XV_TRT_FIXED")) fixed = true;
    // the smallest rect size: 2 x the network's largest stride (every layer >= 2 x 2; P6 / P7 models: 128 / 256)
    int mstride = 1;
    for (int i = 0; i < net->n; ++i) {                  // spatial layers only (not the 1 x 1 gate / token / pooled outputs)
        const layer &l = net->layers[i];
        if ((l.type == CONVOLUTIONAL || l.type == MAXPOOL || l.type == LOCAL_AVGPOOL || l.type == SPACE_TO_DEPTH) && l.out_w > 1 && l.out_h > 1)
            mstride = std::max(mstride, net->w / l.out_w);
    }
    const int S = net->w, Smax = fixed ? S : S + 64, Smin = fixed ? S : std::min(S, std::max(64, 2 * mstride));
    // max batch: every activation tensor below 2 GB at the largest profile shape (TensorRT's compiler backend has no
    // implementation for larger tensors)
    {
        const double scale = (double)Smax * (fixed ? net->h : Smax) / ((double)S * net->h);
        const int eb = (prec == "fp32" || prec == "tf32") ? 4 : 2;
        double big = (double)net->c * net->h * net->w;
        for (int i = 0; i < net->n; ++i) big = std::max(big, (double)net->layers[i].outputs);
        const int cap = std::max(1, (int)(2147483647.0 / (big * scale * eb)));
        if (cap < max_batch) { fprintf(stderr, "trt: max batch %d -> %d (largest activation %.0f MB per image)\n", max_batch, cap, big * scale * eb / 1e6); max_batch = cap; }
    }
    // strongly typed (the precision = the tensor types; TensorRT 11 has only this); TensorRT 10 falls back to a weakly
    // typed FP32 network with the FP16 / INT8 builder flags (+ the same explicit Q / DQ) when the strongly typed graph has
    // no implementation (its compiler backend: e.g. dynamic-shape depthwise stride-2 convolutions, some INT8 graphs)
    bool opt1 = false;           // TensorRT 10 INT8 fallback: tactics chosen at batch 1 (verify.py checks the batch consistency)
    auto try_build = [&](bool weak, bool split, int qlevel, bool implicit = false) -> IHostMemory * {
        IBuilder *b = createInferBuilder(g_log);
#if NV_TENSORRT_MAJOR >= 11
        (void)weak;
        INetworkDefinition *nw = b->createNetworkV2(0);
#else
        INetworkDefinition *nw = b->createNetworkV2(weak ? 0U : 1U << (int)NetworkDefinitionCreationFlag::kSTRONGLY_TYPED);
#endif
        Builder B;
        B.net = net; B.nw = nw;
        B.act = (!weak && (prec == "fp16" || prec == "int8")) ? DataType::kHALF : DataType::kFLOAT;
        B.int8 = prec == "int8" && !implicit; B.amax = amax; B.split_all = split; B.qlevel = qlevel;
#if NV_TENSORRT_MAJOR < 11
        B.implicit = implicit;
        if (implicit) B.choose_quantized();
#endif
        B.build();
#if NV_TENSORRT_MAJOR < 11
        if (implicit) {          // ranges on the quantized convolutions' tensors; every other layer FP32 (obeyed)
            for (auto &r : B.ranges) r.first->setDynamicRange(-r.second, r.second);
            for (int li = 0; li < nw->getNbLayers(); ++li) {
                ILayer *ly = nw->getLayer(li);
                if (B.qconv.count(ly)) { ly->setPrecision(DataType::kINT8); continue; }
                bool fl = true;
                for (int oi = 0; oi < ly->getNbOutputs(); ++oi) fl &= ly->getOutput(oi)->getType() == DataType::kFLOAT;
                if (fl && ly->getNbOutputs()) ly->setPrecision(DataType::kFLOAT);
            }
        }
#endif
        IBuilderConfig *c = b->createBuilderConfig();
        // workspace 16 GB (XV_TRT_WS_GB): FP16 engines with FP32 attention logits can need > 4 GB tactics at large batches
        c->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, (size_t)(getenv("XV_TRT_WS_GB") ? atoi(getenv("XV_TRT_WS_GB")) : 16) << 30);
        if (getenv("XV_TRT_AUX")) c->setMaxAuxStreams(atoi(getenv("XV_TRT_AUX")));
        if (getenv("XV_TRT_OPT")) c->setBuilderOptimizationLevel(atoi(getenv("XV_TRT_OPT")));
        if (prec == "tf32") c->setFlag(BuilderFlag::kTF32); else c->clearFlag(BuilderFlag::kTF32);
#if NV_TENSORRT_MAJOR < 11
        if (weak && !implicit && (prec == "fp16" || prec == "int8")) c->setFlag(BuilderFlag::kFP16);
        if (weak && prec == "int8") c->setFlag(BuilderFlag::kINT8);
        if (implicit) c->setFlag(BuilderFlag::kOBEY_PRECISION_CONSTRAINTS);
#endif
        IOptimizationProfile *p = b->createOptimizationProfile();
        p->setDimensions("data", OptProfileSelector::kMIN, Dims4{ 1, net->c, fixed ? net->h : Smin, Smin });
        // the batch the tactics are timed (and chosen) at: 1, except TensorRT 10 INT8 = the max batch (TensorRT 10 can
        // choose INT8 tactics at batch 1 that compute every image after the first wrongly at larger batches; tactics
        // chosen at the max batch are correct at every batch). XV_TRT_OPT_BATCH overrides.
        const int ob_def = (NV_TENSORRT_MAJOR < 11 && prec == "int8" && !opt1) ? max_batch : 1;
        const int ob = getenv("XV_TRT_OPT_BATCH") ? std::max(1, std::min(max_batch, atoi(getenv("XV_TRT_OPT_BATCH")))) : ob_def;
        p->setDimensions("data", OptProfileSelector::kOPT, Dims4{ ob, net->c, net->h, S });
        p->setDimensions("data", OptProfileSelector::kMAX, Dims4{ max_batch, net->c, fixed ? net->h : Smax, Smax });
        c->addOptimizationProfile(p);
        IHostMemory *ser = b->buildSerializedNetwork(*nw, *c);
        delete c; delete nw; delete b;
        return ser;
    };
    // fallbacks: the compiler backend (dynamic shapes) can lack strided-convolution kernels in some graphs:
    // stride 1 + strided slice; TensorRT 10 also has the weakly typed builder
    bool weak = false, split = false;
    // -qlevel / XV_TRT_QLEVEL: the starting INT8 quantization level (verify.py raises it when an engine fails the check)
    const int ql0 = getenv("XV_TRT_QLEVEL") ? atoi(getenv("XV_TRT_QLEVEL")) : 0;
    int ql = ql0;
    // fallback order: strongly typed (split strides) -> INT8 quantization levels -> smaller max batch -> TensorRT 10 weakly
    // typed last (it lets the builder pick FP16 for the FP32 islands of FP16 engines: attention logits, q / k)
    // XV_TRT_IMPLICIT=1 (TensorRT 10 INT8): straight to implicit INT8 (verify.py's last resort when every explicit level collapses)
    const bool force_impl = NV_TENSORRT_MAJOR < 11 && prec == "int8" && getenv("XV_TRT_IMPLICIT") && atoi(getenv("XV_TRT_IMPLICIT"));
    IHostMemory *ser = force_impl ? nullptr : try_build(false, false, ql0);
    if (!ser && !force_impl) { fprintf(stderr, "trt: build failed, retrying with strided convolutions as stride 1 + slice\n"); split = true; ser = try_build(false, true, ql0); if (!ser) split = false; }
    // INT8: fewer quantized convolutions (the compiler backend has no implementation for some quantized graphs)
    for (ql = ql0 + 1; !ser && !force_impl && prec == "int8" && ql <= 3; ++ql) {
        fprintf(stderr, "trt: INT8 build failed, retrying with quantization level %d\n", ql);
        ser = try_build(false, false, ql);
        if (!ser) { split = true; ser = try_build(false, true, ql); if (!ser) split = false; }
    }
    if (ser && ql > ql0) --ql;
    if (!ser) ql = ql0;
    bool impl = false;
#if NV_TENSORRT_MAJOR < 11
    if (!ser && prec == "int8") {
        fprintf(stderr, "trt: explicit INT8 has no implementation, retrying with implicit INT8 (dynamic ranges, TensorRT 10)\n");
        impl = weak = true; ser = try_build(true, false, ql0, true);
        if (!ser) { impl = weak = false; }
    }
#endif
    // smaller max batch (the compiler backend has no implementation for some large models at large batches,
    // not predictable from the tensor sizes)
    const int mb0 = max_batch;
    (void)mb0;                   // used by the TensorRT 10 fallbacks only
    while (!ser && max_batch > 4) {
        max_batch /= 2;
        fprintf(stderr, "trt: build failed, retrying with max batch %d\n", max_batch);
        ser = try_build(false, false, ql0);
#if NV_TENSORRT_MAJOR < 11
        if (!ser && prec == "int8") { impl = weak = true; ser = try_build(true, false, ql0, true); if (!ser) impl = weak = false; }
#endif
    }
#if NV_TENSORRT_MAJOR < 11
    // INT8: no implementation with the tactics timed at the max batch -> timed at batch 1 (such an engine can
    // compute images after the first wrongly at batch > 1: verify.py checks and rebuilds it with -maxbatch 1
    // when it does)
    if (!ser && prec == "int8" && mb0 > 1) {
        max_batch = mb0; opt1 = true;
        fprintf(stderr, "trt: INT8 build failed with max-batch tactics, retrying with tactics timed at batch 1\n");
        ser = try_build(false, false, ql0);
        if (!ser) { impl = weak = true; ser = try_build(true, false, ql0, true); if (!ser) impl = weak = false; }
        if (!ser) opt1 = false;
    }
#endif
#if NV_TENSORRT_MAJOR < 11
    if (!ser) {
        max_batch = mb0;
        fprintf(stderr, "trt: retrying weakly typed (TensorRT 10)\n"); weak = true; ser = try_build(true, false, ql0);
        if (!ser) { split = true; ser = try_build(true, true, ql0); }
    }
#endif
    if (!ser) error("trt: engine build failed", DARKNET_LOC);
    std::ofstream f(engine_path, std::ios::binary);
    // header: magic, version, max batch, min / max hw, then the serialized engine
    const int hdr[5] = { 0x58565452, NV_TENSORRT_MAJOR, max_batch, fixed ? S : Smin, Smax };
    f.write((const char *)hdr, sizeof(hdr));
    f.write((const char *)ser->data(), (std::streamsize)ser->size());
    fprintf(stderr, "trt: %s (TensorRT %d.%d, %s%s, max batch %d, %s %d-%d) -> %s, %.1f MB\n", cfg, NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, prec.c_str(),
            (std::string(weak ? " weakly typed" : "") + (split ? " split strides" : "") + (impl ? " implicit" : "") + (opt1 ? " opt batch 1" : "") + (ql ? " qlevel " + std::to_string(ql) : "")).c_str(), max_batch, fixed ? "fixed" : "hw", fixed ? S : Smin, Smax, engine_path, ser->size() / 1e6);
    delete ser;
    free_network(*net); free(net);
    return 0;
}

extern "C" void *xv_trt_load(network *net, const char *engine_path)
{
    register_plugins();
    initLibNvInferPlugins(&g_log, "");
    std::vector<char> d = read_file(engine_path);
    const int *hdr = (const int *)d.data();
    if (d.size() < 20 || hdr[0] != 0x58565452) error("trt: not a darknet TensorRT engine", DARKNET_LOC);
    if (hdr[1] != NV_TENSORRT_MAJOR) error("trt: engine built with another TensorRT major version", DARKNET_LOC);
    Engine *e = new Engine;
    e->max_batch = hdr[2]; e->min_hw = hdr[3]; e->max_hw = hdr[4];
    e->rt = createInferRuntime(g_log);
    e->eng = e->rt->deserializeCudaEngine(d.data() + 20, d.size() - 20);
    if (!e->eng) error("trt: engine deserialization failed", DARKNET_LOC);
    e->ctx = e->eng->createExecutionContext();
    for (int i = 0; i < e->eng->getNbIOTensors(); ++i) {
        const char *nm = e->eng->getIOTensorName(i);
        if (e->eng->getTensorIOMode(nm) == TensorIOMode::kOUTPUT) e->outs.push_back(atoi(nm + 1));
    }
    net->xv_trt = e;
    fprintf(stderr, "trt: engine %s, %d outputs, max batch %d, device memory %.2f GB\n", engine_path, (int)e->outs.size(), e->max_batch,
            (double)e->eng->getDeviceMemorySizeV2() / (1ULL << 30));
    return e;
}

extern "C" int xv_trt_max_batch(network *net) { return net->xv_trt ? ((Engine *)net->xv_trt)->max_batch : 0; }

// runs the engine on net->input_state_gpu (net->batch x C x H x W), then darknet's detection layers
extern "C" void xv_trt_forward(network *net, float *input_gpu)
{
    Engine *e = (Engine *)net->xv_trt;
    cudaStream_t st = get_cuda_stream();
    e->ctx->setInputShape("data", Dims4{ net->batch, net->c, net->h, net->w });
    e->ctx->setTensorAddress("data", input_gpu);
    for (int s : e->outs) e->ctx->setTensorAddress(("L" + std::to_string(s)).c_str(), net->layers[s].output_gpu);
    if (!e->ctx->enqueueV3(st)) error("trt: enqueue failed", DARKNET_LOC);
    network_state state;
    memset(&state, 0, sizeof(state));
    state.net = *net;
    state.workspace = net->workspace;
    for (int i = 0; i < net->n; ++i) {
        layer &l = net->layers[i];
        const bool det = l.type == YOLO || l.type == YOLO_AF || (l.type == XV_OP && xv_op_is_detr(&l));
        if (!det) continue;
        state.index = i;
        state.input = net->layers[i - 1].output_gpu;
        l.forward_gpu(l, state);
    }
}

// INT8 calibration: per convolution, the |max| (99.99th percentile) of its input over the calibration images, preprocessed
// as the model's evaluation ([net] xv_*), at the network size. Two passes: the range, then a 4096-bin histogram.
// Output lines "<conv layer index> <amax>" (darknet trt build -precision int8 -calib <file>).
extern "C" int xv_trt_calib(const char *cfg, const char *weights, const char *list, const char *outp, int nimg)
{
    network *net = load_network_custom((char *)cfg, (char *)weights, 1, 1);
    fuse_conv_batchnorm(*net);
    std::vector<std::string> paths;
    { std::ifstream f(list); std::string ln; while (std::getline(f, ln) && (int)paths.size() < nimg) if (!ln.empty()) paths.push_back(ln); }
    if (paths.empty()) error("trt calib: empty image list", DARKNET_LOC);
    std::vector<int> convs;
    for (int i = 0; i < net->n; ++i) if (net->layers[i].type == CONVOLUTIONAL) convs.push_back(i);
    const int NB = 4096;
    std::vector<float> mx(convs.size(), 0.f);
    std::vector<std::vector<double>> hist(convs.size(), std::vector<double>(NB, 0));
    std::vector<float> buf, in((size_t)net->c * net->w * net->h);
    std::vector<float> omx(net->n, 0.f);              // max |output| of every layer (TensorRT 10 implicit INT8 ranges)
    const size_t nimg_o = std::min<size_t>(64, paths.size());
    // a convolution reading a concatenation ([route] of several layers): the |max| of every concatenated source
    std::vector<std::vector<float>> segmx(convs.size());
    auto segs = [&](int i) {                          // element counts of the sources of conv i's input concat (empty: none)
        std::vector<size_t> v;
        if (i == 0) return v;
        const layer *rp = &net->layers[i - 1];
        while (rp->type == ROUTE && rp->n == 1 && rp->groups <= 1) rp = &net->layers[rp->input_layers[0]];   // [route] of one layer
        const layer &r = *rp;
        if (r.type != ROUTE || r.n < 2) return v;
        for (int k = 0; k < r.n; ++k) v.push_back((size_t)net->layers[r.input_layers[k]].outputs / (r.groups > 1 ? r.groups : 1));
        return v;
    };
    for (int pass = 0; pass < 2; ++pass) {
        for (size_t p = 0; p < paths.size(); ++p) {
            xv_xform xf;
            image im = xv_load_image(paths[p].c_str(), &net->xv, net->w, net->w, net->h, &xf);
            memcpy(in.data(), im.data, in.size() * sizeof(float));
            free_image(im);
            network_predict(*net, in.data());
            for (size_t k = 0; k < convs.size(); ++k) {
                const int i = convs[k];
                const float *x; size_t n;
                if (i == 0) { x = in.data(); n = in.size(); }
                else {
                    layer &pl = net->layers[i - 1];
                    n = (size_t)pl.outputs; buf.resize(n);
                    cuda_pull_array(pl.output_gpu, buf.data(), n); x = buf.data();
                }
                if (pass == 0) {
                    float m = mx[k]; for (size_t j = 0; j < n; ++j) m = fmaxf(m, fabsf(x[j])); mx[k] = m;
                    const std::vector<size_t> sg = segs(i);
                    if (!sg.empty()) {
                        segmx[k].resize(sg.size(), 0.f);
                        size_t o = 0;
                        for (size_t q = 0; q < sg.size() && o + sg[q] <= n; o += sg[q], ++q)
                            for (size_t j = o; j < o + sg[q]; ++j) segmx[k][q] = fmaxf(segmx[k][q], fabsf(x[j]));
                    }
                }
                else if (mx[k] > 0) {
                    const float sc = NB / mx[k];
                    for (size_t j = 0; j < n; ++j) { int b = (int)(fabsf(x[j]) * sc); hist[k][b < NB ? b : NB - 1] += 1; }
                }
            }
            if (pass == 0 && p < nimg_o)
                for (int i = 0; i < net->n; ++i) {
                    layer &ll = net->layers[i];
                    if (!ll.output_gpu || ll.outputs <= 0 || ll.type == YOLO || ll.type == YOLO_AF) continue;
                    buf.resize((size_t)ll.outputs); cuda_pull_array(ll.output_gpu, buf.data(), (size_t)ll.outputs);
                    float m = omx[i]; for (float v : buf) m = fmaxf(m, fabsf(v)); omx[i] = m;
                }
            if (p % 64 == 0) fprintf(stderr, "trt calib pass %d: %zu / %zu\n", pass + 1, p, paths.size());
        }
    }
    FILE *f = fopen(outp, "w");
    if (!f) error("trt calib: cannot write the output", DARKNET_LOC);
    for (size_t k = 0; k < convs.size(); ++k) {
        double tot = 0, acc = 0; for (double h : hist[k]) tot += h;
        int b = NB - 1;
        for (int j = 0; j < NB; ++j) { acc += hist[k][j]; if (acc >= 0.9999 * tot) { b = j; break; } }
        const float a = mx[k] > 0 ? mx[k] * (b + 1) / NB : 1.f;
        fprintf(f, "%d %.8g\n", convs[k], a);
        fprintf(f, "m %d %.8g\n", convs[k], mx[k]);   // the true |max| (outlier channels: max >> the clipped amax)
        if (!segmx[k].empty()) {                      // "r <conv> <max of source 1> <max of source 2> ..."
            fprintf(f, "r %d", convs[k]);
            for (float m : segmx[k]) fprintf(f, " %.8g", m);
            fprintf(f, "\n");
        }
    }
    for (int i = 0; i < net->n; ++i) if (omx[i] > 0) fprintf(f, "o %d %.8g\n", i, omx[i]);
    fclose(f);
    fprintf(stderr, "trt calib: %zu convolutions, %zu images -> %s\n", convs.size(), paths.size(), outp);
    free_network(*net); free(net);
    return 0;
}
