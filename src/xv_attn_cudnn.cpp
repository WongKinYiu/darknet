// cuDNN fused SDPA backend of [attention] (src/xv_attention_kernels.cu dispatch), via the header-only
// cudnn-frontend (3rdparty/cudnn_frontend, 1.32.3). cuDNN selects its own flash-attention engine for the GPU:
// the FA3-class (Hopper, WGMMA / TMA) and FA4-class (Blackwell SM100, tcgen05 / TMEM) kernels are only reachable
// this way from darknet; on SM80 / SM89 / SM120 it competes with the FA2 kernel in the auto timing.
// Q / K / V are packed to FP16 [batch * area][heads][tokens][dp] (dims zero-padded to a multiple of 8: zero dims do not
// change Q K^T; padded V dims are dropped), the output unpacked to darknet's channel-major FP32. One graph per shape.
#if defined(GPU) && defined(CUDNN)
#include <cuda_runtime.h>
#include <cudnn.h>
#include <map>
#include <memory>
#include <tuple>
#include <unordered_map>
#include <mutex>
#include <cstdio>
#include "cudnn_frontend.h"

#include "xv_attention_layer.h"
extern "C" {
cudnnHandle_t cudnn_handle();
void xv_attn_pack(const float *src, void *dst, int batch, int n_tok, int area, int heads, long sb, int off, int hs, int d, int dp, cudaStream_t st);
void xv_attn_unpack(const void *src, float *out, int batch, int n_tok, int area, int heads, long ob, int dv, int dvp, cudaStream_t st);
}

namespace fe = cudnn_frontend;

// the frontend's dynamic-loading handle: the cuDNN darknet links (dlopen returns the loaded library)
#ifdef _WIN32
namespace cudnn_frontend { HMODULE cudnn_dlhandle = nullptr; }
static bool xv_cudnn_dl() { if (!fe::cudnn_dlhandle) fe::cudnn_dlhandle = LoadLibraryA("cudnn64_9.dll"); return fe::cudnn_dlhandle != nullptr; }
#else
#include <dlfcn.h>
namespace cudnn_frontend { void *cudnn_dlhandle = nullptr; }
static bool xv_cudnn_dl()
{
    if (!fe::cudnn_dlhandle) fe::cudnn_dlhandle = dlopen("libcudnn.so.9", RTLD_NOW | RTLD_GLOBAL);
    if (!fe::cudnn_dlhandle) fe::cudnn_dlhandle = dlopen("libcudnn.so", RTLD_NOW | RTLD_GLOBAL);
    return fe::cudnn_dlhandle != nullptr;
}
#endif

namespace {
struct Plan {
    std::shared_ptr<fe::graph::Graph> g;
    void *ws = nullptr; int64_t ws_size = 0;
    void *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;   // FP16 staging buffers
    bool ok = false;
};
typedef std::tuple<int, int, int, int, int, int, float, int> Key;   // device, B*area, heads, na, dp, dvp, scale, -
std::map<Key, Plan> g_plans;
std::mutex g_mu;

int round8(int x) { return (x + 7) / 8 * 8; }

Plan *get_plan(const xv_attn *a, int batch, int n_tok)
{
    int dev = 0;
    cudaGetDevice(&dev);
    const int B = batch * a->area, H = a->heads, S = n_tok / a->area;
    const int dp = round8(a->head_dim > a->v_dim ? a->head_dim : a->v_dim), dvp = dp;
    Key key(dev, B, H, S, dp, dvp, a->scale, 0);
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_plans.find(key);
    if (it != g_plans.end()) return it->second.ok ? &it->second : nullptr;
    Plan &p = g_plans[key];
    if (!xv_cudnn_dl()) return nullptr;
    try {
        auto g = std::make_shared<fe::graph::Graph>();
        g->set_io_data_type(fe::DataType_t::HALF).set_intermediate_data_type(fe::DataType_t::FLOAT).set_compute_data_type(fe::DataType_t::FLOAT);
        const int64_t b = B, h = H, s = S, d = dp;
        auto mk = [&](const char *name, int64_t uid, int64_t dd) {
            return g->tensor(fe::graph::Tensor_attributes().set_name(name).set_uid(uid).set_dim({b, h, s, dd}).set_stride({h * s * dd, s * dd, dd, 1}));
        };
        auto Q = mk("Q", 1, d), K = mk("K", 2, d), V = mk("V", 3, dvp);
        auto opt = fe::graph::SDPA_attributes().set_name("xv_sdpa").set_generate_stats(false).set_attn_scale(a->scale).set_causal_mask(false);
        auto res = g->sdpa(Q, K, V, opt);
        auto O = res[0];
        O->set_output(true).set_dim({b, h, s, (int64_t)dvp}).set_stride({h * s * dvp, s * dvp, (int64_t)dvp, 1}).set_uid(4);
        cudnnHandle_t hd = cudnn_handle();
        if (!g->validate().is_good() || !g->build_operation_graph(hd).is_good() || !g->create_execution_plans({fe::HeurMode_t::A}).is_good() ||
            !g->check_support(hd).is_good() || !g->build_plans(hd).is_good()) {
            if (getenv("DARKNET_ATTN_VERBOSE")) fprintf(stderr, "[attention] cudnn SDPA: not supported for B %d H %d S %d d %d\n", B, H, S, dp);
            return nullptr;
        }
        int64_t ws = 0;
        g->get_workspace_size(ws);
        p.ws_size = ws;
        if (ws > 0 && cudaMalloc(&p.ws, ws) != cudaSuccess) return nullptr;
        const size_t nq = (size_t)B * H * S * dp, nv = (size_t)B * H * S * dvp;
        if (cudaMalloc(&p.q, nq * 2) != cudaSuccess || cudaMalloc(&p.k, nq * 2) != cudaSuccess ||
            cudaMalloc(&p.v, nv * 2) != cudaSuccess || cudaMalloc(&p.o, nv * 2) != cudaSuccess) return nullptr;
        p.g = g;
        p.ok = true;
        return &p;
    } catch (const std::exception &e) {
        if (getenv("DARKNET_ATTN_VERBOSE")) fprintf(stderr, "[attention] cudnn SDPA: %s\n", e.what());
        return nullptr;
    }
}
}  // namespace

extern "C" int xv_attn_cudnn_supported(const xv_attn *a, int sm)
{
    const int dp = round8(a->head_dim > a->v_dim ? a->head_dim : a->v_dim);
    return sm >= 80 && dp <= 128 && !getenv("DARKNET_ATTN_NO_CUDNN");
}

extern "C" int xv_attn_cudnn_run(const xv_attn *a, const float *q, const float *k, const float *v, float *out, int batch, int n_tok,
                                 long qsb, long ksb, long vsb, long osb, cudaStream_t st)
{
    Plan *p = get_plan(a, batch, n_tok);
    if (!p) return 0;
    const int dp = round8(a->head_dim > a->v_dim ? a->head_dim : a->v_dim), dvp = dp;
    xv_attn_pack(q, p->q, batch, n_tok, a->area, a->heads, qsb, a->off[0], a->hs[0], a->head_dim, dp, st);
    xv_attn_pack(k, p->k, batch, n_tok, a->area, a->heads, ksb, a->off[1], a->hs[1], a->head_dim, dp, st);
    xv_attn_pack(v, p->v, batch, n_tok, a->area, a->heads, vsb, a->off[2], a->hs[2], a->v_dim, dvp, st);
    cudnnHandle_t hd = cudnn_handle();
    cudnnSetStream(hd, st);
    std::unordered_map<int64_t, void *> pack = { { 1, p->q }, { 2, p->k }, { 3, p->v }, { 4, p->o } };
    if (!p->g->execute(hd, pack, p->ws).is_good()) return 0;
    xv_attn_unpack(p->o, out, batch, n_tok, a->area, a->heads, osb, a->v_dim, dvp, st);
    return 1;
}
#endif
