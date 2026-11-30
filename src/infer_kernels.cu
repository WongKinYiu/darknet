// inference speed options (GPU). Each is an environment variable (also set by `detector` command-line flags,
// see detector.c):
//   DARKNET_FP16_CONV=all   FP16 (CUDNN_HALF) for every conv with groups 1 at inference, also 1x1 and channels % 8 != 0
//                           (default rule: layer > 0, c % 8 == 0, n % 8 == 0, size > 1)
//   DARKNET_FUSED_EPILOGUE  1: conv output = activation(FP16->FP32(conv) + bias) in one kernel at inference (fused BN
//                           convs; linear / leaky / logistic / relu / swish); 0: convert, add_bias and activation kernels.
//                           Same float operations in the same order: bit-identical outputs.
//   DARKNET_FP16_SHARE=1    an FP16-path conv whose input is a conv output takes the FP16 copy the producer's fused
//                           epilogue wrote (same __float2half values) instead of converting it again
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "dark_cuda.h"
#include "infer_opt.h"

half *cuda_make_f16_from_f32_array(float *src, size_t n);   /* convolutional_kernels.cu */

static int env_int(const char *k, int def)
{
    const char *v = getenv(k);
    return (v && *v) ? atoi(v) : def;
}

extern "C" int dn_infer_fp16_all(void)
{
    static int v = -1;
    if (v < 0) { const char *e = getenv("DARKNET_FP16_CONV"); v = (e && !strcmp(e, "all")) ? 1 : 0; }
    return v;
}

extern "C" int dn_infer_fused_epilogue(void)
{
    static int v = -1;
    if (v < 0) v = env_int("DARKNET_FUSED_EPILOGUE", DN_FUSED_EPILOGUE_DEFAULT);
    return v;
}

extern "C" int dn_fused_act_supported(ACTIVATION a)
{
    return a == LINEAR || a == LEAKY || a == LOGISTIC || a == RELU || a == SWISH;
}

// identical expressions to activation_kernels.cu (logistic_activate_kernel, leaky_activate_kernel, relu, swish)
template <int ACT> __device__ __forceinline__ float act_f(float x)
{
    if (ACT == LEAKY) return (x > 0) ? x : .1f * x;
    if (ACT == LOGISTIC) return 1.f / (1.f + expf(-x));
    if (ACT == RELU) return x * (x > 0);
    if (ACT == SWISH) { const float s = 1.f / (1.f + expf(-x)); return x * s; }
    return x;
}

// 2D grid: x over the spatial size of one (image, channel) plane, y over the planes (grid-stride beyond 65535)
template <int ACT, int HALF> __global__ void fused_bias_act_kernel(const void *in, const float *bias, float *out, __half *out16, int planes, int n, int size)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= size) return;
    for (int p = blockIdx.y; p < planes; p += gridDim.y) {
        const size_t i = (size_t)p * size + x;
        float v = HALF ? __half2float(((const __half *)in)[i]) : ((const float *)in)[i];
        v += bias[p % n];
        const float o = act_f<ACT>(v);
        out[i] = o;
        if (out16) out16[i] = __float2half(o);   /* = cuda_convert_f32_to_f16 of the output */
    }
}

template <int HALF> static void launch(const void *in, const float *bias, float *out, __half *o16, int planes, int n, int size, ACTIVATION a)
{
    const dim3 g((unsigned)((size + BLOCK - 1) / BLOCK), (unsigned)(planes < 65535 ? planes : 65535));
    cudaStream_t s = get_cuda_stream();
    switch (a) {
    case LEAKY:    fused_bias_act_kernel<LEAKY, HALF><<<g, BLOCK, 0, s>>>(in, bias, out, o16, planes, n, size); break;
    case LOGISTIC: fused_bias_act_kernel<LOGISTIC, HALF><<<g, BLOCK, 0, s>>>(in, bias, out, o16, planes, n, size); break;
    case RELU:     fused_bias_act_kernel<RELU, HALF><<<g, BLOCK, 0, s>>>(in, bias, out, o16, planes, n, size); break;
    case SWISH:    fused_bias_act_kernel<SWISH, HALF><<<g, BLOCK, 0, s>>>(in, bias, out, o16, planes, n, size); break;
    default:       fused_bias_act_kernel<LINEAR, HALF><<<g, BLOCK, 0, s>>>(in, bias, out, o16, planes, n, size); break;
    }
    CHECK_CUDA(cudaPeekAtLastError());
}

extern "C" void dn_fused_bias_act_gpu(const void *in, int in_half, const float *bias, float *out, int batch, int n, int size, ACTIVATION a,
                                      void *out16)
{
    if (in_half) launch<1>(in, bias, out, (__half *)out16, batch * n, n, size, a);
    else launch<0>(in, bias, out, (__half *)out16, batch * n, n, size, a);
}

extern "C" int dn_infer_fp16_share(void)
{
    static int v = -1;
    if (v < 0) v = env_int("DARKNET_FP16_SHARE", DN_FP16_SHARE_DEFAULT);
    return v;
}

int dn_fwd_pass = 0;

/* consumer side (conv FP16 path, inference): the FP16 copy of the producer of `input` if it holds this pass's output;
   otherwise ask the producer to write one from the next pass on (allocated here, outside any graph capture) */
extern "C" void *dn_fp16_shared_input(network_state *state, const float *input, size_t n)
{
    int i;
    if (!dn_infer_fp16_share()) return NULL;
    for (i = state->index - 1; i >= 0; --i) {
        layer *p = &state->net.layers[i];
        if (p->output_gpu != input) continue;
        if (p->type != CONVOLUTIONAL || (size_t)p->batch * p->outputs != n) return NULL;
        if (p->out16_want && p->out16_pass == dn_fwd_pass && p->out16_gpu) return p->out16_gpu;
        if (p->out16_cap < n) {
            if (p->out16_gpu) cuda_free(p->out16_gpu);
            p->out16_gpu = (float *)cuda_make_f16_from_f32_array(NULL, n);
            p->out16_cap = n;
        }
        p->out16_want = 1;
        return NULL;
    }
    return NULL;
}
