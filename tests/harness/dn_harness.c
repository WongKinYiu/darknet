/*
 * dn_harness: deterministic differential-test driver for darknet layers/networks.
 *
 *   dn_harness <cfg> <out.bin> [--gpu] [--train] [--seed N] [--weights W] [--input IMG.bin] [--binary-weights]
 *
 * - All parameters and inputs come from a portable PRNG (splitmix64), not rand(),
 *   so a dump made on Linux can be compared with one made on Windows.
 * - Writes every layer's output (and, with --train, delta / *_updates after
 *   backward, and parameters after update_network) to a simple little-endian
 *   record file: [u32 name_len][name][u64 count][count * f32].
 * - Uses this fork's internal API (conv_wgen.h, ddp.h, yolov7_optim.h), so it
 *   builds against this source tree only.
 * - Plain C (C11 subset) so it builds with GCC (C23) and MSVC (C17).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#include "conv_wgen.h"
#include "darknet.h"
#include "network.h"
#include "parser.h"
#include "utils.h"
#include "dark_cuda.h"
#include "image.h"
#include "convolutional_layer.h"   /* cuda_convert_f32_to_f16 */
#include "yolov7_optim.h"
#include "ddp.h"
#include <pthread.h>

/* crash diagnostics (Linux/glibc only; no-op elsewhere) */
#if defined(__linux__) && defined(__GLIBC__)
#include <signal.h>
#include <execinfo.h>
#include <unistd.h>
static void crash_handler(int sig)
{
    void *bt[64];
    int n = backtrace(bt, 64);
    char msg[64];
    int len = snprintf(msg, sizeof(msg), "\n*** dn_harness: signal %d, backtrace:\n", sig);
    if (len > 0) { ssize_t w = write(2, msg, (size_t)len); (void)w; }
    backtrace_symbols_fd(bt, n, 2);
    signal(sig, SIG_DFL);
    raise(sig);
}
static void install_crash_handler(void)
{
    signal(SIGSEGV, crash_handler);
    signal(SIGFPE, crash_handler);
    signal(SIGABRT, crash_handler);
}
#else
static void install_crash_handler(void) {}
#endif

/* ---------------- portable PRNG ---------------- */
static uint64_t g_state = 0x12345678ULL;
static uint64_t splitmix64(void)
{
    uint64_t z = (g_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float urand(float lo, float hi)   /* uniform in [lo, hi) with 24-bit mantissa */
{
    return lo + (hi - lo) * (float)((splitmix64() >> 40) * (1.0 / 16777216.0));
}
static void fill(float *p, size_t n, float lo, float hi)
{
    size_t i;
    if (!p) return;
    for (i = 0; i < n; ++i) p[i] = urand(lo, hi);
}

/* ---------------- dump file ---------------- */
static FILE *g_out;
static void dump(const char *name, const float *p, size_t n)
{
    uint32_t len = (uint32_t)strlen(name);
    uint64_t cnt = (uint64_t)n;
    if (!p || n == 0) return;
    fwrite(&len, 4, 1, g_out);
    fwrite(name, 1, len, g_out);
    fwrite(&cnt, 8, 1, g_out);
    fwrite(p, sizeof(float), n, g_out);
}

/* parameter counts per layer type */
typedef struct { size_t w, ch; } pcount;
static pcount param_count(const layer *l)
{
    pcount c = {0, 0};
    switch (l->type) {
    case CONVOLUTIONAL:   c.w = (size_t)l->nweights;               c.ch = (size_t)l->n; break;
    case DECONVOLUTIONAL: c.w = (size_t)l->c * l->n * l->size * l->size; c.ch = (size_t)l->n; break;
    case CONNECTED:       c.w = (size_t)l->inputs * l->outputs;   c.ch = (size_t)l->outputs; break;
    case BATCHNORM:       c.w = 0;                                 c.ch = (size_t)l->c; break;
    case SHORTCUT:        c.w = (size_t)l->nweights;               c.ch = 0; break;
    default: break;
    }
    return c;
}

#define MAX_SUB 32
/* Only recurrent layers own sub-layers whose parameters live in the weights file.
   CONVOLUTIONAL/MAXPOOL use input_layer for the fixed anti-aliasing blur kernel,
   which must NOT be re-initialised (it is not saved/loaded). */
static int sub_layers(layer *l, layer **out)
{
    int k = 0;
    if (!(l->type == RNN || l->type == GRU || l->type == LSTM || l->type == CONV_LSTM || l->type == CRNN))
        return 0;
    layer *cand[] = { l->input_layer, l->self_layer, l->output_layer,
                      l->wz, l->uz, l->wr, l->ur, l->wh, l->uh,
                      l->uo, l->wo, l->vo, l->uf, l->wf, l->vf, l->ui, l->wi, l->vi, l->ug, l->wg,
                      l->input_z_layer, l->state_z_layer, l->input_r_layer, l->state_r_layer,
                      l->input_h_layer, l->state_h_layer };
    size_t i;
    for (i = 0; i < sizeof(cand) / sizeof(cand[0]) && k < MAX_SUB; ++i)
        if (cand[i]) out[k++] = cand[i];
    return k;
}

static void init_params(layer *l)
{
    layer *sub[MAX_SUB];
    int k, ns = sub_layers(l, sub);
    pcount c = param_count(l);
    for (k = 0; k < ns; ++k) init_params(sub[k]);
    if (l->share_layer) return;            /* shares arrays with an earlier layer */
    if (c.w) {
        size_t fan_in = c.ch ? c.w / c.ch : c.w;
        float a = (float)sqrt(3.0 / (double)(fan_in ? fan_in : 1));
        if (l->type == SHORTCUT) a = 1.0f;
        fill(l->weights, c.w, -a, a);
    }
    if (c.ch) {
        fill(l->biases, c.ch, -0.1f, 0.1f);
        if (l->batch_normalize || l->type == BATCHNORM) {
            fill(l->scales, c.ch, 0.5f, 1.5f);
            fill(l->rolling_mean, c.ch, -0.1f, 0.1f);
            fill(l->rolling_variance, c.ch, 0.5f, 1.5f);
        }
    }
}

static void dump_params(const char *pfx, layer *l, int idx)
{
    char name[256];
    layer *sub[MAX_SUB];
    int k, ns = sub_layers(l, sub);
    pcount c = param_count(l);
    for (k = 0; k < ns; ++k) {
        snprintf(name, sizeof(name), "%s.sub%d", pfx, k);
        dump_params(name, sub[k], idx);
    }
    if (l->share_layer) return;
    if (l->type == IMPLICIT) c.w = (size_t)l->nweights;   /* dumped, but not re-initialised by init_params */
    snprintf(name, sizeof(name), "%s.weights", pfx); dump(name, l->weights, c.w);
    snprintf(name, sizeof(name), "%s.biases", pfx);  dump(name, l->biases, c.ch);
    for (k = 0; k < l->wgen_nt; ++k) {   /* re-parameterised kernel tensors (src/conv_wgen.c) */
        snprintf(name, sizeof(name), "%s.wgen%d", pfx, k); dump(name, l->wgen_p[k], l->wgen_n[k]);
    }
    if (l->batch_normalize || l->type == BATCHNORM) {
        snprintf(name, sizeof(name), "%s.scales", pfx);           dump(name, l->scales, c.ch);
        snprintf(name, sizeof(name), "%s.rolling_mean", pfx);     dump(name, l->rolling_mean, c.ch);
        snprintf(name, sizeof(name), "%s.rolling_variance", pfx); dump(name, l->rolling_variance, c.ch);
    }
}

static void dump_updates(const char *pfx, layer *l)
{
    char name[256];
    layer *sub[MAX_SUB];
    int k, ns = sub_layers(l, sub);
    pcount c = param_count(l);
    for (k = 0; k < ns; ++k) {
        snprintf(name, sizeof(name), "%s.sub%d", pfx, k);
        dump_updates(name, sub[k]);
    }
    if (l->share_layer) return;
    snprintf(name, sizeof(name), "%s.weight_updates", pfx); dump(name, l->weight_updates, c.w);
    snprintf(name, sizeof(name), "%s.bias_updates", pfx);   dump(name, l->bias_updates, c.ch);
    if (l->batch_normalize || l->type == BATCHNORM) {
        snprintf(name, sizeof(name), "%s.scale_updates", pfx); dump(name, l->scale_updates, c.ch);
    }
}

#ifdef GPU
static void pull(float *gpu, float *cpu, size_t n) { if (gpu && cpu && n) cuda_pull_array(gpu, cpu, n); }
static void pull_params(layer *l, int updates)
{
    layer *sub[MAX_SUB];
    int k, ns = sub_layers(l, sub);
    pcount c = param_count(l);
    for (k = 0; k < ns; ++k) pull_params(sub[k], updates);
    if (l->share_layer) return;
    if (updates) {
        pull(l->weight_updates_gpu, l->weight_updates, c.w);
        pull(l->bias_updates_gpu, l->bias_updates, c.ch);
        if (l->batch_normalize || l->type == BATCHNORM) pull(l->scale_updates_gpu, l->scale_updates, c.ch);
    } else {
        if (l->type == IMPLICIT) c.w = (size_t)l->nweights;
#ifdef GPU
        if (l->wgen && gpu_index >= 0) { conv_wgen_generate_gpu(l, 1); conv_wgen_pull(l); }
#endif
        pull(l->weights_gpu, l->weights, c.w);
        pull(l->biases_gpu, l->biases, c.ch);
        if (l->batch_normalize || l->type == BATCHNORM) {
            pull(l->scales_gpu, l->scales, c.ch);
            pull(l->rolling_mean_gpu, l->rolling_mean, c.ch);
            pull(l->rolling_variance_gpu, l->rolling_variance, c.ch);
        }
    }
}
#endif

/* what: 1 = output, 2 = delta. GPU builds may not allocate the CPU-side copy,
   so pull into a scratch buffer instead of the layer's own array. */
static void dump_layers(network *net, const char *stage, int what)
{
    int i;
    char name[256];
    for (i = 0; i < net->n; ++i) {
        layer *l = &net->layers[i];
        size_t n = (size_t)l->outputs * l->batch;
        float *cpu = (what == 1) ? l->output : l->delta;
        float *tmp = NULL;
#ifdef GPU
        /* REGION on GPU: the final output is computed by the CPU code into l->output
           (network_predict_gpu deliberately does not pull it), so read the CPU copy. */
        if (gpu_index >= 0 && !(l->type == REGION && what == 1)) {
            float *gpu = (what == 1) ? l->output_gpu : l->delta_gpu;
            if (!gpu) continue;
            tmp = (float *)xcalloc(n, sizeof(float));
            cuda_pull_array(gpu, tmp, n);
            cpu = tmp;
        }
#endif
        snprintf(name, sizeof(name), "%s.L%03d.%s.%s", stage, i, get_layer_string(l->type),
                 what == 1 ? "output" : "delta");
        dump(name, cpu, n);
        free(tmp);
    }
}

/* synthetic ground truth for the last layer */
static float *make_truth(network *net, size_t *sz)
{
    layer *last = &net->layers[net->n - 1];
    size_t per = last->truths ? (size_t)last->truths : (size_t)get_network_output_size(*net);
    size_t n = per * net->batch, b;
    float *t = (float *)xcalloc(n, sizeof(float));
    for (b = 0; b < (size_t)net->batch; ++b) {
        float *tb = t + b * per;
        if (last->type == DETECTION) {
            /* yolov1: per cell [is_obj, one-hot classes..., x y w h] */
            int locs = last->side * last->side, k, cls = last->classes, st = 1 + last->coords + cls;
            for (k = 0; k < locs && (size_t)(k + 1) * st <= per; ++k) {
                float *c = tb + (size_t)k * st;
                if (splitmix64() % 4 == 0) {
                    c[0] = 1.0f;
                    c[1 + splitmix64() % (uint64_t)cls] = 1.0f;
                    c[1 + cls + 0] = urand(0.1f, 0.9f);
                    c[1 + cls + 1] = urand(0.1f, 0.9f);
                    c[1 + cls + 2] = urand(0.05f, 0.5f);
                    c[1 + cls + 3] = urand(0.05f, 0.5f);
                }
            }
        } else if (last->type == YOLO || last->type == GAUSSIAN_YOLO || last->type == REGION) {
            /* yolo/region/gaussian_yolo: [x y w h class track_id] (truth_size = 6) */
            int classes = last->classes > 0 ? last->classes : 1, k, nbox = 6;
            int ts = last->truth_size > 0 ? last->truth_size : 5;
            for (k = 0; k < nbox && (size_t)(k + 1) * ts <= per; ++k) {
                tb[k * ts + 0] = urand(0.15f, 0.85f);
                tb[k * ts + 1] = urand(0.15f, 0.85f);
                tb[k * ts + 2] = urand(0.05f, 0.5f);
                tb[k * ts + 3] = urand(0.05f, 0.5f);
                tb[k * ts + 4] = (float)(splitmix64() % (uint64_t)classes);
                if (ts > 5) tb[k * ts + 5] = (float)k;   /* track_id */
            }
        } else {
            tb[splitmix64() % per] = 1.0f;     /* one-hot */
        }
    }
    *sz = n;
    return t;
}

#ifdef GPU
/* --gpus N: data-parallel training steps (one thread per GPU, src/ddp.c); per step the stacked input holds
   N * batch images, rank r trains images [r*batch, (r+1)*batch) of it */
typedef struct { network *nets; const float *X, *Y; size_t in_n, tn; int steps, world; float *cost; } ddp_job;
typedef struct { ddp_job *j; int rank; } ddp_arg;
static void *ddp_rank_thread(void *p)
{
    ddp_arg *a = (ddp_arg *)p;
    ddp_job *j = a->j;
    network net = j->nets[a->rank];
    int k;
    cuda_set_device(a->rank);
    for (k = 0; k < j->steps; ++k) {
        size_t slot = (size_t)k * j->world + a->rank;
        if (net.mixed_precision && net.loss_scale_state) net.loss_scale = net.loss_scale_state[0];
        v7opt_broadcast_buffers(&net);
        j->cost[slot] = train_network_datum(net, (float *)j->X + slot * j->in_n, (float *)j->Y + slot * j->tn);
        v7opt_minibatch(&net);
    }
    return NULL;
}
#endif

int main(int argc, char **argv)
{
    const char *cfg, *outp, *weights = NULL, *input = NULL, *image_path = NULL, *truth_path = NULL;
    int steps = 0, train_images = 0, pre_delta = 0, ngpus = 1;
    int use_gpu = 0, train = 0, i, fwd_batch = 2, defaults = 0, binary_weights = 0;
    uint64_t seed = 1;
    network net;
    size_t in_n;
    float *x;
    char tmpw[1024];

    if (argc < 3) {
        fprintf(stderr, "usage: %s <cfg> <out.bin> [--gpu] [--train] [--seed N] [--weights W] [--input F] [--batch N]\n", argv[0]);
        return 2;
    }
    install_crash_handler();
    cfg = argv[1]; outp = argv[2];
    for (i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--gpu")) use_gpu = 1;
        else if (!strcmp(argv[i], "--train")) train = 1;
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--weights") && i + 1 < argc) weights = argv[++i];
        else if (!strcmp(argv[i], "--input") && i + 1 < argc) input = argv[++i];
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) fwd_batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--defaults")) defaults = 1;
        else if (!strcmp(argv[i], "--image") && i + 1 < argc) image_path = argv[++i];
        else if (!strcmp(argv[i], "--binary-weights")) binary_weights = 1;
        else if (!strcmp(argv[i], "--truth") && i + 1 < argc) truth_path = argv[++i];
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gpus") && i + 1 < argc) ngpus = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pre-delta")) pre_delta = 1;   /* CPU: dump each layer's delta before its backward */
        else if (!strcmp(argv[i], "--train-images") && i + 1 < argc) train_images = atoi(argv[++i]);
    }
    g_state = seed * 0x9E3779B97F4A7C15ULL + 1;

#ifdef GPU
    gpu_index = use_gpu ? 0 : -1;
    if (use_gpu) cuda_set_device(0);
#else
    if (use_gpu) { fprintf(stderr, "built without GPU\n"); return 2; }
    gpu_index = -1;
#endif

    /* train: batch=0 -> cfg batch, training allocations.
       fwd:   batch>0 -> inference-only allocations (the path `detector test` uses). */
    net = parse_network_cfg_custom((char *)cfg, train ? 0 : fwd_batch, 0);

    if (defaults) {
        /* default (constructor) values of BN / bias parameters, before any init or load.
           GPU: the values actually resident on the device. */
        g_out = fopen(outp, "wb");
        if (!g_out) { perror(outp); return 1; }
        for (i = 0; i < net.n; ++i) {
            layer *l = &net.layers[i];
            pcount c = param_count(l);
            char nm[128];
            float *tmp;
            struct { const char *n; float *cpu; float *gpu; } f[4];
            int k;
            if (!c.ch) continue;
            f[0].n = "biases"; f[0].cpu = l->biases; f[1].n = "scales"; f[1].cpu = l->scales;
            f[2].n = "rolling_mean"; f[2].cpu = l->rolling_mean; f[3].n = "rolling_variance"; f[3].cpu = l->rolling_variance;
#ifdef GPU
            f[0].gpu = l->biases_gpu; f[1].gpu = l->scales_gpu; f[2].gpu = l->rolling_mean_gpu; f[3].gpu = l->rolling_variance_gpu;
#else
            for (k = 0; k < 4; ++k) f[k].gpu = NULL;
#endif
            for (k = 0; k < 4; ++k) {
                if (k > 0 && !(l->batch_normalize || l->type == BATCHNORM)) continue;
                snprintf(nm, sizeof(nm), "defaults.L%03d.%s.%s", i, get_layer_string(l->type), f[k].n);
                dump(nm, f[k].cpu, c.ch);
#ifdef GPU
                if (gpu_index >= 0 && f[k].gpu) {
                    tmp = (float *)xcalloc(c.ch, sizeof(float));
                    cuda_pull_array(f[k].gpu, tmp, c.ch);
                    snprintf(nm, sizeof(nm), "defaults_gpu.L%03d.%s.%s", i, get_layer_string(l->type), f[k].n);
                    dump(nm, tmp, c.ch);
                    free(tmp);
                }
#endif
                (void)tmp;
            }
        }
        fclose(g_out);
        fprintf(stderr, "dn_harness: DUMP_COMPLETE\n");
        free_network(net);
        return 0;
    }

    snprintf(tmpw, sizeof(tmpw), "%s.weights", outp);
    if (weights) {
        load_weights(&net, (char *)weights);
    } else {
        int saved = gpu_index;
        for (i = 0; i < net.n; ++i) init_params(&net.layers[i]);
        /* round-trip through darknet's own weights format: save (CPU arrays, no GPU pull),
           then load (which pushes to GPU when gpu_index >= 0) */
        /* NOTE: save_weights_upto() calls cuda_set_device(net.gpu_index), and
           cuda_set_device() also writes the global gpu_index, so both must be -1. */
        gpu_index = -1;
        net.gpu_index = -1;
        save_weights(net, tmpw);
        net.gpu_index = saved;
        gpu_index = saved;
        load_weights(&net, tmpw);
    }

    g_out = fopen(outp, "wb");
    if (!g_out) { perror(outp); return 1; }

    in_n = (size_t)net.inputs * net.batch;
#ifdef GPU
    if (train && steps > 0 && ngpus > 1) {
        layer *last = &net.layers[net.n - 1];
        size_t tn = (size_t)(last->truths ? last->truths : get_network_output_size(net)) * net.batch, k;
        size_t tot = (size_t)steps * ngpus;
        network *nets = (network *)xcalloc(ngpus, sizeof(network));
        int *gpus = (int *)xcalloc(ngpus, sizeof(int)), r;
        float *X = (float *)xcalloc(in_n * tot, sizeof(float)), *Y = (float *)xcalloc(tn * tot, sizeof(float));
        float *cost = (float *)xcalloc(tot, sizeof(float));
        pthread_t *th = (pthread_t *)xcalloc(ngpus, sizeof(pthread_t));
        ddp_arg *args = (ddp_arg *)xcalloc(ngpus, sizeof(ddp_arg));
        ddp_job job;
        FILE *f = input ? fopen(input, "rb") : NULL;
        if (!f || fread(X, sizeof(float), in_n * tot, f) != in_n * tot) { fprintf(stderr, "bad --input for %d steps x %d GPUs\n", steps, ngpus); return 1; }
        fclose(f);
        f = truth_path ? fopen(truth_path, "rb") : NULL;
        if (!f || fread(Y, sizeof(float), tn * tot, f) != tn * tot) { fprintf(stderr, "bad --truth for %d steps x %d GPUs\n", steps, ngpus); return 1; }
        fclose(f);
        nets[0] = net;
        for (r = 0; r < ngpus; ++r) gpus[r] = r;
        for (r = 1; r < ngpus; ++r) {
            cuda_set_device(r);
            nets[r] = parse_network_cfg_custom((char *)cfg, 0, 0);
            load_weights(&nets[r], weights ? (char *)weights : tmpw);
        }
        for (r = 0; r < ngpus; ++r) nets[r].train_images_num = train_images > 0 ? train_images : net.batch * ngpus;
        dn_ddp_init(nets, ngpus, gpus);
        for (r = 0; r < ngpus; ++r) {
            cuda_set_device(r);
            if (nets[r].sync_bn) dn_ddp_alloc_syncbn(&nets[r]);
            if (nets[r].v7opt.enable) v7opt_init(&nets[r], NULL);
        }
        if (!nets[0].v7opt.enable) { fprintf(stderr, "--gpus needs v7_optimizer=1\n"); return 2; }
        job.nets = nets; job.X = X; job.Y = Y; job.in_n = in_n; job.tn = tn; job.steps = steps; job.world = ngpus; job.cost = cost;
        for (r = 0; r < ngpus; ++r) { args[r].j = &job; args[r].rank = r; pthread_create(&th[r], NULL, ddp_rank_thread, &args[r]); }
        for (r = 0; r < ngpus; ++r) pthread_join(th[r], NULL);
        for (k = 0; k < (size_t)steps; ++k) {   /* official DDP loss: sum over ranks of the per-rank loss */
            char nm[64];
            float c = 0;
            for (r = 0; r < ngpus; ++r) c += cost[k * ngpus + r];
            snprintf(nm, sizeof(nm), "cost.%zu", k);
            dump(nm, &c, 1);
        }
        for (r = 0; r < ngpus; r += ngpus - 1) {   /* rank 0 (upd / ema) and the last rank (upd_last: must equal rank 0) */
            const char *tag = r ? "upd_last" : "upd";
            cuda_set_device(r);
            for (i = 0; i < nets[r].n; ++i) {
                char p[64];
                pull_params(&nets[r].layers[i], 0);
                snprintf(p, sizeof(p), "%s.L%03d", tag, i);
                dump_params(p, &nets[r].layers[i], i);
            }
        }
        cuda_set_device(0);
        v7opt_swap_ema(&nets[0]);
        for (i = 0; i < nets[0].n; ++i) {
            char p[64];
            pull_params(&nets[0].layers[i], 0);
            snprintf(p, sizeof(p), "ema.L%03d", i);
            dump_params(p, &nets[0].layers[i], i);
        }
        fclose(g_out);
        fprintf(stderr, "dn_harness: DUMP_COMPLETE\n");
        return 0;
    }
#endif
    if (train && steps > 0) {
        /* --steps K: K training minibatches (inputs / truths stacked in --input / --truth), with the official YOLOv7
           optimiser when the cfg sets v7_optimizer=1; dumps cost.k, upd.* (parameters) and ema.* (EMA) */
        layer *last = &net.layers[net.n - 1];
        size_t tn = (size_t)(last->truths ? last->truths : get_network_output_size(net)) * net.batch, k;
        float *X = (float *)xcalloc(in_n * steps, sizeof(float)), *Y = (float *)xcalloc(tn * steps, sizeof(float));
        FILE *f = input ? fopen(input, "rb") : NULL;
        if (!f || fread(X, sizeof(float), in_n * steps, f) != in_n * steps) { fprintf(stderr, "bad --input for %d steps\n", steps); return 1; }
        fclose(f);
        f = truth_path ? fopen(truth_path, "rb") : NULL;
        if (!f || fread(Y, sizeof(float), tn * steps, f) != tn * steps) { fprintf(stderr, "bad --truth for %d steps\n", steps); return 1; }
        fclose(f);
        net.train_images_num = train_images > 0 ? train_images : net.batch;
        if (net.v7opt.enable) v7opt_init(&net, NULL);
        for (k = 0; k < (size_t)steps; ++k) {
            char nm[64];
            if (net.mixed_precision && net.loss_scale_state) net.loss_scale = net.loss_scale_state[0];
            float c = train_network_datum(net, X + k * in_n, Y + k * tn);
            snprintf(nm, sizeof(nm), "cost.%zu", k);
            dump(nm, &c, 1);
            if (net.v7opt.enable) v7opt_minibatch(&net);
            else {
#ifdef GPU
                if (gpu_index >= 0) update_network_gpu(net); else
#endif
                update_network(net);
            }
        }
        for (i = 0; i < net.n; ++i) {
            char p[64];
#ifdef GPU
            if (gpu_index >= 0) pull_params(&net.layers[i], 0);
#endif
            snprintf(p, sizeof(p), "upd.L%03d", i);
            dump_params(p, &net.layers[i], i);
        }
        if (net.v7opt.enable) {
            v7opt_swap_ema(&net);
            for (i = 0; i < net.n; ++i) {
                char p[64];
#ifdef GPU
                if (gpu_index >= 0) pull_params(&net.layers[i], 0);
#endif
                snprintf(p, sizeof(p), "ema.L%03d", i);
                dump_params(p, &net.layers[i], i);
            }
            v7opt_swap_ema(&net);
        }
        fclose(g_out);
        fprintf(stderr, "dn_harness: DUMP_COMPLETE\n");
        return 0;
    }
    x = (float *)xcalloc(in_n, sizeof(float));
    if (input) {
        FILE *f = fopen(input, "rb");
        if (!f || fread(x, sizeof(float), in_n, f) != in_n) { fprintf(stderr, "bad input %s\n", input); return 1; }
        fclose(f);
    } else if (image_path) {
        /* darknet's own pipeline: load (stb or OpenCV) + resize / letterbox, like `detector test` */
        image im = load_image_color((char *)image_path, 0, 0);
        image sized = net.letter_box ? letterbox_image(im, net.w, net.h) : resize_image(im, net.w, net.h);
        size_t b, per = (size_t)net.w * net.h * net.c;
        for (b = 0; b < (size_t)net.batch; ++b) memcpy(x + b * per, sized.data, per * sizeof(float));
        free_image(im);
        free_image(sized);
    } else {
        fill(x, in_n, 0.0f, 1.0f);
    }
    dump("input", x, in_n);

    /* parameters as loaded (skipped for real weight files: those are verified by SHA256) */
    for (i = 0; i < net.n && !weights; ++i) {
        char p[64];
        snprintf(p, sizeof(p), "init.L%03d", i);
        dump_params(p, &net.layers[i], i);
    }

    if (!train && binary_weights) {   /* real inference setup (detector test/valid): fuse BN, then bit-pack XNOR weights */
        fuse_conv_batchnorm(net);
        calculate_binary_weights(net);
    }
    if (!train) {
#ifdef GPU
        if (gpu_index >= 0) {
            network_predict_gpu(net, x);
        } else
#endif
        {
            network_predict(net, x);
        }
        dump_layers(&net, "fwd", 1);
    } else {
        size_t tn;
        float *truth = make_truth(&net, &tn);
        if (truth_path) {   /* exact ground truth (float32, batch * truths values) */
            FILE *tf = fopen(truth_path, "rb");
            if (!tf) { fprintf(stderr, "cannot open %s\n", truth_path); return 2; }
            memset(truth, 0, tn * sizeof(float));
            size_t got = fread(truth, sizeof(float), tn, tf);
            (void)got;
            fclose(tf);
        }
        float cost;
        network_state state = {0};
        dump("truth", truth, tn);
        state.index = 0;
        state.net = net;
        state.train = 1;
        state.delta = 0;
#ifdef GPU
        if (gpu_index >= 0) {
            /* same setup as forward_backward_network_gpu(), split so that the
               forward outputs can be captured before backward reuses buffers */
            if (!*net.input_gpu) {
                *net.input_gpu = cuda_make_array(x, in_n);
                *net.truth_gpu = cuda_make_array(truth, tn);
            } else {
                cuda_push_array(*net.input_gpu, x, in_n);
                cuda_push_array(*net.truth_gpu, truth, tn);
            }
            state.input = *net.input_gpu;
            state.truth = *net.truth_gpu;
#if defined(CUDNN_HALF) && defined(CUDNN)
            for (i = 0; i < net.n; ++i) {
                layer *l = &net.layers[i];
                if (net.cudnn_half && l->type == CONVOLUTIONAL && l->weights_gpu && l->weights_gpu16)
                    cuda_convert_f32_to_f16(l->weights_gpu, l->nweights, l->weights_gpu16);
            }
#endif
            forward_network_gpu(net, state);
            dump_layers(&net, "train", 1);
            backward_network_gpu(net, state);
        } else
#endif
        {
            state.input = x;
            state.truth = truth;
            forward_network(net, state);
            dump_layers(&net, "train", 1);
            if (pre_delta) {   /* same loop as backward_network(), dumping l.delta = dLoss/d output first */
                float *orig_in = state.input, *orig_d = state.delta;
                for (i = 0; i < net.n; ++i) {   /* BN state right after the forward */
                    layer *q = &net.layers[i];
                    char nm[96];
                    if (q->type != CONVOLUTIONAL || !q->batch_normalize) continue;
                    snprintf(nm, sizeof(nm), "fst.L%03d.x", i); dump(nm, q->x, (size_t)q->outputs * q->batch);
                    snprintf(nm, sizeof(nm), "fst.L%03d.mean", i); dump(nm, q->mean, q->out_c);
                    snprintf(nm, sizeof(nm), "fst.L%03d.variance", i); dump(nm, q->variance, q->out_c);
                }
                state.workspace = net.workspace;
                for (i = net.n - 1; i >= 0; --i) {
                    char nm[96];
                    layer l = net.layers[i];
                    state.index = i;
                    state.input = i ? net.layers[i - 1].output : orig_in;
                    state.delta = i ? net.layers[i - 1].delta : orig_d;
                    snprintf(nm, sizeof(nm), "pre.L%03d.%s.delta", i, get_layer_string(l.type));
                    dump(nm, l.delta, (size_t)l.outputs * l.batch);
                    if (l.type == CONVOLUTIONAL && l.batch_normalize) {
                        snprintf(nm, sizeof(nm), "bst.L%03d.x", i); dump(nm, l.x, (size_t)l.outputs * l.batch);
                        snprintf(nm, sizeof(nm), "bst.L%03d.mean", i); dump(nm, l.mean, l.out_c);
                        snprintf(nm, sizeof(nm), "bst.L%03d.variance", i); dump(nm, l.variance, l.out_c);
                        snprintf(nm, sizeof(nm), "bst.L%03d.output", i); dump(nm, l.output, (size_t)l.outputs * l.batch);
                    }
                    if (l.stopbackward) break;
                    if (l.onlyforward) continue;
                    l.backward(l, state);
                }
                state.input = orig_in; state.delta = orig_d;
            } else
            backward_network(net, state);
        }
        cost = get_network_cost(net);
        dump("cost", &cost, 1);
        dump_layers(&net, "train", 2);
        for (i = 0; i < net.n; ++i) {
            char p[64];
#ifdef GPU
            if (gpu_index >= 0) pull_params(&net.layers[i], 1);
#endif
            snprintf(p, sizeof(p), "grad.L%03d", i);
            dump_updates(p, &net.layers[i]);
        }
        *net.seen += net.batch;
#ifdef GPU
        if (gpu_index >= 0) update_network_gpu(net); else
#endif
        update_network(net);
        for (i = 0; i < net.n; ++i) {
            char p[64];
#ifdef GPU
            if (gpu_index >= 0) pull_params(&net.layers[i], 0);
#endif
            snprintf(p, sizeof(p), "upd.L%03d", i);
            dump_params(p, &net.layers[i], i);
        }
        free(truth);
    }
    fclose(g_out);
    fprintf(stderr, "dn_harness: DUMP_COMPLETE\n");
    fflush(stderr);
    free(x);
    free_network(net);
    fprintf(stderr, "dn_harness: wrote %s\n", outp);
    return 0;
}
