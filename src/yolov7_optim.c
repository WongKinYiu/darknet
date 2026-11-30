/* official YOLOv7 optimisation (github.com/WongKinYiu/yolov7 a207844, train.py), [net] v7_optimizer=1.
 *
 *   - minibatch = net.batch images (one subdivision); nominal batch nbs (64): accumulate = max(round(nbs / bs), 1),
 *     weight decay scaled by bs * accumulate / nbs
 *   - SGD, momentum, nesterov, three parameter groups: pg0 = BN weights (gamma) + implicit (no decay),
 *     pg1 = conv / connected weights (decay), pg2 = biases (no decay)
 *   - warmup over nw = max(round(warmup_epochs * nb), 1000) minibatches: accumulate ramps 1 -> nbs / bs, lr ramps
 *     from 0 (pg0, pg1) / warmup_bias_lr (pg2) to lr0 * lf(epoch), momentum warmup_momentum -> momentum
 *   - lf(epoch) = ((1 - cos(epoch * pi / epochs)) / 2) * (lrf - 1) + 1 (one_cycle), epoch = minibatch / nb
 *   - after warmup, epoch e trains at lr0 * lf(e - 1) (the official scheduler lags one epoch; v7_lr_lag=0: lf(e))
 *   - optimizer step when ni % accumulate == 0 (ni = minibatch index), then zero_grad and EMA update
 *   - EMA of every parameter and the BN running statistics: d = decay * (1 - exp(-updates / tau))
 *   - mixed precision: gradients are divided by the loss scale; a non-finite gradient skips the step (as GradScaler)
 * darknet accumulates -dLoss/dparam * loss_scale in *_updates; the [yolo] loss=ota deltas are the official loss
 * (x batch size) so the accumulated gradient equals the official one.
 * State (momentum buffers, EMA, counters, loss scale) is saved next to the weights as <weights>.v7state.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "darknet.h"
#include "network.h"
#include "parser.h"
#include "utils.h"
#include "blas.h"
#include "yolov7_optim.h"
#include "ddp.h"
#include "conv_wgen.h"
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#ifdef GPU
#include "dark_cuda.h"
#endif

typedef struct {
    float *p, *g;          /* parameter, gradient accumulator (darknet: -grad * loss_scale); g == 0 for buffers */
    float *mom, *ema;      /* momentum buffer, EMA copy */
    size_t n;
    int group;             /* 0, 1, 2; -1 = EMA-only buffer (BN running stats) */
    float rep_a2, rep_b2;  /* RepOpt grad multiplier: alpha^2 everywhere, + beta^2 at the kernel centre */
    int rep_k2;            /* kernel size^2 (0: no multiplier) */
} v7_tensor;

struct v7opt_state {
    v7_tensor *t;
    int nt, gpu;
    long long ni;          /* minibatches done */
    long long steps;       /* optimizer steps */
    double ema_updates;
    int n_repopt;          /* RepOpt conv layers */
    int n_wgen;            /* re-parameterised conv layers (src/conv_wgen.c) */
    int nb, nw, accumulate_nominal, bs_total;   /* bs_total = minibatch x DDP world (total_batch_size) */
    float wd_scaled;
    float lr[3], momentum;
    float *swap;           /* scratch for saving the EMA weights */
    long long last_opt_step;   /* v7_accumulate=since (YOLOv9): -1 at every start, as train.py */
    float last_grad_norm;      /* v7_clip_grad: total gradient norm of the last step */
};

#ifdef GPU
void v7_sgd_gpu(size_t n, float *p, float *g, float *buf, float lr, float mom, float wd, float inv_scale, float a2, float b2, int k2);
void v7_ema_gpu(size_t n, float *ema, const float *p, float d);
void v7_sumsq_gpu(size_t n, const float *g, float scale, double *acc_dev);
#endif

static void wgen_invalidate(network *net)   /* parameters changed: regenerate re-parameterised kernels */
{
    int i;
    for (i = 0; i < net->n; ++i) if (net->layers[i].type == CONVOLUTIONAL && net->layers[i].wgen) conv_wgen_invalidate(&net->layers[i]);
}

/* RepOpt: the loss gradient (not the weight decay) is multiplied by M = alpha^2 (+ beta^2 at the kernel centre), which
   makes SGD / momentum / nesterov / weight decay / EMA on the merged kernel W' = alpha W3 + beta W1 exactly equal to
   training the two branches (all linear in W and the gradient) */
static void v7_sgd_cpu(size_t n, float *p, float *g, float *buf, float lr, float mom, float wd, float inv_scale, float a2, float b2, int k2)
{
    size_t i;
    for (i = 0; i < n; ++i) {
        const float m = k2 ? a2 + ((int)(i % k2) == k2 / 2 ? b2 : 0.f) : 1.f;
        const float gr = -g[i] * inv_scale * m + wd * p[i];
        buf[i] = mom * buf[i] + gr;
        p[i] -= lr * (gr + mom * buf[i]);
        g[i] = 0;
    }
}

static void v7_ema_cpu(size_t n, float *ema, const float *p, float d)
{
    size_t i;
    for (i = 0; i < n; ++i) ema[i] = d * ema[i] + (1 - d) * p[i];
}

static float *v7_alloc(int gpu, size_t n, const float *init)
{
#ifdef GPU
    if (gpu) {
        float *x = cuda_make_array(NULL, n);
        if (init) copy_ongpu((int)n, (float *)init, 1, x, 1);
        else fill_ongpu((int)n, 0, x, 1);
        return x;
    }
#endif
    (void)gpu;
    float *x = (float *)xcalloc(n, sizeof(float));
    if (init) memcpy(x, init, n * sizeof(float));
    return x;
}

static void add_tensor(struct v7opt_state *s, float *p, float *g, size_t n, int group)
{
    if (!p || !n) return;
    s->t = (v7_tensor *)xrealloc(s->t, (size_t)(s->nt + 1) * sizeof(v7_tensor));
    v7_tensor *t = &s->t[s->nt++];
    t->p = p; t->g = g; t->n = n; t->group = group;
    t->rep_a2 = t->rep_b2 = 0; t->rep_k2 = 0;
    t->mom = group >= 0 ? v7_alloc(s->gpu, n, NULL) : NULL;
    t->ema = v7_alloc(s->gpu, n, p);          /* EMA starts as a copy of the model (deepcopy) */
}

static void register_layer(struct v7opt_state *s, layer *l)
{
    const int G = s->gpu;
#define P(cpu, gpu) (G ? l->gpu : l->cpu)
    switch (l->type) {
    case CONVOLUTIONAL:
        if (l->wgen) {     /* re-parameterised kernel - the generator tensors are the parameters */
            int k;
            for (k = 0; k < l->wgen_nt; ++k) {
                const int grp = conv_wgen_group(l, k);
                if (grp < -1) continue;      /* frozen (RefConv basis) */
                add_tensor(s, G ? l->wgen_p_gpu[k] : l->wgen_p[k], G ? l->wgen_g_gpu[k] : l->wgen_g[k], l->wgen_n[k], grp);
            }
            s->n_wgen++;
        } else
        add_tensor(s, P(weights, weights_gpu), P(weight_updates, weight_updates_gpu), l->nweights, 1);
        if (l->repopt) {
            v7_tensor *t = &s->t[s->nt - 1];
            t->rep_a2 = l->repopt_alpha * l->repopt_alpha;
            t->rep_b2 = l->repopt_beta * l->repopt_beta;
            t->rep_k2 = l->size * l->size;
            s->n_repopt++;
        }
        if (!l->nobias) add_tensor(s, P(biases, biases_gpu), P(bias_updates, bias_updates_gpu), l->n, 2);
        if (l->batch_normalize) {
            add_tensor(s, P(scales, scales_gpu), P(scale_updates, scale_updates_gpu), l->n, 0);
            add_tensor(s, P(rolling_mean, rolling_mean_gpu), NULL, l->n, -1);
            add_tensor(s, P(rolling_variance, rolling_variance_gpu), NULL, l->n, -1);
        }
        break;
    case CONNECTED:
        add_tensor(s, P(weights, weights_gpu), P(weight_updates, weight_updates_gpu), (size_t)l->inputs * l->outputs, 1);
        add_tensor(s, P(biases, biases_gpu), P(bias_updates, bias_updates_gpu), l->outputs, 2);
        if (l->batch_normalize) {
            add_tensor(s, P(scales, scales_gpu), P(scale_updates, scale_updates_gpu), l->outputs, 0);
            add_tensor(s, P(rolling_mean, rolling_mean_gpu), NULL, l->outputs, -1);
            add_tensor(s, P(rolling_variance, rolling_variance_gpu), NULL, l->outputs, -1);
        }
        break;
    case BATCHNORM:
        add_tensor(s, P(scales, scales_gpu), P(scale_updates, scale_updates_gpu), l->c, 0);
        add_tensor(s, P(biases, biases_gpu), P(bias_updates, bias_updates_gpu), l->c, 2);
        add_tensor(s, P(rolling_mean, rolling_mean_gpu), NULL, l->c, -1);
        add_tensor(s, P(rolling_variance, rolling_variance_gpu), NULL, l->c, -1);
        break;
    case IMPLICIT:
        add_tensor(s, P(weights, weights_gpu), P(weight_updates, weight_updates_gpu), l->nweights, 0);
        break;
    default:
        if (l->nweights > 0 && l->weights)
            fprintf(stderr, " v7_optimizer: layer type %d has weights that are not optimised\n", l->type);
        break;
    }
#undef P
}

static double lf(const network *net, int epoch)
{
    const v7opt_params *c = &net->v7opt;
    if (c->lr_linear) return (1 - (double)epoch / c->epochs) * (1.0 - c->lrf) + c->lrf;   /* YOLOv9 default (linear) */
    return ((1 - cos(epoch * M_PI / c->epochs)) / 2) * (c->lrf - 1) + 1;
}

static double interp(double x, double x1, double y0, double y1)   /* np.interp(x, [0, x1], [y0, y1]) */
{
    if (x <= 0) return y0;
    if (x >= x1) return y1;
    return y0 + (y1 - y0) * x / x1;
}

static double py_round(double v)   /* numpy round: half to even */
{
    const double f = floor(v), d = v - f;
    if (d > 0.5) return f + 1;
    if (d < 0.5) return f;
    return fmod(f, 2) == 0 ? f : f + 1;
}

int v7opt_minibatches_per_epoch(const network *net)
{
    /* official: len(dataloader) with total_batch_size = cfg batch (all subdivisions) x GPUs; subdivisions only split the
       forward / backward of one minibatch (memory), the gradients are summed and one optimiser call follows */
    const int bs = net->batch * net->subdivisions * dn_ddp_world(net);
    return (net->train_images_num + bs - 1) / bs;
}

static void state_path(const char *weights, char *out, size_t sz) { snprintf(out, sz, "%s.v7state", weights); }

void v7opt_init(network *net, const char *weightfile)
{
    struct v7opt_state *s = (struct v7opt_state *)xcalloc(1, sizeof(*s));
    const v7opt_params *c = &net->v7opt;
    int i;
#ifdef GPU
    s->gpu = (gpu_index >= 0);
#endif
    for (i = 0; i < net->n; ++i) if (net->layers[i].train || net->layers[i].type == IMPLICIT) register_layer(s, &net->layers[i]);
    const int bs = net->batch * net->subdivisions * dn_ddp_world(net);   /* total_batch_size (DDP: summed gradients) */
    s->bs_total = bs;
    s->nb = v7opt_minibatches_per_epoch(net);
    s->last_opt_step = -1;
    s->nw = (int)fmax(py_round(c->warmup_epochs * s->nb), c->warmup_min);
    s->accumulate_nominal = (int)fmax(py_round((double)c->nbs / bs), 1);
    s->wd_scaled = net->decay * bs * s->accumulate_nominal / c->nbs;
    s->ni = (long long)get_current_iteration(*net);   /* one darknet iteration = one official minibatch */
    net->v7state = s;
    size_t np = 0, nbuf = 0;
    int g[3] = { 0, 0, 0 };
    for (i = 0; i < s->nt; ++i) { if (s->t[i].group >= 0) { np += s->t[i].n; g[s->t[i].group]++; } else nbuf += s->t[i].n; }
    printf(" v7_optimizer: SGD nesterov, groups %d other / %d weights (decay %g, scaled from %g) / %d biases; %zu params, "
           "%zu BN statistics; bs %d, nominal %d (accumulate %d), %d minibatches/epoch, warmup %d, epochs %d, lr0 %g lrf %g, "
           "EMA %s\n", g[0], g[1], s->wd_scaled, net->decay, g[2], np, nbuf, bs, c->nbs, s->accumulate_nominal, s->nb,
           s->nw, c->epochs, net->learning_rate, c->lrf, c->ema ? "on" : "off");
    if (s->n_repopt) printf(" v7_optimizer: RepOpt grad multipliers on %d conv layers\n", s->n_repopt);
    if (s->n_wgen) printf(" v7_optimizer: %d re-parameterised conv kernels (wgen)\n", s->n_wgen);
    if (weightfile) {
        char sp[4096];
        state_path(weightfile, sp, sizeof(sp));
        FILE *f = fopen(sp, "rb");
        if (f) { v7opt_load_state(net, f); fclose(f); printf(" v7_optimizer: resumed state from %s (minibatch %lld, %lld steps)\n", sp, s->ni, s->steps); }
    }
}

float v7opt_current_lr(const network *net)
{
    const struct v7opt_state *s = (const struct v7opt_state *)net->v7state;
    return s ? s->lr[1] : net->learning_rate;
}

/* called after the forward/backward of one minibatch */
void v7opt_minibatch(network *net)
{
    struct v7opt_state *s = (struct v7opt_state *)net->v7state;
    const v7opt_params *c = &net->v7opt;
    const long long ni = s->ni;
    const int epoch = (int)(ni / s->nb);
    const double base = net->learning_rate * lf(net, epoch);
    int accumulate = s->accumulate_nominal, j;
    double lr[3], mom = c->momentum;
    if (ni <= s->nw) {     /* warmup (values set before this minibatch's forward in train.py) */
        accumulate = (int)fmax(1, py_round(interp(ni, s->nw, 1, (double)c->nbs / s->bs_total)));
        for (j = 0; j < 3; ++j) lr[j] = interp(ni, s->nw, j == 2 ? c->warmup_bias_lr : 0.0, base);
        mom = interp(ni, s->nw, c->warmup_momentum, c->momentum);
    } else {
        /* official train.py: scheduler.last_epoch = start_epoch - 1 after LambdaLR() already applied lf(0), so the
           scheduler.step() at the end of epoch e sets lf(e) for epoch e + 1. After warmup the groups keep the last
           warmup value (lr0 * lf(epoch)) for the rest of the epoch warmup ended in, and every later epoch e trains at
           lr0 * lf(e - 1). v7_lr_lag=0: lr0 * lf(e) (the textbook cosine, what the comments in train.py suggest) */
        const double b = (c->lr_lag && epoch > (int)(s->nw / s->nb)) ? net->learning_rate * lf(net, epoch - 1) : base;
        for (j = 0; j < 3; ++j) lr[j] = b;
    }
    for (j = 0; j < 3; ++j) s->lr[j] = (float)lr[j];
    s->momentum = (float)mom;
    s->ni++;
    if (c->accumulate_since) {   /* YOLOv9: if ni - last_opt_step >= accumulate (last_opt_step = -1 at every start) */
        if (ni - s->last_opt_step < accumulate) return;
        s->last_opt_step = ni;
    } else if (ni % accumulate != 0) return;

    int i;
    /* re-parameterised kernels: accumulated dL/dW -> generator tensor gradients (linear, so before or after the
       all-reduce is the same; before it, the registered gradients are the only ones that need reducing) */
    if (s->n_wgen) for (i = 0; i < net->n; ++i) {
        layer *l = &net->layers[i];
        if (l->type != CONVOLUTIONAL || !l->wgen || !l->train) continue;
#ifdef GPU
        if (s->gpu) conv_wgen_map_grads_gpu(l); else
#endif
        conv_wgen_map_grads(l);
    }
    if (net->ddp && dn_ddp_world(net) > 1) {   /* DDP: sum the gradients of all ranks (official: loss x world, mean) */
        dn_ddp_group_start(net);
        for (i = 0; i < s->nt; ++i) if (s->t[i].g) dn_ddp_allreduce_f32(net, s->t[i].g, s->t[i].n);
        dn_ddp_group_end(net);
    }
    /* GradScaler: unscale, skip on inf / nan (after the all-reduce: identical decision on every rank) */
    float inv_scale = 1.f;
    int skip = 0;
    if (net->mixed_precision && net->loss_scale_state) {
        inv_scale = 1.f / net->loss_scale_state[0];
#ifdef GPU
        if (s->gpu) skip = network_gradients_nonfinite_gpu(*net);
        else
#endif
        {
            for (i = 0; i < s->nt && !skip; ++i) {
                size_t k;
                if (!s->t[i].g) continue;
                for (k = 0; k < s->t[i].n; ++k) if (!isfinite(s->t[i].g[k])) { skip = 1; break; }
            }
        }
    }
    if (skip) {
        float *st = net->loss_scale_state;
        for (i = 0; i < s->nt; ++i) if (s->t[i].g) {
#ifdef GPU
            if (s->gpu) fill_ongpu((int)s->t[i].n, 0, s->t[i].g, 1); else
#endif
            memset(s->t[i].g, 0, s->t[i].n * sizeof(float));
        }
        const float old = st[0];
        st[0] = (st[0] * 0.5f < 1.f) ? 1.f : st[0] * 0.5f;
        st[1] = 0; st[2] += 1;
        printf("\n v7_optimizer: gradient overflow at minibatch %lld -> step skipped, loss_scale %g -> %g \n", ni, old, st[0]);
    } else {
        if (c->clip_grad > 0) {   /* clip_grad_norm_(max_norm): total L2 norm of the unscaled gradients */
            double ss = 0;
#ifdef GPU
            if (s->gpu) {
                double *acc = (double *)cuda_make_array(NULL, 2);   /* 2 floats = one double, zeroed */
                for (i = 0; i < s->nt; ++i) if (s->t[i].g && s->t[i].group >= 0) v7_sumsq_gpu(s->t[i].n, s->t[i].g, inv_scale, acc);
                cuda_pull_array((float *)acc, (float *)&ss, 2);
                cuda_free((float *)acc);
            } else
#endif
            {
                for (i = 0; i < s->nt; ++i) if (s->t[i].g && s->t[i].group >= 0) {
                    size_t k;
                    for (k = 0; k < s->t[i].n; ++k) { const double x = (double)s->t[i].g[k] * inv_scale; ss += x * x; }
                }
            }
            const double norm = sqrt(ss), coef = c->clip_grad / (norm + 1e-6);
            s->last_grad_norm = (float)norm;
            if (coef < 1) inv_scale = (float)(inv_scale * coef);
        }
        for (i = 0; i < s->nt; ++i) {
            v7_tensor *t = &s->t[i];
            if (t->group < 0) continue;
            const float wd = t->group == 1 ? s->wd_scaled : 0.f;
#ifdef GPU
            if (s->gpu) v7_sgd_gpu(t->n, t->p, t->g, t->mom, (float)lr[t->group], (float)mom, wd, inv_scale, t->rep_a2, t->rep_b2, t->rep_k2); else
#endif
            v7_sgd_cpu(t->n, t->p, t->g, t->mom, (float)lr[t->group], (float)mom, wd, inv_scale, t->rep_a2, t->rep_b2, t->rep_k2);
        }
        s->steps++;
        if (net->mixed_precision && net->loss_scale_state) {
            float *st = net->loss_scale_state;
            st[1] += 1;
            if (net->loss_scale_growth_interval > 0 && st[1] >= net->loss_scale_growth_interval) {
                if (st[0] < 16777216.f) st[0] *= 2.f;
                st[1] = 0;
            }
        }
    }
    wgen_invalidate(net);
    if (c->ema) {      /* ema.update(model) after every optimizer call (also when GradScaler skipped the step) */
        s->ema_updates += 1;
        const float d = (float)(c->ema_decay * (1 - exp(-s->ema_updates / c->ema_tau)));
        for (i = 0; i < s->nt; ++i) {
#ifdef GPU
            if (s->gpu) v7_ema_gpu(s->t[i].n, s->t[i].ema, s->t[i].p, d); else
#endif
            v7_ema_cpu(s->t[i].n, s->t[i].ema, s->t[i].p, d);
        }
    }
}

/* DDP without SyncBN: broadcast rank 0's BN running statistics before each forward (DDP broadcast_buffers=True) */
void v7opt_broadcast_buffers(network *net)
{
    struct v7opt_state *s = (struct v7opt_state *)net->v7state;
    int i;
    if (!s || !net->ddp || dn_ddp_world(net) == 1 || net->sync_bn) return;
    dn_ddp_group_start(net);
    for (i = 0; i < s->nt; ++i) if (s->t[i].group < 0) dn_ddp_broadcast_f32(net, s->t[i].p, s->t[i].n);
    dn_ddp_group_end(net);
}

/* swap model <-> EMA values (twice = identity) */
static void swap_ema(struct v7opt_state *s);
void v7opt_swap_ema(network *net) { if (net->v7state) { swap_ema((struct v7opt_state *)net->v7state); wgen_invalidate(net); } }

static void swap_ema(struct v7opt_state *s)
{
    int i;
    for (i = 0; i < s->nt; ++i) {
        v7_tensor *t = &s->t[i];
#ifdef GPU
        if (s->gpu) {
            float *tmp = cuda_make_array(NULL, t->n);
            copy_ongpu((int)t->n, t->p, 1, tmp, 1);
            copy_ongpu((int)t->n, t->ema, 1, t->p, 1);
            copy_ongpu((int)t->n, tmp, 1, t->ema, 1);
            cuda_free(tmp);
            continue;
        }
#endif
        size_t k;
        for (k = 0; k < t->n; ++k) { const float x = t->p[k]; t->p[k] = t->ema[k]; t->ema[k] = x; }
    }
}

void v7opt_save_ema_weights(network *net, const char *filename)
{
    struct v7opt_state *s = (struct v7opt_state *)net->v7state;
    if (!s || !net->v7opt.ema) { save_weights(*net, (char *)filename); return; }
    swap_ema(s);
    save_weights(*net, (char *)filename);
    swap_ema(s);
    wgen_invalidate(net);
}

static void io_tensor(int gpu, float *x, size_t n, FILE *f, int save)
{
    float *h = (float *)xcalloc(n, sizeof(float));
#ifdef GPU
    if (gpu && save) cuda_pull_array(x, h, n);
#endif
    if (!gpu && save) memcpy(h, x, n * sizeof(float));
    if (save) fwrite(h, sizeof(float), n, f);
    else {
        if (fread(h, sizeof(float), n, f) != n) error("v7state: truncated file", DARKNET_LOC);
#ifdef GPU
        if (gpu) cuda_push_array(x, h, n);
#endif
        if (!gpu) memcpy(x, h, n * sizeof(float));
    }
    free(h);
}

static void io_state(network *net, FILE *f, int save)
{
    struct v7opt_state *s = (struct v7opt_state *)net->v7state;
    int nt = s->nt, i;
    float ls[3] = { 0, 0, 0 };
    if (net->loss_scale_state) memcpy(ls, net->loss_scale_state, sizeof(ls));
#define IO(x) do { if (save) fwrite(&(x), sizeof(x), 1, f); else if (fread(&(x), sizeof(x), 1, f) != 1) error("v7state: truncated", DARKNET_LOC); } while (0)
    IO(nt);
    if (nt != s->nt) error("v7state: parameter layout differs from the network", DARKNET_LOC);
    IO(s->ni); IO(s->steps); IO(s->ema_updates); IO(ls);
#undef IO
    if (!save && net->loss_scale_state) memcpy(net->loss_scale_state, ls, sizeof(ls));
    for (i = 0; i < s->nt; ++i) {
        if (s->t[i].mom) io_tensor(s->gpu, s->t[i].mom, s->t[i].n, f, save);
        io_tensor(s->gpu, s->t[i].ema, s->t[i].n, f, save);
    }
}

void v7opt_save_state(network *net, const char *weightfile)
{
    char sp[4096];
    state_path(weightfile, sp, sizeof(sp));
    FILE *f = fopen(sp, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", sp); return; }
    io_state(net, f, 1);
    fclose(f);
}

void v7opt_load_state(network *net, FILE *f) { io_state(net, f, 0); }

void v7opt_status(const network *net, char *buf, size_t sz)
{
    const struct v7opt_state *s = (const struct v7opt_state *)net->v7state;
    if (!s) { buf[0] = 0; return; }
    snprintf(buf, sz, "epoch %lld/%d, lr %.6g/%.6g/%.6g, momentum %.4g, steps %lld", s->ni / s->nb, net->v7opt.epochs,
             s->lr[0], s->lr[1], s->lr[2], s->momentum, s->steps);
}
