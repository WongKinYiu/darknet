/* data-parallel training support (official YOLOv7 DDP: gradients summed over GPUs, SyncBatchNorm).
 * One process, one host thread per GPU (darknet's multi-GPU model). Backends (DARKNET_DDP=p2p|host|nccl):
 *   p2p  (default) copy-engine all-reduce, no NCCL and no /dev/shm, Linux and Windows (CUDA peer copies; the
 *        driver stages through the host when two GPUs cannot access each other directly):
 *        - large buffers: ring (reduce-scatter + all-gather, 2(W-1) steps; in every step each rank pulls one chunk
 *          from its left neighbour, so every link carries one transfer - bandwidth optimal)
 *        - small buffers (SyncBN statistics): owner scheme with 3 barriers (each rank pulls its chunk from all ranks,
 *          sums in rank order, everybody copies the reduced chunks)
 *        Both are deterministic and give bit-identical results on every rank.
 *   host pinned host staging buffers, sum on the CPU (any setup).
 *   nccl NCCL collectives (build with NCCL=1).
 * Grouped calls (dn_ddp_group_start/end, used for the gradient all-reduce of an optimiser step) are packed into one
 * flat buffer and reduced with a single collective.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include "ddp.h"
#include "utils.h"
#ifdef GPU
#include "dark_cuda.h"
#ifdef NCCL
#include <nccl.h>
#define NCCLCHECK(cmd) do { ncclResult_t r_ = (cmd); if (r_ != ncclSuccess) { \
    fprintf(stderr, "NCCL error %s at %s:%d\n", ncclGetErrorString(r_), __FILE__, __LINE__); error("NCCL", DARKNET_LOC); } } while (0)
#endif
void ddp_sum_f32(size_t n, int W, const float *const *src_dev, float *out);
void ddp_sum_f64(size_t n, int W, const double *const *src_dev, double *out);
void ddp_pack_gpu(int nt, const unsigned long long *ptr_dev, const size_t *off_dev, const size_t *len_dev, float *flat, int unpack);
void ddp_sum_rows_f64(size_t n, int W, const double *rows, double *out);
#endif
#define DDP_SMALL_CAP (1 << 15)   /* doubles per publication slot of the small all-reduce */

enum { DDP_P2P = 0, DDP_HOST = 1, DDP_NCCL = 2 };
static const char *DDP_NAME[] = { "P2P copy-engine all-reduce", "host staging all-reduce", "NCCL" };

typedef struct dn_ddp_shared {
    int world, mode;
    int *gpus;
    pthread_barrier_t bar;
    void **cur;           /* per rank: device buffer of the current collective */
    void **slot;          /* host mode: per rank pinned staging buffer */
    size_t *cap;
    int *ivals;
    /* small all-reduce (P2P): per rank two publication slots and their ready / read events (cudaEvent_t) */
    void **spub, **sready, **sread;
} dn_ddp_shared;

typedef struct { float *p; size_t n; int bcast; } ddp_grp;

struct dn_ddp {
    int world, rank, gpu, mode;
    void *comm;
    dn_ddp_shared *sh;
    /* p2p scratch (on this rank's device) */
    void *scr; size_t scr_cap;
    void **src_dev; void **src_host;
    /* grouping */
    int grouping;
    ddp_grp *grp; int ngrp, grp_cap;
    float *flat; size_t flat_cap;
    unsigned long long *gp_dev; size_t *go_dev, *gl_dev; int gmeta_cap;
    double *sgath; unsigned scall;   /* small all-reduce: gathered rows [W][n], call counter */
};

int dn_ddp_world(const network *net) { return net->ddp ? net->ddp->world : 1; }
int dn_ddp_rank(const network *net) { return net->ddp ? net->ddp->rank : 0; }

int dn_ddp_init(network *nets, int n, const int *gpus)
{
    int k;
    dn_ddp_shared *sh = (dn_ddp_shared *)xcalloc(1, sizeof(*sh));
    const char *env = getenv("DARKNET_DDP");
    sh->world = n;
    sh->mode = DDP_P2P;
    if (env && !strcmp(env, "host")) sh->mode = DDP_HOST;
    if (env && !strcmp(env, "nccl")) {
#if defined(GPU) && defined(NCCL)
        sh->mode = DDP_NCCL;
#else
        fprintf(stderr, " DDP: DARKNET_DDP=nccl but this build has no NCCL -> P2P\n");
#endif
    }
    sh->gpus = (int *)xcalloc(n, sizeof(int));
    memcpy(sh->gpus, gpus, n * sizeof(int));
    pthread_barrier_init(&sh->bar, NULL, n);
    sh->cur = (void **)xcalloc(n, sizeof(void *));
    sh->slot = (void **)xcalloc(n, sizeof(void *));
    sh->cap = (size_t *)xcalloc(n, sizeof(size_t));
    sh->ivals = (int *)xcalloc(n, sizeof(int));
#ifdef GPU
    if (sh->mode == DDP_P2P) {   /* direct peer copies where the hardware allows them */
        int i, j, direct = 0, pairs = 0;
        for (i = 0; i < n; ++i) {
            cuda_set_device(gpus[i]);
            for (j = 0; j < n; ++j) {
                int can = 0;
                if (i == j) continue;
                cudaDeviceCanAccessPeer(&can, gpus[i], gpus[j]);
                ++pairs;
                if (can) {
                    cudaError_t e = cudaDeviceEnablePeerAccess(gpus[j], 0);
                    if (e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled) ++direct;
                    cudaGetLastError();
                }
            }
        }
        printf(" DDP: peer access %d of %d GPU pairs (others are staged by the driver)\n", direct, pairs);
    }
#ifdef NCCL
    ncclComm_t *comms = NULL;
    if (sh->mode == DDP_NCCL) {
        if (!getenv("NCCL_SOCKET_IFNAME")) setenv("NCCL_SOCKET_IFNAME", "lo", 0);   /* single process: local bootstrap */
        comms = (ncclComm_t *)xcalloc(n, sizeof(ncclComm_t));
        NCCLCHECK(ncclCommInitAll(comms, n, gpus));
    }
#endif
#endif
#ifdef GPU
    if (sh->mode == DDP_P2P) {   /* small all-reduce resources, on each rank's device */
        sh->spub = (void **)xcalloc(2 * n, sizeof(void *));
        sh->sready = (void **)xcalloc(2 * n, sizeof(void *));
        sh->sread = (void **)xcalloc(2 * n, sizeof(void *));
        for (k = 0; k < n; ++k) {
            int s;
            cuda_set_device(gpus[k]);
            for (s = 0; s < 2; ++s) {
                CHECK_CUDA(cudaMalloc(&sh->spub[2 * k + s], DDP_SMALL_CAP * sizeof(double)));
                CHECK_CUDA(cudaEventCreateWithFlags((cudaEvent_t *)&sh->sready[2 * k + s], cudaEventDisableTiming));
                CHECK_CUDA(cudaEventCreateWithFlags((cudaEvent_t *)&sh->sread[2 * k + s], cudaEventDisableTiming));
            }
        }
    }
#endif
    for (k = 0; k < n; ++k) {
        struct dn_ddp *d = (struct dn_ddp *)xcalloc(1, sizeof(*d));
        d->world = n; d->rank = k; d->gpu = gpus[k]; d->sh = sh; d->mode = sh->mode;
#if defined(GPU) && defined(NCCL)
        if (comms) d->comm = comms[k];
#endif
        nets[k].ddp = d;
    }
    printf(" DDP: %d GPUs (", n);
    for (k = 0; k < n; ++k) printf("%s%d", k ? "," : "", gpus[k]);
    printf("), %s\n", DDP_NAME[sh->mode]);
    return sh->mode;
}

#ifdef GPU
static void barrier_synced(struct dn_ddp *d)
{
    CHECK_CUDA(cudaStreamSynchronize(get_cuda_stream()));
    pthread_barrier_wait(&d->sh->bar);
}

static void *stage(dn_ddp_shared *sh, int r, size_t bytes)
{
    if (sh->cap[r] < bytes) {
        if (sh->slot[r]) cudaFreeHost(sh->slot[r]);
        CHECK_CUDA(cudaHostAlloc(&sh->slot[r], bytes, cudaHostAllocPortable));
        sh->cap[r] = bytes;
    }
    return sh->slot[r];
}

static void host_allreduce(struct dn_ddp *d, void *buf, size_t n, int is_double)
{
    dn_ddp_shared *sh = d->sh;
    const size_t es = is_double ? sizeof(double) : sizeof(float), bytes = n * es;
    void *mine = stage(sh, d->rank, 2 * bytes);       /* [own copy | result] */
    CHECK_CUDA(cudaMemcpyAsync(mine, buf, bytes, cudaMemcpyDeviceToHost, get_cuda_stream()));
    barrier_synced(d);
    size_t i;
    int r;
    if (is_double) {
        double *out = (double *)((char *)mine + bytes);
        for (i = 0; i < n; ++i) { double s = 0; for (r = 0; r < sh->world; ++r) s += ((double *)sh->slot[r])[i]; out[i] = s; }
    } else {
        float *out = (float *)((char *)mine + bytes);
        for (i = 0; i < n; ++i) { float s = 0; for (r = 0; r < sh->world; ++r) s += ((float *)sh->slot[r])[i]; out[i] = s; }
    }
    pthread_barrier_wait(&sh->bar);
    CHECK_CUDA(cudaMemcpyAsync(buf, (char *)mine + bytes, bytes, cudaMemcpyHostToDevice, get_cuda_stream()));
    CHECK_CUDA(cudaStreamSynchronize(get_cuda_stream()));
}

/* copy-engine all-reduce (reduce-scatter by chunk owner + all-gather), see the file comment */
static void p2p_allreduce(struct dn_ddp *d, void *buf, size_t n, int is_double)
{
    dn_ddp_shared *sh = d->sh;
    const int W = d->world, r = d->rank;
    const size_t es = is_double ? sizeof(double) : sizeof(float);
    const size_t lo = n * r / W, hi = n * (r + 1) / W, m = hi - lo;
    int q;
    sh->cur[r] = buf;
    barrier_synced(d);                                   /* every rank's buffer is complete */
    if (!d->src_dev) {
        CHECK_CUDA(cudaMalloc((void **)&d->src_dev, W * sizeof(void *)));
        d->src_host = (void **)xcalloc(W, sizeof(void *));
    }
    if (d->scr_cap < W * m * es) {
        if (d->scr) cudaFree(d->scr);
        CHECK_CUDA(cudaMalloc(&d->scr, W * m * es));
        d->scr_cap = W * m * es;
    }
    if (m) {
        for (q = 0; q < W; ++q) {
            if (q == r) { d->src_host[q] = (char *)buf + lo * es; continue; }
            char *dst = (char *)d->scr + (size_t)q * m * es;
            CHECK_CUDA(cudaMemcpyPeerAsync(dst, d->gpu, (char *)sh->cur[q] + lo * es, sh->gpus[q], m * es, get_cuda_stream()));
            d->src_host[q] = dst;
        }
        CHECK_CUDA(cudaMemcpyAsync(d->src_dev, d->src_host, W * sizeof(void *), cudaMemcpyHostToDevice, get_cuda_stream()));
        /* the sum must not overwrite its own source before the kernel read it: sum into scratch slot r, copy back */
        char *res = (char *)d->scr + (size_t)r * m * es;
        if (is_double) ddp_sum_f64(m, W, (const double *const *)d->src_dev, (double *)res);
        else ddp_sum_f32(m, W, (const float *const *)d->src_dev, (float *)res);
        CHECK_CUDA(cudaMemcpyAsync((char *)buf + lo * es, res, m * es, cudaMemcpyDeviceToDevice, get_cuda_stream()));
    }
    barrier_synced(d);                                   /* every chunk is reduced in its owner's buffer */
    for (q = 0; q < W; ++q) {
        if (q == r) continue;
        const size_t ql = n * q / W, qh = n * (q + 1) / W;
        if (qh > ql)
            CHECK_CUDA(cudaMemcpyPeerAsync((char *)buf + ql * es, d->gpu, (char *)sh->cur[q] + ql * es, sh->gpus[q], (qh - ql) * es, get_cuda_stream()));
    }
    barrier_synced(d);                                   /* nobody reuses its buffer while a peer still reads it */
}

void ddp_acc_f32(size_t n, const float *src, float *dst);
void ddp_acc_f64(size_t n, const double *src, double *dst);

static void ensure_scratch(struct dn_ddp *d, size_t bytes)
{
    if (d->scr_cap < bytes) {
        if (d->scr) cudaFree(d->scr);
        CHECK_CUDA(cudaMalloc(&d->scr, bytes));
        d->scr_cap = bytes;
    }
}

/* ring all-reduce: chunk k = [n k / W, n (k+1) / W). Reduce-scatter step s: rank r pulls chunk (r-1-s) from rank r-1
   and adds it to its own copy; afterwards rank r owns the full sum of chunk r+1. All-gather step s: rank r copies
   chunk (r-s) from rank r-1. A barrier after every step (the neighbour's chunk is complete). */
static void ring_allreduce(struct dn_ddp *d, void *buf, size_t n, int is_double)
{
    dn_ddp_shared *sh = d->sh;
    const int W = d->world, r = d->rank, left = (r + W - 1) % W;
    const size_t es = is_double ? sizeof(double) : sizeof(float);
    int s;
    ensure_scratch(d, (n / W + 1) * es);
    sh->cur[r] = buf;
    barrier_synced(d);
    for (s = 0; s < W - 1; ++s) {
        const int j = ((r - 1 - s) % W + W) % W;
        const size_t lo = n * j / W, m = n * (j + 1) / W - lo;
        if (m) {
            CHECK_CUDA(cudaMemcpyPeerAsync(d->scr, d->gpu, (char *)sh->cur[left] + lo * es, sh->gpus[left], m * es, get_cuda_stream()));
            if (is_double) ddp_acc_f64(m, (const double *)d->scr, (double *)buf + lo);
            else ddp_acc_f32(m, (const float *)d->scr, (float *)buf + lo);
        }
        barrier_synced(d);
    }
    for (s = 0; s < W - 1; ++s) {
        const int j = ((r - s) % W + W) % W;
        const size_t lo = n * j / W, m = n * (j + 1) / W - lo;
        if (m) CHECK_CUDA(cudaMemcpyPeerAsync((char *)buf + lo * es, d->gpu, (char *)sh->cur[left] + lo * es, sh->gpus[left], m * es, get_cuda_stream()));
        barrier_synced(d);
    }
}

static void p2p_broadcast(struct dn_ddp *d, void *buf, size_t bytes)
{
    dn_ddp_shared *sh = d->sh;
    sh->cur[d->rank] = buf;
    barrier_synced(d);
    if (d->rank) CHECK_CUDA(cudaMemcpyPeerAsync(buf, d->gpu, sh->cur[0], sh->gpus[0], bytes, get_cuda_stream()));
    barrier_synced(d);
}

static void allreduce_impl(struct dn_ddp *d, void *buf, size_t n, int is_double)
{
#ifdef NCCL
    if (d->mode == DDP_NCCL) {
        NCCLCHECK(ncclAllReduce(buf, buf, n, is_double ? ncclDouble : ncclFloat, ncclSum, (ncclComm_t)d->comm, get_cuda_stream()));
        return;
    }
#endif
    if (d->mode == DDP_HOST) host_allreduce(d, buf, n, is_double);
    else if (n >= (size_t)(1 << 18) && d->world > 4) ring_allreduce(d, buf, n, is_double);   /* large buffers, > 4 GPUs */
    else p2p_allreduce(d, buf, n, is_double);
}

static void broadcast_impl(struct dn_ddp *d, float *buf, size_t n)
{
#ifdef NCCL
    if (d->mode == DDP_NCCL) { NCCLCHECK(ncclBroadcast(buf, buf, n, ncclFloat, 0, (ncclComm_t)d->comm, get_cuda_stream())); return; }
#endif
    if (d->mode == DDP_P2P) { p2p_broadcast(d, buf, n * sizeof(float)); return; }
    {   /* host: rank 0 stages, everyone copies */
        dn_ddp_shared *sh = d->sh;
        const size_t bytes = n * sizeof(float);
        if (d->rank == 0) {
            void *s0 = stage(sh, 0, 2 * bytes);
            CHECK_CUDA(cudaMemcpyAsync(s0, buf, bytes, cudaMemcpyDeviceToHost, get_cuda_stream()));
        }
        barrier_synced(d);
        if (d->rank) {
            CHECK_CUDA(cudaMemcpyAsync(buf, sh->slot[0], bytes, cudaMemcpyHostToDevice, get_cuda_stream()));
            CHECK_CUDA(cudaStreamSynchronize(get_cuda_stream()));
        }
        pthread_barrier_wait(&sh->bar);
    }
}

static void grp_add(struct dn_ddp *d, float *p, size_t n, int bcast)
{
    if (d->ngrp == d->grp_cap) { d->grp_cap = d->grp_cap ? 2 * d->grp_cap : 256; d->grp = (ddp_grp *)xrealloc(d->grp, d->grp_cap * sizeof(ddp_grp)); }
    d->grp[d->ngrp].p = p; d->grp[d->ngrp].n = n; d->grp[d->ngrp].bcast = bcast; d->ngrp++;
}

/* pack the grouped tensors of one kind into the flat buffer, run one collective, unpack */
static void grp_flush(struct dn_ddp *d, int bcast)
{
    int t, nt = 0;
    size_t tot = 0;
    for (t = 0; t < d->ngrp; ++t) if (d->grp[t].bcast == bcast) { ++nt; tot += d->grp[t].n; }
    if (!nt) return;
    if (d->flat_cap < tot) { if (d->flat) cudaFree(d->flat); CHECK_CUDA(cudaMalloc((void **)&d->flat, tot * sizeof(float))); d->flat_cap = tot; }
    if (d->gmeta_cap < nt) {
        if (d->gp_dev) { cudaFree(d->gp_dev); cudaFree(d->go_dev); cudaFree(d->gl_dev); }
        CHECK_CUDA(cudaMalloc((void **)&d->gp_dev, nt * sizeof(unsigned long long)));
        CHECK_CUDA(cudaMalloc((void **)&d->go_dev, nt * sizeof(size_t)));
        CHECK_CUDA(cudaMalloc((void **)&d->gl_dev, nt * sizeof(size_t)));
        d->gmeta_cap = nt;
    }
    unsigned long long *ph = (unsigned long long *)xcalloc(nt, sizeof(unsigned long long));
    size_t *oh = (size_t *)xcalloc(nt, sizeof(size_t)), *lh = (size_t *)xcalloc(nt, sizeof(size_t)), off = 0;
    int k = 0;
    for (t = 0; t < d->ngrp; ++t) if (d->grp[t].bcast == bcast) {
        ph[k] = (unsigned long long)(size_t)d->grp[t].p; oh[k] = off; lh[k] = d->grp[t].n; off += d->grp[t].n; ++k;
    }
    CHECK_CUDA(cudaMemcpyAsync(d->gp_dev, ph, nt * sizeof(unsigned long long), cudaMemcpyHostToDevice, get_cuda_stream()));
    CHECK_CUDA(cudaMemcpyAsync(d->go_dev, oh, nt * sizeof(size_t), cudaMemcpyHostToDevice, get_cuda_stream()));
    CHECK_CUDA(cudaMemcpyAsync(d->gl_dev, lh, nt * sizeof(size_t), cudaMemcpyHostToDevice, get_cuda_stream()));
    ddp_pack_gpu(nt, d->gp_dev, d->go_dev, d->gl_dev, d->flat, 0);
    if (bcast) broadcast_impl(d, d->flat, tot);
    else allreduce_impl(d, d->flat, tot, 0);
    ddp_pack_gpu(nt, d->gp_dev, d->go_dev, d->gl_dev, d->flat, 1);
    CHECK_CUDA(cudaStreamSynchronize(get_cuda_stream()));   /* host metadata arrays are freed next */
    free(ph); free(oh); free(lh);
}
#endif

void dn_ddp_allreduce_f32(const network *net, float *buf, size_t n)
{
    struct dn_ddp *d = net->ddp;
    if (!d || d->world == 1 || !n) return;
#ifdef GPU
    if (d->grouping && d->mode != DDP_NCCL) { grp_add(d, buf, n, 0); return; }
    allreduce_impl(d, buf, n, 0);
#else
    (void)buf;
#endif
}

/* Small all-reduce without host stream synchronisation (SyncBN statistics): every rank copies its buffer into
   publication slot s = call & 1 and records sready; one host barrier exchanges nothing but the order; every rank's
   stream waits for the peers' sready, pulls their slots (copy engine), records sread and sums the rows in rank order
   (identical result everywhere). Before a rank overwrites slot s again (two calls later) its stream waits for the
   peers' sread of that slot. The host threads never wait for the GPUs. */
#ifdef GPU
static void small_allreduce(struct dn_ddp *d, double *buf, size_t n)
{
    dn_ddp_shared *sh = d->sh;
    const int W = d->world, r = d->rank, s = (int)(d->scall++ & 1);
    cudaStream_t st = get_cuda_stream();
    int q;
    if (!d->sgath) CHECK_CUDA(cudaMalloc((void **)&d->sgath, (size_t)W * DDP_SMALL_CAP * sizeof(double)));
    for (q = 0; q < W; ++q) if (q != r) CHECK_CUDA(cudaStreamWaitEvent(st, (cudaEvent_t)sh->sread[2 * q + s], 0));
    CHECK_CUDA(cudaMemcpyAsync(sh->spub[2 * r + s], buf, n * sizeof(double), cudaMemcpyDeviceToDevice, st));
    CHECK_CUDA(cudaEventRecord((cudaEvent_t)sh->sready[2 * r + s], st));
    pthread_barrier_wait(&sh->bar);
    for (q = 0; q < W; ++q) {
        double *dst = d->sgath + (size_t)q * n;
        if (q == r) { CHECK_CUDA(cudaMemcpyAsync(dst, buf, n * sizeof(double), cudaMemcpyDeviceToDevice, st)); continue; }
        CHECK_CUDA(cudaStreamWaitEvent(st, (cudaEvent_t)sh->sready[2 * q + s], 0));
        CHECK_CUDA(cudaMemcpyPeerAsync(dst, d->gpu, sh->spub[2 * q + s], sh->gpus[q], n * sizeof(double), st));
    }
    CHECK_CUDA(cudaEventRecord((cudaEvent_t)sh->sread[2 * r + s], st));
    ddp_sum_rows_f64(n, W, d->sgath, buf);
}
#endif

void dn_ddp_allreduce_small_f64(const network *net, double *buf, size_t n)
{
    struct dn_ddp *d = net->ddp;
    if (!d || d->world == 1 || !n) return;
#ifdef GPU
    if (d->mode == DDP_P2P && n <= DDP_SMALL_CAP) { small_allreduce(d, buf, n); return; }
    allreduce_impl(d, buf, n, 1);
#else
    (void)buf;
#endif
}

void dn_ddp_allreduce_f64(const network *net, double *buf, size_t n)
{
    struct dn_ddp *d = net->ddp;
    if (!d || d->world == 1 || !n) return;
#ifdef GPU
    allreduce_impl(d, buf, n, 1);
#else
    (void)buf;
#endif
}

void dn_ddp_broadcast_f32(const network *net, float *buf, size_t n)
{
    struct dn_ddp *d = net->ddp;
    if (!d || d->world == 1 || !n) return;
#ifdef GPU
    if (d->grouping && d->mode != DDP_NCCL) { grp_add(d, buf, n, 1); return; }
    broadcast_impl(d, buf, n);
#else
    (void)buf;
#endif
}

int dn_ddp_allreduce_int(const network *net, int v)
{
    const struct dn_ddp *d = net->ddp;
    int r, s = 0;
    if (!d || d->world == 1) return v;
    d->sh->ivals[d->rank] = v;
    pthread_barrier_wait(&d->sh->bar);
    for (r = 0; r < d->world; ++r) s += d->sh->ivals[r];
    pthread_barrier_wait(&d->sh->bar);
    return s;
}

void dn_ddp_group_start(const network *net)
{
    struct dn_ddp *d = net->ddp;
    if (!d || d->world == 1) return;
#if defined(GPU) && defined(NCCL)
    if (d->mode == DDP_NCCL) { NCCLCHECK(ncclGroupStart()); return; }
#endif
    d->grouping = 1;
    d->ngrp = 0;
}

void dn_ddp_group_end(const network *net)
{
    struct dn_ddp *d = net->ddp;
    if (!d || d->world == 1) return;
#if defined(GPU) && defined(NCCL)
    if (d->mode == DDP_NCCL) { NCCLCHECK(ncclGroupEnd()); return; }
#endif
    d->grouping = 0;
#ifdef GPU
    grp_flush(d, 0);
    grp_flush(d, 1);
#endif
    d->ngrp = 0;
}

#ifdef GPU
void dn_ddp_alloc_syncbn(network *net)
{
    int i;
    for (i = 0; i < net->n; ++i) {
        layer *l = &net->layers[i];
        if ((l->type == CONVOLUTIONAL && l->batch_normalize) || l->type == BATCHNORM) {
            if (!l->syncbn_gpu) CHECK_CUDA(cudaMalloc((void **)&l->syncbn_gpu, syncbn_scratch_doubles(l->out_c) * sizeof(double)));
        }
    }
}
#endif
