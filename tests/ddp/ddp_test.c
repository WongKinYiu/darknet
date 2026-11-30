/* Multi-GPU test of src/ddp.c - exact results of all-reduce (f32, f64, grouped) and broadcast, and the
   time of a 150 MB (gradient-sized) all-reduce.   ddp_test <gpu> <gpu> [...]   (DARKNET_DDP=p2p|host|nccl) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#include "darknet.h"
#include "dark_cuda.h"
#include "ddp.h"
#include "utils.h"

static network nets[16];
static int W, gpus[16], fails[16];
static double ms_big[16], ms_small[16];

static void *run(void *p)
{
    const int r = (int)(size_t)p;
    network *net = &nets[r];
    cuda_set_device(gpus[r]);
    const size_t n1 = 1000003, n2 = 37;      /* odd sizes: chunks of different length */
    float *h = (float *)xcalloc(n1, sizeof(float));
    size_t i;
    for (i = 0; i < n1; ++i) h[i] = (float)((i % 97) + 1000 * r);
    float *a = cuda_make_array(h, n1), *b;
    dn_ddp_allreduce_f32(net, a, n1);
    cuda_pull_array(a, h, n1);
    for (i = 0; i < n1; ++i) {           /* sum_r (i%97 + 1000 r) = W (i%97) + 1000 W (W-1) / 2 (exact in float) */
        const float want = (float)(W * (i % 97) + 1000.0 * W * (W - 1) / 2);
        if (h[i] != want) { fails[r]++; break; }
    }
    /* grouped: two tensors packed */
    for (i = 0; i < n2; ++i) h[i] = (float)(r + 1);
    a = cuda_make_array(h, n2);
    b = cuda_make_array(h, n2);
    dn_ddp_group_start(net);
    dn_ddp_allreduce_f32(net, a, n2);
    dn_ddp_allreduce_f32(net, b, n2);
    dn_ddp_group_end(net);
    cuda_pull_array(b, h, n2);
    for (i = 0; i < n2; ++i) if (h[i] != (float)(W * (W + 1) / 2)) { fails[r]++; break; }
    /* f64 */
    double hd[5] = { 0.1 * r, 1, 2, 3, 1e-12 * r }, *dd;
    cudaMalloc((void **)&dd, sizeof(hd));
    cudaMemcpy(dd, hd, sizeof(hd), cudaMemcpyHostToDevice);
    dn_ddp_allreduce_f64(net, dd, 5);
    cudaMemcpy(hd, dd, sizeof(hd), cudaMemcpyDeviceToHost);
    double s01 = 0; int q; for (q = 0; q < W; ++q) s01 += 0.1 * q;
    if (hd[1] != W || fabs(hd[0] - s01) > 1e-12) fails[r]++;
    /* broadcast from rank 0 */
    for (i = 0; i < n2; ++i) h[i] = (float)(r * 10 + i);
    a = cuda_make_array(h, n2);
    dn_ddp_broadcast_f32(net, a, n2);
    cuda_pull_array(a, h, n2);
    for (i = 0; i < n2; ++i) if (h[i] != (float)i) { fails[r]++; break; }
    /* small all-reduce (SyncBN statistics): 2048 back-to-back calls without host synchronisation, sizes vary,
       64 buffers in rotation, checked every 64 calls */
    {
        const int NB = 64, CAP = 2048;
        double *src_h, *res_h, *bufs;
        int k;
        cudaHostAlloc((void **)&src_h, (size_t)NB * CAP * sizeof(double), cudaHostAllocPortable);
        cudaHostAlloc((void **)&res_h, (size_t)NB * CAP * sizeof(double), cudaHostAllocPortable);
        cudaMalloc((void **)&bufs, (size_t)NB * CAP * sizeof(double));
        struct timespec s0, s1;
        clock_gettime(CLOCK_MONOTONIC, &s0);
        for (k = 0; k < 2048; ++k) {
            const int slot = k % NB, n = (k * 37) % CAP + 1;
            double *hs = src_h + (size_t)slot * CAP, *dv = bufs + (size_t)slot * CAP;
            int j;
            for (j = 0; j < n; ++j) hs[j] = r * 0.25 + k + j;
            cudaMemcpyAsync(dv, hs, n * sizeof(double), cudaMemcpyHostToDevice, get_cuda_stream());
            dn_ddp_allreduce_small_f64(net, dv, n);
            cudaMemcpyAsync(res_h + (size_t)slot * CAP, dv, n * sizeof(double), cudaMemcpyDeviceToHost, get_cuda_stream());
            if (slot == NB - 1) {
                int k2;
                cudaStreamSynchronize(get_cuda_stream());
                for (k2 = k - NB + 1; k2 <= k; ++k2) {
                    const int n2_ = (k2 * 37) % CAP + 1;
                    const double *rr = res_h + (size_t)(k2 % NB) * CAP;
                    for (j = 0; j < n2_; ++j)
                        if (rr[j] != 0.25 * W * (W - 1) / 2 + (double)W * (k2 + j)) { fails[r]++; k2 = k + 1; break; }
                }
            }
        }
        cudaStreamSynchronize(get_cuda_stream());
        clock_gettime(CLOCK_MONOTONIC, &s1);
        ms_small[r] = 1e3 * ((s1.tv_sec - s0.tv_sec) + 1e-9 * (s1.tv_nsec - s0.tv_nsec)) / 2048;
    }
    /* timing: 150 MB */
    const size_t nb = 150u << 18;
    float *big = cuda_make_array(NULL, nb);
    dn_ddp_allreduce_f32(net, big, nb);   /* warm-up */
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int it;
    for (it = 0; it < 5; ++it) dn_ddp_allreduce_f32(net, big, nb);
    cudaStreamSynchronize(get_cuda_stream());
    clock_gettime(CLOCK_MONOTONIC, &t1);
    ms_big[r] = 1e3 * ((t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec)) / 5;
    free(h);
    return 0;
}

int main(int argc, char **argv)
{
    int i;
    W = argc - 1;
    if (W < 2 || W > 16) { fprintf(stderr, "usage: %s gpu gpu [...]\n", argv[0]); return 2; }
    for (i = 0; i < W; ++i) gpus[i] = atoi(argv[i + 1]);
    memset(nets, 0, sizeof(nets));
    dn_ddp_init(nets, W, gpus);
    pthread_t th[16];
    for (i = 0; i < W; ++i) pthread_create(&th[i], 0, run, (void *)(size_t)i);
    int f = 0;
    for (i = 0; i < W; ++i) { pthread_join(th[i], 0); f += fails[i]; }
    printf("%s: %d GPUs, 150 MB all-reduce %.1f ms, small all-reduce (incl. H2D/D2H) %.1f us/call\n", f ? "FAIL" : "ok", W, ms_big[0], 1e3 * ms_small[0]);
    return f ? 1 : 0;
}
