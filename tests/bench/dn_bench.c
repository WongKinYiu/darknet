/* dn_bench: network forward latency / throughput benchmark (builds against both upstream darknet and this fork).
 *
 *   dn_bench <cfg> <weights> [--gpu] [--batch B] [--size S] [--warmup W] [--iters N] [--json out.json]
 *
 * Pure network time (network_predict / network_predict_gpu), input already in host memory,
 * synchronised after every iteration. Reports min / median / p95 / mean in ms and img/s.
 * Plain C (C11 subset) for GCC and MSVC.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "darknet.h"
#include "network.h"
#include "parser.h"
#include "utils.h"
#include "dark_cuda.h"

static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

int main(int argc, char **argv)
{
    const char *cfg, *weights, *json = NULL;
    int use_gpu = 0, batch = 1, size = 0, warmup = 50, iters = 500, i;
    network net;
    float *x;
    double *t, sum = 0;
    size_t n;
    if (argc < 3) { fprintf(stderr, "usage: %s cfg weights [--gpu] [--batch B] [--size S] [--warmup W] [--iters N] [--json f]\n", argv[0]); return 2; }
    cfg = argv[1]; weights = argv[2];
    for (i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--gpu")) use_gpu = 1;
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--size") && i + 1 < argc) size = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--json") && i + 1 < argc) json = argv[++i];
    }
#ifdef GPU
    gpu_index = use_gpu ? 0 : -1;
    if (use_gpu) cuda_set_device(0);
#else
    if (use_gpu) { fprintf(stderr, "built without GPU\n"); return 2; }
#endif
    net = parse_network_cfg_custom((char *)cfg, batch, 1);
    if (size > 0 && (net.w != size || net.h != size)) resize_network(&net, size, size);
    load_weights(&net, (char *)weights);
    fuse_conv_batchnorm(net);     /* same as `detector test` / `detector valid` */
    calculate_binary_weights(net);
    n = (size_t)net.w * net.h * net.c * net.batch;
    x = (float *)xcalloc(n, sizeof(float));
    for (i = 0; i < (int)n; ++i) x[i] = (float)((i * 2654435761u) % 1000) / 1000.f;
    t = (double *)xcalloc(iters, sizeof(double));
    for (i = 0; i < warmup + iters; ++i) {
        double t0 = get_time_point();
#ifdef GPU
        if (use_gpu) { network_predict_gpu(net, x); cudaDeviceSynchronize(); } else
#endif
        network_predict(net, x);
        if (i >= warmup) { t[i - warmup] = (get_time_point() - t0) / 1000.0; sum += t[i - warmup]; }
    }
    qsort(t, iters, sizeof(double), cmpd);
    {
        double med = t[iters / 2], p95 = t[(int)(iters * 0.95)], mean = sum / iters;
        printf("BENCH cfg=%s batch=%d size=%dx%d gpu=%d min=%.3fms median=%.3fms p95=%.3fms mean=%.3fms img/s=%.1f\n",
               cfg, net.batch, net.w, net.h, use_gpu, t[0], med, p95, mean, 1000.0 * net.batch / med);
        if (json) {
            FILE *f = fopen(json, "w");
            if (f) {
                fprintf(f, "{\"cfg\":\"%s\",\"batch\":%d,\"w\":%d,\"h\":%d,\"gpu\":%d,\"warmup\":%d,\"iters\":%d,"
                           "\"min_ms\":%.4f,\"median_ms\":%.4f,\"p95_ms\":%.4f,\"mean_ms\":%.4f,\"img_per_s\":%.2f}\n",
                        cfg, net.batch, net.w, net.h, use_gpu, warmup, iters, t[0], med, p95, mean, 1000.0 * net.batch / med);
                fclose(f);
            }
        }
    }
    free(t); free(x);
    return 0;
}
