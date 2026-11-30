/* Per-layer CPU forward timing (inference, BN fused), aggregated by layer type and activation.
 *   dn_layerbench <cfg> <weights> [iters]
 * Prints: LAYER <type>/<activation> total_ms (median over iterations of the per-type sum)
 * Builds against both upstream darknet and this fork.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "darknet.h"
#include "network.h"
#include "parser.h"
#include "utils.h"
#include "activations.h"

static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

int main(int argc, char **argv)
{
    int iters = argc > 3 ? atoi(argv[3]) : 5, it, i;
    network net;
    float *x;
    double *acc;          /* [layer][iter] */
    char key[256][64];
    int nkeys = 0, *kidx;
    double ktime[256][64];
    if (argc < 3) { fprintf(stderr, "usage: %s cfg weights [iters]\n", argv[0]); return 1; }
#ifdef GPU
    gpu_index = -1;
#endif
    net = parse_network_cfg_custom(argv[1], 1, 1);
    load_weights(&net, argv[2]);
    fuse_conv_batchnorm(net);
    x = (float *)calloc(net.inputs, sizeof(float));
    for (i = 0; i < net.inputs; ++i) x[i] = rand_uniform(0, 1);
    acc = (double *)calloc((size_t)net.n * (iters + 1), sizeof(double));
    kidx = (int *)calloc(net.n, sizeof(int));
    memset(ktime, 0, sizeof(ktime));
    for (i = 0; i < net.n; ++i) {
        char k[64];
        int j;
        layer *l = &net.layers[i];
        snprintf(k, sizeof(k), "%s/%s", get_layer_string(l->type), (l->type == CONVOLUTIONAL || l->type == SHORTCUT) ? get_activation_string(l->activation) : "-");
        for (j = 0; j < nkeys; ++j) if (!strcmp(key[j], k)) break;
        if (j == nkeys && nkeys < 256) { strcpy(key[nkeys], k); nkeys++; }
        kidx[i] = j;
    }
    for (it = 0; it <= iters; ++it) {           /* iteration 0 = warm-up */
        network_state st = { 0 };
        st.net = net;
        st.index = 0;
        st.input = x;
        st.truth = 0;
        st.train = 0;
        st.delta = 0;
        st.workspace = net.workspace;
        for (i = 0; i < net.n; ++i) {
            layer l = net.layers[i];
            double t0;
            st.index = i;
            t0 = get_time_point();
            l.forward(l, st);
            if (it > 0) ktime[kidx[i]][it - 1] += (get_time_point() - t0) / 1000.0;
            st.input = l.output;
        }
    }
    {
        double total = 0;
        for (i = 0; i < nkeys; ++i) {
            qsort(ktime[i], iters, sizeof(double), cmp_d);
            printf("LAYER %-28s %9.2f ms\n", key[i], ktime[i][iters / 2]);
            total += ktime[i][iters / 2];
        }
        printf("LAYER %-28s %9.2f ms\n", "TOTAL", total);
    }
    free(x); free(acc); free(kidx);
    return 0;
}
