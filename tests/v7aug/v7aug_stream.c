/* Stream training minibatches made by darknet's YOLOv7 augmentation (src/yolov7_data.cpp) to stdout, exactly
 * as `detector train` makes them (one process, the shared-batch loader on T threads, one global epoch permutation).
 *   v7aug_stream <image list> <size> <batch> <threads> [tiny|p5] [k=v hyp overrides...]
 * Per batch: int32 nbox, batch x 3 x size x size uint8 (RGB planes), nbox x 6 float32 (image, class, x, y, w, h;
 * normalised xywh). Runs until stdout is closed. Used by tools_upgrade/yolov7_ref_run.py (YOLOV7_DN_DATA, official
 * PyTorch training on darknet's data). V7AUG_CACHE=<file> uses the decoded-image cache. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <signal.h>
#include "darknet.h"
#include "data.h"
#include "utils.h"
#include "list.h"

typedef struct { int m, s; char **paths; const v7aug_params *hp; void *shared; } job;
static void *run(void *p)
{
    job *j = (job *)p;
    load_data_yolov7_shared(j->shared, j->paths, j->m, j->s, j->s, 1000, 6, 80, j->hp);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 5) { fprintf(stderr, "usage: %s list size batch threads [tiny|p5] [k=v...]\n", argv[0]); return 2; }
    signal(SIGPIPE, SIG_DFL);
    list *pl = get_paths(argv[1]);
    char **paths = (char **)list_to_array(pl);
    const int S = atoi(argv[2]), B = atoi(argv[3]), T = atoi(argv[4]);
    v7aug_params hp = { 1, T, 1.0f, 0.2f, 0.15f, 0.15f, 0.0f, 0.0f, 0.2f, 0.9f, 0.0f, 0.0f, 0.015f, 0.7f, 0.4f, 0.0f, 0.5f, NULL };
    if (argc > 5 && !strcmp(argv[5], "tiny")) { hp.mixup = 0.05f; hp.paste_in = 0.05f; hp.translate = 0.1f; hp.scale = 0.5f; }
    for (int a = 6; a < argc; ++a) {
        char k[64]; float v;
        if (sscanf(argv[a], "%63[^=]=%f", k, &v) != 2) continue;
        if (!strcmp(k, "mixup")) hp.mixup = v; else if (!strcmp(k, "paste_in")) hp.paste_in = v;
        else if (!strcmp(k, "mosaic9")) hp.mosaic9 = v; else if (!strcmp(k, "scale")) hp.scale = v;
        else if (!strcmp(k, "translate")) hp.translate = v; else if (!strcmp(k, "copy_paste")) hp.copy_paste = v;
        else { fprintf(stderr, "unknown override %s\n", k); return 2; }
    }
    fprintf(stderr, "v7aug_stream: %d images, size %d, batch %d, %d threads, mosaic %g mosaic9 %g mixup %g paste_in %g "
            "translate %g scale %g\n", pl->size, S, B, T, hp.mosaic, hp.mosaic9, hp.mixup, hp.paste_in, hp.translate, hp.scale);
    const size_t HW = (size_t)S * S;
    unsigned char *u8 = (unsigned char *)xcalloc(3 * HW * B, 1);
    float *lab = (float *)xcalloc((size_t)B * 1000 * 6, sizeof(float));
    job *js = (job *)xcalloc(T, sizeof(job));
    pthread_t *th = (pthread_t *)xcalloc(T, sizeof(pthread_t));
    for (;;) {
        void *sh = v7_shared_batch_new(B, S, S, 1000, 6);
        for (int t = 0; t < T; ++t) { js[t].m = pl->size; js[t].s = S; js[t].paths = paths; js[t].hp = &hp; js[t].shared = sh; pthread_create(&th[t], 0, run, &js[t]); }
        for (int t = 0; t < T; ++t) pthread_join(th[t], 0);
        data d = v7_shared_batch_take(sh);
        int nb = 0;
        for (int i = 0; i < B; ++i) {
            const float *X = d.X.vals[i], *y = d.y.vals[i];
            unsigned char *o = u8 + 3 * HW * i;
            for (size_t k = 0; k < 3 * HW; ++k) { const float v = X[k] * 255.0f + 0.5f; o[k] = v < 0 ? 0 : v > 255 ? 255 : (unsigned char)v; }
            for (int b = 0; b < 1000 && y[b * 6]; ++b) {
                const float *q = y + b * 6;
                float *r = lab + (size_t)nb * 6;
                r[0] = (float)i; r[1] = q[4]; r[2] = q[0]; r[3] = q[1]; r[4] = q[2]; r[5] = q[3];
                ++nb;
            }
        }
        free_data(d);
        if (fwrite(&nb, sizeof(int), 1, stdout) != 1 || fwrite(u8, 1, 3 * HW * B, stdout) != 3 * HW * B ||
            fwrite(lab, sizeof(float), (size_t)nb * 6, stdout) != (size_t)nb * 6) break;
        fflush(stdout);
    }
    return 0;
}
