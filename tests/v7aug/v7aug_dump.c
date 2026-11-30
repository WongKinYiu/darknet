/* Dump samples of the official YOLOv7 augmentation pipeline (src/yolov7_data.cpp) for checking.
 *   v7aug_dump <image list> <n images> <size> <out dir> [tiny|p5|yolov9] [threads] [k=v overrides, closed=1: close_mosaic]
 * Writes <out>/labels.txt ("sample cls x y w h", normalised), <out>/pixels.txt ("sample meanR meanG meanB"),
 * <out>/sample_XX.jpg (first 12 samples with boxes) and prints the loading speed. Extra args: hyp overrides k=v.
 * V7AUG_RAW=1: also <out>/images.u8 (n x 3 x size x size uint8, RGB planes, no boxes drawn) for loss checks. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include "darknet.h"
#include "data.h"
#include "image.h"
#include "utils.h"
#include "list.h"

typedef struct { int n, m, s; char **paths; const v7aug_params *hp; data d; void *shared; } job;
static void *run(void *p)
{
    job *j = (job *)p;
    if (j->shared) load_data_yolov7_shared(j->shared, j->paths, j->m, j->s, j->s, 1000, 6, 80, j->hp);   /* as load_threads */
    else j->d = load_data_yolov7(j->n, j->paths, j->m, j->s, j->s, 1000, 6, 80, j->hp);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 5) { fprintf(stderr, "usage: %s list n size outdir [tiny|p5] [threads]\n", argv[0]); return 2; }
    list *pl = get_paths(argv[1]);
    char **paths = (char **)list_to_array(pl);
    const int N = atoi(argv[2]), S = atoi(argv[3]), T = argc > 6 ? atoi(argv[6]) : 16;
    const char *out = argv[4];
    v7aug_params hp = { 1, T, 1.0f, 0.2f, 0.15f, 0.15f, 0.0f, 0.0f, 0.2f, 0.9f, 0.0f, 0.0f, 0.015f, 0.7f, 0.4f, 0.0f, 0.5f };
    if (argc > 5 && !strcmp(argv[5], "tiny")) { hp.mixup = 0.05f; hp.paste_in = 0.05f; hp.translate = 0.1f; hp.scale = 0.5f; }
    if (argc > 5 && !strcmp(argv[5], "yolov9")) {   /* aug_style=yolov9 with hyp.scratch-high.yaml */
        hp.v9 = 1; hp.albumentations = 1; hp.mosaic9 = 0; hp.paste_in = 0; hp.copy_paste = 0.3f; hp.mixup = 0.15f;
        hp.translate = 0.1f; hp.scale = 0.9f;
    }
    for (int a = 7; a < argc; ++a) {     /* overrides: mixup=0 paste_in=0 mosaic9=0 ... */
        char k[64]; float v;
        if (sscanf(argv[a], "%63[^=]=%f", k, &v) != 2) continue;
        if (!strcmp(k, "mixup")) hp.mixup = v; else if (!strcmp(k, "paste_in")) hp.paste_in = v;
        else if (!strcmp(k, "mosaic9")) hp.mosaic9 = v; else if (!strcmp(k, "scale")) hp.scale = v;
        else if (!strcmp(k, "translate")) hp.translate = v; else if (!strcmp(k, "copy_paste")) hp.copy_paste = v;
        else if (!strcmp(k, "closed")) hp.mosaic_closed = (int)v; else if (!strcmp(k, "albumentations")) hp.albumentations = (int)v;
        else fprintf(stderr, "unknown override %s\n", k);
    }
    char fn[1024];
    snprintf(fn, sizeof(fn), "%s/labels.txt", out);
    FILE *fl = fopen(fn, "w");
    snprintf(fn, sizeof(fn), "%s/pixels.txt", out);
    FILE *fp = fopen(fn, "w");
    if (!fl || !fp) { fprintf(stderr, "cannot write to %s\n", out); return 2; }
    const int raw = getenv("V7AUG_RAW") && atoi(getenv("V7AUG_RAW"));
    FILE *fr = 0;
    if (raw) { snprintf(fn, sizeof(fn), "%s/images.u8", out); fr = fopen(fn, "wb"); if (!fr) return 2; }
    unsigned char *u8 = raw ? (unsigned char *)xcalloc((size_t)3 * S * S, 1) : 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int done = 0;
    while (done < N) {
        const int per = 4, nb = (N - done) < T * per ? (N - done + per - 1) / per : T;
        job *js = (job *)xcalloc(nb, sizeof(job));
        pthread_t *th = (pthread_t *)xcalloc(nb, sizeof(pthread_t));
        void *sh = getenv("V7AUG_SHARED") ? v7_shared_batch_new(nb * per, S, S, 1000, 6) : NULL;   /* V7AUG_SHARED=1: dynamic distribution */
        for (int t = 0; t < nb; ++t) { js[t].n = per; js[t].m = pl->size; js[t].s = S; js[t].paths = paths; js[t].hp = &hp; js[t].shared = sh; pthread_create(&th[t], 0, run, &js[t]); }
        for (int t = 0; t < nb; ++t) pthread_join(th[t], 0);
        data all = { 0 };
        if (sh) all = v7_shared_batch_take(sh);   /* rows 0 .. nb*per-1, read as job t's rows t*per .. */
        const int bench = getenv("V7AUG_BENCH") != NULL;   /* loader throughput only: no per-sample output */
        for (int t = 0; t < nb; ++t) {
            if (bench) done = done + per < N ? done + per : N;
            for (int i = 0; i < per && done < N && !bench; ++i, ++done) {
                float *X = sh ? all.X.vals[t * per + i] : js[t].d.X.vals[i], *y = sh ? all.y.vals[t * per + i] : js[t].d.y.vals[i];
                double mr = 0, mg = 0, mb = 0;
                const int HW = S * S;
                for (int k = 0; k < HW; ++k) { mr += X[k]; mg += X[HW + k]; mb += X[2 * HW + k]; }
                fprintf(fp, "%d %.5f %.5f %.5f\n", done, mr / HW, mg / HW, mb / HW);
                image im = { S, S, 3, X };
                if (raw) { for (int k = 0; k < 3 * HW; ++k) { float v = X[k] * 255.0f + 0.5f; u8[k] = v < 0 ? 0 : v > 255 ? 255 : (unsigned char)v; } fwrite(u8, 1, (size_t)3 * HW, fr); }
                for (int b = 0; b < 1000 && y[b * 6]; ++b) {
                    const float *q = y + b * 6;
                    fprintf(fl, "%d %d %.6f %.6f %.6f %.6f\n", done, (int)q[4], q[0], q[1], q[2], q[3]);
                    if (done < 12 && !raw) {
                        const int l = (int)((q[0] - q[2] / 2) * S), r = (int)((q[0] + q[2] / 2) * S);
                        const int tp = (int)((q[1] - q[3] / 2) * S), bt = (int)((q[1] + q[3] / 2) * S);
                        draw_box_width(im, l, tp, r, bt, 2, 1, 0, 0);
                    }
                }
                if (done < 12 && !raw) { snprintf(fn, sizeof(fn), "%s/sample_%02d", out, done); save_image(im, fn); }
            }
            if (!sh) free_data(js[t].d);
        }
        if (sh) free_data(all);
        free(js); free(th);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double sec = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
    v7aug_prof_report();
    printf("%d samples in %.1f s with %d threads: %.1f img/s (%.1f ms per image per thread)\n", N, sec, T, N / sec, 1000.0 * sec * T / N);
    fclose(fl); fclose(fp);
    if (fr) fclose(fr);
    return 0;
}
