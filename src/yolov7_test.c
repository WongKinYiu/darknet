/* official YOLOv7 test.py metrics, see yolov7_test.h.
 *
 * test.py, per image (predictions in NMS output order = descending confidence over all classes, max_det 300):
 *   for each target class: every prediction of that class takes its best-IoU target of the class; in prediction order,
 *   a prediction whose best IoU > 0.5 and whose target is not detected yet marks it detected and is correct at the
 *   thresholds iou > linspace(0.5, 0.95, 10); a prediction whose best target is taken stays wrong (no second choice).
 * ap_per_class: detections sorted by -conf; per target class, recall / precision curves, p and r sampled at 1000
 *   confidences (np.interp, left 1 / 0), AP from compute_ap (sentinels [0, rec, rec[-1] + 0.01] / [1, prec, 0],
 *   precision envelope, 101-point np.interp + trapz); P, R at the argmax of the class-mean F1.
 * fitness (utils/metrics.py) = 0.1 mAP@0.5 + 0.9 mAP@0.5:0.95.
 *
 * v7test_set_v9(ctx, 1): the official YOLOv9 val.py metrics instead (YOLOv5 lineage):
 *   process_batch: per IoU threshold t, the (label, prediction) pairs of the same class with IoU >= t; each prediction
 *   keeps its best-IoU label, then each label keeps the first (= highest-confidence) of those predictions;
 *   compute_ap: sentinels [0, rec, 1.0] / [1, prec, 0]; P, R at the argmax of smooth(mean F1, 0.1).
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "yolov7_test.h"
#include "utils.h"

#define NIOU 10

typedef struct {
    int n, nl;
    float *conf; short *cls; unsigned short *correct;   /* correct: bit k = IoU threshold k */
    short *tcls; float *tbox;                             /* tbox: normalised x, y, w, h */
} v7t_img;

struct v7test_ctx { int m, v9; v7t_img *im; };

void v7test_set_v9(v7test_ctx *c, int v9) { c->v9 = v9; }

v7test_ctx *v7test_create(char **paths, int m)
{
    v7test_ctx *c = (v7test_ctx *)xcalloc(1, sizeof(v7test_ctx));
    int i;
    c->m = m;
    c->im = (v7t_img *)xcalloc(m, sizeof(v7t_img));
    #pragma omp parallel for schedule(dynamic, 16)
    for (i = 0; i < m; ++i) {
        float *rows = NULL;
        const int n = v7_label_boxes(paths[i], &rows);
        int k;
        c->im[i].nl = n;
        if (n) {
            c->im[i].tcls = (short *)xcalloc(n, sizeof(short));
            c->im[i].tbox = (float *)xcalloc((size_t)4 * n, sizeof(float));
            for (k = 0; k < n; ++k) {
                c->im[i].tcls[k] = (short)rows[5 * k];
                memcpy(c->im[i].tbox + 4 * k, rows + 5 * k + 1, 4 * sizeof(float));
            }
        }
        free(rows);
    }
    return c;
}

void v7test_reset(v7test_ctx *c)
{
    int i;
    for (i = 0; i < c->m; ++i) {
        free(c->im[i].conf); free(c->im[i].cls); free(c->im[i].correct);
        c->im[i].conf = NULL; c->im[i].cls = NULL; c->im[i].correct = NULL; c->im[i].n = 0;
    }
}

void v7test_free(v7test_ctx *c)
{
    int i;
    if (!c) return;
    v7test_reset(c);
    for (i = 0; i < c->m; ++i) { free(c->im[i].tcls); free(c->im[i].tbox); }
    free(c->im);
    free(c);
}

typedef struct { float conf, x1, y1, x2, y2; int cls, ord; } v7t_pred;
static int v7t_pred_cmp(const void *a, const void *b)   /* descending confidence, ties in generation order */
{
    const v7t_pred *x = (const v7t_pred *)a, *y = (const v7t_pred *)b;
    if (x->conf != y->conf) return x->conf > y->conf ? -1 : 1;
    return x->ord - y->ord;
}

static float v7t_iou(const float *a, const float *b)   /* utils/general.py box_iou (xyxy) */
{
    const float iw = fminf(a[2], b[2]) - fmaxf(a[0], b[0]), ih = fminf(a[3], b[3]) - fmaxf(a[1], b[1]);
    const float inter = (iw > 0 ? iw : 0) * (ih > 0 ? ih : 0);
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
}

static float v7t_clip(float v, float hi) { return v < 0 ? 0 : (v > hi ? hi : v); }

void v7test_add(v7test_ctx *c, int idx, detection *dets, int nboxes, int classes, int w0, int h0)
{
    v7t_img *im = &c->im[idx];
    int i, j, n = 0, k;
    for (i = 0; i < nboxes; ++i) for (j = 0; j < classes; ++j) if (dets[i].prob[j] > 0) ++n;
    v7t_pred *p = (v7t_pred *)xcalloc(n ? n : 1, sizeof(v7t_pred));
    n = 0;
    for (i = 0; i < nboxes; ++i) {
        const box b = dets[i].bbox;   /* scale_coords + clip_coords, as the COCO JSON path */
        const float x1 = v7t_clip(b.x - b.w / 2, (float)w0), x2 = v7t_clip(b.x + b.w / 2, (float)w0);
        const float y1 = v7t_clip(b.y - b.h / 2, (float)h0), y2 = v7t_clip(b.y + b.h / 2, (float)h0);
        for (j = 0; j < classes; ++j) if (dets[i].prob[j] > 0) {
            p[n].conf = dets[i].prob[j]; p[n].cls = j; p[n].ord = n;
            p[n].x1 = x1; p[n].y1 = y1; p[n].x2 = x2; p[n].y2 = y2;
            ++n;
        }
    }
    qsort(p, n, sizeof(v7t_pred), v7t_pred_cmp);
    im->n = n;
    im->conf = (float *)xcalloc(n ? n : 1, sizeof(float));
    im->cls = (short *)xcalloc(n ? n : 1, sizeof(short));
    im->correct = (unsigned short *)xcalloc(n ? n : 1, sizeof(unsigned short));
    for (k = 0; k < n; ++k) { im->conf[k] = p[k].conf; im->cls[k] = (short)p[k].cls; }
    const int nl = im->nl;
    if (nl && n) {
        float *tb = (float *)xcalloc((size_t)4 * nl, sizeof(float));
        char *det = (char *)xcalloc(nl, 1), *cls_done = (char *)xcalloc(nl, 1);
        int ndet = 0, t, u;
        float iouv[NIOU];
        for (k = 0; k < NIOU; ++k) iouv[k] = 0.5f + (float)k * (0.45f / 9.f);   /* torch.linspace(0.5, 0.95, 10) */
        for (t = 0; t < nl; ++t) {   /* xywh2xyxy + scale to the original image + clip */
            const float *r = im->tbox + 4 * t;
            tb[4 * t + 0] = v7t_clip((r[0] - r[2] / 2) * w0, (float)w0); tb[4 * t + 1] = v7t_clip((r[1] - r[3] / 2) * h0, (float)h0);
            tb[4 * t + 2] = v7t_clip((r[0] + r[2] / 2) * w0, (float)w0); tb[4 * t + 3] = v7t_clip((r[1] + r[3] / 2) * h0, (float)h0);
        }
        if (c->v9) {   /* YOLOv9 val.py process_batch */
            int *bl = (int *)xcalloc(n, sizeof(int)), *first = (int *)xcalloc(nl, sizeof(int));
            float *bv = (float *)xcalloc(n, sizeof(float));
            for (k = 0; k < n; ++k) {     /* best same-class label (IoU >= t implies the best one is >= t) */
                const float pb[4] = { p[k].x1, p[k].y1, p[k].x2, p[k].y2 };
                bl[k] = -1; bv[k] = -1;
                for (u = 0; u < nl; ++u) if (im->tcls[u] == p[k].cls) {
                    const float v = v7t_iou(pb, tb + 4 * u);
                    if (v > bv[k]) { bv[k] = v; bl[k] = u; }
                }
            }
            for (j = 0; j < NIOU; ++j) {
                for (u = 0; u < nl; ++u) first[u] = -1;
                for (k = 0; k < n; ++k) if (bl[k] >= 0 && bv[k] >= iouv[j] && first[bl[k]] < 0) first[bl[k]] = k;
                for (u = 0; u < nl; ++u) if (first[u] >= 0) im->correct[first[u]] |= (unsigned short)(1u << j);
            }
            free(bl); free(first); free(bv);
            free(tb); free(det); free(cls_done);
            free(p);
            return;
        }
        for (t = 0; t < nl; ++t) {   /* torch.unique: each target class once (the order does not change the result) */
            if (cls_done[t]) continue;
            const int cl = im->tcls[t];
            for (u = t; u < nl; ++u) if (im->tcls[u] == cl) cls_done[u] = 1;
            for (k = 0; k < n && ndet < nl; ++k) {
                if (p[k].cls != cl) continue;
                const float pb[4] = { p[k].x1, p[k].y1, p[k].x2, p[k].y2 };
                float best = -1; int bi = -1;
                for (u = 0; u < nl; ++u) if (im->tcls[u] == cl) {   /* max(1): first maximum */
                    const float v = v7t_iou(pb, tb + 4 * u);
                    if (v > best) { best = v; bi = u; }
                }
                if (!(best > iouv[0]) || det[bi]) continue;
                det[bi] = 1; ++ndet;
                unsigned short mask = 0;
                for (u = 0; u < NIOU; ++u) if (best > iouv[u]) mask |= (unsigned short)(1u << u);
                im->correct[k] = mask;
            }
        }
        free(tb); free(det); free(cls_done);
    }
    free(p);
}

/* np.interp(x, xp, fp, left, right) for non-decreasing xp */
static double v7t_interp(double x, const double *xp, const double *fp, int n, double left, double right)
{
    if (n <= 0) return left;
    if (x < xp[0]) return left;
    if (x > xp[n - 1]) return right;
    if (x == xp[n - 1]) return fp[n - 1];
    int lo = 0, hi = n - 1;        /* largest j with xp[j] <= x (j < n - 1 here) */
    while (hi - lo > 1) { const int mid = (lo + hi) / 2; if (xp[mid] <= x) lo = mid; else hi = mid; }
    const double dx = xp[lo + 1] - xp[lo];
    if (dx == 0) return fp[lo + 1];
    return fp[lo] + (fp[lo + 1] - fp[lo]) * (x - xp[lo]) / dx;
}

static double v7t_compute_ap(const double *rec, const double *prec, int n, double *mrec, double *mpre, int v9)
{
    int k;
    mrec[0] = 0; mpre[0] = 1;
    for (k = 0; k < n; ++k) { mrec[k + 1] = rec[k]; mpre[k + 1] = prec[k]; }
    mrec[n + 1] = v9 ? 1.0 : rec[n - 1] + 0.01; mpre[n + 1] = 0;
    for (k = n; k >= 0; --k) if (mpre[k + 1] > mpre[k]) mpre[k] = mpre[k + 1];   /* precision envelope */
    double ap = 0, prev = 0;
    for (k = 0; k <= 100; ++k) {    /* np.trapz(np.interp(linspace(0, 1, 101), mrec, mpre), x) */
        const double y = v7t_interp(k / 100.0, mrec, mpre, n + 2, mpre[0], mpre[n + 1]);
        if (k) ap += (prev + y) * 0.5 * 0.01;
        prev = y;
    }
    return ap;
}

typedef struct { float conf; int cls; unsigned short correct; int ord; } v7t_det;
static int v7t_det_cmp(const void *a, const void *b)
{
    const v7t_det *x = (const v7t_det *)a, *y = (const v7t_det *)b;
    if (x->conf != y->conf) return x->conf > y->conf ? -1 : 1;
    return x->ord - y->ord;
}

v7test_result v7test_compute(v7test_ctx *c)
{
    v7test_result res = { 0 };
    size_t nd = 0, nt = 0, q;
    int i, k, maxc = 0;
    for (i = 0; i < c->m; ++i) {
        nd += c->im[i].n; nt += c->im[i].nl;
        for (k = 0; k < c->im[i].nl; ++k) if (c->im[i].tcls[k] + 1 > maxc) maxc = c->im[i].tcls[k] + 1;
        for (k = 0; k < c->im[i].n; ++k) if (c->im[i].cls[k] + 1 > maxc) maxc = c->im[i].cls[k] + 1;
    }
    res.images = c->m; res.labels = (int)nt;
    if (!nt) return res;
    v7t_det *d = (v7t_det *)xcalloc(nd ? nd : 1, sizeof(v7t_det));
    int *nlab = (int *)xcalloc(maxc, sizeof(int));
    q = 0;
    for (i = 0; i < c->m; ++i) {
        for (k = 0; k < c->im[i].n; ++k) { d[q].conf = c->im[i].conf[k]; d[q].cls = c->im[i].cls[k]; d[q].correct = c->im[i].correct[k]; d[q].ord = (int)q; ++q; }
        for (k = 0; k < c->im[i].nl; ++k) nlab[c->im[i].tcls[k]]++;
    }
    qsort(d, nd, sizeof(v7t_det), v7t_det_cmp);
    int nc = 0;
    for (k = 0; k < maxc; ++k) if (nlab[k]) ++nc;   /* unique target classes */
    const int NPX = 1000;
    double *pcurve = (double *)xcalloc((size_t)nc * NPX, sizeof(double)), *rcurve = (double *)xcalloc((size_t)nc * NPX, sizeof(double));
    double *ap = (double *)xcalloc((size_t)nc * NIOU, sizeof(double));
    int *cnt = (int *)xcalloc(maxc, sizeof(int));
    for (q = 0; q < nd; ++q) cnt[d[q].cls]++;
    size_t mx = 0;
    for (k = 0; k < maxc; ++k) if ((size_t)cnt[k] > mx) mx = cnt[k];
    double *negconf = (double *)xcalloc(mx + 1, sizeof(double)), *rec = (double *)xcalloc((mx + 1) * NIOU, sizeof(double));
    double *prec = (double *)xcalloc((mx + 1) * NIOU, sizeof(double)), *col_r = (double *)xcalloc(mx + 1, sizeof(double));
    double *col_p = (double *)xcalloc(mx + 1, sizeof(double)), *mrec = (double *)xcalloc(mx + 3, sizeof(double));
    double *mpre = (double *)xcalloc(mx + 3, sizeof(double));
    int ci = 0, cl;
    for (cl = 0; cl < maxc; ++cl) {
        if (!nlab[cl]) continue;
        const int n_l = nlab[cl];
        int n_p = 0, j;
        double tpc[NIOU] = { 0 }, fpc[NIOU] = { 0 };
        for (q = 0; q < nd; ++q) if (d[q].cls == cl) {
            negconf[n_p] = -(double)d[q].conf;
            for (j = 0; j < NIOU; ++j) {
                if (d[q].correct >> j & 1) tpc[j] += 1; else fpc[j] += 1;
                rec[(size_t)n_p * NIOU + j] = tpc[j] / (n_l + 1e-16);
                prec[(size_t)n_p * NIOU + j] = tpc[j] / (tpc[j] + fpc[j]);
            }
            ++n_p;
        }
        if (n_p) {
            for (q = 0; q < (size_t)n_p; ++q) { col_r[q] = rec[q * NIOU]; col_p[q] = prec[q * NIOU]; }
            for (k = 0; k < NPX; ++k) {
                const double x = -(double)k / (NPX - 1);
                rcurve[(size_t)ci * NPX + k] = v7t_interp(x, negconf, col_r, n_p, 0, col_r[n_p - 1]);
                pcurve[(size_t)ci * NPX + k] = v7t_interp(x, negconf, col_p, n_p, 1, col_p[n_p - 1]);
            }
            for (j = 0; j < NIOU; ++j) {
                for (q = 0; q < (size_t)n_p; ++q) { col_r[q] = rec[q * NIOU + j]; col_p[q] = prec[q * NIOU + j]; }
                ap[(size_t)ci * NIOU + j] = v7t_compute_ap(col_r, col_p, n_p, mrec, mpre, c->v9);
            }
        }
        ++ci;
    }
    int bi = 0;
    double bf = -1;
    double *f1m = (double *)xcalloc(NPX, sizeof(double));
    for (k = 0; k < NPX; ++k) {   /* f1.mean(0) */
        double f = 0;
        for (ci = 0; ci < nc; ++ci) {
            const double p = pcurve[(size_t)ci * NPX + k], r = rcurve[(size_t)ci * NPX + k];
            f += 2 * p * r / (p + r + 1e-16);
        }
        f1m[k] = f / nc;
    }
    if (c->v9) {   /* smooth(y, 0.1): box filter of nf = 101 with edge padding, mode 'valid' */
        const int nf = (int)lround(NPX * 0.1 * 2) / 2 + 1, h = nf / 2;
        double *sm = (double *)xcalloc(NPX, sizeof(double));
        for (k = 0; k < NPX; ++k) {
            double a = 0;
            int t;
            for (t = k - h; t <= k + h; ++t) a += f1m[t < 0 ? 0 : (t >= NPX ? NPX - 1 : t)];
            sm[k] = a / nf;
        }
        memcpy(f1m, sm, NPX * sizeof(double));
        free(sm);
    }
    for (k = 0; k < NPX; ++k) if (f1m[k] > bf) { bf = f1m[k]; bi = k; }   /* argmax (first maximum) */
    free(f1m);
    for (ci = 0; ci < nc; ++ci) {
        double a = 0;
        int j;
        res.p += pcurve[(size_t)ci * NPX + bi]; res.r += rcurve[(size_t)ci * NPX + bi];
        res.map50 += ap[(size_t)ci * NIOU];
        for (j = 0; j < NIOU; ++j) a += ap[(size_t)ci * NIOU + j];
        res.map += a / NIOU;
    }
    res.p /= nc; res.r /= nc; res.map50 /= nc; res.map /= nc;
    res.fitness = 0.1 * res.map50 + 0.9 * res.map;
    free(d); free(nlab); free(pcurve); free(rcurve); free(ap); free(cnt); free(negconf); free(rec); free(prec);
    free(col_r); free(col_p); free(mrec); free(mpre);
    return res;
}
