/* YOLOv9 loss (official utils/loss_tal.py / loss_tal_dual.py ComputeLoss + utils/tal/assigner.py) over all
 * [yolo_af] loss=tal layers. Each set (main; aux=1 = PGI auxiliary set of DualDDetect) is assigned on its own:
 *
 * TaskAlignedAssigner (topk 10, alpha 0.5, beta 6, per image):
 *   candidates  anchor centre strictly inside the GT box (min(cx - x1, cy - y1, x2 - cx, y2 - cy) > 1e-9)
 *   metric      score(gt class)^alpha * clamp(CIoU(gt, pred box), 0)^beta   (pred box / anchor in pixels)
 *   topk        torch.topk(metric * in_gt, 10) per GT: ties (including the zero metrics outside the GT) by the lowest
 *               anchor index, as CUDA topk; the selected anchors that are inside the GT become positives
 *   conflicts   an anchor positive for several GTs goes to argmax_g clamp(CIoU(g, pred), 0) over all GTs
 *   targets     one-hot(class) * align * max_pos_overlap(g) / (max_pos_align(g) + 1e-9)
 * Loss (per set, tss = max(sum of target scores over the batch, 1)):
 *   cls  sum BCE(logits, targets) / tss
 *   box  sum_fg (1 - CIoU(pred, target)) * w / tss          (grid units, w = target score of the anchor)
 *   dfl  sum_fg mean_sides [CE(l) (l+1-t) + CE(l+1) (t-l)] * w / tss,  t = clamp(dist, 0, reg_max - 1.01)
 *   total = bs * (7.5 box + 0.5 cls + 1.5 dfl), the aux set weighted 0.25 (box, cls and dfl).
 * Deltas: l->delta = -dLoss/dlogit (darknet convention), backward multiplies by the loss scale. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "yolo_af_layer.h"
#include "utils.h"

#define TAL_EPS 1e-9f
#define IOU_EPS 1e-7f

/* utils/metrics.py bbox_iou(xywh=False, CIoU=True), float32 as the official forward */
static float ciou_f(const float *b1, const float *b2)
{
    const float w1 = b1[2] - b1[0], h1 = b1[3] - b1[1] + IOU_EPS, w2 = b2[2] - b2[0], h2 = b2[3] - b2[1] + IOU_EPS;
    float iw = fminf(b1[2], b2[2]) - fmaxf(b1[0], b2[0]), ih = fminf(b1[3], b2[3]) - fmaxf(b1[1], b2[1]);
    iw = iw > 0 ? iw : 0; ih = ih > 0 ? ih : 0;
    const float inter = iw * ih, uni = w1 * h1 + w2 * h2 - inter + IOU_EPS, iou = inter / uni;
    const float cw = fmaxf(b1[2], b2[2]) - fminf(b1[0], b2[0]), ch = fmaxf(b1[3], b2[3]) - fminf(b1[1], b2[1]);
    const float c2 = cw * cw + ch * ch + IOU_EPS;
    const float dx = b2[0] + b2[2] - b1[0] - b1[2], dy = b2[1] + b2[3] - b1[1] - b1[3], rho2 = (dx * dx + dy * dy) / 4;
    const float da = atanf(w2 / h2) - atanf(w1 / h1), v = (float)(4 / (M_PI * M_PI)) * da * da;
    const float alpha = v / (v - iou + (1 + IOU_EPS));
    return iou - (rho2 / c2 + v * alpha);
}

/* CIoU(p, t) and d CIoU / d p (p = predicted xyxy, t = target xyxy; alpha without gradient, as torch.no_grad) */
static double ciou_grad_xyxy(const double *p, const double *t, double g[4])
{
    const double e = IOU_EPS;
    const double w1 = p[2] - p[0], h1 = p[3] - p[1] + e, w2 = t[2] - t[0], h2 = t[3] - t[1] + e;
    const double iw0 = fmin(p[2], t[2]) - fmax(p[0], t[0]), ih0 = fmin(p[3], t[3]) - fmax(p[1], t[1]);
    const double iw = iw0 > 0 ? iw0 : 0, ih = ih0 > 0 ? ih0 : 0;
    const double inter = iw * ih, uni = w1 * h1 + w2 * h2 - inter + e, iou = inter / uni;
    const double cw = fmax(p[2], t[2]) - fmin(p[0], t[0]), ch = fmax(p[3], t[3]) - fmin(p[1], t[1]);
    const double c2 = cw * cw + ch * ch + e;
    const double dx = t[0] + t[2] - p[0] - p[2], dy = t[1] + t[3] - p[1] - p[3], rho2 = (dx * dx + dy * dy) / 4;
    const double da = atan(w2 / h2) - atan(w1 / h1), K = 4 / (M_PI * M_PI), v = K * da * da;
    const double alpha = v / (v - iou + (1 + e));
    /* partials of iw, ih, w1, h1, cw, ch w.r.t. (x1, y1, x2, y2) of p */
    const double diw[4] = { iw0 > 0 && p[0] > t[0] ? -1 : 0, 0, iw0 > 0 && p[2] < t[2] ? 1 : 0, 0 };
    const double dih[4] = { 0, ih0 > 0 && p[1] > t[1] ? -1 : 0, 0, ih0 > 0 && p[3] < t[3] ? 1 : 0 };
    const double dw1[4] = { -1, 0, 1, 0 }, dh1[4] = { 0, -1, 0, 1 };
    const double dcw[4] = { p[0] < t[0] ? -1 : 0, 0, p[2] > t[2] ? 1 : 0, 0 };
    const double dch[4] = { 0, p[1] < t[1] ? -1 : 0, 0, p[3] > t[3] ? 1 : 0 };
    const double drho[4] = { -dx / 2, -dy / 2, -dx / 2, -dy / 2 };
    const double r = w1 * w1 + h1 * h1, datan_w = h1 / r, datan_h = -w1 / r;   /* d atan(w1/h1) */
    int k;
    for (k = 0; k < 4; ++k) {
        const double dinter = diw[k] * ih + iw * dih[k];
        const double duni = dw1[k] * h1 + w1 * dh1[k] - dinter;
        const double diou = (dinter * uni - inter * duni) / (uni * uni);
        const double dc2 = 2 * cw * dcw[k] + 2 * ch * dch[k];
        const double drc = (drho[k] * c2 - rho2 * dc2) / (c2 * c2);
        const double dv = K * 2 * da * (-(datan_w * dw1[k] + datan_h * dh1[k]));
        g[k] = diou - drc - alpha * dv;
    }
    return iou - (rho2 / c2 + v * alpha);
}

typedef struct {
    layer *L[8];
    int nl, A, off[8], hw[8], lw[8];
    float stride[8];
    int nc, reg_max, aux;
} tal_set;

typedef struct { int a; float m; } tal_cand;
static int cand_cmp(const void *x, const void *y)   /* metric descending, ties by anchor index */
{
    const tal_cand *p = (const tal_cand *)x, *q = (const tal_cand *)y;
    if (p->m != q->m) return p->m > q->m ? -1 : 1;
    return p->a - q->a;
}

/* level / cell of a global anchor index */
static inline int anchor_level(const tal_set *S, int a) { int k = 0; while (k + 1 < S->nl && a >= S->off[k + 1]) ++k; return k; }

/* predicted class score (sigmoid) of anchor a, image b */
static inline float tal_score(const tal_set *S, int b, int a, int c)
{
    const int k = anchor_level(S, a), i = a - S->off[k];
    const float z = S->L[k]->output[(size_t)b * S->L[k]->outputs + (size_t)(4 * S->reg_max + c) * S->hw[k] + i];
    return 1.f / (1.f + expf(-z));
}

typedef struct {
    int nfg;            /* number of positive anchors */
    int *fg_a, *fg_g;   /* anchor, GT */
    float *fg_w;        /* target score (normalised align metric) */
    double tss;         /* sum of target scores */
} tal_img;

/* assignment of one image: S set, b image, gt[n][5] = (x1 y1 x2 y2 px, class), outputs per level */
static void tal_assign(const tal_set *S, int b, const float *gt, int ngt, int topk, float alpha, float beta, tal_img *R,
                       float *pbox /* A x 4 px */)
{
    int a, g, k, i;
    memset(R, 0, sizeof(*R));
    if (ngt == 0) return;
    /* decoded predicted boxes (pixels) */
    for (k = 0; k < S->nl; ++k) {
        const float *o = S->L[k]->output + (size_t)b * S->L[k]->outputs;
        for (i = 0; i < S->hw[k]; ++i) yolo_af_decode(o, S->hw[k], i, S->reg_max, S->stride[k], S->lw[k], pbox + 4 * (S->off[k] + i), NULL);
    }
    int *cnt = (int *)xcalloc(S->A, sizeof(int)), *who = (int *)xcalloc(S->A, sizeof(int));
    char *pos = (char *)xcalloc((size_t)ngt * S->A, 1);   /* mask_pos */
    tal_cand *cand = (tal_cand *)xcalloc(S->A, sizeof(tal_cand));
    for (g = 0; g < ngt; ++g) {
        const float *G = gt + 5 * g;
        const int c = (int)G[4];
        int nc_ = 0;
        for (k = 0; k < S->nl; ++k) {   /* anchors strictly inside the GT */
            const float s = S->stride[k];
            int x0 = (int)floorf(G[0] / s - 0.5f) - 1, x1 = (int)ceilf(G[2] / s - 0.5f) + 1;
            int y0 = (int)floorf(G[1] / s - 0.5f) - 1, y1 = (int)ceilf(G[3] / s - 0.5f) + 1;
            if (x0 < 0) x0 = 0;
            if (y0 < 0) y0 = 0;
            if (x1 > S->lw[k] - 1) x1 = S->lw[k] - 1;
            const int lh = S->hw[k] / S->lw[k];
            if (y1 > lh - 1) y1 = lh - 1;
            int x, y;
            for (y = y0; y <= y1; ++y) for (x = x0; x <= x1; ++x) {
                const float cx = ((float)x + 0.5f) * s, cy = ((float)y + 0.5f) * s;
                float d = cx - G[0];
                d = fminf(d, cy - G[1]); d = fminf(d, G[2] - cx); d = fminf(d, G[3] - cy);
                if (!(d > TAL_EPS)) continue;
                const int aa = S->off[k] + y * S->lw[k] + x;
                float ov = ciou_f(G, pbox + 4 * aa);
                ov = ov > 0 ? ov : 0;
                cand[nc_].a = aa;
                cand[nc_].m = powf(tal_score(S, b, aa, c), alpha) * powf(ov, beta);
                ++nc_;
            }
        }
        /* torch.topk(metric * in_gt, topk) - the zero metrics: lowest anchor indices first */
        qsort(cand, nc_, sizeof(tal_cand), cand_cmp);
        int npos = 0;
        for (i = 0; i < nc_ && npos < topk; ++i) if (cand[i].m > 0) { pos[(size_t)g * S->A + cand[i].a] = 1; ++npos; }
        if (npos < topk) {   /* every positive metric is taken: the rest are zero metrics in anchor order */
            char *zero_in = (char *)xcalloc(S->A, 1);
            for (i = 0; i < nc_; ++i) if (!(cand[i].m > 0)) zero_in[cand[i].a] = 1;
            for (a = 0; a < S->A && npos < topk; ++a) {
                if (pos[(size_t)g * S->A + a]) continue;
                if (zero_in[a]) pos[(size_t)g * S->A + a] = 1;   /* a zero-metric anchor inside the GT is kept */
                ++npos;                                          /* outside the GT: masked by in_gt, slot used */
            }
            free(zero_in);
        }
        for (a = 0; a < S->A; ++a) if (pos[(size_t)g * S->A + a]) { cnt[a]++; who[a] = g; }
    }
    /* select_highest_overlaps: several GTs -> argmax_g clamp(CIoU(g, pred), 0) over all GTs (first maximum) */
    for (a = 0; a < S->A; ++a) {
        if (cnt[a] <= 1) continue;
        float best = -1; int bg = 0;
        for (g = 0; g < ngt; ++g) {
            float ov = ciou_f(gt + 5 * g, pbox + 4 * a);
            ov = ov > 0 ? ov : 0;
            if (ov > best) { best = ov; bg = g; }
        }
        for (g = 0; g < ngt; ++g) pos[(size_t)g * S->A + a] = (g == bg);
        who[a] = bg; cnt[a] = 1;
    }
    /* positives, align metric and overlap of the final assignment, normalisation per GT */
    int nfg = 0;
    for (a = 0; a < S->A; ++a) if (cnt[a]) ++nfg;
    R->nfg = nfg;
    R->fg_a = (int *)xcalloc(nfg ? nfg : 1, sizeof(int));
    R->fg_g = (int *)xcalloc(nfg ? nfg : 1, sizeof(int));
    R->fg_w = (float *)xcalloc(nfg ? nfg : 1, sizeof(float));
    float *al = (float *)xcalloc(nfg ? nfg : 1, sizeof(float)), *ovs = (float *)xcalloc(nfg ? nfg : 1, sizeof(float));
    float *pal = (float *)xcalloc(ngt, sizeof(float)), *pov = (float *)xcalloc(ngt, sizeof(float));
    int q = 0;
    for (a = 0; a < S->A; ++a) {
        if (!cnt[a]) continue;
        g = who[a];
        float ov = ciou_f(gt + 5 * g, pbox + 4 * a);
        ov = ov > 0 ? ov : 0;
        const float m = powf(tal_score(S, b, a, (int)gt[5 * g + 4]), alpha) * powf(ov, beta);
        R->fg_a[q] = a; R->fg_g[q] = g; al[q] = m; ovs[q] = ov;
        if (m > pal[g]) pal[g] = m;
        if (ov > pov[g]) pov[g] = ov;
        ++q;
    }
    double tss = 0;
    for (q = 0; q < nfg; ++q) {
        g = R->fg_g[q];
        R->fg_w[q] = al[q] * pov[g] / (pal[g] + TAL_EPS);
        tss += R->fg_w[q];
    }
    R->tss = tss;
    free(al); free(ovs); free(pal); free(pov); free(cnt); free(who); free(pos); free(cand);
}

/* loss and deltas of one set; returns (box, cls, dfl) before gains, accumulated with weight gw */
static void tal_set_loss(tal_set *S, const float *tt, const int *ngt, int max_boxes, int bs, int netw, int neth, double gw,
                         const layer *L0, double out[3], int *nfg_total)
{
    int b;
    (void)neth;
    tal_img *R = (tal_img *)xcalloc(bs, sizeof(tal_img));
    #pragma omp parallel for schedule(dynamic, 1)
    for (b = 0; b < bs; ++b) {
        float *pbox = (float *)xcalloc((size_t)S->A * 4, sizeof(float));
        tal_assign(S, b, tt + (size_t)b * max_boxes * 5, ngt[b], L0->tal_topk, L0->tal_alpha, L0->tal_beta, &R[b], pbox);
        free(pbox);
    }
    double tss = 0;
    int nfg = 0;
    for (b = 0; b < bs; ++b) { tss += R[b].tss; nfg += R[b].nfg; }
    if (tss < 1) tss = 1;   /* max(target_scores.sum(), 1) */
    *nfg_total = nfg;
    const int cls0 = 4 * S->reg_max, RM = S->reg_max;
    const double kc = bs * gw * L0->tal_cls / tss, kb = bs * gw * L0->tal_box / tss, kd = bs * gw * L0->tal_dfl / tss;
    double lcls = 0, lbox = 0, ldfl = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:lcls, lbox, ldfl)
    for (b = 0; b < bs; ++b) {
        /* target scores of this image's positives, per anchor */
        float *tsc = (float *)xcalloc(S->A, sizeof(float));
        int *tcl = (int *)xcalloc(S->A, sizeof(int)), q;
        for (q = 0; q < R[b].nfg; ++q) { tsc[R[b].fg_a[q]] = R[b].fg_w[q]; tcl[R[b].fg_a[q]] = (int)tt[(size_t)b * max_boxes * 5 + 5 * R[b].fg_g[q] + 4] + 1; }
        int kk;
        for (kk = 0; kk < S->nl; ++kk) {   /* dense BCE over all anchors and classes */
            layer *l = S->L[kk];
            const int hw = S->hw[kk];
            const float *o = l->output + (size_t)b * l->outputs;
            float *dl = l->delta + (size_t)b * l->outputs;
            int i, c;
            for (c = 0; c < S->nc; ++c) for (i = 0; i < hw; ++i) {
                const int a = S->off[kk] + i;
                const float t = (tcl[a] == c + 1) ? tsc[a] : 0.f;
                const float z = o[(size_t)(cls0 + c) * hw + i];
                lcls += (z > 0 ? z : 0) - z * t + log1p(exp(-fabs((double)z)));
                const double sg = 1.0 / (1.0 + exp(-(double)z));
                dl[(size_t)(cls0 + c) * hw + i] = (float)(-kc * (sg - t));
            }
        }
        for (q = 0; q < R[b].nfg; ++q) {   /* CIoU and DFL of the positives */
            const int a = R[b].fg_a[q], g = R[b].fg_g[q];
            const float w = R[b].fg_w[q];
            kk = anchor_level(S, a);
            layer *l = S->L[kk];
            const int hw = S->hw[kk], i = a - S->off[kk];
            const float s = S->stride[kk];
            const float *o = l->output + (size_t)b * l->outputs;
            float *dl = l->delta + (size_t)b * l->outputs;
            const float *G = tt + (size_t)b * max_boxes * 5 + 5 * g;
            double prob[4][32], d[4];
            int side, j;
            for (side = 0; side < 4; ++side) {
                double m = -1e30, sum = 0, ev = 0;
                for (j = 0; j < RM; ++j) { const double z = o[(size_t)(side * RM + j) * hw + i]; if (z > m) m = z; }
                for (j = 0; j < RM; ++j) { prob[side][j] = exp(o[(size_t)(side * RM + j) * hw + i] - m); sum += prob[side][j]; }
                for (j = 0; j < RM; ++j) { prob[side][j] /= sum; ev += prob[side][j] * j; }
                d[side] = ev;
            }
            const double ax = (i % S->lw[kk]) + 0.5, ay = (i / S->lw[kk]) + 0.5;
            const double pb[4] = { ax - d[0], ay - d[1], ax + d[2], ay + d[3] };       /* grid units */
            const double tb[4] = { G[0] / s, G[1] / s, G[2] / s, G[3] / s };
            double gc[4];
            const double ci = ciou_grad_xyxy(pb, tb, gc);
            lbox += (1 - ci) * w;
            /* dLoss/d(x1, y1, x2, y2) = -kb w dCIoU; x1 = ax - l, y1 = ay - t, x2 = ax + r, y2 = ay + b */
            const double gdist[4] = { kb * w * gc[0], kb * w * gc[1], -kb * w * gc[2], -kb * w * gc[3] };
            const double tl[4] = { ax - tb[0], ay - tb[1], tb[2] - ax, tb[3] - ay };   /* bbox2dist */
            for (side = 0; side < 4; ++side) {
                double t = tl[side];
                const double hi = (RM - 1) - 0.01;
                if (t < 0) t = 0;
                if (t > hi) t = hi;
                const int lo = (int)t;
                const double wl = (lo + 1) - t, wr = 1 - wl;
                ldfl += (-log(prob[side][lo]) * wl - log(prob[side][lo + 1]) * wr) / 4 * w;
                for (j = 0; j < RM; ++j) {
                    const double p = prob[side][j];
                    const double gbox = gdist[side] * p * (j - d[side]);                    /* d d / d z_j = p_j (j - d) */
                    const double gdfl = kd * w / 4 * (p - (j == lo ? wl : 0) - (j == lo + 1 ? wr : 0));
                    dl[(size_t)(side * RM + j) * hw + i] = (float)(-(gbox + gdfl));
                }
            }
        }
        free(tsc); free(tcl);
    }
    out[0] += gw * lbox / tss; out[1] += gw * lcls / tss; out[2] += gw * ldfl / tss;
    for (b = 0; b < bs; ++b) { free(R[b].fg_a); free(R[b].fg_g); free(R[b].fg_w); }
    free(R);
}

void forward_yolo_tal_network(network net, int last_index, const float *truth, int gpu)
{
    tal_set M = { { 0 } }, X = { { 0 } };
    int i, b;
    (void)gpu;
    for (i = 0; i <= last_index; ++i) {
        layer *l = &net.layers[i];
        if (l->type != YOLO_AF || !l->tal) continue;
        tal_set *S = l->yolo_aux ? &X : &M;
        if (S->nl >= 8) error("[yolo_af]: at most 8 levels per set", DARKNET_LOC);
        S->L[S->nl] = l; S->off[S->nl] = S->A; S->hw[S->nl] = l->w * l->h; S->lw[S->nl] = l->w;
        S->stride[S->nl] = (float)net.w / l->w;
        S->A += l->w * l->h; S->nc = l->classes; S->reg_max = l->reg_max; S->aux = l->yolo_aux;
        S->nl++;
        *(l->cost) = 0;
    }
    if (!M.nl) return;
    if (X.nl && X.nl != M.nl) error("[yolo_af] loss=tal: the aux set must have as many levels as the main set", DARKNET_LOC);
    const layer *L0 = M.L[0];
    const int bs = L0->batch, ts = L0->truth_size > 0 ? L0->truth_size : 5, truths = L0->truths;
    /* GT per image: x1 y1 x2 y2 (network pixels), class */
    float *tt = (float *)xcalloc((size_t)bs * L0->max_boxes * 5 + 1, sizeof(float));
    int *ngt = (int *)xcalloc(bs, sizeof(int));
    for (b = 0; b < bs; ++b) {
        float *g = tt + (size_t)b * L0->max_boxes * 5;
        for (i = 0; i < L0->max_boxes && (i + 1) * ts <= truths; ++i) {
            const float *T = truth + (size_t)b * truths + (size_t)i * ts;
            if (!T[0]) break;
            if (T[2] <= 0 || T[3] <= 0 || T[4] < 0 || T[4] >= L0->classes) continue;
            float *o = g + 5 * ngt[b];
            o[0] = (T[0] - T[2] / 2) * net.w; o[1] = (T[1] - T[3] / 2) * net.h;
            o[2] = (T[0] + T[2] / 2) * net.w; o[3] = (T[1] + T[3] / 2) * net.h;
            o[4] = T[4];
            ngt[b]++;
        }
    }
    double comp[3] = { 0, 0, 0 };   /* box, cls, dfl (aux weighted) */
    int nfg_m = 0, nfg_x = 0;
    if (X.nl) tal_set_loss(&X, tt, ngt, L0->max_boxes, bs, net.w, net.h, L0->tal_aux_weight, L0, comp, &nfg_x);
    tal_set_loss(&M, tt, ngt, L0->max_boxes, bs, net.w, net.h, 1.0, L0, comp, &nfg_m);
    const double lb = L0->tal_box * comp[0], lc = L0->tal_cls * comp[1], ld = L0->tal_dfl * comp[2];
    const double loss = bs * (lb + lc + ld);
    for (i = 0; i <= last_index; ++i) if (net.layers[i].type == YOLO_AF && net.layers[i].tal) *(net.layers[i].cost) = (float)loss;
    if (X.nl) fprintf(stderr, "TAL+aux: box %.5f cls %.5f dfl %.5f loss %.4f (fg main %d, aux %d)\n", lb, lc, ld, loss, nfg_m, nfg_x);
    else fprintf(stderr, "TAL: box %.5f cls %.5f dfl %.5f loss %.4f (fg %d)\n", lb, lc, ld, loss, nfg_m);
    free(tt); free(ngt);
}
