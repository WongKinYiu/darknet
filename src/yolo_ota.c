/* YOLOv7 OTA / AuxOTA loss for [yolo] loss=ota layers.
 *
 * Exact port of the official github.com/WongKinYiu/yolov7 (a207844) utils/loss.py:
 *   ComputeLossOTA     (train.py,     IDetect heads):   find_3_positive (g=0.5) + SimOTA, top-k 10
 *   ComputeLossAuxOTA  (train_aux.py, IAuxDetect heads): lead: find_3_positive, aux: find_5_positive (g=1.0),
 *                      both assigned from the LEAD predictions with top-k 20; aux losses weighted 0.25.
 * Loss = bs * (box * sum_i lbox_i + obj * sum_i balance_i * lobj_i + cls * sum_i lcls_i)
 *   lbox_i = mean(1 - CIoU) over the matched predictions of level i, lobj_i = BCE-with-logits mean over all cells
 *   (target = clamp(CIoU, 0) at matched cells, gr = 1), lcls_i = BCE-with-logits mean over matched x classes.
 * The layer input is the raw head output (logits); forward stores sigmoid(x) (x,y then *2-0.5 via scale_x_y=2),
 * so l.output is the official `sigmoid()` and l.delta = -dLoss/dlogit (exact; backward adds it unchanged).
 * All levels are evaluated together by the LAST loss=ota layer of the network (assignment is joint over levels).
 *
 * Data flow (identical math on CPU and GPU):
 *   1. CPU: candidate cells from the ground truth only (find_3/5_positive)
 *   2. gather the (5 + classes) outputs of every candidate cell into a compact buffer (GPU: one kernel + small copy)
 *   3. CPU: SimOTA assignment, box (CIoU) and class losses / gradients of the matched cells -> sparse deltas
 *   4. dense objectness: delta = k * (0 - sigmoid) and BCE sum over all cells (GPU kernel), then the sparse
 *      corrections (objectness target = CIoU of matched cells, box / class deltas) are added; duplicates are merged on
 *      the CPU first, so the scatter is deterministic.
 *   On the GPU nothing dense is copied between host and device.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "darknet.h"
#include "yolo_ota.h"
#include "utils.h"
#include "blas.h"
#ifdef GPU
#include "dark_cuda.h"
void ota_gather_gpu(int rows, int no, const unsigned long long *src_dev, const long long *off_dev, const int *stride_dev, float *out_dev);
double ota_dense_obj_gpu(const float *out, float *delta, int batch, int na, int no, int hw, float k);
void ota_scatter_gpu(float *delta, const long long *idx_dev, const float *val_dev, int n);
#endif

typedef struct {
    int lev, a, gi, gj;       /* level slot, anchor in level, grid cell (clamped) */
    float aw, ah;             /* anchor in grid units */
} ota_cand;

typedef struct {
    int b, lev, a, gi, gj, gt, row;     /* row: gathered prediction used for the loss */
    float aw, ah;
} ota_match;

typedef struct {
    ota_match *m;
    int n, cap;
} ota_mlist;

#ifdef GPU
/* grow-only device scratch buffers per GPU instead of cudaMalloc / cudaFree every iteration (per
   device, not per thread: DDP starts new rank threads every iteration; one rank thread per device at a time) */
#define OTA_DEV 64
static void *ota_buf[OTA_DEV][8];
static size_t ota_cap[OTA_DEV][8];
static void *ota_dev_buf(int slot, size_t bytes)
{
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    if (dev < 0 || dev >= OTA_DEV) error("OTA: device index out of range", DARKNET_LOC);
    if (bytes > ota_cap[dev][slot]) {
        if (ota_buf[dev][slot]) CHECK_CUDA(cudaFree(ota_buf[dev][slot]));
        ota_cap[dev][slot] = bytes + bytes / 2 + 4096;
        CHECK_CUDA(cudaMalloc(&ota_buf[dev][slot], ota_cap[dev][slot]));
    }
    return ota_buf[dev][slot];
}
#endif

static void mlist_add(ota_mlist *L, ota_match x)
{
    if (L->n == L->cap) {
        L->cap = L->cap ? 2 * L->cap : 64;
        L->m = (ota_match *)xrealloc(L->m, (size_t)L->cap * sizeof(ota_match));
    }
    L->m[L->n++] = x;
}

static inline size_t oidx(const layer *l, int b, int a, int k, int gj, int gi)
{
    return (size_t)b * l->outputs + ((size_t)a * (5 + l->classes) + k) * l->w * l->h + (size_t)gj * l->w + gi;
}

/* official find_3_positive / find_5_positive for one image: candidate order = level, offset, anchor, target */
static int find_positive(layer **lev, int nl, const float *gt, int ngt, float g, float anchor_t, int netw, int neth, ota_cand **out)
{
    int cap = 64, n = 0, i, o, a, t;
    ota_cand *c = (ota_cand *)xcalloc(cap, sizeof(ota_cand));
    static const float OFF[5][2] = { {0, 0}, {1, 0}, {0, 1}, {-1, 0}, {0, -1} };
    for (i = 0; i < nl; ++i) {
        const layer *l = lev[i];
        const float nx = (float)l->w, ny = (float)l->h;
        const float sx = (float)netw / l->w, sy = (float)neth / l->h;
        for (o = 0; o < 5; ++o) for (a = 0; a < l->n; ++a) {
            const float aw = l->biases[2 * l->mask[a]] / sx, ah = l->biases[2 * l->mask[a] + 1] / sy;
            for (t = 0; t < ngt; ++t) {
                const float *T = gt + 5 * t;
                const float gx = T[0] * nx, gy = T[1] * ny, gw = T[2] * nx, gh = T[3] * ny;
                float rw = gw / aw, rh = gh / ah;
                rw = fmaxf(rw, 1.f / rw); rh = fmaxf(rh, 1.f / rh);
                if (!(fmaxf(rw, rh) < anchor_t)) continue;
                const float gxi = nx - gx, gyi = ny - gy;
                int ok;
                switch (o) {
                case 0: ok = 1; break;
                case 1: ok = fmodf(gx, 1.f) < g && gx > 1.f; break;
                case 2: ok = fmodf(gy, 1.f) < g && gy > 1.f; break;
                case 3: ok = fmodf(gxi, 1.f) < g && gxi > 1.f; break;
                default: ok = fmodf(gyi, 1.f) < g && gyi > 1.f; break;
                }
                if (!ok) continue;
                int gi = (int)(gx - OFF[o][0] * g), gj = (int)(gy - OFF[o][1] * g);   /* .long() truncates */
                if (gi < 0) gi = 0;
                if (gi > l->w - 1) gi = l->w - 1;
                if (gj < 0) gj = 0;
                if (gj > l->h - 1) gj = l->h - 1;
                if (n == cap) { cap *= 2; c = (ota_cand *)xrealloc(c, (size_t)cap * sizeof(ota_cand)); }
                c[n].lev = i; c[n].a = a; c[n].gi = gi; c[n].gj = gj; c[n].aw = aw; c[n].ah = ah;
                ++n;
            }
        }
    }
    *out = c;
    return n;
}


typedef struct { float v; int i; } fv_pair;
static int cmp_fv_asc(const void *x, const void *y)
{
    const fv_pair *a = (const fv_pair *)x, *b = (const fv_pair *)y;
    if (a->v != b->v) return a->v < b->v ? -1 : 1;
    return a->i - b->i;
}

/* SimOTA for one image (official build_targets body). Candidate j's outputs are G[(row0 + j) * no + k] (lead
   predictions); a match records row (row0 + j) or, for the aux heads, (row_loss0 + j). */
static void simota_image(layer **lev, const ota_cand *c, int nc_, const float *G, int no, int row0, int row_loss0,
                         int b, const float *gt, int ngt, int topk, int netw, int neth, ota_mlist *M)
{
    if (nc_ == 0) return;
    const int classes = lev[0]->classes;
    int t, j, k;
    float *iou = (float *)xcalloc((size_t)ngt * nc_, sizeof(float));
    float *cost = (float *)xcalloc((size_t)ngt * nc_, sizeof(float));
    double *negsum = (double *)xcalloc(nc_, sizeof(double));
    float *px1 = (float *)xcalloc(4 * (size_t)nc_, sizeof(float));
    for (j = 0; j < nc_; ++j) {          /* predicted boxes (pixels, xyxy) and the class cost base */
        const layer *l = lev[c[j].lev];
        const float *P = G + (size_t)(row0 + j) * no;
        const float sx = (float)netw / l->w, sy = (float)neth / l->h;
        const float sw = P[2] * 2.f, sh = P[3] * 2.f;
        const float x = (P[0] + c[j].gi) * sx, y = (P[1] + c[j].gj) * sy;
        const float w = sw * sw * c[j].aw * sx, h = sh * sh * c[j].ah * sy;
        px1[4 * j + 0] = x - w / 2; px1[4 * j + 1] = y - h / 2; px1[4 * j + 2] = x + w / 2; px1[4 * j + 3] = y + h / 2;
        double s = 0;
        for (k = 0; k < classes; ++k) s += -log1p(-sqrt((double)P[5 + k] * P[4]));
        negsum[j] = s;
    }
    for (t = 0; t < ngt; ++t) {
        const float *T = gt + 5 * t;
        /* official: txywh = target * imgs.shape[1] (image height) for x, y, w and h */
        const float tx = T[0] * neth, ty = T[1] * neth, tw = T[2] * neth, th = T[3] * neth;
        const float a1 = tx - tw / 2, b1 = ty - th / 2, a2 = tx + tw / 2, b2 = ty + th / 2;
        const int cls = (int)T[4];
        for (j = 0; j < nc_; ++j) {
            const float *p = px1 + 4 * j;
            const float iw = fmaxf(fminf(a2, p[2]) - fmaxf(a1, p[0]), 0.f);
            const float ih = fmaxf(fminf(b2, p[3]) - fmaxf(b1, p[1]), 0.f);
            const float inter = iw * ih;
            const float v = inter / ((a2 - a1) * (b2 - b1) + (p[2] - p[0]) * (p[3] - p[1]) - inter);
            iou[(size_t)t * nc_ + j] = v;
            const float *P = G + (size_t)(row0 + j) * no;
            const double yk = sqrt((double)P[5 + cls] * P[4]);
            const double clsc = negsum[j] + log1p(-yk) - log(yk);
            cost[(size_t)t * nc_ + j] = (float)(clsc + 3.0 * -log((double)v + 1e-8));
        }
    }
    unsigned char *match = (unsigned char *)xcalloc((size_t)ngt * nc_, 1);
    float *tmp = (float *)xcalloc(nc_, sizeof(float));
    fv_pair *fp = (fv_pair *)xcalloc(nc_, sizeof(fv_pair));
    const int kk = topk < nc_ ? topk : nc_;
    const int dbg = getenv("DARKNET_OTA_DEBUG") != NULL;
    /* the kk largest IoUs and the dk lowest costs by insertion into small sorted arrays instead of
       sorting all candidates twice per GT - the same values in the same order (descending IoU, cost then index: a total
       order), so the sums and the matched set are identical */
    for (t = 0; t < ngt; ++t) {          /* dynamic k = int(sum(top-k IoU)) >= 1; the k lowest costs */
        const float *iu = iou + (size_t)t * nc_;
        int nk = 0;
        for (j = 0; j < nc_; ++j) {
            const float v = iu[j];
            if (nk == kk && !(v > tmp[nk - 1])) continue;
            int q = nk < kk ? nk++ : kk - 1;
            while (q > 0 && tmp[q - 1] < v) { tmp[q] = tmp[q - 1]; --q; }
            tmp[q] = v;
        }
        float s = 0;
        for (k = 0; k < kk; ++k) s += tmp[k];
        int dk = (int)s;
        if (dk < 1) dk = 1;
        if (dk > nc_) dk = nc_;
        if (dbg) fprintf(stderr, "OTADBG k b=%d g=%.1f gt=%d sum=%.9g dk=%d ncand=%d\n", b, row_loss0 == row0 ? 0.5 : 1.0, t, s, dk, nc_);
        const float *ct = cost + (size_t)t * nc_;
        int nd = 0;
        for (j = 0; j < nc_; ++j) {
            const fv_pair x = { ct[j], j };
            if (nd == dk && cmp_fv_asc(&x, &fp[nd - 1]) >= 0) continue;
            int q = nd < dk ? nd++ : dk - 1;
            while (q > 0 && cmp_fv_asc(&x, &fp[q - 1]) < 0) { fp[q] = fp[q - 1]; --q; }
            fp[q] = x;
        }
        for (k = 0; k < dk; ++k) match[(size_t)t * nc_ + fp[k].i] = 1;
    }
    for (j = 0; j < nc_; ++j) {          /* several GTs -> lowest cost (first on ties, as torch.min) */
        int cnt = 0, best = -1;
        float bc = 0;
        for (t = 0; t < ngt; ++t) cnt += match[(size_t)t * nc_ + j];
        if (cnt == 0) continue;
        if (cnt > 1) {
            for (t = 0; t < ngt; ++t) {
                const float v = cost[(size_t)t * nc_ + j];
                if (best < 0 || v < bc) { best = t; bc = v; }
            }
        } else {
            for (t = 0; t < ngt; ++t) if (match[(size_t)t * nc_ + j]) best = t;
        }
        ota_match m;
        m.b = b; m.lev = c[j].lev; m.a = c[j].a; m.gi = c[j].gi; m.gj = c[j].gj; m.gt = best;
        m.aw = c[j].aw; m.ah = c[j].ah; m.row = row_loss0 + j;
        mlist_add(M, m);
        if (dbg) fprintf(stderr, "OTADBG m b=%d g=%.1f lev=%d a=%d gj=%d gi=%d gt=%d cost=%.9g\n", b, row_loss0 == row0 ? 0.5 : 1.0,
                         m.lev, m.a, m.gj, m.gi, best, cost[(size_t)best * nc_ + j]);
    }
    free(match); free(tmp); free(fp); free(iou); free(cost); free(negsum); free(px1);
}

/* official bbox_iou(x1y1x2y2=False, CIoU=True, eps=1e-7) and d CIoU / d(x, y, w, h) of box 1 (alpha is no-grad) */
static double ciou_grad(double x, double y, double w, double h, double X, double Y, double W, double H, double g[4])
{
    const double eps = 1e-7, PI = 3.14159265358979323846;
    const double x1 = x - w / 2, x2 = x + w / 2, y1 = y - h / 2, y2 = y + h / 2;
    const double X1 = X - W / 2, X2 = X + W / 2, Y1 = Y - H / 2, Y2 = Y + H / 2;
    const double iw_raw = fmin(x2, X2) - fmax(x1, X1), ih_raw = fmin(y2, Y2) - fmax(y1, Y1);
    const double iw = iw_raw > 0 ? iw_raw : 0, ih = ih_raw > 0 ? ih_raw : 0;
    const double inter = iw * ih;
    const double w1 = x2 - x1, h1 = y2 - y1 + eps, w2 = X2 - X1, h2 = Y2 - Y1 + eps;
    const double uni = w1 * h1 + w2 * h2 - inter + eps;
    const double iou = inter / uni;
    const double cw = fmax(x2, X2) - fmin(x1, X1), ch = fmax(y2, Y2) - fmin(y1, Y1);
    const double c2 = cw * cw + ch * ch + eps;
    const double sx = X1 + X2 - x1 - x2, sy = Y1 + Y2 - y1 - y2;
    const double rho2 = (sx * sx + sy * sy) / 4;
    const double K = 4 / (PI * PI);
    const double dat = atan(w2 / h2) - atan(w1 / h1);
    const double v = K * dat * dat;
    const double alpha = v / (v - iou + (1 + eps));
    const double ciou = iou - (rho2 / c2 + v * alpha);
    /* derivatives w.r.t. corners x1, x2, y1, y2 */
    double di_x1 = 0, di_x2 = 0, di_y1 = 0, di_y2 = 0;        /* d inter */
    if (iw_raw > 0 && ih_raw > 0) {
        if (x2 < X2) di_x2 = ih;
        if (x1 > X1) di_x1 = -ih;
        if (y2 < Y2) di_y2 = iw;
        if (y1 > Y1) di_y1 = -iw;
    }
    const double du_x1 = -h1 - di_x1, du_x2 = h1 - di_x2, du_y1 = -w1 - di_y1, du_y2 = w1 - di_y2;
    const double u2 = uni * uni;
    const double dI_x1 = (di_x1 * uni - inter * du_x1) / u2, dI_x2 = (di_x2 * uni - inter * du_x2) / u2;
    const double dI_y1 = (di_y1 * uni - inter * du_y1) / u2, dI_y2 = (di_y2 * uni - inter * du_y2) / u2;
    const double dr_x = -sx / 2, dr_y = -sy / 2;                /* d rho2 / d x1 = d / d x2 */
    const double dc_x2 = (x2 > X2) ? 2 * cw : 0, dc_x1 = (x1 < X1) ? -2 * cw : 0;
    const double dc_y2 = (y2 > Y2) ? 2 * ch : 0, dc_y1 = (y1 < Y1) ? -2 * ch : 0;
#define DRC(dr, dc) (((dr) * c2 - rho2 * (dc)) / (c2 * c2))
    const double r = w1 / h1, dat_dr = -1 / (1 + r * r);
    const double dv_w1 = K * 2 * dat * dat_dr / h1, dv_h1 = K * 2 * dat * dat_dr * (-w1 / (h1 * h1));
    const double g_x1 = dI_x1 - DRC(dr_x, dc_x1) - alpha * (-dv_w1);
    const double g_x2 = dI_x2 - DRC(dr_x, dc_x2) - alpha * (dv_w1);
    const double g_y1 = dI_y1 - DRC(dr_y, dc_y1) - alpha * (-dv_h1);
    const double g_y2 = dI_y2 - DRC(dr_y, dc_y2) - alpha * (dv_h1);
#undef DRC
    g[0] = g_x1 + g_x2;
    g[1] = g_y1 + g_y2;
    g[2] = (g_x2 - g_x1) / 2;
    g[3] = (g_y2 - g_y1) / 2;
    return ciou;
}

static inline double bce_logit_from_sig(double s, double t)   /* BCE-with-logits value given sigmoid(z) */
{
    return -(t * log(fmax(s, 1e-30)) + (1 - t) * log(fmax(1 - s, 1e-30)));
}

/* sparse deltas of one level: (flat index into l->delta, value); objectness targets of matched cells */
typedef struct { long long idx; float val; } sp_ent;
typedef struct { long long idx; int order; float t, s; } obj_ent;
typedef struct { sp_ent *e; int n, cap; obj_ent *o; int no_, ocap; int *bpos; int nb, bcap, blen; } level_sparse;
/* apply_matches writes one block of blen = 4 + classes entries per match (indices i0 + c * stride);
   bpos[] = block starts. Duplicate indices only come from matches on the same cell (same i0), so merging the blocks
   by i0 (in match order) equals a stable sort of all entries by index (same summation order). */
static void blk_add(level_sparse *S, int blen)
{
    if (S->nb == S->bcap) { S->bcap = S->bcap ? 2 * S->bcap : 64; S->bpos = (int *)xrealloc(S->bpos, (size_t)S->bcap * sizeof(int)); }
    S->bpos[S->nb++] = S->n;
    S->blen = blen;
}
typedef struct { long long i0; int b; } blk_key;
static int cmp_blk(const void *x, const void *y)
{
    const blk_key *a = (const blk_key *)x, *b = (const blk_key *)y;
    if (a->i0 != b->i0) return (a->i0 > b->i0) - (a->i0 < b->i0);
    return a->b - b->b;
}

static void sp_add(level_sparse *S, long long idx, float v)
{
    if (S->n == S->cap) { S->cap = S->cap ? 2 * S->cap : 256; S->e = (sp_ent *)xrealloc(S->e, (size_t)S->cap * sizeof(sp_ent)); }
    S->e[S->n].idx = idx; S->e[S->n].val = v; S->n++;
}

static void obj_add(level_sparse *S, long long idx, int order, float t, float s)
{
    if (S->no_ == S->ocap) { S->ocap = S->ocap ? 2 * S->ocap : 256; S->o = (obj_ent *)xrealloc(S->o, (size_t)S->ocap * sizeof(obj_ent)); }
    S->o[S->no_].idx = idx; S->o[S->no_].order = order; S->o[S->no_].t = t; S->o[S->no_].s = s; S->no_++;
}


static int cmp_obj(const void *x, const void *y)
{
    const obj_ent *a = (const obj_ent *)x, *b = (const obj_ent *)y;
    if (a->idx != b->idx) return (a->idx > b->idx) - (a->idx < b->idx);
    return a->order - b->order;
}

/* box / class losses and gradients of the matched predictions (gathered rows); weight = 1 (lead) or aux weight */
static void apply_matches(layer **P, int nl, const ota_mlist *M, const float *G, int no, const float *truth, int truths,
                          float wgt, float box_g, float cls_g, int bs, double *lbox, double *lcls, level_sparse *SP)
{
    int i, q, k;
    for (i = 0; i < nl; ++i) {
        const layer *l = P[i];
        int n = 0;
        for (q = 0; q < M->n; ++q) n += (M->m[q].lev == i);
        if (!n) continue;
        const int classes = l->classes;
        double sb = 0, sc = 0;
        for (q = 0; q < M->n; ++q) {
            const ota_match *m = &M->m[q];
            if (m->lev != i) continue;
            const float *T = truth + (size_t)m->b * truths + (size_t)m->gt * 5;
            const float *R = G + (size_t)m->row * no;
            const int cls = (int)T[4];
            const long long i0 = (long long)oidx(l, m->b, m->a, 0, m->gj, m->gi), st = (long long)l->w * l->h;
            const double ox = R[0], oy = R[1], sw = R[2], sh = R[3];
            const double pw = 4 * sw * sw * m->aw, ph = 4 * sh * sh * m->ah;
            const double tx = (double)(T[0] * l->w) - m->gi, ty = (double)(T[1] * l->h) - m->gj;
            const double tw = T[2] * l->w, th = T[3] * l->h;
            double gg[4];
            const double ci = ciou_grad(ox, oy, pw, ph, tx, ty, tw, th, gg);
            sb += 1 - ci;
            obj_add(&SP[i], i0 + 4 * st, q, (float)(ci > 0 ? ci : 0), R[4]);
            const double kb = (double)bs * box_g * wgt / n;   /* delta = -dL/dz = +kb * dCIoU/dz */
            blk_add(&SP[i], 4 + classes);
            const double sx = (ox + 0.5) / 2, sy = (oy + 0.5) / 2;
            sp_add(&SP[i], i0, (float)(kb * gg[0] * 2 * sx * (1 - sx)));
            sp_add(&SP[i], i0 + st, (float)(kb * gg[1] * 2 * sy * (1 - sy)));
            sp_add(&SP[i], i0 + 2 * st, (float)(kb * gg[2] * 8 * sw * sw * (1 - sw) * m->aw));
            sp_add(&SP[i], i0 + 3 * st, (float)(kb * gg[3] * 8 * sh * sh * (1 - sh) * m->ah));
            const double kc = (double)bs * cls_g * wgt / ((double)n * classes);
            for (k = 0; k < classes; ++k) {
                const double s = R[5 + k], t = (k == cls) ? 1.0 : 0.0;
                sc += bce_logit_from_sig(s, t);
                sp_add(&SP[i], i0 + (5 + k) * st, (float)(kc * (t - s)));
            }
        }
        *lbox += wgt * sb / n;
        *lcls += wgt * sc / ((double)n * classes);
    }
}

/* dense objectness (target 0) + corrections for the matched cells; writes the level's whole delta */
static double level_objectness_and_scatter(layer *l, level_sparse *S, int bs, float k, int gpu)
{
    const int hw = l->w * l->h, no = 5 + l->classes;
    const size_t cells = (size_t)bs * l->n * hw;
    double dense = 0;
    int q;
    /* objectness targets: last write wins (official tobj[b,a,gj,gi] = iou, sequential) */
    qsort(S->o, S->no_, sizeof(obj_ent), cmp_obj);
    double corr = 0;
    for (q = 0; q < S->no_; ++q) {
        if (q + 1 < S->no_ && S->o[q + 1].idx == S->o[q].idx) continue;
        const double t = S->o[q].t, s = S->o[q].s;
        corr += bce_logit_from_sig(s, t) - bce_logit_from_sig(s, 0);
        sp_add(S, S->o[q].idx, (float)(k * t));
    }
    /* merge duplicate sparse entries (deterministic, no atomics): blocks of the same cell, summed in match order */
    {
        const int nb = S->nb, bl = S->blen, tail0 = nb ? S->bpos[nb - 1] + bl : 0;
        sp_ent *m = (sp_ent *)xcalloc((size_t)S->n + 1, sizeof(sp_ent));
        int u = 0, b0, j, c;
        if (nb) {
            blk_key *kk = (blk_key *)xcalloc(nb, sizeof(blk_key));
            for (j = 0; j < nb; ++j) {
                if (S->bpos[j] != j * bl) error("OTA: unexpected sparse layout", DARKNET_LOC);
                kk[j].i0 = S->e[S->bpos[j]].idx; kk[j].b = j;
            }
            qsort(kk, nb, sizeof(blk_key), cmp_blk);
            for (b0 = 0; b0 < nb; b0 = j) {
                for (j = b0 + 1; j < nb && kk[j].i0 == kk[b0].i0; ++j) {}
                for (c = 0; c < bl; ++c) {
                    sp_ent t = S->e[S->bpos[kk[b0].b] + c];
                    int g;
                    for (g = b0 + 1; g < j; ++g) t.val += S->e[S->bpos[kk[g].b] + c].val;
                    m[u++] = t;
                }
            }
            free(kk);
        }
        for (q = tail0; q < S->n; ++q) m[u++] = S->e[q];   /* objectness targets: unique cells, channel 4 */
        free(S->e);
        S->e = m; S->n = u; S->cap = S->n + 1;
    }
#ifdef GPU
    if (gpu) {
        fill_ongpu(l->outputs * l->batch, 0, l->delta_gpu, 1);
        dense = ota_dense_obj_gpu(l->output_gpu, l->delta_gpu, bs, l->n, no, hw, k);
        if (S->n) {
            long long *ib = (long long *)xcalloc(S->n, sizeof(long long));
            float *vb = (float *)xcalloc(S->n, sizeof(float));
            for (q = 0; q < S->n; ++q) { ib[q] = S->e[q].idx; vb[q] = S->e[q].val; }
            long long *id = (long long *)ota_dev_buf(0, S->n * sizeof(long long));
            float *vd = (float *)ota_dev_buf(1, S->n * sizeof(float));
            CHECK_CUDA(cudaMemcpyAsync(id, ib, S->n * sizeof(long long), cudaMemcpyHostToDevice, get_cuda_stream()));
            CHECK_CUDA(cudaMemcpyAsync(vd, vb, S->n * sizeof(float), cudaMemcpyHostToDevice, get_cuda_stream()));
            ota_scatter_gpu(l->delta_gpu, id, vd, S->n);
            CHECK_CUDA(cudaStreamSynchronize(get_cuda_stream()));   /* ib / vb are freed next */
            free(ib); free(vb);
        }
        return (dense + corr) / cells;
    }
#endif
    (void)gpu;
    memset(l->delta, 0, (size_t)l->outputs * l->batch * sizeof(float));
    {
        long long c;
        #pragma omp parallel for reduction(+:dense)
        for (c = 0; c < (long long)cells; ++c) {
            const size_t b = (size_t)c / ((size_t)l->n * hw), r = (size_t)c % ((size_t)l->n * hw), a = r / hw, p = r % hw;
            const size_t ix = b * l->outputs + (a * no + 4) * hw + p;
            const double sg = l->output[ix];
            dense += bce_logit_from_sig(sg, 0);
            l->delta[ix] = (float)(k * (0 - sg));
        }
    }
    for (q = 0; q < S->n; ++q) l->delta[S->e[q].idx] += S->e[q].val;
    return (dense + corr) / cells;
}

void forward_yolo_ota_network(network net, int last_index, const float *truth, int gpu)
{
    layer *lead[16], *aux[16];
    int nl = 0, na = 0, i, b;
    for (i = 0; i <= last_index; ++i) {
        layer *l = &net.layers[i];
        if (l->type != YOLO || !l->ota) continue;
        if (l->yolo_aux) { if (na < 16) aux[na++] = l; }
        else if (nl < 16) lead[nl++] = l;
        *(l->cost) = 0;
    }
    if (!nl) return;
    static int pt = -1;   /* DARKNET_OTA_TIME=2 - phase times */
    if (pt < 0) { const char *e = getenv("DARKNET_OTA_TIME"); pt = e && atoi(e) >= 2; }
    double tp[6]; int np_ = 0;
#define OTA_T() do { if (pt) tp[np_++] = what_time_is_it_now(); } while (0)
    OTA_T();
    if (na && na != nl) error("[yolo] loss=ota: number of aux=1 layers must equal the number of lead layers", DARKNET_LOC);
    const layer *L0 = lead[0];
    const int bs = L0->batch, ts = L0->truth_size > 0 ? L0->truth_size : 5, truths = L0->truths, no = 5 + L0->classes;
    const int topk = L0->ota_topk > 0 ? L0->ota_topk : (na ? 20 : 10);
    /* per-image GT list [x y w h cls] (darknet truth: the list ends at x == 0) */
    float *tt = (float *)xcalloc((size_t)bs * L0->max_boxes * 5 + 1, sizeof(float));
    int *ngt = (int *)xcalloc(bs, sizeof(int));
    for (b = 0; b < bs; ++b) {
        float *g = tt + (size_t)b * L0->max_boxes * 5;
        for (i = 0; i < L0->max_boxes && (i + 1) * ts <= truths; ++i) {
            const float *T = truth + (size_t)b * truths + (size_t)i * ts;
            if (!T[0]) break;
            if (T[2] <= 0 || T[3] <= 0 || T[4] < 0 || T[4] >= L0->classes) continue;
            memcpy(g + 5 * ngt[b], T, 5 * sizeof(float));
            ngt[b]++;
        }
    }
    /* 1. candidates (truth only): lead g=0.5; with aux heads also lead g=1.0 */
    ota_cand **c3 = (ota_cand **)xcalloc(bs, sizeof(ota_cand *)), **c5 = (ota_cand **)xcalloc(bs, sizeof(ota_cand *));
    int *n3 = (int *)xcalloc(bs, sizeof(int)), *n5 = (int *)xcalloc(bs, sizeof(int));
    int *r3 = (int *)xcalloc(bs, sizeof(int)), *r5 = (int *)xcalloc(bs, sizeof(int)), *r5a = (int *)xcalloc(bs, sizeof(int));
    #pragma omp parallel for schedule(dynamic, 1)
    for (b = 0; b < bs; ++b) {
        const float *g = tt + (size_t)b * L0->max_boxes * 5;
        if (!ngt[b]) continue;
        n3[b] = find_positive(lead, nl, g, ngt[b], 0.5f, L0->ota_anchor_t, net.w, net.h, &c3[b]);
        if (na) n5[b] = find_positive(lead, nl, g, ngt[b], 1.0f, L0->ota_anchor_t, net.w, net.h, &c5[b]);
    }
    OTA_T();
    int rows = 0;
    for (b = 0; b < bs; ++b) { r3[b] = rows; rows += n3[b]; }
    for (b = 0; b < bs; ++b) { r5[b] = rows; rows += n5[b]; }
    for (b = 0; b < bs; ++b) { r5a[b] = rows; rows += n5[b]; }        /* aux predictions at the g=1.0 cells */
    /* 2. gather the candidate outputs */
    float *G = (float *)xcalloc((size_t)rows * no + 1, sizeof(float));
    {
        const float **srcp = (const float **)xcalloc(rows + 1, sizeof(float *));
        long long *off = (long long *)xcalloc(rows + 1, sizeof(long long));
        int *str = (int *)xcalloc(rows + 1, sizeof(int));
        int r = 0;
        for (int pass = 0; pass < 3; ++pass) for (b = 0; b < bs; ++b) {
            const int cnt = pass == 0 ? n3[b] : n5[b];
            const ota_cand *cc = pass == 0 ? c3[b] : c5[b];
            for (i = 0; i < cnt; ++i, ++r) {
                const layer *l = pass == 2 ? aux[cc[i].lev] : lead[cc[i].lev];
                srcp[r] = gpu ?
#ifdef GPU
                    l->output_gpu
#else
                    l->output
#endif
                    : l->output;
                off[r] = (long long)oidx(l, b, cc[i].a, 0, cc[i].gj, cc[i].gi);
                str[r] = l->w * l->h;
            }
        }
#ifdef GPU
        if (gpu && rows) {
            unsigned long long *ph = (unsigned long long *)xcalloc(rows, sizeof(unsigned long long));
            for (i = 0; i < rows; ++i) ph[i] = (unsigned long long)(size_t)srcp[i];
            unsigned long long *pd = (unsigned long long *)ota_dev_buf(2, rows * sizeof(unsigned long long));
            long long *od = (long long *)ota_dev_buf(3, rows * sizeof(long long));
            int *sd = (int *)ota_dev_buf(4, rows * sizeof(int));
            float *gd = (float *)ota_dev_buf(5, (size_t)rows * no * sizeof(float));
            CHECK_CUDA(cudaMemcpyAsync(pd, ph, rows * sizeof(unsigned long long), cudaMemcpyHostToDevice, get_cuda_stream()));
            CHECK_CUDA(cudaMemcpyAsync(od, off, rows * sizeof(long long), cudaMemcpyHostToDevice, get_cuda_stream()));
            CHECK_CUDA(cudaMemcpyAsync(sd, str, rows * sizeof(int), cudaMemcpyHostToDevice, get_cuda_stream()));
            ota_gather_gpu(rows, no, pd, od, sd, gd);
            CHECK_CUDA(cudaMemcpyAsync(G, gd, (size_t)rows * no * sizeof(float), cudaMemcpyDeviceToHost, get_cuda_stream()));
            CHECK_CUDA(cudaStreamSynchronize(get_cuda_stream()));
            free(ph);
        } else
#endif
        {
            for (r = 0; r < rows; ++r) for (i = 0; i < no; ++i) G[(size_t)r * no + i] = srcp[r][off[r] + (long long)i * str[r]];
        }
        free(srcp); free(off); free(str);
    }
    OTA_T();
    /* 3. SimOTA per image */
    ota_mlist *ml = (ota_mlist *)xcalloc(bs, sizeof(ota_mlist)), *ma = (ota_mlist *)xcalloc(bs, sizeof(ota_mlist));
    #pragma omp parallel for schedule(dynamic, 1)
    for (b = 0; b < bs; ++b) {
        const float *g = tt + (size_t)b * L0->max_boxes * 5;
        if (!ngt[b]) continue;
        simota_image(lead, c3[b], n3[b], G, no, r3[b], r3[b], b, g, ngt[b], topk, net.w, net.h, &ml[b]);
        if (na) simota_image(lead, c5[b], n5[b], G, no, r5[b], r5a[b], b, g, ngt[b], topk, net.w, net.h, &ma[b]);
    }
    ota_mlist all = { 0 }, all_aux = { 0 };
    for (b = 0; b < bs; ++b) {
        int q;
        for (q = 0; q < ml[b].n; ++q) mlist_add(&all, ml[b].m[q]);
        for (q = 0; q < ma[b].n; ++q) mlist_add(&all_aux, ma[b].m[q]);
        free(ml[b].m); free(ma[b].m); free(c3[b]); free(c5[b]);
    }
    free(ml); free(ma); free(c3); free(c5); free(n3); free(n5); free(r3); free(r5); free(r5a); free(ngt);
    OTA_T();
    /* 4. losses and deltas */
    double lbox = 0, lobj = 0, lcls = 0;
    level_sparse *SL = (level_sparse *)xcalloc(nl, sizeof(level_sparse)), *SA = (level_sparse *)xcalloc(nl, sizeof(level_sparse));
    const float aux_w = L0->ota_aux_weight;
    apply_matches(lead, nl, &all, G, no, tt, L0->max_boxes * 5, 1.f, L0->ota_box, L0->ota_cls, bs, &lbox, &lcls, SL);
    if (na) apply_matches(aux, nl, &all_aux, G, no, tt, L0->max_boxes * 5, aux_w, L0->ota_box, L0->ota_cls, bs, &lbox, &lcls, SA);
    OTA_T();
    for (i = 0; i < nl; ++i) {
        const size_t cells = (size_t)bs * lead[i]->n * lead[i]->w * lead[i]->h;
        lobj += lead[i]->ota_balance * level_objectness_and_scatter(lead[i], &SL[i], bs,
                    (float)((double)bs * L0->ota_obj * lead[i]->ota_balance / cells), gpu);
        if (na) lobj += aux_w * aux[i]->ota_balance * level_objectness_and_scatter(aux[i], &SA[i], bs,
                    (float)((double)bs * L0->ota_obj * aux_w * aux[i]->ota_balance / cells), gpu);
        free(SL[i].e); free(SL[i].o); free(SA[i].e); free(SA[i].o); free(SL[i].bpos); free(SA[i].bpos);
    }
    free(SL); free(SA);
    OTA_T();
    if (pt) fprintf(stderr, "OTA-PHASES ms: find %.1f gather(+gpu wait) %.1f simota %.1f matches %.1f obj+scatter %.1f (rows %d)\n",
                    1e3 * (tp[1] - tp[0]), 1e3 * (tp[2] - tp[1]), 1e3 * (tp[3] - tp[2]), 1e3 * (tp[4] - tp[3]), 1e3 * (tp[5] - tp[4]), rows);
#undef OTA_T
    const double loss = bs * (L0->ota_box * lbox + L0->ota_obj * lobj + L0->ota_cls * lcls);
    /* every ota layer reports the total: get_network_cost() averages over the cost layers */
    for (i = 0; i <= last_index; ++i) if (net.layers[i].type == YOLO && net.layers[i].ota) *(net.layers[i].cost) = (float)loss;
    if (na) fprintf(stderr, "OTA+aux: box %.5f obj %.5f cls %.5f loss %.4f (matched lead %d, aux %d)\n",
                    L0->ota_box * lbox, L0->ota_obj * lobj, L0->ota_cls * lcls, loss, all.n, all_aux.n);
    else fprintf(stderr, "OTA: box %.5f obj %.5f cls %.5f loss %.4f (matched %d)\n",
                 L0->ota_box * lbox, L0->ota_obj * lobj, L0->ota_cls * lcls, loss, all.n);
    free(tt); free(G); free(all.m); free(all_aux.m);
}
