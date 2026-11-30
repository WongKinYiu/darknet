// evaluation / inference preprocessing of the converted model families ([net] xv_* keys, include/darknet.h
// xv_preproc). Every mode reproduces one official loader:
//   letterbox (YOLO families)  1) long side to (image size - shrink): int() + INTER_AREA when shrinking (YOLOv5 / v6 / v7
//                                 load_image) or min(ceil(), size) + INTER_LINEAR (ultralytics BaseDataset.load_image)
//                              2) letterbox to the batch shape (rect) or the network size (square, YOLOv6 eval):
//                                 scaleup=False, INTER_LINEAR, pad 114 split round(d -+ 0.1) (Python round: ties to even)
//   stretch (DETR families)    plain resize to the network size: cv INTER_LINEAR (ultralytics RT-DETR), cv INTER_CUBIC
//                              (Paddle RT-DETR / v3), PIL bilinear with antialias (torchvision Resize on a PIL image:
//                              RT-DETR v1/v2, D-FINE, DEIM, DEIMv2, RT-DETRv4, ECDet), torch bilinear without antialias
//   then /255 and optionally (x - mean) / std.
#ifdef OPENCV
// The transform maps network-input boxes back: x0 = (x - pw) / gx, y0 = (y - ph) / gy.
#include <opencv2/opencv.hpp>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
#include "image_opencv.h"
#include "xv_preproc.h"

extern "C" {
#include "utils.h"
}

static image mat_rgb_to_image(const cv::Mat &rgb)   // HWC uint8 RGB -> CHW float / 255
{
    image im = make_image(rgb.cols, rgb.rows, 3);
    const int w = rgb.cols, h = rgb.rows;
    for (int y = 0; y < h; ++y) {
        const uint8_t *row = rgb.ptr<uint8_t>(y);
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c) im.data[(size_t)c * w * h + (size_t)y * w + x] = row[x * 3 + c] / 255.f;
    }
    return im;
}

// ---- PIL (Pillow) Resample.c, 8 bits per channel: separable triangle filter scaled by the reduction factor,
//      coefficients normalised in double and converted to fixed point with PRECISION_BITS = 22, horizontal pass on
//      the used rows, then vertical; each pass rounds and clips to uint8 ----
#define XV_PIL_PREC 22
static double xv_bilinear_filter(double x) { if (x < 0) x = -x; return x < 1 ? 1 - x : 0; }

static int xv_pil_coeffs(int in_size, double in0, double in1, int out_size, std::vector<int> &bounds, std::vector<int32_t> &kk)
{
    double scale = (in1 - in0) / out_size, filterscale = scale < 1 ? 1 : scale;
    const double support = 1.0 * filterscale;
    const int ksize = (int)std::ceil(support) * 2 + 1;
    std::vector<double> pk((size_t)out_size * ksize, 0.0);
    bounds.assign((size_t)out_size * 2, 0);
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = in0 + (xx + 0.5) * scale, ss = 1.0 / filterscale;
        int xmin = (int)(center - support + 0.5); if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5); if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        double *k = &pk[(size_t)xx * ksize], ww = 0;
        for (int x = 0; x < xmax; ++x) { const double w = xv_bilinear_filter((x + xmin - center + 0.5) * ss); k[x] = w; ww += w; }
        for (int x = 0; x < xmax; ++x) if (ww != 0.0) k[x] /= ww;
        bounds[xx * 2] = xmin; bounds[xx * 2 + 1] = xmax;
    }
    kk.resize(pk.size());
    for (size_t i = 0; i < pk.size(); ++i)
        kk[i] = pk[i] < 0 ? (int32_t)(-0.5 + pk[i] * (1 << XV_PIL_PREC)) : (int32_t)(0.5 + pk[i] * (1 << XV_PIL_PREC));
    return ksize;
}

static inline uint8_t xv_clip8(int32_t v)
{
    v >>= XV_PIL_PREC;
    return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
}

static cv::Mat xv_pil_pass(const cv::Mat &in, int ow, int oh, bool horiz)   // one PIL pass (CV_8UC3)
{
    std::vector<int> b; std::vector<int32_t> k;
    const int ks = horiz ? xv_pil_coeffs(in.cols, 0, in.cols, ow, b, k) : xv_pil_coeffs(in.rows, 0, in.rows, oh, b, k);
    cv::Mat out(horiz ? in.rows : oh, horiz ? ow : in.cols, CV_8UC3);
    for (int yy = 0; yy < out.rows; ++yy) {
        uint8_t *dst = out.ptr<uint8_t>(yy);
        for (int xx = 0; xx < out.cols; ++xx) {
            const int o = horiz ? xx : yy, mn = b[o * 2], cnt = b[o * 2 + 1];
            const int32_t *kk = &k[(size_t)o * ks];
            int32_t s0 = 1 << (XV_PIL_PREC - 1), s1 = s0, s2 = s0;
            for (int t = 0; t < cnt; ++t) {
                const uint8_t *p = horiz ? in.ptr<uint8_t>(yy) + (t + mn) * 3 : in.ptr<uint8_t>(t + mn) + xx * 3;
                s0 += p[0] * kk[t]; s1 += p[1] * kk[t]; s2 += p[2] * kk[t];
            }
            dst[xx * 3] = xv_clip8(s0); dst[xx * 3 + 1] = xv_clip8(s1); dst[xx * 3 + 2] = xv_clip8(s2);
        }
    }
    return out;
}

// Pillow ImagingResampleInner (13.0.0 src/libImaging/Resample.c): pass order below; each pass rounds to uint8
static cv::Mat xv_resize_pil_bilinear(const cv::Mat &in, int ow, int oh)   // in: CV_8UC3
{
    const bool need_h = ow != in.cols, need_v = oh != in.rows;
    if (!need_h && !need_v) return in.clone();
    if (!need_v) return xv_pil_pass(in, ow, oh, true);
    if (!need_h) return xv_pil_pass(in, ow, oh, false);
    const int dy = in.rows - oh, dx = in.cols - ow;   // Pillow 13.0.0: vertical pass first when the height
    const bool horizontal_first = !(dy > 0 && dy > dx * 2);   // shrinks more than twice as much as the width
    if (horizontal_first) return xv_pil_pass(xv_pil_pass(in, ow, oh, true), ow, oh, false);
    return xv_pil_pass(xv_pil_pass(in, ow, oh, false), ow, oh, true);
}
// torch.nn.functional.interpolate(bilinear, align_corners=False, antialias=False) on the float image (x / 255)
static image xv_resize_torch_bilinear(const cv::Mat &rgb, int ow, int oh)
{
    const int iw = rgb.cols, ih = rgb.rows;
    image im = make_image(ow, oh, 3);
    const float sx = (float)iw / ow, sy = (float)ih / oh;
    for (int y = 0; y < oh; ++y) {
        float fy = (y + 0.5f) * sy - 0.5f; if (fy < 0) fy = 0;
        int y0 = (int)fy; const int y1 = y0 + (y0 < ih - 1); const float ly = fy - y0;
        for (int x = 0; x < ow; ++x) {
            float fx = (x + 0.5f) * sx - 0.5f; if (fx < 0) fx = 0;
            int x0 = (int)fx; const int x1 = x0 + (x0 < iw - 1); const float lx = fx - x0;
            for (int c = 0; c < 3; ++c) {
                const float a = rgb.ptr<uint8_t>(y0)[x0 * 3 + c] / 255.f, b = rgb.ptr<uint8_t>(y0)[x1 * 3 + c] / 255.f;
                const float d = rgb.ptr<uint8_t>(y1)[x0 * 3 + c] / 255.f, e = rgb.ptr<uint8_t>(y1)[x1 * 3 + c] / 255.f;
                im.data[(size_t)c * ow * oh + (size_t)y * ow + x] = (1 - ly) * ((1 - lx) * a + lx * b) + ly * ((1 - lx) * d + lx * e);
            }
        }
    }
    return im;
}

static inline double py_round(double v) { return std::nearbyint(v); }   // Python round(): ties to even

extern "C" image xv_load_image(const char *path, const xv_preproc *pp, int img_size, int out_w, int out_h, xv_xform *xf)
{
    cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);     // BGR
    if (img.empty()) error("xv_load_image: cannot read image", DARKNET_LOC);
    xf->w0 = img.cols; xf->h0 = img.rows;
    image im;
    if (pp->mode == 1) {                                   // stretch
        cv::Mat rgb;
        cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);
        if (pp->stretch_interp == 3) im = xv_resize_torch_bilinear(rgb, out_w, out_h);
        else {
            cv::Mat r;
            if (pp->stretch_interp == 2) r = xv_resize_pil_bilinear(rgb, out_w, out_h);
            else if (rgb.cols == out_w && rgb.rows == out_h) r = rgb;
            else cv::resize(rgb, r, cv::Size(out_w, out_h), 0, 0, pp->stretch_interp == 1 ? cv::INTER_CUBIC : cv::INTER_LINEAR);
            im = mat_rgb_to_image(r);
        }
        xf->gx = (float)out_w / xf->w0; xf->gy = (float)out_h / xf->h0; xf->pw = xf->ph = 0;
    } else {                                               // letterbox
        const int target = img_size - pp->shrink;
        const double r = (double)target / std::max(img.cols, img.rows);
        if (r != 1) {
            int w, h;
            if (pp->first_ceil) { w = std::min((int)std::ceil(img.cols * r), img_size); h = std::min((int)std::ceil(img.rows * r), img_size); }
            else { w = (int)(img.cols * r); h = (int)(img.rows * r); }
            cv::Mat t;
            cv::resize(img, t, cv::Size(w, h), 0, 0, (!pp->first_interp && r < 1) ? cv::INTER_AREA : cv::INTER_LINEAR);
            img = t;
        }
        float gh = (float)img.rows / xf->h0, gw = (float)img.cols / xf->w0;   // float, as the YOLOv7 loader (bit-identical boxes)
        const double r2 = std::min(std::min((double)out_h / img.rows, (double)out_w / img.cols), 1.0);   // scaleup=False
        const int nw = (int)py_round(img.cols * r2), nh = (int)py_round(img.rows * r2);
        const double dw = (out_w - nw) / 2.0, dh = (out_h - nh) / 2.0;
        const bool resized2 = nw != img.cols || nh != img.rows;
        if (resized2) {
            cv::Mat t;
            cv::resize(img, t, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
            img = t;
        }
        const int top = (int)py_round(dh - 0.1), bottom = (int)py_round(dh + 0.1);
        const int left = (int)py_round(dw - 0.1), right = (int)py_round(dw + 0.1);
        cv::Mat out;
        cv::copyMakeBorder(img, out, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
        cv::cvtColor(out, out, cv::COLOR_BGR2RGB);
        im = mat_rgb_to_image(out);
        if (resized2) { gh *= (float)r2; gw *= (float)r2; }
        xf->gy = gh; xf->gx = pp->gain_xy ? gw : gh;
        xf->pw = pp->int_pad ? (float)left : (float)dw;
        xf->ph = pp->int_pad ? (float)top : (float)dh;
    }
    if (pp->norm) {
        const size_t n = (size_t)im.w * im.h;
        for (int c = 0; c < 3; ++c) {
            float *d = im.data + c * n;
            const float m = pp->mean[c], s = pp->std[c];
            for (size_t i = 0; i < n; ++i) d[i] = (d[i] - m) / s;
        }
    }
    return im;
}

// test hook (tools_xver/test_preproc.py): the uint8 PIL-bilinear result of an image file, HWC RGB
extern "C" int xv_debug_pil_resize(const char *path, int ow, int oh, unsigned char *out)
{
    cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
    if (img.empty()) return 0;
    cv::Mat rgb; cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);
    cv::Mat r = xv_resize_pil_bilinear(rgb, ow, oh);
    for (int y = 0; y < oh; ++y) memcpy(out + (size_t)y * ow * 3, r.ptr<uint8_t>(y), (size_t)ow * 3);
    return 1;
}
#else   // no OpenCV: the converted-family preprocessing needs it
#include "xv_preproc.h"
extern "C" {
#include "utils.h"
}
extern "C" image xv_load_image(const char *, const xv_preproc *, int, int, int, xv_xform *)
{
    error("xv_load_image: build with OPENCV=1", DARKNET_LOC);
    return image{};
}
extern "C" int xv_debug_pil_resize(const char *, int, int, unsigned char *) { return 0; }
#endif
#ifdef OPENCV
extern "C" void xv_debug_pil_resize_buf(const unsigned char *in, int iw, int ih, int ow, int oh, unsigned char *out)
{
    cv::Mat m(ih, iw, CV_8UC3, (void *)in);
    cv::Mat r = xv_resize_pil_bilinear(m, ow, oh);
    for (int y = 0; y < oh; ++y) memcpy(out + (size_t)y * ow * 3, r.ptr<uint8_t>(y), (size_t)ow * 3);
}
#endif
