// official YOLOv7 training data pipeline (github.com/WongKinYiu/yolov7 a207844, utils/datasets.py),
// used by `detector train` when [net] yolov7_aug=1 (data type YOLOV7_DATA).
//
//   __getitem__: mosaic (p=mosaic; 80 % load_mosaic 4 images, 20 % load_mosaic9) -> mixup (p=mixup, second mosaic,
//   r ~ Beta(8,8), uint8 truncation) -> augment_hsv (multiplicative LUTs in OpenCV HSV) -> paste_in (p=paste_in,
//   load_samples + pastein) -> flipud / fliplr -> RGB float CHW / 255; labels normalised [x y w h cls].
//   load_mosaic / load_mosaic9: load_image (long side = img_size, INTER_LINEAR), 114 canvas, polygons clipped to
//   [0, 2s], copy_paste (p=copy_paste), random_perspective(border = -s/2) with resample_segments(1000) +
//   segment2box + box_candidates(area_thr 0.01 with polygons, 0.10 with boxes only).
// Labels: the official label files (one object per line: "cls x y w h" or "cls x1 y1 x2 y2 ..." polygon, normalised);
// a file with any line of more than 8 values is a polygon file and its boxes are the polygon extents (segments2boxes).
// Images are drawn without replacement per epoch (shuffled each epoch, as the official DataLoader); the extra mosaic
// images are drawn uniformly with replacement (random.choices). The random streams differ from Python, the
// distribution of the augmented data is the same.
//
// [net] aug_style=yolov9: the YOLOv9 pipeline (github.com/WongKinYiu/yolov9 5b1ea9a, utils/dataloaders.py +
// utils/augmentations.py, YOLOv5 lineage). Differences from YOLOv7, all switched by h->v9:
//   - load_mosaic only (aug_mosaic9 default 0), the 4 indices [index] + 3 random are shuffled; no paste_in
//   - mixup r ~ Beta(32, 32)
//   - copy_paste: the mirrored boxes are tested (IoA < 0.30 against the original labels) first and p * n of the valid
//     ones are sampled; the mirrored image is pasted under the mask (no "pixel > 0" test)
//   - random_perspective scale ~ U(1 - scale, 1 + scale) (YOLOv7: 1.1 + scale); box_candidates ar_thr 100 (YOLOv7: 20)
//   - duplicate label rows removed (verify_image_label np.unique); boxes clipped to [0, size - 1e-3] (xyxy2xywhn clip)
//   - aug_albumentations=1 (Albumentations class, albumentations 1.x): Blur, MedianBlur (kernel 3/5/7), ToGray
//     (COLOR_RGB2GRAY applied to the BGR image, as the official code passes it), CLAHE (clip ~ U(1, 4), 8x8 tiles,
//     RGB2LAB on the BGR image), p = 0.01 each, after mosaic/mixup/perspective and before augment_hsv
//   - close_mosaic=N: mosaic (and with it mixup) off from epoch epochs - N (train.py --close-mosaic)
#ifdef OPENCV
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <climits>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <memory>
#include <vector>

#include "darknet.h"
#include "data.h"
#include "matrix.h"
#include "utils.h"

namespace {

// V7AUG_PROF=1: wall time of the leaf stages, summed over threads (v7aug_prof_report)
enum { P_DECODE, P_RESIZE, P_LABELS, P_WARP, P_HSV, P_FLOAT, P_MIXUP, P_TOTAL, P_N };
const char *P_NAME[P_N] = { "imread", "resize", "labels", "warp", "hsv", "to_float", "mixup", "total" };
std::atomic<long long> g_prof[P_N];
std::atomic<long long> g_prof_n{0};
int prof_on()
{
    static int on = -1;
    if (on < 0) on = getenv("V7AUG_PROF") != NULL;
    return on;
}
struct ProfT {
    int k; std::chrono::steady_clock::time_point t0;
    explicit ProfT(int k_) : k(k_) { if (prof_on()) t0 = std::chrono::steady_clock::now(); }
    ~ProfT() { if (prof_on()) g_prof[k] += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(); }
};

struct Obj {
    float cls, x1, y1, x2, y2;     // pixel xyxy
};
typedef std::vector<cv::Point2f> Poly;

struct Sample {
    float cls;
    cv::Mat img, mask;              // object crop (bitwise-and quirk of sample_segments) and its mask
};

thread_local std::unique_ptr<std::mt19937_64> g_rng;   // freed when the thread exits
std::atomic<unsigned> g_rng_threads{0};
std::mt19937_64 &rng()
{
    if (!g_rng) {
        const char *seed = getenv("V7AUG_SEED");   // tests: deterministic streams (thread k: seed + k)
        if (seed) g_rng.reset(new std::mt19937_64((uint64_t)strtoull(seed, NULL, 10) + g_rng_threads++));
        else {
            std::random_device rd;
            g_rng.reset(new std::mt19937_64(((uint64_t)rd() << 32) ^ rd() ^ (uint64_t)random_gen()));
        }
    }
    return *g_rng;
}
double urand() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng()); }               // random.random()
double uniform(double a, double b) { return a + (b - a) * urand(); }                               // random.uniform
int randint(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng()); }              // inclusive
double beta_sym(double a)   // np.random.beta(a, a)
{
    std::gamma_distribution<double> g(a, 1.0);
    const double x = g(rng()), y = g(rng());
    return x / (x + y);
}
int py_round(double v)   // Python round(): half to even
{
    const double f = std::floor(v), d = v - f;
    if (d > 0.5) return (int)f + 1;
    if (d < 0.5) return (int)f;
    return ((long long)f % 2 == 0) ? (int)f : (int)f + 1;
}

// ---- epoch sampler (shared by all loader threads)
std::mutex g_mu;
std::vector<int> g_perm;
size_t g_pos = 0;
int g_m = 0;
int next_index(int m)
{
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_m != m || g_pos >= g_perm.size()) {
        g_m = m;
        g_perm.resize(m);
        for (int i = 0; i < m; ++i) g_perm[i] = i;
        std::shuffle(g_perm.begin(), g_perm.end(), rng());
        g_pos = 0;
    }
    return g_perm[g_pos++];
}

thread_local const v7aug_params *g_hp = nullptr;   // the current load_data_yolov7 call's parameters (cache option)

// ---- labels
void load_labels(const char *img_path, std::vector<float> &cls, std::vector<cv::Rect2f> &xywhn, std::vector<Poly> &segs)
{
    ProfT pt(P_LABELS);
    char lp[4096];
    replace_image_to_label(img_path, lp);
    cls.clear(); xywhn.clear(); segs.clear();
    FILE *f = fopen(lp, "r");
    if (!f) return;
    std::vector<std::vector<float>> rows;
    char line[65536];
    bool poly = false;
    while (fgets(line, sizeof(line), f)) {
        std::vector<float> v;
        char *p = line, *e;
        for (;;) {
            const float x = strtof(p, &e);
            if (e == p) break;
            v.push_back(x);
            p = e;
        }
        if (v.size() < 5) continue;
        if (v.size() > 8) poly = true;
        rows.push_back(v);
    }
    fclose(f);
    if (g_hp && g_hp->v9) {   // YOLOv9 verify_image_label: duplicate rows (cls + box) removed
        std::vector<std::vector<float>> u;
        for (auto &v : rows) {
            bool dup = false;
            for (auto &w : u) if (w == v) { dup = true; break; }
            if (!dup) u.push_back(v);
        }
        rows.swap(u);
    }
    for (auto &v : rows) {
        cls.push_back(v[0]);
        if (poly) {
            Poly s;
            for (size_t k = 1; k + 1 < v.size(); k += 2) s.push_back(cv::Point2f(v[k], v[k + 1]));
            float x1 = 1e30f, y1 = 1e30f, x2 = -1e30f, y2 = -1e30f;
            for (auto &q : s) { x1 = std::min(x1, q.x); y1 = std::min(y1, q.y); x2 = std::max(x2, q.x); y2 = std::max(y2, q.y); }
            xywhn.push_back(cv::Rect2f((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1));    // segments2boxes
            segs.push_back(s);
        } else {
            xywhn.push_back(cv::Rect2f(v[1], v[2], v[3], v[4]));
        }
    }
}

// load_image() with augment=True: long side -> img_size, INTER_LINEAR whenever r != 1
cv::Mat decode_resize(const char *path, int s)
{
    cv::Mat img;
    { ProfT pt(P_DECODE); img = cv::imread(path, cv::IMREAD_COLOR); }
    if (img.empty()) {
        fprintf(stderr, "yolov7 data: cannot read %s\n", path);
        return cv::Mat(s, s, CV_8UC3, cv::Scalar(114, 114, 114));
    }
    const double r = (double)s / std::max(img.cols, img.rows);
    if (r != 1) {
        ProfT pt(P_RESIZE);
        cv::Mat t;
        cv::resize(img, t, cv::Size((int)(img.cols * r), (int)(img.rows * r)), 0, 0, cv::INTER_LINEAR);
        return t;
    }
    return img;
}

// ---- decoded image cache ([net] aug_cache=<file>, or V7AUG_CACHE): the decode_resize() result of every training image
// (what the official --cache-images keeps in RAM), stored once in a file and read back with fread - the OS page cache
// keeps it in memory and shares it between processes. Bit-identical to decoding: same bytes as decode_resize().
// Layout: "DNV7IMC1", int32 version 1, int32 s, int64 m, uint64 FNV-1a hash of the image paths, m x {uint64 offset,
// int32 rows, int32 cols}, then the BGR rows. Built in parallel on first use (temp file + rename; a .lock file keeps
// concurrent processes from building it twice).
struct CacheEntry { uint64_t off; int32_t rows, cols; };
struct ImgCache {
    std::string file;
    char **paths = nullptr;
    int m = 0, s = 0;
    std::vector<CacheEntry> idx;
};
std::mutex g_cache_mu;
ImgCache *g_cache = nullptr;
bool g_cache_failed = false;
struct CacheFile {          // per-thread read handle, closed when the thread exits
    FILE *f = nullptr;
    const ImgCache *of = nullptr;
    ~CacheFile() { if (f) fclose(f); }
};
thread_local CacheFile t_cf;

int fseek64(FILE *f, uint64_t off)
{
#ifdef _WIN32
    return _fseeki64(f, (__int64)off, SEEK_SET);
#else
    return fseeko(f, (off_t)off, SEEK_SET);
#endif
}

uint64_t paths_hash(char **paths, int m)
{
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < m; ++i) {
        for (const char *p = paths[i]; *p; ++p) { h ^= (unsigned char)*p; h *= 1099511628211ull; }
        h ^= '\n'; h *= 1099511628211ull;
    }
    return h;
}

const char CACHE_MAGIC[8] = { 'D', 'N', 'V', '7', 'I', 'M', 'C', '1' };

bool cache_read_index(const std::string &file, char **paths, int m, int s, std::vector<CacheEntry> &idx)
{
    FILE *f = fopen(file.c_str(), "rb");
    if (!f) return false;
    char mg[8]; int32_t ver = 0, ss = 0; int64_t mm = 0; uint64_t h = 0;
    bool ok = fread(mg, 1, 8, f) == 8 && !memcmp(mg, CACHE_MAGIC, 8) && fread(&ver, 4, 1, f) == 1 && ver == 1 &&
              fread(&ss, 4, 1, f) == 1 && ss == s && fread(&mm, 8, 1, f) == 1 && mm == m && fread(&h, 8, 1, f) == 1 &&
              h == paths_hash(paths, m);
    if (ok) {
        idx.resize(m);
        ok = fread(idx.data(), sizeof(CacheEntry), m, f) == (size_t)m;
    }
    fclose(f);
    return ok;
}

bool cache_build(const std::string &file, char **paths, int m, int s, int threads)
{
    char tmp[4200];
    snprintf(tmp, sizeof(tmp), "%s.tmp%d", file.c_str(), (int)(random_gen() & 0xffff));
    FILE *f = fopen(tmp, "wb");
    if (!f) { fprintf(stderr, "aug_cache: cannot write %s\n", tmp); return false; }
    const int32_t ver = 1, ss = s; const int64_t mm = m; const uint64_t h = paths_hash(paths, m);
    fwrite(CACHE_MAGIC, 1, 8, f); fwrite(&ver, 4, 1, f); fwrite(&ss, 4, 1, f); fwrite(&mm, 8, 1, f); fwrite(&h, 8, 1, f);
    std::vector<CacheEntry> idx(m);
    fwrite(idx.data(), sizeof(CacheEntry), m, f);
    uint64_t pos = 8 + 4 + 4 + 8 + 8 + (uint64_t)sizeof(CacheEntry) * m;
    std::mutex wmu;
    std::atomic<int> next{0}, done{0};
    bool werr = false;
    const double t0 = what_time_is_it_now();
    fprintf(stderr, "aug_cache: building %s (%d images, long side %d, %d threads)\n", file.c_str(), m, s, threads);
    auto work = [&]() {
        for (int i; (i = next++) < m;) {
            cv::Mat img = decode_resize(paths[i], s);
            if (!img.isContinuous()) img = img.clone();
            const size_t nb = img.total() * img.elemSize();
            std::lock_guard<std::mutex> lk(wmu);
            idx[i] = CacheEntry{ pos, img.rows, img.cols };
            if (fwrite(img.data, 1, nb, f) != nb) werr = true;
            pos += nb;
            const int d = ++done;
            if (d % 10000 == 0) fprintf(stderr, "aug_cache: %d / %d images, %.1f GB, %.0f s\n", d, m, pos / 1e9, what_time_is_it_now() - t0);
        }
    };
    std::vector<std::thread> th;
    for (int t = 0; t < threads; ++t) th.emplace_back(work);
    for (auto &t : th) t.join();
    if (fseek64(f, 8 + 4 + 4 + 8 + 8) || fwrite(idx.data(), sizeof(CacheEntry), m, f) != (size_t)m) werr = true;
    if (fclose(f) || werr) { fprintf(stderr, "aug_cache: write error on %s\n", tmp); remove(tmp); return false; }
    remove(file.c_str());
    if (rename(tmp, file.c_str())) { fprintf(stderr, "aug_cache: cannot rename %s\n", tmp); remove(tmp); return false; }
    fprintf(stderr, "aug_cache: built %s, %.1f GB in %.0f s\n", file.c_str(), pos / 1e9, what_time_is_it_now() - t0);
    return true;
}

const ImgCache *cache_get(char **paths, int m, int s, const v7aug_params *h)
{
    const char *file = (h && h->cache) ? h->cache : getenv("V7AUG_CACHE");
    if (!file || !*file) return nullptr;
    std::lock_guard<std::mutex> lk(g_cache_mu);
    if (g_cache && g_cache->paths == paths && g_cache->m == m && g_cache->s == s) return g_cache;
    if (g_cache_failed) return nullptr;
    ImgCache *c = new ImgCache();
    c->file = file; c->paths = paths; c->m = m; c->s = s;
    bool ok = cache_read_index(c->file, paths, m, s, c->idx);
    if (!ok) {
        const std::string lock = c->file + ".lock";
        FILE *lf = fopen(lock.c_str(), "wx");          // C11 exclusive create: only one process builds
        if (lf) {
            fclose(lf);
            const int T = h && h->workers > 0 ? h->workers : 16;
            ok = cache_build(c->file, paths, m, s, T) && cache_read_index(c->file, paths, m, s, c->idx);
            remove(lock.c_str());
        } else {
            fprintf(stderr, "aug_cache: %s is being built by another process (remove a stale .lock file); waiting\n", c->file.c_str());
            for (int k = 0; k < 7200 && !ok; ++k) {      // up to 2 h
                FILE *t = fopen(lock.c_str(), "rb");
                if (t) { fclose(t); std::this_thread::sleep_for(std::chrono::seconds(1)); continue; }
                ok = cache_read_index(c->file, paths, m, s, c->idx);
                break;
            }
        }
    }
    if (!ok) {
        fprintf(stderr, "aug_cache: %s unusable - decoding images (no cache)\n", c->file.c_str());
        g_cache_failed = true;
        delete c;
        return nullptr;
    }
    if (g_cache) fprintf(stderr, "aug_cache: switching cache to %s\n", c->file.c_str());
    else fprintf(stderr, "aug_cache: using %s (%d images, long side %d)\n", c->file.c_str(), m, s);
    g_cache = c;      // a previous cache object is kept alive (threads may still read through it)
    return c;
}

// load_image(): the cached bytes when the cache is enabled, else decode_resize()
cv::Mat load_image(char **paths, int i, int m, int s, const v7aug_params *h)
{
    const ImgCache *c = cache_get(paths, m, s, h);
    if (c) {
        const CacheEntry &e = c->idx[i];
        if (t_cf.of != c) {
            if (t_cf.f) fclose(t_cf.f);
            t_cf.f = fopen(c->file.c_str(), "rb");
            t_cf.of = c;
        }
        cv::Mat img(e.rows, e.cols, CV_8UC3);
        ProfT pt(P_DECODE);
        if (t_cf.f && !fseek64(t_cf.f, e.off) && fread(img.data, 1, img.total() * 3, t_cf.f) == img.total() * 3) return img;
        fprintf(stderr, "aug_cache: read error for image %d - decoding\n", i);
    }
    return decode_resize(paths[i], s);
}

// parsed label files, kept in memory per image list (each file is parsed once; the official dataset caches the
// labels too). V7AUG_NO_LABEL_CACHE=1: parse every time.
struct Labels { std::vector<float> cls; std::vector<cv::Rect2f> b; std::vector<Poly> sg; };
struct LabelCache { char **paths = nullptr; int m = 0; std::unique_ptr<std::atomic<const Labels *>[]> e; };
std::mutex g_lab_mu;
LabelCache *g_lab = nullptr;
const Labels &get_labels(char **paths, int i, int m, Labels &tmp)
{
    static const int off = getenv("V7AUG_NO_LABEL_CACHE") != NULL;
    if (off) { load_labels(paths[i], tmp.cls, tmp.b, tmp.sg); return tmp; }
    LabelCache *c;
    {
        std::lock_guard<std::mutex> lk(g_lab_mu);
        if (!g_lab || g_lab->paths != paths || g_lab->m != m) {   // a new list: previous caches stay valid (not freed)
            LabelCache *n = new LabelCache();
            n->paths = paths; n->m = m;
            n->e.reset(new std::atomic<const Labels *>[m]);
            for (int k = 0; k < m; ++k) n->e[k].store(nullptr);
            g_lab = n;
        }
        c = g_lab;
    }
    const Labels *p = c->e[i].load(std::memory_order_acquire);
    if (p) return *p;
    Labels *n = new Labels();
    load_labels(paths[i], n->cls, n->b, n->sg);
    const Labels *expected = nullptr;
    if (c->e[i].compare_exchange_strong(expected, n, std::memory_order_acq_rel)) return *n;
    delete n;
    return *expected;
}

// labels of one image placed at (padw, padh) with size (w, h): xywhn2xyxy / xyn2xy
void place_labels(char **paths, int idx, int m, int w, int h, float padw, float padh, std::vector<Obj> &L, std::vector<Poly> &S)
{
    Labels tmp;
    const Labels &lab = get_labels(paths, idx, m, tmp);
    const std::vector<float> &cls = lab.cls;
    const std::vector<cv::Rect2f> &b = lab.b;
    const std::vector<Poly> &sg = lab.sg;
    for (size_t i = 0; i < cls.size(); ++i) {
        Obj o;
        o.cls = cls[i];
        o.x1 = w * (b[i].x - b[i].width / 2) + padw;
        o.y1 = h * (b[i].y - b[i].height / 2) + padh;
        o.x2 = w * (b[i].x + b[i].width / 2) + padw;
        o.y2 = h * (b[i].y + b[i].height / 2) + padh;
        L.push_back(o);
    }
    for (auto &s : sg) {
        Poly q;
        for (auto &p : s) q.push_back(cv::Point2f(w * p.x + padw, h * p.y + padh));
        S.push_back(q);
    }
}

void clip_all(std::vector<Obj> &L, std::vector<Poly> &S, float hi)
{
    auto c = [hi](float v) { return std::min(std::max(v, 0.f), hi); };
    for (auto &o : L) { o.x1 = c(o.x1); o.y1 = c(o.y1); o.x2 = c(o.x2); o.y2 = c(o.y2); }
    for (auto &s : S) for (auto &p : s) { p.x = c(p.x); p.y = c(p.y); }
}

float bbox_ioa_max(float b0, float b1, float b2, float b3, const std::vector<Obj> &L)   // max over labels
{
    float m = 0;
    for (auto &o : L) {
        const float iw = std::max(std::min(b2, o.x2) - std::max(b0, o.x1), 0.f);
        const float ih = std::max(std::min(b3, o.y2) - std::max(b1, o.y1), 0.f);
        const float a = (o.x2 - o.x1) * (o.y2 - o.y1) + 1e-16f;
        m = std::max(m, iw * ih / a);
    }
    return m;
}

std::vector<int> random_sample(int n, int k)    // random.sample(range(n), k)
{
    std::vector<int> v(n);
    for (int i = 0; i < n; ++i) v[i] = i;
    std::shuffle(v.begin(), v.end(), rng());
    v.resize(std::min(k, n));
    return v;
}

std::vector<cv::Point> to_int_contour(const Poly &s)   // astype(np.int32): truncation
{
    std::vector<cv::Point> c;
    for (auto &p : s) c.push_back(cv::Point((int)p.x, (int)p.y));
    return c;
}

// copy_paste(): mirrored copies of random objects (by polygon) where they occlude < 30 % of existing labels
void copy_paste(cv::Mat &img, std::vector<Obj> &L, std::vector<Poly> &S, float p)
{
    const int n = (int)S.size();
    if (!(p > 0) || !n) return;
    const int w = img.cols;
    cv::Mat im_new = cv::Mat::zeros(img.size(), img.type());
    for (int j : random_sample(n, py_round(p * n))) {
        const Obj l = L[j];
        const float b0 = w - l.x2, b1 = l.y1, b2 = w - l.x1, b3 = l.y2;
        if (bbox_ioa_max(b0, b1, b2, b3, L) < 0.30f) {
            L.push_back(Obj{ l.cls, b0, b1, b2, b3 });
            Poly m;
            for (auto &q : S[j]) m.push_back(cv::Point2f(w - q.x, q.y));
            S.push_back(m);
            std::vector<std::vector<cv::Point>> cs{ to_int_contour(S[j]) };
            cv::drawContours(im_new, cs, -1, cv::Scalar(255, 255, 255), cv::FILLED);
        }
    }
    cv::Mat result;
    cv::bitwise_and(img, im_new, result);
    cv::flip(result, result, 1);
    const size_t N = (size_t)img.total() * img.channels();
    unsigned char *d = img.data;
    const unsigned char *r = result.data;
    for (size_t i = 0; i < N; ++i) if (r[i] > 0) d[i] = r[i];
}

// YOLOv9 copy_paste()
void copy_paste_v9(cv::Mat &img, std::vector<Obj> &L, std::vector<Poly> &S, float p)
{
    const int n0 = (int)S.size();
    if (!(p > 0) || !n0) return;
    const int w = img.cols;
    std::vector<int> valid;
    for (int j = 0; j < n0; ++j) {        // ioa = bbox_ioa(boxes, labels[:, 1:5]); (ioa < 0.30).all(1)
        const Obj &l = L[j];
        const float b0 = w - l.x2, b1 = l.y1, b2 = w - l.x1, b3 = l.y2;
        bool ok = true;
        for (int k = 0; k < n0 && ok; ++k) {
            const Obj &o = L[k];
            const float iw = std::max(std::min(b2, o.x2) - std::max(b0, o.x1), 0.f);
            const float ih = std::max(std::min(b3, o.y2) - std::max(b1, o.y1), 0.f);
            ok = iw * ih / ((o.x2 - o.x1) * (o.y2 - o.y1) + 1e-7f) < 0.30f;
        }
        if (ok) valid.push_back(j);
    }
    const int n = (int)valid.size();
    if (!n) return;
    cv::Mat mask = cv::Mat::zeros(img.size(), CV_8UC1);
    for (int t : random_sample(n, py_round(p * n))) {
        const int j = valid[t];
        const Obj l = L[j];
        L.push_back(Obj{ l.cls, w - l.x2, l.y1, w - l.x1, l.y2 });
        Poly m;
        for (auto &q : S[j]) m.push_back(cv::Point2f(w - q.x, q.y));
        S.push_back(m);
        std::vector<std::vector<cv::Point>> cs{ to_int_contour(S[j]) };
        cv::drawContours(mask, cs, -1, cv::Scalar(1), cv::FILLED);
    }
    cv::Mat flipped, fmask;      // im[i] = flip(im)[i], i = flip(im_new).astype(bool)
    cv::flip(img, flipped, 1);
    cv::flip(mask, fmask, 1);
    flipped.copyTo(img, fmask);
}

// YOLOv9 Albumentations (albumentations 1.x): applied to the BGR uint8 image as the official code passes it
void albumentations_v9(cv::Mat &img)
{
    auto odd357 = []() { return 3 + 2 * randint(0, 2); };   // sample_odd_from_range(3, 7)
    if (urand() < 0.01) { const int k = odd357(); cv::blur(img, img, cv::Size(k, k)); }
    if (urand() < 0.01) { const int k = odd357(); cv::Mat t; cv::medianBlur(img, t, k); img = t; }
    if (urand() < 0.01) {
        cv::Mat g;
        cv::cvtColor(img, g, cv::COLOR_RGB2GRAY);
        cv::cvtColor(g, img, cv::COLOR_GRAY2BGR);
    }
    if (urand() < 0.01) {
        const double clip = uniform(1.0, 4.0);
        cv::Ptr<cv::CLAHE> c = cv::createCLAHE(clip, cv::Size(8, 8));
        cv::Mat lab;
        cv::cvtColor(img, lab, cv::COLOR_RGB2Lab);
        std::vector<cv::Mat> ch;
        cv::split(lab, ch);
        c->apply(ch[0], ch[0]);
        cv::merge(ch, lab);
        cv::cvtColor(lab, img, cv::COLOR_Lab2RGB);
    }
}

Poly resample_segment(const Poly &s0, int n = 1000)
{
    Poly s = s0;
    s.push_back(s0[0]);
    const int len = (int)s.size();
    Poly out(n);
    for (int i = 0; i < n; ++i) {
        const double x = (n == 1) ? 0 : (double)i * (len - 1) / (n - 1);    // np.linspace(0, len-1, n)
        int k = (int)std::floor(x);
        if (k >= len - 1) k = len - 2;
        if (k < 0) k = 0;
        const double t = (len == 1) ? 0 : x - k;
        if (len == 1) { out[i] = s[0]; continue; }
        out[i] = cv::Point2f((float)(s[k].x + (s[k + 1].x - s[k].x) * t), (float)(s[k].y + (s[k + 1].y - s[k].y) * t));
    }
    return out;
}

// random_perspective(): returns the warped image; L/S are transformed and filtered in place
cv::Mat random_perspective(const cv::Mat &img, std::vector<Obj> &L, std::vector<Poly> &S, const v7aug_params *h, int border)
{
    const int height = img.rows + border * 2, width = img.cols + border * 2;
    cv::Matx33d C = cv::Matx33d::eye(), P = cv::Matx33d::eye(), R = cv::Matx33d::eye(), Sh = cv::Matx33d::eye(), T = cv::Matx33d::eye();
    C(0, 2) = -img.cols / 2.0;
    C(1, 2) = -img.rows / 2.0;
    P(2, 0) = uniform(-h->perspective, h->perspective);
    P(2, 1) = uniform(-h->perspective, h->perspective);
    const double a = uniform(-h->degrees, h->degrees);
    const double s = uniform(1 - h->scale, (h->v9 ? 1.0 : 1.1) + h->scale);
    {   // cv2.getRotationMatrix2D(center=(0, 0), angle=a, scale=s) (inline: moved between OpenCV 4 and 5)
        const double al = s * std::cos(a * CV_PI / 180), be = s * std::sin(a * CV_PI / 180);
        R(0, 0) = al; R(0, 1) = be; R(0, 2) = 0;
        R(1, 0) = -be; R(1, 1) = al; R(1, 2) = 0;
    }
    Sh(0, 1) = std::tan(uniform(-h->shear, h->shear) * CV_PI / 180);
    Sh(1, 0) = std::tan(uniform(-h->shear, h->shear) * CV_PI / 180);
    T(0, 2) = uniform(0.5 - h->translate, 0.5 + h->translate) * width;
    T(1, 2) = uniform(0.5 - h->translate, 0.5 + h->translate) * height;
    const cv::Matx33d M = T * Sh * R * P * C;
    const bool persp = h->perspective != 0;
    cv::Mat out;
    bool changed = border != 0;
    for (int i = 0; i < 3 && !changed; ++i) for (int j = 0; j < 3; ++j) if (M(i, j) != (i == j ? 1.0 : 0.0)) changed = true;
    if (changed) {
        ProfT pt(P_WARP);
        if (persp) cv::warpPerspective(img, out, cv::Mat(M), cv::Size(width, height), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
        else cv::warpAffine(img, out, cv::Mat(M).rowRange(0, 2), cv::Size(width, height), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    } else out = img.clone();
    const size_t n = L.size();
    if (!n) return out;
    bool use_segments = false;
    for (auto &sg : S) for (auto &p : sg) if (p.x != 0 || p.y != 0) { use_segments = true; break; }
    std::vector<cv::Vec4d> nb(n, cv::Vec4d(0, 0, 0, 0));
    auto tf = [&](double x, double y, double &ox, double &oy) {
        const double X = M(0, 0) * x + M(0, 1) * y + M(0, 2), Y = M(1, 0) * x + M(1, 1) * y + M(1, 2);
        if (persp) { const double Z = M(2, 0) * x + M(2, 1) * y + M(2, 2); ox = X / Z; oy = Y / Z; }
        else { ox = X; oy = Y; }
    };
    if (use_segments) {
        for (size_t i = 0; i < n && i < S.size(); ++i) {
            const Poly rs = resample_segment(S[i]);
            double x1 = 1e300, y1 = 1e300, x2 = -1e300, y2 = -1e300;
            bool any_nonzero_x = false, any_inside = false;
            for (auto &p : rs) {
                double x, y;
                tf(p.x, p.y, x, y);
                if (x >= 0 && y >= 0 && x <= width && y <= height) {      // segment2box
                    any_inside = true;
                    if (x != 0) any_nonzero_x = true;
                    x1 = std::min(x1, x); y1 = std::min(y1, y); x2 = std::max(x2, x); y2 = std::max(y2, y);
                }
            }
            if (any_inside && any_nonzero_x) nb[i] = cv::Vec4d(x1, y1, x2, y2);
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            const double cx[4] = { L[i].x1, L[i].x2, L[i].x1, L[i].x2 }, cy[4] = { L[i].y1, L[i].y2, L[i].y2, L[i].y1 };
            double x1 = 1e300, y1 = 1e300, x2 = -1e300, y2 = -1e300;
            for (int k = 0; k < 4; ++k) {
                double x, y;
                tf(cx[k], cy[k], x, y);
                x1 = std::min(x1, x); y1 = std::min(y1, y); x2 = std::max(x2, x); y2 = std::max(y2, y);
            }
            nb[i] = cv::Vec4d(std::min(std::max(x1, 0.0), (double)width), std::min(std::max(y1, 0.0), (double)height),
                              std::min(std::max(x2, 0.0), (double)width), std::min(std::max(y2, 0.0), (double)height));
        }
    }
    const double area_thr = use_segments ? 0.01 : 0.10, eps = 1e-16, ar_thr = h->v9 ? 100 : 20;
    std::vector<Obj> keep;
    for (size_t i = 0; i < n; ++i) {     // box_candidates(box1 = targets * s, box2 = new)
        const double w1 = (L[i].x2 - L[i].x1) * s, h1 = (L[i].y2 - L[i].y1) * s;
        const double w2 = nb[i][2] - nb[i][0], h2 = nb[i][3] - nb[i][1];
        const double ar = std::max(w2 / (h2 + eps), h2 / (w2 + eps));
        if (w2 > 2 && h2 > 2 && w2 * h2 / (w1 * h1 + eps) > area_thr && ar < ar_thr)
            keep.push_back(Obj{ L[i].cls, (float)nb[i][0], (float)nb[i][1], (float)nb[i][2], (float)nb[i][3] });
    }
    L.swap(keep);
    S.clear();
    return out;
}

cv::Mat mosaic4_raw(int index, char **paths, int m, int s, std::vector<Obj> &L, std::vector<Poly> &S, bool shuffle = false)
{
    const int yc = (int)uniform(s / 2.0, 1.5 * s), xc = (int)uniform(s / 2.0, 1.5 * s);
    int idx[4] = { index, randint(0, m - 1), randint(0, m - 1), randint(0, m - 1) };
    if (shuffle) std::shuffle(idx, idx + 4, rng());     // YOLOv9: random.shuffle(indices)
    cv::Mat img4(s * 2, s * 2, CV_8UC3, cv::Scalar(114, 114, 114));
    for (int i = 0; i < 4; ++i) {
        cv::Mat img = load_image(paths, idx[i], m, s, g_hp);
        const int h = img.rows, w = img.cols;
        int x1a, y1a, x2a, y2a, x1b, y1b, x2b, y2b;
        if (i == 0) { x1a = std::max(xc - w, 0); y1a = std::max(yc - h, 0); x2a = xc; y2a = yc;
                      x1b = w - (x2a - x1a); y1b = h - (y2a - y1a); x2b = w; y2b = h; }
        else if (i == 1) { x1a = xc; y1a = std::max(yc - h, 0); x2a = std::min(xc + w, s * 2); y2a = yc;
                           x1b = 0; y1b = h - (y2a - y1a); x2b = std::min(w, x2a - x1a); y2b = h; }
        else if (i == 2) { x1a = std::max(xc - w, 0); y1a = yc; x2a = xc; y2a = std::min(s * 2, yc + h);
                           x1b = w - (x2a - x1a); y1b = 0; x2b = w; y2b = std::min(y2a - y1a, h); }
        else { x1a = xc; y1a = yc; x2a = std::min(xc + w, s * 2); y2a = std::min(s * 2, yc + h);
               x1b = 0; y1b = 0; x2b = std::min(w, x2a - x1a); y2b = std::min(y2a - y1a, h); }
        if (x2a > x1a && y2a > y1a)
            img(cv::Rect(x1b, y1b, x2b - x1b, y2b - y1b)).copyTo(img4(cv::Rect(x1a, y1a, x2a - x1a, y2a - y1a)));
        place_labels(paths, idx[i], m, w, h, (float)(x1a - x1b), (float)(y1a - y1b), L, S);
    }
    clip_all(L, S, 2.f * s);
    return img4;
}

cv::Mat load_mosaic(int index, char **paths, int m, int s, const v7aug_params *h, std::vector<Obj> &L)
{
    std::vector<Poly> S;
    cv::Mat img4 = mosaic4_raw(index, paths, m, s, L, S, h->v9 != 0);
    if (h->v9) copy_paste_v9(img4, L, S, h->copy_paste);
    else copy_paste(img4, L, S, h->copy_paste);
    return random_perspective(img4, L, S, h, -s / 2);
}

cv::Mat load_mosaic9(int index, char **paths, int m, int s, const v7aug_params *h, std::vector<Obj> &L)
{
    std::vector<Poly> S;
    cv::Mat img9(s * 3, s * 3, CV_8UC3, cv::Scalar(114, 114, 114));
    int h0 = 0, w0 = 0, hp = 0, wp = 0;
    for (int i = 0; i < 9; ++i) {
        const int id = i == 0 ? index : randint(0, m - 1);
        cv::Mat img = load_image(paths, id, m, s, g_hp);
        const int hh = img.rows, ww = img.cols;
        int c[4];
        if (i == 0) { h0 = hh; w0 = ww; c[0] = s; c[1] = s; c[2] = s + ww; c[3] = s + hh; }
        else if (i == 1) { c[0] = s; c[1] = s - hh; c[2] = s + ww; c[3] = s; }
        else if (i == 2) { c[0] = s + wp; c[1] = s - hh; c[2] = s + wp + ww; c[3] = s; }
        else if (i == 3) { c[0] = s + w0; c[1] = s; c[2] = s + w0 + ww; c[3] = s + hh; }
        else if (i == 4) { c[0] = s + w0; c[1] = s + hp; c[2] = s + w0 + ww; c[3] = s + hp + hh; }
        else if (i == 5) { c[0] = s + w0 - ww; c[1] = s + h0; c[2] = s + w0; c[3] = s + h0 + hh; }
        else if (i == 6) { c[0] = s + w0 - wp - ww; c[1] = s + h0; c[2] = s + w0 - wp; c[3] = s + h0 + hh; }
        else if (i == 7) { c[0] = s - ww; c[1] = s + h0 - hh; c[2] = s; c[3] = s + h0; }
        else { c[0] = s - ww; c[1] = s + h0 - hp - hh; c[2] = s; c[3] = s + h0 - hp; }
        const int padx = c[0], pady = c[1];
        const int x1 = std::max(c[0], 0), y1 = std::max(c[1], 0);
        const int x2 = std::min(std::max(c[2], 0), 3 * s), y2 = std::min(std::max(c[3], 0), 3 * s);
        place_labels(paths, id, m, ww, hh, (float)padx, (float)pady, L, S);
        const int sw = std::min(x2 - x1, ww - (x1 - padx)), sh = std::min(y2 - y1, hh - (y1 - pady));
        if (sw > 0 && sh > 0) img(cv::Rect(x1 - padx, y1 - pady, sw, sh)).copyTo(img9(cv::Rect(x1, y1, sw, sh)));
        hp = hh; wp = ww;
    }
    const int yc = (int)uniform(0, s), xc = (int)uniform(0, s);
    cv::Mat crop = img9(cv::Rect(xc, yc, 2 * s, 2 * s)).clone();
    for (auto &o : L) { o.x1 -= xc; o.x2 -= xc; o.y1 -= yc; o.y2 -= yc; }
    for (auto &sg : S) for (auto &p : sg) { p.x -= xc; p.y -= yc; }
    clip_all(L, S, 2.f * s);
    copy_paste(crop, L, S, h->copy_paste);
    return random_perspective(crop, L, S, h, -s / 2);
}

cv::Mat any_mosaic(int index, char **paths, int m, int s, const v7aug_params *h, std::vector<Obj> &L)
{
    return (urand() < 1.0 - h->mosaic9) ? load_mosaic(index, paths, m, s, h, L) : load_mosaic9(index, paths, m, s, h, L);
}

// load_samples() + sample_segments(probability=0.5)
void load_samples(int index, char **paths, int m, int s, std::vector<Sample> &out)
{
    std::vector<Obj> L;
    std::vector<Poly> S;
    cv::Mat img4 = mosaic4_raw(index, paths, m, s, L, S);
    const int n = (int)S.size();
    if (!n) return;
    const int W = img4.cols, H = img4.rows;
    for (int j : random_sample(n, py_round(0.5 * n))) {
        const Obj &l = L[j];
        const int b0 = std::min(std::max((int)l.x1, 0), W - 1), b1 = std::min(std::max((int)l.y1, 0), H - 1);
        const int b2 = std::min(std::max((int)l.x2, 0), W - 1), b3 = std::min(std::max((int)l.y2, 0), H - 1);
        if (b2 <= b0 || b3 <= b1) continue;
        const cv::Rect roi(b0, b1, b2 - b0, b3 - b1);
        cv::Mat mask = cv::Mat::zeros(roi.size(), CV_8UC3);      // = full-size mask cropped to the box
        std::vector<std::vector<cv::Point>> cs{ to_int_contour(S[j]) };
        cv::drawContours(mask, cs, -1, cv::Scalar(255, 255, 255), cv::FILLED, cv::LINE_8, cv::noArray(), INT_MAX, cv::Point(-b0, -b1));
        cv::Mat crop = img4(roi), res, simg = mask.clone();
        cv::bitwise_and(crop, mask, res);
        const size_t N = res.total() * 3;
        for (size_t i = 0; i < N; ++i) if (res.data[i] > 0) simg.data[i] = res.data[i];
        out.push_back(Sample{ l.cls, simg, mask });
    }
}

void pastein(cv::Mat &image, std::vector<Obj> &L, const std::vector<Sample> &smp)
{
    const int h = image.rows, w = image.cols;
    static const float scales[] = { .75f, .75f, .5f, .5f, .5f, .5f, .25f, .25f, .25f, .25f, .125f, .125f, .125f, .125f,
                                    .0625f, .0625f, .0625f, .0625f, .0625f, .0625f };
    for (float sc : scales) {
        if (urand() < 0.2) continue;
        const int mask_h = randint(1, (int)(h * sc)), mask_w = randint(1, (int)(w * sc));
        const int xmin = std::max(0, randint(0, w) - mask_w / 2), ymin = std::max(0, randint(0, h) - mask_h / 2);
        const int xmax = std::min(w, xmin + mask_w), ymax = std::min(h, ymin + mask_h);
        const float ioa = L.empty() ? 0.f : bbox_ioa_max((float)xmin, (float)ymin, (float)xmax, (float)ymax, L);
        if (ioa < 0.30f && !smp.empty() && xmax > xmin + 20 && ymax > ymin + 20) {
            const Sample &sp = smp[randint(0, (int)smp.size() - 1)];
            const int hs = sp.img.rows, ws = sp.img.cols;
            const double r = std::min((double)(ymax - ymin) / hs, (double)(xmax - xmin) / ws);
            const int r_w = (int)(ws * r), r_h = (int)(hs * r);
            if (r_w > 10 && r_h > 10) {
                cv::Mat rm, ri;
                cv::resize(sp.mask, rm, cv::Size(r_w, r_h));
                cv::resize(sp.img, ri, cv::Size(r_w, r_h));
                const size_t N = (size_t)r_w * r_h * 3;
                size_t cnt = 0;
                for (size_t i = 0; i < N; ++i) cnt += rm.data[i] > 0;
                if (cnt > 60) {
                    cv::Mat crop = image(cv::Rect(xmin, ymin, r_w, r_h));
                    for (int y = 0; y < r_h; ++y) {
                        unsigned char *d = crop.ptr<unsigned char>(y);
                        const unsigned char *mm = rm.ptr<unsigned char>(y), *ii = ri.ptr<unsigned char>(y);
                        for (int k = 0; k < r_w * 3; ++k) if (mm[k] > 0) d[k] = ii[k];
                    }
                    L.push_back(Obj{ sp.cls, (float)xmin, (float)ymin, (float)(xmin + r_w), (float)(ymin + r_h) });
                }
            }
        }
    }
}

void augment_hsv(cv::Mat &img, float hg, float sg, float vg)
{
    const double r0 = uniform(-1, 1) * hg + 1, r1 = uniform(-1, 1) * sg + 1, r2 = uniform(-1, 1) * vg + 1;
    ProfT pt(P_HSV);
    cv::Mat hsv;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);
    unsigned char lh[256], ls[256], lv[256];
    for (int x = 0; x < 256; ++x) {
        lh[x] = (unsigned char)(long long)std::fmod(x * r0, 180.0);
        ls[x] = (unsigned char)(int)std::min(std::max(x * r1, 0.0), 255.0);
        lv[x] = (unsigned char)(int)std::min(std::max(x * r2, 0.0), 255.0);
    }
    const size_t N = hsv.total();
    unsigned char *p = hsv.data;
    for (size_t i = 0; i < N; ++i, p += 3) { p[0] = lh[p[0]]; p[1] = ls[p[1]]; p[2] = lv[p[2]]; }
    cv::cvtColor(hsv, img, cv::COLOR_HSV2BGR);
}

// one training sample (__getitem__)
cv::Mat get_item(int index, char **paths, int m, int s, const v7aug_params *h, std::vector<Obj> &L)
{
    cv::Mat img;
    L.clear();
    if (!h->mosaic_closed && urand() < h->mosaic) {
        img = any_mosaic(index, paths, m, s, h, L);
        if (urand() < h->mixup) {
            std::vector<Obj> L2;
            cv::Mat img2 = any_mosaic(randint(0, m - 1), paths, m, s, h, L2);
            const double r = beta_sym(h->v9 ? 32.0 : 8.0);
            ProfT pt(P_MIXUP);
            const size_t N = img.total() * 3;
            for (size_t i = 0; i < N; ++i) img.data[i] = (unsigned char)(img.data[i] * r + img2.data[i] * (1 - r));
            L.insert(L.end(), L2.begin(), L2.end());
        }
    } else {     // letterbox to s x s (scaleup) + random_perspective without border
        cv::Mat im = load_image(paths, index, m, s, h);
        const int w = im.cols, hh = im.rows;
        const double r = std::min((double)s / hh, (double)s / w);
        const int nw = (int)std::lround(w * r), nh = (int)std::lround(hh * r);
        const double dw = (s - nw) / 2.0, dh = (s - nh) / 2.0;
        if (nw != w || nh != hh) cv::resize(im, im, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
        const int top = (int)std::lround(dh - 0.1), left = (int)std::lround(dw - 0.1);
        cv::copyMakeBorder(im, im, top, (int)std::lround(dh + 0.1), left, (int)std::lround(dw + 0.1), cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
        std::vector<Poly> S;
        place_labels(paths, index, m, (int)(r * w), (int)(r * hh), (float)dw, (float)dh, L, S);
        S.clear();   // official: random_perspective(img, labels) without segments in this branch
        img = random_perspective(im, L, S, h, 0);
    }
    if (h->albumentations) albumentations_v9(img);
    augment_hsv(img, h->hsv_h, h->hsv_s, h->hsv_v);
    if (urand() < h->paste_in) {
        std::vector<Sample> smp;
        while (smp.size() < 30) {
            load_samples(randint(0, m - 1), paths, m, s, smp);
            if (smp.empty()) break;
        }
        pastein(img, L, smp);
    }
    return img;
}

}  // namespace

extern "C" void v7aug_prof_report(void)
{
    const long long n = g_prof_n.load();
    if (!prof_on() || !n) return;
    fprintf(stderr, "v7aug profile over %lld samples (ms per sample, summed over threads):", n);
    for (int k = 0; k < P_N; ++k) fprintf(stderr, " %s %.2f", P_NAME[k], 1e-6 * g_prof[k].load() / n);
    fprintf(stderr, "\n");
}

namespace {
struct SharedBatch { data d; std::atomic<int> next{0}; };

// sample i of batch d (rows of d.X / d.y)
void make_sample(data &d, int i, char **paths, int m, int w, int h, int boxes, int truth_size, int classes, const v7aug_params *hp)
{
    {
        std::vector<Obj> L;
        ProfT pt_total(P_TOTAL);
        cv::Mat img = get_item(next_index(m), paths, m, w, hp, L);
        // xyxy -> normalised xywh; flips
        const bool ud = urand() < hp->flipud, lr = urand() < hp->fliplr;
        if (ud) cv::flip(img, img, 0);
        if (lr) cv::flip(img, img, 1);
        float *X = (float *)xcalloc((size_t)d.X.cols, sizeof(float));
        const int HW = w * h;
        ProfT pt_f(P_FLOAT);
        if (prof_on()) ++g_prof_n;
        for (int y = 0; y < h; ++y) {
            const unsigned char *p = img.ptr<unsigned char>(y);
            for (int x = 0; x < w; ++x) {        // BGR -> RGB planes
                X[0 * HW + y * w + x] = p[3 * x + 2] / 255.f;
                X[1 * HW + y * w + x] = p[3 * x + 1] / 255.f;
                X[2 * HW + y * w + x] = p[3 * x + 0] / 255.f;
            }
        }
        d.X.vals[i] = X;
        int k = 0;
        if (hp->v9) {   // xyxy2xywhn(clip=True, eps=1E-3): clip_boxes to (w - eps, h - eps)
            const float wx = img.cols - 1e-3f, hy = img.rows - 1e-3f;
            for (auto &o : L) {
                o.x1 = std::min(std::max(o.x1, 0.f), wx); o.x2 = std::min(std::max(o.x2, 0.f), wx);
                o.y1 = std::min(std::max(o.y1, 0.f), hy); o.y2 = std::min(std::max(o.y2, 0.f), hy);
            }
        }
        for (auto &o : L) {
            if (k >= boxes) break;
            const int c = (int)o.cls;
            if (c < 0 || c >= classes) continue;
            float bx = (o.x1 + o.x2) / 2 / img.cols, by = (o.y1 + o.y2) / 2 / img.rows;
            const float bw = (o.x2 - o.x1) / img.cols, bh = (o.y2 - o.y1) / img.rows;
            if (ud) by = 1 - by;
            if (lr) bx = 1 - bx;
            if (!(bw > 0 && bh > 0) || bx == 0) continue;     // darknet truth: x == 0 terminates the list
            float *t = d.y.vals[i] + k * truth_size;
            t[0] = bx; t[1] = by; t[2] = bw; t[3] = bh; t[4] = (float)c;
            if (truth_size > 5) t[5] = 0;
            ++k;
        }
    }
}
}  // namespace

extern "C" data load_data_yolov7(int n, char **paths, int m, int w, int h, int boxes, int truth_size, int classes, const v7aug_params *hp)
{
    if (w != h) error("yolov7_aug: the network must be square (width == height)", DARKNET_LOC);
    data d = { 0 };
    g_hp = hp;
    d.shallow = 0;
    d.X.rows = n;
    d.X.vals = (float **)xcalloc(n, sizeof(float *));
    d.X.cols = h * w * 3;
    d.y = make_matrix(n, truth_size * boxes);
    for (int i = 0; i < n; ++i) make_sample(d, i, paths, m, w, h, boxes, truth_size, classes, hp);
    return d;
}

extern "C" void *v7_shared_batch_new(int n, int w, int h, int boxes, int truth_size)
{
    SharedBatch *b = new SharedBatch();
    b->d.shallow = 0;
    b->d.X.rows = n;
    b->d.X.vals = (float **)xcalloc(n, sizeof(float *));
    b->d.X.cols = h * w * 3;
    b->d.y = make_matrix(n, truth_size * boxes);
    return b;
}

extern "C" void load_data_yolov7_shared(void *shared, char **paths, int m, int w, int h, int boxes, int truth_size, int classes, const v7aug_params *hp)
{
    if (w != h) error("yolov7_aug: the network must be square (width == height)", DARKNET_LOC);
    SharedBatch *b = (SharedBatch *)shared;
    g_hp = hp;
    for (int i; (i = b->next++) < b->d.X.rows;) make_sample(b->d, i, paths, m, w, h, boxes, truth_size, classes, hp);
}

extern "C" data v7_shared_batch_take(void *shared)
{
    SharedBatch *b = (SharedBatch *)shared;
    data d = b->d;
    delete b;
    return d;
}

extern "C" int v7_label_boxes(const char *img_path, float **rows)   // per-epoch test labels (yolov7_test.c)
{
    std::vector<float> cls;
    std::vector<cv::Rect2f> b;
    std::vector<Poly> sg;
    load_labels(img_path, cls, b, sg);
    *rows = (float *)xcalloc(cls.size() ? cls.size() * 5 : 1, sizeof(float));
    for (size_t k = 0; k < cls.size(); ++k) {
        float *r = *rows + 5 * k;
        r[0] = cls[k]; r[1] = b[k].x; r[2] = b[k].y; r[3] = b[k].width; r[4] = b[k].height;
    }
    return (int)cls.size();
}

// test hook (tools_upgrade/yolov9_aug_check.py, ctypes): copy_paste (v9 = 0: YOLOv7, 1: YOLOv9) on a BGR uint8 image
// with labels lab[n x 5] (cls x1 y1 x2 y2 pixels) and polygons (seg_n[i] points each, seg_xy flat x y); out_lab receives
// up to max_out rows; returns the number of labels after copy_paste
extern "C" int v7aug_test_copy_paste(unsigned char *bgr, int h, int w, const float *lab, int n, const int *seg_n,
                                     const float *seg_xy, float p, int v9, float *out_lab, int max_out)
{
    cv::Mat img(h, w, CV_8UC3, bgr);
    std::vector<Obj> L;
    std::vector<Poly> S;
    for (int i = 0, o = 0; i < n; ++i) {
        L.push_back(Obj{ lab[5 * i], lab[5 * i + 1], lab[5 * i + 2], lab[5 * i + 3], lab[5 * i + 4] });
        Poly q;
        for (int k = 0; k < seg_n[i]; ++k, o += 2) q.push_back(cv::Point2f(seg_xy[o], seg_xy[o + 1]));
        S.push_back(q);
    }
    if (v9) copy_paste_v9(img, L, S, p);
    else copy_paste(img, L, S, p);
    for (int i = 0; i < (int)L.size() && i < max_out; ++i) {
        float *r = out_lab + 5 * i;
        r[0] = L[i].cls; r[1] = L[i].x1; r[2] = L[i].y1; r[3] = L[i].x2; r[4] = L[i].y2;
    }
    return (int)L.size();
}

#else   // !OPENCV
#include "darknet.h"
#include "data.h"
#include "utils.h"
extern "C" data load_data_yolov7(int n, char **paths, int m, int w, int h, int boxes, int truth_size, int classes, const v7aug_params *hp)
{
    (void)n; (void)paths; (void)m; (void)w; (void)h; (void)boxes; (void)truth_size; (void)classes; (void)hp;
    error("yolov7_aug=1 needs an OpenCV build", DARKNET_LOC);
    data d = { 0 };
    return d;
}
extern "C" void v7aug_prof_report(void) {}
extern "C" void *v7_shared_batch_new(int n, int w, int h, int boxes, int truth_size) { (void)n; (void)w; (void)h; (void)boxes; (void)truth_size; return NULL; }
extern "C" void load_data_yolov7_shared(void *shared, char **paths, int m, int w, int h, int boxes, int truth_size, int classes, const v7aug_params *hp)
{ (void)shared; (void)paths; (void)m; (void)w; (void)h; (void)boxes; (void)truth_size; (void)classes; (void)hp; error("yolov7_aug=1 needs an OpenCV build", DARKNET_LOC); }
extern "C" data v7_shared_batch_take(void *shared) { (void)shared; data d = { 0 }; return d; }
extern "C" int v7_label_boxes(const char *img_path, float **rows) { (void)img_path; *rows = NULL; return 0; }
#endif
