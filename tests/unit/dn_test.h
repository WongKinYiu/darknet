/* dn_test.h - minimal header-only unit test framework for darknet (C11/C17/C23, GCC/Clang/MSVC).
 *
 *   DN_TEST(name) { DN_CHECK(cond); DN_NEAR(a, b, rtol, atol); }
 *   int main(int argc, char **argv) { return dn_run_all(argc, argv); }
 *
 * Tests self-register through a static table built by DN_TEST_LIST (no constructors,
 * so it works the same on MSVC). Usage of the generated runner:
 *   test_x [substring]      run tests whose name contains substring
 *   test_x --list           list tests
 * Exit code = number of failed tests (0 = all passed). Expected failures (e.g. of a
 * build against upstream darknet) are declared with DN_XFAIL_IF(cond, "reason") inside a test.
 */
#ifndef DN_TEST_H
#define DN_TEST_H
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const char *name; void (*fn)(void); } dn_test_case;

static int dn_cur_failed, dn_cur_checks, dn_cur_xfail;
static const char *dn_cur_xfail_reason;

#define DN_FAILF(...) do { dn_cur_failed++; if (dn_cur_failed <= 5) { \
    fprintf(stderr, "    %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } } while (0)

#define DN_CHECK(c) do { dn_cur_checks++; if (!(c)) DN_FAILF("check failed: %s", #c); } while (0)

#define DN_NEAR(a, b, rtol, atol) do { double dn_a_ = (double)(a), dn_b_ = (double)(b); dn_cur_checks++; \
    if (!(fabs(dn_a_ - dn_b_) <= (atol) + (rtol) * fmax(fabs(dn_a_), fabs(dn_b_))) || dn_a_ != dn_a_ || dn_b_ != dn_b_) \
        DN_FAILF("%s = %.9g, %s = %.9g (|d|=%.3g)", #a, dn_a_, #b, dn_b_, fabs(dn_a_ - dn_b_)); } while (0)

/* compare arrays; reports the worst element */
static int dn_array_near(const float *a, const double *ref, size_t n, double rtol, double atol, size_t *worst)
{
    size_t i; double ws = -1; int bad = 0;
    for (i = 0; i < n; ++i) {
        double d = fabs((double)a[i] - ref[i]), tol = atol + rtol * fmax(fabs((double)a[i]), fabs(ref[i]));
        double s = d / (tol > 0 ? tol : 1e-300);
        if (a[i] != a[i] || d > tol) bad = 1;
        if (s > ws) { ws = s; *worst = i; }
    }
    return !bad;
}
#define DN_ARRAY_NEAR(a, ref, n, rtol, atol) do { size_t dn_w_ = 0; dn_cur_checks++; \
    if (!dn_array_near((a), (ref), (n), (rtol), (atol), &dn_w_)) \
        DN_FAILF("%s[%zu] = %.9g vs ref %.9g (n=%zu)", #a, dn_w_, (double)(a)[dn_w_], (ref)[dn_w_], (size_t)(n)); } while (0)

/* inside a test: mark it as an expected failure when cond holds (e.g. DN_IS_BASELINE) */
#define DN_XFAIL_IF(cond, reason) do { if (cond) { dn_cur_xfail = 1; dn_cur_xfail_reason = (reason); } } while (0)

#define DN_TEST(name) static void dn_test_##name(void)
#define DN_CASE(name) { #name, dn_test_##name }

static int dn_run_list(const dn_test_case *t, size_t n, int argc, char **argv)
{
    size_t i; int failed = 0, passed = 0, xf = 0, xp = 0;
    const char *filter = (argc > 1 && strcmp(argv[1], "--list")) ? argv[1] : NULL;
    if (argc > 1 && !strcmp(argv[1], "--list")) { for (i = 0; i < n; ++i) puts(t[i].name); return 0; }
    for (i = 0; i < n; ++i) {
        if (filter && !strstr(t[i].name, filter)) continue;
        dn_cur_failed = dn_cur_checks = dn_cur_xfail = 0; dn_cur_xfail_reason = NULL;
        t[i].fn();
        if (dn_cur_xfail) {
            if (dn_cur_failed) { xf++; printf("XFAIL %-44s (%s)\n", t[i].name, dn_cur_xfail_reason); }
            else { xp++; failed++; printf("XPASS %-44s (expected failure did not happen: %s)\n", t[i].name, dn_cur_xfail_reason); }
        } else if (dn_cur_failed) { failed++; printf("FAIL  %-44s %d/%d checks failed\n", t[i].name, dn_cur_failed, dn_cur_checks); }
        else { passed++; printf("ok    %-44s %d checks\n", t[i].name, dn_cur_checks); }
        fflush(stdout);
    }
    printf("== %d passed, %d failed, %d xfail, %d xpass\n", passed, failed - xp, xf, xp);
    return failed;
}
#define DN_RUN(list) dn_run_list(list, sizeof(list) / sizeof(list[0]), argc, argv)

/* portable PRNG for test data (same values on every OS / libc) */
static unsigned long long dn_rng = 88172645463325252ULL;
static double dn_urand(double lo, double hi)
{
    dn_rng ^= dn_rng << 13; dn_rng ^= dn_rng >> 7; dn_rng ^= dn_rng << 17;
    return lo + (hi - lo) * (double)(dn_rng >> 11) * (1.0 / 9007199254740992.0);
}

/* Build-kind detection: tests compiled against unmodified upstream darknet sources define DN_BASELINE. */
#ifdef DN_BASELINE
#define DN_IS_BASELINE 1
#else
#define DN_IS_BASELINE 0
#endif
#endif /* DN_TEST_H */
