#ifndef DN_FLOAT_H
#define DN_FLOAT_H
/* NaN / Inf tests on the bit pattern. The C isnan()/isinf() (and x != x) are folded to
   "false" by -ffast-math / -ffinite-math-only and MSVC /fp:fast, which would silently disable darknet's NaN
   handling (fix_nan_and_inf, the yolo/gaussian delta guards, ...). These work under any flags. */
#include <stdint.h>
#include <string.h>
static inline int dn_isnan(float x) { uint32_t u; memcpy(&u, &x, sizeof(u)); return (u & 0x7fffffffu) > 0x7f800000u; }
static inline int dn_isinf(float x) { uint32_t u; memcpy(&u, &x, sizeof(u)); return (u & 0x7fffffffu) == 0x7f800000u; }
#endif
