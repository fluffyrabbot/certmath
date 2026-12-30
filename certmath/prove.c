// Compare one function with libm on every float, and fingerprint its output.
//   prove FUNCTION FIRST_CHUNK CHUNKS STEP
// Prints "digest CHUNK HEX", "bad X GOT WANT" and "near X GOT". A near case is one where
// the double-precision screening interval straddles a binary32 rounding boundary; prove.py
// settles every near case in exact rationals or multi-precision arithmetic.
#define _GNU_SOURCE
#define _DARWIN_C_SOURCE
#define _REENTRANT
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "certmath.h"

_Static_assert(sizeof(float) == 4 && sizeof(double) == 8 && FLT_RADIX == 2, "IEEE binary32/binary64 required");
_Static_assert(FLT_MANT_DIG == 24 && FLT_MIN_EXP == -125 && FLT_MAX_EXP == 128, "float must be IEEE binary32");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MIN_EXP == -1021 && DBL_MAX_EXP == 1024, "double must be IEEE binary64");
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "prove.c needs float and double evaluated in their own precision (FLT_EVAL_METHOD == 0)"
#endif
#ifdef __FAST_MATH__
#error "prove.c must not be compiled with -ffast-math"
#endif

static const double CERTMATH_PI = 3.14159265358979323846264338327950288;
static const double CERTMATH_SQRT1_2 = 0.707106781186547524400844362104849039;
static const double CERTMATH_2_SQRTPI = 1.12837916709551257389615890312154517;
// Exact binary64 tail: (1 / sqrt(2)) - CERTMATH_SQRT1_2.
static const double CERTMATH_SQRT1_2_LO = -4.833646656726457e-17;

enum { RES_PASS = 0, RES_BAD = 1, RES_NEAR = 2 };

static uint32_t bits(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }
static float value(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }

static double safe_lgamma(double x) {
    int sign = 0;
    return lgamma_r(x, &sign);
}

// Straight segments: (24-bit mantissa) * 323 or 25 fits in <=33 bits (exact in binary64).
// Any exact binary32 midpoint requires 25|m (resp. 323|m), making the quotient exact in binary64;
// non-multiples stay >= 1/400 (resp. 1/646) f32-ULP from any midpoint (>> 2^-29 binary64 rounding),
// so single binary64 division cannot double-round to binary32. The 1/400 is attained, at 0x32465d4d.
static double encode(double x, bool *exact) {
    const double a = fabs(x);
    *exact = a <= 0.0031308;
    return copysign(*exact ? a * 323.0 / 25.0 : 1.055 * pow(a, 5.0 / 12.0) - 0.055, x);
}
static double decode(double x, bool *exact) {
    const double a = fabs(x);
    *exact = a <= 0.04045;
    return copysign(*exact ? a * 25.0 / 323.0 : pow((a + 0.055) / 1.055, 2.4), x);
}

// Folding x to within a quarter first is exact, so only one rounding of pi*f comes before sin/cos.
static double sinpi_(double x) {
    const double rem = remainder(x, 2.0);
    const double r = fabs(rem), f = r > 0.5 ? 1.0 - r : r, s = signbit(rem) ? -1.0 : 1.0;
    return f == 0.0 ? copysign(0.0, x) : s * (f <= 0.25 ? sin(CERTMATH_PI * f) : cos(CERTMATH_PI * (0.5 - f)));
}
static double cospi_(double x) {
    const double r = fabs(remainder(x, 2.0)), f = r > 0.5 ? 1.0 - r : r;
    const double c = f <= 0.25 ? cos(CERTMATH_PI * f) : sin(CERTMATH_PI * (0.5 - f));
    return r > 0.5 ? -c : c;
}

// Exact binary64 boundaries [m_lo, m_hi] of the binary32 rounding cell containing finite float yf.
static void cell_bounds(float yf, double *m_lo, double *m_hi) {
    const float prev = nextafterf(yf, -INFINITY);
    const float next = nextafterf(yf, INFINITY);
    const double half_max_ulp = 0.5 * (double)ldexpf(1.0f, 104);
    *m_lo = isfinite(prev) ? 0.5 * ((double)prev + (double)yf) : -(double)FLT_MAX - half_max_ulp;
    *m_hi = isfinite(next) ? 0.5 * ((double)yf + (double)next) : (double)FLT_MAX + half_max_ulp;
}

// Monotonic forward-interval containment: given F(m_lo) and F(m_hi) with relative error <= rel_err,
// PASS only when target lies strictly inside the inner shrunken interval, BAD when strictly outside
// the outer expanded interval, and NEAR otherwise (no sentinels, no Taylor fixed points).
static int forward_interval_check(double target, double f_lo, double f_hi, double rel_err, bool increasing) {
    const double small = increasing ? f_lo : f_hi;
    const double large = increasing ? f_hi : f_lo;
    const double es = fabs(small) * rel_err;
    const double el = fabs(large) * rel_err;
    const double s_lo = nextafter(nextafter(small - es, -INFINITY), -INFINITY);
    const double s_hi = nextafter(nextafter(small + es, INFINITY), INFINITY);
    const double l_lo = nextafter(nextafter(large - el, -INFINITY), -INFINITY);
    const double l_hi = nextafter(nextafter(large + el, INFINITY), INFINITY);
    if (target > s_hi && target < l_lo) return RES_PASS;
    if (target < s_lo || target > l_hi) return RES_BAD;
    return RES_NEAR;
}

static double erf_over_sqrt2(double t) {
    const double u = t * CERTMATH_SQRT1_2;
    const double rest = fma(t, CERTMATH_SQRT1_2, -u) + t * CERTMATH_SQRT1_2_LO;
    return erf(u) + CERTMATH_2_SQRTPI * exp(-u * u) * rest;
}

static double erfc_over_sqrt2(double t) {
    const double u = t * CERTMATH_SQRT1_2;
    const double rest = fma(t, CERTMATH_SQRT1_2, -u) + t * CERTMATH_SQRT1_2_LO;
    return erfc(u) - CERTMATH_2_SQRTPI * exp(-u * u) * rest;
}

static int screen_erfinv(uint32_t x, uint32_t y, uint32_t *want) {
    const double v = value(x), a = fabs(v);
    if (!(a <= 1.0)) { *want = 0x7fc00000u; return y == *want ? RES_PASS : RES_BAD; }
    if (a == 1.0) { *want = (x & 0x80000000u) | 0x7f800000u; return y == *want ? RES_PASS : RES_BAD; }
    if (a == 0.0) { *want = x; return y == *want ? RES_PASS : RES_BAD; }
    if ((y & 0x80000000u) != (x & 0x80000000u)) { *want = 0u; return RES_BAD; }
    const float ay = value(y & 0x7fffffffu);
    if (!isfinite(ay) || ay == 0.0f || ay >= 6.0f) { *want = 0u; return RES_BAD; }
    double m_lo, m_hi;
    cell_bounds(ay, &m_lo, &m_hi);
    *want = 0u;
    if (a < 0.5) {
        return forward_interval_check(a, erf(m_lo), erf(m_hi), 0x1p-43, true);
    }
    return forward_interval_check(1.0 - a, erfc(m_lo), erfc(m_hi), 0x1p-43, false);
}

static int screen_ndtri(uint32_t x, uint32_t y, uint32_t *want) {
    const double p = value(x);
    if (!(p >= 0.0 && p <= 1.0)) { *want = 0x7fc00000u; return y == *want ? RES_PASS : RES_BAD; }
    if (p == 0.0) { *want = 0xff800000u; return y == *want ? RES_PASS : RES_BAD; }
    if (p == 1.0) { *want = 0x7f800000u; return y == *want ? RES_PASS : RES_BAD; }
    if (p == 0.5) { *want = 0x00000000u; return y == *want ? RES_PASS : RES_BAD; }
    const bool neg = p < 0.5;
    if (((y & 0x80000000u) != 0u) != neg) { *want = 0u; return RES_BAD; }
    const float s = value(y & 0x7fffffffu);
    if (!isfinite(s) || s == 0.0f || s >= 16.0f) { *want = 0u; return RES_BAD; }
    const double q = neg ? p : 1.0 - p;
    double m_lo, m_hi;
    cell_bounds(s, &m_lo, &m_hi);
    *want = 0u;
    if (q > 0.25) {
        return forward_interval_check(1.0 - 2.0 * q, erf_over_sqrt2(m_lo), erf_over_sqrt2(m_hi), 0x1p-41, true);
    }
    return forward_interval_check(2.0 * q, erfc_over_sqrt2(m_lo), erfc_over_sqrt2(m_hi), 0x1p-40, false);
}

static int screen_lambert_w0(uint32_t x, uint32_t y, uint32_t *want) {
    const double v = value(x);
    if (v == 0.0) { *want = x; return y == *want ? RES_PASS : RES_BAD; }
    if (v == INFINITY) { *want = 0x7f800000u; return y == *want ? RES_PASS : RES_BAD; }
    if (!(v > -0.36787944117144233)) { *want = 0x7fc00000u; return y == *want ? RES_PASS : RES_BAD; }
    const float wf = value(y);
    if (v > 0.0) {
        if (!isfinite(wf) || wf <= 0.0f || wf >= 100.0f) { *want = 0u; return RES_BAD; }
    } else {
        if (!isfinite(wf) || wf >= 0.0f || wf <= -1.0f) { *want = 0u; return RES_BAD; }
    }
    double m_lo, m_hi;
    cell_bounds(wf, &m_lo, &m_hi);
    if (m_lo < -1.0) m_lo = -1.0;
    *want = 0u;
    return forward_interval_check(v, m_lo * exp(m_lo), m_hi * exp(m_hi), 0x1p-42, true);
}

// So close to zero, x times a step is x/2 plus a little. Half of x can be a tie, so keep the little.
static double gate(double x, double step, bool *exact) {
    *exact = fabs(x) < 0x1p-60 && x != 0.0;
    return *exact ? nextafter(x / 2.0, INFINITY) : x == -INFINITY ? -0.0 : x * step;
}
// The probability below x. The rounding error of x / sqrt(2) would grow in the tail, so put it back.
static double normal(double x) {
    const double u = -x * CERTMATH_SQRT1_2;
    const double rest = fma(-x, CERTMATH_SQRT1_2, -u) - x * CERTMATH_SQRT1_2_LO;
    return isinf(x) ? (x > 0.0 ? 1.0 : 0.0) : (erfc(u) - CERTMATH_2_SQRTPI * exp(-u * u) * rest) / 2.0;
}

// Where a function crosses zero between floats, its double has an absolute error as well: `slack`.
static double lgamma_(double x, double *slack) {
    if (x > 0.0 || x != x) return safe_lgamma(x);
    if (x == floor(x)) return INFINITY;           // gamma(x) gamma(1 - x) = pi / sin(pi x)
    const double rest = safe_lgamma(1.0 - x);
    *slack = (1.0 + fabs(rest)) * 0x1p-44;
    return log(CERTMATH_PI / fabs(sinpi_(x))) - rest;
}
static double digamma_(double x, double *slack) {
    if (x == 0.0) return -copysign(INFINITY, x);
    if (x < 0.0 && x == floor(x)) return NAN;
    const double pole = x < 0.0 ? CERTMATH_PI * cospi_(x) / sinpi_(x) : 0.0;
    double z = x < 0.0 ? 1.0 - x : x, steps = 0.0;
    for (; z < 10.0; z++) steps += 1.0 / z;
    const double v = 1.0 / (z * z), log_z = log(z);
    *slack = (1.0 + log_z + fabs(pole)) * 0x1p-44;
    return log_z - 0.5 / z - v * (1.0 / 12.0 - v * (1.0 / 120.0 - v * (1.0 / 252.0 - v * (1.0 / 240.0
         - v * (1.0 / 132.0 - v * (691.0 / 32760.0 - v * (1.0 / 12.0 - v * 3617.0 / 8160.0))))))) - steps - pole;
}

static double bessel_i0_(double x) {
    if (fabs(x) > 100.0) return INFINITY;
    double sum = 1.0, term = 1.0;
    for (int k = 1; term > sum * 0x1p-60; k++) sum += term *= x * x / (4.0 * k * k);
    return sum;
}
static double bessel_j0_(double x, double *slack) {
    *slack = 0x1p-44 / sqrt(fmax(1.0, fabs(x)));
    return isinf(x) ? 0.0 : j0(x);
}

// Strict outward-rounded enclosure of [r - err, r + err] in binary64, avoiding round-to-nearest
// endpoint collapse onto binary32 midpoints.
static int screen_value(double r, double slack, bool exact, uint32_t y, uint32_t *want) {
    if (isnan(r)) {
        *want = 0x7fc00000u;
        return y == *want ? RES_PASS : RES_BAD;
    }
    if (exact || isinf(r) || (slack == 0.0 && fabs(r) < 0x1p-160)) {
        *want = bits((float)r);
        return y == *want ? RES_PASS : RES_BAD;
    }
    const double err = fabs(r) * 0x1p-43 + slack;
    const double lo_d = nextafter(nextafter(r - err, -INFINITY), -INFINITY);
    const double hi_d = nextafter(nextafter(r + err, INFINITY), INFINITY);
    const uint32_t lo = bits((float)lo_d), hi = bits((float)hi_d);
    if (lo == hi) {
        *want = lo;
        return y == lo ? RES_PASS : RES_BAD;
    }
    *want = 0u;
    return RES_NEAR;
}

typedef struct { uint32_t chunk, d0, d1; } Job;
static uint32_t step;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

#define DIRECT(NAME, REFERENCE)                                                           \
    static void *run_##NAME(void *p) {                                                    \
        Job *job = p;                                                                     \
        uint32_t d0 = 0, d1 = 0;                                                          \
        for (uint64_t i = (uint64_t)job->chunk << 28; i < (uint64_t)(job->chunk + 1) << 28; i += step) { \
            const uint32_t x = (uint32_t)i, y = certmath_##NAME##_bits(x);                     \
            uint32_t h = (y ^ x * 0x9E3779B1u) * 0x85EBCA6Bu;                             \
            h ^= h >> 15; d0 += h; d1 += h * 0xC2B2AE35u ^ h >> 13;                       \
            const double v = value(x);                                                    \
            bool exact = false;                                                           \
            double slack = 0.0;                                                           \
            const double r = (REFERENCE);                                                 \
            uint32_t want = 0u;                                                           \
            const int verdict = screen_value(r, slack, exact, y, &want);                  \
            if (verdict == RES_PASS) continue;                                            \
            pthread_mutex_lock(&lock);                                                    \
            if (verdict == RES_BAD) printf("bad %08x %08x %08x\n", x, y, want);           \
            else printf("near %08x %08x\n", x, y);                                        \
            pthread_mutex_unlock(&lock);                                                  \
        }                                                                                 \
        job->d0 = d0; job->d1 = d1;                                                       \
        return NULL;                                                                      \
    }

#define INVERSE(NAME, FN)                                                                 \
    static void *run_##NAME(void *p) {                                                    \
        Job *job = p;                                                                     \
        uint32_t d0 = 0, d1 = 0;                                                          \
        for (uint64_t i = (uint64_t)job->chunk << 28; i < (uint64_t)(job->chunk + 1) << 28; i += step) { \
            const uint32_t x = (uint32_t)i, y = certmath_##NAME##_bits(x);                     \
            uint32_t h = (y ^ x * 0x9E3779B1u) * 0x85EBCA6Bu;                             \
            h ^= h >> 15; d0 += h; d1 += h * 0xC2B2AE35u ^ h >> 13;                       \
            uint32_t want = 0u;                                                           \
            const int verdict = FN(x, y, &want);                                          \
            if (verdict == RES_PASS) continue;                                            \
            pthread_mutex_lock(&lock);                                                    \
            if (verdict == RES_BAD) printf("bad %08x %08x %08x\n", x, y, want);           \
            else printf("near %08x %08x\n", x, y);                                        \
            pthread_mutex_unlock(&lock);                                                  \
        }                                                                                 \
        job->d0 = d0; job->d1 = d1;                                                       \
        return NULL;                                                                      \
    }

#define FUNCTIONS_DIRECT(F)                                                               \
    F(exp, exp(v)) F(exp2, exp2(v)) F(exp10, pow(10.0, v)) F(expm1, expm1(v))             \
    F(log, log(v)) F(log2, log2(v)) F(log10, log10(v)) F(log1p, log1p(v))                 \
    F(sin, sin(v)) F(cos, cos(v)) F(tan, tan(v)) F(sinpi, sinpi_(v)) F(cospi, cospi_(v))  \
    F(asin, asin(v)) F(acos, acos(v)) F(atan, atan(v))                                    \
    F(sinh, sinh(v)) F(cosh, cosh(v)) F(tanh, tanh(v))                                    \
    F(asinh, asinh(v)) F(acosh, acosh(v)) F(atanh, atanh(v))                              \
    F(sqrt, sqrt(v)) F(rsqrt, 1.0 / sqrt(v)) F(cbrt, cbrt(v))                             \
    F(srgb_encode, encode(v, &exact)) F(srgb_decode, decode(v, &exact))                   \
    F(erf, erf(v)) F(erfc, erfc(v))                                                       \
    F(sigmoid, 1.0 / (1.0 + exp(-v))) F(silu, gate(v, 1.0 / (1.0 + exp(-v)), &exact))     \
    F(gelu, gate(v, normal(v), &exact)) F(softplus, v > 0.0 ? v + log1p(exp(-v)) : log1p(exp(v))) \
    F(lgamma, lgamma_(v, &slack)) F(digamma, digamma_(v, &slack))                         \
    F(bessel_i0, bessel_i0_(v)) F(bessel_j0, bessel_j0_(v, &slack))

#define FUNCTIONS_INVERSE(F)                                                              \
    F(erfinv, screen_erfinv) F(ndtri, screen_ndtri) F(lambert_w0, screen_lambert_w0)

FUNCTIONS_DIRECT(DIRECT)
FUNCTIONS_INVERSE(INVERSE)

// Decimal digits only: no sign, no space, nothing after the number.
static bool parse_u32(const char *s, uint32_t *out) {
    uint64_t v = 0;
    if (!*s) return false;
    for (; *s; s++) {
        if (*s < '0' || *s > '9') return false;
        v = v * 10u + (uint64_t)(*s - '0');
        if (v > UINT32_MAX) return false;
    }
    *out = (uint32_t)v;
    return true;
}

// What the compile-time checks cannot see: subnormals flushed to zero, or another rounding direction.
static bool ieee_arithmetic(void) {
    volatile float tiny = FLT_MIN;
    volatile double small = DBL_MIN, one = 1.0;
    return tiny / 2.0f > 0.0f && small / 2.0 > 0.0 && bits(tiny / 2.0f) == 0x00400000u
        && one + 0x1p-53 == 1.0 && one + 0x1.8p-53 > 1.0;
}

int main(int argc, char **argv) {
    if (argc != 5) return 2;
    if (fegetround() != FE_TONEAREST) {
        fprintf(stderr, "rounding mode must be FE_TONEAREST\n");
        return 4;
    }
    if (!ieee_arithmetic()) {
        fprintf(stderr, "IEEE arithmetic with subnormals required\n");
        return 4;
    }
    uint32_t first = 0, chunks = 0;
    if (!parse_u32(argv[2], &first) || !parse_u32(argv[3], &chunks) || !parse_u32(argv[4], &step)) return 2;
    void *(*run)(void *) = NULL;
#define PICK(NAME, _) if (!strcmp(argv[1], #NAME)) run = run_##NAME;
    FUNCTIONS_DIRECT(PICK)
    FUNCTIONS_INVERSE(PICK)
    if (!run || step == 0 || step > (1u << 28) || (chunks == 0) || first > 16 || chunks > 16 - first) return 2;
    pthread_t threads[16];
    Job jobs[16];
    for (uint32_t i = 0; i < chunks; i++) {
        jobs[i] = (Job){first + i, 0, 0};
        if (pthread_create(&threads[i], NULL, run, &jobs[i])) return 3;
    }
    for (uint32_t i = 0; i < chunks; i++) {
        if (pthread_join(threads[i], NULL)) return 3;
        printf("digest %u %08x%08x\n", jobs[i].chunk, jobs[i].d1, jobs[i].d0);
    }
    return 0;
}
