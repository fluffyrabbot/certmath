// Fingerprint functions on an NVIDIA GPU:  check STEP NAME...
// Built as plain C++ this does the same on the CPU, which tests it without a GPU.
#include <cfloat>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <certmath.h>

#ifdef __CUDACC__
#define DEVICE __device__
#else
#define DEVICE
#endif

static_assert(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24, "float must be IEEE binary32");

struct Digest { uint32_t d0, d1; };

// 256 inputs, `step` apart, starting at input number id * 256 after `first`.
template <class F> DEVICE inline Digest digest(uint32_t first, uint32_t step, uint32_t id) {
    Digest d = {0, 0};
    for (uint32_t i = 0; i < 256; i++) {
        const uint32_t x = first + (id * 256 + i) * step;
        uint32_t h = (F()(x) ^ (x * 0x9E3779B1u)) * 0x85EBCA6Bu;
        h ^= h >> 15;
        d.d0 += h;
        d.d1 += (h * 0xC2B2AE35u) ^ (h >> 13);
    }
    return d;
}

#ifdef __CUDACC__
static void ok(cudaError_t e) {
    if (e != cudaSuccess) { fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); exit(1); }
}
template <class F> __global__ void sweep(uint32_t first, uint32_t step, uint32_t *total) {
    const Digest d = digest<F>(first, step, blockIdx.x * 64 + threadIdx.x);
    atomicAdd(&total[0], d.d0);
    atomicAdd(&total[1], d.d1);
}
template <class F> static Digest chunk(uint32_t first, uint32_t step, uint32_t threads) {
    uint32_t *total, host[2] = {0, 0};
    ok(cudaMalloc(&total, sizeof host));
    ok(cudaMemcpy(total, host, sizeof host, cudaMemcpyHostToDevice));
    sweep<F><<<threads / 64, 64>>>(first, step, total);
    ok(cudaGetLastError());
    ok(cudaMemcpy(host, total, sizeof host, cudaMemcpyDeviceToHost));
    ok(cudaFree(total));
    return {host[0], host[1]};
}
#else
template <class F> static Digest chunk(uint32_t first, uint32_t step, uint32_t threads) {
    Digest sum = {0, 0};
    for (uint32_t id = 0; id < threads; id++) {
        const Digest d = digest<F>(first, step, id);
        sum.d0 += d.d0;
        sum.d1 += d.d1;
    }
    return sum;
}
#endif

template <class F> static void run(const char *name, uint32_t step) {
    const auto start = std::chrono::steady_clock::now();
    Digest sum = {0, 0}, part[16];
    for (uint32_t c = 0; c < 16; c++) {
        part[c] = chunk<F>(c << 28, step, (1u << 28) / step / 256);
        sum.d0 += part[c].d0;
        sum.d1 += part[c].d1;
    }
    const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
    printf("%s %08x%08x %.3f", name, sum.d1, sum.d0, took.count());
    for (const Digest &p : part) printf(" %08x%08x", p.d1, p.d0);
    printf("\n");
    fflush(stdout);
}

#define EACH(F) \
    F(exp) F(exp2) F(exp10) F(expm1) F(log) F(log2) F(log10) F(log1p) \
    F(sin) F(cos) F(tan) F(sinpi) F(cospi) F(asin) F(acos) F(atan) \
    F(sinh) F(cosh) F(tanh) F(asinh) F(acosh) F(atanh) \
    F(sqrt) F(rsqrt) F(cbrt) F(srgb_encode) F(srgb_decode) \
    F(erf) F(erfc) F(erfinv) F(ndtri) F(sigmoid) F(silu) F(gelu) F(softplus) \
    F(lgamma) F(digamma) F(lambert_w0) F(bessel_i0) F(bessel_j0)
#define WRAP(NAME) struct NAME##_bits { DEVICE uint32_t operator()(uint32_t x) const { return certmath_##NAME##_bits(x); } };
EACH(WRAP)

// Decimal digits only: no sign, no space, nothing after the number. 0 if malformed or above 2^14.
static uint32_t parse_step(const char *s) {
    uint32_t v = 0;
    if (!*s) return 0;
    for (; *s; s++) {
        if (*s < '0' || *s > '9') return 0;
        v = v * 10 + (uint32_t)(*s - '0');
        if (v > 1u << 14) return 0;
    }
    return v;
}

int main(int argc, char **argv) {
    const uint32_t step = argc > 1 ? parse_step(argv[1]) : 0;
    if (step == 0 || step > 1u << 14 || (step & (step - 1))) {
        fprintf(stderr, "usage: check STEP NAME...  (STEP a power of two up to 16384)\n");
        return 2;
    }
    for (int i = 2; i < argc; i++) {
        bool known = false;
#define PICK(NAME) if (!strcmp(argv[i], #NAME)) { run<NAME##_bits>(#NAME, step); known = true; }
        EACH(PICK)
        if (!known) { fprintf(stderr, "no function %s\n", argv[i]); return 2; }
    }
    return 0;
}
