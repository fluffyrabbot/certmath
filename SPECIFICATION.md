# `certmath` Mathematical & Special-Value Specification (v1)

Every public function `*_bits(x: u32) -> u32` interprets `x` as an IEEE-754 `binary32` bit pattern
and returns the `binary32` bit pattern of the correctly rounded (round-to-nearest, ties-to-even)
mathematical value, subject to the explicit definitions and special-value rules below.

## Global Conventions

1. **NaN canonicalization:** Every NaN output (from a NaN input of any payload/sign or from an
   out-of-domain input) is canonical quiet NaN `0x7fc00000`.
2. **Subnormals:** All `*_bits` functions accept and produce full IEEE-754 binary32 subnormals
   without flushing to zero. Float convenience wrappers (`certmath_exp(f32)`, etc.) are subject to
   host/GPU float FTZ and NaN/Inf rules.
3. **Exact symmetry:**
   - **Odd (`f(-x) = -f(x)` on valid inputs):** `expm1` is *not* odd; odd functions are `sin`,
     `tan`, `sinpi`, `asin`, `atan`, `sinh`, `tanh`, `asinh`, `atanh`, `cbrt`, `srgb_encode`,
     `srgb_decode`, `erf`, `erfinv`.
   - **Even (`f(-x) = f(x)` on valid inputs):** `cos`, `cospi`, `cosh`, `bessel_i0`, `bessel_j0`.
4. **Names and precision are permanent:** `exp_bits`, `exp` and the other names in the table below, in
   each target's spelling (`certmath_exp_bits` in WGSL, Metal, C and CUDA; `certmath::exp_bits` in Rust;
   `CertMath.expBits` in Swift), mean `binary32` for good. Another format would come under names of its
   own with a suffix, such as `exp_f16_bits` or `exp_f64_bits`, and never change these.
5. **Reserved names:** Everything that contains `certmath_internal_` or `CERTMATH_INTERNAL_` (helpers,
   tables, C macros) is an implementation detail. Helpers assume preconditions that only their callers
   guarantee, and may change or disappear in any release. Do not call them, and do not define such names.

## Function Definitions & Special Values

| Function | Mathematical Definition | Special Values |
|---|---|---|
| `exp(x)` | $e^x$ | `exp(±0) = +1`, `exp(+∞) = +∞`, `exp(-∞) = +0` |
| `exp2(x)` | $2^x$ | `exp2(±0) = +1`, `exp2(+∞) = +∞`, `exp2(-∞) = +0` |
| `exp10(x)` | $10^x$ | `exp10(±0) = +1`, `exp10(+∞) = +∞`, `exp10(-∞) = +0` |
| `expm1(x)` | $e^x - 1$ | `expm1(±0) = ±0`, `expm1(+∞) = +∞`, `expm1(-∞) = -1` |
| `log(x)`, `log2(x)`, `log10(x)` | $\ln x$, $\log_2 x$, $\log_{10} x$ | `f(±0) = -∞`, `f(1) = +0`, `f(+∞) = +∞`, `f(x < 0) = NaN` |
| `log1p(x)` | $\ln(1 + x)$ | `log1p(±0) = ±0`, `log1p(-1) = -∞`, `log1p(+∞) = +∞`, `log1p(x < -1) = NaN` |
| `sin(x)`, `tan(x)` | $\sin x$, $\tan x$ | `f(±0) = ±0`, `f(±∞) = NaN` |
| `cos(x)` | $\cos x$ | `cos(±0) = +1`, `cos(±∞) = NaN` |
| `sinpi(x)` | $\sin(\pi x)$ | `sinpi(±n) = ±0` (sign of `x` preserved at integers), `sinpi(±∞) = NaN` (C23 Annex F) |
| `cospi(x)` | $\cos(\pi x)$ | `cospi(n + 0.5) = +0`, `cospi(±∞) = NaN` (C23 Annex F) |
| `asin(x)` | $\arcsin x$ | `asin(±0) = ±0`, `asin(±1) = ±float(π/2)`, `abs(x) > 1 → NaN` |
| `acos(x)` | $\arccos x$ | `acos(1) = +0`, `acos(-1) = float(π)`, `abs(x) > 1 → NaN` |
| `atan(x)` | $\arctan x$ | `atan(±0) = ±0`, `atan(±∞) = ±float(π/2)` |
| `sinh(x)` | $\sinh x$ | `sinh(±0) = ±0`, `sinh(±∞) = ±∞` |
| `cosh(x)` | $\cosh x$ | `cosh(±0) = +1`, `cosh(±∞) = +∞` |
| `tanh(x)` | $\tanh x$ | `tanh(±0) = ±0`, `tanh(±∞) = ±1` |
| `asinh(x)` | $\operatorname{arsinh} x$ | `asinh(±0) = ±0`, `asinh(±∞) = ±∞` |
| `acosh(x)` | $\operatorname{arcosh} x$ | `acosh(1) = +0`, `acosh(+∞) = +∞`, `x < 1 → NaN` |
| `atanh(x)` | $\operatorname{artanh} x$ | `atanh(±0) = ±0`, `atanh(±1) = ±∞`, `abs(x) > 1 → NaN` |
| `sqrt(x)` | $\sqrt{x}$ | `sqrt(±0) = ±0`, `sqrt(+∞) = +∞`, `x < 0 → NaN` |
| `rsqrt(x)` | $1/\sqrt{x}$ | `rsqrt(±0) = ±∞`, `rsqrt(+∞) = +0`, `x < 0 → NaN` |
| `cbrt(x)` | $\sqrt[3]{x}$ | `cbrt(±0) = ±0`, `cbrt(±∞) = ±∞` |
| `srgb_encode(x)` | Odd, unclamped IEC 61966-2-1, with `a = abs(x)`: `sign(x) * (a ≤ 0.0031308 ? 12.92 * a : 1.055 * a^(5/12) - 0.055)`, so a negative `x` gives `-srgb_encode(-x)` (exact decimal constants) | `f(±0) = ±0`, `f(±∞) = ±∞`. Note the published decimal knee has a real 7-ULP drop between `0x3b4d2e1b` and `0x3b4d2e1c`. |
| `srgb_decode(x)` | Odd, unclamped IEC 61966-2-1, with `a = abs(x)`: `sign(x) * (a ≤ 0.04045 ? a / 12.92 : ((a + 0.055) / 1.055)^(12/5))`, so a negative `x` gives `-srgb_decode(-x)` (exact decimal constants) | `f(±0) = ±0`, `f(±∞) = ±∞` |
| `erf(x)` | $\frac{2}{\sqrt{\pi}} \int_0^x e^{-t^2}\,dt$ | `erf(±0) = ±0`, `erf(±∞) = ±1` |
| `erfc(x)` | $1 - \operatorname{erf}(x)$ | `erfc(±0) = +1`, `erfc(+∞) = +0`, `erfc(-∞) = +2` |
| `erfinv(x)` | $\operatorname{erf}^{-1}(x)$ | `erfinv(±0) = ±0`, `erfinv(±1) = ±∞`, `abs(x) > 1 → NaN` |
| `ndtri(p)` | $\Phi^{-1}(p) = \sqrt{2}\,\operatorname{erfinv}(2p - 1)$ | `ndtri(±0) = -∞`, `ndtri(0.5) = +0`, `ndtri(1) = +∞`, outside `[0, 1] → NaN` |
| `sigmoid(x)` | $1 / (1 + e^{-x})$ | `sigmoid(±0) = 0.5`, `sigmoid(+∞) = +1`, `sigmoid(-∞) = +0` |
| `silu(x)` | $x / (1 + e^{-x})$ | `silu(±0) = ±0`, `silu(+∞) = +∞`, `silu(-∞) = -0` |
| `gelu(x)` | $x \cdot \Phi(x) = \frac{x}{2}\operatorname{erfc}(-x/\sqrt{2})$ (exact form) | `gelu(±0) = ±0`, `gelu(+∞) = +∞`, `gelu(-∞) = -0` |
| `softplus(x)` | $\ln(1 + e^x)$ | `softplus(+∞) = +∞`, `softplus(-∞) = +0` |
| `lgamma(x)` | $\ln \lvert\Gamma(x)\rvert$ | `lgamma(±0) = +∞`, `lgamma(1) = lgamma(2) = +0`, `lgamma(-n) = +∞` for $n \in \mathbb{N}$, `lgamma(±∞) = +∞` |
| `digamma(x)` | $\psi(x) = \Gamma'(x)/\Gamma(x)$ | `digamma(+0) = -∞`, `digamma(-0) = +∞`, `digamma(-n) = NaN`, `digamma(+∞) = +∞`, `digamma(-∞) = NaN` |
| `lambert_w0(x)` | Principal branch $W_0(x) \ge -1$ solving $w e^w = x$ | `W_0(±0) = ±0`, `W_0(+∞) = +∞`, `x < -1/e → NaN` |
| `bessel_i0(x)` | Modified Bessel $I_0(x)$ | `I_0(±0) = +1`, `I_0(±∞) = +∞` |
| `bessel_j0(x)` | Bessel $J_0(x)$ | `J_0(±0) = +1`, `J_0(±∞) = +0` |

## Fingerprints (`certmath.mix32-sum64.v1`)

`certs.json`, the device reports and `certify.html` identify a function's output by 64-bit fingerprints.
All arithmetic is `u32` and wraps. Each input `x` with output `y` contributes

```c
h  = (y ^ (x * 0x9E3779B1)) * 0x85EBCA6B;
h ^= h >> 15;
d0 += h;
d1 += (h * 0xC2B2AE35) ^ (h >> 13);
```

and the fingerprint is `d1` followed by `d0`, as 16 hexadecimal digits. Chunk `c` (0 to 15) covers the
`2^28` inputs whose top 4 bits are `c`; the digest of a function is the sum of its chunks, separately for
`d0` and `d1`. Every step from `y` to `h` is a bijection, so one wrong output always changes `d0`. Two or
more can cancel, by coincidence or on purpose: this detects faults, not forgery.

`certs.json` holds one entry per function under its name in the table above, and in `_meta` the schema
(`certmath.certs.v1`), the fingerprint algorithm, and the machines the proofs ran on, which each entry
refers to by `environment`.
