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
4. **Internal helpers:** Non-root functions (`certmath_round`, `certmath_divide`,
   `certmath_inverse_root`, `certmath_pow2`, `certmath_log2_fraction`, `certmath_quadrant`,
   `certmath_half_turns`, `certmath_arctan`, `certmath_arcsine`, `certmath_scaled_erfc`,
   `certmath_inverse_erfc`) assume caller-enforced domain/normalization invariants and are not part
   of the public API.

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
| `asin(x)` | $\arcsin x$ | `asin(±0) = ±0`, `asin(±1) = ±float(π/2)`, `|x| > 1 → NaN` |
| `acos(x)` | $\arccos x$ | `acos(1) = +0`, `acos(-1) = float(π)`, `|x| > 1 → NaN` |
| `atan(x)` | $\arctan x$ | `atan(±0) = ±0`, `atan(±∞) = ±float(π/2)` |
| `sinh(x)` | $\sinh x$ | `sinh(±0) = ±0`, `sinh(±∞) = ±∞` |
| `cosh(x)` | $\cosh x$ | `cosh(±0) = +1`, `cosh(±∞) = +∞` |
| `tanh(x)` | $\tanh x$ | `tanh(±0) = ±0`, `tanh(±∞) = ±1` |
| `asinh(x)` | $\operatorname{arsinh} x$ | `asinh(±0) = ±0`, `asinh(±∞) = ±∞` |
| `acosh(x)` | $\operatorname{arcosh} x$ | `acosh(1) = +0`, `acosh(+∞) = +∞`, `x < 1 → NaN` |
| `atanh(x)` | $\operatorname{artanh} x$ | `atanh(±0) = ±0`, `atanh(±1) = ±∞`, `|x| > 1 → NaN` |
| `sqrt(x)` | $\sqrt{x}$ | `sqrt(±0) = ±0`, `sqrt(+∞) = +∞`, `x < 0 → NaN` |
| `rsqrt(x)` | $1/\sqrt{x}$ | `rsqrt(±0) = ±∞`, `rsqrt(+∞) = +0`, `x < 0 → NaN` |
| `cbrt(x)` | $\sqrt[3]{x}$ | `cbrt(±0) = ±0`, `cbrt(±∞) = ±∞` |
| `srgb_encode(x)` | Odd unclamped IEC 61966-2-1: `|x| ≤ 0.0031308 ? 12.92x : 1.055|x|^{5/12} - 0.055` (exact decimal constants) | `f(±0) = ±0`, `f(±∞) = ±∞`. Note the published decimal knee has a real 7-ULP drop between `0x3b4d2e1b` and `0x3b4d2e1c`. |
| `srgb_decode(x)` | Odd unclamped IEC 61966-2-1: `|x| ≤ 0.04045 ? x/12.92 : ((|x|+0.055)/1.055)^{12/5}` (exact decimal constants) | `f(±0) = ±0`, `f(±∞) = ±∞` |
| `erf(x)` | $\frac{2}{\sqrt{\pi}} \int_0^x e^{-t^2}\,dt$ | `erf(±0) = ±0`, `erf(±∞) = ±1` |
| `erfc(x)` | $1 - \operatorname{erf}(x)$ | `erfc(±0) = +1`, `erfc(+∞) = +0`, `erfc(-∞) = +2` |
| `erfinv(x)` | $\operatorname{erf}^{-1}(x)$ | `erfinv(±0) = ±0`, `erfinv(±1) = ±∞`, `|x| > 1 → NaN` |
| `ndtri(p)` | $\Phi^{-1}(p) = \sqrt{2}\,\operatorname{erfinv}(2p - 1)$ | `ndtri(±0) = -∞`, `ndtri(0.5) = +0`, `ndtri(1) = +∞`, outside `[0, 1] → NaN` |
| `sigmoid(x)` | $1 / (1 + e^{-x})$ | `sigmoid(±0) = 0.5`, `sigmoid(+∞) = +1`, `sigmoid(-∞) = +0` |
| `silu(x)` | $x / (1 + e^{-x})$ | `silu(±0) = ±0`, `silu(+∞) = +∞`, `silu(-∞) = -0` |
| `gelu(x)` | $x \cdot \Phi(x) = \frac{x}{2}\operatorname{erfc}(-x/\sqrt{2})$ (exact form) | `gelu(±0) = ±0`, `gelu(+∞) = +∞`, `gelu(-∞) = -0` |
| `softplus(x)` | $\ln(1 + e^x)$ | `softplus(+∞) = +∞`, `softplus(-∞) = +0` |
| `lgamma(x)` | $\ln |\Gamma(x)|$ | `lgamma(±0) = +∞`, `lgamma(1) = lgamma(2) = +0`, `lgamma(-n) = +∞` for $n \in \mathbb{N}$, `lgamma(±∞) = +∞` |
| `digamma(x)` | $\psi(x) = \Gamma'(x)/\Gamma(x)$ | `digamma(+0) = -∞`, `digamma(-0) = +∞`, `digamma(-n) = NaN`, `digamma(+∞) = +∞`, `digamma(-∞) = NaN` |
| `lambert_w0(x)` | Principal branch $W_0(x) \ge -1$ solving $w e^w = x$ | `W_0(±0) = ±0`, `W_0(+∞) = +∞`, `x < -1/e → NaN` |
| `bessel_i0(x)` | Modified Bessel $I_0(x)$ | `I_0(±0) = +1`, `I_0(±∞) = +∞` |
| `bessel_j0(x)` | Bessel $J_0(x)$ | `J_0(±0) = +1`, `J_0(±∞) = +0` |
