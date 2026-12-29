# certmath — Bit-Identical, Integer-Only Binary32 Math for Every GPU & CPU

Forty single-precision (`binary32`) mathematical functions written once in pure `u32`/`u64` integer arithmetic and emitted to **WGSL**, **Metal**, **CUDA / C99 / C++**, **Rust (`no_std`, `forbid(unsafe_code)`)**, and **Swift**, with exhaustive `2^32` verification and a standalone zero-server WebGPU diagnostic page ([`generated/certify.html`](generated/certify.html)).

| Family | Functions |
|---|---|
| Exponentials & logarithms | `exp`, `exp2`, `exp10`, `expm1`, `log`, `log2`, `log10`, `log1p` |
| Trigonometry | `sin`, `cos`, `tan`, `sinpi`, `cospi`, `asin`, `acos`, `atan` |
| Hyperbolic | `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` |
| Roots | `sqrt`, `rsqrt`, `cbrt` |
| Color | `srgb_encode`, `srgb_decode` |
| Error & normal | `erf`, `erfc`, `erfinv`, `ndtri` |
| Neural activations | `sigmoid`, `silu`, `gelu`, `softplus` |
| Gamma | `lgamma`, `digamma` |
| Bessel & Lambert W | `bessel_i0`, `bessel_j0`, `lambert_w0` |

Shader compilers may reorder, fuse, or flush floating-point operations—and Metal and WebGPU do so by default—so floating-point code tested on one GPU can silently diverge on another (for example, Apple Silicon WebGPU/Metal's built-in `tanh(44.36142)` returns `NaN` and `tanh(2^-31)` returns `0.0`). Integer arithmetic has one exact bit-level meaning everywhere.

## Drop-In Files & Packages

Copy a single generated file (zero runtime dependencies) or consume a native package:

| Target | File / Package | Entry Points |
|---|---|---|
| **WebGPU (WGSL)** | [`generated/certmath.wgsl`](generated/certmath.wgsl) · `package.json` | `certmath_exp_bits(u32)`, `certmath_exp(f32)` |
| **Metal** | [`generated/certmath.metal`](generated/certmath.metal) | `certmath_exp_bits(uint)`, `certmath_exp(float)` |
| **C99 / C++ / CUDA** | [`generated/certmath.h`](generated/certmath.h) | `certmath_exp_bits(uint32_t)`, `certmath_exp(float)` |
| **Rust (`no_std`)** | [`generated/certmath.rs`](generated/certmath.rs) · `Cargo.toml` | `certmath::exp_bits(u32)`, `certmath::exp(f32)` |
| **Swift** | [`generated/CertMath.swift`](generated/CertMath.swift) · `Package.swift` | `CertMath.exp_bits(UInt32)`, `CertMath.exp(Float)` |
| **Browser Diagnostic** | [`generated/certify.html`](generated/certify.html) | Open in any WebGPU browser (Quick or Exhaustive) |

Need only a few functions (e.g., `4.7 KB` of WGSL for `exp` instead of `124 KB`)? Emit a minimal subset directly:

```sh
python3 -m certmath subset wgsl exp tanh --out my_math.wgsl
```

### `_bits` Guarantee vs. Float Wrappers

- **`*_bits(u32) -> u32`** carries the exact cross-device bit-identity guarantee.
- The float convenience wrappers (`certmath_exp(f32)`, `certmath::exp(f32)`, `CertMath.exp(Float)`) call `*_bits` via bitcast; on GPUs, shader compilers may flush subnormal floats or alter NaN/infinity handling on float inputs/outputs outside the library's control.
- Only the 40 public functions are supported entry points; internal helpers require caller-enforced preconditions and are private in Rust and Swift.
- Use `*_bits` where transcendental outputs must agree bit-for-bit across devices (reproducible renders, cross-vendor tests, reference oracles; full GPU lockstep simulation also requires deterministic basic `+`, `-`, `*`, `/`, and `fma` outside these calls). On CPUs, dedicated float libraries such as [CORE-MATH](https://core-math.gitlabpages.inria.fr/) are substantially faster; the C, Rust, and Swift ports are primarily bit-identical reference implementations.

## What Is Verified

`python3 -m certmath prove` checks every function on all **4,294,967,296** binary32 bit patterns in two stages:

1. **Outward-rounded double screening (`certmath/prove.c`):** compares against host `libm` (and custom double references in `prove.c` for `srgb_*`, `sinpi`/`cospi`, `silu`, `gelu`, negative `lgamma`, `digamma`, `bessel_i0`, `bessel_j0`) using strict outward-rounded binary64 intervals (`±2^-43` relative plus explicit zero-crossing slack). For the three inverse functions (`erfinv`, `ndtri`, `lambert_w0`), it checks monotonic forward-interval containment at the candidate's exact binary32 rounding-cell midpoints.
2. **High-precision settlement (`certmath/prove.py`):** every borderline input is settled via exact `Fraction` arithmetic (algebraic functions & sRGB straight segments), adaptive directed interval arithmetic (`mpmath.iv` at `80→200→400→800` bits for elementary functions, `lgamma`, and forward-checked `asin`/`acos`/`atan`/`lambert_w0`), or adaptive `200→400→800`-bit `mpmath.mp` with forward containment checks (`erf`, `erfc`, `erfinv`, `ndtri`, `gelu`, `digamma`, `bessel_i0`, `bessel_j0`).

The trust base is therefore: host `libm` / custom double accuracy within the stated screening bounds, IEEE-754 `FE_TONEAREST` rounding in `prove.c`, and `mpmath` precision on the non-interval special functions. All 28 functions shared with CORE-MATH were additionally checked exhaustively across `2^32` inputs against CORE-MATH with identical fingerprints. See [`SPECIFICATION.md`](SPECIFICATION.md) for the exact per-function mathematical and special-value contract.

[`certs.json`](certs.json) records 16 per-chunk 64-bit fingerprints and their aggregate for all 40 functions, bound fail-closed to comment-stripped SHA-256 hashes of all five generated targets plus `prove.c` and `prove.py`. Any single changed output always changes the fingerprint; two crafted errors can cancel in a commutative sum, so matching fingerprints is fast regression evidence rather than cryptographic attestation.

## Hardware Verification Evidence

Sanitized exhaustive `40/40` (`3,840/3,840` chunk) device reports are tracked in [`evidence/devices/`](evidence/devices) and verified against [`certs.json`](certs.json) by `pytest`:

- **Apple M4 Pro** — Metal (explicit `MTLMathMode.fast` + default `.relaxed`) and WebGPU (Chrome & Deno)
- **AMD Radeon 780M** (RDNA 3, Mesa 26.3.2 on Linux) — WebGPU on Vulkan (Chromium & Deno)
- **AMD Radeon 860M** (Windows 11, driver 32.0.22042.20000) — WebGPU on Direct3D 12 (Chrome)
- **NVIDIA Tesla T4** (driver 580.82.07) — CUDA (`nvcc` 13.0) and WebGPU on Vulkan (Deno)
- **Apple M4 Pro CPU** — C (exhaustive `2^32`), Rust (exhaustive `2^32` + `cargo test`), Swift (sampled + `swift test`)

Intel Arc, Qualcomm Adreno, ARM Mali, Safari, and Firefox have not yet been exhaustively checked—open [`generated/certify.html`](generated/certify.html) on your device to test them and export a JSON report.

## Development & Verification

```sh
# Check generated files and all 40 certificates fail-closed
python3 -m certmath check

# Regenerate all targets and certify.html from Python IR
python3 -m certmath generate

# Emit a minimal subset for selected functions
python3 -m certmath subset wgsl exp sin tanh --out /tmp/subset.wgsl

# Re-prove one or all functions exhaustively (requires mpmath)
uv run --with mpmath python -m certmath prove exp --threads 8

# Run full Python, C99, Rust, Swift, Metal, WGSL, and evidence test suites
uv run --with pytest --with mpmath pytest -v
cargo test
swift test
```

## License

Dual-licensed under either of:

- MIT License ([`LICENSE-MIT`](LICENSE-MIT))
- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE))

at your option. All generated files carry `SPDX-License-Identifier: MIT OR Apache-2.0`.
