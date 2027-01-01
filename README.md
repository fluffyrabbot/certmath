# certmath — Bit-Identical, Integer-Only Binary32 Math for Every GPU & CPU

Forty single-precision (`binary32`) mathematical functions written once in pure `u32`/`u64` integer arithmetic and emitted to **WGSL**, **Metal**, **CUDA / C99 / C++**, **Rust (`no_std`, `forbid(unsafe_code)`)**, and **Swift**, with exhaustive `2^32` verification and a standalone zero-server WebGPU diagnostic page ([live page](https://fluffyrabbot.github.io/certmath/) · [`generated/certify.html`](generated/certify.html)).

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

Shader compilers may reorder, fuse, or flush floating-point operations—and Metal and WebGPU do so by default—so floating-point code tested on one GPU can silently diverge on another. Built-ins can also simply be wrong: on an Apple M4 Pro, the WebGPU (Metal) built-in `tanh(44.36142)` (`0x42317218`) returns `NaN` and `tanh(44.0)` (`0x42300000`) returns `0.0`, where the answer is `1.0`. Integer arithmetic has one exact bit-level meaning everywhere.

## Drop-In Files & Packages

Copy a single generated file (zero runtime dependencies) or consume a native package:

| Target | File / Package | Entry Points |
|---|---|---|
| **WebGPU (WGSL)** | [`generated/certmath.wgsl`](generated/certmath.wgsl) · `package.json` | `certmath_exp_bits(u32)`, `certmath_exp(f32)`; from npm, `import { wgsl, certify } from "certmath"` |
| **Metal** | [`generated/certmath.metal`](generated/certmath.metal) | `certmath_exp_bits(uint)`, `certmath_exp(float)` |
| **C99 / C++ / CUDA** | [`generated/certmath.h`](generated/certmath.h) | `certmath_exp_bits(uint32_t)`, `certmath_exp(float)` |
| **Rust (`no_std`)** | [`generated/certmath.rs`](generated/certmath.rs) · `Cargo.toml` | `certmath::exp_bits(u32)`, `certmath::exp(f32)` |
| **Swift** | [`generated/CertMath.swift`](generated/CertMath.swift) · `Package.swift` | `CertMath.expBits(UInt32)`, `CertMath.exp(Float)`; camelCase, as in `srgbEncodeBits`, `lambertW0` |
| **Browser Diagnostic** | [Live WebGPU page](https://fluffyrabbot.github.io/certmath/) · [`generated/certify.html`](generated/certify.html) | Run in any WebGPU browser (Quick or Exhaustive) |

Need only a few functions (e.g., 5.7 KB of WGSL for `exp` instead of 151 KB)? Emit a minimal subset directly, from a checkout or an installed wheel:

```sh
python3 -m certmath subset wgsl exp tanh --out my_math.wgsl
```

C subsets can be included together, and with the full `certmath.h`, in one translation unit, provided all come from the same certmath version.

The C header uses C99 or C++11 with `uint32_t` and `uint64_t`. It counts leading zeros with width-adjusted GCC or Clang builtins when available and has a portable fallback. Under `nvcc` every function is `__device__` code, so call it from kernels. Rust needs 1.65 or later. In Swift, `import Foundation` brings in functions with the same names, so write `CertMath.exp(x)` there. The unrelated PyPI project `certmath-c99` is not part of this one.

### `_bits` Guarantee vs. Float Wrappers

- **`*_bits(u32) -> u32`** carries the exact cross-device bit-identity guarantee.
- The float convenience wrappers (`certmath_exp(f32)`, `certmath::exp(f32)`, `CertMath.exp(Float)`) call the bits form via bitcast; on GPUs, shader compilers may flush subnormal floats or alter NaN/infinity handling on float inputs/outputs outside the library's control.
- Only the 40 public functions are supported entry points. Names containing `certmath_internal_` are reserved, unsupported details, and private in Rust and Swift.
- These names mean `binary32` permanently. Any future format would get names of its own (`_f16`, `_f64`).
- Use `*_bits` where transcendental outputs must agree bit-for-bit across devices (reproducible renders, cross-vendor tests, reference oracles; full GPU lockstep simulation also requires deterministic basic `+`, `-`, `*`, `/`, and `fma` outside these calls). On CPUs, dedicated float libraries such as [CORE-MATH](https://core-math.gitlabpages.inria.fr/) are substantially faster; the C, Rust, and Swift ports are primarily bit-identical reference implementations.

## What Is Verified

`python3 -m certmath prove` checks every function on all **4,294,967,296** binary32 bit patterns in two stages:

1. **Double-precision screening (`certmath/prove.c`):** each output is compared with a `binary64` reference: the host's `libm`, or for `srgb_*`, `sinpi`/`cospi`, `sigmoid`, `silu`, `gelu`, `softplus`, negative `lgamma`, `digamma` and `bessel_i0` a formula in `prove.c` on top of it. An input passes only if everything within the reference's error budget rounds to that same output. For the inverse functions `erfinv`, `ndtri` and `lambert_w0`, the check is that the input lies between the forward function's values at the two edges of the output's rounding cell, by more than the budget.
2. **Settlement of every borderline input (`certmath/prove.py`).** The prover uses exact rational arithmetic (`Fraction`) for `sqrt`, `rsqrt`, `cbrt`, the straight sRGB segments and special points including `cos(±0)`, `srgb_encode(±1)` and `srgb_decode(±1)`. Otherwise it uses `mpmath` at 200, 400 and 800 bits. Two successive precisions must agree, and an unresolved near-tie is an error. Multiprecision results for `asin`, `acos`, `atan`, `erfinv`, `ndtri` and `lambert_w0` must also pass a forward check at both edges of the rounding cell. The certificate's `settled_exactly` count includes both settlement methods.

### What you have to trust

The result is exhaustive testing against high-precision references, not a formal proof. It rests on:

- **The error budgets of the screening.** These are assumed of the host's `libm`, not proven. Relative error at most `2^-43` for the directly compared functions and `erfinv`, `2^-42` for `lambert_w0`, and `2^-41` (centre) or `2^-40` (tails) for `ndtri`; near the zeros of negative `lgamma`, `digamma` and `bessel_j0`, additional absolute terms of `2^-44` times the size of the parts being subtracted. A good `libm` stays within about `2^-52`, so the budgets leave a factor of several hundred.
- **IEEE-754 arithmetic** in `prove.c`: formats and evaluation method are checked at compile time, rounding direction and subnormals at run time.
- **`mpmath`** being accurate to well within its working precision. It is not interval arithmetic. (`mpmath.iv` is not used: it is experimental and returned wrong intervals on inputs that matter here.)

As an independent check, the 27 functions that [CORE-MATH](https://core-math.gitlabpages.inria.fr/) also has for `binary32` (it has none for `sqrt`) give the same fingerprints on all `2^32` inputs. To repeat that, with git, a C compiler and a few minutes:

```sh
python3 scripts/verify_core_math.py
```

See [`SPECIFICATION.md`](SPECIFICATION.md) for the exact per-function mathematical and special-value contract.

[`certs.json`](certs.json) records 16 per-chunk 64-bit fingerprints and their aggregate for all 40 functions, bound fail-closed to comment-stripped SHA-256 hashes of all five generated targets plus `prove.c` and `prove.py`, and the platform, compiler and library versions of the proof. Any single changed output always changes the fingerprint; two crafted errors can cancel in a commutative sum, so matching fingerprints is fast regression evidence rather than cryptographic attestation.

[`evidence/conformance_vectors.json`](evidence/conformance_vectors.json) has a few dozen telling inputs for each function (special values, overflow boundaries, poles, sRGB knees, the hardest-to-round inputs of a large sample) with the exact answers, to check a new port or binding against. The Python, Rust and Swift tests all use it.

## Hardware Verification Evidence

**Committed reports.** Five device reports in [`evidence/devices/`](evidence/devices), each covering 40/40 functions on every input (3,840 chunks in all), are compared with [`certs.json`](certs.json) by `pytest`:

- **Apple M4 Pro** — WebGPU on Metal (Chrome)
- **AMD Radeon 780M** (RDNA 3, Mesa 26.3.2 on Linux) — WebGPU on Vulkan, twice: Chromium (Dawn) and Deno (wgpu)
- **AMD Radeon 860M** (Windows 11, driver 32.0.22042.20000) — WebGPU on Direct3D 12 (Chrome)
- **NVIDIA Tesla T4** (driver 580.82.07) — CUDA (`nvcc` 13.0) and WebGPU on Vulkan (Deno)

**Reported by the author, without a committed report.** On the Apple M4 Pro: native Metal, WebGPU in Deno, C and Rust on all `2^32` inputs, and Swift on a sample. `pytest` repeats all of these on a sample on any machine with the toolchain; its Metal run sets `MTLMathMode.fast` explicitly (in `certmath/ports.py`), the mode that gives the compiler the most freedom.

Intel Arc, Qualcomm Adreno, ARM Mali, Safari, and Firefox have not yet been exhaustively checked—open the [live WebGPU diagnostic page](https://fluffyrabbot.github.io/certmath/) (or [`generated/certify.html`](generated/certify.html) locally) on your device to test them. The JSON of an exhaustive run can go into `evidence/devices/` as it is, where `pytest` checks it. The page needs `https://`, `localhost` or a local file, since browsers offer WebGPU to secure pages only.

The page also measures the GPU's own built-ins. It reports a violation only where WGSL states a bound directly (`exp`, `exp2`, `log`, `log2`, `sin`, `cos`, `atan`, `inverseSqrt`), with allowance for the rounding of the reference; other built-ins are measured without a verdict, and `tanh` is checked for plainly unusable results, labelled as anomalies.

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

# Rewrite the shared conformance vectors
python3 scripts/conformance_vectors.py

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
