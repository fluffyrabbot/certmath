"""Prove a function correctly rounded on all 2^32 inputs.

`prove.c` screens every input using strict outward-rounded double intervals (and monotonic
forward-interval containment for inverse functions). Every borderline input ("near") is
settled here with exact rational arithmetic (algebraic functions), adaptive directed
interval arithmetic (`mpmath.iv` at 200->400->800 bits), or multi-precision forward/direct
verification (`mpmath.mp` at 400->800 bits for special functions lacking `mpmath.iv`).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import struct
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
GENERATED = HERE.parent / "generated"


def _f32_to_fraction(x: int) -> Fraction:
    """Exact rational value of a finite binary32 bit pattern."""
    sign = -1 if (x >> 31) else 1
    exp = (x >> 23) & 0xFF
    frac = x & 0x7FFFFF
    if exp == 0:
        return Fraction(sign * frac, 1 << 149)
    e = exp - 150
    sig = sign * ((1 << 23) | frac)
    return Fraction(sig << e, 1) if e >= 0 else Fraction(sig, 1 << -e)


def _round_fraction_f32(val: Fraction, sign_if_zero: int = 0) -> int:
    """Exact binary32 round-to-nearest-even of a rational number."""
    if val == 0:
        return sign_if_zero
    sign = 0x80000000 if val < 0 else 0
    v = abs(val)
    num, den = v.numerator, v.denominator
    # floor(log2(num/den))
    e = num.bit_length() - den.bit_length()
    if (num << max(0, -e)) < (den << max(0, e)):
        e -= 1
    e = max(e, -126)
    shift = 23 - e
    if shift >= 0:
        q_num, q_den = num << shift, den
    else:
        q_num, q_den = num, den << -shift
    n, rem = divmod(q_num, q_den)
    twice = rem << 1
    if twice > q_den or (twice == q_den and (n & 1)):
        n += 1
    return sign | min(((e + 126) << 23) + n, 0x7F800000)


def _cell_midpoints(bits_val: int) -> tuple[Fraction, Fraction]:
    """Exact rational endpoints [m_lo, m_hi] of the binary32 rounding cell for finite bits_val."""
    sign = bits_val >> 31
    mag = bits_val & 0x7FFFFFFF
    assert mag < 0x7F800000
    f = _f32_to_fraction(bits_val)
    if mag == 0:
        step = Fraction(1, 1 << 150)
        return -step, step
    if sign == 0:
        prev_f = _f32_to_fraction(mag - 1)
        next_f = _f32_to_fraction(mag + 1) if mag + 1 < 0x7F800000 else f + Fraction(1 << 104, 1)
        return (prev_f + f) / 2, (f + next_f) / 2
    prev_f = _f32_to_fraction(0x80000000 | (mag + 1)) if mag + 1 < 0x7F800000 else f - Fraction(1 << 104, 1)
    next_f = _f32_to_fraction(0x80000000 | (mag - 1)) if mag > 1 else Fraction(0)
    return (prev_f + f) / 2, (f + next_f) / 2


def _round_mpf_f32(v, x: int, name: str, tie_tol_bits: int | None) -> int:
    """Round a high-precision mpf to binary32; if tie_tol_bits is set, reject unresolved near-ties."""
    from mpmath import mp, mpf
    if v == 0:
        return x & 0x80000000 if (x << 1) & 0xFFFFFFFF == 0 or name == "sinpi" else 0
    sign, av = (0x80000000 if v < 0 else 0), abs(v)
    e = max(int(mp.floor(mp.log(av, 2))), -126)
    q = av * mpf(2) ** (23 - e)
    n = int(mp.floor(q))
    rest = q - n
    if tie_tol_bits is not None and abs(rest - 0.5) < mpf(2) ** (-tie_tol_bits):
        raise ArithmeticError(f"{name}({x:#x}): unresolved near-tie at {mp.prec}-bit prec")
    n += rest > 0.5 or (rest == 0.5 and (n & 1))
    return sign | min(((e + 126) << 23) + n, 0x7F800000)


def _exact_algebraic(name: str, x: int) -> int | None:
    """100% exact rational rounding for algebraic functions & sRGB linear segments."""
    f = _f32_to_fraction(x)
    if name == "srgb_encode" and abs(f) <= Fraction(31308, 10_000_000):
        return _round_fraction_f32(f * Fraction(323, 25), sign_if_zero=x & 0x80000000)
    if name == "srgb_decode" and abs(f) <= Fraction(4045, 100_000):
        return _round_fraction_f32(f * Fraction(25, 323), sign_if_zero=x & 0x80000000)
    if name == "sqrt" and f >= 0:
        if f == 0:
            return x & 0x80000000
        # Certify candidate y via exact rational squares m_lo^2 vs f vs m_hi^2.
        from mpmath import mp
        mp.prec = 200
        y = _round_mpf_f32(mp.sqrt(mp.mpf(f.numerator) / f.denominator), x, name, None)
        m_lo, m_hi = _cell_midpoints(y)
        if m_lo * m_lo < f < m_hi * m_hi:
            return y
        if m_lo * m_lo == f:
            return y if (y & 1) == 0 else y - 1
        if m_hi * m_hi == f:
            return y if (y & 1) == 0 else y + 1
        raise ArithmeticError(f"sqrt({x:#x}): rational cell check failed")
    if name == "rsqrt" and f > 0:
        from mpmath import mp
        mp.prec = 200
        y = _round_mpf_f32(1 / mp.sqrt(mp.mpf(f.numerator) / f.denominator), x, name, None)
        m_lo, m_hi = _cell_midpoints(y)
        # 1/sqrt(f) in (m_lo, m_hi) <=> m_lo^2 * f < 1 < m_hi^2 * f
        lo_p, hi_p = m_lo * m_lo * f, m_hi * m_hi * f
        if lo_p < 1 < hi_p:
            return y
        if lo_p == 1:
            return y if (y & 1) == 0 else y - 1
        if hi_p == 1:
            return y if (y & 1) == 0 else y + 1
        raise ArithmeticError(f"rsqrt({x:#x}): rational cell check failed")
    if name == "cbrt":
        if f == 0:
            return x & 0x80000000
        from mpmath import mp
        mp.prec = 200
        af = abs(f)
        y_pos = _round_mpf_f32(mp.cbrt(mp.mpf(af.numerator) / af.denominator), x & 0x7FFFFFFF, name, None)
        m_lo, m_hi = _cell_midpoints(y_pos)
        lo_c, hi_c = m_lo ** 3, m_hi ** 3
        sign = x & 0x80000000
        if lo_c < af < hi_c:
            return sign | y_pos
        if lo_c == af:
            return sign | (y_pos if (y_pos & 1) == 0 else y_pos - 1)
        if hi_c == af:
            return sign | (y_pos if (y_pos & 1) == 0 else y_pos + 1)
        raise ArithmeticError(f"cbrt({x:#x}): rational cell check failed")
    return None


def _iv_eval(name: str, f: Fraction):
    """Evaluate directed interval enclosure in mpmath.iv at current iv.prec, or return None."""
    from mpmath import iv
    xv = iv.mpf(f.numerator) / iv.mpf(f.denominator)
    if name == "exp":
        return iv.exp(xv)
    if name == "exp2":
        return iv.mpf(2) ** xv
    if name == "exp10":
        return iv.mpf(10) ** xv
    if name == "expm1":
        return iv.expm1(xv)
    if name == "log":
        return iv.log(xv)
    if name == "log2":
        return iv.log(xv) / iv.log(2)
    if name == "log10":
        return iv.log10(xv)
    if name == "log1p":
        return iv.log1p(xv)
    if name == "sin":
        return iv.sin(xv)
    if name == "cos":
        return iv.cos(xv)
    if name == "tan":
        return iv.tan(xv)
    if name in ("sinpi", "cospi"):
        # Exact rational reduction mod 2 to [-1, 1]
        rem = f - 2 * round(f / 2)
        if rem == -1:
            rem = Fraction(1)
        r = abs(rem)
        q = 1 - r if r > Fraction(1, 2) else r
        qv = iv.mpf(q.numerator) / iv.mpf(q.denominator)
        if name == "sinpi":
            if q == 0:
                return iv.mpf(0)
            s = -1 if rem < 0 else 1
            return s * (iv.sin(iv.pi * qv) if q <= Fraction(1, 4) else iv.cos(iv.pi * (iv.mpf(1) / 2 - qv)))
        c = iv.cos(iv.pi * qv) if q <= Fraction(1, 4) else iv.sin(iv.pi * (iv.mpf(1) / 2 - qv))
        return -c if r > Fraction(1, 2) else c
    if name == "sinh":
        return (iv.exp(xv) - iv.exp(-xv)) / 2 if abs(f) >= Fraction(1, 4) else iv.expm1(2 * xv) / (2 * iv.exp(xv))
    if name == "cosh":
        return (iv.exp(xv) + iv.exp(-xv)) / 2
    if name == "tanh":
        return iv.expm1(2 * xv) / (iv.exp(2 * xv) + 1) if f >= 0 else -iv.expm1(-2 * xv) / (iv.exp(-2 * xv) + 1)
    if name == "asinh":
        ax = abs(xv)
        val = iv.log1p(ax + (ax * ax) / (1 + iv.sqrt(1 + ax * ax)))
        return -val if f < 0 else val
    if name == "acosh":
        return iv.log(xv + iv.sqrt((xv - 1) * (xv + 1)))
    if name == "atanh":
        ax = abs(xv)
        val = iv.log1p(2 * ax / (1 - ax)) / 2
        return -val if f < 0 else val
    if name == "srgb_encode":
        ax = abs(xv)
        val = (1055 * (ax ** (iv.mpf(5) / 12)) - 55) / 1000
        return -val if f < 0 else val
    if name == "srgb_decode":
        ax = abs(xv)
        val = ((1000 * ax + 55) / 1055) ** (iv.mpf(12) / 5)
        return -val if f < 0 else val
    if name == "sigmoid":
        return 1 / (1 + iv.exp(-xv))
    if name == "silu":
        return xv / (1 + iv.exp(-xv))
    if name == "softplus":
        return xv + iv.log1p(iv.exp(-xv)) if f > 0 else iv.log1p(iv.exp(xv))
    if name == "lgamma":
        if f > 0:
            return iv.loggamma(xv)
        rem = abs(f - 2 * round(f / 2))
        q = 1 - rem if rem > Fraction(1, 2) else rem
        qv = iv.mpf(q.numerator) / iv.mpf(q.denominator)
        s = iv.sin(iv.pi * qv) if q <= Fraction(1, 4) else iv.cos(iv.pi * (iv.mpf(1) / 2 - qv))
        return iv.log(iv.pi / s) - iv.loggamma(1 - xv)
    return None


def _iv_forward_inverse(name: str, f: Fraction, x: int) -> int | None:
    """Certify inverse functions supported by mpmath.iv via strict forward containment."""
    if name not in ("asin", "acos", "atan", "lambert_w0"):
        return None
    from mpmath import iv, mp
    mp.prec = 400
    xf = mp.mpf(f.numerator) / f.denominator
    if name == "asin":
        y = _round_mpf_f32(mp.asin(xf), x, name, None)
        fwd, inc = lambda t: iv.sin(t), True
    elif name == "acos":
        y = _round_mpf_f32(mp.acos(xf), x, name, None)
        fwd, inc = lambda t: iv.cos(t), False
    elif name == "atan":
        y = _round_mpf_f32(mp.atan(xf), x, name, None)
        fwd, inc = lambda t: iv.tan(t), True
    else:
        y = _round_mpf_f32(mp.lambertw(xf).real, x, name, None)
        fwd, inc = lambda t: t * iv.exp(t), True

    m_lo, m_hi = _cell_midpoints(y)
    check_lo, check_hi = True, True
    if name in ("asin", "atan"):
        # Principal range is (-pi/2, pi/2); if a rounding-cell midpoint crosses +/-pi/2,
        # that side of the cell is automatically satisfied for every finite input.
        if y == 0x3FC90FDB:  # float(+pi/2)
            check_hi = False
        elif y == 0xBFC90FDB:  # float(-pi/2)
            check_lo = False
    elif name == "acos":
        # Principal range is (0, pi); cos is strictly decreasing on [0, pi].
        if y == 0x00000000:
            check_lo = False
        elif y == 0x40490FDB:  # float(pi)
            check_hi = False
    elif name == "lambert_w0" and m_lo < -1:
        m_lo = Fraction(-1)

    for prec in (80, 200, 400, 800):
        iv.prec = prec
        target = iv.mpf(f.numerator) / iv.mpf(f.denominator)
        if inc:
            ok_lo = (not check_lo) or (fwd(iv.mpf(m_lo.numerator) / iv.mpf(m_lo.denominator)).b < target.a)
            ok_hi = (not check_hi) or (target.b < fwd(iv.mpf(m_hi.numerator) / iv.mpf(m_hi.denominator)).a)
        else:
            ok_lo = (not check_lo) or (target.b < fwd(iv.mpf(m_lo.numerator) / iv.mpf(m_lo.denominator)).a)
            ok_hi = (not check_hi) or (fwd(iv.mpf(m_hi.numerator) / iv.mpf(m_hi.denominator)).b < target.a)
        if ok_lo and ok_hi:
            return y
    raise ArithmeticError(f"{name}({x:#x}): forward interval failed to certify rounding cell for {y:#x}")


def _mp_reference(name: str, f: Fraction):
    from mpmath import mp, mpf
    xf = mpf(f.numerator) / f.denominator

    def erfcinv(c):
        x0 = mp.sqrt(-mp.log(c))
        for _ in range(40):
            tail = mp.erfc(x0)
            step = mp.log(tail / c) * tail * mp.exp(x0 * x0) * mp.sqrt(mp.pi) / 2
            x0 += step
            if abs(step) <= abs(x0) * mpf(2) ** (-(mp.prec - 40)):
                return x0
        raise ArithmeticError(f"erfcinv({c}): Newton iteration did not converge")

    if name == "erf":
        return mp.erf(xf)
    if name == "erfc":
        return mp.erfc(xf)
    if name == "erfinv":
        return erfcinv(1 - xf) if f > 0 else -erfcinv(1 + xf)
    if name == "ndtri":
        if f == Fraction(1, 2):
            return mpf(0)
        return (-1 if f < Fraction(1, 2) else 1) * mp.sqrt(2) * erfcinv(2 * min(xf, 1 - xf))
    if name == "gelu":
        return xf * mp.erfc(-xf / mp.sqrt(2)) / 2
    if name == "digamma":
        return mp.digamma(xf)
    if name == "bessel_i0":
        return mp.besseli(0, xf)
    if name == "bessel_j0":
        return mp.besselj(0, xf)
    raise KeyError(name)


def exact(name: str, x: int) -> int:
    """Bits of the correctly rounded binary32 result for finite x (certified interval where available)."""
    alg = _exact_algebraic(name, x)
    if alg is not None:
        return alg

    f = _f32_to_fraction(x)
    # Exact special rational points that would straddle 0 or exact integers in interval arithmetic
    if name in ("exp", "exp2", "exp10", "cosh", "bessel_i0", "bessel_j0", "erfc") and f == 0:
        return 0x3F800000
    if name in ("log", "log2", "log10") and f == 1:
        return 0
    if name == "exp2" and f.denominator == 1:
        return _round_fraction_f32(Fraction(1, 1) << f.numerator if f.numerator >= 0 else Fraction(1, 1 << -f.numerator))
    if name == "log2" and f > 0 and f.numerator & (f.numerator - 1) == 0 and f.denominator & (f.denominator - 1) == 0:
        return _round_fraction_f32(Fraction(f.numerator.bit_length() - f.denominator.bit_length()))
    if name == "exp10" and f.denominator == 1 and 0 <= f.numerator <= 10:
        return _round_fraction_f32(Fraction(10 ** f.numerator))
    if name == "log10" and f.denominator == 1 and f.numerator > 0:
        n, k = f.numerator, 0
        while n % 10 == 0:
            n //= 10
            k += 1
        if n == 1:
            return _round_fraction_f32(Fraction(k))
    if name == "lgamma" and f in (1, 2):
        return 0
    if name == "sigmoid" and f == 0:
        return 0x3F000000
    if name == "ndtri" and f == Fraction(1, 2):
        return 0
    if name in ("expm1", "log1p", "sin", "tan", "sinpi", "asin", "atan", "sinh", "tanh",
                "asinh", "atanh", "erf", "erfinv", "silu", "gelu", "lambert_w0") and f == 0:
        return x & 0x80000000
    if name == "acosh" and f == 1:
        return 0
    if name == "acos" and f == 1:
        return 0
    if name == "sinpi" and f.denominator == 1:
        return x & 0x80000000
    if name == "cospi" and f.denominator == 2 and (f.numerator & 1):
        return 0
    if name == "cospi" and f.denominator == 1:
        return 0x3F800000 if (f.numerator % 2 == 0) else 0xBF800000
    if name == "sinpi" and f.denominator == 2 and (f.numerator & 1):
        return 0x3F800000 if (f.numerator % 4 == 1) else 0xBF800000

    # Certified forward-interval inverse check (asin, acos, atan, lambert_w0)
    fwd_inv = _iv_forward_inverse(name, f, x)
    if fwd_inv is not None:
        return fwd_inv

    # Certified directed-interval evaluation via mpmath.iv (adaptive 80 -> 200 -> 400 -> 800 bits)
    from mpmath import iv, mp, mpf
    for prec in (80, 200, 400, 800):
        iv.prec = prec
        box = _iv_eval(name, f)
        if box is None:
            break
        mp.prec = prec
        lo_bits = _round_mpf_f32(mpf(box.a), x, name, None)
        hi_bits = _round_mpf_f32(mpf(box.b), x, name, None)
        if lo_bits == hi_bits:
            return lo_bits
    else:
        raise ArithmeticError(f"{name}({x:#x}): directed interval still straddles a rounding boundary at 800 bits")

    # Multi-precision fallback with adaptive escalation + forward check for erfinv/ndtri
    for prec, tol in ((200, 100), (400, 200), (800, 400)):
        mp.prec = prec
        val = _mp_reference(name, f)
        try:
            y = _round_mpf_f32(val, x, name, tol)
        except ArithmeticError:
            if prec == 800:
                raise
            continue
        if name in ("erfinv", "ndtri"):
            m_lo, m_hi = _cell_midpoints(y)
            lo_m = mpf(m_lo.numerator) / m_lo.denominator
            hi_m = mpf(m_hi.numerator) / m_hi.denominator
            if name == "erfinv":
                af = mpf(abs(f).numerator) / abs(f).denominator
                if f < 0:
                    lo_m, hi_m = -hi_m, -lo_m
                f_lo, f_hi = (mp.erf(lo_m), mp.erf(hi_m)) if abs(f) < Fraction(1, 2) else (mp.erfc(hi_m), mp.erfc(lo_m))
                tgt = af if abs(f) < Fraction(1, 2) else 1 - af
            else:
                # ndtri: Phi(m_lo) < p < Phi(m_hi)
                if f < Fraction(1, 2):
                    f_lo = mp.erfc(-lo_m / mp.sqrt(2)) / 2
                    f_hi = mp.erfc(-hi_m / mp.sqrt(2)) / 2
                    tgt = mpf(f.numerator) / f.denominator
                else:
                    f_lo = mp.erfc(hi_m / mp.sqrt(2)) / 2
                    f_hi = mp.erfc(lo_m / mp.sqrt(2)) / 2
                    tgt = mpf((1 - f).numerator) / (1 - f).denominator
            margin = max(abs(tgt), abs(f_lo), abs(f_hi)) * mpf(2) ** (-tol)
            if not (f_lo + margin < tgt < f_hi - margin):
                if prec == 800:
                    raise ArithmeticError(f"{name}({x:#x}): forward containment check failed for {y:#x}")
                continue
        return y
    raise ArithmeticError(f"{name}({x:#x}): could not certify rounding")


def build(directory: str) -> str:
    out = f"{directory}/prove"
    subprocess.run(["cc", "-O3", "-std=c11", "-Wall", "-Werror", "-ffp-contract=off", "-I", str(GENERATED),
                    str(HERE / "prove.c"), "-o", out, "-lm", "-lpthread"], check=True)
    return out


def validate_step_and_threads(step: int, threads: int) -> None:
    if not isinstance(step, int) or step < 1 or step > (1 << 28) or (step & (step - 1)):
        raise ValueError(f"step must be a power of two in [1, 2^28], got {step!r}")
    if not isinstance(threads, int) or not (1 <= threads <= 16):
        raise ValueError(f"threads must be in [1, 16], got {threads!r}")


def _check_near_batch(args: tuple[str, list[tuple[int, int]]]) -> list[str]:
    name, pairs = args
    return [f"{x:08x}" for x, y in pairs if exact(name, x) != y]


def prove(name: str, step: int = 1, threads: int = 8, binary: str | None = None,
          pool: ProcessPoolExecutor | None = None) -> dict:
    """Check one function on every `step`-th float. Returns its certificate."""
    validate_step_and_threads(step, threads)
    with tempfile.TemporaryDirectory() as tmp:
        binary = binary or build(tmp)
        lines = []
        for first in range(0, 16, threads):
            run = subprocess.run([binary, name, str(first), str(min(threads, 16 - first)), str(step)],
                                 check=True, capture_output=True, text=True)
            lines += [line.split() for line in run.stdout.splitlines()]
    near = [(int(x, 16), int(y, 16)) for kind, x, y, *_ in lines if kind == "near"]
    wrong = [x for kind, x, *_ in lines if kind == "bad"]
    if near:
        if threads > 1 and len(near) >= 256:
            batch = max(64, (len(near) + threads * 4 - 1) // (threads * 4))
            tasks = [(name, near[i:i + batch]) for i in range(0, len(near), batch)]
            if pool is not None:
                for bad_batch in pool.map(_check_near_batch, tasks):
                    wrong.extend(bad_batch)
            else:
                with ProcessPoolExecutor(max_workers=threads) as local_pool:
                    for bad_batch in local_pool.map(_check_near_batch, tasks):
                        wrong.extend(bad_batch)
        else:
            wrong.extend(_check_near_batch((name, near)))
    chunk_map: dict[int, str] = {}
    for parts in lines:
        if parts and parts[0] == "digest":
            c = int(parts[1])
            if c in chunk_map:
                raise RuntimeError(f"duplicate chunk {c} for {name}")
            chunk_map[c] = parts[2]
    if set(chunk_map) != set(range(16)):
        raise RuntimeError(f"incomplete chunk set for {name}: got {sorted(chunk_map)}")
    chunks = [chunk_map[c] for c in range(16)]
    return {"digest": add(chunks), "inputs": sum(-(-(1 << 28) // step) for _ in chunks), "wrong": len(wrong),
            "settled_exactly": len(near), "chunks": chunks, **({"examples": wrong[:8]} if wrong else {})}


def add(digests: list[str]) -> str:
    """Digests of separate inputs add up, half by half."""
    lo = sum(int(d[8:], 16) for d in digests) & 0xFFFFFFFF
    hi = sum(int(d[:8], 16) for d in digests) & 0xFFFFFFFF
    return f"{hi:08x}{lo:08x}"
