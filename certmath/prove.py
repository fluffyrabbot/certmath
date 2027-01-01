"""Prove a function correctly rounded on all 2^32 inputs.

`prove.c` screens every input in double precision: an outward-rounded interval around the reference,
or for the inverse functions `erfinv`, `ndtri` and `lambert_w0` a containment test at the two edges of
the answer's rounding cell. Each input it cannot decide ("near") is settled here by `exact`:

1. Exactly, in rationals (`Fraction`): `sqrt`, `rsqrt`, `cbrt`, the straight sRGB segments, and
   special points such as integer powers, exact logarithms, half turns, zeros and ones.
2. Otherwise in multi-precision floating point (`mpmath.mp`) at 200, 400 and 800 bits. An answer counts
   only when two successive precisions agree on it, their values differ by far less than the distance to
   the nearest rounding boundary, and that distance is at least 2^-100 ULP (2^-200, 2^-400 at the higher
   precisions). An apparent tie moves up a level, and raises ArithmeticError if 800 bits do not settle it.
3. For `asin`, `acos`, `atan`, `erfinv`, `ndtri` and `lambert_w0` the answer must also pass a forward check:
   F(lower edge of its cell) < x < F(upper edge), with a margin, where F is the function being inverted.

Step 2 trusts `mpmath.mp` to be accurate to well within its working precision. It is not interval
arithmetic: `mpmath.iv` is experimental, returns reversed or collapsed intervals on some of these
inputs, and is not used.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path
import re
import subprocess
import tempfile
from typing import BinaryIO, NamedTuple

from .emit import C, render
from .functions import FUNCTIONS

NAN, INF, SIGN, ONE = 0x7FC00000, 0x7F800000, 0x80000000, 0x3F800000
INVERSES = ("asin", "acos", "atan", "erfinv", "ndtri", "lambert_w0")
TIERS = ((200, 100), (400, 200), (800, 400))     # (working precision, a tie is closer than 2^-this ULP)
HERE = Path(__file__).resolve().parent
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
    """Exact rational boundaries of the rounding cell. At zero the sign selects the half-cell."""
    sign = bits_val >> 31
    mag = bits_val & 0x7FFFFFFF
    assert mag < 0x7F800000
    f = _f32_to_fraction(bits_val)
    if mag == 0:
        step = Fraction(1, 1 << 150)
        return (-step, Fraction(0)) if sign else (Fraction(0), step)
    if sign == 0:
        prev_f = _f32_to_fraction(mag - 1)
        next_f = _f32_to_fraction(mag + 1) if mag + 1 < 0x7F800000 else f + Fraction(1 << 104, 1)
        return (prev_f + f) / 2, (f + next_f) / 2
    prev_f = _f32_to_fraction(0x80000000 | (mag + 1)) if mag + 1 < 0x7F800000 else f - Fraction(1 << 104, 1)
    next_f = _f32_to_fraction(0x80000000 | (mag - 1)) if mag > 1 else Fraction(0)
    return (prev_f + f) / 2, (f + next_f) / 2


def _round_mpf_f32(v) -> tuple[int, object]:
    """(bits, distance): the nearest binary32 to a nonzero mpf, and how far v is from a tie, in ULPs."""
    from mpmath import mp, mpf
    if v == 0:
        raise ArithmeticError("a zero has no sign or scale here; exact zeros are settled in rationals")
    sign, av = (0x80000000 if v < 0 else 0), abs(v)
    e = max(mp.frexp(av)[1] - 1, -126)                       # floor(log2(av))
    q = mp.ldexp(av, 23 - e)
    n = int(mp.floor(q))
    rest = q - n
    n += rest > 0.5 or (rest == 0.5 and (n & 1))
    return sign | min(((e + 126) << 23) + n, INF), abs(rest - mpf(0.5))


def _guess(f: Fraction, root) -> int:
    """Candidate bits for an algebraic function; the caller proves or rejects them in rationals."""
    from mpmath import mp
    with mp.workprec(200):
        return _round_mpf_f32(root(mp, mp.mpf(f.numerator) / f.denominator))[0]


def _exact_algebraic(name: str, x: int, f: Fraction) -> int | None:
    """Exact rational rounding for algebraic functions & sRGB linear segments."""
    if name == "srgb_encode" and abs(f) <= Fraction(31308, 10_000_000):
        return _round_fraction_f32(f * Fraction(323, 25), sign_if_zero=x & 0x80000000)
    if name == "srgb_decode" and abs(f) <= Fraction(4045, 100_000):
        return _round_fraction_f32(f * Fraction(25, 323), sign_if_zero=x & 0x80000000)
    if name == "sqrt" and f >= 0:
        if f == 0:
            return x & 0x80000000
        y = _guess(f, lambda mp, v: mp.sqrt(v))
        m_lo, m_hi = _cell_midpoints(y)
        if m_lo * m_lo < f < m_hi * m_hi:
            return y
        if m_lo * m_lo == f:
            return y if (y & 1) == 0 else y - 1
        if m_hi * m_hi == f:
            return y if (y & 1) == 0 else y + 1
        raise ArithmeticError(f"sqrt({x:#x}): rational cell check failed")
    if name == "rsqrt" and f > 0:
        y = _guess(f, lambda mp, v: 1 / mp.sqrt(v))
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
        af = abs(f)
        y_pos = _guess(af, lambda mp, v: mp.cbrt(v))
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


def _exact_point(name: str, x: int, f: Fraction) -> int | None:
    """Bits where the true value is rational or infinite, which no finite precision could tell from a tie."""
    zero, integer = f == 0, f.denominator == 1
    if name in ("exp", "exp2", "exp10", "cos", "cosh", "bessel_i0", "bessel_j0", "erfc") and zero:
        return ONE
    if name in ("srgb_encode", "srgb_decode") and abs(f) == 1:
        return x
    if name in ("expm1", "log1p", "sin", "tan", "asin", "atan", "sinh", "tanh", "asinh", "atanh", "erf",
                "erfinv", "silu", "gelu", "lambert_w0") and zero:
        return x
    if name == "exp2" and integer:
        n = f.numerator
        if n >= 128:
            return INF
        if n <= -150:                            # 2^-150 is half the smallest float: a tie, to even
            return 0
        return _round_fraction_f32(Fraction(1 << n) if n >= 0 else Fraction(1, 1 << -n))
    if name == "exp10" and integer:
        n = f.numerator
        return INF if n > 38 else 0 if n < -45 else _round_fraction_f32(Fraction(10) ** n)
    if name in ("log", "log2", "log10"):
        if zero:
            return SIGN | INF
        if f == 1:
            return 0
    if name == "log2" and f.numerator & (f.numerator - 1) == 0 and f.denominator & (f.denominator - 1) == 0:
        return _round_fraction_f32(Fraction(f.numerator.bit_length() - f.denominator.bit_length()))
    if name == "log10" and integer and f == 10 ** (len(str(f.numerator)) - 1):
        return _round_fraction_f32(Fraction(len(str(f.numerator)) - 1))
    if name == "log1p" and f == -1:
        return SIGN | INF
    if name == "sinpi" and integer:
        return x & SIGN
    if name == "sinpi" and f.denominator == 2:
        return ONE if f.numerator % 4 == 1 else SIGN | ONE
    if name == "cospi" and integer:
        return SIGN | ONE if f.numerator % 2 else ONE
    if name == "cospi" and f.denominator == 2:
        return 0
    if name in ("acos", "acosh") and f == 1:
        return 0
    if name in ("atanh", "erfinv") and abs(f) == 1:
        return x & SIGN | INF
    if name == "rsqrt" and zero:
        return x | INF
    if name == "ndtri" and f in (0, Fraction(1, 2), 1):
        return SIGN | INF if zero else INF if f == 1 else 0
    if name == "sigmoid" and zero:
        return 0x3F000000
    if name == "lgamma":
        if f <= 0 and integer:
            return INF
        if f in (1, 2):
            return 0
    if name == "digamma" and f <= 0 and integer:
        return (x ^ SIGN) | INF if zero else NAN
    return None


def _in_domain(name: str, f: Fraction) -> bool:
    if name in ("log", "log2", "log10", "sqrt", "rsqrt"):
        return f >= 0
    if name == "log1p":
        return f >= -1
    if name == "acosh":
        return f >= 1
    if name in ("asin", "acos", "atanh", "erfinv"):
        return abs(f) <= 1
    if name == "ndtri":
        return 0 <= f <= 1
    if name == "lambert_w0":                     # the two floats around -1/e
        return f >= _f32_to_fraction(0xBEBC5AB1)
    return True


def _half_turn(mp, f: Fraction) -> tuple[object, object]:
    """(sin, cos) of pi f, reducing f exactly first."""
    rem = f - 2 * round(f / 2)
    r = abs(rem)
    q = 1 - r if r > Fraction(1, 2) else r
    small = min(q, Fraction(1, 2) - q)
    s, c = mp.sin(mp.pi * small.numerator / small.denominator), mp.cos(mp.pi * small.numerator / small.denominator)
    if q > Fraction(1, 4):
        s, c = c, s
    return -s if rem < 0 else s, -c if r > Fraction(1, 2) else c


def _reference(name: str, f: Fraction):
    """The mathematical function at f, at mpmath's current working precision."""
    from mpmath import mp, mpf
    v = mpf(f.numerator) / f.denominator

    def odd(g):
        return -g(-v) if f < 0 else g(v)

    def erfcinv(c):
        x0 = mp.sqrt(-mp.log(c))
        for _ in range(40):
            tail = mp.erfc(x0)
            step = mp.log(tail / c) * tail * mp.exp(x0 * x0) * mp.sqrt(mp.pi) / 2
            x0 += step
            if abs(step) <= abs(x0) * mpf(2) ** (-(mp.prec - 40)):
                return x0
        raise ArithmeticError(f"erfcinv({c}): Newton iteration did not converge")

    def lgamma():
        if f > 0:
            return mp.loggamma(v)
        return mp.log(mp.pi / abs(_half_turn(mp, f)[0])) - mp.loggamma(1 - v)

    return {
        "exp": lambda: mp.exp(v), "exp2": lambda: mpf(2) ** v, "exp10": lambda: mpf(10) ** v,
        "expm1": lambda: mp.expm1(v), "log": lambda: mp.log(v), "log2": lambda: mp.log(v) / mp.log(2),
        "log10": lambda: mp.log(v) / mp.log(10), "log1p": lambda: mp.log1p(v),
        "sin": lambda: mp.sin(v), "cos": lambda: mp.cos(v), "tan": lambda: mp.tan(v),
        "sinpi": lambda: _half_turn(mp, f)[0], "cospi": lambda: _half_turn(mp, f)[1],
        "asin": lambda: mp.asin(v), "acos": lambda: mp.acos(v), "atan": lambda: mp.atan(v),
        "sinh": lambda: odd(lambda a: (mp.expm1(a) - mp.expm1(-a)) / 2),
        "cosh": lambda: (mp.exp(v) + mp.exp(-v)) / 2,
        "tanh": lambda: odd(lambda a: -mp.expm1(-2 * a) / (1 + mp.exp(-2 * a))),
        "asinh": lambda: odd(lambda a: mp.log1p(a + a * a / (1 + mp.sqrt(1 + a * a)))),
        "acosh": lambda: mp.log1p((v - 1) + mp.sqrt((v - 1) * (v + 1))),
        "atanh": lambda: odd(lambda a: mp.log1p(2 * a / (1 - a)) / 2),
        "srgb_encode": lambda: odd(lambda a: (1055 * a ** (mpf(5) / 12) - 55) / 1000),
        "srgb_decode": lambda: odd(lambda a: ((1000 * a + 55) / 1055) ** (mpf(12) / 5)),
        "erf": lambda: mp.erf(v), "erfc": lambda: mp.erfc(v),
        "erfinv": lambda: odd(lambda a: erfcinv(1 - a)),
        "ndtri": lambda: (-1 if f < Fraction(1, 2) else 1) * mp.sqrt(2) * erfcinv(2 * min(v, 1 - v)),
        "sigmoid": lambda: 1 / (1 + mp.exp(-v)), "silu": lambda: v / (1 + mp.exp(-v)),
        "gelu": lambda: v * mp.erfc(-v / mp.sqrt(2)) / 2,
        "softplus": lambda: v + mp.log1p(mp.exp(-v)) if f > 0 else mp.log1p(mp.exp(v)),
        "lgamma": lgamma, "digamma": lambda: mp.digamma(v), "lambert_w0": lambda: mp.lambertw(v).real,
        "bessel_i0": lambda: mp.besseli(0, v), "bessel_j0": lambda: mp.besselj(0, v),
    }[name]()


def _forward_check(name: str, f: Fraction, y: int, tol: int) -> bool:
    """Whether x lies strictly inside F(rounding cell of y), F being what `name` inverts, with a margin."""
    from mpmath import mp, mpf
    m_lo, m_hi = _cell_midpoints(y)
    # The principal range ends at +-pi/2, or at 0 and pi, inside the cell of the float nearest to it.
    # F turns around or has its pole there, and no finite x is beyond: that edge holds by itself.
    below_all = (name, y) in (("asin", 0xBFC90FDB), ("atan", 0xBFC90FDB), ("acos", 0))
    above_all = (name, y) in (("asin", 0x3FC90FDB), ("atan", 0x3FC90FDB), ("acos", 0x40490FDB))
    if name == "lambert_w0":
        m_lo = max(m_lo, Fraction(-1))
    lo, hi = (mpf(m.numerator) / m.denominator for m in (m_lo, m_hi))
    target = mpf(f.numerator) / f.denominator
    if name == "ndtri" and f >= Fraction(1, 2):              # by symmetry: keep the small tail's accuracy
        target, lo, hi = 1 - target, -hi, -lo
    if name == "erfinv":
        if f < 0:
            target, lo, hi = -target, -hi, -lo
        if target >= 0.5:
            target, lo, hi = 1 - target, hi, lo
            forward = mp.erfc
        else:
            forward = mp.erf
    else:
        forward = {"asin": mp.sin, "acos": mp.cos, "atan": mp.tan, "lambert_w0": lambda w: w * mp.exp(w),
                   "ndtri": lambda s: mp.erfc(-s / mp.sqrt(2)) / 2}[name]
    if name == "acos":                                       # decreasing
        lo, hi, below_all, above_all = hi, lo, above_all, below_all
    f_lo, f_hi = forward(lo), forward(hi)
    margin = max(abs(target), abs(f_lo), abs(f_hi)) * mpf(2) ** -(mp.prec - (mp.prec - tol) // 4)
    return (below_all or f_lo + margin < target) and (above_all or target < f_hi - margin)


def exact(name: str, x: int) -> int:
    """Bits of the correctly rounded binary32 result of `name` at the binary32 bit pattern x.

    x must be finite and in the function's domain, endpoints and poles included (`log` at 0, `atanh` at
    +-1, `lgamma` at -3); NaNs, infinities and out-of-domain inputs raise ValueError. Raises
    ArithmeticError rather than guess if 800 bits cannot separate the value from a rounding boundary.
    """
    if type(x) is not int or not 0 <= x <= 0xFFFFFFFF:
        raise ValueError(f"{name}: not a binary32 bit pattern: {x!r}")
    if x & 0x7FFFFFFF >= INF:
        raise ValueError(f"{name}({x:#x}): exact() is defined for finite inputs only")
    f = _f32_to_fraction(x)
    if not _in_domain(name, f):
        raise ValueError(f"{name}({x:#x}): outside the function's domain")
    for settle in (_exact_point, _exact_algebraic):
        y = settle(name, x, f)
        if y is not None:
            return y

    from mpmath import mp, mpf
    before = None                                            # (bits, value) one precision down
    for prec, tol in TIERS:
        with mp.workprec(prec):
            v = _reference(name, f)
            y, to_tie = _round_mpf_f32(v)
            if to_tie < mpf(2) ** -tol:
                before = None
                continue
            if before is not None and before[0] == y:
                ulp = mp.ldexp(mpf(1), max(mp.frexp(abs(v))[1] - 24, -149))
                agree = abs(v - before[1]) < ulp * to_tie * mpf(2) ** -16
                if agree and (name not in INVERSES or _forward_check(name, f, y, tol)):
                    return y
            before = y, v
    raise ArithmeticError(f"{name}({x:#x}): unresolved near-tie at {TIERS[-1][0]} bits")


def build(directory: str, *, prover_c: bytes | None = None) -> str:
    """Compile a private snapshot from the same in-memory recipes used for the certificate hashes."""
    snapshot = Path(directory)
    (snapshot / C.file).write_text(render(C, FUNCTIONS), encoding="utf-8", newline="\n")
    source = snapshot / "prove.c"
    source.write_bytes(prover_c if prover_c is not None else (HERE / "prove.c").read_bytes())
    out = str(snapshot / "prove")
    subprocess.run(["cc", "-O3", "-std=c11", "-Wall", "-Werror", "-ffp-contract=off", "-I", directory,
                    source, "-o", out, "-lm", "-lpthread"], check=True)
    return out


def validate_step_and_threads(step: int, threads: int) -> None:
    if type(step) is not int or step < 1 or step > (1 << 28) or (step & (step - 1)):
        raise ValueError(f"step must be a power of two in [1, 2^28], got {step!r}")
    if type(threads) is not int or not (1 <= threads <= 16):
        raise ValueError(f"threads must be in [1, 16], got {threads!r}")


# The wire format is the exact ASCII output of prove.c, including each terminating newline.
BAD_EXAMPLES = 8
NEAR_BATCH = 64
_COUNT = rb"(0|[1-9][0-9]{0,8})"
_DIGEST = re.compile(rb"digest ([0-9]|1[0-5]) ([0-9a-f]{16}) " + b" ".join([_COUNT] * 3) + rb"\n")
_NEAR = re.compile(rb"near ([0-9a-f]{8}) ([0-9a-f]{8})\n")
_BAD = re.compile(rb"bad ([0-9a-f]{8}) ([0-9a-f]{8}) [0-9a-f]{8}\n")


class Chunk(NamedTuple):
    digest: str
    checked: int
    bad_count: int
    near_count: int


def _read_chunks(stream: BinaryIO, name: str, first: int, count: int, step: int,
                 on_near: Callable[[int, int], None] | None, examples: list[str] | None) -> list[Chunk]:
    """Workers interleave, but within each chunk inputs increase and the digest comes last."""
    batch = range(first, first + count)
    expected = ((1 << 28) + step - 1) // step
    chunks: dict[int, Chunk] = {}
    last = [-1] * 16
    bad_lines, near_lines = [0] * 16, [0] * 16
    while line := stream.readline(64):           # even a missing newline cannot grow the buffer
        if match := _DIGEST.fullmatch(line):
            c = int(match[1])
            if c not in batch or c in chunks:
                raise RuntimeError(f"{name}: unexpected or duplicate digest for chunk {c}")
            checked, bad, near = map(int, match.groups()[2:])
            if checked != expected or bad + near > checked:
                raise RuntimeError(f"{name}: invalid totals for chunk {c}: {line!r}")
            if bad_lines[c] != min(bad, BAD_EXAMPLES) or near_lines[c] != near:
                raise RuntimeError(f"{name}: record counts disagree with digest for chunk {c}")
            chunks[c] = Chunk(match[2].decode("ascii"), checked, bad, near)
            continue

        near_record = _NEAR.fullmatch(line)
        match = near_record or _BAD.fullmatch(line)
        if not match:
            raise RuntimeError(f"{name}: malformed prover record: {line!r}")
        x = int(match[1], 16)
        c, offset = divmod(x, 1 << 28)
        if c not in batch or c in chunks or x <= last[c] or offset % step:
            raise RuntimeError(f"{name}: unexpected input {x:08x} for chunk {c}")
        last[c] = x
        if near_record:
            near_lines[c] += 1
            if on_near is not None:
                on_near(x, int(match[2], 16))
        else:
            bad_lines[c] += 1
            if bad_lines[c] > BAD_EXAMPLES:
                raise RuntimeError(f"{name}: too many bad examples for chunk {c}")
            if examples is not None and len(examples) < BAD_EXAMPLES:
                examples.append(match[1].decode("ascii"))
    if missing := set(batch) - chunks.keys():
        raise RuntimeError(f"{name}: missing digest for chunks {sorted(missing)}")
    return [chunks[c] for c in batch]


def run_chunks(binary: str, name: str, first: int, count: int, step: int, *,
               on_near: Callable[[int, int], None] | None = None, examples: list[str] | None = None) -> list[Chunk]:
    """Stream and reconcile one invocation of the C screen. Fingerprint-only callers omit on_near."""
    command = [binary, name, str(first), str(count), str(step)]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as worker:
        assert worker.stdout is not None
        try:
            chunks = _read_chunks(worker.stdout, name, first, count, step, on_near, examples)
        except BaseException:
            worker.kill()                       # do not wait for the rest of a failed sweep
            raise
        if worker.wait():
            raise subprocess.CalledProcessError(worker.returncode, command)
    return chunks


def _check_near_batch(args: tuple[str, list[tuple[int, int]]]) -> tuple[int, list[str]]:
    name, pairs = args
    wrong, examples = 0, []
    for x, y in pairs:
        if exact(name, x) != y:
            wrong += 1
            if len(examples) < BAD_EXAMPLES:
                examples.append(f"{x:08x}")
    return wrong, examples


def prove(name: str, step: int = 1, threads: int = 8, binary: str | None = None,
          pool: ProcessPoolExecutor | None = None) -> dict:
    """Check one function on every `step`-th float. Returns its certificate."""
    validate_step_and_threads(step, threads)
    results: list[Chunk] = []
    examples: list[str] = []
    pending: list[tuple[int, int]] = []
    wrong = 0
    with ExitStack() as stack:
        if binary is None:
            binary = build(stack.enter_context(tempfile.TemporaryDirectory()))

        def settle() -> None:
            nonlocal pool, wrong
            if threads > 1 and len(pending) >= 4 * NEAR_BATCH:
                if pool is None:
                    pool = stack.enter_context(ProcessPoolExecutor(max_workers=threads))
                tasks = ((name, pending[i:i + NEAR_BATCH]) for i in range(0, len(pending), NEAR_BATCH))
                answers = pool.map(_check_near_batch, tasks)
            else:
                answers = [_check_near_batch((name, pending))]
            for errors, inputs in answers:
                wrong += errors
                examples.extend(inputs[:BAD_EXAMPLES - len(examples)])
            pending.clear()

        def on_near(x: int, y: int) -> None:
            pending.append((x, y))
            if len(pending) == 4 * threads * NEAR_BATCH:  # bound both queued work and returned results
                settle()

        for first in range(0, 16, threads):
            results.extend(run_chunks(binary, name, first, min(threads, 16 - first), step,
                                      on_near=on_near, examples=examples))
        if pending:
            settle()
    chunks = [r.digest for r in results]
    wrong += sum(r.bad_count for r in results)
    return {"digest": add(chunks), "inputs": sum(r.checked for r in results), "wrong": wrong,
            "settled_exactly": sum(r.near_count for r in results), "chunks": chunks,
            **({"examples": examples} if wrong else {})}


def add(digests: list[str]) -> str:
    """Digests of separate inputs add up, half by half."""
    lo = sum(int(d[8:], 16) for d in digests) & 0xFFFFFFFF
    hi = sum(int(d[:8], 16) for d in digests) & 0xFFFFFFFF
    return f"{hi:08x}{lo:08x}"
