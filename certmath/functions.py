"""The functions, each a short recipe over shared fixed-point pieces.

Reals are held as fixed point: "Q0.64" is a u64 counting units of 2^-64. Constants come
from their definitions at 100 digits, so there are no coefficients to trust; `prove.py`
then checks every one of the 2^32 inputs.
"""

from __future__ import annotations

import math
from decimal import Context, Decimal as D, DivisionByZero, InvalidOperation, Overflow, ROUND_HALF_EVEN, localcontext
from fractions import Fraction

from .ir import BOOL, U32, U64, Node, Table, clz, const, function, join, lookup, mulhi, mulhi32, select, wide, widen

# Every constant is computed while this module is imported, under one explicit context, so neither the
# caller's precision nor its rounding mode can reach a table, and the caller's own context is untouched.
# The matching __exit__ is the last line; a `with` block would indent the whole module.
_CONSTRUCTION = localcontext(Context(prec=100, rounding=ROUND_HALF_EVEN, Emin=-999999, Emax=999999, capitals=1,
                                     clamp=0, flags=[], traps=[InvalidOperation, DivisionByZero, Overflow]))
_CONSTRUCTION.__enter__()
LN2 = D(2).ln()


def _pi() -> D:
    def arctan_inverse(n):  # Machin's formula
        return sum(D((-1) ** k) / ((2 * k + 1) * D(n) ** (2 * k + 1)) for k in range(150))
    return 4 * (4 * arctan_inverse(5) - arctan_inverse(239))


PI = _pi()
TARGET = 61                      # polynomials are good to about 2^-TARGET
NAN, INF, SIGN, ONE = 0x7FC00000, 0x7F800000, 0x80000000, 0x3F800000
TINY = 0x39800000                # 2^-12: below it, x + x^3/3 rounds to x
SMALL = 0x3C800000               # 2^-6: below it, a series; above it, absolute accuracy will do


# ---- pieces -------------------------------------------------------------------------

def fix(x: D, bits: int) -> int:
    return int((x * D(2) ** bits).to_integral_value())


def largest_float_at_most(x: Fraction) -> int:
    """Bits of the largest positive normal float <= x."""
    e = math.floor(math.log2(x))
    e -= Fraction(2) ** e > x
    return ((e + 126) << 23) + math.floor(x / Fraction(2) ** (e - 23))


def slt(a: Node, b: Node | int) -> Node:
    """a < b as signed numbers."""
    return (a ^ SIGN) < (a._lift(b) ^ SIGN)


def clamp(x: Node, lo: int, hi: int) -> Node:
    x = select(x < lo, const(lo), x)
    return select(x < hi, x, const(hi))


def cases(*rules, otherwise: Node) -> Node:
    """The value of the first (condition, value) rule that holds."""
    for cond, value in reversed(rules):
        otherwise = select(cond, value if isinstance(value, Node) else const(value), otherwise)
    return otherwise


def times(x: Node, n: Node) -> Node:
    """u64 * u32, wrapping."""
    return wide(x.lo, n) + join(const(0), x.hi * n)


def negate_if(cond: Node, x: Node) -> Node:
    return select(cond, -x, x)


def split(ab: Node) -> tuple[Node, Node]:
    """(m, e) with |x| = m * 2^(e - 150), for the bits of a normal |x|."""
    return (ab & 0x7FFFFF) | 0x800000, ab >> 23


def split_any(ab: Node) -> tuple[Node, Node]:
    """split() for a subnormal too, which gets an exponent below 1."""
    small = ab < 0x800000
    n = clz(select(small, ab | 1, const(0x800000))) - 8
    return ((ab << n) & 0x7FFFFF) | 0x800000, (ab >> 23) + widen(small) - n


def scales(e: Node) -> tuple[Node, Node]:
    """How far a biased exponent is (above, below) that of 1."""
    return select(e < 127, const(0), e - 127), select(e < 127, const(127) - e, const(0))


def horner(v: Node, vmax: float, coeffs: list, unit: int, alternate=False, pick: Node | None = None, target=TARGET) -> Node:
    """|c0 + c1 v + c2 v^2 + ...| for v in Q0.64 below vmax, to about 2^-target and with `unit` fraction bits.

    `alternate` makes it c0 - c1 v + c2 v^2 - ... With `pick`, each coefficient is a pair,
    and `pick` chooses the second. The small far terms are summed in 32 bits.
    """
    pairs = [c if isinstance(c, tuple) else (c, c) for c in coeffs]

    def bound(i):
        return float(sum(max(map(abs, c)) * D(vmax) ** n for n, c in enumerate(pairs[i:])))

    def coefficient(i, bits, ty):
        a, b = (const(fix(abs(c), bits), ty) for c in pairs[i])
        return a if a is b else select(pick, b, a)

    def step(i, bits, ty, rest):  # the sum from term i on, given v times the sum after it, both without their signs
        c = coefficient(i, bits, ty)
        if alternate == (min(pairs[i]) * min(pairs[i + 1]) < 0):
            return c + rest
        assert float(min(map(abs, pairs[i]))) > vmax * bound(i + 1), "a partial sum could change sign"
        return c - rest

    def scale(i):                 # fraction bits a u32 can give to the sum from term i on
        return math.floor(32 - math.log2(bound(i)))

    last = len(pairs) - 1
    tail = next((i for i in range(1, last + 1) if vmax ** i * 2.0 ** -scale(i) <= 2.0 ** -target), None)
    if tail is None:
        total, i = coefficient(last, unit, U64), last
    else:
        bits, total = scale(tail), coefficient(last, scale(tail), U32)
        assert max(max(map(abs, c)) for c in pairs[tail:]) * 2 ** bits < 2 ** 32 - 1, "scale v up first"
        for i in range(last - 1, tail - 1, -1):
            total = step(i, bits, U32, wide(v.hi, total).hi)
        coarse = 2.0 ** -32 * bound(tail) * vmax ** (tail - 1) <= 2.0 ** -target
        product = wide(v.hi, total) if coarse else mulhi32(v, total)
        shift = bits + 32 - unit
        i = tail - 1
        total = step(i, unit, U64, product >> shift if shift >= 0 else product << -shift)
    for i in range(i - 1, -1, -1):
        total = step(i, unit, U64, mulhi(v, total))
    return total


def series(term, vmax: float, target=TARGET) -> list:
    """The terms of a power series that matter for v below vmax."""
    out = []
    for n in range(40):
        c = term(n)
        if float(max(c) if isinstance(c, tuple) else abs(c)) * vmax ** n < 2.0 ** -(target + 3):
            return out
        out.append(c)
    raise ValueError("series converges too slowly")


def signed_series(r: Node, s: Node, rmax: float, term, plus: Node, target=TARGET) -> Node:
    """c0 + c1 r + c2 r^2 + ... in Q1.63, or with r negated unless `plus`, for r and s = r^2 in Q0.64.

    c0 and c1 count as positive: if they are not, the caller flips the answer or `plus`.
    """
    smax = rmax ** 2
    even = horner(s, smax, series(lambda n: term(2 * n), smax, target), 63, target=target)
    odd = mulhi(r, horner(s, smax, series(lambda n: term(2 * n + 1), smax, target), 63, target=target))
    return select(plus, even + odd, even - odd)


@function(U32, BOOL, U32)
def certmath_internal_round(q, inexact, u):
    """Round q * 2^(u - 149), or a little more if inexact, to the nearest float, ties to even."""
    room = const(8) - clz(q)
    drop = select(slt(room, -u), -u, room)
    kept = q >> drop
    rest = ((q - (kept << drop)) << 1) + widen(inexact)
    return ((u + drop) << 23) + kept + widen((const(1) << drop) < rest + (kept & 1))


def rounded(m: Node, e: Node) -> Node:
    """Bits of the float nearest m * 2^(e - 63), for a nonzero u64 m that stands for an inexact value."""
    n = clz(m)
    return certmath_internal_round((m << n).hi >> 1, const(1, BOOL), e - n + 119)


def normalized(whole: Node, frac: Node) -> tuple[Node, Node]:
    """whole + frac, a u32 and a Q0.64, as rounded() takes it."""
    some = ~whole.eq(0)
    n = clz(whole | 1)
    m = select(some, (join(frac.hi, whole) << n) | widen((frac.lo >> 1) >> (const(31) - n)), frac)
    return m, select(some, const(31) - n, const(-1))


def odd_function(x: Node, term, large, *rules, alternate=False) -> Node:
    """x below 2^-12, x (c0 + c1 x^2 + ...) below 2^-6, then rounded(*large(|x|)); odd. `rules` go first."""
    ab = x & 0x7FFFFFFF
    m, e = split(clamp(ab, TINY, SMALL))
    v = widen(m) << (e - 86)
    v = mulhi(v, v)
    near = mulhi(widen(m) << 40, horner(v, 2.0 ** -12, series(term, 2.0 ** -12), 63, alternate=alternate))
    far, far_e = large(ab)
    small = ab < SMALL
    bits = rounded(select(small, near, far), select(small, e - 126, far_e))
    return cases((const(INF) < ab, NAN), *rules, (ab < TINY, x), otherwise=bits | (x & SIGN))


# ---- division and square root -----------------------------------------------------------

@function(U64, U64)
def certmath_internal_divide(n, d):
    """n / d in Q0.64, for n < d and d >= 2^63."""
    r = const(fix(D(24) / 17, 32)) - wide(d.hi, fix(D(16) / 17, 32)).hi     # 2^63 / d within 1/17
    for _ in range(3):
        r = (wide(r, ~wide(d.hi, r).hi) >> 31).lo
    r = r - 2                                                               # now never too big
    h = ((const(1 << 63, U64) - mulhi32(d, r)) << 28) - widen((d.lo * r) >> 4)     # 1 - d r, to 2^-91
    h = h + (mulhi(h, h) >> 27)
    q = (wide(n.hi, r) << 1) + (wide(n.lo, r) >> 31)
    return q + (mulhi(q, h) >> 27)


def quotient(n: Node, d: Node) -> tuple[Node, Node]:
    """n / d for any nonzero u64s, as rounded() takes it."""
    a, b = clz(n), clz(d)
    return certmath_internal_divide((n << a) >> 1, d << b), b - a


@function(U64)
def certmath_internal_inverse_root(z):
    """1 / sqrt(z) in Q0.64, for z in [1, 4) in Q2.62; never too big."""
    big = ~(z.hi < SIGN)
    a, b = D("1.26411"), D("0.28637")             # a - b z is within 2.3% for z in [1, 2)
    root = D(2).sqrt()
    r = (select(big, const(fix(a / root, 32)), const(fix(a, 32)))
         - (wide(z.hi, select(big, const(fix(b / root, 32)), const(fix(b * 2, 32)))).hi << 1))
    for _ in range(3):
        r = (wide(r, const(3 << 30) - 3 - wide(z.hi, wide(r, r).hi).hi) >> 31).lo
    h = (const((1 << 62) - 3, U64) - mulhi(z, wide(r, r))) << 1             # (1 - z r^2) / 2
    hh = mulhi(h, h)
    return join(const(0), r) + mulhi32(h + hh + (hh >> 1), r)


def root(w: Node) -> tuple[Node, Node]:
    """(s, h) with sqrt(w) = s / 2^h, for a nonzero w in Q0.64 and s in Q1.63."""
    n = clz(w) & 0xFFFFFFFE
    return mulhi(w << n, certmath_internal_inverse_root(w << n)), n >> 1


def root_input(ab: Node) -> tuple[Node, Node]:
    """(z in Q2.62, h) with |x| = z * 4^h and z in [1, 4)."""
    m, e = split_any(ab)
    e = e + 151
    return widen(m) << ((e & 1) + 39), (e >> 1) - 139


@function(U32)
def certmath_sqrt_bits(x):
    """Square root."""
    z, h = root_input(x & 0x7FFFFFFF)
    return cases((const(INF) < (x & 0x7FFFFFFF), NAN), ((x & 0x7FFFFFFF).eq(0), x), (~(x < SIGN), NAN), (x.eq(INF), INF),
                 otherwise=rounded(mulhi(z, certmath_internal_inverse_root(z)), h + 1))


@function(U32)
def certmath_rsqrt_bits(x):
    """1 / sqrt(x)."""
    z, h = root_input(x & 0x7FFFFFFF)
    return cases((const(INF) < (x & 0x7FFFFFFF), NAN), ((x & 0x7FFFFFFF).eq(0), x | INF), (~(x < SIGN), NAN), (x.eq(INF), 0),
                 otherwise=rounded(certmath_internal_inverse_root(z), const(-1) - h))


# ---- 2^f and the exponentials ---------------------------------------------------------

EXP2 = Table("CERTMATH_INTERNAL_EXP2", U64, tuple(fix((LN2 * i / 16).exp(), 63) for i in range(16)))


@function(U64)
def certmath_internal_pow2(f):
    """2^f in Q1.63, for a fraction f in Q0.64."""
    g = f << 4
    c = LN2 / 16
    y = mulhi(g, horner(g, 1.0, series(lambda n: c ** (n + 1) / math.factorial(n + 1), 1.0), 64))
    t = lookup(EXP2, f.hi >> 28)
    return t + mulhi(t, y)


def fixed_product(m: Node, e: Node, c: D) -> tuple[Node, Node]:
    """(whole, fraction in Q0.64) of m * 2^(e - 150) * c, for e in 86..148 and c < 2."""
    c = fix(c, 95)
    p0 = wide(m, c & 0xFFFFFFFF)
    p1 = wide(m, c >> 32 & 0xFFFFFFFF) + widen(p0.hi)
    p2 = wide(m, c >> 64) + widen(p1.hi)
    top, t = widen(p2.hi), const(149) - e
    return (top >> t).lo, (join(p1.lo, p2.lo) >> t) | (top << (const(64) - t))


def negative_fixed(whole: Node, frac: Node) -> tuple[Node, Node]:
    return -whole - widen(~frac.eq(0)), -frac


def exponential(x: Node, tiny: int, overflow: int, underflow: int, scaled) -> Node:
    """2^(scaled |x|, signed); 1 below `tiny`, and the bit patterns where it leaves the floats."""
    ab, negative = x & 0x7FFFFFFF, ~(x < SIGN)
    whole, frac = scaled(*split(clamp(ab, tiny, underflow - 1)))
    down = negative_fixed(whole, frac)
    whole, frac = select(negative, down[0], whole), select(negative, down[1], frac)
    return cases(
        (const(INF) < ab, NAN),
        (ab < tiny, ONE),
        (negative & ~(ab < underflow), 0),
        (~negative & ~(ab < overflow), INF),
        otherwise=rounded(certmath_internal_pow2(frac), whole),
    )


@function(U32)
def certmath_exp_bits(x):
    """e^x."""
    # 0 at and below -150 ln 2, infinity from the midpoint above the largest float.
    top = (D(2) ** 128 - D(2) ** 103).ln()
    return exponential(x, 0x33000000, largest_float_at_most(Fraction(top)) + 1,
                       largest_float_at_most(Fraction(150 * LN2)) + 1,
                       lambda m, e: fixed_product(m, e, 1 / LN2))


@function(U32)
def certmath_exp2_bits(x):
    """2^x."""
    def exact(m, e):
        return (widen(m) >> (const(150) - e)).lo, widen(m) << (e - 86)
    return exponential(x, 0x33000000, 0x43000000, 0x43160000, exact)


@function(U32)
def certmath_exp10_bits(x):
    """10^x."""
    ten = D(10).ln()
    top = (D(2) ** 128 - D(2) ** 103).ln()
    return exponential(x, 0x32000000, largest_float_at_most(Fraction(top / ten)) + 1,
                       largest_float_at_most(Fraction(150 * LN2 / ten)) + 1,
                       lambda m, e: fixed_product(m, e + 1, ten / LN2 / 2))


@function(U32)
def certmath_expm1_bits(x):
    """e^x - 1."""
    ab, positive = x & 0x7FFFFFFF, x < SIGN
    # Small: x (1 + x/2 + x^2/6 + ...).
    m, e = split(clamp(ab, 0x33000000, SMALL))
    r = widen(m) << (e - 86)
    near = mulhi(widen(m) << 40, signed_series(r, mulhi(r, r), 2.0 ** -6, lambda n: D(1) / math.factorial(n + 1), positive))
    # Large: 2^w (2^f - 2^-w), or 1 - 2^f 2^w below zero.
    overflow = largest_float_at_most(Fraction((D(2) ** 128 - D(2) ** 103).ln())) + 1
    whole, frac = fixed_product(*split(clamp(ab, SMALL, overflow - 1)), 1 / LN2)
    down = negative_fixed(whole, frac)
    power, one = certmath_internal_pow2(select(positive, frac, down[1])), const(1 << 63, U64)
    shift = clamp(select(positive, whole, -down[0]), 0, 63)
    far = select(positive, power - (one >> shift), one - (power >> shift))
    small = ab < SMALL
    bits = rounded(select(small, near, far), select(small, e - 126, select(positive, whole, const(0))))
    return cases((const(INF) < ab, NAN), (ab < 0x33000000, x), (positive & ~(ab < overflow), INF),
                 otherwise=bits | (x & SIGN))


def halves(ab: Node) -> tuple[Node, Node, Node]:
    """(e^x / 2, e^-x / 2, w), the first two in units of 2^(w - 63)."""
    whole, frac = fixed_product(*split(clamp(ab, TINY, HALF_OVERFLOW - 1)), 1 / LN2)
    down = negative_fixed(whole, frac)
    return certmath_internal_pow2(frac) >> 1, certmath_internal_pow2(down[1]) >> clamp(whole - down[0] + 1, 0, 63), whole


HALF_OVERFLOW = largest_float_at_most(Fraction((D(2) ** 129 - D(2) ** 104).ln())) + 1


@function(U32)
def certmath_sinh_bits(x):
    """Hyperbolic sine."""
    def large(ab):
        up, down, w = halves(ab)
        return up - down, w
    return odd_function(x, lambda n: D(1) / math.factorial(2 * n + 1), large,
                        (~((x & 0x7FFFFFFF) < HALF_OVERFLOW), (x & SIGN) | INF))


@function(U32)
def certmath_cosh_bits(x):
    """Hyperbolic cosine."""
    ab = x & 0x7FFFFFFF
    up, down, w = halves(ab)
    return cases((const(INF) < ab, NAN), (ab < TINY, ONE), (~(ab < HALF_OVERFLOW), INF), otherwise=rounded(up + down, w))


# ---- logarithms -----------------------------------------------------------------------

# x = 2^k z with z in [0.699, 1.398), cut into 32 intervals. LOG_C[i] / 128 = c is close to
# 1/z, and exactly 1 in the interval around z = 1. So r = z c - 1 is exact, and there
# log(z) = r - r^2/2 + ... keeps full relative accuracy as it goes to zero.
LOG_START = 0x3F330000
RMAX = 2.0 ** -5.2               # |r| never exceeds this


def _reciprocals():
    ends = [Fraction(b & 0x7FFFFF | 0x800000, 1 << (24 - (b >= ONE)))
            for b in (LOG_START + (i << 18) for i in range(33))]
    for lo, hi in zip(ends, ends[1:]):
        c = 128 if lo <= 1 <= hi else round(256 / (lo + hi))
        assert max(abs(lo * c / 128 - 1), abs(hi * c / 128 - 1)) < RMAX
        yield c


LOG_C = Table("CERTMATH_INTERNAL_LOG_C", U32, tuple(_reciprocals()))


def _log_table(name: str, scale: D) -> Table:
    return Table(name, U64, tuple(fix(-(D(c) / 128).ln() * scale, 64) & (1 << 64) - 1 for c in LOG_C.values))


LOG_T = _log_table("CERTMATH_INTERNAL_LOG_T", D(1))
LOG2_T = _log_table("CERTMATH_INTERNAL_LOG2_T", 1 / LN2)
LOG10_T = _log_table("CERTMATH_INTERNAL_LOG10_T", 1 / D(10).ln())


def log1p_ratio(r: Node, s: Node, negative: Node, scale: D) -> Node:
    """scale * log(1 + r) / r in Q1.63, for |r| and s = r^2 in Q0.64."""
    return signed_series(r, s, RMAX, lambda n: scale / (n + 1), negative)


def logarithm(x: Node, scale: D, table: Table) -> Node:
    """scale * log(x)."""
    small = x < 0x800000
    n = clz(select(small, x | 1, const(0x800000))) - 8
    ix = (x << n) - (n << 23)                     # a subnormal gets an exponent below 1
    t = ix - LOG_START
    k = ((t ^ SIGN) >> 23) - 256
    z = ix - (k << 23)
    i = (t >> 18) & 31
    d = (((z & 0x7FFFFF) | 0x800000) << ((z >> 23) - 126)) * lookup(LOG_C, i) - SIGN
    negative = ~(d < SIGN)
    r = negate_if(negative, d) << 1               # |r| in Q0.32, exactly
    shift = clz(r | 1)
    p = mulhi32(log1p_ratio(join(const(0), r), wide(r, r), negative, scale), r << shift)
    # Near 1 the answer is p alone, to full relative accuracy.
    near = k.eq(0) & lookup(LOG_C, i).eq(128)
    # Elsewhere it is k log(2) + table + p, in 96-bit fixed point.
    part = (p >> shift) << 1
    parts = [(-widen(negative & ~part.eq(0)), negate_if(negative, part))]
    offset = 150                                  # keeps k + offset positive
    unit = scale * LN2
    kk = k + offset
    if unit == 1:
        parts.append((k, const(0, U64)))
    else:
        c = fix(unit, 96)
        low = wide(kk, c & 0xFFFFFFFF)
        mid = wide(kk, c >> 32 & 0xFFFFFFFF) + widen(low.hi)
        high = wide(kk, c >> 64) + widen(mid.hi)
        parts.append((high.hi, join(mid.lo, high.lo)))
        back = -fix(offset * unit, 64)
        parts.append((const(back >> 64), const(back, U64)))
    tab = lookup(table, i)
    parts.append((-(tab.hi >> 31), tab))
    hi, lo = parts[0]
    for h, l in parts[1:]:
        total = lo + l
        hi, lo = hi + h + widen(total < l), total
    below = ~(hi < SIGN)
    down = negative_fixed(hi, lo)
    hi, lo = select(below, down[0], hi), select(below, down[1], lo)
    m, e = normalized(hi, lo)
    bits = rounded(select(near, p | 1, m), select(near, -shift, e))
    sign = select(near, negative, below)
    return cases(
        (x.eq(0) | x.eq(SIGN), INF | SIGN),
        (~(x < INF + 1), NAN),
        (x.eq(INF), INF),
        (x.eq(ONE), 0),
        otherwise=bits | (widen(sign) << 31),
    )


@function(U32)
def certmath_log_bits(x):
    """Natural logarithm."""
    return logarithm(x, D(1), LOG_T)


@function(U32)
def certmath_log2_bits(x):
    """Base-2 logarithm."""
    return logarithm(x, 1 / LN2, LOG2_T)


@function(U32)
def certmath_log10_bits(x):
    """Base-10 logarithm."""
    return logarithm(x, 1 / D(10).ln(), LOG10_T)


@function(U64)
def certmath_internal_log2_fraction(z):
    """log2(z) in Q0.64, for z in [1, 2) in Q1.63."""
    t = (z.hi >> 8) + (ONE - 0x800000 - LOG_START)
    i, halve = (t >> 18) & 31, t >> 23
    r = mulhi32(z, lookup(LOG_C, i) << 24) << (const(2) - halve)
    negative = ~(r.hi < SIGN)
    r = negate_if(negative, r)
    p = mulhi(r, log1p_ratio(r, mulhi(r, r), negative, 1 / LN2)) << 1
    return lookup(LOG2_T, i) + negate_if(negative, p)


def natural(whole: Node, frac: Node) -> tuple[Node, Node]:
    """ln(2) (whole + frac), as rounded() takes it."""
    m, e = normalized(whole, frac)
    return mulhi(m, fix(LN2, 64)), e


@function(U32)
def certmath_log1p_bits(x):
    """ln(1 + x)."""
    ab, negative = x & 0x7FFFFFFF, ~(x < SIGN)
    m, e = split(clamp(ab, 0x33000000, SMALL))
    r = widen(m) << (e - 86)
    near = mulhi(widen(m) << 40, log1p_ratio(r, mulhi(r, r), negative, D(1)))
    # Large: half of 1 + x to 64 bits, or 1 - |x| exactly.
    m, k = split(clamp(ab, SMALL, INF - 1))
    above, below = scales(k)
    w = select(negative, -(widen(m) << (clamp(k, 0, 126) - 86)),
               ((widen(m) << 39) >> below) + (const(1 << 62, U64) >> clamp(above, 0, 63)))
    n = clz(w)
    whole, frac = select(negative, const(-1), above + 1) - n, certmath_internal_log2_fraction(w << n)
    down = negative_fixed(whole, frac)
    far, far_e = natural(select(negative, down[0], whole), select(negative, down[1], frac))
    small = ab < SMALL
    bits = rounded(select(small, near, far), select(small, e - 126, far_e))
    return cases((const(INF) < ab, NAN), (ab < 0x33000000, x), (x.eq(INF), INF), (x.eq(ONE | SIGN), INF | SIGN),
                 (negative & (const(ONE) < ab), NAN), otherwise=bits | (x & SIGN))


def log_plus_root(ab: Node, low: int, minus: bool) -> tuple[Node, Node]:
    """ln(x + sqrt(x^2 +- 1)), as rounded() takes it, for x from `low` up."""
    m, k = split(clamp(ab, low, INF - 1))
    above, below = scales(k)
    square, one = (wide(m, m) << 14) >> (below << 1), const(1 << 60, U64) >> clamp(above << 1, 0, 63)
    s, h = root(square - one if minus else square + one)
    total = ((widen(m) << 38) >> below) + (s >> h)          # a quarter of the sum, over 2^above
    n = clz(total)
    return natural(above + 2 - n, certmath_internal_log2_fraction(total << n))


def _arcsine_term(n: int) -> D:
    return D(math.comb(2 * n, n)) / (4 ** n * (2 * n + 1))


@function(U32)
def certmath_asinh_bits(x):
    """Inverse hyperbolic sine."""
    return odd_function(x, _arcsine_term, lambda ab: log_plus_root(ab, SMALL, False),
                        ((x & 0x7FFFFFFF).eq(INF), x), alternate=True)


@function(U32)
def certmath_acosh_bits(x):
    """Inverse hyperbolic cosine."""
    # Below 1, and for every x with its sign bit set, there is no answer.
    return cases((~(x < INF + 1) | (x < ONE), NAN), (x.eq(INF), INF), (x.eq(ONE), 0),
                 otherwise=rounded(*log_plus_root(x, ONE + 1, True)))


@function(U32)
def certmath_atanh_bits(x):
    """Inverse hyperbolic tangent."""
    def large(ab):                                # half of ln((1 + x) / (1 - x))
        m, k = split(clamp(ab, SMALL, ONE - 1))
        a, one = widen(m) << (k - 87), const(1 << 63, U64)
        q, e = quotient(one + a, one - a)
        n = clz(q)
        m, e = natural(e - n, certmath_internal_log2_fraction(q << n))
        return m, e - 1
    ab = x & 0x7FFFFFFF
    return odd_function(x, lambda n: D(1) / (2 * n + 1), large, (ab.eq(ONE), x ^ (ONE ^ INF)), (const(ONE) < ab, NAN))


# ---- sine and cosine --------------------------------------------------------------------

# 2/pi, laid out so that the 128 bits from bit e - 115 times m give |x| 2/pi modulo 4.
_BITS = fix(2 / PI * D(2) ** 91 / D(2) ** 128, 288)
TWO_OVER_PI = Table("CERTMATH_INTERNAL_TWO_OVER_PI", U32, tuple(_BITS >> (256 - 32 * i) & 0xFFFFFFFF for i in range(9)))


def _sine(n: int) -> D:
    return (PI / 2) ** n / math.factorial(n)


def turns(ab: Node) -> tuple[Node, Node, Node]:
    """|x| 2/pi modulo 4, for finite |x| >= 2^-12: 2 bits of quadrant, then 94 of fraction."""
    m, e = split(clamp(ab, TINY, INF - 1))
    j, b = (e - 115) >> 5, (e - 115) & 31
    w = [lookup(TWO_OVER_PI, j + i) for i in range(5)]
    w = [(w[i] << b) | ((w[i + 1] >> 1) >> (const(31) - b)) for i in range(4)]
    p2 = wide(m, w[2]) + widen(wide(m, w[3]).hi)
    p1 = wide(m, w[1]) + widen(p2.hi)
    return m * w[0] + p1.hi, p1.lo, p2.lo


def nearest_quadrant(p0: Node, p1: Node, p2: Node, turn: Node) -> tuple[Node, Node, Node, Node]:
    """(q, past, y, rest): the angle is q quarter turns plus y, or minus y if past; `rest` is y's next 32 bits."""
    past = ~((p0 & 0x20000000).eq(0))
    q = (p0 >> 30) + widen(past) + turn
    f0, f1, f2 = p0 << 2 | p1 >> 30, p1 << 2 | p2 >> 30, p2 << 2
    flip = select(past, const(0xFFFFFFFF), const(0))
    return q, past, join(f1 ^ flip, f0 ^ flip), f2 ^ flip          # 1 - fraction, to 2^-94


def leading(y: Node, rest: Node) -> tuple[Node, Node]:
    """(m, n) with y = m / 2^n, to 64 significant bits."""
    n = clz(y | 1)
    return (y << n) | widen((widen(rest) << n).hi), n


def sine_or_cosine(v: Node, pick: Node | None = None, cosine=False) -> Node:
    """sin(y pi/2) / y in Q1.63 for v = y^2, or cos(y pi/2) if `cosine`, or if `pick` says so."""
    term = {True: lambda n: _sine(2 * n), False: lambda n: _sine(2 * n + 1)}[cosine]
    if pick is not None:
        term = lambda n: (_sine(2 * n + 1), _sine(2 * n))
    return horner(v, 0.25, series(term, 0.25), 63, alternate=True, pick=pick)


@function(U32, U32)
def certmath_internal_quadrant(ab, turn):
    """sin(|x| + turn * pi/2), for finite |x| >= 2^-12."""
    q, past, y, rest = nearest_quadrant(*turns(ab), turn)
    odd = ~((q & 1).eq(0))
    ratio = sine_or_cosine(mulhi(y, y), pick=odd)
    near, n = leading(y, rest)
    bits = rounded(select(odd, ratio, mulhi(near, ratio)), select(odd, const(0), -n))
    return bits ^ (((q >> 1) ^ (widen(past & ~odd))) << 31)


@function(U32, U32)
def certmath_internal_half_turns(ab, turn):
    """sin(pi (|x| + turn/2)), for |x| from 2^-32 up to below 2^24."""
    m, e = split(clamp(ab, 0x2F800000, 0x4B7FFFFF))
    p = widen(m) << (e - 87)                      # 2|x| modulo 4, exactly
    q, past, y, rest = nearest_quadrant(p.hi, p.lo, const(0), turn)
    odd, whole = ~((q & 1).eq(0)), y.eq(0)
    ratio = sine_or_cosine(mulhi(y, y), pick=odd)
    near, n = leading(select(whole, const(1, U64), y), rest)
    bits = rounded(select(odd, ratio, mulhi(near, ratio)), select(odd, const(0), -n))
    return select(whole & ~odd, const(0), bits ^ (((q >> 1) ^ (widen(past & ~odd))) << 31))


@function(U32)
def certmath_sin_bits(x):
    """Sine, for every finite x."""
    ab = x & 0x7FFFFFFF
    return cases((~(ab < INF), NAN), (ab < 0x39800000, x), otherwise=certmath_internal_quadrant(ab, const(0)) ^ (x & SIGN))


@function(U32)
def certmath_cos_bits(x):
    """Cosine, for every finite x."""
    ab = x & 0x7FFFFFFF
    return cases((~(ab < INF), NAN), (ab < 0x39800000, ONE), otherwise=certmath_internal_quadrant(ab, const(1)))


@function(U32)
def certmath_tan_bits(x):
    """Tangent, for every finite x."""
    ab = x & 0x7FFFFFFF
    q, past, y, rest = nearest_quadrant(*turns(ab), const(0))
    odd, v = ~((q & 1).eq(0)), mulhi(y, y)
    near, n = leading(y, rest)
    sine, cosine = mulhi(near, sine_or_cosine(v)), sine_or_cosine(v, cosine=True)
    m, e = quotient(select(odd, cosine, sine), select(odd, sine, cosine))
    bits = rounded(m, select(odd, e + n, e - n)) | ((widen(past) ^ (q & 1)) << 31)
    return cases((~(ab < INF), NAN), (ab < TINY, x), otherwise=bits ^ (x & SIGN))


@function(U32)
def certmath_sinpi_bits(x):
    """sin(pi x), exact at whole and half numbers."""
    ab = x & 0x7FFFFFFF
    m, e = split_any(ab)                          # below 2^-32 it is pi x
    line = rounded(mulhi(widen(m) << 40, fix(PI / 4, 64)), e - 125)
    return cases((~(ab < INF), NAN), (ab.eq(0) | ~(ab < 0x4B800000), x & SIGN),
                 otherwise=select(ab < 0x2F800000, line, certmath_internal_half_turns(ab, const(0))) ^ (x & SIGN))


@function(U32)
def certmath_cospi_bits(x):
    """cos(pi x), exact at whole and half numbers."""
    ab = x & 0x7FFFFFFF
    return cases((~(ab < INF), NAN), (~(ab < 0x4B800000), ONE), otherwise=certmath_internal_half_turns(ab, const(1)))


# ---- inverse trigonometric functions ------------------------------------------------------

def _arctan(x: Fraction) -> D:
    """atan(x) for 0 <= x <= 1, halving the angle until the series is quick."""
    x, scale = D(x.numerator) / x.denominator, 1
    while x > D("0.01"):
        x, scale = x / (1 + (1 + x * x).sqrt()), scale * 2
    return scale * sum((-1) ** k * x ** (2 * k + 1) / (2 * k + 1) for k in range(30))


ATAN = Table("CERTMATH_INTERNAL_ATAN", U64, tuple(fix(_arctan(Fraction(i, 4)), 64) for i in range(5)))
HALF_PI = 0x3FC90FDB


@function(U64, U64)
def certmath_internal_arctan(n, d):
    """atan(n / d) in Q0.64, for n <= d and d from 2^60 up to below 2^61."""
    # With c = i/4 near n/d, atan(n/d) = atan(c) + atan((n - c d) / (d + c n)).
    a, b = n.hi, d.hi >> 3
    i = widen(~(a < b))
    for k in (3, 5, 7):
        i = i + widen(~(a < b * k))
    rest, whole = (n << 2) - times(d, i), (d << 2) + times(n, i)
    negative = ~(rest.hi < SIGN)
    up = clz(whole)
    r = certmath_internal_divide(negate_if(negative, rest) << up, whole << up)
    v = mulhi(r, r)
    p = mulhi(r, horner(v, 0.0157, series(lambda k: D(1) / (2 * k + 1), 0.0157), 63, alternate=True)) << 1
    return lookup(ATAN, i) + negate_if(negative, p)


@function(U32)
def certmath_atan_bits(x):
    """Inverse tangent."""
    def large(ab):
        m, k = split(clamp(ab, SMALL, INF - 1))
        above, below = scales(k)
        over, m, one = ~(ab < ONE), widen(m) << 37, const(1 << 60, U64)
        angle = certmath_internal_arctan(select(over, one >> clamp(above, 0, 63), m >> below), select(over, m, one))
        return select(over, const(fix(PI / 2, 63), U64) - (angle >> 1), angle), select(over, const(0), const(-1))
    return odd_function(x, lambda n: D(1) / (2 * n + 1), large, alternate=True)


ROOT_HALF = 0x3F3504F3                            # sqrt(1/2), rounded down


@function(U64)
def certmath_internal_arcsine(a):
    """The smaller of asin(a) and acos(a), in Q0.64, for a in Q0.64 from 2^-30."""
    s, h = root(-mulhi(a, a))                     # 1 - a^2, exactly if a has at most 32 bits
    a, c = a >> 3, s >> (h + 2)
    low = a < c
    return certmath_internal_arctan(select(low, a, c), select(low, c, a))


def fraction(ab: Node, low: int) -> Node:
    """|x| in Q0.64, held between `low` and 1."""
    m, e = split(clamp(ab, low, ONE - 1))
    return widen(m) << (e - 86)


@function(U32)
def certmath_asin_bits(x):
    """Inverse sine."""
    ab = x & 0x7FFFFFFF
    def large(ab):
        angle, low = certmath_internal_arcsine(fraction(ab, SMALL)), ab < ROOT_HALF + 1
        return select(low, angle, const(fix(PI / 2, 63), U64) - (angle >> 1)), select(low, const(-1), const(0))
    return odd_function(x, _arcsine_term, large, (ab.eq(ONE), (x & SIGN) | HALF_PI), (const(ONE) < ab, NAN))


@function(U32)
def certmath_acos_bits(x):
    """Inverse cosine."""
    ab, positive = x & 0x7FFFFFFF, x < SIGN
    angle, low = certmath_internal_arcsine(fraction(ab, 0x30800000)) >> 2, ab < ROOT_HALF + 1
    # pi/2 -+ asin(|x|), or acos(|x|), or pi - acos(|x|).
    quarter, half = const(fix(PI / 2, 62), U64), const(fix(PI, 62), U64)
    m = select(low, select(positive, quarter - angle, quarter + angle), select(positive, angle, half - angle))
    return cases((const(ONE) < ab, NAN), (ab.eq(ONE), select(positive, const(0), const(HALF_PI + 0x800000))),
                 otherwise=rounded(m, const(1)))


# ---- hyperbolic tangent -------------------------------------------------------------------

def _tanh_terms(count=12) -> list[D]:
    """|c_n| in tanh(x)/x = c_0 - c_1 x^2 + c_2 x^4 - ..., from tanh' = 1 - tanh^2."""
    c = [D(1)]
    for n in range(1, count):
        c.append(sum(c[i] * c[n - 1 - i] for i in range(n)) / (2 * n + 1))
    return c


@function(U32)
def certmath_tanh_bits(x):
    """Hyperbolic tangent."""
    def large(ab):                                # (1 - E) / (1 + E) with E = e^(-2x); past 10 it rounds to 1
        m, k = split(clamp(ab, SMALL, 0x41200000))
        whole, frac = negative_fixed(*fixed_product(m, k + 1, 1 / LN2))
        power, one = certmath_internal_pow2(frac) >> -whole, const(1 << 63, U64)
        return certmath_internal_divide(one - power, one + power), const(-1)
    return odd_function(x, _tanh_terms().__getitem__, large, alternate=True)


# ---- the error function and its relatives ----------------------------------------------------

def _cosine(x: D) -> D:
    x %= 2 * PI
    return sum((-1) ** k * x ** (2 * k) / math.factorial(2 * k) for k in range(70))


def _chebyshev(f, n: int) -> list[D]:
    """c0, c1, ... of the polynomial in t that equals f at the n Chebyshev points of [-1, 1]."""
    points = [_cosine(PI * (2 * k + 1) / (2 * n)) for k in range(n)]
    values = [f(t) for t in points]
    out, at, at_next = [D(0)] * n, [D(1)] * n, points             # T_j and T_j+1 at the points,
    poly, poly_next = [D(1)] + [D(0)] * n, [D(0), D(1)] + [D(0)] * n                # and their coefficients
    for j in range(n):
        c = sum(map(D.__mul__, values, at)) * (2 if j else 1) / n
        out = [a + c * b for a, b in zip(out, poly)]
        at, at_next = at_next, [2 * t * b - a for t, a, b in zip(points, at, at_next)]
        poly, poly_next = poly_next, [2 * b - a for a, b in zip(poly, [D(0)] + poly_next)]
    return out


def _scaled_erfc(x: D) -> D:
    """e^(x^2) erfc(x) for x >= 0; e^(x^2) erf(x) is a series of positive terms."""
    term = total = 2 * x / PI.sqrt()
    n = 1
    while term > total * D(10) ** -99:
        term *= 2 * x * x / (2 * n + 1)
        total, n = total + term, n + 1
    return (x * x).exp() - total


def _inverse_erfc(bits: D) -> D:
    """The x with erfc(x) = 2^-bits, by Newton's method on the logarithm, from above."""
    x, step = (bits * LN2).sqrt(), D(1)
    while abs(step) > D(10) ** -40:
        w = _scaled_erfc(x)
        step = (w.ln() - x * x + bits * LN2) * w * PI.sqrt() / 2
        x += step
    return x


def _first_above(f, lo: D | int, hi: D | int, level=D(2) ** -150) -> int:
    """Bits of the first float past the point where f crosses `level`: by default half the smallest float."""
    a, b = D(lo), D(hi)
    for _ in range(110):
        mid = (a + b) / 2
        a, b = (mid, b) if (f(mid) > level) == (f(a) > level) else (a, mid)
    return largest_float_at_most(Fraction(b)) + 1


OVERFLOW = D(2) ** 128 - D(2) ** 103              # from here on, the nearest float is infinity


def _polynomial(coeffs: list):
    return lambda n: coeffs[n] if n < len(coeffs) else D(0)


ERFC_K = D("5.125")
ERFC_POLY = _polynomial(_chebyshev(lambda t: _scaled_erfc(ERFC_K * (1 + t) / (2 - t)), 24))


@function(U64, U64)
def certmath_internal_scaled_erfc(a, k):
    """e^(x^2) erfc(x) in Q1.63, for x = 5.125 a/k from 0 to 10.25 and k from 2^60 up to below 2^61."""
    # One polynomial in t = (2x - 5.125) / (x + 5.125), which runs from -1 to 1.
    n, d = (a << 1) - k, a + k
    negative = ~(n.hi < SIGN)
    up = clz(d)
    t = certmath_internal_divide(negate_if(negative, n) << up, d << up)
    return signed_series(t, mulhi(t, t), 1.0, ERFC_POLY, negative)


def square_product(m: Node, e: Node, c: D) -> tuple[Node, Node]:
    """(whole, fraction) of x^2 c, for x = m * 2^(e - 150) and e in 118..137."""
    square = wide(m, m)
    (w1, f1), (w2, f2) = (fixed_product((square >> 24).lo, (e << 1) - 126, c),
                          fixed_product(square.lo & 0xFFFFFF, (e << 1) - 150, c))
    frac = f1 + f2
    return w1 + w2 + widen(frac < f1), frac


def erfc_tail(ab: Node, normal=False) -> tuple[Node, Node]:
    """(v, w) with erfc(x) = v * 2^(w - 62), or erfc(x / sqrt(2)) if `normal`, for |x| from 2^-6."""
    m, e = split(ab)
    k = ERFC_K * D(2).sqrt() if normal else ERFC_K
    whole, frac = negative_fixed(*square_product(m, e, 1 / LN2 / (2 if normal else 1)))
    return mulhi(certmath_internal_pow2(frac), certmath_internal_scaled_erfc(widen(m) << (e - 92), const(fix(k, 58), U64))), whole


def _erf_term(n: int) -> D:
    return 2 / PI.sqrt() / (math.factorial(n) * (2 * n + 1))


def odd_series(ab: Node, top: int, term, alternate=False) -> tuple[Node, Node]:
    """x (c0 + c1 x^2 + ...) as rounded() takes it, for any |x| up to `top`, which is a power of 2."""
    m, e = split_any(select(ab < top, ab, const(top)))
    r = widen(m) << select(slt(e, const(86)), const(0), e - 86)
    vmax = 2.0 ** (2 * ((top >> 23) - 127))
    return mulhi(widen(m) << 40, horner(mulhi(r, r), vmax, series(term, vmax), 63, alternate=alternate)), e - 126


@function(U32)
def certmath_erf_bits(x):
    """The error function."""
    ab, one = x & 0x7FFFFFFF, const(1 << 62, U64)
    near, near_e = odd_series(ab, SMALL, _erf_term, alternate=True)
    tail, w = erfc_tail(clamp(ab, SMALL, 0x40800000))                       # past 4 it rounds to 1
    small = ab < SMALL
    bits = rounded(select(small, near, one - (tail >> clamp(-w, 0, 63))), select(small, near_e, const(1)))
    return cases((const(INF) < ab, NAN), (ab.eq(0), x), otherwise=bits | (x & SIGN))


ERFC_ZERO = _first_above(lambda x: _scaled_erfc(x) * (-x * x).exp(), 9, 11)


@function(U32)
def certmath_erfc_bits(x):
    """1 - erf(x), accurate however small it gets."""
    ab, positive, one = x & 0x7FFFFFFF, x < SIGN, const(1 << 62, U64)
    near, e = odd_series(ab, SMALL, _erf_term, alternate=True)
    near = near >> clamp(const(1) - e, 0, 63)
    tail, w = erfc_tail(clamp(ab, SMALL, ERFC_ZERO - 1))
    small = ab < SMALL
    m = select(small, select(positive, one - near, one + near),
               select(positive, tail, const(1 << 63, U64) - (tail >> clamp(-w, 0, 63))))
    return cases((const(INF) < ab, NAN), (positive & ~(ab < ERFC_ZERO), 0),
                 otherwise=rounded(m, select(small | ~positive, const(1), w + 1)))


# ---- its inverse ----------------------------------------------------------------------------

INVERSE_SMALL = 0x3D800000                        # 2^-4: below it, a series
_GUESS = 1 / D(151).sqrt(), 1 / D("2.09").sqrt()  # where 1 / sqrt(2 + bits) lies, for bits from 0.09 to 149
GUESS_MID, GUESS_HALF = (_GUESS[0] + _GUESS[1]) / 2, (_GUESS[1] - _GUESS[0]) / 2


def _guess(t: D) -> D:
    z = GUESS_MID + GUESS_HALF * t
    return _inverse_erfc(1 / z ** 2 - 2) * z


GUESS_POLY = _chebyshev(_guess, 12)


@function(U32, U64)
def certmath_internal_inverse_erfc(whole, frac):
    """The x in Q4.60 with erfc(x) = 2^-(whole + frac), for whole + frac from 0.09 to 149."""
    # A guess to about 2^-19: x z is a polynomial in z = 1 / sqrt(2 + whole + frac).
    w = join(const(0), ((whole + 2) << 24) | (frac.hi >> 8))
    n = clz(w) & 0xFFFFFFFE
    w, h = w << n, n >> 1
    r = certmath_internal_inverse_root(w)
    z, mid = r.hi >> (const(3) - h), const(fix(GUESS_MID, 32))
    below = z < mid
    t = wide(select(below, mid - z, z - mid), fix(1 / GUESS_HALF, 30)) << 2
    flip = GUESS_POLY[1] < 0
    guess = signed_series(t, mulhi(t, t), 1.0, _polynomial(GUESS_POLY), below if flip else ~below, target=26)
    x = ((wide(guess.hi, mulhi(w, r).hi) >> (h + 37)).lo + 1) >> 1                   # Q4.20
    # With d = (erfc(x) - 2^-(whole + frac)) e^(x^2) sqrt(pi)/2, the answer is
    # x + d + x d^2 + (1 + 4 x^2) d^3 / 3 + ...
    square, square_frac = square_product(x, const(130), 1 / LN2)
    up, up_frac = negative_fixed(whole - square - widen(frac < square_frac), frac - square_frac)
    d = certmath_internal_scaled_erfc(widen(x) << 38, const(fix(ERFC_K, 58), U64)) - (certmath_internal_pow2(up_frac) >> clamp(-up, 0, 63))
    less = ~(d.hi < SIGN)
    d = mulhi(negate_if(less, d) << 1, fix(PI.sqrt() / 2, 64))
    xd = mulhi32(d << 4, x << 8)
    cube = mulhi32(mulhi(d, (mulhi(xd, xd) << 2) + mulhi(d, d)), const(fix(D(1) / 3, 32)))
    more = negate_if(less, d + cube) + mulhi(d, xd)
    return (widen(x) << 40) + ((more + const(1 << 63, U64)) >> 4) - const(1 << 59, U64)


def _inverse_terms(count=16) -> list[D]:
    """a_n in erfinv(y) = a_0 y + a_1 y^3 + a_2 y^5 + ..."""
    c = [D(1)]
    for n in range(1, count):
        c.append(sum(c[i] * c[n - 1 - i] / ((i + 1) * (2 * i + 1)) for i in range(n)))
    return [a / (2 * n + 1) * (PI.sqrt() / 2) ** (2 * n + 1) for n, a in enumerate(c)]


INVERSE_TERMS = _inverse_terms()


@function(U32)
def certmath_erfinv_bits(x):
    """Inverse of the error function."""
    ab = x & 0x7FFFFFFF
    near, near_e = odd_series(ab, INVERSE_SMALL, INVERSE_TERMS.__getitem__)
    rest = -fraction(ab, INVERSE_SMALL)           # 1 - |x|, exactly
    n = clz(rest)
    far = certmath_internal_inverse_erfc(*negative_fixed(-n - 1, certmath_internal_log2_fraction(rest << n)))
    small = ab < INVERSE_SMALL
    bits = rounded(select(small, near, far), select(small, near_e, const(3)))
    return cases((const(ONE) < ab, NAN), (ab.eq(0), x), (ab.eq(ONE), x ^ (ONE ^ INF)), otherwise=bits | (x & SIGN))


@function(U32)
def certmath_ndtri_bits(x):
    """Quantile of the normal distribution: the value a standard normal variable is below with probability x."""
    ab = clamp(x, 1, ONE - 1)
    p, low = fraction(ab, 0x3E800000), ab < 0x3F000000
    # Near 1/2: a series in y = 2p - 1, which is exact.
    y = negate_if(low, p << 1)
    y = select(y.eq(0), const(1, U64), y)
    n = clz(y)
    vmax, root2 = 2.0 ** -8, D(2).sqrt()
    near = mulhi(y << n, horner(mulhi(y, y), vmax, series(lambda i: root2 * INVERSE_TERMS[i], vmax), 63))
    # Elsewhere: sqrt(2) times the x with erfc(x) = 2 min(p, 1 - p).
    m, e = split_any(ab)
    up = clz(-p)
    whole, z = select(low, e - 126, -up), select(low, widen(m) << 40, -p << up)
    far = mulhi(certmath_internal_inverse_erfc(*negative_fixed(whole, certmath_internal_log2_fraction(z))), fix(root2, 63))
    small = ~(ab < 0x3E800000) & (y.hi < 1 << 28)
    bits = rounded(select(small, near, far), select(small, -n, const(4)))
    return cases(((x & 0x7FFFFFFF).eq(0), INF | SIGN), (const(ONE) < x, NAN), (x.eq(ONE), INF), (x.eq(0x3F000000), 0),
                 otherwise=bits | (widen(low) << 31))


# ---- activation functions ---------------------------------------------------------------------

def decay(ab: Node) -> tuple[Node, Node, Node]:
    """(v, w, v 2^w) with e^-|x| = v * 2^w and v in Q1.63, for |x| from 2^-41 up to below 2^21."""
    whole, frac = negative_fixed(*fixed_product(*split(ab), 1 / LN2))
    power = certmath_internal_pow2(frac)
    return power, whole, power >> clamp(-whole, 0, 63)


def step_up(x: Node, term, high: int, far) -> tuple[Node, Node]:
    """A smooth step from 0 to 1 as rounded() takes it: 1/2 + x (c0 - c1 x^2 + ...) below 2^-6, then far(|x|)."""
    ab, positive, half = x & 0x7FFFFFFF, x < SIGN, const(1 << 62, U64)
    near, e = odd_series(ab, SMALL, term, alternate=True)
    near = near >> clamp(-e, 0, 63)               # rounded down, so that a tie falls to the right side
    m, w = far(clamp(ab, SMALL, high - 1))
    small = ab < SMALL
    return select(small, select(positive, half + near, half + ~near), m), select(small, const(0), w)


def logistic(x: Node, high: int) -> tuple[Node, Node]:
    """1 / (1 + e^-x), as rounded() takes it; held at `high` beyond it."""
    def far(ab):
        power, w, e = decay(ab)
        one, positive = const(1 << 63, U64), x < SIGN
        m, up = quotient(select(positive, one, power), one + e)
        return m, up + select(positive, const(0), w)
    return step_up(x, lambda n: _tanh_terms()[n] / 4 ** (n + 1), high, far)


def gated(x: Node, low: int, step) -> Node:
    """x times a step; -0 from -`low` down."""
    ab, positive = x & 0x7FFFFFFF, x < SIGN
    m, e = split_any(clamp(ab, 2, INF - 1))       # the smallest number gives itself or, if negative, -0
    s, w = step
    return cases((const(INF) < ab, NAN), (ab.eq(0) | x.eq(INF), x), (~positive & (~(ab < low) | ab.eq(1)), SIGN),
                 otherwise=rounded(mulhi(widen(m) << 40, s), e - 126 + w) | (x & SIGN))


SIGMOID_ZERO = largest_float_at_most(Fraction(150 * LN2)) + 1
SILU_ZERO = _first_above(lambda x: x / (1 + x.exp()), 90, 120)
GELU_ZERO = _first_above(lambda x: x / 2 * _scaled_erfc(x / D(2).sqrt()) * (-x * x / 2).exp(), 13, 15)


@function(U32)
def certmath_sigmoid_bits(x):
    """Logistic function, 1 / (1 + e^-x)."""
    return cases((const(INF) < (x & 0x7FFFFFFF), NAN), (~(x < (SIGN | SIGMOID_ZERO)), 0),
                 otherwise=rounded(*logistic(x, SIGMOID_ZERO)))


@function(U32)
def certmath_silu_bits(x):
    """x / (1 + e^-x), also called swish."""
    return gated(x, SILU_ZERO, logistic(x, SILU_ZERO))


@function(U32)
def certmath_gelu_bits(x):
    """x times the probability that a standard normal variable is below x: the exact form, not the tanh one."""
    def far(ab):
        tail, w = erfc_tail(ab, normal=True)
        positive = x < SIGN
        return (select(positive, const(1 << 63, U64) - (tail >> clamp(-w, 0, 63)), tail),
                select(positive, const(0), w))
    return gated(x, GELU_ZERO, step_up(x, lambda n: 1 / (2 * PI).sqrt() / (2 ** n * math.factorial(n) * (2 * n + 1)),
                                       GELU_ZERO, far))


@function(U32)
def certmath_softplus_bits(x):
    """ln(1 + e^x)."""
    ab, positive = x & 0x7FFFFFFF, x < SIGN
    held = clamp(ab, 0x30800000, SIGMOID_ZERO - 1)
    power, w, e = decay(held)                     # e = e^-|x|, and e^-|x| ln(1 + e) / e is accurate when it is small
    tiny = mulhi(power, log1p_ratio(e << 1, mulhi(e << 1, e << 1), const(0, BOOL), D(1)))
    # ln(1 + e^x) = ln(2) log2(1 + e), plus x if x is positive.
    whole, frac = fixed_product(*split(held), 1 / LN2)
    log = certmath_internal_log2_fraction(const(1 << 63, U64) + e)
    total = frac + log
    m, k = natural(select(positive, whole + widen(total < log), const(0)), select(positive, total, log))
    small = ~positive & (e.hi < 1 << 25)
    return cases((const(INF) < ab, NAN), (positive & ~(ab < 0x41800000), x), (~positive & ~(ab < SIGMOID_ZERO), 0),
                 otherwise=rounded(select(small, tiny, m), select(small, w + 1, k)))


# ---- signed sums ------------------------------------------------------------------------------

def times_signed(v: Node, t: Node, sign: int = 0) -> Node:
    """mulhi for a two's complement t. `sign` is that of t, if known."""
    p = mulhi(v, t)
    return p if sign > 0 else p - v if sign < 0 else p - select(t.hi < SIGN, const(0, U64), v)


def shift_signed(t: Node, n: int) -> Node:
    """t >> n for a two's complement t."""
    return ((t + const(1 << 63, U64)) >> n) - const(1 << (63 - n), U64)


def signed_horner(v: Node, coeffs: list, unit: int, pick: Node, target=TARGET) -> Node:
    """c0 + c1 v + c2 v^2 + ... in two's complement, for v in Q0.64. Each coefficient is a pair; `pick` takes the second."""
    count = len(coeffs)

    def sums(i, which):           # the sum from term i on, at points across [0, 1]
        out = []
        for k in range(33):
            total = D(0)
            for c in reversed(coeffs[i:]):
                total = total * k / 32 + c[which]
            out.append(total)
        return out

    def reach(i):
        return 1.05 * float(max(abs(t) for which in (0, 1) for t in sums(i, which)))

    def sign(i):                  # only when the first term outweighs all the others
        firm = [(c := coeffs[i][w]) != 0 and abs(c) > sum(abs(d[w]) for d in coeffs[i + 1:]) for w in (0, 1)]
        return 0 if not all(firm) or coeffs[i][0] * coeffs[i][1] < 0 else 1 if coeffs[i][0] > 0 else -1

    def coefficient(i, bits, ty):
        return select(pick, const(fix(coeffs[i][1], bits), ty), const(fix(coeffs[i][0], bits), ty))

    def scale(i):                 # fraction bits an i32 can give to the sum from term i on
        return math.floor(31 - math.log2(reach(i)))

    assert max(reach(i) for i in range(count)) < 2 ** (63 - unit)
    tail = next((i for i in range(1, count) if scale(i) >= target), None)
    if tail is None:
        total, i = coefficient(count - 1, unit, U64), count - 1
    else:
        bits, total = scale(tail), coefficient(count - 1, scale(tail), U32)

        def borrow(i, amount):    # what an unsigned product with a negative sum has too much
            known = sign(i)
            zero = const(0, amount.ty)
            return zero if known > 0 else amount if known < 0 else select(total < SIGN, zero, amount)

        for i in range(count - 2, tail - 1, -1):
            total = coefficient(i, bits, U32) + wide(v.hi, total).hi - borrow(i + 1, v.hi)
        i, shift = tail - 1, bits + 32 - unit
        product = mulhi32(v, total) - borrow(tail, v)
        total = coefficient(i, unit, U64) + (shift_signed(product, shift) if shift > 0 else product << -shift)
    for i in range(i - 1, -1, -1):
        total = coefficient(i, unit, U64) + times_signed(v, total, sign(i + 1))
    return total


def paired(first: list, second: list) -> list:
    n = max(len(first), len(second))
    return list(zip(first + [D(0)] * (n - len(first)), second + [D(0)] * (n - len(second))))


def signed_sum(even: Node, odd: Node, r: Node, plus: Node) -> Node:
    """even + r odd, or with r negated unless `plus`, for r in Q0.64."""
    part = times_signed(r, odd)
    return select(plus, even + part, even - part)


Fixed = tuple[Node, Node]                         # a u32 or i32 whole part and a Q0.64


def plus96(a: Fixed, b: Fixed) -> Fixed:
    low = a[1] + b[1]
    return a[0] + b[0] + widen(low < a[1]), low


def minus96(a: Fixed, b: Fixed) -> Fixed:
    return a[0] - b[0] - widen(a[1] < b[1]), a[1] - b[1]


def choose(cond: Node, a: tuple, b: tuple) -> tuple:
    return tuple(select(cond, p, q) for p, q in zip(a, b))


def magnitude96(a: Fixed) -> tuple[Node, Fixed]:
    """(is it negative, its absolute value)."""
    negative = ~(a[0] < SIGN)
    return negative, choose(negative, negative_fixed(*a), a)


def fixed96(m: Node, e: Node) -> Fixed:
    """m * 2^(e - 63), as rounded() takes it, for e up to 31."""
    k = e + 1
    low = slt(k, const(0))
    up, down = select(low, const(0), k) & 63, clamp(select(low, -k, const(0)), 0, 63)
    return select(low, const(0), ((m >> 1) >> (const(63) - up)).lo), select(low, m >> down, m << up)


# ---- the gamma function's logarithm and its derivative -------------------------------------------

def _bernoulli(count: int) -> list[Fraction]:
    b = [Fraction(1)]
    for n in range(1, count):
        b.append(-sum(math.comb(n + 1, k) * b[k] for k in range(n)) / (n + 1))
    return b


BERNOULLI = [D(b.numerator) / b.denominator for b in _bernoulli(60)]
HALF_LOG_2PI = (2 * PI).ln() / 2


class Shifted:
    """What Stirling's series needs. a is x, or 1 - x if x is negative, and z is a, or a + 8 if a is below 8."""

    def __init__(self, x: Node):
        ab, self.positive = x & 0x7FFFFFFF, x < SIGN
        m, e = split_any(ab)
        # 1 + |x|, for |x| below 2^23.
        below = select(slt(e, const(127)), const(127) - e, const(0))
        above = select(slt(e, const(127)), const(0), e - 127)
        one_more = ((widen(m) << 39) >> clamp(below, 0, 63)) + (const(1 << 62, U64) >> clamp(above, 0, 63))
        n = clz(one_more)
        # a = this * 2^(k - 63)
        self.a, self.k = choose(self.positive, (widen(m) << 40, e - 127), (one_more << n, above + 1 - n))
        self.small = slt(self.k, const(3))
        # a in Q4.60, or 8 if not small
        self.fixed = select(self.small, self.a >> clamp(const(3) - self.k, 0, 63), const(1 << 63, U64))
        # z = this * 2^(e - 63)
        self.z, self.e = choose(self.small, (self.fixed + const(1 << 63, U64), const(3)), (self.a, self.k))
        self.log = self.e, certmath_internal_log2_fraction(self.z)
        # 1/z in Q0.64, then 16/z^2, up to 1/4
        self.w = certmath_internal_divide(const(1 << 62, U64), self.z) >> clamp(self.e - 1, 0, 63)
        self.v = mulhi(self.w << 2, self.w << 2)
        # The factors of a (a+1) ... (a+7), in pairs: with u = a (a+7) it is u (u+6) (u+10) (u+12).
        more = self.fixed + const(7 << 60, U64)
        u = mulhi(self.fixed, more)                             # Q8.56
        self.n = clz(u + const(12 << 56, U64))
        self.u = [(u + const(c << 56, U64)) << self.n for c in (0, 6, 10, 12)]
        self.inner = mulhi(self.u[1], self.u[2])
        outer = mulhi(mulhi(self.a, more), self.u[3])           # accurate for tiny a too
        n1, n2 = clz(outer), clz(self.inner)
        self.product, self.shift = mulhi(outer << n1, self.inner << n2), n1 + n2

    def series(self, term, target: int) -> Node:
        coeffs = series(lambda n: term(n) / 16 ** n, 0.25, target)
        return horner(self.v, 0.25, coeffs, 64, alternate=True, target=target)


class HalfTurns:
    """|x| as q quarter turns of pi x, plus or minus (if `past`) y = near / 2^(64 + n), for |x| below 2^23."""

    def __init__(self, ab: Node):
        m, e = split(clamp(ab, 0x2F800000, 0x4AFFFFFF))
        p = widen(m) << (e - 87)
        q, self.past, y, rest = nearest_quadrant(p.hi, p.lo, const(0), const(0))
        self.odd = ~((q & 1).eq(0))
        whole = y.eq(0)
        self.integer = (whole & ~self.odd) | ~(ab < 0x4B000000)
        y = select(whole, const(1, U64), y)
        tiny, tiny_e = split_any(ab)
        self.near, self.n = choose(ab < 0x2F800000, (widen(tiny) << 40, const(125) - tiny_e), leading(y, rest))
        self.v = mulhi(y, y)


def _log_gamma(x: D) -> D:
    return (x - D("0.5")) * x.ln() - x + HALF_LOG_2PI + 1 / (12 * x)


LGAMMA_INF = _first_above(_log_gamma, D(10) ** 36, D(10) ** 37, OVERFLOW)


@function(U32)
def certmath_lgamma_bits(x):
    """ln |gamma(x)|, for every x; infinity at 0, -1, -2, ..."""
    ab, s, turn = x & 0x7FFFFFFF, Shifted(x), HalfTurns(x & 0x7FFFFFFF)
    # Everything is in units of ln(2). First log2(gamma(z)) = z (log2(z) - 1/ln(2)) - g.
    m, k = normalized(*minus96(s.log, (const(1), const(fix(1 / LN2 - 1, 64), U64))))
    m, k = mulhi(s.z, m), s.e + k + 1
    correction = mulhi(s.w, s.series(lambda n: abs(BERNOULLI[2 * n + 2]) / ((2 * n + 1) * (2 * n + 2)) / LN2, 58))
    g = minus96((s.e >> 1, (s.log[1] >> 1) | (widen(s.e & 1) << 63)),
                plus96((const(1), const(fix(HALF_LOG_2PI / LN2 - 1, 64), U64)), (const(0), correction)))
    g57 = (widen(g[0]) << 57) | (g[1] >> 7)
    plain = m - select(k < 6, g57 << clamp(const(6) - k, 0, 63), g57 >> clamp(k - 6, 0, 63))
    # If z = a + 8, take off log2(a (a+1) ... (a+7)).
    n3 = clz(s.product)
    product = s.k + 28 - s.shift - n3 - s.n - (s.n << 1), certmath_internal_log2_fraction(s.product << n3)
    # If x is negative, gamma(x) gamma(1 - x) = pi / sin(pi x).
    ratio = sine_or_cosine(turn.v, pick=turn.odd)
    sine = select(turn.odd, ratio, mulhi(turn.near, ratio))
    n4 = clz(sine)
    sine = select(turn.odd, const(0), -turn.n) - n4, certmath_internal_log2_fraction(sine << n4)
    zero = const(0), const(0, U64)
    pi = PI.ln() / LN2
    off = plus96(choose(s.small, product, zero),
                 choose(s.positive, zero, minus96((const(1), const(fix(pi - 1, 64), U64)), sine)))
    below, total = magnitude96(minus96(minus96(fixed96(m, k), g), off))
    m, k = choose(s.small | ~s.positive, normalized(total[0], total[1] | const(1, U64)), (plain, k))
    bits = rounded(mulhi(m, fix(LN2, 64)), k) | (widen(select(s.positive, s.small & below, ~below)) << 31)
    return cases((const(INF) < ab, NAN), (ab.eq(0) | ab.eq(INF) | (~s.positive & turn.integer), INF),
                 (s.positive & ~(ab < LGAMMA_INF), INF), (x.eq(ONE) | x.eq(0x40000000), 0), otherwise=bits)


@function(U32)
def certmath_digamma_bits(x):
    """The derivative of ln |gamma(x)|, for every x but -1, -2, ..."""
    ab, s, turn = x & 0x7FFFFFFF, Shifted(x), HalfTurns(x & 0x7FFFFFFF)
    # In units of ln(2): log2(z) - (1/(2z) + 1/(12 z^2) - ...).
    curve = (const(fix(1 / LN2 / 2, 64), U64)
             + mulhi(s.w, s.series(lambda n: abs(BERNOULLI[2 * n + 2]) / (2 * n + 2) / LN2, 55)))
    base = minus96(s.log, (const(0), mulhi(s.w, curve)))
    # If z = a + 8, take off 1/a + 1/(a+1) + ... + 1/(a+7), as one fraction.
    top = mulhi((s.u[1] >> 2) + (s.u[2] >> 2), mulhi(s.u[0], s.u[3])) + mulhi((s.u[0] >> 2) + (s.u[3] >> 2), s.inner)
    n = clz(top)
    m, k = quotient(mulhi(mulhi(top << n, s.fixed + const(7 << 59, U64)), fix(1 / LN2 / 2, 64)), s.product)
    steps = select(s.small, m, const(0, U64)), select(s.small, k + 3 - s.k + s.shift - n, const(0))
    # If x is negative, add pi / tan(pi |x|).
    sine, cosine = mulhi(turn.near, sine_or_cosine(turn.v)), sine_or_cosine(turn.v, cosine=True)
    m, k = quotient(mulhi(select(turn.odd, sine, cosine), fix(PI / LN2 / 8, 64)), select(turn.odd, cosine, sine))
    pole = m, k + 3 + select(turn.odd, -turn.n, turn.n)
    base = choose(s.positive, base, minus96(base, fixed96(steps[0], select(s.positive, const(0), steps[1]))))
    m, k = choose(s.positive, steps, pole)
    down = s.positive | ((turn.past & ~turn.odd) | (~turn.past & turn.odd))
    # Add the two in 96 bits, or in 64 if one is huge.
    huge = ~slt(k, const(31))
    part = fixed96(m, select(huge, const(0), k))
    below, total = magnitude96(choose(down, minus96(base, part), plus96(base, part)))
    base_below, base = magnitude96(base)
    base = (join(base[1].hi, base[0]) >> clamp(k - 31, 0, 63)) >> 1
    same = (base_below & down) | (~base_below & ~down)
    m, k = choose(huge, (select(same, (m >> 1) + base, (m >> 1) - base), k + 1),
                  normalized(total[0], total[1] | const(1, U64)))
    bits = rounded(mulhi(m, fix(LN2, 64)), k) | (widen(select(huge, down, below)) << 31)
    return cases((const(INF) < ab, NAN), (x.eq(INF), INF), (ab < 0x00200001, (x & SIGN) ^ (SIGN | INF)),
                 (~s.positive & turn.integer, NAN), otherwise=bits)


# ---- Lambert's W ------------------------------------------------------------------------------

E = D(1).exp()
LAMBERT_LOW = largest_float_at_most(Fraction(1 / E))
LAMBERT_SPLIT, LAMBERT_TOP = 14, 66               # where the guess changes polynomials, and past where it ends


def _lambert(x: D) -> D:
    """w e^w = x by Newton's method, from above."""
    y = 1 + E * x
    w, step = (2 * y).sqrt() - 1 if y < 2 else (1 + x).ln(), D(1)
    while abs(step) > D(10) ** -40:
        step = (w - x * (-w).exp()) / (1 + w)
        w -= step
    return w


def _lambert_guess(q: D) -> D:
    y = ((q * LN2).exp() - 1) ** 2
    return (_lambert((y - 1) / E) + 1) / q


LAMBERT_GUESS = paired(*(_chebyshev(lambda t: _lambert_guess((D(a) + b) / 2 + (D(b) - a) / 2 * t), 12)
                         for a, b in ((0, LAMBERT_SPLIT), (LAMBERT_SPLIT, LAMBERT_TOP))))


@function(U32)
def certmath_lambert_w0_bits(x):
    """Lambert's W, principal branch: the w >= -1 with w e^w = x."""
    ab, positive = x & 0x7FFFFFFF, x < SIGN
    # Small: x - x^2 + 3/2 x^3 - ...
    m, e = split(clamp(ab, 0x33000000, SMALL))
    r = widen(m) << (e - 84)                      # 4|x|, which keeps the coefficients below 1
    near = mulhi(widen(m) << 40, signed_series(
        r, mulhi(r, r), 2.0 ** -4, lambda n: (D(n + 1) / 4) ** n / math.factorial(n + 1), ~positive))
    near_e = e - 126
    # Large: with y = 1 + e x and q = log2(1 + sqrt(y)), 1 + w is q times something between 1 and 2.
    m, e = split(select(positive, clamp(ab, SMALL, INF - 1), clamp(ab, SMALL, LAMBERT_LOW)))
    ex, one = mulhi(widen(m) << 40, fix(E / 4, 64)), const(1 << 63, U64)                    # e |x| = this * 2^(e - 188)
    above, below = scales(e)
    y = (ex >> below) + (const(1 << 61, U64) >> clamp(above, 0, 63))                        # units of 2^(above - 61)
    odd = ~(above & 1)
    s, h = root(select(positive, y >> (odd & 1), -fixed_product(m, clamp(e, 0, 126) + 1, E / 2)[1]))
    s, h = s >> 1, select(positive, (above + 4) >> 1, const(0)) - h                         # sqrt(y) = s * 2^(h - 62)
    low = slt(h, const(0))
    up, down = select(low, const(0), h), select(low, -h, const(0))
    total = (s >> clamp(down, 0, 63)) + (const(1 << 62, U64) >> clamp(up, 0, 63))
    n = clz(total)
    q = (widen(up + 1 - n) << 57) | (certmath_internal_log2_fraction(total << n) >> 7)
    high = ~(q.hi < LAMBERT_SPLIT << 25)
    middle = select(high, const((LAMBERT_SPLIT + LAMBERT_TOP) << 24), const(LAMBERT_SPLIT << 24))
    left = q.hi < middle
    t = wide(select(left, middle - q.hi, q.hi - middle),
             select(high, const((1 << 33) // (LAMBERT_TOP - LAMBERT_SPLIT)), const((1 << 33) // LAMBERT_SPLIT))) << 7
    square = mulhi(t, t)
    ratio = signed_sum(signed_horner(square, LAMBERT_GUESS[::2], 62, high, 26),
                       signed_horner(square, LAMBERT_GUESS[1::2], 62, high, 26), t, ~left)
    guess = mulhi(q, ratio)                                                                 # u, a guess at 1 + w, in Q9.55
    n = clz(guess)
    u, k = (guess << n).hi >> 8, const(135) - n                                             # u * 2^(k - 150)
    # With r = x e^-w - w and p = r/u, the answer is
    # w + p - (1 + 1/u) p^2 / 2 + (1/3 + 2/(3u) + 1/(2 u^2)) p^3 - ...
    over, under = scales(k)
    whole, frac = negative_fixed(*fixed_product(u, k, 1 / LN2))
    power = mulhi(ex, certmath_internal_pow2(frac))                      # e |x| e^-u, in units of 2^(over - 63) below
    move = e - 124 + whole - over
    power = select(slt(move, const(0)), power >> clamp(-move, 0, 63), power << (move & 3))
    fixed, one = (widen(u) << 40) >> under, one >> over
    r = select(positive, power + one - fixed, one - fixed - power)
    less = ~(r.hi < SIGN)
    inverse = certmath_internal_divide(const(1 << 62, U64), widen(u) << 40)
    p = mulhi(negate_if(less, r) << (under + 2), inverse)
    pu = mulhi(p << (under + 1), inverse) >> over                                           # p/u
    second = (mulhi(p, p) >> 1) + (mulhi(p, pu) >> 1)
    third = mulhi(p, mulhi(mulhi(p, p), fix(D(1) / 3, 64)) + mulhi(mulhi(p, pu), fix(D(2) / 3, 64)) + (mulhi(pu, pu) >> 1))
    step = negate_if(less, p + third) - second
    step = select(step.hi < SIGN, (step >> 1) >> over, -((-step >> 1) >> over))
    far = select(positive, fixed - one + step, one - fixed - step)
    small = ab < SMALL
    bits = rounded(select(small, near, far), select(small, near_e, over))
    return cases((const(INF) < ab, NAN), (ab < 0x33000000, x), (x.eq(INF), INF),
                 (~positive & (const(LAMBERT_LOW) < ab), NAN), otherwise=bits | (x & SIGN))


# ---- Bessel functions ----------------------------------------------------------------------------

BESSEL_SPLIT = largest_float_at_most(Fraction(D(128).sqrt())) + 1       # below it, a series in x^2/128


def _bessel(x: D, sign: int) -> tuple[D, D]:
    """J0(x) if sign is -1 or I0(x) if it is 1, and the sum that Y0 adds to it."""
    q, term, total, harmonic, other, k = sign * x * x / 4, D(1), D(1), D(0), D(0), 0
    while k * k < abs(q) or abs(term) > D(10) ** -80:
        k += 1
        term *= q / (k * k)
        harmonic += D(1) / k
        total, other = total + term, other - term * harmonic
    return total, other


def _euler() -> D:
    """Euler's constant, by Brent and McMillan's method."""
    n, term, top, bottom, harmonic = 64, D(1), D(0), D(1), D(0)
    for k in range(1, 400):
        term *= D(n * n) / (k * k)
        harmonic += D(1) / k
        top, bottom = top + term * harmonic, bottom + term
    return top / bottom - D(n).ln()


EULER = _euler()


def _far_bessel(v: D) -> tuple[D, D]:
    """For x = sqrt(128/v): (x times the phase, amplitude) with J0(x) = amplitude / sqrt(x) cos(x - pi/4 - phase)."""
    x = (128 / v).sqrt()
    with localcontext() as wider:
        wider.prec = 260
        j, other = _bessel(x, -1)
        y = 2 / PI * (((x / 2).ln() + EULER) * j + other)
    c, s = _cosine(x - PI / 4), _cosine(x - 3 * PI / 4)
    p, q = j * c + y * s, y * c - j * s                                 # both are smooth in 1/x
    tangent = -q / p
    phase = sum((-1) ** k * tangent ** (2 * k + 1) / (2 * k + 1) for k in range(30))
    return x * phase, (p * p + q * q).sqrt() * x.sqrt()


def _in_unit(coeffs: list[D]) -> list[D]:
    """A polynomial in t = 2v - 1 as one in v."""
    out = [D(0)] * len(coeffs)
    for c in reversed(coeffs):
        out = [2 * (out[i - 1] if i else 0) - out[i] + (c if i == 0 else 0) for i in range(len(out))]
    return out


J0_NEAR = _chebyshev(lambda t: _bessel((64 * (1 + t)).sqrt(), -1)[0], 21)
J0_PHASE, J0_SIZE = (_in_unit(_chebyshev(lambda t: scale * _far_bessel((1 + t) / 2)[i], n))
                     for i, scale, n in ((0, 32 * 2 / PI, 13), (1, D(4), 12)))


def over_128(ab: Node) -> Node:
    """x^2 / 128 in Q0.64, for |x| from 2^-12 up to the split."""
    m, e = split(clamp(ab, TINY, BESSEL_SPLIT - 1))
    return select(e < 130, (wide(m, m) << 16) >> (const(259) - (clamp(e, 0, 129) << 1)), wide(m, m) << 17)


def centred(v: Node) -> tuple[Node, Node]:
    """(|2v - 1|, is 2v - 1 at least 0)."""
    right = ~(v.hi < SIGN)
    return select(right, v << 1, -(v << 1)), right


@function(U32)
def certmath_bessel_j0_bits(x):
    """Bessel function of the first kind, order 0, for every x."""
    ab = x & 0x7FFFFFFF
    near = ab < BESSEL_SPLIT
    t, right = centred(over_128(ab))
    far = clamp(ab, BESSEL_SPLIT, INF - 1)
    z, h = root_input(far)
    r = certmath_internal_inverse_root(z)                       # 1/sqrt(x) = r / 2^h
    rr = mulhi(r, r)
    fourth = mulhi(rr, rr)
    v = select(near, mulhi(t, t), select(h < 2, fourth << 3, fourth >> clamp((h << 2) - 7, 0, 63)))     # 128/x^2
    a = signed_horner(v, paired(J0_NEAR[::2], J0_PHASE), 61, ~near)
    b = signed_horner(v, paired(J0_NEAR[1::2], J0_SIZE), 61, ~near)
    close = signed_sum(a, b, t, right)
    below = ~(close.hi < SIGN)
    # Far out it is b/sqrt(x) cos(x - pi/4 - a/x), with the angle in quarter turns.
    phase = mulhi(rr, a) >> clamp((h << 1) + 2, 0, 63)
    p0, p1, p2 = turns(far)
    lost = phase.lo << 30
    p = join(p1, p0) - const(1 << 61, U64) - (phase >> 2) - widen(widen(p2 < lost))
    q, past, y, rest = nearest_quadrant(p.hi, p.lo, p2 - lost, const(1))
    odd = ~((q & 1).eq(0))
    ratio = sine_or_cosine(mulhi(y, y), pick=odd)
    lead, n = leading(y, rest)
    wave = mulhi(mulhi(select(odd, ratio, mulhi(lead, ratio)), b), r)
    sign = select(near, widen(below), ((q >> 1) ^ widen(past & ~odd)) & 1)
    bits = rounded(select(near, negate_if(below, close) | const(1, U64), wave),
                   select(near, const(2), const(1) - h - select(odd, const(0), n)))
    return cases((const(INF) < ab, NAN), (ab.eq(INF), 0), (ab < TINY, ONE), otherwise=bits | (sign << 31))


I0_INF = _first_above(lambda x: _bessel(x, 1)[0], 80, 100, OVERFLOW)
_I0_ENDS = D(1) / 92, 1 / D(127).sqrt()           # 1/x lies between, from the split on
I0_MID, I0_HALF = (_I0_ENDS[0] + _I0_ENDS[1]) / 2, (_I0_ENDS[1] - _I0_ENDS[0]) / 2


def _near_i0(v: D) -> D:
    return (_bessel((128 * v).sqrt(), 1)[0] - 1) / v / 8192


def _far_i0(w: D) -> D:
    return 4 * _bessel(1 / w, 1)[0] * (-1 / w).exp() / w.sqrt()


I0_POLY = paired(_chebyshev(lambda t: _near_i0((1 + t) / 2), 20), _chebyshev(lambda t: _far_i0(I0_MID + I0_HALF * t), 21))


@function(U32)
def certmath_bessel_i0_bits(x):
    """Modified Bessel function of the first kind, order 0."""
    ab = x & 0x7FFFFFFF
    near = ab < BESSEL_SPLIT
    v = over_128(ab)
    t, right = centred(v)
    m, e = split(clamp(ab, BESSEL_SPLIT, I0_INF - 1))
    z, h = root_input(clamp(ab, BESSEL_SPLIT, I0_INF - 1))
    r = certmath_internal_inverse_root(z)                       # 1/sqrt(x) = r / 2^h
    w = mulhi(r, r) >> (h << 1)
    middle = const(fix(I0_MID, 64), U64)
    more = ~(w < middle)
    far_t = mulhi(select(more, w - middle, middle - w) << 4, fix(1 / I0_HALF / 32, 64)) << 1
    t, right = choose(near, (t, right), (far_t, more))
    square = mulhi(t, t)
    curve = signed_sum(signed_horner(square, I0_POLY[::2], 62, ~near),
                       signed_horner(square, I0_POLY[1::2], 62, ~near), t, right)
    # Near: 1 + 8192 v curve.
    n = clz(v)
    top = select(n < 14, const(15) - n, const(1))
    close = (mulhi(v << n, curve) >> clamp(top + n - 14, 0, 63)) + (const(1 << 63, U64) >> top)
    # Far: e^x curve / (4 sqrt(x)).
    whole, frac = fixed_product(m, e, 1 / LN2)
    bits = rounded(select(near, close, mulhi(mulhi(certmath_internal_pow2(frac), curve), r)), select(near, top, whole - h))
    return cases((const(INF) < ab, NAN), (ab < TINY, ONE), (~(ab < I0_INF), INF), otherwise=bits)


# ---- powers: the cube root and sRGB ---------------------------------------------------------

def linear_segment(m: Node, e: Node, up: int, over: int) -> Node:
    """Bits of m * 2^(e - 150) * up / over, exactly rounded, by long division."""
    if up > over:                                 # 323/25: take the whole part of m/25 first
        bits, q = 4, m // over
        r = (m - q * over) * (up << 4)
        q = q * (up << 4)
    else:                                         # 25/323
        bits, q = 11, (m * up) // over
        r = (m * up - q * over) << 11
        q = q << 11
    more = r // over
    return certmath_internal_round(q + more, ~(more * over).eq(r), e - 1 - bits)


def scaled_log2(z: Node, e: Node, bias: int, up: int, over: int, add: D) -> tuple[Node, Node]:
    """(whole, fraction) of log2(z 2^e) * up/over + add; `bias` keeps e positive and divides by `over`."""
    n = (e + bias) * up
    whole = n // over
    rest = times(const(fix(D(1) / over, 64), U64), n - whole * over)
    ratio = D(up) / over
    room = 0 if ratio < 1 else 2
    part = mulhi(certmath_internal_log2_fraction(z), fix(ratio / 2 ** room, 64))
    if room:
        whole, part = whole + (part.hi >> (32 - room)), part << room
    frac = rest + part
    whole = whole + widen(frac < part)
    add -= bias * ratio
    if add != int(add):
        shift = const(fix(add, 64), U64)
        total = frac + shift
        return whole + (fix(add, 64) >> 64) + widen(total < shift), total
    return whole + int(add), frac


@function(U32)
def certmath_cbrt_bits(x):
    """Cube root."""
    ab = x & 0x7FFFFFFF
    m, e = split_any(ab)
    whole, frac = scaled_log2(widen(m) << 40, e - 127, 150, 1, 3, D(0))
    return cases((const(INF) < ab, NAN), (ab.eq(0) | ab.eq(INF), x), otherwise=rounded(certmath_internal_pow2(frac), whole) | (x & SIGN))


def srgb(x: Node, knee: Fraction, straight, curve, overflow: int) -> Node:
    """An odd function: a straight line up to `knee`, then a curve."""
    ab = x & 0x7FFFFFFF
    top = largest_float_at_most(knee)
    straight_ab = select(ab < top + 1, ab, const(top))
    subnormal = ab < 0x800000
    m, e = split(straight_ab)
    line = straight(select(subnormal, ab, m), select(subnormal, const(1), e))
    bits = select(ab < top + 1, line, curve(*split(clamp(ab, top + 1, overflow - 1))))
    return cases((const(INF) < ab, NAN), (~(ab < overflow), (x & SIGN) | INF), otherwise=bits | (x & SIGN))


@function(U32)
def certmath_srgb_encode_bits(x):
    """Linear light to sRGB: 12.92 x up to 0.0031308, then 1.055 x^(1/2.4) - 0.055. Odd, and unbounded."""
    def curve(m, e):
        whole, frac = scaled_log2(widen(m) << 40, e - 127, 12, 5, 12, D(0))
        a = mulhi(certmath_internal_pow2(frac), fix(D("1.055") / 2, 64))                       # Q2.62
        b = const(fix(D("0.055") * 16, 62), U64) >> (whole + 4)
        return rounded(a - b, whole + 1)
    return srgb(x, Fraction(31308, 10 ** 7), lambda m, e: linear_segment(m, e, 323, 25), curve, INF)


@function(U32)
def certmath_srgb_decode_bits(x):
    """sRGB to linear light: x / 12.92 up to 0.04045, then ((x + 0.055) / 1.055)^2.4. Odd, and unbounded."""
    def curve(m, e):
        z = (widen(m) << 39) + (const(fix(D("0.055") * 32, 62), U64) >> (e - 122))
        n = clz(z)
        lift = -(D("1.055").ln() / LN2) * D("2.4")
        whole, frac = scaled_log2(z << n, e - 126 - n, 5, 12, 5, lift)
        return rounded(certmath_internal_pow2(frac), whole)
    limit = (D(2) ** 128 - D(2) ** 103) ** (1 / D("2.4")) * D("1.055") - D("0.055")
    return srgb(x, Fraction(4045, 10 ** 5), lambda m, e: linear_segment(m, e, 25, 323), curve,
                largest_float_at_most(Fraction(limit)) + 1)


FUNCTIONS = [
    certmath_exp_bits, certmath_exp2_bits, certmath_exp10_bits, certmath_expm1_bits, certmath_log_bits, certmath_log2_bits, certmath_log10_bits, certmath_log1p_bits,
    certmath_sin_bits, certmath_cos_bits, certmath_tan_bits, certmath_sinpi_bits, certmath_cospi_bits, certmath_asin_bits, certmath_acos_bits, certmath_atan_bits,
    certmath_sinh_bits, certmath_cosh_bits, certmath_tanh_bits, certmath_asinh_bits, certmath_acosh_bits, certmath_atanh_bits,
    certmath_sqrt_bits, certmath_rsqrt_bits, certmath_cbrt_bits, certmath_srgb_encode_bits, certmath_srgb_decode_bits,
    certmath_erf_bits, certmath_erfc_bits, certmath_erfinv_bits, certmath_ndtri_bits,
    certmath_sigmoid_bits, certmath_silu_bits, certmath_gelu_bits, certmath_softplus_bits,
    certmath_lgamma_bits, certmath_digamma_bits, certmath_lambert_w0_bits, certmath_bessel_i0_bits, certmath_bessel_j0_bits,
]

_CONSTRUCTION.__exit__(None, None, None)
