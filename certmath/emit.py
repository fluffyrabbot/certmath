"""Print traced functions as WGSL, Metal, C, Rust, and Swift.

A target is a table of templates, one per operation, plus a short hand-written prelude.
WGSL has no 64-bit integer, so there a u64 is a vec2<u32> holding (low, high).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib

from .ir import BOOL, U32, U64, Function, Table, topological

_C_LIKE = {
    "add": "({0} + {1})", "sub": "({0} - {1})", "mul": "({0} * {1})",
    "and": "({0} & {1})", "or": "({0} | {1})", "xor": "({0} ^ {1})",
    "shl": "({0} << {1})", "shr": "({0} >> {1})", "lt": "({0} < {1})", "eq": "({0} == {1})",
    "not": "~{0}", "not.bool": "!{0}", "and.bool": "({0} && {1})", "or.bool": "({0} || {1})",
    "select": "({0} ? {1} : {2})", "lookup": "{t}[{0}]",
    "mulhi": "certmath_internal_mulhi({0}, {1})", "mulhi32": "certmath_internal_mulhi32({0}, {1})", "clz": "certmath_internal_clz({0})",
}


@dataclass(frozen=True)
class Target:
    id: str
    file: str
    types: dict[str, str]
    ops: dict[str, str]
    literal: dict[str, str]
    prelude: str
    signature: str            # {doc} {name} {params} {ret}
    param: str                # {n} {t}
    let: str                  # {n} {t} {e}
    ret: str                  # {e}
    table: str                # {n} {t} {c} {v}
    wrapper: str              # {name} {bits} {doc}: float-in, float-out wrapper
    helper_signature: str | None = None
    public_name: Callable[[str], str] = str      # "certmath_exp_bits" -> the target's spelling
    float_name: Callable[[str], str] = lambda name: name.removesuffix("_bits")
    guard: str = ""           # {n} {body}: lets separately rendered files define the same thing once
    comment: str = "// "
    note_prefix: str = "// "
    helpers: tuple[tuple[str, str], ...] = ()    # (name, code) of the hand-written pieces
    footer: str = ""
    indent: str = "    "


def _literal(t: Target, ty: str, v: int) -> str:
    if ty == BOOL:
        return "true" if v else "false"
    v, lo, hi = (str(x) if x < 1000 else hex(x) for x in (v, v & 0xFFFFFFFF, v >> 32))
    return t.literal[ty].format(v=v, lo=lo, hi=hi)


def _render(t: Target, fn: Function, *, public: bool = True) -> str:
    order = topological(fn.body)
    uses: dict[int, int] = {}
    for n in order:
        for a in n.args:
            uses[id(a)] = uses.get(id(a), 0) + 1
    text: dict[int, str] = {}
    weight: dict[int, int] = {}
    lines, count = [], 0
    for n in order:
        args = [text[id(a)] for a in n.args]
        size = 1 + sum(weight[id(a)] for a in n.args)
        if n.op == "param":
            e = n.aux[1]
        elif n.op == "const":
            e = _literal(t, n.ty, n.aux)
        elif n.op == "call":
            e = f"{t.ops.get('call', '')}{n.aux.name}({', '.join(args)})"
        else:
            operand = n.args[0].ty if n.args else n.ty
            template = t.ops.get(f"{n.op}.{operand}") or t.ops[n.op]
            e = template.format(*args, t=t.ops.get("table", "") + n.aux.name if n.op == "lookup" else "")
        leaf = n.op in ("param", "const")
        # Name anything used twice, and anything too long to read inline.
        if not leaf and n is not fn.body and (uses[id(n)] > 1 or size > 6):
            name, count = f"t{count}", count + 1
            lines.append(t.indent + t.let.format(n=name, t=t.types[n.ty], e=_unwrap(e)))
            text[id(n)], weight[id(n)] = name, 0
        else:
            text[id(n)], weight[id(n)] = e, 0 if leaf else size
    params = ", ".join(t.param.format(n=p.aux[1], t=t.types[p.ty]) for p in fn.params)
    sig = t.signature if public else (t.helper_signature or t.signature)
    emitted_name = t.public_name(fn.name) if public else fn.name
    doc = fn.doc if public else f"Internal helper (requires caller preconditions): {fn.doc}"
    head = sig.format(name=emitted_name, params=params, ret=t.types[fn.body.ty], doc=doc)
    comment = t.comment if public else t.note_prefix
    return "\n".join([comment + doc, head, *lines, t.indent + t.ret.format(e=_unwrap(text[id(fn.body)])), "}"])


def _unwrap(e: str) -> str:
    """Drop one redundant outer pair of parentheses."""
    if not (e.startswith("(") and e.endswith(")")):
        return e
    depth = 0
    for i, c in enumerate(e):
        depth += (c == "(") - (c == ")")
        if depth == 0:
            return e[1:-1] if i == len(e) - 1 else e
    return e


def _dependencies(roots: list[Function]) -> tuple[list[Function], list[Table]]:
    functions, tables = [], []

    def visit(fn):
        if fn in functions:
            return
        for n in topological(fn.body):
            if n.op == "call":
                visit(n.aux)
            elif n.op == "lookup" and n.aux not in tables:
                tables.append(n.aux)
        functions.append(fn)

    for fn in roots:
        visit(fn)
    return functions, tables


def _once(t: Target, name: str, body: str) -> str:
    return t.guard.format(n=name, body=body) if t.guard else body


def render(t: Target, roots: list[Function]) -> str:
    """One self-contained source file with `roots` public and everything they need internal."""
    root_set = set(roots)
    functions, tables = _dependencies(roots)
    parts = [t.prelude.strip("\n")]
    parts += [_once(t, name, body.strip("\n")) for name, body in t.helpers]
    for tab in tables:
        values = [_literal(t, tab.ty, v) for v in tab.values]
        per = 8 if tab.ty == U32 else 4
        rows = ",\n".join(t.indent + ", ".join(values[i:i + per]) for i in range(0, len(values), per))
        parts.append(_once(t, tab.name, t.table.format(n=tab.name, t=t.types[tab.ty], c=len(values), v=rows)))
    parts += [_once(t, fn.name, _render(t, fn, public=fn in root_set)) for fn in functions]
    for fn in roots:
        name = t.float_name(t.public_name(fn.name))
        parts.append(_once(t, fn.name.removesuffix("_bits"),
                           t.wrapper.format(name=name, bits=t.public_name(fn.name), doc=fn.doc)))
    return "\n\n".join(parts) + "\n" + t.footer


def render_subset(t: Target, roots: list[Function]) -> str:
    """render() for a hand-picked list: each function once, in the order given, and in C under a header
    guard named after the content, so that different subsets can meet in one translation unit."""
    text = render(t, list(dict.fromkeys(roots)))
    if t is C:
        text = text.replace(C_GUARD, f"CERTMATH_SUBSET_{hashlib.sha256(text.encode()).hexdigest()[:8]}_H")
    return text


def render_code_only(t: Target, roots: list[Function]) -> str:
    """Rendered output with comment-only lines stripped, so doc/banner edits do not invalidate certs."""
    prefixes = ("//", "///", "//!")
    return "\n".join(line for line in render(t, roots).splitlines()
                     if not line.lstrip().startswith(prefixes))


_NOTE = """Generated by certmath; do not edit.
SPDX-License-Identifier: MIT OR Apache-2.0
Correctly rounded binary32 functions in pure integer arithmetic: the same bits everywhere.
The bits form maps the bits of x to the bits of the result; the float form is a convenience wrapper.
Names containing certmath_internal are private details that may change in any release."""


def _note(prefix: str) -> str:
    return "\n".join(prefix + line for line in _NOTE.split("\n"))


WGSL = Target(
    id="wgsl",
    file="certmath.wgsl",
    types={U32: "u32", U64: "vec2<u32>", BOOL: "bool"},
    literal={U32: "{v}u", U64: "vec2<u32>({lo}u, {hi}u)"},
    ops=_C_LIKE | {
        "select": "select({2}, {1}, {0})", "clz": "countLeadingZeros({0})", "clz.u64": "certmath_internal_clz64({0})",
        "lo": "{0}.x", "hi": "{0}.y", "join": "vec2<u32>({0}, {1})", "wide": "certmath_internal_wide({0}, {1})",
        "add.u64": "certmath_internal_add64({0}, {1})", "sub.u64": "certmath_internal_sub64({0}, {1})",
        "shl.u64": "certmath_internal_shl64({0}, {1})", "shr.u64": "certmath_internal_shr64({0}, {1})",
        "eq.u64": "all({0} == {1})", "lt.u64": "certmath_internal_lt64({0}, {1})",
    },
    signature="fn {name}({params}) -> {ret} {{", param="{n}: {t}", let="let {n} = {e};", ret="return {e};",
    table="const {n} = array<{t}, {c}>(\n{v}\n);",
    wrapper="fn {name}(x: f32) -> f32 {{ return bitcast<f32>({bits}(bitcast<u32>(x))); }}",
    prelude=_note("// ") + """

fn certmath_internal_wide(a: u32, b: u32) -> vec2<u32> {
    let al = a & 0xffffu; let ah = a >> 16u;
    let bl = b & 0xffffu; let bh = b >> 16u;
    let ll = al * bl;
    let m = ah * bl + (ll >> 16u);
    let n = al * bh + (m & 0xffffu);
    return vec2<u32>((n << 16u) | (ll & 0xffffu), ah * bh + (m >> 16u) + (n >> 16u));
}
fn certmath_internal_add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}
fn certmath_internal_sub64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}
fn certmath_internal_lt64(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}
fn certmath_internal_shl64(a: vec2<u32>, n: u32) -> vec2<u32> {
    let s = n & 31u;
    let r = vec2<u32>(a.x << s, (a.y << s) | ((a.x >> 1u) >> (31u - s)));
    return select(r, vec2<u32>(0u, r.x), n >= 32u);
}
fn certmath_internal_shr64(a: vec2<u32>, n: u32) -> vec2<u32> {
    let s = n & 31u;
    let r = vec2<u32>((a.x >> s) | ((a.y << 1u) << (31u - s)), a.y >> s);
    return select(r, vec2<u32>(r.y, 0u), n >= 32u);
}
fn certmath_internal_clz64(a: vec2<u32>) -> u32 {
    return select(countLeadingZeros(a.y), 32u + countLeadingZeros(a.x), a.y == 0u);
}
fn certmath_internal_mulhi(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let p = certmath_internal_wide(a.y, b.x).y;
    let q = p + certmath_internal_wide(a.x, b.y).y;
    return certmath_internal_add64(certmath_internal_wide(a.y, b.y), vec2<u32>(q, select(0u, 1u, q < p)));
}
fn certmath_internal_mulhi32(a: vec2<u32>, b: u32) -> vec2<u32> {
    return certmath_internal_add64(certmath_internal_wide(a.y, b), vec2<u32>(certmath_internal_wide(a.x, b).y, 0u));
}""",
)

_NATIVE64 = {"lo": "({u32})({0})", "hi": "({u32})({0} >> 32)", "join": "(({u64})({1}) << 32 | {0})",
             "wide": "(({u64})({0}) * {1})"}


def _c_family(u32: str, u64: str) -> dict[str, str]:
    return _C_LIKE | {k: v.replace("{u32}", u32).replace("{u64}", u64) for k, v in _NATIVE64.items()}


METAL = Target(
    id="metal",
    file="certmath.metal",
    types={U32: "uint", U64: "ulong", BOOL: "bool"},
    literal={U32: "{v}u", U64: "{v}ul"},
    ops=_c_family("uint", "ulong") | {"clz": "uint(metal::clz({0}))"},
    signature="inline {ret} {name}({params}) {{", param="{t} {n}", let="const {t} {n} = {e};", ret="return {e};",
    table="constant {t} {n}[{c}] = {{\n{v}\n}};",
    wrapper="inline float {name}(float x) {{ return as_type<float>({bits}(as_type<uint>(x))); }}",
    prelude=_note("// ") + """
#include <metal_stdlib>

inline ulong certmath_internal_mulhi(ulong a, ulong b) {
    const uint al = uint(a), ah = uint(a >> 32), bl = uint(b), bh = uint(b >> 32);
    return ulong(ah) * bh + metal::mulhi(ah, bl) + metal::mulhi(al, bh);
}
inline ulong certmath_internal_mulhi32(ulong a, uint b) {
    return ulong(uint(a >> 32)) * b + metal::mulhi(uint(a), b);
}""",
)

C_GUARD = "CERTMATH_H"

# If int is wider than 32 bits, uint32_t promotes to signed int. Keep the calculation
# unsigned and truncate each wrapping operation before its result enters a larger expression.
_C_WRAPPING = {
    f"{op}.u32": "((uint32_t)((certmath_internal_uint)({0}) " + symbol + " {1}))"
    for op, symbol in (("add", "+"), ("sub", "-"), ("mul", "*"), ("shl", "<<"))
}

C = Target(
    id="c",
    file="certmath.h",
    types={U32: "uint32_t", U64: "uint64_t", BOOL: "bool"},
    literal={U32: "UINT32_C({v})", U64: "{v}ull"},
    ops=_c_family("uint32_t", "uint64_t") | _C_WRAPPING | {
        "not.u32": "((uint32_t)~(certmath_internal_uint)({0}))", "clz.u64": "certmath_internal_clz64({0})",
    },
    signature="CERTMATH_INTERNAL_FN {ret} {name}({params}) {{", param="{t} {n}", let="const {t} {n} = {e};", ret="return {e};",
    table="CERTMATH_INTERNAL_TABLE {t} {n}[{c}] = {{\n{v}\n}};",
    wrapper="""CERTMATH_INTERNAL_FN float {name}(float x) {{
    uint32_t b;
    memcpy(&b, &x, 4);
    b = {bits}(b);
    memcpy(&x, &b, 4);
    return x;
}}""",
    prelude=_note("// ") + """
// C99, C++11 or CUDA, where everything here is __device__ code.
#ifndef """ + C_GUARD + """
#define """ + C_GUARD + """
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#if defined(CERTMATH_INTERNAL_FN) || defined(CERTMATH_INTERNAL_TABLE) || defined(CERTMATH_INTERNAL_CLZ)
#error "CERTMATH_INTERNAL_* macro names are reserved by certmath"
#endif
#ifdef __CUDACC__
#define CERTMATH_INTERNAL_FN __device__ static inline
#define CERTMATH_INTERNAL_TABLE __device__ static const
#else
#define CERTMATH_INTERNAL_FN static inline
#define CERTMATH_INTERNAL_TABLE static const
#endif""",
    helpers=(
        ("certmath_internal_uint", """
#if UINT_MAX > 0xffffffffu
typedef unsigned int certmath_internal_uint;
#else
typedef uint32_t certmath_internal_uint;
#endif"""),
        ("certmath_internal_mulhi", """
CERTMATH_INTERNAL_FN uint64_t certmath_internal_mulhi(uint64_t a, uint64_t b) {
    const uint32_t al = (uint32_t)a, ah = (uint32_t)(a >> 32), bl = (uint32_t)b, bh = (uint32_t)(b >> 32);
    return (uint64_t)ah * bh + ((uint64_t)ah * bl >> 32) + ((uint64_t)al * bh >> 32);
}"""),
        ("certmath_internal_mulhi32", """
CERTMATH_INTERNAL_FN uint64_t certmath_internal_mulhi32(uint64_t a, uint32_t b) {
    return (uint64_t)(uint32_t)(a >> 32) * b + ((uint64_t)(uint32_t)a * b >> 32);
}"""),
        ("certmath_internal_clz", """
#ifdef __CUDACC__
#define CERTMATH_INTERNAL_CLZ(x) __clz((int)(x))
#elif (defined(__GNUC__) || defined(__clang__)) && UINT_MAX >= 0xffffffffu
#define CERTMATH_INTERNAL_CLZ(x) ((uint32_t)__builtin_clz((unsigned int)(x)) - (uint32_t)(sizeof(unsigned int) * CHAR_BIT - 32))
#elif (defined(__GNUC__) || defined(__clang__)) && ULONG_MAX >= 0xfffffffful
#define CERTMATH_INTERNAL_CLZ(x) ((uint32_t)__builtin_clzl((unsigned long)(x)) - (uint32_t)(sizeof(unsigned long) * CHAR_BIT - 32))
#else
CERTMATH_INTERNAL_FN uint32_t certmath_internal_clz32(uint32_t x) {
    if (!x) return 32;
    uint32_t n = 31;
    if (x >> 16) { n -= 16; x >>= 16; }
    if (x >> 8) { n -= 8; x >>= 8; }
    if (x >> 4) { n -= 4; x >>= 4; }
    if (x >> 2) { n -= 2; x >>= 2; }
    return n - (x >> 1);
}
#define CERTMATH_INTERNAL_CLZ(x) certmath_internal_clz32(x)
#endif
CERTMATH_INTERNAL_FN uint32_t certmath_internal_clz(uint32_t x) {
    return x ? (uint32_t)CERTMATH_INTERNAL_CLZ(x) : UINT32_C(32);
}"""),
        ("certmath_internal_clz64", """
CERTMATH_INTERNAL_FN uint32_t certmath_internal_clz64(uint64_t x) {
    return x >> 32 ? certmath_internal_clz((uint32_t)(x >> 32)) : UINT32_C(32) + certmath_internal_clz((uint32_t)x);
}"""),
    ),
    # Only include guards persist when different subsets share a translation unit.
    guard="#ifndef CERTMATH_INCLUDED_{n}\n#define CERTMATH_INCLUDED_{n}\n{body}\n#endif",
    footer="\n#undef CERTMATH_INTERNAL_FN\n#undef CERTMATH_INTERNAL_TABLE\n#undef CERTMATH_INTERNAL_CLZ\n"
           "#endif  // " + C_GUARD + "\n",
)

RUST = Target(
    id="rust",
    file="certmath.rs",
    types={U32: "u32", U64: "u64", BOOL: "bool"},
    literal={U32: "{v}_u32", U64: "{v}_u64"},
    ops=_C_LIKE | {
        "add": "{0}.wrapping_add({1})", "sub": "{0}.wrapping_sub({1})", "mul": "{0}.wrapping_mul({1})",
        "not": "(!{0})", "select": "(if {0} {{ {1} }} else {{ {2} }})", "clz": "{0}.leading_zeros()",
        "lookup": "{t}[{0} as usize]", "lo": "({0} as u32)", "hi": "(({0} >> 32) as u32)",
        "join": "(({1} as u64) << 32 | {0} as u64)", "wide": "({0} as u64 * {1} as u64)",
    },
    signature="#[inline]\npub fn {name}({params}) -> {ret} {{", param="{n}: {t}", let="let {n} = {e};", ret="{e}",
    helper_signature="#[inline]\nfn {name}({params}) -> {ret} {{",
    public_name=lambda name: name.removeprefix("certmath_"),
    table="static {n}: [{t}; {c}] = [\n{v},\n];",
    wrapper="/// {doc} The correctly rounded binary32 result; see [`{bits}`] for the bit-exact form.\n"
            "#[inline]\npub fn {name}(x: f32) -> f32 {{\n    f32::from_bits({bits}(x.to_bits()))\n}}",
    comment="/// ",
    note_prefix="// ",
    prelude=_note("//! ") + """
//!
//! `certmath::exp_bits(x: u32) -> u32` and `certmath::exp(x: f32) -> f32`, and so on. These names are
//! binary32 for good: another format would come under names of its own (`exp_f16`, `exp_f64`).
#![no_std]
#![forbid(unsafe_code)]
// Fully parenthesized on purpose; and clippy's analyses do not finish on straight-line code this long.
#![allow(unused_parens, clippy::all)]

#[inline]
#[allow(dead_code)] // some subsets need only one of these two
fn certmath_internal_mulhi(a: u64, b: u64) -> u64 {
    let (al, ah, bl, bh) = (a & 0xffff_ffff, a >> 32, b & 0xffff_ffff, b >> 32);
    ah * bh + (ah * bl >> 32) + (al * bh >> 32)
}
#[inline]
#[allow(dead_code)]
fn certmath_internal_mulhi32(a: u64, b: u32) -> u64 {
    (a >> 32) * b as u64 + ((a & 0xffff_ffff) * b as u64 >> 32)
}""",
)


def _swift_name(name: str) -> str:
    """certmath_lambert_w0_bits -> lambertW0Bits"""
    first, *rest = name.removeprefix("certmath_").split("_")
    return first + "".join(word.capitalize() for word in rest)


SWIFT = Target(
    id="swift",
    file="CertMath.swift",
    types={U32: "UInt32", U64: "UInt64", BOOL: "Bool"},
    literal={U32: "{v}", U64: "{v}"},
    ops=_C_LIKE | {
        "add": "({0} &+ {1})", "sub": "({0} &- {1})", "mul": "({0} &* {1})",
        "shl": "({0} &<< {1})", "shr": "({0} &>> {1})",
        "shl.u64": "({0} &<< UInt64({1}))", "shr.u64": "({0} &>> UInt64({1}))",
        "lo": "UInt32(truncatingIfNeeded: {0})", "hi": "UInt32(truncatingIfNeeded: {0} &>> 32)",
        "join": "(UInt64({1}) &<< 32 | UInt64({0}))", "wide": "(UInt64({0}) &* UInt64({1}))",
        "clz": "UInt32({0}.leadingZeroBitCount)", "lookup": "{t}[Int({0})]",
    },
    signature="@inlinable public func {name}({params}) -> {ret} {{", param="_ {n}: {t}",
    helper_signature="@inlinable internal func {name}({params}) -> {ret} {{",
    public_name=_swift_name,
    float_name=lambda name: name.removesuffix("Bits"),
    let="let {n}: {t} = {e}", ret="return {e}",
    table="@usableFromInline internal let {n}: [{t}] = [\n{v}\n]",
    wrapper="/// {doc} The correctly rounded binary32 result; see `{bits}` for the bit-exact form.\n"
            "@inlinable public func {name}(_ x: Float) -> Float {{ Float(bitPattern: {bits}(x.bitPattern)) }}",
    comment="/// ",
    note_prefix="// ",
    prelude=_note("// ") + """

@inlinable internal func certmath_internal_mulhi(_ a: UInt64, _ b: UInt64) -> UInt64 {
    let al = a & 0xffff_ffff, ah = a &>> 32, bl = b & 0xffff_ffff, bh = b &>> 32
    return ah &* bh &+ (ah &* bl) &>> 32 &+ (al &* bh) &>> 32
}
@inlinable internal func certmath_internal_mulhi32(_ a: UInt64, _ b: UInt32) -> UInt64 {
    return (a &>> 32) &* UInt64(b) &+ ((a & 0xffff_ffff) &* UInt64(b)) &>> 32
}""",
)

TARGETS = (WGSL, METAL, C, RUST, SWIFT)
TARGETS_BY_ID = {t.id: t for t in TARGETS}
