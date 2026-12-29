"""Print traced functions as WGSL, Metal, C, Rust, and Swift.

A target is a table of templates, one per operation, plus a short hand-written prelude.
WGSL has no 64-bit integer, so there a u64 is a vec2<u32> holding (low, high).
"""

from __future__ import annotations

from dataclasses import dataclass

from .ir import BOOL, U32, U64, Function, Table, topological

_C_LIKE = {
    "add": "({0} + {1})", "sub": "({0} - {1})", "mul": "({0} * {1})",
    "and": "({0} & {1})", "or": "({0} | {1})", "xor": "({0} ^ {1})",
    "shl": "({0} << {1})", "shr": "({0} >> {1})", "lt": "({0} < {1})", "eq": "({0} == {1})",
    "not": "~{0}", "not.bool": "!{0}", "and.bool": "({0} && {1})", "or.bool": "({0} || {1})",
    "select": "({0} ? {1} : {2})", "lookup": "{t}[{0}]",
    "mulhi": "certmath_mulhi({0}, {1})", "mulhi32": "certmath_mulhi32({0}, {1})", "clz": "certmath_clz({0})",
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
    wrapper: str              # {name}: float-in, float-out wrapper
    helper_signature: str | None = None
    strip_root_prefix: str = ""
    comment: str = "// "
    note_prefix: str = "// "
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
    emitted_name = fn.name.removeprefix(t.strip_root_prefix) if public else fn.name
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


def render(t: Target, roots: list[Function]) -> str:
    root_set = set(roots)
    functions, tables = _dependencies(roots)
    parts = [t.prelude.strip("\n")]
    for tab in tables:
        values = [_literal(t, tab.ty, v) for v in tab.values]
        per = 8 if tab.ty == U32 else 4
        rows = ",\n".join(t.indent + ", ".join(values[i:i + per]) for i in range(0, len(values), per))
        parts.append(t.table.format(n=tab.name, t=t.types[tab.ty], c=len(values), v=rows))
    parts += [_render(t, fn, public=fn in root_set) for fn in functions]
    parts += [
        t.wrapper.format(name=fn.name.removeprefix(t.strip_root_prefix).removesuffix("_bits"))
        for fn in roots
    ]
    return "\n\n".join(parts) + "\n" + t.footer


def render_code_only(t: Target, roots: list[Function]) -> str:
    """Rendered output with comment-only lines stripped, so doc/banner edits do not invalidate certs."""
    prefixes = ("//", "///", "//!")
    return "\n".join(line for line in render(t, roots).splitlines()
                     if not line.lstrip().startswith(prefixes))


_NOTE = """Generated by certmath; do not edit.
SPDX-License-Identifier: MIT OR Apache-2.0
Correctly rounded binary32 functions in pure integer arithmetic: the same bits everywhere.
*_bits maps the bits of x to the bits of the result; the float form is a convenience wrapper."""


def _note(prefix: str) -> str:
    return "\n".join(prefix + line for line in _NOTE.split("\n"))


WGSL = Target(
    id="wgsl",
    file="certmath.wgsl",
    types={U32: "u32", U64: "vec2<u32>", BOOL: "bool"},
    literal={U32: "{v}u", U64: "vec2<u32>({lo}u, {hi}u)"},
    ops=_C_LIKE | {
        "select": "select({2}, {1}, {0})", "clz": "countLeadingZeros({0})", "clz.u64": "certmath_clz64({0})",
        "lo": "{0}.x", "hi": "{0}.y", "join": "vec2<u32>({0}, {1})", "wide": "certmath_wide({0}, {1})",
        "add.u64": "certmath_add64({0}, {1})", "sub.u64": "certmath_sub64({0}, {1})",
        "shl.u64": "certmath_shl64({0}, {1})", "shr.u64": "certmath_shr64({0}, {1})",
        "eq.u64": "all({0} == {1})", "lt.u64": "certmath_lt64({0}, {1})",
    },
    signature="fn {name}({params}) -> {ret} {{", param="{n}: {t}", let="let {n} = {e};", ret="return {e};",
    table="const {n} = array<{t}, {c}>(\n{v}\n);",
    wrapper="fn {name}(x: f32) -> f32 {{ return bitcast<f32>({name}_bits(bitcast<u32>(x))); }}",
    prelude=_note("// ") + """

fn certmath_wide(a: u32, b: u32) -> vec2<u32> {
    let al = a & 0xffffu; let ah = a >> 16u;
    let bl = b & 0xffffu; let bh = b >> 16u;
    let ll = al * bl;
    let m = ah * bl + (ll >> 16u);
    let n = al * bh + (m & 0xffffu);
    return vec2<u32>((n << 16u) | (ll & 0xffffu), ah * bh + (m >> 16u) + (n >> 16u));
}
fn certmath_add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}
fn certmath_sub64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}
fn certmath_lt64(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}
fn certmath_shl64(a: vec2<u32>, n: u32) -> vec2<u32> {
    let s = n & 31u;
    let r = vec2<u32>(a.x << s, (a.y << s) | ((a.x >> 1u) >> (31u - s)));
    return select(r, vec2<u32>(0u, r.x), n >= 32u);
}
fn certmath_shr64(a: vec2<u32>, n: u32) -> vec2<u32> {
    let s = n & 31u;
    let r = vec2<u32>((a.x >> s) | ((a.y << 1u) << (31u - s)), a.y >> s);
    return select(r, vec2<u32>(r.y, 0u), n >= 32u);
}
fn certmath_clz64(a: vec2<u32>) -> u32 {
    return select(countLeadingZeros(a.y), 32u + countLeadingZeros(a.x), a.y == 0u);
}
fn certmath_mulhi(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let p = certmath_wide(a.y, b.x).y;
    let q = p + certmath_wide(a.x, b.y).y;
    return certmath_add64(certmath_wide(a.y, b.y), vec2<u32>(q, select(0u, 1u, q < p)));
}
fn certmath_mulhi32(a: vec2<u32>, b: u32) -> vec2<u32> {
    return certmath_add64(certmath_wide(a.y, b), vec2<u32>(certmath_wide(a.x, b).y, 0u));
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
    ops=_c_family("uint", "ulong") | {"clz": "uint(clz({0}))"},
    signature="inline {ret} {name}({params}) {{", param="{t} {n}", let="const {t} {n} = {e};", ret="return {e};",
    table="constant {t} {n}[{c}] = {{\n{v}\n}};",
    wrapper="inline float {name}(float x) {{ return as_type<float>({name}_bits(as_type<uint>(x))); }}",
    prelude=_note("// ") + """
#include <metal_stdlib>
using namespace metal;

inline ulong certmath_mulhi(ulong a, ulong b) {
    const uint al = uint(a), ah = uint(a >> 32), bl = uint(b), bh = uint(b >> 32);
    return ulong(ah) * bh + mulhi(ah, bl) + mulhi(al, bh);
}
inline ulong certmath_mulhi32(ulong a, uint b) {
    return ulong(uint(a >> 32)) * b + mulhi(uint(a), b);
}""",
)

C = Target(
    id="c",
    file="certmath.h",
    types={U32: "uint32_t", U64: "uint64_t", BOOL: "bool"},
    literal={U32: "{v}u", U64: "{v}ull"},
    ops=_c_family("uint32_t", "uint64_t") | {"clz.u64": "certmath_clz64({0})"},
    signature="CERTMATH_FN {ret} {name}({params}) {{", param="{t} {n}", let="const {t} {n} = {e};", ret="return {e};",
    table="CERTMATH_TABLE {t} {n}[{c}] = {{\n{v}\n}};",
    wrapper="""CERTMATH_FN float {name}(float x) {{
    uint32_t b;
    memcpy(&b, &x, 4);
    b = {name}_bits(b);
    memcpy(&x, &b, 4);
    return x;
}}""",
    prelude=_note("// ") + """
// C99 or C++ with GCC or Clang, or CUDA, where everything here is device code.
#ifndef CERTMATH_H
#define CERTMATH_H
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define CERTMATH_FN __device__ static inline
#define CERTMATH_TABLE __device__ static const
#define CERTMATH_CLZ(x) __clz((int)(x))
#else
#define CERTMATH_FN static inline
#define CERTMATH_TABLE static const
#define CERTMATH_CLZ(x) __builtin_clz(x)
#endif

CERTMATH_FN uint64_t certmath_mulhi(uint64_t a, uint64_t b) {
    const uint32_t al = (uint32_t)a, ah = (uint32_t)(a >> 32), bl = (uint32_t)b, bh = (uint32_t)(b >> 32);
    return (uint64_t)ah * bh + ((uint64_t)ah * bl >> 32) + ((uint64_t)al * bh >> 32);
}
CERTMATH_FN uint64_t certmath_mulhi32(uint64_t a, uint32_t b) {
    return (uint64_t)(uint32_t)(a >> 32) * b + ((uint64_t)(uint32_t)a * b >> 32);
}
CERTMATH_FN uint32_t certmath_clz(uint32_t x) {
    return x ? (uint32_t)CERTMATH_CLZ(x) : 32u;
}
CERTMATH_FN uint32_t certmath_clz64(uint64_t x) {
    return x >> 32 ? certmath_clz((uint32_t)(x >> 32)) : 32u + certmath_clz((uint32_t)x);
}""",
    footer="\n#undef CERTMATH_FN\n#undef CERTMATH_TABLE\n#undef CERTMATH_CLZ\n#endif  // CERTMATH_H\n",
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
    strip_root_prefix="certmath_",
    table="static {n}: [{t}; {c}] = [\n{v},\n];",
    wrapper="#[inline]\npub fn {name}(x: f32) -> f32 {{\n    f32::from_bits({name}_bits(x.to_bits()))\n}}",
    comment="/// ",
    note_prefix="// ",
    prelude=_note("//! ") + """
#![no_std]
#![forbid(unsafe_code)]
#![allow(clippy::all, unused_parens, dead_code)]

#[inline]
fn certmath_mulhi(a: u64, b: u64) -> u64 {
    let (al, ah, bl, bh) = (a & 0xffff_ffff, a >> 32, b & 0xffff_ffff, b >> 32);
    ah * bh + (ah * bl >> 32) + (al * bh >> 32)
}
#[inline]
fn certmath_mulhi32(a: u64, b: u32) -> u64 {
    (a >> 32) * b as u64 + ((a & 0xffff_ffff) * b as u64 >> 32)
}""",
)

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
    signature="@inlinable public static func {name}({params}) -> {ret} {{", param="_ {n}: {t}",
    helper_signature="@inlinable static func {name}({params}) -> {ret} {{",
    strip_root_prefix="certmath_",
    let="let {n}: {t} = {e}", ret="return {e}",
    table="@usableFromInline static let {n}: [{t}] = [\n{v}\n]",
    wrapper="@inlinable public static func {name}(_ x: Float) -> Float {{ Float(bitPattern: {name}_bits(x.bitPattern)) }}",
    comment="/// ",
    note_prefix="// ",
    prelude=_note("// ") + """
public enum CertMath {

@inlinable static func certmath_mulhi(_ a: UInt64, _ b: UInt64) -> UInt64 {
    let al = a & 0xffff_ffff, ah = a &>> 32, bl = b & 0xffff_ffff, bh = b &>> 32
    return ah &* bh &+ (ah &* bl) &>> 32 &+ (al &* bh) &>> 32
}
@inlinable static func certmath_mulhi32(_ a: UInt64, _ b: UInt32) -> UInt64 {
    return (a &>> 32) &* UInt64(b) &+ ((a & 0xffff_ffff) &* UInt64(b)) &>> 32
}""",
    footer="\n}\n",
)

TARGETS = (WGSL, METAL, C, RUST, SWIFT)
TARGETS_BY_ID = {t.id: t for t in TARGETS}
