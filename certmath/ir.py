"""A straight-line integer language with two number types, u32 and u64.

Functions are written as ordinary Python and traced into expression graphs, which
`emit.py` prints as WGSL, Metal, C, Rust and Swift, and `evaluate` runs directly.

Every operation has one exact meaning on every target, which is the whole point: WGSL
lets a compiler reorder, fuse or flush floating-point code, but not integer code.
Arithmetic wraps. A shift by the full width or more is an error, not a value, and so is
a table index out of range; `evaluate` raises on both, even on a path a `select` drops.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

M32, M64 = 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF
U32, U64, BOOL = "u32", "u64", "bool"
_MASK = {U32: M32, U64: M64, BOOL: 1}


@dataclass(frozen=True)
class Table:
    name: str
    ty: str
    values: tuple[int, ...]


class Node:
    """One value. Equal expressions are the same object, so shared work is found for free."""

    __slots__ = ("op", "args", "ty", "aux")
    _pool: dict = {}

    def __new__(cls, op, ty, args=(), aux=None):
        if args and op not in ("lookup", "call") and all(a.op == "const" for a in args):
            return const(int(apply(op, ty, args, [a.aux for a in args])), ty)
        key = (op, ty, tuple(id(a) for a in args), aux)
        if key not in cls._pool:
            node = object.__new__(cls)
            node.op, node.ty, node.args, node.aux = op, ty, tuple(args), aux
            cls._pool[key] = node
        return cls._pool[key]

    def _lift(self, other):
        return other if isinstance(other, Node) else const(other, self.ty)

    def _binary(self, op, other, ty=None):
        other = self._lift(other)
        assert self.ty == other.ty, f"{op}: {self.ty} and {other.ty}"
        if other.op == "const" and other.aux == 0 and other.ty != BOOL:
            if op in ("add", "sub", "or", "xor"):
                return self
            if op == "lt":
                return const(0, BOOL)
        return Node(op, ty or self.ty, (self, other))

    def _shift(self, op, n):
        n = n if isinstance(n, Node) else const(n, U32)
        return self if n.op == "const" and n.aux == 0 else Node(op, self.ty, (self, n))

    def __add__(self, o): return self._binary("add", o)
    def __sub__(self, o): return self._binary("sub", o)
    def __and__(self, o): return self._binary("and", o)
    def __or__(self, o): return self._binary("or", o)
    def __xor__(self, o): return self._binary("xor", o)
    def __invert__(self): return self.args[0] if self.op == "not" else Node("not", self.ty, (self,))
    def __neg__(self): return const(0, self.ty) - self
    def __lshift__(self, n): return self._shift("shl", n)
    def __rshift__(self, n): return self._shift("shr", n)
    def __lt__(self, o): return self._binary("lt", o, BOOL)
    def __ge__(self, o): return ~(self < o)
    def eq(self, o): return self._binary("eq", o, BOOL)

    def __mul__(self, o):
        assert self.ty == U32, "a u64 has only mulhi() and mulhi32()"
        return self._binary("mul", o)

    def __floordiv__(self, d: int):
        """Division of a number below 2^29 by a constant, as an exact multiplication. The IR
        omits runtime integer division for uniform cross-GPU semantics and performance."""
        assert self.ty == U32 and 1 < d < 1 << 29
        s = next(s for s in range(32) if (-(1 << 32 + s) % d) << 29 <= 1 << 32 + s)
        return wide(self, -(-(1 << 32 + s) // d)).hi >> s

    @property
    def lo(self):
        return self.args[0] if self.op == "join" else Node("lo", U32, (self,))

    @property
    def hi(self):
        return self.args[1] if self.op == "join" else Node("hi", U32, (self,))


def const(value: int, ty: str = U32) -> Node:
    return Node("const", ty, aux=value & _MASK[ty])


def join(lo: Node, hi: Node | int) -> Node:
    """The u64 with these two halves."""
    return Node("join", U64, (lo, hi if isinstance(hi, Node) else const(hi)))


def widen(x: Node) -> Node:
    """A u32 or a bool as a number."""
    return select(x, const(1), const(0)) if x.ty == BOOL else join(x, 0)


def select(cond: Node, yes: Node, no: Node) -> Node:
    assert cond.ty == BOOL and yes.ty == no.ty
    if cond.op == "const":
        return yes if cond.aux else no
    return yes if yes is no else Node("select", yes.ty, (cond, yes, no))


def wide(a: Node, b: Node | int) -> Node:
    """The exact 64-bit product of two u32."""
    return Node("wide", U64, (a, a._lift(b)))


def mulhi(a: Node, b: Node | int) -> Node:
    """High half of a u64 product, up to 2 below the true value: the low halves' product
    and the carry out of the middle are left out, identically on every target."""
    return Node("mulhi", U64, (a, a._lift(b)))


def mulhi32(a: Node, b: Node) -> Node:
    """(a * b) >> 32 for a u64 and a u32, exactly."""
    assert a.ty == U64 and b.ty == U32
    return Node("mulhi32", U64, (a, b))


def clz(x: Node) -> Node:
    """Leading zeros. The argument must not be zero on a path that matters."""
    return Node("clz", U32, (x,))


def lookup(table: Table, index: Node) -> Node:
    return Node("lookup", table.ty, (index,), table)


@dataclass(eq=False)
class Function:
    name: str
    doc: str
    params: tuple[Node, ...]
    body: Node

    def __call__(self, *args: Node) -> Node:
        assert [a.ty for a in args] == [p.ty for p in self.params], self.name
        return Node("call", self.body.ty, args, self)


def function(*types: str) -> Callable[[Callable], Function]:
    """Trace a Python function into a `Function`; calling that emits a real call."""
    def trace(f: Callable) -> Function:
        names = f.__code__.co_varnames[: f.__code__.co_argcount]
        params = tuple(Node("param", ty, aux=(f.__name__, n)) for n, ty in zip(names, types, strict=True))
        return Function(f.__name__, " ".join((f.__doc__ or "").split()), params, f(*params))
    return trace


def topological(root: Node) -> list[Node]:
    """Every node `root` depends on, arguments first."""
    seen, order, stack = set(), [], [(root, False)]
    while stack:
        node, ready = stack.pop()
        if ready:
            order.append(node)
        elif id(node) not in seen:
            seen.add(id(node))
            stack.append((node, True))
            stack.extend((a, False) for a in reversed(node.args))
    return order


def apply(op: str, ty: str, args: tuple[Node, ...], v: list[int]) -> int:
    """The meaning of every operation except `lookup` and `call`."""
    if op in ("shl", "shr"):
        width = 64 if ty == U64 else 32
        if not (0 <= v[1] < width):
            raise ArithmeticError(f"shift of a {ty} by {v[1]}")
        return (v[0] << v[1]) & _MASK[ty] if op == "shl" else v[0] >> v[1]
    if op == "mulhi":
        (ah, al), (bh, bl) = divmod(v[0], 1 << 32), divmod(v[1], 1 << 32)
        return ah * bh + (ah * bl >> 32) + (al * bh >> 32)
    if op == "select":
        return v[1] if v[0] else v[2]
    if op == "clz":
        return (64 if args[0].ty == U64 else 32) - v[0].bit_length()
    x, y = (v + [0])[:2]
    return {
        "add": lambda: x + y, "sub": lambda: x - y, "mul": lambda: x * y,
        "and": lambda: x & y, "or": lambda: x | y, "xor": lambda: x ^ y, "not": lambda: ~x,
        "lt": lambda: x < y, "eq": lambda: x == y, "lo": lambda: x, "hi": lambda: x >> 32,
        "join": lambda: x | y << 32, "wide": lambda: x * y, "mulhi32": lambda: x * y >> 32,
    }[op]() & _MASK[ty]


def evaluate(fn: Function, *args: int) -> int:
    """Run a function on plain integers. Slow, and the definition the targets must match."""
    env = {}
    for p, a in zip(fn.params, args, strict=True):
        if p.ty == BOOL:
            if type(a) not in (int, bool) or not (0 <= int(a) <= 1):
                raise ValueError(f"{fn.name}: invalid {p.ty} argument {a!r}")
            env[id(p)] = int(a)
        else:
            if type(a) is not int or not (0 <= a <= _MASK[p.ty]):
                raise ValueError(f"{fn.name}: invalid {p.ty} argument {a!r}")
            env[id(p)] = a
    for n in topological(fn.body):
        v = [env[id(a)] for a in n.args]
        if n.op == "param":
            continue
        if n.op == "const":
            env[id(n)] = n.aux
        elif n.op == "call":
            env[id(n)] = evaluate(n.aux, *v)
        elif n.op == "lookup":
            if not (0 <= v[0] < len(n.aux.values)):
                raise ArithmeticError(f"{fn.name}: {n.aux.name}[{v[0]}]")
            env[id(n)] = n.aux.values[v[0]]
        else:
            env[id(n)] = apply(n.op, n.ty, n.args, v)
    return env[id(fn.body)]
