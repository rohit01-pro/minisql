"""Expression binding, compilation to closures and SQL three-valued-logic semantics (matching SQLite)."""
from __future__ import annotations
import re

from . import ast as A
from .parser import SQLError


# ----------------------------------------------------------------------- tree helpers
def children(e):
    if isinstance(e, A.Un):
        return (e.e,)
    if isinstance(e, A.Bin):
        return (e.l, e.r)
    if isinstance(e, A.IsNull):
        return (e.e,)
    if isinstance(e, A.Between):
        return (e.e, e.lo, e.hi)
    if isinstance(e, A.InList):
        return (e.e,) + tuple(e.items)
    if isinstance(e, A.Like):
        return (e.e, e.pat)
    if isinstance(e, A.Func):
        return tuple(e.args)
    return ()


def walk(e):
    yield e
    for c in children(e):
        yield from walk(c)


def is_agg(e) -> bool:
    return isinstance(e, A.Func) and e.name in A.AGGREGATES


def contains_agg(e) -> bool:
    return any(is_agg(n) for n in walk(e))


def map_expr(e, fn):
    """Rebuild an expression bottom-up, applying fn to every node (fn returns a replacement or the node itself)."""
    if isinstance(e, A.Un):
        e = A.Un(e.op, map_expr(e.e, fn))
    elif isinstance(e, A.Bin):
        e = A.Bin(e.op, map_expr(e.l, fn), map_expr(e.r, fn))
    elif isinstance(e, A.IsNull):
        e = A.IsNull(map_expr(e.e, fn), e.neg)
    elif isinstance(e, A.Between):
        e = A.Between(map_expr(e.e, fn), map_expr(e.lo, fn), map_expr(e.hi, fn), e.neg)
    elif isinstance(e, A.InList):
        e = A.InList(map_expr(e.e, fn), tuple(map_expr(x, fn) for x in e.items), e.neg)
    elif isinstance(e, A.Like):
        e = A.Like(map_expr(e.e, fn), map_expr(e.pat, fn), e.neg)
    elif isinstance(e, A.Func):
        e = A.Func(e.name, tuple(map_expr(x, fn) for x in e.args), e.distinct)
    return fn(e)


def qualify(e, colmap: dict):
    """Resolve every column reference to a lower-case (alias, name) pair. colmap: alias -> set of column names."""
    def fix(n):
        if isinstance(n, A.Col):
            name = n.name.lower()
            if n.table is not None:
                alias = n.table.lower()
                if alias not in colmap or name not in colmap[alias]:
                    raise SQLError(f"no such column: {n.table}.{n.name}")
                return A.Col(alias, name)
            owners = [a for a, cols in colmap.items() if name in cols]
            if not owners:
                raise SQLError(f"no such column: {n.name}")
            if len(owners) > 1:
                raise SQLError(f"ambiguous column name: {n.name}")
            return A.Col(owners[0], name)
        return n
    return map_expr(e, fix)


def aliases_of(e) -> set:
    return {n.table for n in walk(e) if isinstance(n, A.Col)}


def conjuncts(e) -> list:
    if e is None:
        return []
    if isinstance(e, A.Bin) and e.op == "AND":
        return conjuncts(e.l) + conjuncts(e.r)
    return [e]


def and_all(parts):
    out = None
    for p in parts:
        out = p if out is None else A.Bin("AND", out, p)
    return out


# ----------------------------------------------------------------------- value semantics
def truthy(v) -> bool:
    return v is not None and v != 0


def type_rank(v) -> int:
    return 1 if isinstance(v, (int, float)) else 2  # SQLite orders NULL < numbers < text


def compare(a, b) -> int:
    """Total order for non-NULL values: numbers before text."""
    ra, rb = type_rank(a), type_rank(b)
    if ra != rb:
        return -1 if ra < rb else 1
    return (a > b) - (a < b)


def sort_key(v):
    return (0,) if v is None else (1, v) if isinstance(v, (int, float)) else (2, v)


def div(a, b):
    if a is None or b is None:
        return None
    if b == 0:
        return None
    if isinstance(a, int) and isinstance(b, int):
        q = abs(a) // abs(b)
        return -q if (a < 0) != (b < 0) else q
    return a / b


_ARITH = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b}
_CMP = {"=": lambda c: c == 0, "<>": lambda c: c != 0, "<": lambda c: c < 0, "<=": lambda c: c <= 0, ">": lambda c: c > 0,
        ">=": lambda c: c >= 0}


def like_regex(pattern: str):
    out = []
    for ch in pattern:
        out.append(".*" if ch == "%" else "." if ch == "_" else re.escape(ch))
    return re.compile("^" + "".join(out) + "$", re.IGNORECASE | re.DOTALL)


# ----------------------------------------------------------------------- compilation
def compile_expr(e, scope: list):
    """Compile to fn(row) -> value. scope: list of (alias, column) describing row positions (None for aggregated rows)."""
    index = {}
    for i, (a, c) in enumerate(scope or []):
        index[(a, c)] = i

    def build(n):
        if isinstance(n, A.Lit):
            v = n.value
            return lambda row: v
        if isinstance(n, A.Pos):
            i = n.index
            return lambda row: row[i]
        if isinstance(n, A.Col):
            key = (n.table, n.name)
            if key not in index:
                raise SQLError(f"column {n.table}.{n.name} is not available here")
            i = index[key]
            return lambda row: row[i]
        if isinstance(n, A.Un):
            f = build(n.e)
            if n.op == "-":
                return lambda row: (lambda v: None if v is None else -v)(f(row))
            return lambda row: (lambda v: None if v is None else int(not truthy(v)))(f(row))
        if isinstance(n, A.Bin):
            lf, rf, op = build(n.l), build(n.r), n.op
            if op == "AND":
                def and_(row):
                    a = lf(row)
                    if a is not None and a == 0:
                        return 0
                    b = rf(row)
                    if b is not None and b == 0:
                        return 0
                    return None if a is None or b is None else 1
                return and_
            if op == "OR":
                def or_(row):
                    a = lf(row)
                    if truthy(a):
                        return 1
                    b = rf(row)
                    if truthy(b):
                        return 1
                    return None if a is None or b is None else 0
                return or_
            if op == "/":
                return lambda row: div(lf(row), rf(row))
            if op in _ARITH:
                fn = _ARITH[op]
                return lambda row: (lambda a, b: None if a is None or b is None else fn(a, b))(lf(row), rf(row))
            test = _CMP[op]
            return lambda row: (lambda a, b: None if a is None or b is None else int(test(compare(a, b))))(lf(row), rf(row))
        if isinstance(n, A.IsNull):
            f, neg = build(n.e), n.neg
            return lambda row: int((f(row) is not None) if neg else (f(row) is None))
        if isinstance(n, A.Between):
            f, lo, hi, neg = build(n.e), build(n.lo), build(n.hi), n.neg

            def between(row):
                v, a, b = f(row), lo(row), hi(row)
                ge = None if v is None or a is None else int(compare(v, a) >= 0)
                le = None if v is None or b is None else int(compare(v, b) <= 0)
                if (ge is not None and ge == 0) or (le is not None and le == 0):
                    res = 0
                elif ge is None or le is None:
                    res = None
                else:
                    res = 1
                return res if (res is None or not neg) else 1 - res
            return between
        if isinstance(n, A.InList):
            f, items, neg = build(n.e), [build(x) for x in n.items], n.neg

            def in_list(row):
                v = f(row)
                if v is None:
                    return None
                saw_null = False
                for it in items:
                    x = it(row)
                    if x is None:
                        saw_null = True
                    elif compare(v, x) == 0:
                        return 0 if neg else 1
                if saw_null:
                    return None
                return 1 if neg else 0
            return in_list
        if isinstance(n, A.Like):
            f, pf, neg = build(n.e), build(n.pat), n.neg
            cache = {}

            def like(row):
                v, p = f(row), pf(row)
                if v is None or p is None:
                    return None
                rx = cache.get(p)
                if rx is None:
                    rx = cache[p] = like_regex(str(p))
                r = int(rx.match(str(v)) is not None)
                return 1 - r if neg else r
            return like
        if isinstance(n, A.Func):
            args = [build(a) for a in n.args]
            name = n.name
            if name == "ABS":
                return lambda row: (lambda v: None if v is None else abs(v))(args[0](row))
            if name == "LENGTH":
                return lambda row: (lambda v: None if v is None else len(str(v)))(args[0](row))
            if name == "UPPER":
                return lambda row: (lambda v: None if v is None else str(v).upper())(args[0](row))
            if name == "LOWER":
                return lambda row: (lambda v: None if v is None else str(v).lower())(args[0](row))
            if name == "COALESCE":
                def coalesce(row):
                    for a in args:
                        v = a(row)
                        if v is not None:
                            return v
                    return None
                return coalesce
            raise SQLError(f"unknown function {name}")
        raise SQLError(f"cannot compile {n!r}")

    return build(e)
