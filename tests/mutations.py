"""Deliberately broken engine variants. The differential tester must flag each one (it has teeth)."""
import contextlib

from minisql import expr, operators, planner, storage


@contextlib.contextmanager
def patched(obj, name, new):
    old = obj.__dict__[name] if isinstance(obj, type) else getattr(obj, name)  # keep staticmethod wrappers intact
    setattr(obj, name, new)
    try:
        yield
    finally:
        setattr(obj, name, old)


def nulls_sort_last():
    return patched(operators, "sort_key", lambda v: (3,) if v is None else expr.sort_key(v))


def like_case_sensitive():
    import re
    return patched(expr, "like_regex", lambda pat: re.compile("^" + "".join(
        ".*" if c == "%" else "." if c == "_" else re.escape(c) for c in pat) + "$", re.DOTALL))


def floor_division():
    return patched(expr, "div", lambda a, b: None if a is None or b is None or b == 0 else (a // b if isinstance(a, int) and isinstance(b, int) else a / b))


def hash_join_matches_nulls():
    return patched(operators.HashJoin, "_key", staticmethod(lambda fns, row: tuple(f(row) for f in fns)))


def count_counts_nulls():
    orig = operators.Acc.add

    def add(self, v, star=False):
        if self.func == "COUNT" and not star and v is None:
            self.n += 1
            return
        orig(self, v, star)
    return patched(operators.Acc, "add", add)


def left_join_drops_unmatched():
    orig = operators.HashJoin.rows

    def rows(self):
        self.kind = "inner"
        return orig(self)
    return patched(operators.HashJoin, "rows", rows)


def index_range_ignores_exclusive_bounds():
    orig = operators.IndexScan.__init__

    def init(self, table, alias, col, eq=None, lo=None, lo_incl=True, hi=None, hi_incl=True, pred=None, pred_text=""):
        orig(self, table, alias, col, eq, lo, True, hi, True, pred, pred_text)
    return patched(operators.IndexScan, "__init__", init)


def not_between_wrong():
    import contextlib
    from minisql import ast as A, engine
    orig = expr.compile_expr

    def compile_expr(e, scope):
        e = expr.map_expr(e, lambda n: A.Between(n.e, n.lo, n.hi, False) if isinstance(n, A.Between) else n)  # drops NOT everywhere
        return orig(e, scope)

    @contextlib.contextmanager
    def both():
        with patched(planner, "compile_expr", compile_expr), patched(engine, "compile_expr", compile_expr):
            yield
    return both()


ALL = {
    "NULLs sort last instead of first": nulls_sort_last,
    "LIKE is case sensitive": like_case_sensitive,
    "integer division floors instead of truncating": floor_division,
    "hash join matches NULL keys": hash_join_matches_nulls,
    "COUNT(col) counts NULLs": count_counts_nulls,
    "LEFT JOIN drops unmatched rows": left_join_drops_unmatched,
    "index range ignores exclusive bounds": index_range_ignores_exclusive_bounds,
    "NOT BETWEEN loses its NOT": not_between_wrong,
}
