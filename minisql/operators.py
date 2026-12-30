"""Physical operators (Volcano-style iterators over tuples) with EXPLAIN support."""
from __future__ import annotations

from .expr import compare, sort_key, truthy


class Op:
    scope: list
    est_rows: float = 0.0
    cost: float = 0.0

    def rows(self):
        raise NotImplementedError

    def label(self) -> str:
        return self.__class__.__name__

    def kids(self) -> list:
        return []

    def explain(self, depth: int = 0) -> str:
        line = "  " * depth + f"{self.label()}  (est rows={self.est_rows:.0f})"
        return "\n".join([line] + [k.explain(depth + 1) for k in self.kids()])


class SeqScan(Op):
    def __init__(self, table, alias, pred=None, pred_text=""):
        self.table, self.alias, self.pred, self.pred_text = table, alias, pred, pred_text
        self.scope = [(alias, c) for c in table.colnames]

    def items(self):
        pred = self.pred
        for rid, r in list(self.table.rows.items()):
            if pred is None or truthy(pred(r)):
                yield rid, r

    def rows(self):
        for _, r in self.items():
            yield r

    def label(self):
        return f"SeqScan {self.table.name} AS {self.alias}" + (f" filter [{self.pred_text}]" if self.pred else "")


class IndexScan(Op):
    def __init__(self, table, alias, col, eq=None, lo=None, lo_incl=True, hi=None, hi_incl=True, pred=None, pred_text=""):
        self.table, self.alias, self.col = table, alias, col
        self.eq, self.lo, self.lo_incl, self.hi, self.hi_incl = eq, lo, lo_incl, hi, hi_incl
        self.pred, self.pred_text = pred, pred_text
        self.scope = [(alias, c) for c in table.colnames]

    def _rowids(self):
        tree = self.table.indexes[self.col][1]
        if self.eq is not None:
            seen = set()
            for v in self.eq:
                for rid in tree.get(v):
                    if rid not in seen:
                        seen.add(rid)
                        yield rid
        else:
            for _, rids in tree.range(self.lo, self.hi, self.lo_incl, self.hi_incl):
                yield from rids

    def items(self):
        pred, rows = self.pred, self.table.rows
        for rid in list(self._rowids()):
            r = rows[rid]
            if pred is None or truthy(pred(r)):
                yield rid, r

    def rows(self):
        for _, r in self.items():
            yield r

    def label(self):
        if self.eq is not None:
            cond = f"{self.col} IN {self.eq}" if len(self.eq) > 1 else f"{self.col} = {self.eq[0]!r}"
        else:
            cond = (f"{self.lo!r} {'<=' if self.lo_incl else '<'} " if self.lo is not None else "") + self.col + \
                   (f" {'<=' if self.hi_incl else '<'} {self.hi!r}" if self.hi is not None else "")
        return f"IndexScan {self.table.name} AS {self.alias} using ({cond})" + (f" filter [{self.pred_text}]" if self.pred else "")


class Filter(Op):
    def __init__(self, child, pred, text=""):
        self.child, self.pred, self.text, self.scope = child, pred, text, child.scope

    def rows(self):
        for r in self.child.rows():
            if truthy(self.pred(r)):
                yield r

    def label(self):
        return f"Filter [{self.text}]"

    def kids(self):
        return [self.child]


class NLJoin(Op):
    def __init__(self, left, right, cond=None, kind="inner", text=""):
        self.left, self.right, self.cond, self.kind, self.text = left, right, cond, kind, text
        self.scope = left.scope + right.scope

    def rows(self):
        right_rows = list(self.right.rows())
        pad = (None,) * len(self.right.scope)
        for l in self.left.rows():
            matched = False
            for r in right_rows:
                row = l + r
                if self.cond is None or truthy(self.cond(row)):
                    matched = True
                    yield row
            if self.kind == "left" and not matched:
                yield l + pad

    def label(self):
        return f"NestedLoopJoin {self.kind}" + (f" on [{self.text}]" if self.cond else "")

    def kids(self):
        return [self.left, self.right]


class HashJoin(Op):
    """Equi-join. The smaller estimated side is hashed (left outer joins always hash the right side)."""

    def __init__(self, left, right, lkeys, rkeys, extra=None, kind="inner", text=""):
        self.left, self.right, self.lkeys, self.rkeys, self.extra, self.kind, self.text = left, right, lkeys, rkeys, extra, kind, text
        self.scope = left.scope + right.scope
        self.build_left = kind == "inner" and left.est_rows < right.est_rows

    @staticmethod
    def _key(fns, row):
        k = tuple(f(row) for f in fns)
        return None if any(v is None for v in k) else k  # NULL never equals anything

    def rows(self):
        extra = self.extra
        if self.build_left:
            table: dict = {}
            for l in self.left.rows():
                k = self._key(self.lkeys, l)
                if k is not None:
                    table.setdefault(k, []).append(l)
            for r in self.right.rows():
                k = self._key(self.rkeys, r)
                for l in table.get(k, ()) if k is not None else ():
                    row = l + r
                    if extra is None or truthy(extra(row)):
                        yield row
            return
        table = {}
        for r in self.right.rows():
            k = self._key(self.rkeys, r)
            if k is not None:
                table.setdefault(k, []).append(r)
        pad = (None,) * len(self.right.scope)
        for l in self.left.rows():
            k = self._key(self.lkeys, l)
            matched = False
            for r in table.get(k, ()) if k is not None else ():
                row = l + r
                if extra is None or truthy(extra(row)):
                    matched = True
                    yield row
            if self.kind == "left" and not matched:
                yield l + pad

    def label(self):
        side = "build=left" if self.build_left else "build=right"
        return f"HashJoin {self.kind} on [{self.text}] ({side})"

    def kids(self):
        return [self.left, self.right]


class IndexNLJoin(Op):
    """For each outer row, probe a B+tree index on the inner table's join column."""

    def __init__(self, left, table, alias, col, lkey, inner_pred=None, extra=None, text="", inner_text=""):
        self.left, self.table, self.alias, self.col, self.lkey = left, table, alias, col, lkey
        self.inner_pred, self.extra, self.text, self.inner_text = inner_pred, extra, text, inner_text
        self.inner_scope = [(alias, c) for c in table.colnames]
        self.scope = left.scope + self.inner_scope

    def rows(self):
        tree = self.table.indexes[self.col][1]
        rows, ip, extra = self.table.rows, self.inner_pred, self.extra
        for l in self.left.rows():
            k = self.lkey(l)
            if k is None:
                continue
            for rid in tree.get(k):
                r = rows[rid]
                if ip is not None and not truthy(ip(r)):
                    continue
                row = l + r
                if extra is None or truthy(extra(row)):
                    yield row

    def label(self):
        return f"IndexNestedLoopJoin inner on [{self.text}] probing {self.table.name}.{self.col}" + \
               (f" filter [{self.inner_text}]" if self.inner_pred else "")

    def kids(self):
        return [self.left]


class Project(Op):
    def __init__(self, child, fns, names):
        self.child, self.fns, self.names = child, fns, names
        self.scope = [(None, n) for n in names]

    def rows(self):
        fns = self.fns
        for r in self.child.rows():
            yield tuple(f(r) for f in fns)

    def label(self):
        return "Project [" + ", ".join(self.names) + "]"

    def kids(self):
        return [self.child]


class Distinct(Op):
    def __init__(self, child):
        self.child, self.scope = child, child.scope

    def rows(self):
        seen = set()
        for r in self.child.rows():
            if r not in seen:
                seen.add(r)
                yield r

    def kids(self):
        return [self.child]


class Sort(Op):
    def __init__(self, child, keys):
        self.child, self.keys, self.scope = child, keys, child.scope  # keys: [(fn, ascending)]

    def rows(self):
        data = list(self.child.rows())
        for fn, asc in reversed(self.keys):  # stable multi-key sort
            data.sort(key=lambda r, fn=fn: sort_key(fn(r)), reverse=not asc)
        yield from data

    def label(self):
        return "Sort [" + ", ".join("asc" if a else "desc" for _, a in self.keys) + "]"

    def kids(self):
        return [self.child]


class Limit(Op):
    def __init__(self, child, limit, offset):
        self.child, self.limit, self.offset, self.scope = child, limit, offset, child.scope

    def rows(self):
        n = 0
        for i, r in enumerate(self.child.rows()):
            if i < self.offset:
                continue
            if self.limit is not None and n >= self.limit:
                return
            n += 1
            yield r

    def label(self):
        return f"Limit {self.limit} offset {self.offset}"

    def kids(self):
        return [self.child]


class Acc:
    """Aggregate accumulator with SQLite semantics (NULLs ignored; SUM/AVG/MIN/MAX of nothing is NULL)."""

    def __init__(self, func, distinct):
        self.func, self.distinct = func, distinct
        self.n, self.total, self.best, self.seen = 0, None, None, set()

    def add(self, v, star=False):
        if self.func == "COUNT" and star:
            self.n += 1
            return
        if v is None:
            return
        if self.distinct:
            if v in self.seen:
                return
            self.seen.add(v)
        self.n += 1
        if self.func in ("SUM", "AVG"):
            self.total = v if self.total is None else self.total + v
        elif self.func in ("MIN", "MAX"):
            if self.best is None or (compare(v, self.best) < 0 if self.func == "MIN" else compare(v, self.best) > 0):
                self.best = v

    def result(self):
        if self.func == "COUNT":
            return self.n
        if self.func == "SUM":
            return self.total
        if self.func == "AVG":
            return None if self.n == 0 else self.total / self.n
        return self.best


class HashAggregate(Op):
    def __init__(self, child, group_fns, specs):
        self.child, self.group_fns, self.specs = child, group_fns, specs  # specs: [(func, arg_fn|None, distinct)]
        self.scope = None

    def rows(self):
        groups: dict = {}
        for r in self.child.rows():
            key = tuple(f(r) for f in self.group_fns)
            accs = groups.get(key)
            if accs is None:
                accs = groups[key] = [Acc(f, d) for f, _, d in self.specs]
            for acc, (_, fn, _) in zip(accs, self.specs):
                acc.add(None if fn is None else fn(r), star=fn is None)
        if not groups and not self.group_fns:  # an aggregate query without GROUP BY always returns one row
            groups[()] = [Acc(f, d) for f, _, d in self.specs]
        for key, accs in groups.items():
            yield key + tuple(a.result() for a in accs)

    def label(self):
        return f"HashAggregate (groups={len(self.group_fns)}, aggregates={len(self.specs)})"

    def kids(self):
        return [self.child]
