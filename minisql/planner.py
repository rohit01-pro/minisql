"""Query planning: name binding, predicate pushdown, index selection and cost-based join ordering."""
from __future__ import annotations
from dataclasses import dataclass

from . import ast as A
from . import operators as O
from .expr import (aliases_of, and_all, children, compare, compile_expr, conjuncts, contains_agg, is_agg, map_expr, qualify,
                   walk)
from .parser import SQLError

INDEX_PROBE_COST = 4.0  # relative cost of fetching one row through an index versus scanning it sequentially


@dataclass
class Rel:
    alias: str
    table: object
    item: A.FromItem
    on: object = None


# ----------------------------------------------------------------------- small utilities
def fmt(e) -> str:
    if isinstance(e, A.Lit):
        return repr(e.value)
    if isinstance(e, A.Col):
        return f"{e.table}.{e.name}"
    if isinstance(e, A.Pos):
        return f"#{e.index}"
    if isinstance(e, A.Un):
        return f"({e.op} {fmt(e.e)})"
    if isinstance(e, A.Bin):
        return f"({fmt(e.l)} {e.op} {fmt(e.r)})"
    if isinstance(e, A.IsNull):
        return f"({fmt(e.e)} IS {'NOT ' if e.neg else ''}NULL)"
    if isinstance(e, A.Between):
        return f"({fmt(e.e)} {'NOT ' if e.neg else ''}BETWEEN {fmt(e.lo)} AND {fmt(e.hi)})"
    if isinstance(e, A.InList):
        return f"({fmt(e.e)} {'NOT ' if e.neg else ''}IN ({', '.join(fmt(i) for i in e.items)}))"
    if isinstance(e, A.Like):
        return f"({fmt(e.e)} {'NOT ' if e.neg else ''}LIKE {fmt(e.pat)})"
    if isinstance(e, A.Func):
        return f"{e.name}({', '.join(fmt(a) if not isinstance(a, A.Star) else '*' for a in e.args)})"
    return str(e)


def map_children(e, f):
    if isinstance(e, A.Un):
        return A.Un(e.op, f(e.e))
    if isinstance(e, A.Bin):
        return A.Bin(e.op, f(e.l), f(e.r))
    if isinstance(e, A.IsNull):
        return A.IsNull(f(e.e), e.neg)
    if isinstance(e, A.Between):
        return A.Between(f(e.e), f(e.lo), f(e.hi), e.neg)
    if isinstance(e, A.InList):
        return A.InList(f(e.e), tuple(f(x) for x in e.items), e.neg)
    if isinstance(e, A.Like):
        return A.Like(f(e.e), f(e.pat), e.neg)
    if isinstance(e, A.Func):
        return A.Func(e.name, tuple(f(x) for x in e.args), e.distinct)
    return e


def default_name(e, i) -> str:
    return e.name if isinstance(e, A.Col) else f"col{i}"


_FLIP = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "="}


class Planner:
    def __init__(self, db, optimize: bool = True):
        self.db, self.optimize = db, optimize

    # =============================================================== SELECT
    def plan_select(self, sel: A.Select):
        rels, colmap = [], {}
        for fi in sel.from_:
            table = self.db.table(fi.table)
            alias = fi.alias.lower()
            if alias in colmap:
                raise SQLError(f"duplicate table alias {alias}")
            rels.append(Rel(alias, table, fi))
            colmap[alias] = set(table.colnames)
        for r in rels:
            r.on = qualify(r.item.on, colmap) if r.item.on is not None else None

        items = []
        for e, alias in sel.items:
            if isinstance(e, A.Star):
                matched = False
                for r in rels:
                    if e.table is None or e.table.lower() == r.alias:
                        matched = True
                        items.extend((A.Col(r.alias, c), c) for c in r.table.colnames)
                if not matched:
                    raise SQLError(f"no such table: {e.table}")
            else:
                items.append((e, alias))
        items = [(qualify(e, colmap), alias or default_name(e, i)) for i, (e, alias) in enumerate(items)]
        names = [n for _, n in items]
        alias_map = {n.lower(): e for e, n in items}

        where = qualify(sel.where, colmap) if sel.where is not None else None
        group = [qualify(g, colmap) for g in (sel.group_by or [])]
        having = qualify(sel.having, colmap) if sel.having is not None else None
        order = []
        for e, asc in (sel.order_by or []):
            if isinstance(e, A.Lit) and isinstance(e.value, int) and 1 <= e.value <= len(items):
                order.append((items[e.value - 1][0], asc))
            elif isinstance(e, A.Col) and e.table is None and e.name.lower() in alias_map:
                order.append((alias_map[e.name.lower()], asc))
            else:
                order.append((qualify(e, colmap), asc))
        if where is not None and contains_agg(where):
            raise SQLError("aggregate functions are not allowed in WHERE")

        op, leftover = self.plan_from(rels, conjuncts(where))
        if leftover:
            op = O.Filter(op, compile_expr(and_all(leftover), op.scope), fmt(and_all(leftover)))
            op.est_rows = op.child.est_rows * 0.33

        select_exprs = [e for e, _ in items]
        is_agg_query = bool(group) or any(contains_agg(e) for e in select_exprs) or having is not None and contains_agg(having) \
            or any(contains_agg(e) for e, _ in order)
        if is_agg_query:
            agg_nodes = []
            for e in select_exprs + ([having] if having is not None else []) + [e for e, _ in order]:
                for n in walk(e):
                    if is_agg(n) and n not in agg_nodes:
                        agg_nodes.append(n)
            specs = []
            for n in agg_nodes:
                if len(n.args) != 1:
                    raise SQLError(f"{n.name} takes one argument")
                star = isinstance(n.args[0], A.Star)
                if star and n.name != "COUNT":
                    raise SQLError("only COUNT accepts *")
                if not star and contains_agg(n.args[0]):
                    raise SQLError("nested aggregates are not allowed")
                specs.append((n.name, None if star else compile_expr(n.args[0], op.scope), n.distinct))
            gfns = [compile_expr(g, op.scope) for g in group]

            def rewrite(e):
                for i, g in enumerate(group):
                    if e == g:
                        return A.Pos(i)
                if is_agg(e):
                    return A.Pos(len(group) + agg_nodes.index(e))
                if isinstance(e, A.Col):
                    raise SQLError(f"column {e.table}.{e.name} must appear in GROUP BY or inside an aggregate")
                return map_children(e, rewrite)

            agg = O.HashAggregate(op, gfns, specs)
            agg.est_rows = max(1.0, op.est_rows * 0.1) if group else 1.0
            op, scope = agg, None
            if having is not None:
                op = O.Filter(op, compile_expr(rewrite(having), None), fmt(having))
                op.scope, op.est_rows = None, agg.est_rows * 0.5
            select_exprs = [rewrite(e) for e in select_exprs]
            order = [(rewrite(e), a) for e, a in order]
        else:
            scope = op.scope
            if having is not None:
                raise SQLError("HAVING requires GROUP BY or an aggregate")
        if order:
            srt = O.Sort(op, [(compile_expr(e, scope), asc) for e, asc in order])
            srt.scope, srt.est_rows = scope, op.est_rows
            op = srt
        proj = O.Project(op, [compile_expr(e, scope) for e in select_exprs], names)
        proj.est_rows = op.est_rows
        op = proj
        if sel.distinct:
            d = O.Distinct(op)
            d.est_rows = op.est_rows * 0.5
            op = d
        if sel.limit is not None or sel.offset:
            lim = O.Limit(op, sel.limit, sel.offset)
            lim.est_rows = min(op.est_rows, sel.limit if sel.limit is not None else op.est_rows)
            op = lim
        return op, names

    # =============================================================== FROM / joins
    def plan_from(self, rels, where_conjs):
        """Returns (operator, conjuncts still to be applied above it)."""
        has_left = any(r.item.kind == "left" for r in rels)
        if self.optimize and not has_left and len(rels) <= 8:
            return self._plan_dp(rels, where_conjs)
        return self._plan_in_order(rels, where_conjs)

    def _plan_in_order(self, rels, where_conjs):
        if self.optimize and len(rels) == 1:
            return self._access(rels[0], where_conjs)
        op = self._seq(rels[0])
        for r in rels[1:]:
            right = self._seq(r)
            conj = conjuncts(r.on)
            left_aliases = {a for a, _ in op.scope}
            keys, extra = (self._split_equi(conj, left_aliases, {r.alias}) if self.optimize else ([], conj))
            if keys:
                lk = [compile_expr(a, op.scope) for a, _ in keys]
                rk = [compile_expr(b, right.scope) for _, b in keys]
                combined = op.scope + right.scope
                ex = compile_expr(and_all(extra), combined) if extra else None
                j = O.HashJoin(op, right, lk, rk, ex, r.item.kind if r.item.kind == "left" else "inner",
                               " AND ".join(f"{fmt(a)} = {fmt(b)}" for a, b in keys))
            else:
                cond = and_all(conj)
                j = O.NLJoin(op, right, compile_expr(cond, op.scope + right.scope) if cond is not None else None,
                             "left" if r.item.kind == "left" else "inner", fmt(cond) if cond is not None else "")
            j.est_rows = max(1.0, op.est_rows * right.est_rows * (0.1 if conj else 1.0))
            op = j
        return op, where_conjs

    def _seq(self, rel):
        op = O.SeqScan(rel.table, rel.alias)
        op.est_rows = float(len(rel.table.rows))
        return op

    @staticmethod
    def _split_equi(conj, left_aliases, right_aliases):
        keys, extra = [], []
        for p in conj:
            if isinstance(p, A.Bin) and p.op == "=":
                la, ra = aliases_of(p.l), aliases_of(p.r)
                if la and ra and la <= left_aliases and ra <= right_aliases:
                    keys.append((p.l, p.r))
                    continue
                if la and ra and ra <= left_aliases and la <= right_aliases:
                    keys.append((p.r, p.l))
                    continue
            extra.append(p)
        return keys, extra

    # ---------------------------------------------------------------- statistics helpers
    def _col_stats(self, rel, col):
        return rel.table.stats()[col]

    def _selectivity(self, rel, p) -> float:
        n = max(1, len(rel.table.rows))
        if isinstance(p, A.Bin) and p.op == "=":
            for a, b in ((p.l, p.r), (p.r, p.l)):
                if isinstance(a, A.Col) and a.table == rel.alias and isinstance(b, A.Lit):
                    return 1.0 / self._col_stats(rel, a.name)["ndv"]
            return 0.1
        if isinstance(p, A.Bin) and p.op in ("<", "<=", ">", ">="):
            return 0.33
        if isinstance(p, A.IsNull) and isinstance(p.e, A.Col):
            nf = self._col_stats(rel, p.e.name)["null_frac"]
            return (1 - nf) if p.neg else nf
        if isinstance(p, A.InList) and isinstance(p.e, A.Col) and not p.neg:
            return min(1.0, len(p.items) / self._col_stats(rel, p.e.name)["ndv"])
        if isinstance(p, (A.Between, A.Like)):
            return 0.25
        return 0.33 if n else 1.0

    # ---------------------------------------------------------------- access path selection
    def _index_candidates(self, rel, preds):
        """Find usable index conditions among single-table conjuncts. Returns {column: info}."""
        out: dict = {}
        types = dict(rel.table.columns)

        def usable(col, lits):
            typ = types[col]
            ok_num = typ in ("INTEGER", "REAL") and all(isinstance(v, (int, float)) for v in lits)
            ok_txt = typ == "TEXT" and all(isinstance(v, str) for v in lits)
            return col in rel.table.indexes and (ok_num or ok_txt)

        for p in preds:
            if isinstance(p, A.Bin) and p.op in _FLIP:
                for a, b, op in ((p.l, p.r, p.op), (p.r, p.l, _FLIP[p.op])):
                    if isinstance(a, A.Col) and a.table == rel.alias and isinstance(b, A.Lit) and b.value is not None \
                            and usable(a.name, [b.value]):
                        c = out.setdefault(a.name, {"eq": None, "lo": None, "hi": None, "used": []})
                        if op == "=":
                            if c["eq"] is None:
                                c["eq"], c["eq_pred"] = [b.value], p
                                c["used"].append(p)
                        elif op in (">", ">="):
                            lo = (b.value, op == ">=")
                            if c["lo"] is None or compare(lo[0], c["lo"][0]) > 0 or (lo[0] == c["lo"][0] and not lo[1]):
                                if c["lo"] is not None:
                                    c["used"].remove(c["lo_pred"])
                                c["lo"], c["lo_pred"] = lo, p
                                c["used"].append(p)
                        else:
                            hi = (b.value, op == "<=")
                            if c["hi"] is None or compare(hi[0], c["hi"][0]) < 0 or (hi[0] == c["hi"][0] and not hi[1]):
                                if c["hi"] is not None:
                                    c["used"].remove(c["hi_pred"])
                                c["hi"], c["hi_pred"] = hi, p
                                c["used"].append(p)
                        break
            elif isinstance(p, A.Between) and not p.neg and isinstance(p.e, A.Col) and p.e.table == rel.alias \
                    and isinstance(p.lo, A.Lit) and isinstance(p.hi, A.Lit) and p.lo.value is not None and p.hi.value is not None \
                    and usable(p.e.name, [p.lo.value, p.hi.value]):
                c = out.setdefault(p.e.name, {"eq": None, "lo": None, "hi": None, "used": []})
                if c["lo"] is None and c["hi"] is None:
                    c["lo"], c["hi"], c["lo_pred"], c["hi_pred"] = (p.lo.value, True), (p.hi.value, True), p, p
                    c["used"].append(p)
            elif isinstance(p, A.InList) and not p.neg and isinstance(p.e, A.Col) and p.e.table == rel.alias \
                    and all(isinstance(i, A.Lit) and i.value is not None for i in p.items) \
                    and usable(p.e.name, [i.value for i in p.items]):
                c = out.setdefault(p.e.name, {"eq": None, "lo": None, "hi": None, "used": []})
                if c["eq"] is None:
                    c["eq"], c["eq_pred"] = sorted({i.value for i in p.items}), p
                    c["used"].append(p)
        return out

    def _range_fraction(self, rel, col, lo, hi) -> float:
        st = self._col_stats(rel, col)
        if st["min"] is None or st["max"] is None or st["max"] == st["min"]:
            return 0.15 if lo is not None and hi is not None else 0.33
        a = st["min"] if lo is None else max(st["min"], lo[0])
        b = st["max"] if hi is None else min(st["max"], hi[0])
        return max(0.0, min(1.0, (b - a) / (st["max"] - st["min"])))

    def _access(self, rel, preds):
        """Choose a sequential or index scan for one table. Returns (operator, conjuncts not applied by it)."""
        n = float(len(rel.table.rows))
        best = None
        if self.optimize:
            for col, c in self._index_candidates(rel, preds).items():
                st = self._col_stats(rel, col)
                if c["eq"] is not None:
                    est, kind = len(c["eq"]) * n / st["ndv"], "eq"
                    used = [c["eq_pred"]]  # only the equality/IN condition is enforced by the index; others stay as filters
                elif c["lo"] is not None or c["hi"] is not None:
                    est, kind = max(1.0, self._range_fraction(rel, col, c["lo"], c["hi"]) * n), "range"
                    used = list({id(p): p for p in c["used"]}.values())
                else:
                    continue
                if best is None or est < best[0]:
                    best = (est, col, c, kind, used)
        if best is not None and best[0] * INDEX_PROBE_COST + 8 < n:
            est, col, c, kind, used = best
            rest = [p for p in preds if all(p is not u for u in used)]
            sel = 1.0
            for p in rest:
                sel *= self._selectivity(rel, p)
            scope = [(rel.alias, cn) for cn in rel.table.colnames]
            pred = compile_expr(and_all(rest), scope) if rest else None
            text = fmt(and_all(rest)) if rest else ""
            if kind == "eq":
                op = O.IndexScan(rel.table, rel.alias, col, eq=c["eq"], pred=pred, pred_text=text)
            else:
                lo, hi = c["lo"], c["hi"]
                op = O.IndexScan(rel.table, rel.alias, col, lo=lo[0] if lo else None, lo_incl=lo[1] if lo else True,
                                 hi=hi[0] if hi else None, hi_incl=hi[1] if hi else True, pred=pred, pred_text=text)
            op.est_rows = max(1.0, est * sel)
            op.cost = est * INDEX_PROBE_COST
            return op, []
        scope = [(rel.alias, cn) for cn in rel.table.colnames]
        sel = 1.0
        for p in preds:
            sel *= self._selectivity(rel, p)
        op = O.SeqScan(rel.table, rel.alias, compile_expr(and_all(preds), scope) if preds else None, fmt(and_all(preds)) if preds else "")
        op.est_rows = max(1.0, n * sel) if n else 0.0
        op.cost = n
        return op, []

    # ---------------------------------------------------------------- cost-based join ordering (inner joins only)
    def _plan_dp(self, rels, where_conjs):
        conjs = list(where_conjs)
        for r in rels:
            conjs += conjuncts(r.on)
        index_of = {r.alias: i for i, r in enumerate(rels)}
        n = len(rels)
        single = [[] for _ in rels]
        multi, consts = [], []
        for p in conjs:
            al = aliases_of(p)
            if not al:
                consts.append(p)
            elif len(al) == 1:
                single[index_of[next(iter(al))]].append(p)
            else:
                multi.append((p, frozenset(index_of[a] for a in al)))
        if n == 1:
            op, rest = self._access(rels[0], single[0])
            return op, consts + rest
        scans = [self._access(rels[i], single[i])[0] for i in range(n)]
        rows = [max(1.0, s.est_rows) for s in scans]

        def ndv(expr):
            if isinstance(expr, A.Col):
                return rels[index_of[expr.table]].table.stats()[expr.name]["ndv"]
            return 10

        best = {1 << i: (scans[i].est_rows, rows[i], ("scan", i)) for i in range(n)}
        for mask in range(1, 1 << n):
            if mask & (mask - 1) == 0:
                continue
            for r in range(n):
                if not mask >> r & 1:
                    continue
                left = mask ^ (1 << r)
                if left not in best:
                    continue
                cl, rl, _ = best[left]
                left_set = frozenset(i for i in range(n) if left >> i & 1)
                mask_set = left_set | {r}
                conns = [p for p, s in multi if s <= mask_set and r in s and not s <= left_set]
                keys, extra = self._split_equi(conns, {rels[i].alias for i in left_set}, {rels[r].alias})
                sel = 1.0
                for a, b in keys:
                    sel *= 1.0 / max(ndv(a), ndv(b))
                sel *= 0.33 ** len(extra)
                out = max(1.0, rl * rows[r] * sel)
                options = [(cl + rl * rows[r] + out, "nl")]
                if keys:
                    options.append((cl + rl + rows[r] + out, "hash"))
                    for a, b in keys:  # index nested loop: probe the inner table's index per outer row
                        if isinstance(b, A.Col) and b.name in rels[r].table.indexes:
                            per = INDEX_PROBE_COST * max(1.0, len(rels[r].table.rows) / ndv(b))
                            options.append((cl + rl * (1.0 + per) + out, "inl"))
                total, method = min(options, key=lambda t: t[0])
                if mask not in best or total < best[mask][0]:
                    best[mask] = (total, out, ("join", left, r, method))
        full = (1 << n) - 1

        def build(mask):
            _, est, plan = best[mask]
            if plan[0] == "scan":
                return scans[plan[1]]
            _, left, r, method = plan
            lop = build(left)
            left_set = {i for i in range(n) if left >> i & 1}
            mask_set = left_set | {r}
            conns = [p for p, s in multi if s <= frozenset(mask_set) and r in s and not s <= frozenset(left_set)]
            keys, extra = self._split_equi(conns, {rels[i].alias for i in left_set}, {rels[r].alias})
            rscan = scans[r]
            combined = lop.scope + rscan.scope
            if method == "hash":
                j = O.HashJoin(lop, rscan, [compile_expr(a, lop.scope) for a, _ in keys], [compile_expr(b, rscan.scope) for _, b in keys],
                               compile_expr(and_all(extra), combined) if extra else None, "inner",
                               " AND ".join(f"{fmt(a)} = {fmt(b)}" for a, b in keys))
            elif method == "inl":
                pick = next((a, b) for a, b in keys if isinstance(b, A.Col) and b.name in rels[r].table.indexes)
                others = [p for p in conns if not (isinstance(p, A.Bin) and p.op == "=" and {p.l, p.r} == {pick[0], pick[1]})]
                scope_r = [(rels[r].alias, c) for c in rels[r].table.colnames]
                ip = and_all(single[r])
                j = O.IndexNLJoin(lop, rels[r].table, rels[r].alias, pick[1].name, compile_expr(pick[0], lop.scope),
                                  compile_expr(ip, scope_r) if ip is not None else None,
                                  compile_expr(and_all(others), combined) if others else None,
                                  f"{fmt(pick[0])} = {fmt(pick[1])}", fmt(ip) if ip is not None else "")
            else:
                cond = and_all(conns)
                j = O.NLJoin(lop, rscan, compile_expr(cond, combined) if cond is not None else None, "inner",
                             fmt(cond) if cond is not None else "cross product")
            j.est_rows = est
            return j

        return build(full), consts
