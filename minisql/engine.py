"""The Database: parses and executes statements."""
from __future__ import annotations
from dataclasses import dataclass, field

from . import ast as A
from .expr import and_all, compile_expr, conjuncts, qualify
from .parser import SQLError, parse
from .planner import Planner, Rel
from .storage import Table


@dataclass
class Result:
    columns: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    rowcount: int = 0
    plan: str = ""


class Database:
    def __init__(self, optimize: bool = True):
        self.tables: dict[str, Table] = {}
        self.optimize = optimize

    def table(self, name: str) -> Table:
        t = self.tables.get(name.lower())
        if t is None:
            raise SQLError(f"no such table: {name}")
        return t

    def execute(self, sql: str) -> Result:
        st = parse(sql)
        if isinstance(st, A.Select):
            op, names = Planner(self, self.optimize).plan_select(st)
            return Result(names, list(op.rows()))
        if isinstance(st, A.Explain):
            op, names = Planner(self, self.optimize).plan_select(st.select)
            return Result(["plan"], [(line,) for line in op.explain().split("\n")], plan=op.explain())
        if isinstance(st, A.CreateTable):
            if st.name.lower() in self.tables:
                raise SQLError(f"table {st.name} already exists")
            self.tables[st.name.lower()] = Table(st.name, st.columns)
            return Result()
        if isinstance(st, A.CreateIndex):
            self.table(st.table).create_index(st.name, st.column)
            return Result()
        if isinstance(st, A.Insert):
            t = self.table(st.table)
            pos = list(range(len(t.columns)))
            if st.columns is not None:
                pos = []
                for c in st.columns:
                    if c.lower() not in t.col_pos:
                        raise SQLError(f"no such column: {c}")
                    pos.append(t.col_pos[c.lower()])
            for row in st.rows:
                vals = [compile_expr(e, [])(()) for e in row]
                if len(vals) != len(pos):
                    raise SQLError("column count does not match value count")
                full = [None] * len(t.columns)
                for p, v in zip(pos, vals):
                    full[p] = v
                t.insert(full)
            return Result(rowcount=len(st.rows))
        if isinstance(st, (A.Update, A.Delete)):
            return self._modify(st)
        raise SQLError("unsupported statement")

    def explain(self, sql: str) -> str:
        return self.execute("EXPLAIN " + sql).plan

    def _modify(self, st) -> Result:
        t = self.table(st.table)
        alias = t.name.lower()
        colmap = {alias: set(t.colnames)}
        rel = Rel(alias, t, A.FromItem(t.name, alias))
        where = qualify(st.where, colmap) if st.where is not None else None
        op, rest = Planner(self, self.optimize)._access(rel, conjuncts(where))
        assert not rest
        targets = list(op.items())  # materialise first so updates cannot affect which rows match
        scope = [(alias, c) for c in t.colnames]
        if isinstance(st, A.Delete):
            for rid, _ in targets:
                t.delete(rid)
            return Result(rowcount=len(targets))
        sets = []
        for c, e in st.sets:
            if c.lower() not in t.col_pos:
                raise SQLError(f"no such column: {c}")
            sets.append((t.col_pos[c.lower()], compile_expr(qualify(e, colmap), scope)))
        for rid, row in targets:
            new = list(row)
            for p, fn in sets:
                new[p] = fn(row)
            t.update(rid, new)
        return Result(rowcount=len(targets))
