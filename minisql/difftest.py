"""Differential testing against SQLite: random schemas, data, DML and queries; results must match exactly.

Every query is also executed with the optimizer disabled (full scans, nested loops, written join order), so a mismatch
between optimized and naive plans exposes an optimizer bug even where SQLite happens to agree.
"""
from __future__ import annotations
import random
import sqlite3
import sys
from collections import Counter

from . import Database, SQLError

TEXTS = ["x", "y", "z", "xy", "yz", "ab", "A", "", "xx"]


class Gen:
    def __init__(self, seed: int):
        self.r = random.Random(seed)
        self.big = self.r.random() < 0.3  # some databases are large enough for the optimizer to prefer index scans
        self.id_max = 40

    # ------------------------------------------------------------------ schema and data
    def schema(self):
        r = self.r
        tables = []
        for i in range(2 if self.big else r.randint(2, 3)):
            n = r.randint(150, 260) if self.big else r.randint(15, 80)
            self.id_max = n if self.big else 40
            rows = []
            for k in range(n):
                rows.append((r.randint(1, self.id_max) if r.random() > 0.05 else None, r.randint(0, 9) if r.random() > 0.15 else None,
                             r.choice(TEXTS) if r.random() > 0.15 else None,
                             r.randint(0, 20) / 2 if r.random() > 0.15 else None, r.randint(0, 4) if r.random() > 0.1 else None))
            idx = [c for c in ("id", "a", "b", "g") if r.random() < 0.5]
            tables.append({"name": f"t{i}", "rows": rows, "indexes": idx})
        return tables

    # ------------------------------------------------------------------ expressions
    def int_col(self, al):
        return f"{al}.{self.r.choice(['id', 'a', 'g'])}"

    def int_expr(self, als, depth=0):
        r = self.r
        x = r.random()
        if depth >= 2 or x < 0.5:
            return self.int_col(r.choice(als)) if r.random() < 0.8 else str(r.randint(-3, 12))
        if x < 0.7:
            return f"({self.int_expr(als, depth + 1)} {r.choice(['+', '-', '*'])} {self.int_expr(als, depth + 1)})"
        if x < 0.82:
            return f"({self.int_expr(als, depth + 1)} / {r.choice([2, 3, 0, 1, -2])})"
        if x < 0.9:
            return f"abs({self.int_expr(als, depth + 1)})"
        if x < 0.95:
            return f"coalesce({self.int_expr(als, depth + 1)}, {r.randint(0, 5)})"
        return f"length({r.choice(als)}.b)"

    def text_col(self, als):
        return f"{self.r.choice(als)}.b"

    def atom(self, als):
        r = self.r
        x = r.random()
        al = r.choice(als)
        if x < (0.35 if self.big else 0.10):  # selective predicates on id: eligible for index equality and range scans
            lo = r.randint(0, self.id_max)
            return r.choice([f"{al}.id = {lo}", f"{al}.id > {lo}", f"{al}.id < {lo}", f"{al}.id >= {lo}", f"{al}.id <= {lo}",
                             f"{al}.id BETWEEN {lo} AND {lo + r.randint(0, 6)}", f"{al}.id IN ({lo}, {lo + 1}, {lo + 5})",
                             f"{al}.a > {r.randint(0, 9)}", f"{al}.a <= {r.randint(0, 9)}"])
        if x < 0.26:
            return f"{self.int_expr(als)} {r.choice(['=', '<>', '<', '<=', '>', '>='])} {self.int_expr(als)}"
        if x < 0.34:
            return f"{self.int_col(al)} {r.choice(['', 'NOT '])}BETWEEN {r.randint(0, 6)} AND {r.randint(4, 12)}"
        if x < 0.44:
            vals = ", ".join(str(r.randint(0, 9)) for _ in range(r.randint(1, 4)))
            return f"{self.int_col(al)} {r.choice(['IN', 'NOT IN'])} ({vals})"
        if x < 0.54:
            return f"{self.r.choice(als)}.{r.choice(['a', 'b', 'c', 'g'])} IS {r.choice(['', 'NOT '])}NULL"
        if x < 0.66:
            return f"{self.text_col(als)} {r.choice(['=', '<>', '<', '>='])} '{r.choice(TEXTS)}'"
        if x < 0.74:
            return f"{self.text_col(als)} {r.choice(['LIKE', 'NOT LIKE'])} '{r.choice(['x%', '%y', '_y', 'x_', '%', 'a%', '%z%'])}'"
        if x < 0.84:
            return f"{al}.c {r.choice(['<', '>=', '=', '<>'])} {r.randint(0, 10) / 2}"
        if x < 0.92 and len(als) > 1:
            a, b = r.sample(als, 2)
            return f"{self.int_col(a)} {r.choice(['=', '<', '<>'])} {self.int_col(b)}"
        return f"{self.int_col(al)} = {r.randint(0, 9)}"

    def pred(self, als, depth=0):
        r = self.r
        x = r.random()
        if depth >= 2 or x < 0.45:
            return self.atom(als)
        if x < 0.7:
            return f"({self.pred(als, depth + 1)} AND {self.pred(als, depth + 1)})"
        if x < 0.88:
            return f"({self.pred(als, depth + 1)} OR {self.pred(als, depth + 1)})"
        return f"(NOT {self.pred(als, depth + 1)})"

    # ------------------------------------------------------------------ queries
    def query(self, tables):
        r = self.r
        n = r.randint(1, min(2 if self.big else 3, len(tables)))
        chosen = r.sample(tables, n)
        als = [f"q{i}" for i in range(n)]
        parts, conds = [f"{chosen[0]['name']} {als[0]}"], []
        for i in range(1, n):
            kind = r.choice(["JOIN", "JOIN", "LEFT JOIN", ","])
            key_l, key_r = r.choice(["g", "a", "id"]), r.choice(["g", "a", "id"])
            on = f"{als[r.randrange(i)]}.{key_l} = {als[i]}.{key_r}"
            if r.random() < 0.3:
                on += f" AND {self.atom([als[i]])}"
            if kind == ",":
                parts.append(f", {chosen[i]['name']} {als[i]}")
                conds.append(on)
            else:
                parts.append(f" {kind} {chosen[i]['name']} {als[i]} ON {on}")
        where = []
        if r.random() < 0.8:
            where.append(self.pred(als))
        where = conds + where
        from_sql = "".join(parts)
        if n == 1 or "LEFT" not in from_sql:
            pass
        sel, group, having, order = [], [], "", []
        if r.random() < 0.4:  # aggregate query
            gcols = []
            for _ in range(r.randint(0, 2)):
                gcols.append(r.choice([f"{r.choice(als)}.g", f"{r.choice(als)}.b", f"{r.choice(als)}.a"]))
            gcols = list(dict.fromkeys(gcols))
            aggs = []
            for _ in range(r.randint(1, 3)):
                col = f"{r.choice(als)}.{r.choice(['a', 'c', 'g', 'id'])}"
                f = r.choice(["COUNT(*)", f"COUNT({col})", f"SUM({self.int_col(r.choice(als))})", f"AVG({col})", f"MIN({col})",
                              f"MAX({col})", f"COUNT(DISTINCT {col})", f"SUM({r.choice(als)}.c)", f"MIN({r.choice(als)}.b)"])
                aggs.append(f)
            aggs = list(dict.fromkeys(aggs))
            sel = gcols + aggs
            group = gcols
            if r.random() < 0.3:
                having = r.choice([f"COUNT(*) > {r.randint(0, 3)}", f"MAX({r.choice(als)}.a) IS NOT NULL",
                                   f"SUM({self.int_col(r.choice(als))}) >= {r.randint(0, 20)}",
                                   f"COUNT(*) <= {r.randint(1, 6)}"])
        else:
            for _ in range(r.randint(1, 4)):
                x = r.random()
                if x < 0.5:
                    sel.append(f"{r.choice(als)}.{r.choice(['id', 'a', 'b', 'c', 'g'])}")
                elif x < 0.8:
                    sel.append(self.int_expr(als))
                elif x < 0.9:
                    sel.append(f"upper({self.text_col(als)})")
                else:
                    sel.append(f"({self.atom(als)})")
        distinct = r.random() < 0.2
        ordered = r.random() < 0.6
        sql = "SELECT " + ("DISTINCT " if distinct else "") + ", ".join(f"{e} AS c{i}" for i, e in enumerate(sel)) + " FROM " + from_sql
        if where:
            sql += " WHERE " + " AND ".join(f"({w})" for w in where)
        if group:
            sql += " GROUP BY " + ", ".join(group)
        if having:
            sql += " HAVING " + having
        if ordered:
            sql += " ORDER BY " + ", ".join(f"c{i} {r.choice(['ASC', 'DESC'])}" for i in range(len(sel)))
            if r.random() < 0.4:
                sql += f" LIMIT {r.randint(1, 15)}" + (f" OFFSET {r.randint(0, 5)}" if r.random() < 0.4 else "")
        return sql, ordered

    def dml(self, tables):
        r = self.r
        t = r.choice(tables)["name"]
        als = [t]
        if r.random() < 0.55:
            col = r.choice(["a", "g", "id"])
            val = r.choice([f"{col} + {r.randint(1, 3)}", f"{r.randint(0, 9)}", f"coalesce({col}, 0)", f"{col} * 2"])
            sets = f"{col} = {val}"
            if r.random() < 0.3:
                sets += f", b = {r.choice(['upper(b)', repr(r.choice(TEXTS)), 'NULL'])}"
            return f"UPDATE {t} SET {sets} WHERE {self.pred(als)}"
        return f"DELETE FROM {t} WHERE {self.pred(als)}"


# ---------------------------------------------------------------------------- comparison
def same_value(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def key(row):
    return tuple((0,) if v is None else (1, round(v, 6)) if isinstance(v, (int, float)) else (2, v) for v in row)


def same_rows(x, y, ordered: bool) -> bool:
    if len(x) != len(y):
        return False
    if not ordered:
        x, y = sorted(x, key=key), sorted(y, key=key)
    return all(len(a) == len(b) and all(same_value(p, q) for p, q in zip(a, b)) for a, b in zip(x, y))


def load(tables, optimize):
    db = Database(optimize=optimize)
    lite = sqlite3.connect(":memory:")
    for t in tables:
        ddl = f"CREATE TABLE {t['name']} (id INTEGER, a INTEGER, b TEXT, c REAL, g INTEGER)"
        db.execute(ddl)
        lite.execute(ddl)
        for row in t["rows"]:
            vals = ", ".join("NULL" if v is None else repr(v) for v in row)
            db.execute(f"INSERT INTO {t['name']} VALUES ({vals})")
            lite.execute(f"INSERT INTO {t['name']} VALUES ({vals})")
        for col in t["indexes"]:
            db.execute(f"CREATE INDEX i_{t['name']}_{col} ON {t['name']}({col})")
            lite.execute(f"CREATE INDEX i_{t['name']}_{col} ON {t['name']}({col})")
    return db, lite


def run(n_databases=100, queries_per_db=40, seed=0, verbose=True) -> dict:
    stats = Counter()
    failures = []
    for d in range(n_databases):
        g = Gen(seed * 100003 + d)
        tables = g.schema()
        opt, lite = load(tables, True)
        naive, _ = load(tables, False)
        for q in range(queries_per_db):
            if q % 8 == 7:  # interleave data modifications
                stmt = g.dml(tables)
                lite.execute(stmt)
                try:
                    opt.execute(stmt)
                    naive.execute(stmt)
                except SQLError as e:
                    failures.append((stmt, f"engine error: {e}"))
                    continue
                stats["dml"] += 1
                for t in tables:
                    expect = lite.execute(f"SELECT * FROM {t['name']}").fetchall()
                    for name, db in (("optimized", opt), ("naive", naive)):
                        got = db.execute(f"SELECT * FROM {t['name']}").rows
                        if not same_rows(got, expect, False):
                            failures.append((stmt, f"table {t['name']} differs after DML ({name})"))
                stats["table_checks"] += len(tables)
                continue
            sql, ordered = g.query(tables)
            expect = lite.execute(sql).fetchall()
            stats["queries"] += 1
            stats["nonempty"] += bool(expect)
            stats["join_queries"] += " JOIN " in sql or ", t" in sql
            stats["aggregate_queries"] += "GROUP BY" in sql or "COUNT(" in sql or "SUM(" in sql or "MIN(" in sql
            for name, db in (("optimized", opt), ("naive", naive)):
                try:
                    got = db.execute(sql).rows
                except SQLError as e:
                    failures.append((sql, f"{name} engine error: {e}"))
                    continue
                if not same_rows(got, expect, ordered):
                    failures.append((sql, f"{name} result differs from SQLite: got {got[:4]}... expected {expect[:4]}... "
                                          f"({len(got)} vs {len(expect)} rows)"))
            idx_plan = opt.explain(sql)
            stats["used_index_scan"] += "IndexScan" in idx_plan
            stats["used_index_join"] += "IndexNestedLoopJoin" in idx_plan
            stats["used_hash_join"] += "HashJoin" in idx_plan
    stats["failures"] = len(failures)
    if verbose:
        for sql, why in failures[:5]:
            print("MISMATCH:", sql, "\n   ", why)
    return {"stats": dict(stats), "failures": failures}


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    res = run(n_databases=n)
    print(res["stats"])
