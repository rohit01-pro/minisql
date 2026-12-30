"""Tokenizer and recursive-descent parser for a SQL subset."""
from __future__ import annotations
import re

from . import ast as A

KEYWORDS = {
    "SELECT", "DISTINCT", "FROM", "WHERE", "GROUP", "BY", "HAVING", "ORDER", "ASC", "DESC", "LIMIT", "OFFSET", "AS", "JOIN",
    "INNER", "LEFT", "OUTER", "CROSS", "ON", "AND", "OR", "NOT", "NULL", "IS", "IN", "BETWEEN", "LIKE", "INSERT", "INTO", "VALUES",
    "UPDATE", "SET", "DELETE", "CREATE", "TABLE", "INDEX", "EXPLAIN",
}
TOKEN = re.compile(r"""\s*(?:
    (?P<num>\d+\.\d*|\.\d+|\d+)|
    (?P<str>'(?:[^']|'')*')|
    (?P<id>[A-Za-z_][A-Za-z_0-9]*)|
    (?P<op><>|!=|<=|>=|[-+*/(),.=<>;])
)""", re.X)


class SQLError(Exception):
    pass


def tokenize(sql: str):
    pos, out = 0, []
    while pos < len(sql):
        if sql[pos:].strip() == "":
            break
        m = TOKEN.match(sql, pos)
        if not m or m.end() == pos:
            raise SQLError(f"cannot tokenize near {sql[pos:pos + 20]!r}")
        pos = m.end()
        if m.group("num") is not None:
            t = m.group("num")
            out.append(("num", float(t) if "." in t else int(t)))
        elif m.group("str") is not None:
            out.append(("str", m.group("str")[1:-1].replace("''", "'")))
        elif m.group("id") is not None:
            w = m.group("id")
            out.append(("kw", w.upper()) if w.upper() in KEYWORDS else ("id", w))
        else:
            out.append(("op", m.group("op")))
    out.append(("eof", None))
    return out


class Parser:
    def __init__(self, sql: str):
        self.toks = tokenize(sql)
        self.i = 0

    # --- helpers
    def peek(self):
        return self.toks[self.i]

    def next(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def at(self, kind, val=None) -> bool:
        k, v = self.peek()
        return k == kind and (val is None or v == val)

    def accept(self, kind, val=None):
        if self.at(kind, val):
            return self.next()
        return None

    def expect(self, kind, val=None):
        if not self.at(kind, val):
            raise SQLError(f"expected {val or kind}, found {self.peek()[1]!r}")
        return self.next()

    def ident(self) -> str:
        return self.expect("id")[1]

    # --- statements
    def parse(self):
        st = self.statement()
        self.accept("op", ";")
        self.expect("eof")
        return st

    def statement(self):
        if self.accept("kw", "EXPLAIN"):
            return A.Explain(self.select())
        if self.at("kw", "SELECT"):
            return self.select()
        if self.accept("kw", "CREATE"):
            if self.accept("kw", "TABLE"):
                name = self.ident()
                self.expect("op", "(")
                cols = []
                while True:
                    cname, ctype = self.ident(), self.ident().upper()
                    if ctype not in ("INTEGER", "INT", "REAL", "TEXT"):
                        raise SQLError(f"unsupported type {ctype}")
                    cols.append((cname, "INTEGER" if ctype == "INT" else ctype))
                    if not self.accept("op", ","):
                        break
                self.expect("op", ")")
                return A.CreateTable(name, cols)
            self.expect("kw", "INDEX")
            iname = self.ident()
            self.expect("kw", "ON")
            table = self.ident()
            self.expect("op", "(")
            col = self.ident()
            self.expect("op", ")")
            return A.CreateIndex(iname, table, col)
        if self.accept("kw", "INSERT"):
            self.expect("kw", "INTO")
            table = self.ident()
            cols = None
            if self.accept("op", "("):
                cols = [self.ident()]
                while self.accept("op", ","):
                    cols.append(self.ident())
                self.expect("op", ")")
            self.expect("kw", "VALUES")
            rows = []
            while True:
                self.expect("op", "(")
                row = [self.expr()]
                while self.accept("op", ","):
                    row.append(self.expr())
                self.expect("op", ")")
                rows.append(row)
                if not self.accept("op", ","):
                    break
            return A.Insert(table, cols, rows)
        if self.accept("kw", "UPDATE"):
            table = self.ident()
            self.expect("kw", "SET")
            sets = []
            while True:
                c = self.ident()
                self.expect("op", "=")
                sets.append((c, self.expr()))
                if not self.accept("op", ","):
                    break
            where = self.expr() if self.accept("kw", "WHERE") else None
            return A.Update(table, sets, where)
        if self.accept("kw", "DELETE"):
            self.expect("kw", "FROM")
            table = self.ident()
            where = self.expr() if self.accept("kw", "WHERE") else None
            return A.Delete(table, where)
        raise SQLError(f"unsupported statement starting with {self.peek()[1]!r}")

    def select(self) -> A.Select:
        self.expect("kw", "SELECT")
        distinct = bool(self.accept("kw", "DISTINCT"))
        items = []
        while True:
            if self.accept("op", "*"):
                items.append((A.Star(), None))
            else:
                e = self.expr()
                alias = None
                if self.accept("kw", "AS"):
                    alias = self.ident()
                elif self.at("id"):
                    alias = self.ident()
                items.append((e, alias))
            if not self.accept("op", ","):
                break
        self.expect("kw", "FROM")
        from_ = [self.table_ref("base")]
        while True:
            if self.accept("op", ","):
                from_.append(self.table_ref("cross"))
            elif self.at("kw", "JOIN") or self.at("kw", "INNER") or self.at("kw", "LEFT") or self.at("kw", "CROSS"):
                kind = "inner"
                if self.accept("kw", "LEFT"):
                    kind = "left"
                    self.accept("kw", "OUTER")
                elif self.accept("kw", "CROSS"):
                    kind = "cross"
                else:
                    self.accept("kw", "INNER")
                self.expect("kw", "JOIN")
                item = self.table_ref(kind)
                if kind != "cross":
                    self.expect("kw", "ON")
                    item.on = self.expr()
                from_.append(item)
            else:
                break
        s = A.Select(distinct, items, from_)
        if self.accept("kw", "WHERE"):
            s.where = self.expr()
        if self.accept("kw", "GROUP"):
            self.expect("kw", "BY")
            s.group_by = [self.expr()]
            while self.accept("op", ","):
                s.group_by.append(self.expr())
        if self.accept("kw", "HAVING"):
            s.having = self.expr()
        if self.accept("kw", "ORDER"):
            self.expect("kw", "BY")
            s.order_by = []
            while True:
                e = self.expr()
                asc = True
                if self.accept("kw", "DESC"):
                    asc = False
                else:
                    self.accept("kw", "ASC")
                s.order_by.append((e, asc))
                if not self.accept("op", ","):
                    break
        if self.accept("kw", "LIMIT"):
            s.limit = self.expect("num")[1]
            if self.accept("kw", "OFFSET"):
                s.offset = self.expect("num")[1]
        return s

    def table_ref(self, kind) -> A.FromItem:
        table = self.ident()
        alias = table
        if self.accept("kw", "AS"):
            alias = self.ident()
        elif self.at("id"):
            alias = self.ident()
        return A.FromItem(table, alias, kind)

    # --- expressions (precedence: OR < AND < NOT < comparison < additive < multiplicative < unary)
    def expr(self):
        left = self.and_expr()
        while self.accept("kw", "OR"):
            left = A.Bin("OR", left, self.and_expr())
        return left

    def and_expr(self):
        left = self.not_expr()
        while self.accept("kw", "AND"):
            left = A.Bin("AND", left, self.not_expr())
        return left

    def not_expr(self):
        if self.accept("kw", "NOT"):
            return A.Un("NOT", self.not_expr())
        return self.comparison()

    def comparison(self):
        left = self.additive()
        while True:
            k, v = self.peek()
            if k == "op" and v in ("=", "<>", "!=", "<", "<=", ">", ">="):
                self.next()
                left = A.Bin("<>" if v == "!=" else v, left, self.additive())
            elif self.accept("kw", "IS"):
                neg = bool(self.accept("kw", "NOT"))
                self.expect("kw", "NULL")
                left = A.IsNull(left, neg)
            else:
                neg = False
                save = self.i
                if self.accept("kw", "NOT"):
                    neg = True
                if self.accept("kw", "BETWEEN"):
                    lo = self.additive()
                    self.expect("kw", "AND")
                    left = A.Between(left, lo, self.additive(), neg)
                elif self.accept("kw", "IN"):
                    self.expect("op", "(")
                    items = [self.expr()]
                    while self.accept("op", ","):
                        items.append(self.expr())
                    self.expect("op", ")")
                    left = A.InList(left, tuple(items), neg)
                elif self.accept("kw", "LIKE"):
                    left = A.Like(left, self.additive(), neg)
                else:
                    self.i = save
                    return left

    def additive(self):
        left = self.multiplicative()
        while self.at("op", "+") or self.at("op", "-"):
            op = self.next()[1]
            left = A.Bin(op, left, self.multiplicative())
        return left

    def multiplicative(self):
        left = self.unary()
        while self.at("op", "*") or self.at("op", "/"):
            op = self.next()[1]
            left = A.Bin(op, left, self.unary())
        return left

    def unary(self):
        if self.accept("op", "-"):
            e = self.unary()
            return A.Lit(-e.value) if isinstance(e, A.Lit) and isinstance(e.value, (int, float)) else A.Un("-", e)
        return self.primary()

    def primary(self):
        k, v = self.peek()
        if k in ("num", "str"):
            self.next()
            return A.Lit(v)
        if self.accept("kw", "NULL"):
            return A.Lit(None)
        if self.accept("op", "("):
            e = self.expr()
            self.expect("op", ")")
            return e
        if k == "id":
            self.next()
            if self.accept("op", "("):  # function call
                name = v.upper()
                distinct = bool(self.accept("kw", "DISTINCT"))
                args = []
                if self.accept("op", "*"):
                    args = [A.Star()]
                elif not self.at("op", ")"):
                    args = [self.expr()]
                    while self.accept("op", ","):
                        args.append(self.expr())
                self.expect("op", ")")
                return A.Func(name, tuple(args), distinct)
            if self.accept("op", "."):
                if self.accept("op", "*"):
                    return A.Star(v)
                return A.Col(v, self.ident())
            return A.Col(None, v)
        raise SQLError(f"unexpected token {v!r}")


def parse(sql: str):
    return Parser(sql).parse()
