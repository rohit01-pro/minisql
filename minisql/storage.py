"""Heap tables with B+tree secondary indexes and lazily computed optimizer statistics."""
from __future__ import annotations
from collections import Counter

from .btree import BPlusTree
from .parser import SQLError


class Table:
    def __init__(self, name: str, columns: list):
        self.name = name
        self.columns = [(c.lower(), t) for c, t in columns]
        self.col_pos = {c: i for i, (c, _) in enumerate(self.columns)}
        self.rows: dict[int, tuple] = {}
        self.next_rowid = 1
        self.indexes: dict[str, tuple] = {}  # column -> (index name, BPlusTree)
        self.version = 0
        self._stats_version = -1
        self._stats: dict = {}

    @property
    def colnames(self) -> list:
        return [c for c, _ in self.columns]

    def _coerce(self, v, typ):
        if v is None:
            return None
        if typ == "REAL" and isinstance(v, int):
            return float(v)
        if typ == "INTEGER" and isinstance(v, float) and v == int(v):
            return int(v)
        if typ == "TEXT" and isinstance(v, (int, float)):
            return str(v)
        return v

    def insert(self, values: list) -> int:
        if len(values) != len(self.columns):
            raise SQLError(f"table {self.name} has {len(self.columns)} columns but {len(values)} values were supplied")
        row = tuple(self._coerce(v, t) for v, (_, t) in zip(values, self.columns))
        rid = self.next_rowid
        self.next_rowid += 1
        self.rows[rid] = row
        for col, (_, tree) in self.indexes.items():
            v = row[self.col_pos[col]]
            if v is not None:
                tree.insert(v, rid)
        self.version += 1
        return rid

    def delete(self, rid: int) -> None:
        row = self.rows.pop(rid)
        for col, (_, tree) in self.indexes.items():
            v = row[self.col_pos[col]]
            if v is not None:
                tree.delete(v, rid)
        self.version += 1

    def update(self, rid: int, new_values: list) -> None:
        old = self.rows[rid]
        new = tuple(self._coerce(v, t) for v, (_, t) in zip(new_values, self.columns))
        for col, (_, tree) in self.indexes.items():
            i = self.col_pos[col]
            if old[i] != new[i]:
                if old[i] is not None:
                    tree.delete(old[i], rid)
                if new[i] is not None:
                    tree.insert(new[i], rid)
        self.rows[rid] = new
        self.version += 1

    def create_index(self, name: str, col: str) -> None:
        col = col.lower()
        if col not in self.col_pos:
            raise SQLError(f"no such column: {col}")
        if col in self.indexes:
            raise SQLError(f"column {col} is already indexed")
        tree = BPlusTree()
        i = self.col_pos[col]
        for rid, row in self.rows.items():
            if row[i] is not None:
                tree.insert(row[i], rid)
        self.indexes[col] = (name, tree)

    # ------------------------------------------------------------- statistics
    def _refresh(self) -> None:
        if self._stats_version == self.version:
            return
        stats = {"rows": len(self.rows)}
        for i, (c, _) in enumerate(self.columns):
            vals = [r[i] for r in self.rows.values()]
            nonnull = [v for v in vals if v is not None]
            ndv = len(set(nonnull)) if nonnull else 0
            lo = hi = None
            if nonnull and all(isinstance(v, (int, float)) for v in nonnull):
                lo, hi = min(nonnull), max(nonnull)
            stats[c] = {"ndv": max(1, ndv), "null_frac": 1 - len(nonnull) / max(1, len(vals)), "min": lo, "max": hi}
        self._stats, self._stats_version = stats, self.version

    def stats(self) -> dict:
        self._refresh()
        return self._stats
