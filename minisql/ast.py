from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Optional


# ---- expressions (frozen so they can be compared structurally, e.g. GROUP BY expression matching)
@dataclass(frozen=True)
class Lit:
    value: Any


@dataclass(frozen=True)
class Col:
    table: Optional[str]
    name: str


@dataclass(frozen=True)
class Pos:
    """Reference to a position in the row produced by the aggregation step."""
    index: int


@dataclass(frozen=True)
class Un:
    op: str  # '-' or 'NOT'
    e: Any


@dataclass(frozen=True)
class Bin:
    op: str  # + - * / = <> < <= > >= AND OR
    l: Any
    r: Any


@dataclass(frozen=True)
class IsNull:
    e: Any
    neg: bool


@dataclass(frozen=True)
class Between:
    e: Any
    lo: Any
    hi: Any
    neg: bool


@dataclass(frozen=True)
class InList:
    e: Any
    items: tuple
    neg: bool


@dataclass(frozen=True)
class Like:
    e: Any
    pat: Any
    neg: bool


@dataclass(frozen=True)
class Func:
    name: str          # upper-case
    args: tuple
    distinct: bool = False


@dataclass(frozen=True)
class Star:
    table: Optional[str] = None


AGGREGATES = {"COUNT", "SUM", "AVG", "MIN", "MAX"}


# ---- statements
@dataclass
class CreateTable:
    name: str
    columns: list  # [(name, type)]


@dataclass
class CreateIndex:
    name: str
    table: str
    column: str


@dataclass
class Insert:
    table: str
    columns: Optional[list]
    rows: list


@dataclass
class Update:
    table: str
    sets: list  # [(column, expr)]
    where: Any


@dataclass
class Delete:
    table: str
    where: Any


@dataclass
class FromItem:
    table: str
    alias: str
    kind: str = "base"   # 'base' (first table), 'inner', 'left', 'cross'
    on: Any = None


@dataclass
class Select:
    distinct: bool
    items: list              # [(expr, alias|None)]
    from_: list              # [FromItem]
    where: Any = None
    group_by: list = None
    having: Any = None
    order_by: list = None    # [(expr, ascending)]
    limit: Optional[int] = None
    offset: int = 0


@dataclass
class Explain:
    select: Select
