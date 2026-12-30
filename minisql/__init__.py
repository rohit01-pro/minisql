"""minisql: a SQL database engine with B+tree indexes and a cost-based optimizer, differential-tested against SQLite."""
from .engine import Database, Result  # noqa: F401
from .parser import SQLError  # noqa: F401
