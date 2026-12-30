# minisql

A SQL database engine written from scratch in Python (standard library only): SQL parser, B+tree indexes, a cost-based
query optimizer and an iterator-based executor, **verified by differential testing against SQLite on tens of thousands
of randomly generated queries**.

```python
from minisql import Database
db = Database()
db.execute("CREATE TABLE orders (id INTEGER, cid INTEGER, total REAL)")
db.execute("CREATE INDEX o_id ON orders(id)")
db.execute("INSERT INTO orders VALUES (1, 7, 19.5), (2, 7, 5.0), (3, 9, 12.25)")
print(db.execute("SELECT cid, COUNT(*), SUM(total) FROM orders GROUP BY cid ORDER BY cid").rows)
print(db.explain("SELECT * FROM orders WHERE id = 2"))     # shows the chosen plan
```

## What is supported
`CREATE TABLE` (INTEGER, REAL, TEXT), `CREATE INDEX`, `INSERT`, `UPDATE`, `DELETE`, and `SELECT` with expressions,
`WHERE`, `INNER`/`LEFT`/`CROSS`/comma joins, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`/`OFFSET`, `DISTINCT`, aggregates
(`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `COUNT(DISTINCT)`), `BETWEEN`, `IN`, `LIKE`, `IS NULL`, `ABS`, `LENGTH`, `UPPER`,
`LOWER`, `COALESCE`, and `EXPLAIN`. NULL handling, three-valued logic, integer division and NULL ordering follow SQLite.

## Architecture
```
SQL text ─► parser ─► AST ─► planner/optimizer ─► physical operators (Volcano iterators) ─► rows
                                  │                      SeqScan, IndexScan, Filter, HashJoin, IndexNestedLoopJoin,
              statistics (row counts, distinct values,     NestedLoopJoin, HashAggregate, Sort, Project, Distinct, Limit
              null fraction, min/max) ◄── tables + B+tree indexes
```
- **B+tree** (`btree.py`): insert, delete with borrow/merge rebalancing, range scans, invariant checker.
- **Optimizer** (`planner.py`): predicate pushdown; index selection (equality, `IN`, range, `BETWEEN`) by comparing the estimated
  cost of an index scan with a full scan; **dynamic-programming join ordering** over left-deep plans using cardinality estimates;
  per-join choice of hash join, index nested-loop join or nested loop. `EXPLAIN` shows the result.
- **Executor** (`operators.py`): each operator is a Python generator over tuples.

## How it is verified
| Check | Result |
|---|---|
| **Differential test vs SQLite** on fresh seeds the engine was never tuned on: random schemas, data, queries and DML | **31,500 queries and 4,500 UPDATE/DELETE statements, 0 mismatches**; 10,510 whole-table comparisons after data changes |
| Same queries re-run with the optimizer disabled (full scans, nested loops, written order) | 0 differences from the optimized plans |
| Plan coverage of those queries | 17,653 joins, 12,214 aggregates, 2,733 index scans, 1,191 index nested-loop joins, 15,996 hash joins |
| **Mutation testing of the tester:** 8 deliberate engine bugs (NULLs sort last, case-sensitive LIKE, flooring division, hash join matching NULLs, `COUNT(col)` counting NULLs, `LEFT JOIN` dropping rows, index range ignoring exclusive bounds, `NOT BETWEEN` losing its NOT) | **8 of 8 detected** |
| B+tree: random insert/delete against a dict model at 4 node sizes, with structural invariants checked | pass |
| Test suite | 26 tests (`pytest -q`) |

**The tester found a real optimizer bug while I was building this.** For `WHERE a BETWEEN 6 AND 12 AND a = 3` on an
indexed column, the planner used the `a = 3` condition for the index but marked the `BETWEEN` as already applied and dropped
it, returning rows that should have been filtered out. It first appeared at about 10,500 random queries (4 failures), was fixed,
and is now covered by the held-out run.

```bash
pytest -q                          # unit, optimizer-plan and differential tests (about 90 s)
python -m minisql.difftest 300     # 12,000 random statements against SQLite
python bench/bench.py              # optimizer benchmark below
```

## Optimizer benchmark (single thread; best of several runs)
Schema: regions, customers, orders, items. The 4-table join filters one region and aggregates over items.

| Query | Naive plan | Optimized, no indexes | Optimized + indexes |
|---|---|---|---|
| **Small** (200 customers, 1,000 orders, 3,000 items) | | | |
| 4-table join, selective filter | 1,315.9 ms | 3.51 ms | **0.78 ms** (about 1,700x) |
| 2-table equi-join | 70.2 ms | 1.36 ms | 1.40 ms (hash join, about 50x) |
| Point lookup | 0.46 ms | 0.41 ms | 0.06 ms |
| **Large** (2,000 customers, 20,000 orders, 60,000 items) | | | |
| 4-table join, selective filter | not run (infeasible) | 65.2 ms | **8.73 ms** |
| Point lookup | | 7.94 ms | **0.06 ms** (about 130x) |
| Range scan, 50 keys | | 10.35 ms | **0.09 ms** (about 115x) |

Plan chosen for the large 4-table join: start from the one-row filtered `regions` table and walk
`regions -> customers -> orders -> items` with index nested-loop joins, instead of the written order that begins with the
60,000-row `items` table.

## Limitations
- In-memory only: no persistence, transactions, concurrency control or write-ahead log.
- Types are INTEGER, REAL and TEXT with simple coercion; the random tests keep comparisons type-correct, so SQLite's
  mixed-type coercion rules are not replicated. No subqueries, `UNION`, window functions or views.
- The optimizer plans left-deep trees for up to 8 inner-joined tables; `LEFT JOIN` queries run in written order.
  Cardinality estimates assume uniform, independent columns.
- It is Python: absolute speed is far below SQLite. The point of the benchmark is the relative effect of the optimizer.
