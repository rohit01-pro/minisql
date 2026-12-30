"""Optimizer benchmark: index selection and join ordering versus a naive plan (full scans, nested loops, written join order)."""
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minisql import Database  # noqa: E402


def build(n_cust, n_orders, n_items, indexes, optimize=True, seed=1):
    r = random.Random(seed)
    db = Database(optimize=optimize)
    db.execute("CREATE TABLE regions (id INTEGER, name TEXT)")
    db.execute("CREATE TABLE customers (id INTEGER, rid INTEGER, name TEXT)")
    db.execute("CREATE TABLE orders (id INTEGER, cid INTEGER, total REAL, status TEXT)")
    db.execute("CREATE TABLE items (id INTEGER, oid INTEGER, sku INTEGER, qty INTEGER)")
    t = db.tables
    for i in range(10):
        t["regions"].insert([i, f"region{i}"])
    for i in range(n_cust):
        t["customers"].insert([i, r.randrange(10), f"cust{i}"])
    for i in range(n_orders):
        t["orders"].insert([i, r.randrange(n_cust), round(r.random() * 500, 2), r.choice(["new", "paid", "shipped"])])
    for i in range(n_items):
        t["items"].insert([i, r.randrange(n_orders), r.randrange(500), r.randint(1, 5)])
    if indexes:
        for sql in ("CREATE INDEX i1 ON orders(id)", "CREATE INDEX i2 ON orders(cid)", "CREATE INDEX i3 ON customers(id)",
                    "CREATE INDEX i4 ON customers(rid)", "CREATE INDEX i5 ON items(oid)", "CREATE INDEX i6 ON regions(id)"):
            db.execute(sql)
    return db


def timed(db, sqls, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        for s in sqls:
            db.execute(s)
        best = min(best, time.perf_counter() - t)
    return best / len(sqls)


JOIN4 = ("SELECT r.name, COUNT(*), SUM(i.qty) FROM items i JOIN orders o ON i.oid = o.id JOIN customers c ON o.cid = c.id "
         "JOIN regions r ON c.rid = r.id WHERE r.name = 'region3' GROUP BY r.name")
JOIN2 = "SELECT COUNT(*) FROM orders o JOIN customers c ON o.cid = c.id"


def scale(label, n_cust, n_orders, n_items, with_naive):
    out = {"customers": n_cust, "orders": n_orders, "items": n_items}
    rnd = random.Random(7)
    points = [f"SELECT * FROM orders WHERE id = {rnd.randrange(n_orders)}" for _ in range(100)]
    ranges = [f"SELECT COUNT(*) FROM orders WHERE id BETWEEN {a} AND {a + 49}" for a in (rnd.randrange(n_orders - 50) for _ in range(50))]
    configs = {"optimized + indexes": (True, True), "optimized, no indexes": (True, False)}
    if with_naive:
        configs["naive plan"] = (False, False)
    for name, (opt, idx) in configs.items():
        db = build(n_cust, n_orders, n_items, idx, opt)
        res = {"point lookup (ms)": 1000 * timed(db, points), "range scan 50 keys (ms)": 1000 * timed(db, ranges),
               "4-table join, selective filter (ms)": 1000 * timed(db, [JOIN4], 2), "2-table equi-join (ms)": 1000 * timed(db, [JOIN2], 2)}
        out[name] = {k: round(v, 2) for k, v in res.items()}
        if opt and idx:
            out["join4_plan"] = db.explain(JOIN4)
    return out


if __name__ == "__main__":
    results = {"small": scale("small", 200, 1000, 3000, True), "large": scale("large", 2000, 20000, 60000, False)}
    for name, r in results.items():
        print(f"\n== {name}: {r['customers']} customers, {r['orders']} orders, {r['items']} items ==")
        cfgs = [k for k in r if isinstance(r[k], dict)]
        for q in next(iter(r[c] for c in cfgs)):
            print(f"{q:38s}" + "".join(f"{c:>26s}: {r[c][q]:>10.2f}" for c in cfgs))
    print("\nPlan chosen for the 4-table join (large):\n" + results["large"]["join4_plan"])
    Path(__file__).with_name("results.json").write_text(json.dumps(results, indent=2))
