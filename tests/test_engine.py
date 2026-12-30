import pytest

from minisql import Database, SQLError


def db_with_data(optimize=True):
    db = Database(optimize=optimize)
    db.execute("CREATE TABLE c (id INTEGER, name TEXT, rid INTEGER)")
    db.execute("CREATE TABLE o (id INTEGER, cid INTEGER, total REAL)")
    db.execute("INSERT INTO c VALUES (1,'ann',1),(2,'bob',2),(3,'cy',NULL),(4,'dee',1)")
    db.execute("INSERT INTO o VALUES (1,1,10.5),(2,1,20),(3,2,5),(4,NULL,7),(5,9,1)")
    return db


def q(db, sql):
    return db.execute(sql).rows


def test_three_valued_logic_and_null_comparisons():
    db = db_with_data()
    assert q(db, "SELECT COUNT(*) FROM c WHERE rid = NULL") == [(0,)]           # = NULL is never true
    assert q(db, "SELECT COUNT(*) FROM c WHERE rid IS NULL") == [(1,)]
    assert q(db, "SELECT COUNT(*) FROM c WHERE NOT rid = 1") == [(1,)]           # NULL row excluded
    assert q(db, "SELECT NULL AND 0, NULL OR 1, NOT NULL FROM c LIMIT 1") == [(0, 1, None)]
    assert q(db, "SELECT 2 IN (1, NULL), 2 NOT IN (1, NULL), 1 IN (1, NULL) FROM c LIMIT 1") == [(None, None, 1)]


def test_integer_arithmetic_matches_sqlite_rules():
    db = db_with_data()
    assert q(db, "SELECT 7/2, -7/2, 7/2.0, 7/0, 7*2-1 FROM c LIMIT 1") == [(3, -3, 3.5, None, 13)]


def test_aggregates_ignore_nulls_and_empty_input_rules():
    db = db_with_data()
    assert q(db, "SELECT COUNT(*), COUNT(cid), SUM(cid), MIN(cid), MAX(cid), COUNT(DISTINCT cid) FROM o") == [(5, 4, 13, 1, 9, 3)]
    assert q(db, "SELECT COUNT(*), SUM(total), AVG(total), MIN(total) FROM o WHERE id > 100") == [(0, None, None, None)]
    assert q(db, "SELECT AVG(cid) FROM o") == [(13 / 4,)]
    assert q(db, "SELECT rid, COUNT(*) FROM c GROUP BY rid ORDER BY rid") == [(None, 1), (1, 2), (2, 1)]


def test_group_by_having_order_limit_distinct():
    db = db_with_data()
    assert q(db, "SELECT cid, COUNT(*) AS n FROM o GROUP BY cid HAVING COUNT(*) > 1") == [(1, 2)]
    assert q(db, "SELECT DISTINCT rid FROM c ORDER BY rid DESC") == [(2,), (1,), (None,)]   # NULL sorts first ascending, last descending
    assert q(db, "SELECT id FROM o ORDER BY total DESC LIMIT 2 OFFSET 1") == [(1,), (4,)]


def test_joins_inner_left_cross():
    db = db_with_data()
    assert q(db, "SELECT c.name, o.id FROM c JOIN o ON o.cid = c.id ORDER BY o.id") == [("ann", 1), ("ann", 2), ("bob", 3)]
    assert q(db, "SELECT c.name, o.id FROM c LEFT JOIN o ON o.cid = c.id ORDER BY c.id, o.id") == \
        [("ann", 1), ("ann", 2), ("bob", 3), ("cy", None), ("dee", None)]
    assert q(db, "SELECT COUNT(*) FROM c, o") == [(20,)]
    assert q(db, "SELECT COUNT(*) FROM c JOIN o ON o.cid = c.id AND o.total > 6") == [(2,)]  # extra ON condition


def test_update_delete_keep_indexes_consistent():
    db = db_with_data()
    db.execute("CREATE INDEX ci ON c(id)")
    db.execute("UPDATE c SET id = id + 10 WHERE id >= 3")
    assert q(db, "SELECT id FROM c WHERE id = 13") == [(13,)]
    assert q(db, "SELECT id FROM c WHERE id = 3") == []
    db.execute("DELETE FROM c WHERE id = 14")
    assert q(db, "SELECT id FROM c ORDER BY id") == [(1,), (2,), (13,)]
    assert q(db, "SELECT COUNT(*) FROM c WHERE id >= 0") == [(3,)]


def test_errors_are_reported():
    db = db_with_data()
    for bad in ("SELECT nope FROM c", "SELECT * FROM missing", "SELECT id FROM c, o", "SELECT name, COUNT(*) FROM c",
                "SELECT * FROM c WHERE COUNT(*) > 1", "INSERT INTO c VALUES (1)", "SELEC 1"):
        with pytest.raises(SQLError):
            db.execute(bad)


# ---- optimizer behaviour, visible through EXPLAIN --------------------------------------------
def big_db():
    db = Database()
    db.execute("CREATE TABLE big (id INTEGER, g INTEGER, v INTEGER)")
    db.execute("CREATE TABLE small (id INTEGER, label TEXT)")
    db.execute("CREATE TABLE mid (id INTEGER, big_id INTEGER)")
    for i in range(3000):
        db.execute(f"INSERT INTO big VALUES ({i}, {i % 50}, {i % 7})")
    for i in range(20):
        db.execute(f"INSERT INTO small VALUES ({i}, 'L{i}')")
    for i in range(600):
        db.execute(f"INSERT INTO mid VALUES ({i}, {i * 5})")
    return db


def test_optimizer_uses_index_only_when_it_is_cheaper():
    db = big_db()
    assert "SeqScan big" in db.explain("SELECT * FROM big WHERE id = 5")           # no index yet
    db.execute("CREATE INDEX bi ON big(id)")
    assert "IndexScan big AS big using (id = 5)" in db.explain("SELECT * FROM big WHERE id = 5")
    assert "IndexScan" in db.explain("SELECT * FROM big WHERE id BETWEEN 10 AND 20")
    assert "SeqScan" in db.explain("SELECT * FROM big WHERE id >= 100")              # not selective: scan is cheaper
    assert "SeqScan" in db.explain("SELECT * FROM big WHERE v = 3")                  # column is not indexed


def test_optimizer_reorders_joins_and_picks_hash_joins():
    db = big_db()
    plan = db.explain("SELECT * FROM big b JOIN mid m ON m.big_id = b.id JOIN small s ON s.id = b.g WHERE s.label = 'L3'")
    assert "HashJoin" in plan  # the two large inputs are joined with a hash join
    first_scan = [l for l in plan.split("\n") if "Scan" in l][0]
    assert "SeqScan small" in first_scan and "L3" in first_scan  # starts from the one-row filtered table, not the 3000-row one
    naive = Database(optimize=False)
    naive.tables = db.tables
    assert "NestedLoopJoin" in naive.explain("SELECT * FROM big b JOIN mid m ON m.big_id = b.id")


def test_index_nested_loop_join_is_chosen_for_selective_outer_side():
    db = big_db()
    db.execute("CREATE INDEX bi ON big(id)")
    plan = db.explain("SELECT * FROM small s JOIN big b ON b.id = s.id WHERE s.label = 'L3'")
    assert "IndexNestedLoopJoin" in plan


def test_optimized_and_naive_plans_agree():
    fast = big_db()
    slow = Database(optimize=False)
    slow.tables = fast.tables
    fast.execute("CREATE INDEX bi ON big(id)")
    sql = ("SELECT s.label, COUNT(*), SUM(b.v) FROM big b JOIN mid m ON m.big_id = b.id JOIN small s ON s.id = b.g "
           "WHERE b.id BETWEEN 100 AND 2500 GROUP BY s.label ORDER BY s.label")
    assert q(fast, sql) == q(slow, sql) and len(q(fast, sql)) > 0
