import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import pytest

from minisql import difftest
from mutations import ALL


def test_engine_matches_sqlite_on_random_statements():
    res = difftest.run(n_databases=40, queries_per_db=40, seed=77, verbose=False)
    assert res["stats"]["queries"] > 1200 and res["stats"]["failures"] == 0, res["failures"][:3]
    assert res["stats"]["used_index_scan"] > 0 and res["stats"]["used_hash_join"] > 0 and res["stats"]["used_index_join"] > 0


@pytest.mark.parametrize("name", list(ALL))
def test_tester_detects_injected_bug(name):
    with ALL[name]():
        res = difftest.run(n_databases=40, queries_per_db=40, seed=5, verbose=False)
    assert res["stats"]["failures"] > 0, f"the differential tester missed: {name}"
