import random
from collections import defaultdict

import pytest

from minisql.btree import BPlusTree


@pytest.mark.parametrize("order", [4, 5, 8, 32])
def test_random_operations_match_a_dict_model(order):
    rng = random.Random(order)
    t, model, next_id = BPlusTree(order), defaultdict(list), 0
    for step in range(6000):
        if rng.random() < 0.6 or not model:
            k = rng.randint(0, 300)
            t.insert(k, next_id)
            model[k].append(next_id)
            next_id += 1
        else:
            k = rng.choice(sorted(model))
            rid = rng.choice(model[k])
            assert t.delete(k, rid)
            model[k].remove(rid)
            if not model[k]:
                del model[k]
        if step % 250 == 0:
            t.check_invariants()
    t.check_invariants()
    assert [(k, sorted(v)) for k, v in t.range()] == [(k, sorted(model[k])) for k in sorted(model)]
    for k in rng.sample(range(0, 301), 50):
        assert sorted(t.get(k)) == sorted(model.get(k, []))
    assert not t.delete(10 ** 6, 1)


def test_range_scans_with_open_and_closed_bounds():
    t = BPlusTree(4)
    for k in range(100):
        t.insert(k, k)
    keys = lambda **kw: [k for k, _ in t.range(**kw)]  # noqa: E731
    assert keys(lo=10, hi=14) == [10, 11, 12, 13, 14]
    assert keys(lo=10, hi=14, lo_incl=False, hi_incl=False) == [11, 12, 13]
    assert keys(lo=95) == [95, 96, 97, 98, 99]
    assert keys(hi=2) == [0, 1, 2]
    assert keys(lo=200) == [] and len(keys()) == 100


def test_delete_everything_leaves_an_empty_valid_tree():
    t = BPlusTree(4)
    ids = list(range(500))
    random.Random(1).shuffle(ids)
    for k in ids:
        t.insert(k, k)
    random.Random(2).shuffle(ids)
    for k in ids:
        assert t.delete(k, k)
        t.check_invariants()
    assert t.size == 0 and list(t.range()) == []
