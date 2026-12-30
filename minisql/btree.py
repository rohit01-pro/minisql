"""B+tree mapping keys to lists of row ids, with insert, delete (borrow/merge rebalancing) and range scans."""
from __future__ import annotations
import bisect


class _Leaf:
    __slots__ = ("keys", "vals", "next")

    def __init__(self):
        self.keys: list = []
        self.vals: list = []  # vals[i] is the list of row ids stored under keys[i]
        self.next = None


class _Inner:
    __slots__ = ("keys", "kids")

    def __init__(self):
        self.keys: list = []   # separator keys: kids[i] holds keys < keys[i] <= kids[i+1]
        self.kids: list = []


class BPlusTree:
    def __init__(self, order: int = 32):
        assert order >= 4
        self.order = order            # max keys per node
        self.min_keys = order // 2
        self.root = _Leaf()
        self.size = 0                 # number of (key, rowid) entries

    # ------------------------------------------------------------------ search
    def _find_leaf(self, key):
        node = self.root
        while isinstance(node, _Inner):
            node = node.kids[bisect.bisect_right(node.keys, key)]
        return node

    def get(self, key) -> list:
        leaf = self._find_leaf(key)
        i = bisect.bisect_left(leaf.keys, key)
        return list(leaf.vals[i]) if i < len(leaf.keys) and leaf.keys[i] == key else []

    def range(self, lo=None, hi=None, lo_incl=True, hi_incl=True):
        """Yield (key, rowids) in key order for lo <= key <= hi (bounds optional)."""
        if lo is None:
            node = self.root
            while isinstance(node, _Inner):
                node = node.kids[0]
            i = 0
        else:
            node = self._find_leaf(lo)
            i = bisect.bisect_left(node.keys, lo) if lo_incl else bisect.bisect_right(node.keys, lo)
        while node is not None:
            while i < len(node.keys):
                k = node.keys[i]
                if hi is not None and (k > hi or (k == hi and not hi_incl)):
                    return
                yield k, node.vals[i]
                i += 1
            node, i = node.next, 0

    # ------------------------------------------------------------------ insert
    def insert(self, key, rowid) -> None:
        split = self._insert(self.root, key, rowid)
        if split is not None:
            sep, right = split
            root = _Inner()
            root.keys, root.kids = [sep], [self.root, right]
            self.root = root
        self.size += 1

    def _insert(self, node, key, rowid):
        if isinstance(node, _Leaf):
            i = bisect.bisect_left(node.keys, key)
            if i < len(node.keys) and node.keys[i] == key:
                node.vals[i].append(rowid)
                return None
            node.keys.insert(i, key)
            node.vals.insert(i, [rowid])
            if len(node.keys) <= self.order:
                return None
            mid = len(node.keys) // 2
            right = _Leaf()
            right.keys, right.vals = node.keys[mid:], node.vals[mid:]
            node.keys, node.vals = node.keys[:mid], node.vals[:mid]
            right.next, node.next = node.next, right
            return right.keys[0], right
        i = bisect.bisect_right(node.keys, key)
        split = self._insert(node.kids[i], key, rowid)
        if split is None:
            return None
        sep, right = split
        node.keys.insert(i, sep)
        node.kids.insert(i + 1, right)
        if len(node.keys) <= self.order:
            return None
        mid = len(node.keys) // 2
        up = node.keys[mid]
        new = _Inner()
        new.keys, new.kids = node.keys[mid + 1:], node.kids[mid + 1:]
        node.keys, node.kids = node.keys[:mid], node.kids[:mid + 1]
        return up, new

    # ------------------------------------------------------------------ delete
    def delete(self, key, rowid) -> bool:
        removed = self._delete(self.root, key, rowid)
        if removed:
            self.size -= 1
            if isinstance(self.root, _Inner) and not self.root.keys:
                self.root = self.root.kids[0]
        return removed

    def _delete(self, node, key, rowid) -> bool:
        if isinstance(node, _Leaf):
            i = bisect.bisect_left(node.keys, key)
            if i >= len(node.keys) or node.keys[i] != key or rowid not in node.vals[i]:
                return False
            node.vals[i].remove(rowid)
            if not node.vals[i]:
                del node.keys[i], node.vals[i]
            return True
        i = bisect.bisect_right(node.keys, key)
        child = node.kids[i]
        removed = self._delete(child, key, rowid)
        if removed and len(child.keys) < self.min_keys:
            self._rebalance(node, i)
        return removed

    def _rebalance(self, parent, i) -> None:
        child = parent.kids[i]
        left = parent.kids[i - 1] if i > 0 else None
        right = parent.kids[i + 1] if i + 1 < len(parent.kids) else None
        leaf = isinstance(child, _Leaf)
        if left is not None and len(left.keys) > self.min_keys:  # borrow from the left sibling
            if leaf:
                child.keys.insert(0, left.keys.pop())
                child.vals.insert(0, left.vals.pop())
                parent.keys[i - 1] = child.keys[0]
            else:
                child.keys.insert(0, parent.keys[i - 1])
                child.kids.insert(0, left.kids.pop())
                parent.keys[i - 1] = left.keys.pop()
            return
        if right is not None and len(right.keys) > self.min_keys:  # borrow from the right sibling
            if leaf:
                child.keys.append(right.keys.pop(0))
                child.vals.append(right.vals.pop(0))
                parent.keys[i] = right.keys[0]
            else:
                child.keys.append(parent.keys[i])
                child.kids.append(right.kids.pop(0))
                parent.keys[i] = right.keys.pop(0)
            return
        if left is not None:  # merge child into its left sibling
            self._merge(parent, i - 1)
        elif right is not None:
            self._merge(parent, i)

    def _merge(self, parent, i) -> None:
        a, b = parent.kids[i], parent.kids[i + 1]
        if isinstance(a, _Leaf):
            a.keys += b.keys
            a.vals += b.vals
            a.next = b.next
        else:
            a.keys += [parent.keys[i]] + b.keys
            a.kids += b.kids
        del parent.keys[i]
        del parent.kids[i + 1]

    # ----------------------------------------------------------------- testing aid
    def check_invariants(self) -> None:
        depths = set()

        def walk(node, lo, hi, depth, is_root):
            assert node.keys == sorted(node.keys)
            assert len(node.keys) <= self.order
            if not is_root:
                assert len(node.keys) >= self.min_keys, "underfull node"
            for k in node.keys:
                assert (lo is None or k >= lo) and (hi is None or k < hi), "key outside its separator range"
            if isinstance(node, _Leaf):
                depths.add(depth)
                return
            assert len(node.kids) == len(node.keys) + 1
            bounds = [lo] + node.keys + [hi]
            for j, kid in enumerate(node.kids):
                walk(kid, bounds[j], bounds[j + 1], depth + 1, False)

        walk(self.root, None, None, 0, True)
        assert len(depths) == 1, "leaves at different depths"
        entries = sum(len(v) for _, v in self.range())
        assert entries == self.size
