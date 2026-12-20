"""B+tree index: insert / search / range scan / delete.

All key/value pairs live in leaves; leaves are linked left-to-right
for range scans.  Internal keys are separator copies: ``keys[i]`` is
always the smallest key in ``children[i + 1]``.  Keeping that invariant
explicit makes borrow/merge on delete a matter of moving children or
entries between siblings and recomputing separators.

``order`` is the maximum number of keys per node.  Non-root leaves hold
at least ``ceil(order / 2)`` keys; non-root internal nodes hold at
least ``ceil((order + 1) / 2) - 1`` keys (i.e. half the max children).
"""
from __future__ import annotations

import bisect
import math
import pickle


class _Leaf:
    __slots__ = ("keys", "values", "next")

    def __init__(self):
        self.keys: list = []
        self.values: list = []
        self.next: _Leaf | None = None


class _Internal:
    __slots__ = ("keys", "children")

    def __init__(self):
        self.keys: list = []
        self.children: list = []


class BPlusTree:
    def __init__(self, order: int = 32):
        if order < 3:
            raise ValueError("order must be at least 3")
        self.order = order
        self.min_keys = math.ceil(order / 2)            # leaf minimum
        self.min_internal_keys = math.ceil((order + 1) / 2) - 1
        self._root: _Leaf | _Internal = _Leaf()
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def __contains__(self, key) -> bool:
        return self.search(key) is not None

    @property
    def height(self) -> int:
        h, node = 1, self._root
        while isinstance(node, _Internal):
            node = node.children[0]
            h += 1
        return h

    # -- helpers --------------------------------------------------------
    def _min_keys(self, node) -> int:
        return self.min_keys if isinstance(node, _Leaf) \
            else self.min_internal_keys

    @staticmethod
    def _first_key(node):
        while isinstance(node, _Internal):
            node = node.children[0]
        return node.keys[0] if node.keys else None

    def _fix_separators(self, node: _Internal) -> None:
        node.keys = [self._first_key(c) for c in node.children[1:]]

    def _descend(self, key) -> _Leaf:
        node = self._root
        while isinstance(node, _Internal):
            node = node.children[bisect.bisect_right(node.keys, key)]
        return node

    # -- search / scan --------------------------------------------------
    def search(self, key, default=None):
        leaf = self._descend(key)
        i = bisect.bisect_left(leaf.keys, key)
        if i < len(leaf.keys) and leaf.keys[i] == key:
            return leaf.values[i]
        return default

    get = search

    def range_scan(self, lo=None, hi=None, *, include_hi: bool = True):
        """Yield ``(key, value)`` for ``lo <= key <= hi`` (None = unbounded)."""
        leaf = self._descend(lo) if lo is not None else self._leftmost()
        while leaf is not None:
            for k, v in zip(leaf.keys, leaf.values):
                if lo is not None and k < lo:
                    continue
                if hi is not None and (k > hi or (k == hi and not include_hi)):
                    return
                yield k, v
            leaf = leaf.next

    def _leftmost(self) -> _Leaf:
        node = self._root
        while isinstance(node, _Internal):
            node = node.children[0]
        return node

    def items(self):
        return self.range_scan()

    def keys(self):
        return (k for k, _ in self.range_scan())

    # -- insert ---------------------------------------------------------
    def insert(self, key, value) -> bool:
        """Insert or replace.  Returns True if the key is new."""
        is_new, new_node = self._insert(self._root, key, value)
        if new_node is not None:
            root = _Internal()
            root.children = [self._root, new_node]
            self._fix_separators(root)
            self._root = root
        if is_new:
            self._size += 1
        return is_new

    def _insert(self, node, key, value):
        """Return (is_new, split_sibling_or_None)."""
        if isinstance(node, _Leaf):
            i = bisect.bisect_left(node.keys, key)
            if i < len(node.keys) and node.keys[i] == key:
                node.values[i] = value
                return False, None
            node.keys.insert(i, key)
            node.values.insert(i, value)
            if len(node.keys) <= self.order:
                return True, None
            sibling = _Leaf()
            mid = (len(node.keys) + 1) // 2
            sibling.keys, node.keys = node.keys[mid:], node.keys[:mid]
            sibling.values, node.values = node.values[mid:], node.values[:mid]
            sibling.next, node.next = node.next, sibling
            return True, sibling
        idx = bisect.bisect_right(node.keys, key)
        is_new, sibling = self._insert(node.children[idx], key, value)
        if sibling is not None:
            node.children.insert(idx + 1, sibling)
        self._fix_separators(node)
        if len(node.keys) <= self.order:
            return is_new, None
        # Split: children divide as evenly as possible.
        right = _Internal()
        mid = len(node.children) // 2
        right.children, node.children = node.children[mid:], node.children[:mid]
        self._fix_separators(node)
        self._fix_separators(right)
        return is_new, right

    # -- delete ---------------------------------------------------------
    def delete(self, key) -> bool:
        deleted = self._delete(self._root, key)
        if not deleted:
            return False
        self._size -= 1
        # Collapse a root that has been reduced to a single child.
        while isinstance(self._root, _Internal) and len(self._root.children) == 1:
            self._root = self._root.children[0]
        return True

    def _delete(self, node, key) -> bool:
        if isinstance(node, _Leaf):
            i = bisect.bisect_left(node.keys, key)
            if i >= len(node.keys) or node.keys[i] != key:
                return False
            del node.keys[i], node.values[i]
            return True
        idx = bisect.bisect_right(node.keys, key)
        child = node.children[idx]
        if not self._delete(child, key):
            return False
        if len(child.keys) < self._min_keys(child):
            self._rebalance(node, idx)
        if node.children:
            self._fix_separators(node)
        return True

    def _rebalance(self, parent: _Internal, idx: int) -> None:
        """Fix an underfull child by borrowing from, or merging with, a sibling."""
        child = parent.children[idx]
        left = parent.children[idx - 1] if idx > 0 else None
        right = parent.children[idx + 1] if idx + 1 < len(parent.children) else None

        if left is not None and len(left.keys) > self._min_keys(left):
            self._borrow_from_left(left, child)
        elif right is not None and len(right.keys) > self._min_keys(right):
            self._borrow_from_right(child, right)
        elif left is not None:
            self._merge(left, child)
            del parent.children[idx]
        elif right is not None:
            self._merge(child, right)
            del parent.children[idx + 1]
        # else: only child of the root; the root-collapse in delete() handles it.
        for sibling in parent.children:
            if isinstance(sibling, _Internal):
                self._fix_separators(sibling)

    @staticmethod
    def _borrow_from_left(left, child) -> None:
        if isinstance(child, _Leaf):
            child.keys.insert(0, left.keys.pop())
            child.values.insert(0, left.values.pop())
        else:
            child.children.insert(0, left.children.pop())

    @staticmethod
    def _borrow_from_right(child, right) -> None:
        if isinstance(child, _Leaf):
            child.keys.append(right.keys.pop(0))
            child.values.append(right.values.pop(0))
        else:
            child.children.append(right.children.pop(0))

    def _merge(self, left, right) -> None:
        """Merge ``right`` into ``left`` (both leaves or both internal)."""
        if isinstance(left, _Leaf):
            left.keys += right.keys
            left.values += right.values
            left.next = right.next
        else:
            left.children += right.children
            self._fix_separators(left)

    # -- validation / persistence --------------------------------------
    def validate(self) -> bool:
        """Check occupancy, ordering, separators, and the leaf chain."""
        leaf_depths: list[int] = []

        def walk(node, depth, is_root):
            assert node.keys == sorted(node.keys), "keys out of order"
            if not is_root:
                assert len(node.keys) >= self._min_keys(node), "underfull node"
            assert len(node.keys) <= self.order, "overfull node"
            if isinstance(node, _Leaf):
                assert len(node.keys) == len(node.values)
                leaf_depths.append(depth)
                return list(node.keys)
            assert len(node.children) == len(node.keys) + 1
            all_keys = []
            for i, child in enumerate(node.children):
                child_keys = walk(child, depth + 1, False)
                if i > 0:
                    assert node.keys[i - 1] == child_keys[0], "bad separator"
                all_keys += child_keys
            assert all_keys == sorted(all_keys)
            return all_keys

        keys = walk(self._root, 0, True)
        assert len(set(leaf_depths)) <= 1, "leaves at differing depths"
        assert keys == sorted(set(keys)), "duplicate keys"
        assert len(keys) == self._size
        chained = [k for k, _ in self.range_scan()]
        assert chained == keys, "leaf chain does not match tree contents"
        return True

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({"order": self.order, "items": list(self.items())}, f)

    @classmethod
    def load(cls, path: str) -> "BPlusTree":
        with open(path, "rb") as f:
            payload = pickle.load(f)
        tree = cls(order=payload["order"])
        for k, v in payload["items"]:
            tree.insert(k, v)
        return tree
