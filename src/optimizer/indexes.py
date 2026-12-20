"""Standalone index structures: B+-tree, hash, bitmap and composite.

Pure standard library.  Every index maps a key to a collection of row ids
(``int`` by convention, but any hashable id works for hash/bitmap; the
B-tree only requires orderable keys).  Duplicate keys are supported unless
``unique=True``.

The B-tree is implemented as a B+-tree: internal nodes hold separator keys
only, all (key, row-id) pairs live in leaves, and leaves are linked in key
order so range scans are a leaf walk.  Deleting a key from a leaf leaves
separator copies in internal nodes, which remain valid routing keys, so
search stays correct without merge/borrow rebalancing; nodes may become
under-full after many deletes (``rebuild()`` compacts).
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Optional


class DuplicateKeyError(KeyError):
    """Raised when inserting a duplicate key into a unique index."""


class UnsupportedOperation(Exception):
    """Raised e.g. for a range scan on a hash index."""


# --------------------------------------------------------------------------
# B+-tree index
# --------------------------------------------------------------------------
@dataclass
class _Leaf:
    keys: list = field(default_factory=list)          # sorted unique keys
    values: list = field(default_factory=list)        # parallel list[list[row_id]]
    next: Optional["_Leaf"] = None
    is_leaf: bool = True


@dataclass
class _Internal:
    keys: list = field(default_factory=list)          # separators: keys[i] <= subtree i+1
    children: list = field(default_factory=list)
    is_leaf: bool = False


class BTreeIndex:
    """B+-tree index. ``order`` = maximum keys per node (>= 3)."""

    index_type = "btree"

    def __init__(self, order: int = 32, unique: bool = False, name: str = ""):
        if order < 3:
            raise ValueError("order must be >= 3")
        self.order = order
        self.unique = unique
        self.name = name
        self._root: Any = _Leaf()
        self._size = 0          # number of (key,row_id) entries
        self._distinct = 0

    # -- introspection ----------------------------------------------------
    def __len__(self) -> int:
        return self._size

    def __contains__(self, key) -> bool:
        return bool(self.search(key))

    @property
    def distinct_keys(self) -> int:
        return self._distinct

    @property
    def height(self) -> int:
        h, node = 1, self._root
        while not node.is_leaf:
            node = node.children[0]
            h += 1
        return h

    def node_count(self) -> int:
        count, stack = 0, [self._root]
        while stack:
            node = stack.pop()
            count += 1
            if not node.is_leaf:
                stack.extend(node.children)
        return count

    def stats(self) -> dict:
        return {"type": self.index_type, "name": self.name, "entries": self._size,
                "distinct_keys": self._distinct, "height": self.height,
                "nodes": self.node_count(), "order": self.order,
                "unique": self.unique}

    # -- search -------------------------------------------------------------
    def _find_leaf(self, key) -> _Leaf:
        node = self._root
        while not node.is_leaf:
            # first separator > key routes left of it
            i = bisect.bisect_right(node.keys, key)
            node = node.children[i]
        return node

    def _leftmost_leaf(self) -> _Leaf:
        node = self._root
        while not node.is_leaf:
            node = node.children[0]
        return node

    def search(self, key) -> list:
        """Row ids for exactly ``key`` (empty list if absent)."""
        leaf = self._find_leaf(key)
        i = bisect.bisect_left(leaf.keys, key)
        if i < len(leaf.keys) and leaf.keys[i] == key:
            return list(leaf.values[i])
        return []

    def range_search(self, lo=None, hi=None, lo_inclusive: bool = True,
                     hi_inclusive: bool = True) -> list:
        """All (key, row_id) pairs with lo <= key <= hi (bounds optional)."""
        out = []
        leaf = self._leftmost_leaf() if lo is None else self._find_leaf(lo)
        while leaf is not None:
            for k, vals in zip(leaf.keys, leaf.values):
                if lo is not None and (k < lo or (k == lo and not lo_inclusive)):
                    continue
                if hi is not None and (k > hi or (k == hi and not hi_inclusive)):
                    return out
                out.extend((k, v) for v in vals)
            leaf = leaf.next
        return out

    def items(self) -> Iterator:
        """Iterate (key, row_id) in key order."""
        leaf = self._leftmost_leaf()
        while leaf is not None:
            for k, vals in zip(leaf.keys, leaf.values):
                for v in vals:
                    yield k, v
            leaf = leaf.next

    def keys(self) -> list:
        out, leaf = [], self._leftmost_leaf()
        while leaf is not None:
            out.extend(leaf.keys)
            leaf = leaf.next
        return out

    def min_key(self):
        leaf = self._leftmost_leaf()
        return leaf.keys[0] if leaf.keys else None

    def max_key(self):
        leaf = self._leftmost_leaf()
        last = None
        while leaf is not None:
            if leaf.keys:
                last = leaf.keys[-1]
            leaf = leaf.next
        return last

    # -- mutation -----------------------------------------------------------
    def insert(self, key, row_id) -> None:
        if key is None:
            raise ValueError("NULL keys are not indexed")
        split = self._insert(self._root, key, row_id)
        if split is not None:
            sep, right = split
            self._root = _Internal(keys=[sep], children=[self._root, right])

    def _insert(self, node, key, row_id):
        """Insert below ``node``; return (separator, new_right) on split."""
        if node.is_leaf:
            i = bisect.bisect_left(node.keys, key)
            if i < len(node.keys) and node.keys[i] == key:
                if self.unique:
                    raise DuplicateKeyError(repr(key))
                if row_id not in node.values[i]:
                    node.values[i].append(row_id)
                    self._size += 1
                return None
            node.keys.insert(i, key)
            node.values.insert(i, [row_id])
            self._size += 1
            self._distinct += 1
            if len(node.keys) <= self.order:
                return None
            mid = (len(node.keys) + 1) // 2
            right = _Leaf(keys=node.keys[mid:], values=node.values[mid:],
                          next=node.next)
            node.keys, node.values, node.next = node.keys[:mid], node.values[:mid], right
            return right.keys[0], right
        i = bisect.bisect_right(node.keys, key)
        split = self._insert(node.children[i], key, row_id)
        if split is None:
            return None
        sep, right = split
        node.keys.insert(i, sep)
        node.children.insert(i + 1, right)
        if len(node.keys) <= self.order:
            return None
        mid = len(node.keys) // 2
        promoted = node.keys[mid]
        new_right = _Internal(keys=node.keys[mid + 1:],
                              children=node.children[mid + 1:])
        node.keys, node.children = node.keys[:mid], node.children[:mid + 1]
        return promoted, new_right

    def delete(self, key, row_id=None) -> bool:
        """Delete one row_id, or the whole key when row_id is None."""
        leaf = self._find_leaf(key)
        i = bisect.bisect_left(leaf.keys, key)
        if i >= len(leaf.keys) or leaf.keys[i] != key:
            return False
        if row_id is None:
            self._size -= len(leaf.values[i])
            del leaf.keys[i], leaf.values[i]
            self._distinct -= 1
            return True
        if row_id not in leaf.values[i]:
            return False
        leaf.values[i].remove(row_id)
        self._size -= 1
        if not leaf.values[i]:
            del leaf.keys[i], leaf.values[i]
            self._distinct -= 1
        return True

    def bulk_load(self, pairs: Iterable) -> None:
        for k, v in pairs:
            self.insert(k, v)

    def rebuild(self) -> None:
        """Compact after many deletes (drops under-full nodes)."""
        pairs = list(self.items())
        self._root, self._size, self._distinct = _Leaf(), 0, 0
        self.bulk_load(pairs)

    def clear(self) -> None:
        self._root, self._size, self._distinct = _Leaf(), 0, 0


# --------------------------------------------------------------------------
# Hash index
# --------------------------------------------------------------------------
class HashIndex:
    """Chained hash index with power-of-two growth. Equality lookups only."""

    index_type = "hash"

    def __init__(self, initial_buckets: int = 16, unique: bool = False,
                 name: str = "", max_load: float = 0.75):
        if initial_buckets < 1:
            raise ValueError("initial_buckets must be >= 1")
        n = 1
        while n < initial_buckets:
            n <<= 1
        self._buckets: list[list] = [[] for _ in range(n)]  # entries [key, [row_ids]]
        self.unique = unique
        self.name = name
        self.max_load = max_load
        self._size = 0
        self._distinct = 0

    def __len__(self) -> int:
        return self._size

    def __contains__(self, key) -> bool:
        return bool(self.search(key))

    @property
    def distinct_keys(self) -> int:
        return self._distinct

    @property
    def bucket_count(self) -> int:
        return len(self._buckets)

    @property
    def load_factor(self) -> float:
        return self._distinct / len(self._buckets)

    def _bucket(self, key) -> list:
        return self._buckets[hash(key) & (len(self._buckets) - 1)]

    def search(self, key) -> list:
        for k, vals in self._bucket(key):
            if k == key:
                return list(vals)
        return []

    def range_search(self, lo=None, hi=None, **kw):
        raise UnsupportedOperation("hash index does not support range scans")

    def insert(self, key, row_id) -> None:
        if key is None:
            raise ValueError("NULL keys are not indexed")
        bucket = self._bucket(key)
        for entry in bucket:
            if entry[0] == key:
                if self.unique:
                    raise DuplicateKeyError(repr(key))
                if row_id not in entry[1]:
                    entry[1].append(row_id)
                    self._size += 1
                return
        bucket.append([key, [row_id]])
        self._size += 1
        self._distinct += 1
        if self.load_factor > self.max_load:
            self._resize(len(self._buckets) * 2)

    def _resize(self, n: int) -> None:
        old = [e for b in self._buckets for e in b]
        self._buckets = [[] for _ in range(n)]
        for entry in old:
            self._bucket(entry[0]).append(entry)

    def delete(self, key, row_id=None) -> bool:
        bucket = self._bucket(key)
        for i, entry in enumerate(bucket):
            if entry[0] != key:
                continue
            if row_id is None:
                self._size -= len(entry[1])
                del bucket[i]
                self._distinct -= 1
                return True
            if row_id not in entry[1]:
                return False
            entry[1].remove(row_id)
            self._size -= 1
            if not entry[1]:
                del bucket[i]
                self._distinct -= 1
            return True
        return False

    def bulk_load(self, pairs: Iterable) -> None:
        for k, v in pairs:
            self.insert(k, v)

    def stats(self) -> dict:
        chains = [len(b) for b in self._buckets]
        return {"type": self.index_type, "name": self.name, "entries": self._size,
                "distinct_keys": self._distinct, "buckets": len(self._buckets),
                "load_factor": round(self.load_factor, 4),
                "max_chain": max(chains, default=0),
                "empty_buckets": chains.count(0), "unique": self.unique}


# --------------------------------------------------------------------------
# Bitmap index
# --------------------------------------------------------------------------
class Bitmap:
    """A bitset over row ids backed by a Python int (word-parallel ops)."""

    __slots__ = ("bits",)

    def __init__(self, bits: int = 0):
        self.bits = bits

    def set(self, row_id: int) -> None:
        self.bits |= 1 << row_id

    def clear(self, row_id: int) -> None:
        self.bits &= ~(1 << row_id)

    def __contains__(self, row_id: int) -> bool:
        return bool(self.bits >> row_id & 1)

    def __len__(self) -> int:
        return self.bits.bit_count()

    def __and__(self, other: "Bitmap") -> "Bitmap":
        return Bitmap(self.bits & other.bits)

    def __or__(self, other: "Bitmap") -> "Bitmap":
        return Bitmap(self.bits | other.bits)

    def __xor__(self, other: "Bitmap") -> "Bitmap":
        return Bitmap(self.bits ^ other.bits)

    def negate(self, universe_rows: int) -> "Bitmap":
        return Bitmap(~self.bits & ((1 << universe_rows) - 1))

    def row_ids(self) -> list:
        out, bits = [], self.bits
        while bits:
            low = bits & -bits
            out.append(low.bit_length() - 1)
            bits ^= low
        return out

    def __eq__(self, other) -> bool:
        return isinstance(other, Bitmap) and self.bits == other.bits

    def __repr__(self) -> str:
        return f"Bitmap({self.row_ids()!r})"


class BitmapIndex:
    """One bitmap per distinct value; ideal for low-cardinality columns.

    Boolean combinations (AND/OR/NOT across values, or across several
    bitmap indexes on the same table) are single big-int operations.
    """

    index_type = "bitmap"

    def __init__(self, name: str = ""):
        self.name = name
        self._bitmaps: dict[Any, Bitmap] = {}
        self._size = 0
        self._max_row = -1

    def __len__(self) -> int:
        return self._size

    def __contains__(self, key) -> bool:
        return key in self._bitmaps and len(self._bitmaps[key]) > 0

    @property
    def distinct_keys(self) -> int:
        return sum(1 for b in self._bitmaps.values() if len(b))

    def insert(self, key, row_id: int) -> None:
        if key is None:
            raise ValueError("NULL keys are not indexed")
        if row_id < 0:
            raise ValueError("bitmap row ids must be >= 0")
        bm = self._bitmaps.setdefault(key, Bitmap())
        if row_id not in bm:
            bm.set(row_id)
            self._size += 1
            self._max_row = max(self._max_row, row_id)

    def delete(self, key, row_id: int = None) -> bool:
        bm = self._bitmaps.get(key)
        if bm is None:
            return False
        if row_id is None:
            self._size -= len(bm)
            del self._bitmaps[key]
            return True
        if row_id not in bm:
            return False
        bm.clear(row_id)
        self._size -= 1
        if len(bm) == 0:
            del self._bitmaps[key]
        return True

    def bitmap_for(self, key) -> Bitmap:
        bm = self._bitmaps.get(key)
        return Bitmap(bm.bits) if bm else Bitmap()

    def search(self, key) -> list:
        return self.bitmap_for(key).row_ids()

    def search_in(self, keys: Iterable) -> list:
        """OR of several values (SQL ``IN``)."""
        acc = Bitmap()
        for k in keys:
            acc = acc | self.bitmap_for(k)
        return acc.row_ids()

    def search_not(self, key, universe_rows: Optional[int] = None) -> list:
        n = universe_rows if universe_rows is not None else self._max_row + 1
        return self.bitmap_for(key).negate(n).row_ids()

    def range_search(self, lo=None, hi=None, lo_inclusive=True,
                     hi_inclusive=True) -> list:
        """OR the bitmaps of every value in range (fine when cardinality low)."""
        acc = Bitmap()
        for k, bm in self._bitmaps.items():
            if lo is not None and (k < lo or (k == lo and not lo_inclusive)):
                continue
            if hi is not None and (k > hi or (k == hi and not hi_inclusive)):
                continue
            acc = acc | bm
        return sorted(acc.row_ids())

    @staticmethod
    def combine(bitmaps: Iterable[Bitmap], op: str = "and") -> list:
        """Combine bitmaps from different indexes (bitmap AND/OR scan)."""
        bitmaps = list(bitmaps)
        if not bitmaps:
            return []
        acc = bitmaps[0]
        for bm in bitmaps[1:]:
            acc = acc & bm if op == "and" else acc | bm
        return acc.row_ids()

    def bulk_load(self, pairs: Iterable) -> None:
        for k, v in pairs:
            self.insert(k, v)

    def stats(self) -> dict:
        return {"type": self.index_type, "name": self.name, "entries": self._size,
                "distinct_keys": self.distinct_keys,
                "bytes_estimate": sum((b.bits.bit_length() + 7) // 8
                                      for b in self._bitmaps.values())}


# --------------------------------------------------------------------------
# Composite (multi-column) index
# --------------------------------------------------------------------------
class CompositeIndex:
    """Multi-column B+-tree index over tuple keys, in column order.

    Usable for equality on any leading prefix, optionally followed by a
    range on the next column -- the classic leftmost-prefix rule.  A
    predicate on a non-leading column alone cannot use this index.
    """

    index_type = "composite"

    def __init__(self, columns: list, order: int = 32, unique: bool = False,
                 name: str = ""):
        if not columns:
            raise ValueError("composite index needs at least one column")
        self.columns = list(columns)
        self.name = name or "_".join(columns) + "_idx"
        self._tree = BTreeIndex(order=order, unique=unique, name=self.name)

    def __len__(self) -> int:
        return len(self._tree)

    @property
    def distinct_keys(self) -> int:
        return self._tree.distinct_keys

    def _key(self, values) -> tuple:
        if isinstance(values, dict):
            values = tuple(values[c] for c in self.columns)
        values = tuple(values)
        if len(values) != len(self.columns):
            raise ValueError(f"expected {len(self.columns)} values, got {len(values)}")
        if any(v is None for v in values):
            raise ValueError("NULL keys are not indexed")
        return values

    def insert(self, values, row_id) -> None:
        self._tree.insert(self._key(values), row_id)

    def delete(self, values, row_id=None) -> bool:
        return self._tree.delete(self._key(values), row_id)

    def search(self, values) -> list:
        """Exact match on all columns."""
        return self._tree.search(self._key(values))

    def usable_prefix(self, predicate_columns: Iterable) -> int:
        """Length of the leading prefix covered by equality predicates."""
        have = set(predicate_columns)
        n = 0
        for col in self.columns:
            if col not in have:
                break
            n += 1
        return n

    def prefix_search(self, prefix_values, range_lo=None, range_hi=None) -> list:
        """Equality on a leading prefix (+ optional range on the next column).

        Returns row ids.  ``prefix_values`` may be a tuple in column order
        or a dict {column: value} covering a leading prefix.
        """
        if isinstance(prefix_values, dict):
            prefix = []
            for col in self.columns:
                if col not in prefix_values:
                    break
                prefix.append(prefix_values[col])
            prefix = tuple(prefix)
        else:
            prefix = tuple(prefix_values)
        if not prefix:
            raise ValueError("prefix_search needs at least the leading column")
        if len(prefix) > len(self.columns):
            raise ValueError("prefix longer than index")
        rest = len(self.columns) - len(prefix)
        # Sentinels that sort before/after any real value of the next column:
        # build bounds with a wrapper via tuple comparison tricks.  We scan
        # from the smallest possible extension and stop past the prefix.
        lo_key = prefix + tuple(_MinValue() for _ in range(rest))
        out = []
        for key, row_id in self._tree.range_search(lo=lo_key):
            if key[:len(prefix)] != prefix:
                break
            if rest and (range_lo is not None or range_hi is not None):
                nxt = key[len(prefix)]
                if range_lo is not None and nxt < range_lo:
                    continue
                if range_hi is not None and nxt > range_hi:
                    break
            out.append(row_id)
        return out

    def range_search(self, lo=None, hi=None, **kw) -> list:
        lo = self._key(lo) if lo is not None else None
        hi = self._key(hi) if hi is not None else None
        return self._tree.range_search(lo=lo, hi=hi, **kw)

    def bulk_load(self, pairs: Iterable) -> None:
        for values, row_id in pairs:
            self.insert(values, row_id)

    def stats(self) -> dict:
        s = self._tree.stats()
        s.update(type=self.index_type, columns=list(self.columns))
        return s


class _MinValue:
    """Sorts before everything (for composite prefix lower bounds)."""

    def __lt__(self, other): return not isinstance(other, _MinValue)
    def __le__(self, other): return True
    def __gt__(self, other): return False
    def __ge__(self, other): return isinstance(other, _MinValue)
    def __eq__(self, other): return isinstance(other, _MinValue)
    def __hash__(self): return hash(_MinValue)
