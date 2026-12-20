"""Query optimizer lab: indexes, statistics, cost model, rewrites, EXPLAIN.

Honest scope: a self-contained, pure-stdlib teaching/lab implementation.
It models the real algorithms (B+-tree splits, bitmap AND/OR, histograms
+ MCVs, Selinger DP join ordering, predicate/projection pushdown,
seq/index/bitmap access-path costing) but it is not a production DBMS:
no persistence, no concurrency, no buffer pool, and EXPLAIN ANALYZE runs
a simple materialising executor over in-memory row dicts.
"""
from .cost import Cost, CostModel
from .explain import (execute, explain, explain_analyze, explain_dict,
                      explain_json)
from .indexes import (Bitmap, BitmapIndex, BTreeIndex, CompositeIndex,
                      DuplicateKeyError, HashIndex, UnsupportedOperation)
from .optimizer import Optimizer, simplify_expr
from .plan import (Aggregate, And, BitmapScan, Column, Compare, Filter,
                   InList, IndexScan, IsNull, Join, Limit, Literal, Not, Or,
                   PlanNode, Project, SeqScan, Sort, combine_and, conjuncts,
                   tables_in)
from .statistics import (CardinalityEstimator, ColumnStats, Histogram,
                         HyperLogLog, IndexInfo, TableStats)

__all__ = [
    "Aggregate", "And", "Bitmap", "BitmapIndex", "BitmapScan", "BTreeIndex",
    "CardinalityEstimator", "Column", "ColumnStats", "Compare",
    "CompositeIndex", "Cost", "CostModel", "DuplicateKeyError", "Filter",
    "HashIndex", "Histogram", "HyperLogLog", "InList", "IndexInfo",
    "IndexScan", "IsNull", "Join", "Limit", "Literal", "Not", "Optimizer",
    "Or", "PlanNode", "Project", "SeqScan", "Sort", "TableStats",
    "UnsupportedOperation", "combine_and", "conjuncts", "execute", "explain",
    "explain_analyze", "explain_dict", "explain_json", "simplify_expr",
    "tables_in",
]
