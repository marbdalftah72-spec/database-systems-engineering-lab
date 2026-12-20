"""Rule-based rewrites + cost-based choices.

Pipeline (``Optimizer.optimize``):
  1. constant folding / boolean simplification
  2. predicate pushdown (filters towards scans, respecting outer joins)
  3. projection pushdown (only needed columns out of scans/joins)
  4. join reordering (Selinger-style DP over subsets, greedy if huge)
  5. access-path selection (seq vs index vs bitmap scan, by cost)
  6. sort elimination via an ordered index scan
  7. bottom-up row/cost estimation annotating every node
"""
from __future__ import annotations

import itertools
from typing import Optional

from .cost import Cost, CostModel
from .plan import (Aggregate, And, BitmapScan, Column, Compare, Filter,
                   IndexScan, Join, Limit, Literal, Not, Or, PlanNode,
                   Project, SeqScan, Sort, combine_and, conjuncts, tables_in)
from .statistics import CardinalityEstimator, clamp_rows

MAX_DP_RELATIONS = 10


class Optimizer:
    def __init__(self, catalog: dict, cost_model: Optional[CostModel] = None):
        self.catalog = catalog                    # table name -> TableStats
        self.cost = cost_model or CostModel()
        self.estimator = CardinalityEstimator(catalog)

    # ------------------------------------------------------------------
    def optimize(self, plan: PlanNode) -> PlanNode:
        plan = plan.clone()
        plan = self._map_exprs(plan, simplify_expr)
        plan = self.predicate_pushdown(plan)
        plan = self.projection_pushdown(plan)
        plan = self.reorder_joins(plan)
        plan = self.choose_access_paths(plan)
        plan = self.sort_elimination(plan)
        self.estimate(plan)
        return plan

    def _map_exprs(self, node, fn):
        for attr in ("predicate", "condition", "index_cond", "having"):
            expr = getattr(node, attr, None)
            if expr is not None:
                setattr(node, attr, fn(expr))
        node.children = [self._map_exprs(c, fn) for c in node.children]
        return node

    # ------------------------------------------------------------------
    # Column ownership helpers
    # ------------------------------------------------------------------
    def column_tables(self, column: Column, candidate_tables=None) -> set:
        if column.table:
            return {column.table}
        owners = {t for t, stats in self.catalog.items()
                  if column.name in stats.columns}
        if candidate_tables is not None:
            owners &= set(candidate_tables)
        return owners

    def expr_tables(self, expr, candidate_tables=None) -> Optional[set]:
        """Tables an expression references; None if any column is ambiguous
        or unknown among the candidates."""
        tables: set = set()
        for col in expr._column_nodes():
            owners = self.column_tables(col, candidate_tables)
            if len(owners) != 1:
                return None
            tables |= owners
        return tables

    # ------------------------------------------------------------------
    # Predicate pushdown
    # ------------------------------------------------------------------
    def predicate_pushdown(self, node: PlanNode) -> PlanNode:
        node.children = [self.predicate_pushdown(c) for c in node.children]
        if not isinstance(node, Filter) or node.predicate is None:
            return node
        child = node.children[0]
        parts = conjuncts(node.predicate)

        if isinstance(child, (SeqScan, IndexScan, BitmapScan)):
            existing = conjuncts(child.predicate)
            child.predicate = combine_and(existing + parts)
            return child
        if isinstance(child, Filter):
            child.predicate = combine_and(conjuncts(child.predicate) + parts)
            return child
        if isinstance(child, Project):
            # Safe only if every referenced column survives the projection.
            if all(p.columns() <= set(child.columns) for p in parts):
                child.children[0] = self.predicate_pushdown(
                    Filter(children=child.children, predicate=node.predicate))
                return child
            return node
        if isinstance(child, Sort):
            child.children[0] = self.predicate_pushdown(
                Filter(children=child.children, predicate=node.predicate))
            return child
        if isinstance(child, Aggregate):
            pushable = [p for p in parts if p.columns() <= set(child.group_by)]
            rest = [p for p in parts if p not in pushable]
            if pushable:
                child.children[0] = self.predicate_pushdown(Filter(
                    children=child.children, predicate=combine_and(pushable)))
            if rest:
                # Remaining predicates on aggregates become HAVING.
                child.having = combine_and(conjuncts(child.having) + rest)
                return child
            return child
        if isinstance(child, Join):
            return self._push_into_join(node, child, parts)
        # Limit and anything else: pushing below would change semantics.
        return node

    def _push_into_join(self, filt: Filter, join: Join, parts: list) -> PlanNode:
        left_tables, right_tables = tables_in(join.left), tables_in(join.right)
        # Which side may receive a pushed predicate without changing
        # semantics?  Never the nullable side of an outer join.
        can_left = join.join_type in ("inner", "cross", "left")
        can_right = join.join_type in ("inner", "cross", "right")
        left_parts, right_parts, join_parts, keep = [], [], [], []
        for part in parts:
            tables = self.expr_tables(part, left_tables | right_tables)
            if tables is not None and tables and tables <= left_tables and can_left:
                left_parts.append(part)
            elif tables is not None and tables and tables <= right_tables and can_right:
                right_parts.append(part)
            elif (tables is not None and tables
                  and join.join_type in ("inner", "cross")
                  and tables & left_tables and tables & right_tables):
                join_parts.append(part)          # becomes join condition
            elif tables is not None and not tables:
                keep.append(part)                # constant: keep above
            else:
                keep.append(part)
        if left_parts:
            join.children[0] = self.predicate_pushdown(Filter(
                children=[join.left], predicate=combine_and(left_parts)))
        if right_parts:
            join.children[1] = self.predicate_pushdown(Filter(
                children=[join.right], predicate=combine_and(right_parts)))
        if join_parts:
            join.condition = combine_and(conjuncts(join.condition) + join_parts)
            if join.join_type == "cross":
                join.join_type = "inner"
        if keep:
            filt.predicate = combine_and(keep)
            filt.children = [join]
            return filt
        return join

    # ------------------------------------------------------------------
    # Projection pushdown
    # ------------------------------------------------------------------
    def projection_pushdown(self, node: PlanNode) -> PlanNode:
        if isinstance(node, Project):
            child = node.children[0]
            if isinstance(child, Project):
                merged = Project(children=child.children, columns=node.columns)
                return self.projection_pushdown(merged)
            if isinstance(child, (SeqScan, IndexScan, BitmapScan)):
                child.columns = list(node.columns)
                return child
            if isinstance(child, Filter):
                needed = list(dict.fromkeys(
                    list(node.columns) + sorted(child.predicate.columns())
                    )) if child.predicate else list(node.columns)
                child.children[0] = self.projection_pushdown(
                    Project(children=child.children, columns=needed))
                node.children = [child]
                return node
            if isinstance(child, Sort):
                needed = list(dict.fromkeys(list(node.columns) + list(child.keys)))
                child.children[0] = self.projection_pushdown(
                    Project(children=child.children, columns=needed))
                node.children = [child]
                return node
            if isinstance(child, Limit):
                child.children[0] = self.projection_pushdown(
                    Project(children=child.children, columns=list(node.columns)))
                node.children = [child]
                return node
            if isinstance(child, Join):
                self._project_join_sides(node, child)
                return node
            node.children = [self.projection_pushdown(child)]
            return node
        node.children = [self.projection_pushdown(c) for c in node.children]
        return node

    def _project_join_sides(self, project: Project, join: Join) -> None:
        sides = [tables_in(join.left), tables_in(join.right)]
        needed: list[set] = [set(), set()]

        def assign(column_name: str, table_hint=None) -> bool:
            col = Column(column_name.split(".")[-1],
                         table_hint or (column_name.split(".")[0]
                                        if "." in column_name else None))
            owners = self.column_tables(col, sides[0] | sides[1])
            if len(owners) != 1:
                return False
            needed[0 if owners <= sides[0] else 1].add(col.name)
            return True

        for name in project.columns:
            if not assign(name):
                return                    # ambiguous: leave join untouched
        if join.condition is not None:
            for col in join.condition._column_nodes():
                if not assign(col.name, col.table):
                    return
        for i in (0, 1):
            if needed[i]:
                join.children[i] = self.projection_pushdown(Project(
                    children=[join.children[i]], columns=sorted(needed[i])))

    # ------------------------------------------------------------------
    # Join reordering (DP over subsets)
    # ------------------------------------------------------------------
    def reorder_joins(self, node: PlanNode) -> PlanNode:
        if isinstance(node, Join) and node.join_type in ("inner", "cross"):
            relations, conditions = [], []
            self._flatten_join(node, relations, conditions)
            if len(relations) >= 3:
                relations = [self.reorder_joins(r) for r in relations]
                return self._dp_join_order(relations, conditions)
            node.children = [self.reorder_joins(c) for c in node.children]
            return node
        node.children = [self.reorder_joins(c) for c in node.children]
        return node

    def _flatten_join(self, node, relations, conditions):
        if isinstance(node, Join) and node.join_type in ("inner", "cross"):
            self._flatten_join(node.left, relations, conditions)
            self._flatten_join(node.right, relations, conditions)
            conditions.extend(conjuncts(node.condition))
        else:
            relations.append(node)

    def _condition_tables(self, cond, relation_tables: list) -> Optional[set]:
        """Indices of relations a condition references (None if unknown)."""
        all_tables = set().union(*relation_tables) if relation_tables else set()
        tables = self.expr_tables(cond, all_tables)
        if tables is None:
            return None
        return {i for i, rt in enumerate(relation_tables) if rt & tables}

    def _join_rows_estimate(self, left_rows, right_rows, conditions,
                            relation_tables=None) -> float:
        rows = left_rows * right_rows
        for cond in conditions:
            if (isinstance(cond, Compare) and cond.op == "="
                    and isinstance(cond.left, Column)
                    and isinstance(cond.right, Column)):
                rows /= max(1, self._ndistinct(cond.left),
                            self._ndistinct(cond.right))
            else:
                rows *= 0.1
        return clamp_rows(rows)

    def _ndistinct(self, column: Column) -> int:
        owners = self.column_tables(column)
        best = 1
        for t in owners:
            best = max(best, self.catalog[t].column(column.name).ndistinct)
        return best

    def _make_join(self, left, right, conditions, relation_tables=None) -> Join:
        left_cost, right_cost = self.estimate(left), self.estimate(right)
        out_rows = self._join_rows_estimate(
            left_cost.rows, right_cost.rows, conditions, relation_tables)
        has_equi = any(isinstance(c, Compare) and c.op == "="
                       and isinstance(c.left, Column)
                       and isinstance(c.right, Column) for c in conditions)
        algorithm, cost, swapped = self.cost.best_join(
            left_cost, right_cost, out_rows, has_equi_condition=has_equi)
        children = [right, left] if swapped else [left, right]
        join = Join(children=children,
                    join_type="inner" if conditions else "cross",
                    condition=combine_and(conditions), algorithm=algorithm)
        join.est_rows, join.est_cost = out_rows, cost.total
        join.startup_cost = cost.startup
        return join

    def _dp_join_order(self, relations: list, conditions: list) -> PlanNode:
        n = len(relations)
        if n > MAX_DP_RELATIONS:
            return self._greedy_join_order(relations, conditions)
        relation_tables = [tables_in(r) for r in relations]
        cond_rels = [self._condition_tables(c, relation_tables)
                     for c in conditions]
        # dp[mask] = (total_cost, plan, rows)
        dp: dict[int, tuple] = {}
        for i, rel in enumerate(relations):
            c = self.estimate(rel)
            dp[1 << i] = (c.total, rel, c.rows)
        for size in range(2, n + 1):
            for combo in itertools.combinations(range(n), size):
                mask = sum(1 << i for i in combo)
                lowest = combo[0]
                best = None
                # Proper submasks containing the lowest bit (avoid mirrors).
                sub = (mask - 1) & mask
                while sub:
                    other = mask ^ sub
                    if other and (sub >> lowest) & 1:
                        crossing = [c for c, rels in zip(conditions, cond_rels)
                                    if rels is not None
                                    and rels & {i for i in combo if (sub >> i) & 1}
                                    and rels & {i for i in combo if (other >> i) & 1}
                                    and rels <= set(combo)]
                        left = dp[sub][1].clone()
                        right = dp[other][1].clone()
                        join = self._make_join(left, right, crossing,
                                               relation_tables)
                        if best is None or join.est_cost < best[0]:
                            best = (join.est_cost, join, join.est_rows)
                    sub = (sub - 1) & mask
                dp[mask] = best
        plan = dp[(1 << n) - 1][1]
        # Conditions whose tables could not be resolved ride on top as a
        # filter so semantics are never lost.
        unresolved = [c for c, rels in zip(conditions, cond_rels) if rels is None]
        if unresolved:
            plan = Filter(children=[plan], predicate=combine_and(unresolved))
        return plan

    def _greedy_join_order(self, relations: list, conditions: list) -> PlanNode:
        relation_tables = [tables_in(r) for r in relations]
        cond_rels = [self._condition_tables(c, relation_tables)
                     for c in conditions]
        # state: list of (plan, frozenset of relation indices)
        state = [(rel, frozenset([i])) for i, rel in enumerate(relations)]
        used: set = set()
        while len(state) > 1:
            best = None
            for a, b in itertools.combinations(range(len(state)), 2):
                crossing_idx = [j for j, rels in enumerate(cond_rels)
                                if rels is not None and j not in used
                                and rels & state[a][1] and rels & state[b][1]
                                and rels <= (state[a][1] | state[b][1])]
                crossing = [conditions[j] for j in crossing_idx]
                join = self._make_join(state[a][0].clone(), state[b][0].clone(),
                                       crossing, relation_tables)
                # Prefer connected joins; among those, cheapest.
                key = (0 if crossing else 1, join.est_cost)
                if best is None or key < best[0]:
                    best = (key, a, b, join, crossing_idx)
            _, a, b, join, crossing_idx = best
            used.update(crossing_idx)
            merged = (join, state[a][1] | state[b][1])
            state = [s for i, s in enumerate(state) if i not in (a, b)] + [merged]
        plan = state[0][0]
        leftover = [conditions[j] for j in range(len(conditions))
                    if j not in used]
        if leftover:
            plan = Filter(children=[plan], predicate=combine_and(leftover))
        return plan

    # ------------------------------------------------------------------
    # Access-path selection
    # ------------------------------------------------------------------
    def choose_access_paths(self, node: PlanNode) -> PlanNode:
        node.children = [self.choose_access_paths(c) for c in node.children]
        if not isinstance(node, SeqScan) or node.predicate is None:
            return node
        stats = self.catalog.get(node.table)
        if stats is None or not stats.indexes:
            return node
        parts = conjuncts(node.predicate)
        seq_cost = self.cost.seq_scan(stats.page_count, stats.row_count,
                                      predicate_ops=len(parts))
        best_node, best_cost = node, seq_cost.total

        for index in stats.indexes:
            used, matched_sel = self._index_usable(index, parts, node.table)
            if not used:
                continue
            matched = max(1.0, stats.row_count * matched_sel)
            residual = [p for p in parts if p not in used]
            index_only = bool(node.columns) and set(node.columns) <= set(index.columns)
            candidates = []
            if index.index_type != "bitmap":
                candidates.append(("index", self.cost.index_scan(
                    stats.row_count, stats.page_count, matched,
                    index_only=index_only)))
            if index.index_type in ("btree", "bitmap", "composite") and matched >= 32:
                candidates.append(("bitmap", self.cost.bitmap_scan(
                    stats.row_count, stats.page_count, matched)))
            for kind, cost in candidates:
                # Residual filter CPU on matched rows.
                total = cost.total + matched * len(residual) \
                    * self.cost.cpu_operator_cost
                if total < best_cost:
                    best_cost = total
                    common = dict(table=node.table, index_name=index.name,
                                  index_cond=combine_and(used),
                                  predicate=combine_and(residual),
                                  columns=node.columns)
                    best_node = (IndexScan(index_type=index.index_type,
                                           index_only=index_only, **common)
                                 if kind == "index" else BitmapScan(**common))
        return best_node

    def _index_usable(self, index, parts: list, table: str):
        """Conjuncts usable by ``index`` (leftmost-prefix rule) + selectivity."""
        used, selectivity = [], 1.0
        stats = self.catalog[table]
        for pos, column in enumerate(index.columns):
            eq = next((p for p in parts if self._is_col_literal(p, column, "=")),
                      None)
            in_list = next((p for p in parts
                            if type(p).__name__ == "InList"
                            and p.column.name == column and not p.negated), None)
            if eq is not None:
                used.append(eq)
                selectivity *= self.estimator.selectivity(eq, table)
                continue
            if in_list is not None and index.index_type != "hash":
                used.append(in_list)
                selectivity *= self.estimator.selectivity(in_list, table)
                continue
            # No equality on this column: a range here ends the usable
            # prefix (and hash indexes cannot use ranges at all).
            if index.index_type != "hash":
                ranges = [p for p in parts
                          if self._is_col_literal(p, column, ("<", "<=", ">", ">="))]
                # IS NULL is also indexable in a btree.
                nulls = [p for p in parts if type(p).__name__ == "IsNull"
                         and p.column.name == column and not p.negated]
                for p in ranges + nulls:
                    used.append(p)
                    selectivity *= self.estimator.selectivity(p, table)
            break
        return used, selectivity

    @staticmethod
    def _is_col_literal(part, column: str, ops) -> bool:
        if not isinstance(part, Compare):
            return False
        if isinstance(ops, str):
            ops = (ops,)
        return (part.op in ops and isinstance(part.left, Column)
                and part.left.name == column
                and isinstance(part.right, Literal))

    def sort_elimination(self, node: PlanNode) -> PlanNode:
        node.children = [self.sort_elimination(c) for c in node.children]
        if not isinstance(node, Sort) or len(node.keys) != 1:
            return node
        child = node.children[0]
        if not isinstance(child, SeqScan):
            return node
        stats = self.catalog.get(child.table)
        if stats is None:
            return node
        for index in stats.indexes:
            if (index.index_type in ("btree", "composite")
                    and index.columns and index.columns[0] == node.keys[0]):
                # Ordered index scan returns rows in key order (forward or
                # backward), so the Sort node is redundant.  Only take it
                # when it is not wildly more expensive than seq+sort.
                scan = IndexScan(table=child.table, index_name=index.name,
                                 index_type=index.index_type,
                                 predicate=child.predicate,
                                 columns=child.columns)
                ordered = self.cost.index_scan(stats.row_count,
                                               stats.page_count,
                                               stats.row_count)
                seq_sort = self.cost.seq_scan(stats.page_count,
                                              stats.row_count).total \
                    + self.cost.sort(stats.row_count).total
                if ordered.total <= seq_sort * 1.5:
                    return scan
        return node

    # ------------------------------------------------------------------
    # Estimation (annotates est_rows / est_cost / startup_cost / width)
    # ------------------------------------------------------------------
    def estimate(self, node: PlanNode) -> Cost:
        cost = self._estimate(node)
        node.est_rows, node.est_cost = cost.rows, cost.total
        node.startup_cost, node.width = cost.startup, cost.width
        return cost

    def _width(self, table: str, columns) -> int:
        stats = self.catalog.get(table)
        if stats is None:
            return 64
        if columns:
            return max(8, int(sum(stats.column(c).avg_width for c in columns)))
        return max(8, int(stats.row_width))

    def _estimate(self, node: PlanNode) -> Cost:
        if isinstance(node, SeqScan):
            stats = self.catalog.get(node.table)
            rows_total = stats.row_count if stats else 1000
            pages = stats.page_count if stats else 10
            sel = self.estimator.selectivity(node.predicate, node.table)
            cost = self.cost.seq_scan(pages, rows_total,
                                      predicate_ops=len(conjuncts(node.predicate)))
            return Cost(cost.startup, cost.total,
                        clamp_rows(rows_total * sel, rows_total),
                        self._width(node.table, node.columns))
        if isinstance(node, (IndexScan, BitmapScan)):
            stats = self.catalog.get(node.table)
            rows_total = stats.row_count if stats else 1000
            pages = stats.page_count if stats else 10
            matched = max(1.0, rows_total * self.estimator.selectivity(
                node.index_cond, node.table))
            if isinstance(node, IndexScan):
                cost = self.cost.index_scan(
                    rows_total, pages, matched, index_only=node.index_only)
            else:
                cost = self.cost.bitmap_scan(rows_total, pages, matched)
            out = clamp_rows(matched * self.estimator.selectivity(
                node.predicate, node.table), rows_total)
            total = cost.total + matched * len(conjuncts(node.predicate)) \
                * self.cost.cpu_operator_cost
            return Cost(cost.startup, total, out,
                        self._width(node.table, node.columns))
        if isinstance(node, Filter):
            child = self.estimate(node.children[0])
            tables = tables_in(node.children[0])
            table = next(iter(tables)) if len(tables) == 1 else None
            sel = self.estimator.selectivity(node.predicate, table)
            extra = self.cost.filter(child.rows, child.rows * sel,
                                     len(conjuncts(node.predicate)))
            return Cost(child.startup, child.total + extra.total,
                        clamp_rows(child.rows * sel, child.rows), child.width)
        if isinstance(node, Project):
            child = self.estimate(node.children[0])
            return Cost(child.startup,
                        child.total + child.rows * self.cost.cpu_tuple_cost,
                        child.rows, max(8, 16 * len(node.columns)))
        if isinstance(node, Join):
            left = self.estimate(node.children[0])
            right = self.estimate(node.children[1])
            conditions = conjuncts(node.condition)
            if node.join_type == "cross" or not conditions:
                out_rows = clamp_rows(left.rows * right.rows)
                algorithm, cost, swapped = "nested_loop", \
                    self.cost.nested_loop_join(left, right, out_rows), False
            else:
                out_rows = self._join_rows_estimate(
                    left.rows, right.rows, conditions)
                if node.join_type in ("left", "right"):
                    preserved = left.rows if node.join_type == "left" else right.rows
                    out_rows = max(out_rows, preserved)
                has_equi = any(isinstance(c, Compare) and c.op == "="
                               and isinstance(c.left, Column)
                               and isinstance(c.right, Column)
                               for c in conditions)
                if node.join_type == "inner":
                    algorithm, cost, swapped = self.cost.best_join(
                        left, right, out_rows, has_equi_condition=has_equi)
                else:
                    # Outer joins keep their orientation; hash still works.
                    algorithm = "hash" if has_equi else "nested_loop"
                    cost = (self.cost.hash_join(left, right, out_rows)
                            if has_equi else
                            self.cost.nested_loop_join(left, right, out_rows))
                    swapped = False
            if swapped:
                node.children = [node.children[1], node.children[0]]
            node.algorithm = algorithm
            return Cost(cost.startup, cost.total, out_rows,
                        left.width + right.width)
        if isinstance(node, Sort):
            child = self.estimate(node.children[0])
            s = self.cost.sort(child.rows, child.width)
            return Cost(child.total + s.startup, child.total + s.total,
                        child.rows, child.width)
        if isinstance(node, Aggregate):
            child = self.estimate(node.children[0])
            if node.group_by:
                groups = 1.0
                tables = tables_in(node.children[0])
                for col in node.group_by:
                    nd = 10
                    for t in tables:
                        if t in self.catalog and col in self.catalog[t].columns:
                            nd = max(nd, self.catalog[t].columns[col].ndistinct)
                    groups *= nd
                groups = clamp_rows(min(groups, child.rows), child.rows)
            else:
                groups = 1.0
            agg = self.cost.aggregate(child.rows, groups)
            out = groups
            if node.having is not None:
                out = clamp_rows(groups * self.estimator.selectivity(
                    node.having), groups)
            return Cost(child.total + agg.startup, child.total + agg.total,
                        out, max(8, 16 * (len(node.group_by)
                                           + len(node.aggregates))))
        if isinstance(node, Limit):
            child = self.estimate(node.children[0])
            out = min(child.rows, node.count) if node.count else child.rows
            lim = self.cost.limit(child.total - child.startup, child.rows, out)
            return Cost(child.startup, child.startup + lim.total, out,
                        child.width)
        # Unknown node: pass child cost through.
        if node.children:
            return self.estimate(node.children[0])
        return Cost(rows=1)


# --------------------------------------------------------------------------
# Expression simplification (constant folding)
# --------------------------------------------------------------------------
def simplify_expr(expr):
    if expr is None:
        return None
    if isinstance(expr, Compare):
        left, right = simplify_expr(expr.left), simplify_expr(expr.right)
        if isinstance(left, Literal) and isinstance(right, Literal):
            if left.value is None or right.value is None:
                return Literal(None)
            try:
                return Literal(Compare(left, expr.op, right).evaluate({}))
            except TypeError:
                return Compare(left, expr.op, right)
        return Compare(left, expr.op, right)
    if isinstance(expr, And):
        parts = []
        for p in expr.parts:
            p = simplify_expr(p)
            if isinstance(p, Literal):
                if p.value is False:
                    return Literal(False)
                continue                      # TRUE AND x = x
            parts.extend(p.parts if isinstance(p, And) else [p])
        parts = _dedupe(parts)
        if not parts:
            return Literal(True)
        return parts[0] if len(parts) == 1 else And(parts)
    if isinstance(expr, Or):
        parts = []
        for p in expr.parts:
            p = simplify_expr(p)
            if isinstance(p, Literal):
                if p.value is True:
                    return Literal(True)
                continue                      # FALSE OR x = x
            parts.extend(p.parts if isinstance(p, Or) else [p])
        parts = _dedupe(parts)
        if not parts:
            return Literal(False)
        return parts[0] if len(parts) == 1 else Or(parts)
    if isinstance(expr, Not):
        inner = simplify_expr(expr.inner)
        if isinstance(inner, Literal) and inner.value is not None:
            return Literal(not inner.value)
        if isinstance(inner, Not):
            return inner.inner
        flip = {"=": "!=", "!=": "=", "<": ">=", ">=": "<",
                ">": "<=", "<=": ">"}
        if isinstance(inner, Compare) and inner.op in flip:
            return Compare(inner.left, flip[inner.op], inner.right)
        return Not(inner)
    return expr


def _dedupe(parts: list) -> list:
    seen, out = set(), []
    for p in parts:
        key = str(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out
