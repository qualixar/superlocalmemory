# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""Collapsing "supersedes" chains to a fixed point, as a pure function (4.2.37).

The rule is the pruner's old one: for a chain ``A -> B -> C`` keep ``A -> B``, add the shortcut ``A -> C`` and
drop ``B -> C``. What changed is how it is carried out, because the old way never finished:

* It joined the edge table to itself with an arbitrary ``LIMIT`` (a hub with k predecessors and m successors
  yields k*m rows), so each pass saw a different slice and the same chains came back every cycle.
* It inserted ``A -> C`` even when that edge existed, so every pass made duplicates for the next pass to delete.
* A mutual pair ``A -> B, B -> A`` became the self-loops ``A -> A, B -> B``, which the next pass deleted: the
  pair's relation was erased, one cycle later.

Here the whole supersedes graph of a profile (20k edges on a 55k-fact store) is worked out in memory, to the
point where no node has both a predecessor and a successor, and the caller applies only the net difference.
A node on a cycle is never collapsed through: collapsing a cycle has no end (it only moves edges around it),
so cycles are left exactly as they are. Nothing here touches a database.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

Edge = tuple[str, str, str, float]  # (edge_id, source_id, target_id, weight)


@dataclass(frozen=True)
class CollapsePlan:
    """The net change that takes the graph to its fixed point."""

    delete_ids: tuple[str, ...] = ()
    #: Shortcuts that already existed but whose weight rises to the larger of the two: (edge_id, new weight).
    reweight: tuple[tuple[str, float], ...] = ()
    #: New shortcuts: (source_id, target_id, weight).
    insert: tuple[tuple[str, str, float], ...] = ()
    steps: int = 0
    #: True when the step limit stopped the work early (it continues on the next pass).
    capped: bool = False

    def __bool__(self) -> bool:
        return bool(self.delete_ids or self.reweight or self.insert)


class _E:
    __slots__ = ("edge_id", "weight", "changed")

    def __init__(self, edge_id: str | None, weight: float) -> None:
        self.edge_id, self.weight, self.changed = edge_id, weight, False


def cyclic_nodes(pairs: Iterable[tuple[str, str]]) -> set[str]:
    """Every node that lies on a directed cycle (a strongly connected component of more than one node)."""
    out: dict[str, list[str]] = {}
    for s, t in pairs:
        out.setdefault(s, []).append(t)
        out.setdefault(t, [])
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    found: set[str] = set()
    counter = 0
    for root in sorted(out):
        if root in index:
            continue
        work = [(root, iter(out[root]))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            node, children = work[-1]
            advanced = False
            for child in children:
                if child not in index:
                    index[child] = low[child] = counter
                    counter += 1
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(out[child])))
                    advanced = True
                    break
                if child in on_stack:
                    low[node] = min(low[node], index[child])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                component = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                if len(component) > 1:
                    found.update(component)
    return found


#: Collapsing a node with ``m`` predecessors and ``n`` successors writes up to ``m * n`` shortcuts for
#: ``n`` edges removed. A node over this is left as it is: its chain stays, which costs a hop, not disk.
MAX_NODE_SHORTCUTS = 2_000
#: Shortcuts one pass may write; the next maintenance cycle goes on.
MAX_PASS_SHORTCUTS = 5_000


def plan_collapse(edges: Iterable[Edge], max_steps: int | None = None, *,
                  node_budget: int = MAX_NODE_SHORTCUTS,
                  pass_budget: int = MAX_PASS_SHORTCUTS) -> CollapsePlan:
    """Work out the collapse of the given supersedes edges (one profile) to its fixed point."""
    best: dict[tuple[str, str], _E] = {}
    for edge_id, s, t, weight in sorted(edges, key=lambda e: (e[1], e[2], -float(e[3]), e[0])):
        if s != t and (s, t) not in best:  # a duplicate pair is the dedup step's business, not ours
            best[(s, t)] = _E(edge_id, float(weight))
    if not best:
        return CollapsePlan()
    cyclic = cyclic_nodes(best)
    out_of: dict[str, set[str]] = {}
    in_of: dict[str, set[str]] = {}
    for s, t in best:
        out_of.setdefault(s, set()).add(t)
        in_of.setdefault(t, set()).add(s)
    limit = max_steps if max_steps is not None else 20 * len(best) + 1000

    def qualifies(node: str) -> bool:
        return node not in cyclic and bool(in_of.get(node)) and bool(out_of.get(node))

    queue = deque(n for n in sorted(set(out_of) | set(in_of)) if qualifies(n))
    queued = set(queue)
    deleted: list[str] = []
    steps = 0
    written = 0
    capped = False
    while queue:
        if steps >= limit:
            capped = True
            break
        b = queue.popleft()
        queued.discard(b)
        if not qualifies(b):
            continue
        predecessors = sorted(in_of[b])
        # Decided for the whole node before anything changes: a node is collapsed completely or not at all.
        needed = 0
        if len(predecessors) * len(out_of[b]) > node_budget:
            needed = sum(1 for c in out_of[b] for a in predecessors
                         if a != c and a != b and (a, c) not in best)
            if needed > node_budget:
                continue
        else:
            needed = len(predecessors) * len(out_of[b])
        if written + needed > pass_budget:
            capped = True
            break
        touched: set[str] = set()
        for c in sorted(out_of[b]):
            valid = [a for a in predecessors if a != c and a != b]
            if not valid:
                continue
            doomed = best.pop((b, c))
            out_of[b].discard(c)
            in_of[c].discard(b)
            if doomed.edge_id is not None:
                deleted.append(doomed.edge_id)
            for a in valid:
                shortcut_weight = best[(a, b)].weight or 1.0
                existing = best.get((a, c))
                if existing is None:
                    best[(a, c)] = _E(None, shortcut_weight)
                    written += 1
                    out_of.setdefault(a, set()).add(c)
                    in_of.setdefault(c, set()).add(a)
                elif shortcut_weight > existing.weight:
                    existing.weight, existing.changed = shortcut_weight, True
                touched.update((a, c))
            steps += 1
        for node in sorted(touched):
            if node not in queued and qualifies(node):
                queue.append(node)
                queued.add(node)
    reweight = tuple(sorted((e.edge_id, e.weight) for e in best.values() if e.edge_id and e.changed))
    insert = tuple(sorted((s, t, e.weight) for (s, t), e in best.items() if e.edge_id is None))
    return CollapsePlan(tuple(sorted(deleted)), reweight, insert, steps, capped)


__all__ = ["CollapsePlan", "Edge", "cyclic_nodes", "plan_collapse"]
