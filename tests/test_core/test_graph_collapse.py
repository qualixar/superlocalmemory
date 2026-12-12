# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The supersedes-chain collapse as a pure function: it reaches a fixed point and keeps what recall can walk."""

from __future__ import annotations

import itertools
import random
from collections import defaultdict

import pytest

from superlocalmemory.core.graph_collapse import CollapsePlan, cyclic_nodes, plan_collapse

_fresh = itertools.count()  # ids for edges the pruner would insert: unique across every round of a test


def _edges(pairs, weight=1.0):
    return [(f"e{i}", s, t, weight) for i, (s, t) in enumerate(pairs)]


def _apply(edges, plan: CollapsePlan):
    """The edge list after the plan: what the pruner leaves in the table."""
    gone = set(plan.delete_ids)
    weights = dict(plan.reweight)
    out = [(i, s, t, weights.get(i, w)) for i, s, t, w in edges if i not in gone]
    out += [(f"n{next(_fresh)}", s, t, w) for s, t, w in plan.insert]
    return out


def _reach(edges, start):
    adj = defaultdict(set)
    for _i, s, t, _w in edges:
        adj[s].add(t)
    seen, stack = set(), [start]
    while stack:
        for m in adj.get(stack.pop(), ()):
            if m not in seen:
                seen.add(m)
                stack.append(m)
    return seen


def test_cyclic_nodes_finds_exactly_the_nodes_on_cycles() -> None:
    assert cyclic_nodes([("a", "b"), ("b", "c")]) == set()
    assert cyclic_nodes([("a", "b"), ("b", "a")]) == {"a", "b"}
    assert cyclic_nodes([("a", "b"), ("b", "c"), ("c", "a"), ("x", "a"), ("c", "y")]) == {"a", "b", "c"}
    assert cyclic_nodes([("a", "a")]) == set()  # a self-loop is not a cycle of two nodes: the pruner removes it
    assert cyclic_nodes([("a", "b"), ("b", "a"), ("c", "d"), ("d", "c"), ("b", "c")]) == {"a", "b", "c", "d"}


def test_no_edges_and_no_chains_make_an_empty_plan() -> None:
    assert not plan_collapse([])
    assert not plan_collapse(_edges([("a", "b"), ("c", "d"), ("e", "f")]))


def test_a_deep_chain_in_any_order_reaches_the_same_star() -> None:
    names = [f"n{i:03d}" for i in range(60)]
    for order in (names, list(reversed(names)), random.Random(1).sample(names, len(names))):
        pairs = [(names[i], names[i + 1]) for i in range(59)]
        edges = [(f"e{order.index(s)}", s, t, 1.0) for s, t in pairs]
        plan = plan_collapse(edges)
        final = _apply(edges, plan)
        assert {(s, t) for _i, s, t, _w in final} == {(names[0], n) for n in names[1:]}
        assert not plan.capped


def test_a_plan_applied_is_a_fixed_point() -> None:
    edges = _edges([("a", "b"), ("b", "c"), ("c", "d"), ("a", "d"), ("x", "b")])
    final = _apply(edges, plan_collapse(edges))
    assert not plan_collapse(final)


def test_the_step_limit_stops_early_and_says_so_and_the_rest_follows_next_time() -> None:
    edges = _edges([(f"n{i}", f"n{i + 1}") for i in range(40)])
    partial = plan_collapse(edges, max_steps=5)
    assert partial.capped
    finished = _apply(edges, partial)
    for _ in range(50):
        more = plan_collapse(finished, max_steps=5)
        if not more:
            break
        finished = _apply(finished, more)
    assert not plan_collapse(finished)
    assert {(s, t) for _i, s, t, _w in finished} == {("n0", f"n{k}") for k in range(1, 41)}


@pytest.mark.parametrize("seed", range(40))
def test_random_dags_keep_every_sources_reach_and_reach_a_fixed_point(seed: int) -> None:
    rng = random.Random(seed)
    n = rng.randint(4, 40)
    pairs = {(f"v{a:02d}", f"v{b:02d}") for a in range(n) for b in range(a + 1, n) if rng.random() < 0.15}
    edges = _edges(sorted(pairs), 0.5)
    plan = plan_collapse(edges)
    final = _apply(edges, plan)
    assert not plan.capped and not plan_collapse(final)
    has_pred = {t for _i, _s, t, _w in edges}
    for source in {s for _i, s, _t, _w in edges} - has_pred:
        assert _reach(final, source) == _reach(edges, source), f"seed {seed}: source {source} lost reach"
    sources, targets = {s for _i, s, _t, _w in final}, {t for _i, _s, t, _w in final}
    assert not (sources & targets)


@pytest.mark.parametrize("seed", range(40))
def test_random_graphs_with_cycles_never_gain_a_self_loop_and_settle(seed: int) -> None:
    rng = random.Random(1000 + seed)
    n = rng.randint(4, 25)
    pairs = {(f"v{a:02d}", f"v{b:02d}") for a in range(n) for b in range(n) if a != b and rng.random() < 0.12}
    edges = _edges(sorted(pairs))
    original_cyclic = cyclic_nodes(pairs)
    final = _apply(edges, plan_collapse(edges))
    assert all(s != t for _i, s, t, _w in final), "a self-loop was created"
    for node in original_cyclic:  # every edge inside a cycle component is left exactly as it was
        inside = {(s, t) for _i, s, t, _w in edges if s == node and t in original_cyclic}
        assert inside <= {(s, t) for _i, s, t, _w in final}
    again = plan_collapse(final)
    assert not again or again.steps <= len(final)


def test_an_existing_shortcut_takes_the_larger_weight_and_nothing_is_inserted() -> None:
    edges = [("e1", "a", "b", 0.9), ("e2", "b", "c", 0.4), ("e3", "a", "c", 0.3)]
    plan = plan_collapse(edges)
    assert plan.delete_ids == ("e2",) and plan.insert == () and plan.reweight == (("e3", 0.9),)


def test_a_zero_weight_predecessor_gives_the_shortcut_weight_one_as_the_old_pruner_did() -> None:
    plan = plan_collapse([("e1", "a", "b", 0.0), ("e2", "b", "c", 0.7)])
    assert plan.insert == (("a", "c", 1.0),)


def test_a_self_loop_in_the_input_is_never_part_of_a_collapse() -> None:
    edges = [("e0", "a", "a", 1.0), ("e1", "a", "b", 1.0), ("e2", "b", "c", 1.0)]
    plan = plan_collapse(edges)
    assert "e0" not in plan.delete_ids and all(s != t for s, t, _w in plan.insert)
    assert plan.delete_ids == ("e2",) and plan.insert == (("a", "c", 1.0),)
