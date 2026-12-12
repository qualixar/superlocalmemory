# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The job registry and the graph-metrics family (WP-4 spec sections 3 and 6)."""

from __future__ import annotations

import json
import re
import sqlite3

import pytest

from superlocalmemory.core import graph_metrics as gm
from superlocalmemory.core.bgworker import registry
from superlocalmemory.core.bgworker.jobs import graph_metrics as gm_job


def _family(name="t_family", **kw):
    base = dict(name=name, compute=lambda args: {"rows": []}, apply=lambda db, payload, lanes: None,
                allow=frozenset({"some_table"}))
    base.update(kw)
    return registry.JobFamily(**base)


@pytest.fixture
def clean_registry(monkeypatch):
    fresh = dict(registry._FAMILIES)
    monkeypatch.setattr(registry, "_FAMILIES", fresh)
    monkeypatch.setattr(registry, "FAMILIES", registry.MappingProxyType(fresh))
    return registry


def test_a_family_is_registered_looked_up_and_listed(clean_registry) -> None:
    family = clean_registry.register(_family())
    assert clean_registry.get("t_family") is family
    assert "t_family" in clean_registry.FAMILIES


def test_the_flag_defaults_to_background_jobs_name(clean_registry) -> None:
    assert _family("abc").flag == "background.jobs.abc"
    assert _family("abc", flag="background.jobs.other").flag == "background.jobs.other"


def test_registering_a_different_family_under_a_taken_name_is_refused(clean_registry) -> None:
    first = clean_registry.register(_family())
    assert clean_registry.register(first) is first  # the same object again is harmless
    with pytest.raises(ValueError):
        clean_registry.register(_family())


def test_an_unknown_family_is_a_clear_error() -> None:
    with pytest.raises(registry.UnknownFamily):
        registry.get("no_such_family")


def test_a_family_must_name_the_tables_its_apply_may_touch(clean_registry) -> None:
    with pytest.raises(ValueError):
        _family(allow=frozenset())
    with pytest.raises(ValueError):
        _family(name="bad name!")
    with pytest.raises(ValueError):
        _family(host_ok=("moon",))


def test_the_payload_row_count_is_bounded_before_the_family_sees_it(clean_registry) -> None:
    seen = []
    family = _family(max_rows=3, validate=lambda payload: seen.append(payload))
    registry.check_payload(family, {"rows": [1, 2, 3]})
    assert seen == [{"rows": [1, 2, 3]}]
    with pytest.raises(ValueError):
        registry.check_payload(family, {"rows": [1, 2, 3, 4]})
    with pytest.raises(ValueError):
        registry.check_payload(family, ["not", "a", "dict"])  # type: ignore[arg-type]


def test_the_graph_metrics_family_is_built_in_and_defaults_on() -> None:
    registry.load_builtin()
    family = registry.get("graph_metrics")
    assert family.allow == frozenset({"fact_importance"})
    assert family.default_on is True and family.flag == "background.jobs.graph_metrics"
    assert family.host_ok == ("process", "thread")


def _rows(db):
    return sorted(tuple(r) for r in db.execute(
        "SELECT fact_id, pagerank_score, community_id, degree_centrality FROM fact_importance "
        "WHERE profile_id = 'default'"))


def test_graph_metrics_compute_is_the_same_computation_the_child_runs(graph_db) -> None:
    here = gm.compute_graph_metrics(graph_db, "default")
    assert here.ok and here.written == 60
    expected = _rows(graph_db)
    graph_db.execute("DELETE FROM fact_importance WHERE profile_id = 'default'")
    payload = gm_job.FAMILY.compute({"db_path": str(graph_db.db_path), "profile_id": "default", "damping": 0.85})
    json.dumps(payload)  # it must cross the pipe
    registry.check_payload(gm_job.FAMILY, payload)
    report = gm_job.FAMILY.apply(graph_db, json.loads(json.dumps(payload)), None)
    assert report.ok, report.summary()
    assert _rows(graph_db) == expected


def test_graph_metrics_compute_never_writes(graph_db) -> None:
    class _Spy:
        statements: list[str] = []

    real_connect = sqlite3.connect

    def spying(*a, **k):
        conn = real_connect(*a, **k)
        conn.set_trace_callback(_Spy.statements.append)
        return conn

    graph_db.execute("DELETE FROM fact_importance WHERE profile_id = 'default'")
    sqlite3.connect = spying  # type: ignore[assignment]
    try:
        gm_job.FAMILY.compute({"db_path": str(graph_db.db_path), "profile_id": "default", "damping": 0.85})
    finally:
        sqlite3.connect = real_connect  # type: ignore[assignment]
    assert _Spy.statements, "the compute opened no connection"
    assert not [s for s in _Spy.statements if re.match(r"\s*(INSERT|UPDATE|DELETE|ALTER|CREATE|DROP|REPLACE)", s, re.I)]
    assert _rows(graph_db) == []


def test_a_write_attempt_on_the_read_only_connection_raises(graph_db) -> None:
    uri = f"file:{graph_db.db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.execute("PRAGMA query_only=ON")
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM fact_importance")
    finally:
        conn.close()


def test_graph_metrics_apply_touches_only_its_allow_list(graph_db, monkeypatch) -> None:
    payload = json.loads(json.dumps(gm_job.FAMILY.compute(
        {"db_path": str(graph_db.db_path), "profile_id": "default", "damping": 0.85})))
    statements: list[str] = []
    real_connect = sqlite3.connect

    def spying(*a, **k):
        conn = real_connect(*a, **k)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", spying)
    report = gm_job.FAMILY.apply(graph_db, payload, None)
    assert report.ok
    touched = set()
    for sql in statements:
        touched.update(t.lower() for t in re.findall(
            r"\b(?:FROM|INTO|UPDATE|JOIN|TABLE)\s+([A-Za-z_][A-Za-z0-9_]*)", sql, re.I))
        touched.update(t.lower() for t in re.findall(r"table_info\(([A-Za-z_]+)\)", sql, re.I))
    touched -= {"set", "select", "values", "main"}
    assert "fact_importance" in touched, touched
    assert touched <= {t.lower() for t in gm_job.FAMILY.allow}, touched


def test_graph_metrics_validate_rejects_a_malformed_payload() -> None:
    good = {"rows": [["f1", "default", 0.1, 1, 0.2, 0.0]], "facts": 1, "edges": 0, "connected": 0,
            "isolated": 1, "communities": 0, "bridges_computed": True, "notes": [], "engine": "networkx",
            "profile_id": "default"}
    registry.check_payload(gm_job.FAMILY, good)
    for broken in ({**good, "rows": [["f1", "default", 0.1]]},
                   {**good, "rows": [["f1", "other", 0.1, 1, 0.2, 0.0]]},
                   {**good, "rows": [[7, "default", 0.1, 1, 0.2, 0.0]]},
                   {**good, "rows": [["f1", "default", "x", 1, 0.2, 0.0]]},
                   {k: v for k, v in good.items() if k != "profile_id"},
                   {**good, "facts": "many"}):
        with pytest.raises(ValueError):
            registry.check_payload(gm_job.FAMILY, broken)
    registry.check_payload(gm_job.FAMILY, {"empty": True, "engine": "none", "notes": ["x"], "facts": 0,
                                           "edges": 0, "profile_id": "default"})
