# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""The vector decoder expects the width the store holds, not a hard-coded 768.

With 768 hard-coded, every read of a store of any other width (a 384- or
1536-wide model, or any store after switching to one) logged a "truncated
write" warning per fact: 852,628 lines in one run on a 22k-fact store copy,
and recall's median rose to 21 s right after a switch to a 384-wide model.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from superlocalmemory.storage import embedding_codec as codec
from superlocalmemory.storage.embedding_projection import decode_embedding_array


@pytest.fixture(autouse=True)
def _restore_width():
    codec._unbind_expected_dimension()
    yield
    codec._unbind_expected_dimension()


def _blob(n: int) -> bytes:
    return np.ones(n, dtype=np.float32).tobytes()


def test_vectors_of_the_live_width_decode_without_a_warning(caplog):
    codec.set_expected_dimension(384)
    with caplog.at_level(logging.WARNING, logger=codec.logger.name):
        for i in range(50):
            assert len(codec.decode_embedding(_blob(384), fact_id=f"f{i}")) == 384
            assert decode_embedding_array(_blob(384), fact_id=f"f{i}").shape == (384,)
    assert not [r for r in caplog.records if "not the expected" in r.getMessage()]


def test_a_truncated_vector_is_still_reported_once_per_length(caplog):
    codec.set_expected_dimension(384)
    with caplog.at_level(logging.WARNING, logger=codec.logger.name):
        for i in range(20):
            codec.decode_embedding(_blob(383), fact_id=f"t{i}")
    warned = [r for r in caplog.records if "not the expected" in r.getMessage()]
    assert len(warned) == 1 and "383 floats" in warned[0].getMessage()


def test_an_engine_sets_the_width_of_its_live_space(tmp_path, monkeypatch):
    from superlocalmemory.core.config import EmbeddingConfig, SLMConfig
    from superlocalmemory.core.embedding_live import bind_live_space

    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    config = SLMConfig.load(tmp_path / "config.json")
    config.embedding = EmbeddingConfig(model_name="tiny", dimension=384)

    class _NoStore:
        def execute(self, sql, params=()):
            if "FROM atomic_facts" in sql:
                return []
            raise RuntimeError("no such table: embedding_space")

    codec.set_expected_dimension(768)
    bind_live_space(config, _NoStore())
    assert codec.expected_bytes() == 384 * 4


# ---------------------------------------------------------------------------
# Issue #361: a 1024-wide store logged a false "truncated write" because the
# width was only bound by a FULL engine's heavy layer. LIGHT engines, the MCP
# server and anything that read a vector first still expected 768.
# ---------------------------------------------------------------------------


def _truncation_warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records
            if r.levelno >= logging.WARNING and "not the expected" in r.getMessage()]


def test_an_unbound_decoder_does_not_call_a_wider_vector_a_truncated_write(caplog):
    assert not codec.expected_dimension_is_bound()
    with caplog.at_level(logging.DEBUG, logger=codec.logger.name):
        assert len(codec.decode_embedding(_blob(1024), fact_id="0030e5e2ea3e4392")) == 1024
    assert _truncation_warnings(caplog) == []


def test_after_binding_1024_a_short_vector_still_warns_once(caplog):
    codec.set_expected_dimension(1024)
    with caplog.at_level(logging.WARNING, logger=codec.logger.name):
        for i in range(5):
            assert len(codec.decode_embedding(_blob(1024), fact_id=f"ok{i}")) == 1024
        for i in range(5):
            codec.decode_embedding(_blob(1023), fact_id=f"short{i}")
    warned = _truncation_warnings(caplog)
    assert len(warned) == 1 and "1023 floats" in warned[0], warned


def test_a_length_seen_while_unbound_is_reported_once_the_width_is_known(caplog):
    codec.decode_embedding(_blob(767), fact_id="early")  # unbound: debug only
    codec.set_expected_dimension(768)  # same as the default, but now known
    with caplog.at_level(logging.WARNING, logger=codec.logger.name):
        codec.decode_embedding(_blob(767), fact_id="late")
    assert len(_truncation_warnings(caplog)) == 1


def _store(tmp_path, *, space=None, metadata=()):
    import json
    import sqlite3

    conn = sqlite3.connect(tmp_path / "store.db")
    conn.execute("CREATE TABLE embedding_space (id INTEGER PRIMARY KEY, live_signature TEXT, "
                 "live_config TEXT, updated_at REAL)")
    conn.execute("CREATE TABLE embedding_metadata (fact_id TEXT, model_name TEXT, dimension INTEGER)")
    if space is not None:
        signature, config = space
        conn.execute("INSERT INTO embedding_space VALUES (1, ?, ?, 0)",
                     (signature, json.dumps(config)))
    conn.executemany("INSERT INTO embedding_metadata VALUES (?, ?, ?)", metadata)
    conn.commit()
    return conn


@pytest.mark.parametrize(
    ("space", "metadata", "expected"),
    [
        (("Qwen3-Embedding::1024", {"dimension": 1024}), [], 1024),
        (("Qwen3-Embedding::1024", {}), [], 1024),  # config without a width: the signature's
        (("odd-signature", {}), [("f1", "nomic", 384), ("f2", "nomic", 384)], 384),
        (None, [("f1", "Qwen3-Embedding", 1024)], 1024),
        (None, [], None),
    ],
)
def test_the_store_says_how_wide_its_vectors_are(tmp_path, space, metadata, expected):
    from superlocalmemory.core.embedding_live import store_dimension

    conn = _store(tmp_path, space=space, metadata=metadata)
    try:
        assert store_dimension(conn) == expected
    finally:
        conn.close()


def test_binding_from_the_store_sets_the_decoder_and_never_raises(tmp_path, caplog):
    from superlocalmemory.core.embedding_live import bind_expected_dimension_from_store

    conn = _store(tmp_path, space=("Qwen3-Embedding::1024", {"dimension": 1024}))
    try:
        assert bind_expected_dimension_from_store(conn) == 1024
    finally:
        conn.close()
    assert codec.expected_dimension_is_bound() and codec.expected_bytes() == 1024 * 4

    class _Broken:
        def execute(self, sql, params=()):
            raise RuntimeError("database is locked")

    codec._unbind_expected_dimension()
    assert bind_expected_dimension_from_store(_Broken()) is None
    assert not codec.expected_dimension_is_bound()


def test_a_light_engine_binds_the_width_of_its_store(tmp_path, monkeypatch, caplog):
    """The reported case: the MCP server's LIGHT engine on a 1024-wide store."""
    import json
    import sqlite3

    from superlocalmemory.core.config import SLMConfig
    from superlocalmemory.core.engine import MemoryEngine
    from superlocalmemory.core.engine_capabilities import Capabilities
    from superlocalmemory.storage import embedding_spaces as sp
    from superlocalmemory.storage.models import Mode

    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    config = SLMConfig.for_mode(Mode.A, base_dir=tmp_path)
    first = MemoryEngine(config, capabilities=Capabilities.LIGHT)
    first.initialize()
    first.close()
    with sqlite3.connect(config.db_path) as conn:
        sp.ensure_control_tables(conn)
        sp.write_space(conn, "Qwen3-Embedding::1024", {"model_name": "Qwen3-Embedding",
                                                       "dimension": 1024})
    assert json.loads(sqlite3.connect(config.db_path).execute(
        "SELECT live_config FROM embedding_space").fetchone()[0])["dimension"] == 1024

    codec._unbind_expected_dimension()
    engine = MemoryEngine(SLMConfig.for_mode(Mode.A, base_dir=tmp_path),
                          capabilities=Capabilities.LIGHT)
    engine.initialize()
    try:
        assert codec.expected_dimension_is_bound()
        assert codec.expected_bytes() == 1024 * 4
        with caplog.at_level(logging.WARNING, logger=codec.logger.name):
            codec.decode_embedding(_blob(1024), fact_id="0030e5e2ea3e4392")
        assert _truncation_warnings(caplog) == []
    finally:
        engine.close()
