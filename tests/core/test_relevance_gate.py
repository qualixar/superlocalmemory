# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""4.2.42 gate maths B1/B2: a real relevance score and the gate rule."""

from __future__ import annotations

from superlocalmemory.core import relevance as rv
from superlocalmemory.core.relevance import Relevance
from superlocalmemory.storage.models import AtomicFact, FactType, MemoryRecord


def test_clean_query_strips_paste_and_fences():
    raw = ("fix the failing pytest in retrieval <pasted_content id=\"x\">" + "junk " * 500
           + "</pasted_content> ```python\nprint('x')\n``` now")
    out = rv.clean_query(raw)
    assert "junk" not in out and "print" not in out
    assert out.startswith("fix the failing pytest")
    assert rv.clean_query("hi there") == ""  # under MIN_QUERY_CHARS


def test_clean_query_cuts_to_512_tokens():
    out = rv.clean_query(" ".join(f"w{i}" for i in range(2000)))
    assert len(out.split()) == rv.QUERY_MAX_TOKENS


def test_idf_coverage_bounds():
    idf = {"pytest": 3.0, "retrieval": 2.0}
    assert rv.idf_coverage(["pytest", "retrieval"], ["video", "reel"], idf, 1.0) == 0.0
    assert rv.idf_coverage(["pytest", "retrieval"], ["retrieval", "pytest", "x"], idf, 1.0) == 1.0
    assert rv.idf_coverage([], ["a"], idf, 1.0) == 0.0
    assert 0.0 < rv.idf_coverage(["pytest", "retrieval"], ["pytest"], idf, 1.0) < 1.0


def test_cosine_clamped():
    assert rv.cosine([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert rv.cosine([1.0, 0.0], [-1.0, 0.0]) == 0.0
    assert rv.cosine([1.0], [1.0, 0.0]) == 0.0


def test_window_drops_078_keeps_081_when_top_090():
    c = [("top", Relevance(0.90, "sem"), 0.5), ("k", Relevance(0.81, "sem"), 0.5),
         ("d", Relevance(0.78, "sem"), 0.5)]
    assert rv.gate(c) == ("top", "k")


def test_tie_breaks_on_importance():
    c = [("a", Relevance(0.701, "sem"), 0.2), ("b", Relevance(0.704, "sem"), 0.9)]
    assert rv.gate(c) == ("b", "a")


def test_all_below_floor_emits_empty():
    c = [("a", Relevance(0.60, "sem"), 0.9), ("b", Relevance(0.40, "lex"), 0.9)]
    assert rv.gate(c) == ()
    assert rv.gate([]) == ()


def test_kinds_are_not_compared():
    c = [("s", Relevance(0.95, "sem"), 0.1), ("l", Relevance(0.55, "lex"), 0.1)]
    assert set(rv.gate(c)) == {"s", "l"}


def test_pack_respects_byte_cap_and_word_boundary():
    out = rv.pack([("a", "alpha beta gamma " * 100)], 100)
    assert len(out.encode()) <= 100 and out.endswith("…")
    assert rv.pack([("a", "hello")], 100) == "hello"
    assert rv.pack([("a", "x"), ("b", "")], 10) == "x"


def _db(tmp_path, facts):
    from superlocalmemory.storage import schema
    from superlocalmemory.storage.database import DatabaseManager

    db = DatabaseManager(tmp_path / "memory.db")
    db.initialize(schema)
    db.execute("INSERT OR IGNORE INTO profiles (profile_id, name) VALUES (?, ?)",
               ("default", "default"))
    db.store_memory(MemoryRecord(memory_id="m1", profile_id="default", content="doc"))
    for fid, text in facts:
        db.store_fact(AtomicFact(fact_id=fid, memory_id="m1", content=text,
                                 fact_type=FactType.SEMANTIC))
    return db


VIDEO = [
    ("f1", "Render the reel with HyperFrames and check the captions on the video timeline"),
    ("f2", "The YouTube video intro uses the fixed voiceover and a 3 second hook"),
    ("f3", "Export the Short at 1080x1920 after the video audio loudness check"),
]


def test_rank1_unrelated_fact_rejected(tmp_path):
    import sqlite3
    db = _db(tmp_path, VIDEO)
    conn = sqlite3.connect(str(tmp_path / "memory.db"))
    conn.row_factory = sqlite3.Row
    rows = [{"fact_id": f, "content": t, "importance": 0.9} for f, t in VIDEO]
    assert rv.gate_rows(conn, "fix the failing pytest in retrieval", rows) == []
    # a related prompt keeps the related facts
    kept = rv.gate_rows(conn, "render the reel video with captions on the timeline", rows)
    assert kept and kept[0][0]["fact_id"] == "f1"
    # no query, no dynamic memories
    assert rv.gate_rows(conn, "", rows) == []
    conn.close()
    db.close() if hasattr(db, "close") else None
