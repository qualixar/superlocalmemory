"""Grow a benchmark snapshot to N x its size (plan 4.2.37, WP-0, scale mode).

Built from the audited recipe in .backup/4.2.37/scale-clone-recipe.md. The clone copies profile
``default`` under remapped ids (``<id>-x<k>``) INTO THE SAME PROFILE, so recall has to scan and
rank a genuinely larger candidate set. Entities are shared, not cloned.

Only ever run on a snapshot root made by ``recall_at_scale.py snapshot`` (it refuses anything
else, and anything inside the live store). It runs with journal_mode=OFF on that scratch copy,
so a failed build is rebuilt from the snapshot, never resumed.

Known biases, stated in every report (SCALE.json "biases"):
  * four disjoint copies of the graph: per-node degree is unchanged, whole-graph loads scale 4x
  * clones of global/shared facts become visible to other profiles
  * derivation_lineage.source_fact_ids_json is copied verbatim (recall does not read it)
  * bulk-built indexes are slightly denser than organically grown ones
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
from pathlib import Path

PROFILE = "default"
ORPHAN_SQL = (
    "SELECT COUNT(*) FROM atomic_facts a WHERE a.profile_id = ? "
    "AND NOT EXISTS (SELECT 1 FROM memories m WHERE m.memory_id = a.memory_id)"
)
CLONE_MARK = "-x"  # real ids are hex and never contain it; asserted before cloning

# table -> (columns to suffix, nullable columns to suffix, extra WHERE)
SIMPLE_TABLES: dict[str, tuple[list[str], list[str], str]] = {
    "memories": (["memory_id"], [], ""),
    "atomic_facts": (["fact_id", "memory_id"], ["merged_into"], ""),
    "fact_importance": (["fact_id"], [], ""),
    "fact_temporal_validity": (["fact_id"], ["invalidated_by"], ""),
    "fact_hub_baseline": (["fact_id"], [], ""),
    "fact_trust": (["fact_id"], [], ""),
    "fact_retention": (["fact_id"], [], ""),
    "provenance": (["provenance_id", "fact_id"], [], ""),
    "derivation_lineage": (["lineage_id", "object_id"], [], "AND object_type='fact'"),
    "temporal_events": (["event_id", "fact_id"], [], ""),
    "fact_entity_associations": (["fact_id"], [], ""),
    "graph_edges": (["edge_id", "source_id", "target_id"], [], ""),
    "association_edges": (["edge_id", "source_fact_id", "target_fact_id"], [], ""),
}
COUNT_TABLES = ("atomic_facts", "graph_edges", "memories", "temporal_events", "fact_entity_associations",
                "fact_importance", "fact_hub_baseline", "association_edges", "fact_expansion_fts")


def _columns(con: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in con.execute(f'PRAGMA table_info("{table}")')]


def _select_list(cols: list[str], suffixed: list[str], nullable: list[str]) -> str:
    parts = []
    for col in cols:
        if col in suffixed:
            parts.append(f'"{col}" || :s')
        elif col in nullable:
            parts.append(f'CASE WHEN "{col}" IS NULL THEN NULL ELSE "{col}" || :s END')
        else:
            parts.append(f'"{col}"')
    return ", ".join(parts)


def _count(con: sqlite3.Connection, table: str, where: str = "") -> int:
    return con.execute(f'SELECT COUNT(*) FROM "{table}" {where}').fetchone()[0]


def _counts(con: sqlite3.Connection) -> dict:
    """Row counts for the cloned set, restricted to the cloned profile where the table has one."""
    counts = {t: _count(con, t, "" if t == "fact_expansion_fts" else f"WHERE profile_id='{PROFILE}'")
              for t in COUNT_TABLES}
    counts["vectors"] = _count(con, "embedding_metadata", f"WHERE profile_id='{PROFILE}'")
    return counts


def _clone_simple(con: sqlite3.Connection, table: str, k: int) -> int:
    suffixed, nullable, extra = SIMPLE_TABLES[table]
    cols = _columns(con, table)
    if not cols:
        return 0
    key = suffixed[0]
    names = ", ".join(f'"{c}"' for c in cols)
    sql = (
        f'INSERT INTO "{table}"({names}) SELECT {_select_list(cols, suffixed, nullable)} '
        f'FROM "{table}" WHERE profile_id=:p AND "{key}" NOT LIKE :mark {extra}'
    )
    cur = con.execute(sql, {"s": f"{CLONE_MARK}{k}", "p": PROFILE, "mark": f"%{CLONE_MARK}%"})
    return cur.rowcount


def _clone_expansion_fts(con: sqlite3.Connection, k: int) -> int:
    cur = con.execute(
        "INSERT INTO fact_expansion_fts(fact_id, alt_keys) "
        "SELECT x.fact_id || :s, x.alt_keys FROM fact_expansion_fts x "
        "JOIN atomic_facts a ON a.fact_id = x.fact_id AND a.profile_id = :p "
        "WHERE a.fact_id NOT LIKE :mark",
        {"s": f"{CLONE_MARK}{k}", "p": PROFILE, "mark": f"%{CLONE_MARK}%"},
    )
    return cur.rowcount


def _clone_scenes(con: sqlite3.Connection, k: int) -> int:
    cur = con.execute(
        "INSERT INTO memory_scenes(scene_id, profile_id, theme, fact_ids_json, entity_ids_json, "
        "created_at, last_updated) "
        "SELECT scene_id || :s, profile_id, theme, "
        "(SELECT json_group_array(v) FROM (SELECT value || :s AS v FROM json_each("
        "CASE WHEN json_valid(m.fact_ids_json) THEN m.fact_ids_json ELSE '[]' END) ORDER BY key)), "
        "entity_ids_json, created_at, last_updated FROM memory_scenes m "
        "WHERE profile_id = :p AND scene_id NOT LIKE :mark",
        {"s": f"{CLONE_MARK}{k}", "p": PROFILE, "mark": f"%{CLONE_MARK}%"},
    )
    return cur.rowcount


def _clone_vectors(con: sqlite3.Connection, factor: int) -> int:
    """Insert clone vectors exactly as the product does (retrieval/vector_store.py:446-478)."""
    max_vec = con.execute(
        "SELECT MAX(COALESCE((SELECT MAX(rowid) FROM fact_embeddings), 0), "
        "COALESCE((SELECT MAX(vec_rowid) FROM embedding_metadata), 0))"
    ).fetchone()[0]
    meta = con.execute(
        "SELECT vec_rowid, fact_id, model_name, dimension FROM embedding_metadata "
        "WHERE profile_id = ? AND fact_id NOT LIKE ? ORDER BY vec_rowid", (PROFILE, f"%{CLONE_MARK}%")
    ).fetchall()
    blobs = {rowid: blob for rowid, blob in con.execute("SELECT rowid, embedding FROM fact_embeddings")}
    nxt, written = max_vec + 1, 0
    for k in range(1, factor):
        sfx = f"{CLONE_MARK}{k}"
        for index, (vec_rowid, fact_id, model, dim) in enumerate(meta):
            blob = blobs.get(vec_rowid)
            if blob is None:
                continue
            con.execute("INSERT INTO fact_embeddings(rowid, profile_id, embedding) VALUES (?,?,?)",
                        (nxt, PROFILE, blob))
            con.execute("INSERT INTO embedding_metadata(vec_rowid, fact_id, profile_id, model_name, dimension) "
                        "VALUES (?,?,?,?,?)", (nxt, fact_id + sfx, PROFILE, model, dim))
            con.execute("INSERT INTO vector_row_map(fact_id, profile_id, vec_rowid) VALUES (?,?,?)",
                        (fact_id + sfx, PROFILE, nxt))
            nxt += 1
            written += 1
            if written % 10000 == 0:
                con.commit()
    con.commit()
    return written


def _open_scratch(root: Path) -> sqlite3.Connection:
    import sqlite_vec

    con = sqlite3.connect(root / "memory.db", timeout=60)
    con.enable_load_extension(True)
    sqlite_vec.load(con)
    con.enable_load_extension(False)
    for pragma in ("journal_mode=OFF", "synchronous=OFF", "foreign_keys=OFF",
                   "cache_size=-4000000", "temp_store=MEMORY"):
        con.execute(f"PRAGMA {pragma}")
    return con


def _neutralize_config(root: Path, *, hopfield_unlimited: bool) -> None:
    """Scale root only: sqlite-vec/sqlite backends, no Lance, no auto-promote."""
    shutil.rmtree(root / "lance", ignore_errors=True)
    path = root / "config.json"
    config = json.loads(path.read_text(), strict=False)
    config.update({"vector_backend": "sqlite-vec", "graph_backend": "sqlite",
                   "scale_engine_state": "local_core", "scale_auto_promote_enabled": False})
    if hopfield_unlimited:
        config.setdefault("hopfield", {})["skip_threshold"] = 1_000_000_000
    path.write_text(json.dumps(config, indent=2))


def clone(root: Path, factor: int, profile: str = PROFILE, *, hopfield_unlimited: bool = False) -> dict:
    """Grow ``root`` to ``factor`` x. Refuses a root that was not snapshotted or is already grown."""
    if profile != PROFILE:
        raise SystemExit("scale clone supports profile 'default' only")
    if not (root / "SNAPSHOT.json").exists():
        raise SystemExit(f"{root} is not a snapshot root (no SNAPSHOT.json)")
    if (root / "SCALE.json").exists():
        return json.loads((root / "SCALE.json").read_text())
    if factor < 2:
        raise SystemExit("factor must be >= 2")
    started = time.monotonic()
    con = _open_scratch(root)
    if con.execute("SELECT COUNT(*) FROM atomic_facts WHERE fact_id LIKE ?", (f"%{CLONE_MARK}%",)).fetchone()[0]:
        raise SystemExit("base store already contains clone-marked ids; rebuild the snapshot")
    base = _counts(con)
    base["orphan_facts"] = con.execute(ORPHAN_SQL, (PROFILE,)).fetchone()[0]
    order = ["memories", "atomic_facts", "FTS", "fact_importance", "fact_temporal_validity", "fact_hub_baseline",
             "fact_trust", "fact_retention", "provenance", "derivation_lineage", "temporal_events",
             "fact_entity_associations", "graph_edges", "association_edges", "SCENES"]
    for k in range(1, factor):
        for table in order:
            con.execute("BEGIN")
            if table == "FTS":
                _clone_expansion_fts(con, k)
            elif table == "SCENES":
                _clone_scenes(con, k)
            else:
                _clone_simple(con, table, k)
            con.commit()
    _clone_vectors(con, factor)
    con.execute(f"UPDATE canonical_entities SET fact_count = fact_count * {factor} WHERE profile_id = ?", (PROFILE,))
    con.execute("DELETE FROM activation_cache")
    con.commit()
    final = _counts(con)
    checks = preflight(con, base, final, factor)
    con.commit()  # preflight reads leave a transaction open; WAL cannot be set inside one
    con.execute("PRAGMA journal_mode=WAL")
    con.close()
    _neutralize_config(root, hopfield_unlimited=hopfield_unlimited)
    manifest = {
        "factor": factor, "base": base, "final": final, "checks": checks,
        "build_seconds": round(time.monotonic() - started, 1),
        "bytes": (root / "memory.db").stat().st_size, "hopfield_unlimited": hopfield_unlimited,
        "biases": ["disjoint graph copies", "global/shared clones visible to other profiles",
                   "lineage source_fact_ids_json copied verbatim", "bulk-built indexes slightly denser"],
        "not_measured": "daemon's Lance semantic path (harness uses sqlite-vec in both modes)",
    }
    (root / "SCALE.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def preflight(con: sqlite3.Connection, base: dict, final: dict, factor: int) -> dict:
    """Abort unless the clone is exactly factor x and structurally sound (recipe section 5)."""
    for table in ("atomic_facts", "graph_edges", "memories", "temporal_events", "fact_entity_associations",
                  "vectors"):
        if final[table] != base[table] * factor:
            raise SystemExit(f"scale preflight: {table} {final[table]} != {factor} x {base[table]}")
    con.execute("INSERT INTO atomic_facts_fts(atomic_facts_fts) VALUES('integrity-check')")
    quick = con.execute("PRAGMA quick_check").fetchone()[0]
    if quick != "ok":
        raise SystemExit(f"scale preflight: quick_check {quick}")
    # The real store already has facts whose memory row is missing (413 on 2026-12-11), so the
    # check is "clones add exactly factor x the base orphans", not "zero violations".
    orphans = con.execute(ORPHAN_SQL, (PROFILE,)).fetchone()[0]
    if orphans != base["orphan_facts"] * factor:
        raise SystemExit(f"scale preflight: {orphans} orphan facts, expected {base['orphan_facts'] * factor}")
    sample = con.execute(
        "SELECT em.fact_id, fe.embedding FROM embedding_metadata em JOIN fact_embeddings fe ON fe.rowid = em.vec_rowid "
        "WHERE em.profile_id = ? AND em.fact_id NOT LIKE ? LIMIT 1", (PROFILE, f"%{CLONE_MARK}%")).fetchone()
    hits = con.execute(
        "SELECT em.fact_id FROM fact_embeddings fe JOIN embedding_metadata em ON em.vec_rowid = fe.rowid "
        "WHERE fe.embedding MATCH ? AND fe.profile_id = ? AND k = ?", (sample[1], PROFILE, factor * 2)).fetchall()
    family = {h[0] for h in hits if h[0] == sample[0] or h[0].startswith(sample[0] + CLONE_MARK)}
    if len(family) != factor:
        raise SystemExit(f"scale preflight: KNN self-test found {len(family)} of {factor} copies")
    return {"quick_check": quick, "fts_integrity": "ok", "orphan_facts": orphans, "knn_self_test_copies": len(family)}
