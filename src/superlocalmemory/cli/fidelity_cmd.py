# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""``slm db fidelity`` — facts that do not say what their memory said.

    slm db fidelity [--profile P] [--limit N] [--json]
    slm db fidelity --withhold FACT_ID     (with SLM stopped)
    slm db fidelity --release FACT_ID      (with SLM stopped)
    slm db fidelity --release-quotes       (with SLM stopped)

The listing is read-only and safe while the daemon runs. It shows two groups:

* **withheld** — derived facts the write path kept out of answers because they
  changed numbers, dates, attribution, negation, order or status;
* **to review** — older live facts that fail the check today: an unstated
  date or measurement, a dropped "never", a reversed order, a lost
  "previously". Recall marks each one ``source_fidelity_unverified:<reasons>``
  in its ``evidence_chain``. Older facts, written before the check existed,
  are listed here too. Nothing about them is changed automatically: a model
  must not rewrite what you stored. ``--withhold FACT_ID`` takes one out of
  answers (undo with ``--release``); or correct it with ``slm update FACT_ID
  "..."`` (a reviewable, undoable correction) and finish with
  ``slm review-correction``.

``--release`` puts a withheld fact back into answers when you judge it correct.
It is recorded, so the same fact is not withheld again.

``--release-quotes`` does that for every withheld fact that is a whole sentence of its
memory with the speaker's name in front (``[Assistant]: ...``). Versions before 4.2.47
withheld those by mistake (#366).
"""

from __future__ import annotations

import json
import sqlite3
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

from superlocalmemory.core.source_fidelity_guard import REASON_PREFIX, RELEASED_PREFIX
from superlocalmemory.encoding.source_fidelity import (
    check_fact_against_source,
    is_labelled_sentence,
)


def register_db_fidelity_parser(db_sub: Any) -> None:
    """Attach ``slm db fidelity``. Called from cli/main.py."""
    p = db_sub.add_parser(
        "fidelity",
        help="List facts that changed what their memory said (numbers, dates, 'never')",
    )
    p.add_argument("--profile", default="", help="Workspace to check. Default: all")
    p.add_argument("--limit", type=int, default=50, help="Rows to show per group")
    p.add_argument("--release", default="", metavar="FACT_ID",
                   help="Put a withheld fact back into answers (SLM must be stopped)")
    p.add_argument("--release-quotes", action="store_true",
                   help="Put back every withheld fact that is an exact, labelled sentence of its "
                        "memory (SLM must be stopped)")
    p.add_argument("--withhold", default="", metavar="FACT_ID",
                   help="Take a listed fact out of answers, undoably (SLM must be stopped)")
    p.add_argument("--json", action="store_true", help="machine-readable output")


def _connect_read_only(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _withheld(conn: sqlite3.Connection, profile: str, limit: int) -> tuple[int, list[dict]]:
    if "derivation_lineage" not in {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }:
        return 0, []
    sql = (
        "SELECT DISTINCT l.object_id AS fact_id, l.profile_id, l.unresolved_reason "
        "FROM derivation_lineage l JOIN atomic_facts f ON f.fact_id = l.object_id "
        "WHERE l.object_type = 'fact' AND l.unresolved_reason LIKE ? "
        "AND COALESCE(f.quarantined, 0) = 1"
    )
    params: list[Any] = [REASON_PREFIX + "%"]
    if profile:
        sql += " AND l.profile_id = ?"
        params.append(profile)
    rows = [dict(r) for r in conn.execute(sql + " ORDER BY l.created_at", params)]
    return len(rows), [
        {"fact_id": r["fact_id"], "profile_id": r["profile_id"],
         "reasons": r["unresolved_reason"][len(REASON_PREFIX):].split("+")}
        for r in rows[:limit]
    ]


def _to_review(conn: sqlite3.Connection, profile: str, limit: int) -> tuple[int, list[dict]]:
    """Live facts that fail the check against their parent memory today."""
    live = "COALESCE(f.quarantined, 0) = 0" if "quarantined" in _columns(conn, "atomic_facts") \
        else "1 = 1"
    sql = (
        "SELECT f.fact_id, f.profile_id, f.content, f.observation_date, "
        "m.content AS source, m.speaker, m.role "
        "FROM atomic_facts f JOIN memories m ON m.memory_id = f.memory_id "
        f"WHERE {live}"
    )
    params: list[Any] = []
    if "derivation_lineage" in {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }:
        sql += (" AND NOT EXISTS (SELECT 1 FROM derivation_lineage l "
                "WHERE l.object_type='fact' AND l.object_id=f.fact_id "
                "AND l.profile_id=f.profile_id AND l.unresolved_reason LIKE ?)")
        params.append(RELEASED_PREFIX + "%")
    if profile:
        sql += " AND f.profile_id = ?"
        params.append(profile)
    found: list[dict] = []
    total = 0
    for row in conn.execute(sql + " ORDER BY f.created_at", params):
        fact, source = row["content"] or "", row["source"] or ""
        if not fact or not source:
            continue
        from superlocalmemory.encoding.speaker_spans import with_actor

        report = check_fact_against_source(
            fact, with_actor(source, row["speaker"] or "", row["role"] or "user"),
            reference_date=row["observation_date"],
        )
        if report.ok:
            continue
        total += 1
        if len(found) < limit:
            found.append({"fact_id": row["fact_id"], "profile_id": row["profile_id"],
                          "reasons": list(report.reasons)})
    return total, found


_STOP_FIRST = ("SLM is running. Stop it first (`slm serve stop`), then run "
               "`slm db fidelity` again.")


def _daemon_running() -> bool:
    from superlocalmemory.cli.daemon import owned_daemon_process_alive

    return bool(owned_daemon_process_alive())


def _withhold(db_path: str, fact_id: str) -> tuple[bool, str]:
    """Withhold one fact that fails the check today; recorded so --release undoes it."""
    if _daemon_running():
        return False, _STOP_FIRST
    from superlocalmemory.core.derivation_lineage import _record

    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        row = conn.execute(
            "SELECT f.profile_id, f.content, m.content AS source, "
            "COALESCE(f.quarantined, 0) AS quarantined FROM atomic_facts f "
            "JOIN memories m ON m.memory_id = f.memory_id WHERE f.fact_id = ?",
            (fact_id,),
        ).fetchone()
        if row is None:
            return False, f"{fact_id} is not a fact with a source memory in this store."
        if row["quarantined"]:
            return False, f"{fact_id} is already withheld."
        report = check_fact_against_source(row["content"] or "", row["source"] or "")
        if report.ok:
            return False, f"{fact_id} says what its memory said; nothing to withhold."
        with conn:
            conn.execute("UPDATE atomic_facts SET quarantined = 1 WHERE fact_id = ?", (fact_id,))
            _record(conn, profile_id=row["profile_id"], object_type="fact", object_id=fact_id,
                    operation_id="slm-db-fidelity", derivation_version="review",
                    source_status="unresolved",
                    unresolved_reason=REASON_PREFIX + "+".join(report.reasons))
        return True, f"{fact_id} is out of answers. Undo: slm db fidelity --release {fact_id}"
    finally:
        conn.close()


def _release(db_path: str, fact_id: str) -> tuple[bool, str]:
    if _daemon_running():
        return False, _STOP_FIRST
    conn = sqlite3.connect(db_path, timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        rows = conn.execute(
            "SELECT lineage_id, unresolved_reason FROM derivation_lineage "
            "WHERE object_type='fact' AND object_id=? AND unresolved_reason LIKE ?",
            (fact_id, REASON_PREFIX + "%"),
        ).fetchall()
        if not rows:
            return False, f"{fact_id} was not withheld by the source check; nothing to release."
        with conn:
            _put_back(conn, fact_id, rows)
        return True, f"{fact_id} is back in answers. The release is recorded."
    finally:
        conn.close()


def _put_back(conn: sqlite3.Connection, fact_id: str, rows: list) -> None:
    """Un-withhold one fact and record it. The caller owns the transaction."""
    conn.execute("UPDATE atomic_facts SET quarantined = 0 WHERE fact_id = ?", (fact_id,))
    for lineage_id, reason in rows:
        conn.execute(
            "UPDATE derivation_lineage SET unresolved_reason = ? WHERE lineage_id = ?",
            (RELEASED_PREFIX + reason[len(REASON_PREFIX):], lineage_id),
        )


def _release_quotes(db_path: str, profile: str = "") -> tuple[bool, str]:
    """Release every withheld fact that is a labelled sentence of its own memory."""
    if _daemon_running():
        return False, _STOP_FIRST
    from superlocalmemory.encoding.speaker_spans import with_actor

    conn = sqlite3.connect(db_path, timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        withheld: dict[str, list] = {}
        for fact_id, lineage_id, reason in conn.execute(
                "SELECT l.object_id, l.lineage_id, l.unresolved_reason FROM derivation_lineage l "
                "JOIN atomic_facts f ON f.fact_id = l.object_id WHERE l.object_type = 'fact' "
                "AND l.unresolved_reason LIKE ? AND COALESCE(f.quarantined, 0) = 1 "
                "AND (? = '' OR f.profile_id = ?)", (REASON_PREFIX + "%", profile, profile)):
            withheld.setdefault(fact_id, []).append((lineage_id, reason))
        done = 0
        with conn:
            for fact_id, rows in withheld.items():
                row = conn.execute(
                    "SELECT f.content, m.content, m.speaker, m.role FROM atomic_facts f "
                    "JOIN memories m ON m.memory_id = f.memory_id WHERE f.fact_id = ?",
                    (fact_id,)).fetchone()
                if row and is_labelled_sentence(
                        row[0] or "", with_actor(row[1] or "", row[2] or "", row[3] or "user")):
                    _put_back(conn, fact_id, rows)
                    done += 1
        return True, (f"{done} of {len(withheld)} withheld facts are exact quotes and are back in "
                      "answers. Search by meaning finds them as SLM indexes them in the background.")
    finally:
        conn.close()


def _print_group(title: str, total: int, rows: list[dict], hint: str) -> None:
    print(f"{title}: {total}")
    for row in rows:
        print(f"  {row['fact_id']}  [{row['profile_id']}]  {', '.join(row['reasons'])}")
    if total > len(rows):
        print(f"  ... {total - len(rows)} more (use --limit)")
    if total:
        print(f"  {hint}")


def cmd_db_fidelity(args: Namespace) -> int:
    """Entry point for ``slm db fidelity``. Returns the process exit code."""
    from superlocalmemory.core.config import SLMConfig

    db_path = str(SLMConfig.load().db_path)
    as_json = bool(getattr(args, "json", False))
    for flag, action in (("release", _release), ("withhold", _withhold)):
        fact_id = str(getattr(args, flag, "") or "").strip()
        if fact_id:
            ok, message = action(db_path, fact_id)
            if as_json:
                print(json.dumps({"ok": ok, "fact_id": fact_id, "message": message}))
            else:
                print(f"[slm] {message}")
            return 0 if ok else 1

    profile = str(getattr(args, "profile", "") or "").strip()
    if getattr(args, "release_quotes", False):
        ok, message = _release_quotes(db_path, profile)
        print(json.dumps({"ok": ok, "message": message}) if as_json else f"[slm] {message}")
        return 0 if ok else 1
    limit = max(1, int(getattr(args, "limit", 50) or 50))
    if not Path(db_path).exists():
        print(json.dumps({"ok": True, "withheld": {"total": 0, "facts": []},
                          "to_review": {"total": 0, "facts": []}}) if as_json
              else "No memories yet; nothing to check.")
        return 0
    try:
        conn = _connect_read_only(db_path)
    except sqlite3.Error as exc:
        print(f"[slm] could not open the memory store read-only: {exc}", file=sys.stderr)
        return 1
    try:
        withheld_total, withheld = _withheld(conn, profile, limit)
        review_total, review = _to_review(conn, profile, limit)
    finally:
        conn.close()
    if as_json:
        print(json.dumps({
            "ok": True,
            "withheld": {"total": withheld_total, "facts": withheld},
            "to_review": {"total": review_total, "facts": review},
        }))
        return 0
    _print_group("Withheld from answers", withheld_total, withheld,
                 "Correct ones: slm db fidelity --release FACT_ID (with SLM stopped)")
    _print_group("In answers, marked unverified", review_total, review,
                 "Review: slm db fidelity --withhold FACT_ID (undoable), or "
                 'slm update FACT_ID "the right text" then slm review-correction')
    if not withheld_total and not review_total:
        print("Every fact says what its memory said.")
    return 0


__all__ = ["RELEASED_PREFIX", "cmd_db_fidelity", "register_db_fidelity_parser"]
