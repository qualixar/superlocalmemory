# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Real relevance for what SLM puts into an agent's context (4.2.42, gate maths B1/B2/B5/B6).

The recall score is ``sigmoid(0.5 * weighted_RRF)`` and is never below 0.5, so a threshold on it
cannot tell a related memory from an unrelated one. This module gives the gate two absolute signals:

* ``sem``: the raw cosine between the query and the fact vectors (both L2-normalised);
* ``lex``: IDF coverage, ``sum(idf(t), t in q and f) / sum(idf(t), t in q)``, in [0, 1].

``gate`` keeps a memory only if its relevance clears the floor of its own kind AND is within
``REL_WINDOW`` of the best of that kind. Rank order (RRF) is not used here. Pure functions, no I/O,
except ``load_idf`` which reads document frequencies through a connection the caller passes.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

from superlocalmemory.core.topic_signature import _STOPWORDS as STOPWORDS

TAU_SEM = 0.60  # 4.2.43 (B3): 120 real pairs, recall 0.78 (0.65 kept 0.37)
TAU_LEX = 0.50
REL_WINDOW = 0.10
RULE_FLOOR_LEX = 0.25
AGE_BYPASS_EXTRA = 0.10
QUERY_MAX_TOKENS = 512
MIN_QUERY_CHARS = 16

HOOK_CAP_BYTES = 1500
HOOK_MAX_MEMS = 3
HOOK_MEM_MAX_CHARS = 400
INIT_CAP_BYTES = 6000
INIT_MAX_ROWS = 8
INIT_PREVIEW_CHARS = 160
RULES_MAX = 3
DECISIONS_MAX = 2
LITE_WINDOW_S = 600
LITE_CAP_BYTES = 600
#: Extra room at a session start for what the last session here was doing (hooks/handoff.py).
HANDOFF_BYTES = 1000

KIND_SEM = "sem"
KIND_LEX = "lex"

T = TypeVar("T")

_PASTE = re.compile(r"<pasted_content\b[^>]*>.*?</pasted_content[^>]*>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```.*?```", re.DOTALL)
_WORD = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class Relevance:
    rel: float
    kind: str  # "sem" | "lex"


def clean_query(prompt: str) -> str:
    """The prompt without pasted blocks and code fences, cut to ``QUERY_MAX_TOKENS`` words.

    Returns "" when less than ``MIN_QUERY_CHARS`` characters remain (nothing worth searching for).
    """
    text = _PASTE.sub(" ", prompt or "")
    text = _FENCE.sub(" ", text)
    words = text.split()[:QUERY_MAX_TOKENS]
    out = " ".join(words)
    return out if len(out) >= MIN_QUERY_CHARS else ""


def terms(text: str) -> tuple[str, ...]:
    """Lower-case words of two or more characters, without stopwords, in order, duplicates kept."""
    return tuple(w for w in (m.lower() for m in _WORD.findall(text or ""))
                 if len(w) >= 2 and w not in STOPWORDS)


def idf_coverage(q_terms: Sequence[str], f_terms: Sequence[str],
                 idf: Mapping[str, float], default_idf: float) -> float:
    """Share of the query's IDF mass that the fact covers; 0.0 for an empty query."""
    q = set(q_terms)
    if not q:
        return 0.0
    f = set(f_terms)

    def weight(t: str) -> float:
        return float(idf.get(t, default_idf))

    total = sum(weight(t) for t in q)
    if total <= 0.0:
        return 0.0
    return min(1.0, max(0.0, sum(weight(t) for t in q & f) / total))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Dot product of two L2-normalised vectors, clamped to [0, 1]; 0.0 on a length mismatch."""
    if not a or len(a) != len(b):
        return 0.0
    return min(1.0, max(0.0, sum(x * y for x, y in zip(a, b))))


def _fts_phrase(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


def load_idf(conn: sqlite3.Connection, q_terms: Sequence[str]) -> tuple[dict[str, float], float]:
    """``(idf by term, idf of an unseen term)`` from the keyword index of ``atomic_facts``.

    ``idf(t) = ln((N + 1) / (df + 1)) + 1``; an unseen term has df = 0. The document frequency of
    each query term is one FTS5 count (an index lookup), so no vocabulary table is needed. Any
    failure answers with a flat idf of 1.0, which makes ``idf_coverage`` a plain term overlap.
    """
    uniq = sorted(set(q_terms))
    try:
        n = int(conn.execute("SELECT COUNT(*) FROM atomic_facts").fetchone()[0])
        out: dict[str, float] = {}
        for t in uniq:
            df = int(conn.execute(
                "SELECT COUNT(*) FROM atomic_facts_fts WHERE atomic_facts_fts MATCH ?",
                (_fts_phrase(t),)).fetchone()[0])
            out[t] = math.log((n + 1) / (df + 1)) + 1.0
        return out, math.log(n + 1) + 1.0
    except sqlite3.Error:
        return {t: 1.0 for t in uniq}, 1.0


def lex_relevance(conn: sqlite3.Connection, query: str, fact_text: str) -> Relevance:
    """Lexical relevance of one fact to a cleaned query (kind ``lex``)."""
    q = terms(query)
    idf, default = load_idf(conn, q)
    return Relevance(idf_coverage(q, terms(fact_text), idf, default), KIND_LEX)


def _default_key(item: object) -> str:
    return str(getattr(item, "fact_id", "") or item)


def gate(cands: Sequence[tuple[T, Relevance, float]],
         key: Callable[[T], str] = _default_key,
         floors: Mapping[str, float] | None = None) -> tuple[T, ...]:
    """Keep ``rel >= max(floor[kind], top1[kind] - REL_WINDOW)``; order by (rel, importance, id).

    ``cands`` are ``(item, Relevance, importance)``. The best score is compared inside one kind
    only (a cosine is never compared with a coverage). An empty result means: inject nothing.
    """
    if not cands:
        return ()
    top: dict[str, float] = {}
    for _item, r, _imp in cands:
        top[r.kind] = max(top.get(r.kind, 0.0), r.rel)
    floor = {KIND_SEM: TAU_SEM, KIND_LEX: TAU_LEX, **(floors or {})}
    kept = [c for c in cands
            if c[1].rel >= max(floor.get(c[1].kind, TAU_LEX), top[c[1].kind] - REL_WINDOW)]
    kept.sort(key=lambda c: (-round(c[1].rel, 2), -c[2], key(c[0])))
    return tuple(c[0] for c in kept)


def cut_words(text: str, limit: int) -> str:
    """``text`` cut to at most ``limit`` characters at a word boundary, with "…" when cut."""
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut or text[:limit]) + "…"


def cut_bytes(text: str, cap: int) -> str:
    """``text`` cut so its UTF-8 size is at most ``cap`` bytes, at a word boundary, with "…"."""
    if len(text.encode("utf-8")) <= cap:
        return text
    mark = "…"
    room = cap - len(mark.encode("utf-8"))
    if room <= 0:
        return ""
    clipped = text.encode("utf-8")[:room].decode("utf-8", errors="ignore")
    head = clipped.rsplit(None, 1)[0] if " " in clipped.strip() else clipped
    if len(head) < len(clipped) // 2:  # one very long word: cut it, do not drop the line
        head = clipped
    return head.rstrip() + mark


def pack(sections: Sequence[tuple[str, str]], cap_bytes: int) -> str:
    """Join sections in order; the first that does not fit is cut at a word boundary, the rest dropped.

    Each section is ``(name, text)``; empty text is skipped. Total UTF-8 size is at most ``cap_bytes``.
    """
    out: list[str] = []
    used = 0
    for _name, text in sections:
        if not text:
            continue
        sep = 1 if out else 0
        room = cap_bytes - used - sep
        if room <= 0:
            break
        piece = cut_bytes(text, room)
        if not piece:
            break
        out.append(piece)
        used += sep + len(piece.encode("utf-8"))
        if piece != text:
            break
    return "\n".join(out)


def floors_from(cfg: Mapping[str, object] | None) -> dict[str, float]:
    """``{"sem": ..., "lex": ...}`` from the recall config; the constants when a key is absent."""
    cfg = cfg or {}
    return {KIND_SEM: float(cfg.get("relevance_floor_sem", TAU_SEM)),
            KIND_LEX: float(cfg.get("relevance_floor_lex", TAU_LEX))}


def result_relevance(result: object, q_terms: Sequence[str]) -> Relevance:
    """Relevance of one recall result: its raw cosine when the retriever measured it
    (``evidence["cosine"]``), else IDF-free term overlap of the fact text with the query."""
    cos = (getattr(result, "evidence", None) or {}).get("cosine")
    if isinstance(cos, (int, float)):
        return Relevance(min(1.0, max(0.0, float(cos))), KIND_SEM)
    text = str(getattr(getattr(result, "fact", None), "content", "") or "")
    return Relevance(idf_coverage(q_terms, terms(text), {}, 1.0), KIND_LEX)


def gate_rows(conn: sqlite3.Connection, query: str, rows: Sequence[Mapping[str, object]],
              ) -> list[tuple[Mapping[str, object], Relevance]]:
    """The rows (``fact_id``, ``content``, ``importance``) that pass the gate for ``query``, in order.

    Lexical relevance only (the hook path loads no model). An empty query injects nothing.
    Each answer is ``(row, Relevance)`` so the caller can print ``rel``, never importance.
    """
    return gate_results(conn, query, rows)


def gate_results(conn: sqlite3.Connection, query: str, rows: Sequence[Mapping[str, object]],
                 floors: Mapping[str, float] | None = None,
                 ) -> list[tuple[Mapping[str, object], Relevance]]:
    """Like ``gate_rows``, but a row that carries a numeric ``cosine`` is scored by it (kind
    ``sem``); the others by IDF coverage (kind ``lex``). 4.2.43 (B16): the per-prompt hook."""
    q = terms(query)
    if not q or not rows:
        return []
    idf, default = load_idf(conn, q)
    scored = []
    for r in rows:
        cos = r.get("cosine")
        if isinstance(cos, (int, float)) and not isinstance(cos, bool):
            rel = Relevance(min(1.0, max(0.0, float(cos))), KIND_SEM)
        else:
            rel = Relevance(idf_coverage(q, terms(str(r.get("content") or "")), idf, default),
                            KIND_LEX)
        scored.append((r, rel, float(r.get("importance") or 0.0)))
    by_id = {id(r): rel for r, rel, _ in scored}
    kept = gate(scored, key=lambda r: str(r.get("fact_id") or ""), floors=floors)
    return [(r, by_id[id(r)]) for r in kept]
