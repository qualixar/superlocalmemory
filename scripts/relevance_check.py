#!/usr/bin/env python3
# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""4.2.42 gate maths B3: a read-only sanity check of the lexical relevance floor.

Two steps, both read-only on the store (it is opened ``mode=ro``; nothing is written to it):

  candidates  --db memory.db --prompts pool.json --pick 20 --top 6 --out cands.json
      For each prompt, the top facts by keyword rank (FTS5 bm25) with their ``rel_lex``. The output
      holds prompt and fact TEXT: keep it in a scratch folder, never commit it.
  report      --labels tests/fixtures/relevance_check_labels.jsonl
      Reads the labels (prompt hash, fact id, rel_lex, label 0/1; no text) and prints, for each
      TAU_LEX in the sweep, pair precision, pair recall and the empty-correct rate with Wilson
      95% intervals. It needs no store, so CI can regenerate the table.

n = 20 prompts is a sanity check, not a statistical fit. The semantic floor (cosine) is NOT swept
here: it needs the embedding model, which a script does not load.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from superlocalmemory.core import relevance as rv  # noqa: E402

SWEEP_LEX = (0.30, 0.40, 0.50, 0.60)
Z = 1.96


def wilson(k: int, n: int, z: float = Z) -> tuple[float, float, float]:
    """``(p, low, high)``: the share k/n and its Wilson score interval."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    denom = 1 + z * z / n
    return p, max(0.0, (centre - spread) / denom), min(1.0, (centre + spread) / denom)


def _fts_query(terms: list[str]) -> str:
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)


def cmd_candidates(args: argparse.Namespace) -> int:
    pool = json.loads(Path(args.prompts).read_text(encoding="utf-8"))[: args.pick]
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    out = []
    for item in pool:
        q = rv.terms(item["text"])
        idf, default = rv.load_idf(conn, q)
        rare = sorted(set(q), key=lambda t: -idf.get(t, default))[:12]
        rows = conn.execute(
            "SELECT f.fact_id, f.content FROM atomic_facts_fts JOIN atomic_facts f "
            "ON f.rowid = atomic_facts_fts.rowid WHERE atomic_facts_fts MATCH ? "
            "AND f.lifecycle = 'active' AND COALESCE(f.memory_kind, '') != 'run_log' "
            "ORDER BY bm25(atomic_facts_fts) LIMIT ?", (_fts_query(rare), args.top)).fetchall()
        cands = [{"fact_id": r["fact_id"], "text": r["content"],
                  "rel_lex": round(rv.idf_coverage(q, rv.terms(r["content"]), idf, default), 4)}
                 for r in rows]
        out.append({"hash": item["hash"], "prompt": item["text"], "cands": cands})
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{len(out)} prompts, {sum(len(o['cands']) for o in out)} pairs -> {args.out}")
    return 0


def sweep(rows: list[dict]) -> list[dict]:
    """Table rows for each TAU_LEX over labelled pairs (``hash``, ``rel_lex``, ``label``)."""
    by_prompt: dict[str, list[dict]] = {}
    for r in rows:
        by_prompt.setdefault(r["hash"], []).append(r)
    has_relevant = {h for h, rs in by_prompt.items() if any(x["label"] for x in rs)}
    empty_prompts = [h for h in by_prompt if h not in has_relevant]
    table = []
    for tau in SWEEP_LEX:
        kept = injected = 0
        tp = fp = fn = 0
        for h, rs in by_prompt.items():
            top = max(x["rel_lex"] for x in rs)
            keep = [x for x in rs if x["rel_lex"] >= max(tau, top - rv.REL_WINDOW)]
            kept_ids = {id(x) for x in keep}
            for x in rs:
                if id(x) in kept_ids:
                    tp += x["label"]
                    fp += 1 - x["label"]
                elif x["label"]:
                    fn += 1
            injected += bool(keep) and h in has_relevant
        empty_ok = sum(1 for h in empty_prompts
                       if not any(x["rel_lex"] >= max(tau, max(y["rel_lex"] for y in by_prompt[h])
                                                      - rv.REL_WINDOW) for x in by_prompt[h]))
        table.append({"tau_lex": tau, "precision": wilson(tp, tp + fp), "recall": wilson(tp, tp + fn),
                      "empty_correct": wilson(empty_ok, len(empty_prompts)),
                      "empty_n": len(empty_prompts), "pairs": len(rows)})
    return table


def render(table: list[dict]) -> str:
    def cell(t: tuple[float, float, float]) -> str:
        return f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
    lines = ["| TAU_LEX | pair precision | pair recall | empty-correct |", "|---|---|---|---|"]
    for r in table:
        lines.append(f"| {r['tau_lex']:.2f} | {cell(r['precision'])} | {cell(r['recall'])} | "
                     f"{cell(r['empty_correct'])} (n={r['empty_n']}) |")
    lines.append(f"\n{table[0]['pairs']} labelled pairs. n=20 is a sanity check, not a statistical fit. "
                 "The semantic floor is not swept here.")
    return "\n".join(lines)


def choose_tau(table: list[dict], min_recall: float = 0.70) -> float | None:
    """The highest TAU_LEX whose pair recall is at least ``min_recall``; None when none reaches it."""
    ok = [r["tau_lex"] for r in table if r["recall"][0] >= min_recall]
    return max(ok) if ok else None


def cmd_report(args: argparse.Namespace) -> int:
    rows = [json.loads(line) for line in Path(args.labels).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    table = sweep(rows)
    print(render(table))
    tau = choose_tau(table)
    print("\nNo TAU_LEX in the sweep reaches pair recall 0.70: CONSTANT-FAIL, keep the default."
          if tau is None else f"\nHighest TAU_LEX with recall >= 0.70: {tau:.2f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--db", required=True)
    c.add_argument("--prompts", required=True)
    c.add_argument("--pick", type=int, default=20)
    c.add_argument("--top", type=int, default=6)
    c.add_argument("--out", required=True)
    c.set_defaults(fn=cmd_candidates)
    r = sub.add_parser("report")
    r.add_argument("--labels", default="tests/fixtures/relevance_check_labels.jsonl")
    r.set_defaults(fn=cmd_report)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
