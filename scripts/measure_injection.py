#!/usr/bin/env python3
# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""4.2.42 gate maths SLM-PROVE: bytes of the session-start hook block for a list of prompts.

Run it twice, once for each code tree, against a COPY of the store (never the live one: the
command records injection receipts):

  SLM_DATA_DIR=/scratch/slmdata PYTHONPATH=<tree>/src python scripts/measure_injection.py \
      --prompts prompts.json --cwd ~/Documents --mode query|project
  ``--mode project`` is what the 4.2.41 hook sent as the query (the folder name); ``--mode query``
  sends the prompt, as 4.2.42 does.

Prints one JSON line per prompt: its hash, the bytes, the number of memory lines and the
"source changed" lines. It prints no memory text.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import sys
from argparse import Namespace
from pathlib import Path


def measure(prompts: list[dict], cwd: str, mode: str) -> list[dict]:
    from superlocalmemory.cli.commands import cmd_session_context

    os.environ["CLAUDE_PROJECT_DIR"] = cwd
    out = []
    for item in prompts:
        query = item["text"] if mode == "query" else os.path.basename(cwd.rstrip("/"))
        args = Namespace(json=False, full=False, query=query, max_age_days=30, project_dir=cwd)
        if mode == "query":
            args.query_stdin = False
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cmd_session_context(args)
        text = buf.getvalue()
        out.append({"hash": item["hash"], "bytes": len(text.encode("utf-8")),
                    "memory_lines": len(re.findall(r"^- ", text, re.M)),
                    "source_changed_lines": text.count("[source ")})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--cwd", default=str(Path.home() / "Documents"))
    ap.add_argument("--mode", choices=("query", "project"), required=True)
    ap.add_argument("--pick", type=int, default=5)
    args = ap.parse_args()
    import superlocalmemory

    sys.stderr.write(f"code: {superlocalmemory.__file__}\n")
    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))[: args.pick]
    for row in measure(prompts, args.cwd, args.mode):
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
