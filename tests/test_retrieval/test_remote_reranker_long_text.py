# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""One text over the endpoint's token limit does not switch reranking off (#369)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from superlocalmemory.retrieval import remote_reranker as rr
from superlocalmemory.storage.models import AtomicFact


@pytest.fixture()
def endpoint():
    """A real server that answers 400 for the whole request if one pair is too long."""
    seen, limit = [], [2000]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            ok = all(len(body["query"]) + len(d) <= limit[0] for d in body["documents"])
            out = json.dumps({"results": [
                {"index": i, "relevance_score": float("port" in d)}
                for i, d in enumerate(body["documents"])]} if ok else {"error": "too long"}).encode()
            self.send_response(200 if ok else 400)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield rr.RemoteReranker("m", f"http://127.0.0.1:{server.server_port}/v1"), seen, limit
    server.shutdown()
    server.server_close()
    thread.join(5)


SHORT = [(AtomicFact(content="lunch is at noon"), 0.9), (AtomicFact(content="the port is 8081"), 0.1)]
LONG = [(AtomicFact(content="word " * 2000), 0.5)]


def test_a_long_text_is_shortened_and_the_endpoint_is_never_paused(endpoint):
    reranker, seen, _limit = endpoint
    for facts in (SHORT + LONG,) * 4 + (SHORT,):
        ranked, applied, why = reranker.rerank_with_status("which port?", facts)
        assert applied and ranked[0][0].content == "the port is 8081", why
    assert "the port is 8081" in seen[1]["documents"], "a text that fits is not touched"


def test_texts_that_fit_are_sent_once_and_whole(endpoint):
    reranker, seen, limit = endpoint
    limit[0] = 100_000
    assert reranker.rerank_with_status("which port?", SHORT + LONG)[1]
    assert len(seen) == 1 and max(map(len, seen[0]["documents"])) == 10_000


def test_a_much_smaller_limit_is_found(endpoint):
    reranker, seen, limit = endpoint
    limit[0] = 400
    assert reranker.rerank_with_status("which port?", SHORT + LONG)[1] and len(seen) < 10


def test_a_400_with_another_cause_still_fails_after_a_few_tries(endpoint):
    reranker, seen, limit = endpoint
    limit[0] = -1
    assert not reranker.rerank_with_status("which port?", SHORT + LONG)[1]
    assert len(seen) <= 10
