# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""Issue #360: your own answer-check endpoint instead of Jev.

Jev stays the default and is never replaced on its own. Someone who runs a
service that speaks Jev's System One protocol can point the answer check at
it ("custom"). Its key is optional, a loopback address needs no consent, and
its answers are not calibrated against Jev's thresholds: until it is measured
on this store it reports confidence but never makes a recall abstain.

Every transport is an ``httpx.MockTransport``; nothing touches the network.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from superlocalmemory.core import answer_check_state, egress_notice, judge_selection
from superlocalmemory.core.judge_keys import JudgeKeyStore
from superlocalmemory.retrieval import jev_judge
from superlocalmemory.retrieval.answer_check_status import STATUS_JUDGED, STATUS_OFF
from superlocalmemory.retrieval.jev_judge import (
    CUSTOM_BACKEND,
    CUSTOM_PROVIDER,
    JevSufficiencyJudge,
    check_connection,
    custom_endpoint_problem,
    endpoint_needs_consent,
)
from superlocalmemory.retrieval.judge_calibration_file import BACKENDS
from superlocalmemory.retrieval.judge_recipe import UNMEASURED, JudgeDocument

LOCAL = "http://127.0.0.1:8072/v1/systemone"
REMOTE = "https://decisions.example.com/v1/systemone"
OWN_KEY = "own-" + "k3Y9x8W7" * 4


class _Endpoint:
    """A System One-shaped endpoint that answers every memory with ``score``."""

    def __init__(self, *, model: str = "StartLux-Decision", score: float = 0.9) -> None:
        self.requests: list[httpx.Request] = []
        self.model = model
        self.score = score
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = json.loads(request.content)
        answers = {k: {"type": "noul", "noul": self.score} for k in body["questions"]}
        return httpx.Response(200, json={"model": self.model, "answers": answers})

    def bodies(self) -> list[dict]:
        return [json.loads(r.content) for r in self.requests]


@pytest.fixture(autouse=True)
def _no_shared_judge(monkeypatch):
    # build_sufficiency_judge keeps one judge per process; never leak ours.
    monkeypatch.setattr(judge_selection, "_live", None)


@pytest.fixture
def keys(tmp_path) -> JudgeKeyStore:
    return JudgeKeyStore(slm_home=tmp_path / "keys")


def _own(keys, endpoint: _Endpoint, *, url: str = LOCAL, model: str = "", **kw):
    return JevSufficiencyJudge(provider=CUSTOM_PROVIDER, key_store=keys,
                               transport=endpoint.transport, endpoint=url, model=model, **kw)


def _docs(*texts: str) -> list[JudgeDocument]:
    return [JudgeDocument(content=t) for t in texts]


# -- the address -------------------------------------------------------------

@pytest.mark.parametrize("url", [
    LOCAL, "http://localhost:9000/x", "http://[::1]:8072/v1/systemone", REMOTE,
])
def test_usable_addresses(url):
    assert custom_endpoint_problem(url) == ""


@pytest.mark.parametrize("url, words", [
    ("", "No endpoint"),
    ("   ", "No endpoint"),
    (None, "No endpoint"),
    ("ftp://127.0.0.1/x", "http:// or https://"),
    ("127.0.0.1:8072", "http:// or https://"),
    ("https:///v1", "no host"),
    ("https://user:pw@decisions.example.com/v1", "user name or key"),
    # Plain http only to this machine: elsewhere memories would cross the
    # network unencrypted.
    ("http://decisions.example.com/v1", "https://"),
    ("http://192.168.1.20:8072/v1", "https://"),
])
def test_unusable_addresses_say_what_is_wrong(url, words):
    assert words in custom_endpoint_problem(url)


def test_only_an_address_off_this_machine_needs_consent():
    assert endpoint_needs_consent(LOCAL) is False
    assert endpoint_needs_consent("http://localhost:1/x") is False
    assert endpoint_needs_consent(REMOTE) is True


def test_a_bad_address_is_refused_when_the_judge_is_built(keys):
    with pytest.raises(ValueError):
        _own(keys, _Endpoint(), url="http://decisions.example.com/v1")


# -- the request ---------------------------------------------------------------

def test_no_key_means_no_authorization_header_and_the_check_still_runs(keys):
    endpoint = _Endpoint()
    judge = _own(keys, endpoint)
    try:
        assert judge.ready is True
        outcome = judge.assess("Where is the launch?", _docs("The launch is in Pune."))
    finally:
        judge.shutdown()
    assert outcome.status == STATUS_JUDGED
    assert outcome.verdict.probabilities == (0.9,)
    assert len(endpoint.requests) == 1
    request = endpoint.requests[0]
    assert str(request.url) == LOCAL
    assert "authorization" not in {k.lower() for k in request.headers}


def test_a_saved_key_is_sent_as_a_bearer_token(keys):
    keys.set_key(CUSTOM_PROVIDER, OWN_KEY)
    endpoint = _Endpoint()
    judge = _own(keys, endpoint)
    try:
        judge.assess("q?", _docs("a memory"))
    finally:
        judge.shutdown()
    assert endpoint.requests[0].headers["authorization"] == f"Bearer {OWN_KEY}"


def test_the_named_model_is_asked_for_and_only_it_is_accepted(keys):
    endpoint = _Endpoint(model="StartLux-Decision")
    judge = _own(keys, endpoint, model="StartLux-Decision")
    try:
        assert judge.assess("q?", _docs("m")).status == STATUS_JUDGED
        endpoint.model = "something-else"
        assert judge.assess("q?", _docs("m")).verdict is None
    finally:
        judge.shutdown()
    assert {b["model"] for b in endpoint.bodies()} == {"StartLux-Decision"}


def test_with_no_model_named_the_default_is_sent_and_any_model_accepted(keys):
    endpoint = _Endpoint(model="whatever-it-is")
    judge = _own(keys, endpoint)
    try:
        outcome = judge.assess("q?", _docs("m"))
    finally:
        judge.shutdown()
    assert outcome.status == STATUS_JUDGED
    assert endpoint.bodies()[0]["model"] == jev_judge.CUSTOM_DEFAULT_MODEL


def test_an_answer_with_no_model_name_is_refused(keys):
    endpoint = _Endpoint(model="")
    judge = _own(keys, endpoint)
    try:
        assert judge.assess("q?", _docs("m")).verdict is None
    finally:
        judge.shutdown()


# -- not calibrated against Jev ------------------------------------------------

def test_it_never_borrows_jevs_threshold_so_it_cannot_abstain(keys):
    endpoint = _Endpoint(score=0.01)
    judge = _own(keys, endpoint)
    try:
        verdict = judge.assess("q?", _docs("m")).verdict
    finally:
        judge.shutdown()
    assert verdict.threshold == UNMEASURED.threshold
    assert verdict.calibration_status == UNMEASURED.status
    assert verdict.calibration_id.startswith("jev:custom:")


def test_it_can_be_measured_on_this_store():
    assert CUSTOM_BACKEND in BACKENDS
    assert "jev" in BACKENDS  # Jev's own entry is untouched


def test_it_never_reorders_and_never_serves_the_background_judges(keys):
    endpoint = _Endpoint()
    judge = _own(keys, endpoint, rerank_k=20)
    try:
        assert judge.rerank_k == 0
        assert judge.rerank_and_judge("q?", _docs("a", "b", "c")) is None
        assert judge.ask_kinds(["a"], object(), [0], consent=True) is None
        assert judge.ask_ladder(object(), [object()], consent=True) is None
    finally:
        judge.shutdown()
    assert endpoint.requests == []


# -- the stored choice ---------------------------------------------------------

def _store(state_dir, **values) -> None:
    base = {"sufficiency_judge": "jev", "sufficiency_jev_provider": "custom",
            "sufficiency_jev_endpoint": LOCAL, "sufficiency_jev_model": "",
            "sufficiency_jev_consent": False}
    answer_check_state.update(state_dir, lambda current: {**current, **base, **values},
                              seed=lambda: {})


def test_a_local_endpoint_runs_without_consent(keys, tmp_path):
    _store(tmp_path)
    endpoint = _Endpoint()
    judge = _own(keys, endpoint, state_dir=tmp_path)
    try:
        assert judge.assess("q?", _docs("m")).status == STATUS_JUDGED
    finally:
        judge.shutdown()


def test_a_remote_endpoint_sends_nothing_without_consent(keys, tmp_path):
    _store(tmp_path, sufficiency_jev_endpoint=REMOTE)
    endpoint = _Endpoint()
    judge = _own(keys, endpoint, url=REMOTE, state_dir=tmp_path)
    try:
        assert judge.assess("q?", _docs("m")).status == STATUS_OFF
        _store(tmp_path, sufficiency_jev_endpoint=REMOTE, sufficiency_jev_consent=True)
        assert judge.assess("q?", _docs("m")).status == STATUS_JUDGED
    finally:
        judge.shutdown()
    assert len(endpoint.requests) == 1


@pytest.mark.parametrize("change", [
    {"sufficiency_jev_endpoint": "http://127.0.0.1:9999/other"},
    {"sufficiency_jev_model": "another-model"},
    {"sufficiency_jev_provider": "typesafe"},
    {"sufficiency_judge": "off"},
])
def test_a_changed_or_removed_endpoint_stops_a_judge_built_before(keys, tmp_path, change):
    _store(tmp_path)
    endpoint = _Endpoint()
    judge = _own(keys, endpoint, state_dir=tmp_path)
    try:
        _store(tmp_path, **change)
        assert judge.assess("q?", _docs("m")).status == STATUS_OFF
    finally:
        judge.shutdown()
    assert endpoint.requests == []


# -- choosing it ---------------------------------------------------------------

def _config(**values):
    base = {"sufficiency_judge": "jev", "sufficiency_jev_provider": "custom",
            "sufficiency_jev_endpoint": LOCAL, "sufficiency_jev_model": "",
            "sufficiency_jev_consent": False, "sufficiency_jev_rerank": True,
            "sufficiency_jev_rerank_consent": True, "sufficiency_jev_rerank_k": 20,
            "sufficiency_jev_timeout_s": 2.0}
    return SimpleNamespace(**{**base, **values})


def test_jev_is_still_the_default_provider():
    from superlocalmemory.core.config import RetrievalConfig

    default = RetrievalConfig()
    assert default.sufficiency_jev_provider == "typesafe"
    assert default.sufficiency_jev_endpoint == ""
    assert default.sufficiency_jev_model == ""


def test_the_endpoint_and_model_are_kept_with_the_answer_check_settings():
    assert {"sufficiency_jev_endpoint", "sufficiency_jev_model"} <= set(
        answer_check_state.field_defaults())


def test_a_local_own_endpoint_is_built_with_no_key_and_no_consent(monkeypatch):
    built = []
    monkeypatch.setattr(judge_selection, "_construct_jev",
                        lambda *a, **kw: built.append((a, kw)) or object())
    assert judge_selection.resolve_judge_mode(_config()) == "jev"
    assert judge_selection.build_sufficiency_judge(_config()) is not None
    (args, kwargs), = built
    assert args[0] == "custom"
    assert args[3] == 0  # an own endpoint never reorders
    assert kwargs == {"endpoint": LOCAL, "model": ""}


@pytest.mark.parametrize("values", [
    {"sufficiency_jev_endpoint": ""},
    {"sufficiency_jev_endpoint": "http://decisions.example.com/v1"},
    {"sufficiency_jev_endpoint": REMOTE},  # off the machine and no consent
    {"sufficiency_jev_endpoint": REMOTE, "sufficiency_jev_consent": "true"},
])
def test_an_unusable_or_unagreed_own_endpoint_is_off(monkeypatch, values):
    monkeypatch.setattr(judge_selection, "_construct_jev",
                        lambda *a, **kw: pytest.fail("must not be built"))
    assert judge_selection.resolve_judge_mode(_config(**values)) == "off"
    assert judge_selection.build_sufficiency_judge(_config(**values)) is None


def test_a_remote_own_endpoint_with_consent_is_built(monkeypatch):
    built = []
    monkeypatch.setattr(judge_selection, "_construct_jev",
                        lambda *a, **kw: built.append(kw) or object())
    cfg = _config(sufficiency_jev_endpoint=REMOTE, sufficiency_jev_consent=True)
    assert judge_selection.build_sufficiency_judge(cfg) is not None
    assert built == [{"endpoint": REMOTE, "model": ""}]


def test_no_reordering_judge_is_built_for_an_own_endpoint(monkeypatch):
    monkeypatch.setattr(judge_selection, "_construct_jev",
                        lambda *a, **kw: pytest.fail("must not be built"))
    assert judge_selection.jev_rerank_k(_config()) == 0
    assert judge_selection.session_rank_judge(_config(), 1.5) is None


# -- what SLM says leaves the machine -------------------------------------------

def test_a_local_own_endpoint_is_not_reported_as_sending_memories_out():
    cfg = _config(sufficiency_jev_consent=True)
    assert egress_notice.online_check_on(cfg) is False
    assert egress_notice.online_check_notice(cfg) == ""


def test_a_remote_own_endpoint_is_reported_as_sending_memories_out():
    cfg = _config(sufficiency_jev_endpoint=REMOTE, sufficiency_jev_consent=True)
    assert egress_notice.online_check_on(cfg) is True
    assert "your own endpoint" in egress_notice.online_check_notice(cfg)


# -- the Test button's request ---------------------------------------------------

def _check_handler(paris: float, meeting: float, *, model: str = "StartLux-Decision",
                   seen: list | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        keys = list(json.loads(request.content)["questions"])
        answers = {keys[0]: {"type": "noul", "noul": paris},
                   keys[1]: {"type": "noul", "noul": meeting}}
        return httpx.Response(200, json={"model": model, "answers": answers})
    return httpx.MockTransport(handler)


def test_check_connection_reaches_the_own_endpoint_with_no_key():
    seen: list = []
    ok, message = check_connection(CUSTOM_PROVIDER, "", endpoint=LOCAL,
                                   transport=_check_handler(0.95, 0.05, seen=seen))
    assert ok is True
    assert "endpoint" in message
    assert str(seen[0].url) == LOCAL
    assert "authorization" not in {k.lower() for k in seen[0].headers}


def test_check_connection_fails_when_the_endpoint_cannot_tell_the_answer_apart():
    ok, _ = check_connection(CUSTOM_PROVIDER, "", endpoint=LOCAL,
                             transport=_check_handler(0.5, 0.5))
    assert ok is False


def test_check_connection_refuses_a_bad_address_without_a_request():
    seen: list = []
    ok, message = check_connection(CUSTOM_PROVIDER, "", endpoint="http://example.com/x",
                                   transport=_check_handler(0.95, 0.05, seen=seen))
    assert ok is False
    assert "https://" in message
    assert seen == []
