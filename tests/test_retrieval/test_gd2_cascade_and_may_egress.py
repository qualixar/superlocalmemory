# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""Tests for Phase 5B: may_egress capability check, shared Laya UDS, and 178-Q GD2 cascade."""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from superlocalmemory.core import answer_check_memo, answer_check_stage, egress_notice
from superlocalmemory.retrieval.answer_check_status import DETAIL_OTHER_PROFILE, STATUS_SKIPPED
from superlocalmemory.retrieval.gd2_cascade import (
    LayaGD2CascadeJudge,
    build_178_synthetic_calibration_set,
    clopper_pearson_lcb,
    run_shadow_calibration_178,
)
from superlocalmemory.retrieval.judge_recipe import JudgeDocument
from superlocalmemory.retrieval.shared_laya_uds import SharedLayaUDSAdapter
from superlocalmemory.retrieval.sufficiency import SufficiencyVerdict


def _make_response(profile_ids: list[str]):
    results = [
        SimpleNamespace(
            fact=SimpleNamespace(
                fact_id=f"f{i}",
                content=f"Memory text {i}",
                profile_id=pid,
                memory_kind="semantic",
            )
        )
        for i, pid in enumerate(profile_ids)
    ]
    return SimpleNamespace(results=results)


def test_may_egress_replaces_backend_string_check_on_cross_profile_block():
    class _GD2Judge:
        backend = "gd2"
        may_egress = True
        top_k = 3
        ready = True

        def judge(self, query, docs):
            raise AssertionError("Must not be called when another profile's memory is present")

    engine = SimpleNamespace(_sufficiency_judge=_GD2Judge(), _db=None)
    resp = _make_response(["work", "personal"])
    outcome = answer_check_stage.run_answer_check(
        engine, "what is the release date?", resp, profile_id="work"
    )
    assert outcome.status == STATUS_SKIPPED
    assert outcome.detail == DETAIL_OTHER_PROFILE
    assert answer_check_stage.judge_may_egress(_GD2Judge()) is True
    assert answer_check_memo.remembers(_GD2Judge()) is False


def test_may_egress_explicit_false_overrides_and_legacy_jev_preserved():
    local_custom = SimpleNamespace(backend="custom_local", may_egress=False)
    legacy_jev = SimpleNamespace(backend="jev")  # no may_egress attr — legacy compat
    cloud_custom = SimpleNamespace(backend="gd2", may_egress=True, rerank_enabled=True, rerank_and_judge=lambda *a: None)

    assert answer_check_stage.judge_may_egress(local_custom) is False
    assert answer_check_stage.judge_may_egress(legacy_jev) is True
    assert answer_check_stage.judge_may_egress(cloud_custom) is True
    assert answer_check_stage.reorders(cloud_custom) is True
    assert answer_check_stage.reorders(local_custom) is False


def test_egress_notice_supports_gd2_and_cascade_modes():
    cfg_gd2 = SimpleNamespace(
        sufficiency_judge="gd2",
        sufficiency_gd2_consent=True,
        sufficiency_jev_provider="gemini-decision-2",
    )
    assert egress_notice.online_check_on(cfg_gd2) is True
    assert "Google Gemini Decision 2" in egress_notice.online_check_notice(cfg_gd2)

    cfg_no_consent = SimpleNamespace(
        sufficiency_judge="laya_gd2_cascade",
        sufficiency_gd2_consent=False,
        sufficiency_jev_consent=False,
    )
    assert egress_notice.online_check_on(cfg_no_consent) is False


def _start_mock_uds_server(sock_path: Path, handler_fn):
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(sock_path.parent, 0o700)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    os.chmod(sock_path, 0o600)
    srv.listen(4)
    stop = threading.Event()

    def _loop():
        srv.settimeout(0.05)
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                data = conn.recv(65536)
                if not data:
                    continue
                req = json.loads(data.decode("utf-8").splitlines()[0])
                resp = handler_fn(req)
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return srv, stop, t


def test_shared_laya_uds_adapter_roundtrip_and_security():
    import tempfile

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="slm_s_") as short_dir:
        base = Path(short_dir)
        sock_path = base / "laya" / "worker.sock"

        def _handle(req):
            if req["op"] == "ping":
                return {"ok": True, "result": {"pong": True}}
            if req["op"] == "predict":
                if len(req["state"]["question"]) > 1000:
                    return {
                        "ok": True,
                        "result": {
                            "ok": False,
                            "action": "abstain",
                            "reason": "ABSTAIN_LOCAL_CAPACITY",
                            "may_escalate_cloud": False,
                        },
                    }
                return {
                    "ok": True,
                    "result": {
                        "model": "laya-mlx-test",
                        "answers": {
                            "m0": {"type": "noul", "noul": 0.89},
                            "m1": {"type": "noul", "noul": 0.12},
                        },
                    },
                }
            return {"ok": False, "error": "UNKNOWN"}

        srv, stop, thread = _start_mock_uds_server(sock_path, _handle)
        try:
            adapter = SharedLayaUDSAdapter(sock_path, timeout_s=1.0)
            assert adapter.available() is True

            res = adapter.predict_sufficiency("what port?", ["Port 8080.", "Unrelated."])
            assert res is not None and res["ok"] is True
            assert res["probabilities"] == (0.89, 0.12)

            cap = adapter.predict_sufficiency("x" * 1200, ["m0", "m1"], data_classification="restricted")
            assert cap is not None and cap["ok"] is False
            assert cap["abstain_local_capacity"] is True
            assert cap["may_escalate_cloud"] is False

            # Insecure 0644 socket permissions MUST be refused fail-closed!
            os.chmod(sock_path, 0o644)
            assert adapter.available() is False
            os.chmod(sock_path, 0o600)
        finally:
            stop.set()
            srv.close()
            thread.join(timeout=1.0)

        # Absent socket returns None cleanly
        assert SharedLayaUDSAdapter(base / "missing.sock").available() is False


def test_shared_laya_uds_cross_repo_live_integration_with_decision_layer_worker():
    """Connect SLM SharedLayaUDSAdapter directly to Decision Layer's real LayaUDSServer."""
    import hashlib
    import tempfile

    dl_runtime = (
        Path(__file__).resolve().parents[3]
        / "qualixar-jev-decision-layer-v1-staging"
        / "plugins"
        / "qualixar-jev-decision-layer"
        / "runtime"
    )
    if not dl_runtime.is_dir():
        pytest.skip("Decision Layer runtime not colocated in workspace")
    if str(dl_runtime) not in sys.path:
        sys.path.insert(0, str(dl_runtime))

    from jev_auto.common import canonical  # noqa: E402
    from jev_auto.v2.laya_worker import LayaUDSServer  # noqa: E402

    class _FakeBackend:
        metadata = {"runtime_version": "fake"}

        def __init__(self, cfg):
            self.cfg = cfg

        def predict(self, state, questions):
            return {
                "answers": {k: {"type": "noul", "noul": 0.87 if k == "m0" else 0.11} for k in questions},
                "model": self.cfg["repository"],
            }

        def close(self):
            pass

    # Short resolved private dir under user TMPDIR stays well under macOS 104-byte sun_path limit
    import shutil
    home = Path(tempfile.mkdtemp(prefix="slm")).resolve()
    try:
        model_dir = home / "m"
        model_dir.mkdir()
        (model_dir / "model.safetensors").write_bytes(b"weights" * 256)
        (model_dir / "config.json").write_text("{}", encoding="utf-8")
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in model_dir.iterdir()}
        manifest = home / "manifest.json"
        manifest.write_bytes(canonical({"files": hashes}))
        manifest.chmod(0o600)
        cfg = {
            "model_dir": str(model_dir),
            "artifact_manifest": str(manifest),
            "repository": "example/laya-shared",
            "weight_sha256": hashes["model.safetensors"],
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        }
        sock_path = home / "l" / "w.sock"
        with LayaUDSServer(
            socket_path=sock_path,
            config=cfg,
            backend_factory=lambda c: _FakeBackend(c),
            idle_timeout_seconds=10.0,
        ):
            adapter = SharedLayaUDSAdapter(sock_path, timeout_s=2.0)
            assert adapter.available() is True
            out = adapter.predict_sufficiency(
                "What database mode is enabled?",
                ["SQLite WAL mode is enabled.", "Weather is sunny."],
                data_classification="restricted",
            )
            assert out is not None and out["ok"] is True
            assert out["probabilities"] == (0.87, 0.11)
    finally:
        shutil.rmtree(home, ignore_errors=True)


def test_cascade_shadow_mode_never_alters_verdict_and_blocks_restricted_egress():
    gd2_calls = []

    class _StubLaya:
        backend = "laya"
        may_egress = False
        ready = True

        def judge(self, _q, _docs):
            return SufficiencyVerdict(
                probabilities=(0.45, 0.10),  # uncertain band [0.25, 0.75]
                threshold=0.60,
                calibration_id="laya:stub",
                backend="laya",
                document_count=2,
            )

    def _gd2(query, texts):
        gd2_calls.append((query, texts))
        return (0.94, 0.03)

    judge = LayaGD2CascadeJudge(
        laya_judge=_StubLaya(),
        gd2_evaluator=_gd2,
        cascade_mode="shadow",
        consent=True,
        calibrated=False,
        default_data_classification="internal-minimized",
    )
    docs = [JudgeDocument(content="Mem A"), JudgeDocument(content="Mem B")]

    # Restricted data NEVER calls GD2 even in uncertain band
    r_restr = judge.assess("secret key?", docs, data_classification="restricted")
    assert r_restr.verdict is not None
    assert r_restr.verdict.insufficient is True
    assert len(gd2_calls) == 0
    assert judge.shadow_log[-1].restricted_blocked is True

    # Non-restricted data in shadow mode logs GD2 evaluation WITHOUT altering Laya's verdict!
    r_shadow = judge.assess("public config?", docs, data_classification="internal-minimized")
    assert len(gd2_calls) == 1
    assert r_shadow.verdict is not None
    assert r_shadow.verdict.backend == "laya"
    assert r_shadow.verdict.insufficient is True  # Laya's verdict preserved in shadow mode
    assert judge.shadow_log[-1].disagreed is True
    assert judge.shadow_log[-1].shadow_only is True

    # Active mode with calibrated=True uses GD2 verdict on uncertain non-restricted
    active_judge = LayaGD2CascadeJudge(
        laya_judge=_StubLaya(),
        gd2_evaluator=_gd2,
        cascade_mode="active",
        consent=True,
        calibrated=True,
        default_data_classification="internal-minimized",
    )
    r_active = active_judge.assess("public config?", docs, data_classification="internal-minimized")
    assert r_active.verdict is not None
    assert r_active.verdict.backend == "laya_gd2_cascade"
    assert r_active.verdict.insufficient is False


def test_cross_repo_default_laya_socket_path_matches_decision_layer(monkeypatch, tmp_path):
    from superlocalmemory.retrieval.shared_laya_uds import (
        SHARED_LAYA_SOCKET_RELPATH,
        default_shared_laya_socket_path,
    )

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    slm_path = default_shared_laya_socket_path()
    assert str(slm_path).endswith(SHARED_LAYA_SOCKET_RELPATH)
    assert SHARED_LAYA_SOCKET_RELPATH == "laya-uds/laya-v2.sock"

    dl_runtime = Path(__file__).resolve().parents[3] / "qualixar-jev-decision-layer-v1-staging" / "plugins" / "qualixar-jev-decision-layer" / "runtime"
    if dl_runtime.is_dir():
        import sys
        if str(dl_runtime) not in sys.path:
            sys.path.insert(0, str(dl_runtime))
        from jev_auto.v2.laya_worker import SHARED_LAYA_SOCKET_RELPATH as DL_REL
        assert DL_REL == SHARED_LAYA_SOCKET_RELPATH


def test_judge_selection_wires_laya_gd2_cascade_and_records_shadow_log(monkeypatch, tmp_path):
    from superlocalmemory.core import answer_check_state, judge_selection
    from superlocalmemory.core.config import RetrievalConfig
    from superlocalmemory.retrieval.gd2_cascade import build_broker_gd2_evaluator
    from superlocalmemory.retrieval.gd2_cascade import build_broker_gd2_evaluator
    from superlocalmemory.server.routes.answer_check_actions import SaveRequest, _apply_form

    # 1. Real SaveRequest schema accepts laya_gd2_cascade with explicit cascade fields (no substitute config!)
    req = SaveRequest(
        mode="laya_gd2_cascade",
        provider="typesafe",
        key="",
        consent=True,
        rerank=False,
        cascade_mode="shadow",
        cascade_consent=True,
        data_classification="internal-minimized",
    )
    persisted = answer_check_state.update(
        tmp_path,
        _apply_form(req, "laya_gd2_cascade"),
        seed=lambda: answer_check_state.snapshot(RetrievalConfig()),
    )
    assert persisted is not None
    assert persisted["sufficiency_judge"] == "laya_gd2_cascade"
    assert persisted["sufficiency_cascade_mode"] == "shadow"
    assert persisted["sufficiency_cascade_consent"] is True
    assert persisted["sufficiency_data_classification"] == "internal-minimized"

    # Real RetrievalConfig dataclass overlaid from answer_check.json on disk
    cfg = answer_check_state.overlay(RetrievalConfig(), tmp_path)
    assert judge_selection.resolve_judge_mode(cfg) == "laya_gd2_cascade"
    monkeypatch.setattr(judge_selection, "find_laya", lambda _c: None)
    judge = judge_selection.build_sufficiency_judge(cfg)
    assert judge is not None
    assert judge.backend == "laya_gd2_cascade"
    assert judge.cascade_mode == "shadow"
    assert judge.may_egress is True

    # 2. NEW-04: Capped or quarantined broker replies MUST return None (never synthesize 0.90 from raw_action!)
    capped_ev = build_broker_gd2_evaluator(
        dispatch_fn=lambda _n, _a, **_kw: {
            "status": "CAPPED_UNCERTIFIED",
            "action": "verify",
            "raw_action": "sufficient",
            "capped_by_calibration": True,
            "question_probs": {"q_sufficient": 0.96},
        }
    )
    assert capped_ev("What port?", ["Port 8080", "Unrelated"]) is None

    quarantined_ev = build_broker_gd2_evaluator(
        dispatch_fn=lambda _n, _a, **_kw: {
            "status": "DECIDED",
            "action": "sufficient",
            "capped_by_calibration": False,
            "reasons": ["PROVENANCE_FLIP_QUARANTINE"],
            "question_probs": {"q_sufficient": 0.96},
        }
    )
    assert quarantined_ev("What port?", ["Port 8080", "Unrelated"]) is None

    # 3. NEW-04: Aggregate-only broker reply for 2 documents MUST return None (never fabricate 0.0!)
    agg_only_ev = build_broker_gd2_evaluator(
        dispatch_fn=lambda _n, _a, **_kw: {
            "status": "DECIDED",
            "action": "sufficient",
            "raw_action": "sufficient",
            "capped_by_calibration": False,
            "question_probs": {"q_sufficient": 0.93},
        }
    )
    assert agg_only_ev("What port?", ["Port 8080", "Unrelated"]) is None
    assert agg_only_ev("What port?", ["Port 8080"]) == (0.93,)

    # 3b. Valid multi-item broker reply returns genuine per-document probabilities for EVERY document
    called = []

    def _fake_dispatch(name, args, **kwargs):
        called.append((name, args))
        if args.get("items") is not None:
            return {
                "status": "DECIDED",
                "items": [
                    {"index": 0, "answers": {"q_memories_sufficient": {"type": "noul", "noul": 0.93}}},
                    {"index": 1, "answers": {"q_memories_sufficient": {"type": "noul", "noul": 0.14}}},
                ],
            }
        return {
            "status": "DECIDED",
            "action": "sufficient",
            "raw_action": "sufficient",
            "capped_by_calibration": False,
            "question_probs": {"q_memories_sufficient": 0.93},
        }

    ev = build_broker_gd2_evaluator(dispatch_fn=_fake_dispatch)
    probs = ev("What port?", ["Port 8080", "Unrelated"])
    assert probs == (0.93, 0.14)
    assert called[0][0] == "decide_run"
    assert called[0][1]["recipe"] == "slm.answer-sufficiency"
    assert len(called[0][1]["items"]) == 2

    # 4. Standalone CLI broker transport fallback (when Decision Layer is not on sys.path)
    cli_calls = []
    cli_ev = build_broker_gd2_evaluator(
        cli_runner=lambda args: (
            cli_calls.append(args),
            {
                "status": "DECIDED",
                "action": "insufficient",
                "capped_by_calibration": False,
                "question_probs": {"q_sufficient": 0.12},
            },
        )[1]
    )
    assert cli_ev("What port?", ["Unrelated"]) == (0.12,)
    assert cli_calls[0]["recipe"] == "slm.answer-sufficiency"

    # 5. Recall through cascade emits a shadow_log record without altering verdict
    judge._gd2 = ev
    judge.assess("What port?", [JudgeDocument(content="Port 8080")])
    assert len(judge.shadow_log) == 1
    judge_selection._stop_everywhere()


def test_178_suite_is_honestly_labeled_scripted_routing_regression():
    from superlocalmemory.retrieval.gd2_cascade import run_shadow_calibration_178

    rep = run_shadow_calibration_178()
    assert rep["suite_kind"] == "scripted_routing_regression"
    assert rep["real_provider_calibration"] is False
    assert rep["restricted_egress_count"] == 0


def test_178_question_synthetic_shadow_calibration_suite():
    dataset = build_178_synthetic_calibration_set()
    assert len(dataset) == 178

    report = run_shadow_calibration_178(dataset)
    assert report["n"] == 178
    assert report["restricted_egress_count"] == 0
    assert report["cascade_correct"] == 178
    assert report["cascade_accuracy"] == 1.0
    assert report["meets_95_lcb"] is True
    assert report["cascade_clopper_pearson_lcb"] >= 0.98
    assert report["cascade_accuracy"] > report["laya_accuracy"]
    # Only the 40 borderline + 10 injection items escalated (50/178 = 28.09%)
    assert report["gd2_escalations"] == 50
    assert 0.25 <= report["escalation_rate"] <= 0.30
    assert clopper_pearson_lcb(59, 59, alpha=0.05) >= 0.95


def test_high_06_dashboard_save_refuses_missing_cascade_consent_and_runs_e2e_cascade(tmp_path, monkeypatch):
    """End-to-end dashboard Save -> status -> engine judge -> multi-doc broker -> shadow_log."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from superlocalmemory.core import answer_check_state, judge_selection
    from superlocalmemory.core.config import RetrievalConfig
    from superlocalmemory.retrieval.gd2_cascade import build_broker_gd2_evaluator
    from superlocalmemory.server.routes import answer_check as ac_routes
    from superlocalmemory.server.routes import answer_check_actions as ac_actions
    from superlocalmemory.server.routes import answer_check_support as ac_support

    monkeypatch.setattr(ac_routes, "_gate", lambda _req: None)
    monkeypatch.setattr(ac_actions, "_record_consents", lambda *_a, **_kw: None)
    monkeypatch.setattr(ac_support, "state_dir", lambda: tmp_path)
    monkeypatch.setattr(ac_support, "enforce", lambda *_a, **_kw: True)
    monkeypatch.setattr(ac_support, "attach", lambda *_a, **_kw: None)
    monkeypatch.setattr(judge_selection, "find_laya", lambda _c: None)

    app = FastAPI()
    app.include_router(ac_routes.router)
    app.include_router(ac_actions.router)
    client = TestClient(app)

    # 1. Saving laya_gd2_cascade with Jev consent=True but cascade_consent=False MUST be refused!
    r_bad = client.post(
        "/api/v3/answer-check/save",
        json={
            "mode": "laya_gd2_cascade",
            "provider": "typesafe",
            "key": "",
            "consent": True,
            "rerank": False,
            "cascade_mode": "shadow",
            "cascade_consent": False,
            "data_classification": "internal-minimized",
        },
    )
    assert r_bad.status_code == 400
    assert "cascade consent" in r_bad.json()["error"].lower()

    # 2. Saving with explicit cascade_consent=True succeeds and persists exact settings!
    r_ok = client.post(
        "/api/v3/answer-check/save",
        json={
            "mode": "laya_gd2_cascade",
            "provider": "typesafe",
            "key": "",
            "consent": False,
            "rerank": False,
            "cascade_mode": "shadow",
            "cascade_consent": True,
            "data_classification": "internal-minimized",
        },
    )
    assert r_ok.status_code == 200, r_ok.text
    status = client.get("/api/v3/answer-check").json()
    assert status["mode"] == "laya_gd2_cascade"
    assert status["cascade"]["mode"] == "shadow"
    assert status["cascade"]["consent"] is True
    assert status["cascade"]["data_classification"] == "internal-minimized"

    # 3. Persisted config builds LayaGD2CascadeJudge and executes recall -> shadow_log cleanly
    cfg = answer_check_state.overlay(RetrievalConfig(), tmp_path)
    judge = judge_selection.build_sufficiency_judge(cfg)
    assert judge is not None
    assert judge.backend == "laya_gd2_cascade"
    assert judge.may_egress is True
    assert judge.default_data_classification == "internal-minimized"
    judge._gd2 = build_broker_gd2_evaluator(
        dispatch_fn=lambda _n, args, **_kw: {
            "status": "DECIDED",
            "items": [
                {"index": 0, "answers": {"q_memories_sufficient": {"type": "noul", "noul": 0.91}}},
                {"index": 1, "answers": {"q_memories_sufficient": {"type": "noul", "noul": 0.08}}},
            ],
        }
    )
    judge.assess("Which DB mode?", [JudgeDocument(content="WAL mode enabled."), JudgeDocument(content="Unrelated.")])
    assert len(judge.shadow_log) == 1
    assert judge.shadow_log[0].escalated_to_gd2 is True
    assert judge.shadow_log[0].gd2_confidence == pytest.approx(0.91)
    judge_selection._stop_everywhere()


def test_high_06_cascade_carries_selected_classification_for_single_and_multi_doc():
    from superlocalmemory.retrieval.gd2_cascade import build_broker_gd2_evaluator

    seen_calls: list[dict] = []

    def _fake_dispatch(tool_name, args, **_kw):
        seen_calls.append({"tool": tool_name, "args": dict(args)})
        if "items" in args:
            return {
                "status": "DECIDED",
                "items": [
                    {"index": 0, "answers": {"q_memories_sufficient": {"type": "noul", "noul": 0.92}}},
                    {"index": 1, "answers": {"q_memories_sufficient": {"type": "noul", "noul": 0.14}}},
                ],
            }
        return {
            "status": "DECIDED",
            "action": "sufficient",
            "capped_by_calibration": False,
            "question_probs": {"q_memories_sufficient": 0.89},
        }

    ev = build_broker_gd2_evaluator(
        default_data_classification="public",
        dispatch_fn=_fake_dispatch,
    )
    # Single-doc carries "public"
    s1 = ev("q?", ["doc1"], data_classification="public")
    assert s1 == (0.89,)
    assert seen_calls[-1]["args"]["data_classification"] == "public"
    # Multi-doc carries "public"
    s2 = ev("q?", ["doc1", "doc2"], data_classification="public")
    assert s2 == (0.92, 0.14)
    assert seen_calls[-1]["args"]["data_classification"] == "public"
    # Multi-doc carries "internal-minimized" when explicitly selected
    s3 = ev("q?", ["doc1", "doc2"], data_classification="internal-minimized")
    assert s3 == (0.92, 0.14)
    assert seen_calls[-1]["args"]["data_classification"] == "internal-minimized"
    # Restricted classification NEVER egresses to broker cloud path (fail-closed)
    before = len(seen_calls)
    assert ev("secret?", ["private doc"], data_classification="restricted") is None
    assert len(seen_calls) == before
