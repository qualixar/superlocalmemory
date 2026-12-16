# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""``slm answer-check``: use your own answer-check endpoint instead of Jev (#360).

    slm answer-check                                   # what the answer check uses now
    slm answer-check endpoint http://127.0.0.1:8072/v1/systemone [--model NAME] [--key]
    slm answer-check test                              # one test question to your endpoint
    slm answer-check endpoint --remove                 # stop using it (the check turns off)

Jev stays the default and is set up in the dashboard. This is for people who
run their own service that speaks Jev's System One protocol
(``POST {model, state, questions}`` -> ``{model, answers}`` with "noul"
answers). It is never chosen for you.

Its answers are NOT calibrated against Jev's thresholds: until you measure it
on your own store (``answer_check_calibration.json``, backend "jev-custom")
it reports how sure it is but never makes a recall abstain.

An address on this machine (localhost, 127.0.0.1, ::1) keeps everything here
and needs no consent. Any other address sends each recall's question and top
memories there, so it asks a person at a terminal to agree first, records that
in the audit chain, and must use https://.
"""

from __future__ import annotations

import sys
from argparse import Namespace
from typing import Any
from urllib.parse import urlsplit

from superlocalmemory.cli.corrections_cmd import _out, _refused

COMMAND = "answer-check"
#: What a person agrees to for an endpoint that is not on this machine.
NOTICE = (
    "Each recall will send its question and its top memories (credential-shaped text "
    "removed) to {host}. SuperLocalMemory does not run that service and cannot see "
    "what it keeps. You can stop at any time with: slm answer-check endpoint --remove"
)


def register_answer_check_parsers(sub: Any) -> None:
    """Attach ``slm answer-check``. Called from cli/main.py."""
    p = sub.add_parser(
        "answer-check",
        help="Use your own answer-check endpoint instead of Jev: show, endpoint, test")
    p.add_argument("action", nargs="?", default="show", choices=["show", "endpoint", "test"])
    p.add_argument("url", nargs="?", default="",
                   help="your System One-compatible endpoint (for 'endpoint')")
    p.add_argument("--model", default="",
                   help="model name to ask for (default: send 'default', accept any)")
    p.add_argument("--key", action="store_true",
                   help="ask for an API key for your endpoint (typed hidden, kept "
                        "in SLM's key store, never in a settings file)")
    p.add_argument("--remove", action="store_true",
                   help="stop using your own endpoint; the answer check turns off")
    p.add_argument("--json", action="store_true", help="machine-readable output")


def _state_dir():
    # The same folder the dashboard keeps answer_check.json in.
    from superlocalmemory.infra.data_root import state_path

    return state_path("config.json").parent


def _retrieval() -> Any:
    """The retrieval settings with the saved answer-check settings over them."""
    from superlocalmemory.core import answer_check_state
    from superlocalmemory.core.config import SLMConfig

    return answer_check_state.overlay(SLMConfig.load().retrieval, _state_dir())


def _save(change) -> Any:
    """Write through the one answer-check store (as the dashboard does); the result."""
    from superlocalmemory.core import answer_check_state

    answer_check_state.update(
        _state_dir(), change, seed=lambda: answer_check_state.snapshot(_retrieval()))
    return _retrieval()


def _host(url: str) -> str:
    try:
        return urlsplit(url).hostname or url
    except ValueError:
        return url


def _view(r: Any) -> dict[str, Any]:
    from superlocalmemory.retrieval import jev_judge

    provider = str(r.sufficiency_jev_provider or "")
    endpoint = str(getattr(r, "sufficiency_jev_endpoint", "") or "")
    own = provider == jev_judge.CUSTOM_PROVIDER
    return {
        "judge": str(r.sufficiency_judge),
        "provider": provider,
        "own_endpoint": endpoint if own else "",
        "model": str(getattr(r, "sufficiency_jev_model", "") or "") if own else "",
        "stays_on_this_machine": bool(own and endpoint
                                      and not jev_judge.endpoint_needs_consent(endpoint)),
        "consent": r.sufficiency_jev_consent is True,
        "calibrated_against_jev": False if own else None,
    }


def _record(decision: str, host: str) -> None:
    """Audit receipt for consent to an off-machine endpoint. Raises when it cannot."""
    import hashlib

    from superlocalmemory.compliance.audit import AuditChain
    from superlocalmemory.infra.data_root import state_path

    text = NOTICE.format(host=host)
    AuditChain(str(state_path("audit_chain.db"))).log(
        operation="consent.jev.answer_check", agent_id="cli",
        metadata={"decision": decision, "purpose": "answer_check", "provider": "custom",
                  "host": host, "sends": "question and top memories",
                  "notice_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()},
    )


def _show(use_json: bool) -> int:
    view = _view(_retrieval())
    if use_json:
        _out(COMMAND, True, data=view)
        return 0
    if view["provider"] == "custom" and view["judge"] == "jev":
        where = ("on this machine" if view["stays_on_this_machine"]
                 else "off this machine (consent " + ("given" if view["consent"] else
                                                       "NOT given: it will not run") + ")")
        print(f"Answer check: your own endpoint {view['own_endpoint']} ({where}).")
        print(f"Model asked for: {view['model'] or 'default (any model accepted)'}.")
        print("Not calibrated against Jev's thresholds: it reports confidence but does not "
              "make a recall abstain until you measure it on your store.")
    else:
        print(f"Answer check: {view['judge']}"
              + (f" (Jev via {view['provider']})" if view["judge"] == "jev" else "") + ".")
        print("To use your own endpoint: slm answer-check endpoint <url>")
    return 0


def _remove(use_json: bool) -> int:
    from superlocalmemory.retrieval import jev_judge

    before = _retrieval()
    if str(before.sufficiency_jev_provider or "") != jev_judge.CUSTOM_PROVIDER:
        if use_json:
            _out(COMMAND, True, data={"changed": False, **_view(before)})
        else:
            print("Your own endpoint is not in use. Nothing to change.")
        return 0
    endpoint = str(getattr(before, "sufficiency_jev_endpoint", "") or "")
    if before.sufficiency_jev_consent is True:
        try:
            _record("withdrawn", _host(endpoint))
        except Exception:  # noqa: BLE001 — no receipt, no change
            return _refused(COMMAND, "the change could not be recorded, so nothing was "
                                     "changed. Try again.", use_json, "NOT_RECORDED")
    after = _save(lambda v: {**v, "sufficiency_judge": "off",
                             "sufficiency_jev_provider": "typesafe",
                             "sufficiency_jev_endpoint": "", "sufficiency_jev_model": "",
                             "sufficiency_jev_consent": False,
                             "sufficiency_jev_rerank": False,
                             "sufficiency_jev_rerank_consent": False})
    if use_json:
        _out(COMMAND, True, data={"changed": True, **_view(after)})
    else:
        print("Stopped using your own endpoint. The answer check is off; "
              "turn on Jev or the on-device check in the dashboard.")
        print("Restart the daemon to apply it now: slm restart")
    return 0


def _ask_key() -> str | None:
    import getpass

    try:
        return getpass.getpass("API key for your endpoint (leave empty for none): ").strip()
    except (EOFError, KeyboardInterrupt):
        return None


def _endpoint(args: Namespace, use_json: bool) -> int:
    from superlocalmemory.core import judge_keys
    from superlocalmemory.retrieval import jev_judge

    if getattr(args, "remove", False):
        return _remove(use_json)
    url = (getattr(args, "url", "") or "").strip()
    model = (getattr(args, "model", "") or "").strip()
    problem = jev_judge.custom_endpoint_problem(url)
    if problem:
        return _refused(COMMAND, problem + " Usage: slm answer-check endpoint <url>",
                        use_json, "INVALID_ENDPOINT")
    if len(model) > 200 or any(c.isspace() for c in model):
        return _refused(COMMAND, "--model must be one word of at most 200 characters.",
                        use_json, "INVALID_MODEL")
    leaves = jev_judge.endpoint_needs_consent(url)
    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    if (leaves or getattr(args, "key", False)) and not interactive:
        return _refused(COMMAND, "an address off this machine, or a key, needs a person at "
                                 "a terminal; an agent or a script cannot agree for you.",
                        use_json, "NEEDS_A_PERSON")
    key: str | None = ""
    if getattr(args, "key", False):
        key = _ask_key()
        if key is None:
            print("Nothing changed.")
            return 0
        if key and not judge_keys.is_usable_key(key):
            return _refused(COMMAND, "that doesn't look like a key; nothing was changed.",
                            use_json, "INVALID_KEY")
    host = _host(url)
    if leaves:
        print(NOTICE.format(host=host))
        if input("Type yes to agree: ").strip().lower() != "yes":
            print("Nothing changed.")
            return 0
        try:
            _record("granted", host)
        except Exception:  # noqa: BLE001 — no receipt, no change
            return _refused(COMMAND, "the consent could not be recorded, so nothing was "
                                     "changed. Try again.", use_json, "NOT_RECORDED")
    store = judge_keys.JudgeKeyStore()
    if key:
        store.set_key(jev_judge.CUSTOM_PROVIDER, key)
    elif getattr(args, "key", False):
        store.clear(jev_judge.CUSTOM_PROVIDER)
    after = _save(lambda v: {**v, "sufficiency_judge": "jev",
                             "sufficiency_jev_provider": jev_judge.CUSTOM_PROVIDER,
                             "sufficiency_jev_endpoint": url, "sufficiency_jev_model": model,
                             "sufficiency_jev_consent": bool(leaves),
                             # An own endpoint never reorders.
                             "sufficiency_jev_rerank": False,
                             "sufficiency_jev_rerank_consent": False})
    if use_json:
        _out(COMMAND, True, data={"changed": True, **_view(after)})
        return 0
    print(f"The answer check now uses your endpoint at {host}"
          + (" (on this machine)." if not leaves else "."))
    print("It is not calibrated against Jev's thresholds: it reports confidence but does not "
          "make a recall abstain until you measure it on your store.")
    print("Check it answers: slm answer-check test")
    print("Restart the daemon to apply it now: slm restart")
    return 0


def _test(use_json: bool) -> int:
    from superlocalmemory.core import judge_keys
    from superlocalmemory.retrieval import jev_judge

    r = _retrieval()
    if str(r.sufficiency_jev_provider or "") != jev_judge.CUSTOM_PROVIDER:
        return _refused(COMMAND, "no own endpoint is set. Test Jev from the dashboard, or set "
                                 "one with: slm answer-check endpoint <url>",
                        use_json, "NO_ENDPOINT")
    endpoint = str(getattr(r, "sufficiency_jev_endpoint", "") or "")
    if (jev_judge.endpoint_needs_consent(endpoint)
            and r.sufficiency_jev_consent is not True):
        return _refused(COMMAND, "this endpoint is off this machine and sending to it was "
                                 "not agreed. Set it again: slm answer-check endpoint <url>",
                        use_json, "NO_CONSENT")
    try:
        key = judge_keys.JudgeKeyStore().load(jev_judge.CUSTOM_PROVIDER) or ""
    except Exception:  # noqa: BLE001 — never print the message: it may name a key
        return _refused(COMMAND, "the saved key could not be read safely; set it again with "
                                 "--key.", use_json, "KEY_PROBLEM")
    ok, reason = jev_judge.check_connection(
        jev_judge.CUSTOM_PROVIDER, key, endpoint=endpoint,
        model=str(getattr(r, "sufficiency_jev_model", "") or ""))
    if use_json:
        _out(COMMAND, True, data={"ok": ok, "message": reason})
    else:
        print(("OK: " if ok else "Failed: ") + reason)
    return 0 if ok else 1


def cmd_answer_check(args: Namespace) -> int:
    use_json = bool(getattr(args, "json", False))
    action = getattr(args, "action", "show")
    if action == "endpoint":
        return _endpoint(args, use_json)
    if action == "test":
        return _test(use_json)
    return _show(use_json)


def run(args: Namespace) -> None:
    rc = cmd_answer_check(args)
    if rc:
        sys.exit(rc)


__all__ = ["NOTICE", "cmd_answer_check", "register_answer_check_parsers", "run"]
