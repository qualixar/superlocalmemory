# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""Auto-capture — detect and store important information automatically."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

# Patterns that indicate capture-worthy content. A topic word alone ("using", "bug", "issue",
# "error") is in most working messages and says nothing was decided or fixed: until 4.2.47 it
# kept the whole message as a decision.
_DECISION_PATTERNS = [
    r"(?i)\b(decided|chose|picked|selected|went with|switched to)\b",
    r"(?i)\b(because|reason|rationale|due to|since)\b.*\b(chose|prefer)\b",
]

_BUG_PATTERNS = [
    # An outcome, not a request for one ("get this fixed") and not its absence ("still not fixed").
    r"(?i)^(?!.*\b(?:get|have|need|needs|want|not|never|be)\b.{0,30}\b(?:fixed|resolved|solved)\b)"
    r".*\b(fixed|resolved|solved|root cause)\b",
    r"(?i)\b(the (?:fix|solution) (?:was|is))\b",
]

_PREFERENCE_PATTERNS = [
    r"(?i)\b(prefer|always use|never use|I like|I hate|don't like)\b",
    r"(?i)\b(convention|standard|style|pattern)\b.*\b(is|should be|must be)\b",
    # Feedback meant to last: how the agent should or should not work from here on.
    r"(?i)\bfrom now on(?:wards)?\b|\bnext time\b|\bstop (?:using|doing|running|adding|asking)\b"
    r"|\byou (?:should|must) (?:not|never|always)\b"
    r"|(?:^|[,;:]\s*|\b(?:please|should|must|to|and|but|so|I|you|we)\s+)(?:always|never) \w+",
]

#: What an app adds to a message, and what the person pasted: not their words.
_NOT_SAID = re.compile(
    r"(?s)<(system-reminder|task-notification|cross-session-message|pasted_content|command-[a-z]+|local-command-[a-z]+)\b"
    r"[^>]*>.*?(?:</\1\b[^>]*>|\Z)|```.*?(?:```|\Z)")
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
#: A note this short is kept whole; of a longer message, or one that also asks something, only
#: the sentences that say it.
NOTE_CHARS = 400
KEPT_CHARS = 800
#: Longer than this is a brief or a document, not feedback (the lessons hook uses the same limit).
FEEDBACK_MAX_CHARS = 6000
_PASTED = re.compile(r"(?s)<pasted_content\b[^>]*>(.*?)</pasted_content\b[^>]*>")


@dataclass(frozen=True)
class CaptureDecision:
    """Result of evaluating content for auto-capture."""

    capture: bool
    confidence: float
    category: str  # "decision", "bug", "preference", "session_summary", "none"
    reason: str
    #: What to save: the note itself, or only the sentences of a long message that say it.
    text: str = ""


class AutoCapture:
    """Detect and classify content for automatic storage.

    Two ways to wire the store side:

    - Pass ``engine=<MemoryEngine>`` (CLI/daemon path — historical shape).
    - Pass ``store_fn=<callable>`` (MCP/LIGHT path — the callable should
      match ``MemoryEngine.store(content, metadata=...)`` and return a
      list of fact ids). When both are supplied, ``store_fn`` wins.
    """

    def __init__(
        self,
        engine=None,
        config: dict | None = None,
        *,
        store_fn: Callable[..., Any] | None = None,
    ):
        self._engine = engine
        self._store_fn = store_fn
        self._config = config or {}
        self._enabled = self._config.get("enabled", True)
        self._min_confidence = self._config.get("min_confidence", 0.5)
        self._capture_decisions = self._config.get("capture_decisions", True)
        self._capture_bugs = self._config.get("capture_bugs", True)
        self._capture_preferences = self._config.get("capture_preferences", True)

    def evaluate(self, content: str) -> CaptureDecision:
        """Evaluate whether content should be auto-captured.

        Returns a CaptureDecision with capture=True/False, confidence score, category and the
        ``text`` to save. Pasted text, the app's own notices, code and questions are never a
        reason to save; of a long message only the sentences that decide, fix or prefer
        something are kept (4.2.47).
        """
        if not self._enabled:
            return CaptureDecision(False, 0.0, "none", "auto-capture disabled")

        said = _NOT_SAID.sub("\n", content).strip()
        if not said:  # only a paste (dictation arrives as one): it counts as theirs
            said = _NOT_SAID.sub("\n", "\n".join(_PASTED.findall(content))).strip()
        if len(said) > FEEDBACK_MAX_CHARS:
            return CaptureDecision(False, 0.0, "none", "a document, not feedback")
        if len(said) < 20:
            return CaptureDecision(False, 0.0, "none", "content too short")
        # A question asks; it does not tell.
        told = [s.strip() for s in _SENTENCE.split(said) if s.strip() and not s.strip().endswith("?")]

        # Check for decisions
        if self._capture_decisions:
            found = self._found(told, said, _DECISION_PATTERNS, "decision", "decision pattern detected")
            if found:
                return found

        # Check for bug fixes
        if self._capture_bugs:
            found = self._found(told, said, _BUG_PATTERNS, "bug", "bug fix pattern detected")
            if found:
                return found

        # Check for preferences
        if self._capture_preferences:
            found = self._found(told, said, _PREFERENCE_PATTERNS, "preference",
                                "preference pattern detected")
            if found:
                return found

        return CaptureDecision(False, 0.0, "none", "no patterns matched")

    def _found(self, told: list[str], said: str, patterns: list[str], category: str,
               reason: str) -> CaptureDecision | None:
        """The sentences matching ``patterns``, as a decision to save them; None below the floor."""
        scored = [(s, self._match_patterns(s, patterns)) for s in told]
        hits = [s for s, score in scored if score > 0]
        best = max((score for _s, score in scored), default=0.0)
        if len(" ".join(hits)) < 20 or best < self._min_confidence:
            return None
        mixed = "?" in said or len(said) > NOTE_CHARS  # working talk around it: keep only what tells
        text = " ".join(hits)[:KEPT_CHARS] if mixed else said
        return CaptureDecision(True, best, category, reason, text)

    def capture(self, content: str, category: str = "", metadata: dict | None = None) -> bool:
        """Store content via engine or store_fn if auto-capture decides to.

        Never mutates the caller's metadata dict — we copy before adding
        our auto-capture bookkeeping keys. This matters because
        ``pool_store`` ships the dict cross-process and callers often
        reuse the same dict across captures.
        """
        if self._store_fn is None and self._engine is None:
            return False

        try:
            meta = {**(metadata or {}), "source": "auto-capture", "category": category}
            if self._store_fn is not None:
                fact_ids = self._store_fn(content, metadata=meta)
            else:
                fact_ids = self._engine.store(content, metadata=meta)
            return bool(fact_ids) and len(fact_ids) > 0
        except Exception as exc:
            logger.warning("Auto-capture store failed: %s", exc)
            return False

    def _match_patterns(self, content: str, patterns: list[str]) -> float:
        """Match content against regex patterns. Returns confidence 0.0-1.0."""
        matches = sum(1 for p in patterns if re.search(p, content))
        if matches == 0:
            return 0.0
        return min(1.0, 0.5 + (matches * 0.25))

    @property
    def enabled(self) -> bool:
        return self._enabled
