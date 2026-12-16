# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""SuperLocalMemory V3 — Configuration.

Unified configuration with Mode A/B/C capability matrix.
Clean — zero dead options, every config has a consumer.

Part of Qualixar | Author: Varun Pratap Bhardwaj
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from superlocalmemory.core import answer_check_state as _answer_check_state
from superlocalmemory.core import config_upgrades as _config_upgrades
from superlocalmemory.core import memory_kind_config as _memory_kind_config
from superlocalmemory.core import model_catalog as _catalog
from superlocalmemory.core.hopfield_config import HopfieldConfig, load_hopfield_config
from superlocalmemory.core.memory_kind_config import MemoryKindConfig
from superlocalmemory.infra.config_lock import config_file_lock
from superlocalmemory.infra.data_root import DynamicStatePath, canonical_data_root
from superlocalmemory.storage.models import Mode

logger = logging.getLogger(__name__)


def _restrict_config_to_owner(path: Path) -> None:
    """Make the (still empty) config file readable by its owner only.

    config.json can hold API keys. POSIX: 0o600. Windows, where mode bits do
    nothing: the owner-only access list. Best effort — failing to tighten it
    must not stop settings from being saved — but never silent.
    """
    from superlocalmemory.infra.owner_only_acl import restrict_to_owner

    try:
        restrict_to_owner(path)
    except OSError as exc:
        logger.warning("could not make %s readable only by you: %s", path.name, exc)


def _carry_raw_preserved(target: "SLMConfig", source: "SLMConfig") -> "SLMConfig":
    """``target`` (a fresh dataclasses.replace() copy of ``source``) with the
    copy of the file ``source`` was loaded from, which replace() drops.
    Without it save() leaves out every section no dataclass models."""
    raw = getattr(source, "_raw_preserved", None)
    if raw is not None:
        target._raw_preserved = dict(raw)  # type: ignore[attr-defined]
    return target


def _read_existing_config(path: Path) -> dict:
    """The config file as it is now; an unreadable or damaged one reads as empty."""
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _write_config_atomically(path: Path, data: dict) -> None:
    """Atomic write: a crash mid-write must NOT leave a truncated/corrupt
    config.json (which would make every subsequent `slm` call fail to load)."""
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        _restrict_config_to_owner(tmp)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        os.chmod(path, 0o600)
        _fsync_directory(path.parent)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _fsync_directory(directory: Path) -> None:
    """Make the rename itself durable, as ``update_config`` does. POSIX only:
    Windows cannot open a directory for fsync."""
    if not hasattr(os, "O_DIRECTORY"):
        return
    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


_MISSING = object()


@dataclass(frozen=True)
class _SyncPoint:
    """What one config object knows about one file, as of its last load from
    or save to it (4.2.14).

    ``raw``: the file's contents then. ``baseline``: what the object would
    serialize for its modelled sections then. ``from_load``: taken by load(),
    whose object may hold values normalised or upgraded from ``raw``.
    """

    raw: dict
    baseline: dict
    from_load: bool


def _three_way(ours: object, base: object, theirs: object, synced: object,
               *, from_load: bool) -> object:
    """One modelled value settled against the file as it is now.

    A value the object changed since its sync point (``ours != base``) always
    wins. One it did not change keeps the file's current value (``theirs``):
    another writer may have set it since. Except right after load(): a file
    value nobody touched since (``theirs == synced``) still gets the object's
    value, so load-time normalisation and upgrades are written as before.
    Dicts recurse on the object's keys; everything else is a leaf.
    """
    if isinstance(ours, dict) and isinstance(base, dict):
        theirs_d = theirs if isinstance(theirs, dict) else {}
        synced_d = synced if isinstance(synced, dict) else {}
        return {
            key: _three_way(value, base.get(key, _MISSING),
                            theirs_d.get(key, _MISSING), synced_d.get(key, _MISSING),
                            from_load=from_load)
            for key, value in ours.items()
        }
    if base is _MISSING or ours != base or theirs is _MISSING:
        return ours
    if from_load and theirs == synced:
        return ours
    return theirs


# ---------------------------------------------------------------------------
# Canonical limits — single source of truth across all surfaces
# ---------------------------------------------------------------------------

#: Default number of results returned by recall across MCP, CLI, daemon, and
#: engine.  All surfaces bind their ``limit`` defaults to this constant so a
#: single change is sufficient to keep the full stack in sync.  Search is a
#: retrieval operation too and binds here: asking the same question through
#: ``recall`` and through ``search`` must not return differently sized answers.
CANONICAL_RECALL_LIMIT: int = 20

#: Default number of rows returned when listing the newest memories rather than
#: answering a question — MCP ``list_recent`` and ``slm list``.  Separate from
#: the recall limit because the two can legitimately diverge; equal today.
CANONICAL_LIST_LIMIT: int = 20

#: Page size for the HTTP memory browser (``GET /api/memories``), which is a
#: paged table rather than an answer.  Deliberately larger than the list limit:
#: a person scrolling a table wants a fuller page than an agent asking what
#: happened recently.  The ceiling on that endpoint is enforced separately.
BROWSE_PAGE_SIZE: int = 50


# ---------------------------------------------------------------------------
# Default Paths
# ---------------------------------------------------------------------------

DEFAULT_BASE_DIR = DynamicStatePath()
DEFAULT_DB_NAME = "memory.db"
DEFAULT_PROFILES_FILE = "profiles.json"
CURRENT_MODE_FILE = "current_mode"
# Populated lazily in _get_mode_config_path() to avoid circular imports
_MODE_CONFIG_NAMES: dict | None = None


def _mesh_retention_days(section: object) -> int:
    """``mesh.retention_days`` from config.json: a whole number of days, at least 1."""
    raw = section.get("retention_days", 7) if isinstance(section, dict) else 7
    try:
        days = int(raw)
    except (TypeError, ValueError):
        logger.warning("Ignoring invalid mesh.retention_days %r; using 7", raw)
        return 7
    return days if days >= 1 else 7


def _runtime_base_dir() -> Path:
    """Resolve the process namespace when a config root is not explicit."""
    return canonical_data_root()


# ---------------------------------------------------------------------------
# Embedding Config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EmbeddingConfig:
    """Embedding model configuration per mode."""

    model_name: str = "nomic-ai/nomic-embed-text-v1.5"
    dimension: int = 768
    # Provider: "" = auto-detect, "sentence-transformers", "ollama", "cloud",
    # "openai" (V3.4.24: any OpenAI-compatible /v1/embeddings endpoint),
    # "slm-media" (the managed model environment's worker; see core/text_provider.py)
    provider: str = ""
    # Ollama settings (used when provider="ollama" or auto-detected)
    ollama_model: str = "nomic-embed-text"
    ollama_base_url: str = "http://localhost:11434"
    # Azure / cloud settings (Mode C only)
    api_endpoint: str = ""
    api_key: str = ""
    api_version: str = "2024-02-01"
    deployment_name: str = ""

    @property
    def is_cloud(self) -> bool:
        if self.provider == "openai":
            return False
        return bool(self.api_endpoint) or self.provider == "cloud"

    @property
    def is_ollama(self) -> bool:
        return self.provider == "ollama"

    @property
    def is_openai_compatible(self) -> bool:
        """V3.4.24: True when using a custom OpenAI-compatible endpoint."""
        return self.provider == "openai" and bool(self.api_endpoint)


# ---------------------------------------------------------------------------
# LLM Config
# ---------------------------------------------------------------------------

#: Values the OpenAI-compatible and Azure chat APIs accept for ``reasoning_effort``
#: (#355). Empty means "not set": nothing is sent and each provider keeps its default.
REASONING_EFFORTS: tuple[str, ...] = ("none", "minimal", "low", "medium", "high")


def normalize_reasoning_effort(value: object) -> str:
    """``llm.reasoning_effort`` checked at the boundary: "" or one of REASONING_EFFORTS.

    Case and surrounding spaces are forgiven; anything else raises ValueError, so a
    typo is reported where it is made instead of failing every later LLM call.
    """
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"reasoning_effort must be one of {', '.join(REASONING_EFFORTS)}")
    effort = value.strip().lower()
    if effort and effort not in REASONING_EFFORTS:
        raise ValueError(f"reasoning_effort must be one of {', '.join(REASONING_EFFORTS)}, "
                         f"not {value!r}")
    return effort


def _stored_reasoning_effort(llm_data: dict) -> str:
    """config.json's value; a bad one is logged and ignored rather than bricking load."""
    try:
        return normalize_reasoning_effort(llm_data.get("reasoning_effort"))
    except ValueError as exc:
        logger.warning("config.json llm.reasoning_effort ignored: %s", exc)
        return ""


@dataclass(frozen=True)
class LLMConfig:
    """LLM provider configuration per mode.

    Frozen (restored in 4.0.6). ``frozen=True`` also generates ``__hash__``;
    dropping it makes every LLMConfig unhashable, which breaks any set/dict-key
    or cache use at runtime without necessarily failing a test. Updates build a
    NEW instance via ``dataclasses.replace`` and assign it to the mutable
    SLMConfig — see ``v3_api.apply_settings_update`` — so immutability here
    costs nothing.

    All production code creates new instances via LLMConfig(...) or
    dataclasses.replace().
    """

    provider: str = ""             # "" = no LLM, "ollama", "azure", "openai", "anthropic"
    model: str = ""                # Model name/deployment
    api_key: str = ""
    api_base: str = ""
    temperature: float = 0.0       # Deterministic by default
    max_tokens: int = 4096
    timeout_seconds: float = 60.0
    # #355: sent as ``reasoning_effort`` to OpenAI-compatible and Azure providers when
    # set; "" sends nothing (Azure gpt-5 keeps its "none"). See normalize_reasoning_effort.
    reasoning_effort: str = ""

    @property
    def is_available(self) -> bool:
        return bool(self.provider)

    @property
    def has_custom_endpoint(self) -> bool:
        """True when a deliberately configured non-Ollama endpoint exists (#112).

        Mode C's quick-switch guard (PUT /api/v3/mode) needs to tell "nothing
        is configured" apart from "a keyless custom endpoint — llama.cpp,
        vLLM, LM Studio, or any other self-hosted OpenAI-compatible server —
        is already set up". Ollama's endpoint is excluded on purpose: it is
        Mode B's default, never "my own endpoint" for Mode C by itself.
        """
        return bool(self.api_base) and self.provider not in ("", "ollama")


# ---------------------------------------------------------------------------
# Channel Weights
# ---------------------------------------------------------------------------

@dataclass
class ChannelWeights:
    """Retrieval channel weights — 5 channels, query-adaptive."""

    # Semantic should dominate for conversational retrieval (paraphrase matters most).
    semantic: float = 1.5
    bm25: float = 1.0
    entity_graph: float = 1.0
    temporal: float = 1.0
    spreading_activation: float = 1.0  # Phase 3: 5th channel (BC-08: default value)
    hopfield: float = 0.8  # Phase G: 6th channel (Hopfield associative memory)
    # Pictures and pages. Not in as_dict(): the weight joins a recall only when
    # the picture channel ran, so a recall without pictures is unchanged.
    media: float = 1.0

    def as_dict(self) -> dict[str, float]:
        return {
            "semantic": self.semantic,
            "bm25": self.bm25,
            "entity_graph": self.entity_graph,
            "temporal": self.temporal,
            "spreading_activation": self.spreading_activation,
            "hopfield": self.hopfield,
        }


# ---------------------------------------------------------------------------
# Scope Weights
# ---------------------------------------------------------------------------

@dataclass
class ScopeWeights:
    """RRF fusion weights for multi-scope retrieval.

    Personal scope has highest weight (most relevant to current profile).
    Shared scope has medium weight (team/group memories).
    Global scope has lowest weight (public/common knowledge).
    """

    personal: float = 1.0
    shared: float = 0.7
    global_: float = 0.5  # trailing underscore avoids Python keyword

    def __post_init__(self) -> None:
        for name in ("personal", "shared", "global_"):
            val = getattr(self, name)
            if val < 0:
                raise ValueError(f"ScopeWeights values must be non-negative, got {name}={val}")

    def as_dict(self) -> dict[str, float]:
        return {"personal": self.personal, "shared": self.shared, "global": self.global_}


# ---------------------------------------------------------------------------
# Scope Config (multi-scope memory behaviour defaults)
# ---------------------------------------------------------------------------

_VALID_SCOPES = ("personal", "shared", "global")


@dataclass
class ScopeConfig:
    """User-facing defaults for multi-scope (shared) memory.

    SHARED MEMORY IS OPT-IN — NOT a default feature (v3.6.15 product decision).
    The defaults below make a fresh / unconfigured install behave EXACTLY like
    3.6.14: every write is ``personal`` and recall returns only this profile's
    own facts. Another profile's ``global``/``shared`` facts never leak into
    recall until the user explicitly turns sharing on.

      - ``default_scope='personal'``      → writes stay private by default;
      - ``recall_include_global=False``   → don't surface other profiles' global;
      - ``recall_include_shared=False``   → don't surface facts shared *to* me.

    Turning it on is a deliberate act, done either per-call (``--scope`` /
    ``--include-global`` / MCP args) or persistently by editing config.json /
    mode_a|b|c.json (the installer can also write the choice). The CLI/MCP
    boundary passes ``None`` ("not specified") so the engine resolves these
    config values as the effective default.
    """

    default_scope: str = "personal"         # scope assigned to new memories
    recall_include_global: bool = False     # surface scope='global' facts in recall
    recall_include_shared: bool = False     # surface scope='shared' facts in recall

    def __post_init__(self) -> None:
        if self.default_scope not in _VALID_SCOPES:
            raise ValueError(
                f"default_scope must be one of {_VALID_SCOPES}, got {self.default_scope!r}"
            )

    def as_dict(self) -> dict:
        return {
            "default_scope": self.default_scope,
            "recall_include_global": self.recall_include_global,
            "recall_include_shared": self.recall_include_shared,
        }


# ---------------------------------------------------------------------------
# Encoding Config
# ---------------------------------------------------------------------------

def _load_coverage_settings(encoding: "EncodingConfig", section: object) -> None:
    """The two coverage limits from config.json; anything but a whole number
    of 0 or more keeps the default."""
    if not isinstance(section, dict):
        return
    for key in ("coverage_facts_per_memory", "coverage_backfill_per_memory"):
        value = section.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            setattr(encoding, key, value)


def _load_llm_cost_settings(config: "SLMConfig", data: dict) -> None:
    """The two Mode B/C cost settings (#309), over the mode's preset.

    Only these two fields are read: the rest of ``temporal_validator`` (such as
    recall's demotion factor) stays the preset's. A value of the wrong type
    keeps the default, so a 4.2.13 config.json loads exactly as before."""
    validator = data.get("temporal_validator")
    if isinstance(validator, dict):
        checks = validator.get("max_llm_checks")
        if isinstance(checks, int) and not isinstance(checks, bool) and checks >= 0:
            config.temporal_validator = replace(config.temporal_validator,
                                                max_llm_checks=checks)
    encoding = data.get("encoding")
    if isinstance(encoding, dict) and isinstance(encoding.get("context_generation_llm"), bool):
        config.encoding.context_generation_llm = encoding["context_generation_llm"]


@dataclass
class EncodingConfig:
    """Configuration for the encoding (memory creation) pipeline."""

    # Fact extraction
    chunk_size: int = 10           # Conversation turns per extraction chunk
    max_facts_per_chunk: int = 10  # V3.3.11: increased from 5 to preserve more details
    # 4.2.5: verbatim facts per memory for sentences extraction missed (0 = off)
    coverage_facts_per_memory: int = 40
    # 4.2.5: the same, for memories saved before it (the daemon backfill);
    # config.json "encoding" turns it on, e.g. 10
    coverage_backfill_per_memory: int = 0  # off until measured on a large store
    # 4.2.14 (#309): Mode B/C ask the model for each fact's context sentence;
    # false = rule-based sentences (Mode A's), one model call less per fact
    context_generation_llm: bool = True
    min_fact_confidence: float = 0.3

    # Entity resolution
    entity_similarity_threshold: float = 0.85
    max_entity_candidates: int = 10

    # Graph construction
    semantic_edge_top_k: int = 5   # Top-K semantic edges per new fact
    temporal_edge_window_hours: int = 168  # 1 week

    # Consolidation
    consolidation_similarity_threshold: float = 0.85
    max_consolidation_candidates: int = 5

    # Entropy gate
    entropy_threshold: float = 0.95

    # Entity reflexion (Wave Q1) — Mode B/C self-review of extracted entities.
    # Fail-open; one extra bounded LLM call per chunk. Mode A is unaffected.
    enable_entity_reflexion: bool = True
    reflexion_max_facts: int = 8


# ---------------------------------------------------------------------------
# Retrieval Config
# ---------------------------------------------------------------------------

@dataclass
class RetrievalConfig:
    """Configuration for the retrieval (recall) pipeline."""

    # Fusion
    rrf_k: int = 15               # RRF smoothing constant (k=15 for candidate pools of 50-200)
    top_k: int = 20               # Final results to return

    # Per-channel
    semantic_top_k: int = 50      # ANN pre-filter candidates
    bm25_top_k: int = 50
    entity_graph_max_hops: int = 3
    temporal_proximity_days: int = 30

    # Reranking (V3.3.2: ONNX backend enabled for all modes)
    # V3.4.2: Tested gte-reranker-modernbert-base (8K context) — REGRESSED
    # LoCoMo from 68.4% to 64.1%. Reverted to MiniLM-L-12-v2. The 512-token
    # limit is acceptable because SLM's multi-producer retrieval pre-filters
    # relevant facts before reranking. See bench-v342-locomo.md.
    use_cross_encoder: bool = True
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"
    # 4.1.18: a separate decision on whether a recall actually answers the
    # question (retrieval/sufficiency.py). Exactly one backend runs, never two:
    #   "laya" — local Laya-MLX (Apple Silicon); memory text stays on the machine.
    #   "jev"  — hosted Jev; needs a key and ``sufficiency_jev_consent``; the
    #            question and the top memories are sent to the chosen provider.
    #   "off"  — no answer check.
    #   "auto" — "laya" when it is installed and supported, otherwise "off".
    #            "auto" NEVER resolves to "jev": data leaves the machine only
    #            when someone chose that.
    # Switching takes effect without a restart (engine_wiring.attach_
    # sufficiency_judge): the running check stops before the next one starts.
    sufficiency_judge: str = "auto"
    # An interpreter with laya-mlx installed. "" = find one: the SLM-managed
    # install when it is ready, else SLM's own (the ``laya`` extra). When set
    # it is used or the check is off — never silently swapped for another.
    sufficiency_python: str = ""
    # A Hugging Face repo id, or a local snapshot folder. Responses name the
    # weights as repo@revision, never by their path on this machine.
    sufficiency_model: str = "aac6fef/laya-mlx"
    # Where the Laya weights are cached. "" = the Hugging Face default.
    sufficiency_hf_home: str = ""
    sufficiency_timeout_s: float = 1.5
    # Hosted Jev. The key is NOT here: it lives in its own owner-only file
    # (core/judge_keys.py) so no config dump can ever carry it.
    sufficiency_jev_provider: str = "typesafe"  # "typesafe" | "openrouter" | "custom"
    # #360: with provider "custom", your own endpoint that speaks Jev's System
    # One protocol, and the model name to ask it for ("" = send "default" and
    # accept whatever model answers). Jev stays the default; this is never
    # chosen for you. Its answers are NOT calibrated against Jev's thresholds:
    # until you measure it on your own store it reports confidence but never
    # makes a recall abstain. A loopback address keeps everything on this
    # machine and needs no consent; any other address needs
    # sufficiency_jev_consent, like Jev. Set with `slm answer-check endpoint`.
    sufficiency_jev_endpoint: str = ""
    sufficiency_jev_model: str = ""
    sufficiency_jev_consent: bool = False
    sufficiency_jev_timeout_s: float = 2.0
    # Optional, inside the Jev option only: the same single request also asks
    # Jev to reorder the top ``sufficiency_jev_rerank_k`` results (clamped to
    # 5..30). It sends more memories than the answer check alone, so it has its
    # own consent, and both must be the boolean True. Laya never reorders.
    # Turning Jev off, removing its key or withdrawing either consent clears both.
    sufficiency_jev_rerank: bool = False
    sufficiency_jev_rerank_k: int = 20
    sufficiency_jev_rerank_consent: bool = False
    # "" = PyTorch (~500MB stable), "onnx" = ONNX (leaks on ARM64 CoreML),
    # "openai"/"remote" = v3.8.12 (issue #105) OpenAI-compatible /v1/rerank
    # endpoint (llama-server, TEI, Infinity, vLLM, Cohere-shaped services).
    cross_encoder_backend: str = ""

    # v3.8.12 (issue #105): remote reranker endpoint. The bundled default
    # cross-encoder (ms-marco-MiniLM-L-12-v2) is ENGLISH-ONLY, so non-English
    # deployments scored their own language with a model that cannot read it.
    # Pointing this at a multilingual reranker (bge-reranker-v2-m3, a Qwen
    # reranker, …) is the same escape hatch remote embeddings got in v3.4.24.
    #
    # This key was accepted-and-ignored before 3.8.12 (issue #103): it was not
    # a dataclass field, so ``SLMConfig.load`` filtered it out without a word.
    # It is now read, validated, and — when it disagrees with the backend —
    # reported as a loud configuration error instead of nothing at all.
    cross_encoder_endpoint: str = ""
    # Optional bearer token. SLM_CROSS_ENCODER_API_KEY takes precedence.
    # When persisted for backward compatibility, config.json is atomically
    # forced to owner-only mode 0600 by save().
    cross_encoder_api_key: str = ""
    # Per-request read budget for the remote reranker. It can only TIGHTEN the
    # per-call limit: each rerank call, retries included, is held to 1 s of
    # wall clock (SLM_REMOTE_RERANK_DEADLINE_S allows longer), so a slow or
    # hung reranker degrades to fusion order rather than holding recall open.
    cross_encoder_timeout_seconds: float = 15.0

    # v3.9.x (issue #112): plain-HTTP trust for private-LAN reranker endpoints.
    # When True (the default), numeric RFC1918/ULA/link-local addresses may use
    # plain HTTP — the same security model as the local reranker, where memory
    # text only crosses the loopback. Set to False in hardened deployments
    # (zero-trust networks, shared colocation) to require HTTPS for all
    # non-loopback hosts, including private-LAN addresses.
    #
    # THREAT MODEL: setting this True does NOT prevent a MITM attack by an
    # adversary on the same physical LAN (e.g. ARP spoofing). This flag means
    # "my LAN is under my control and I accept that residual risk." It is not
    # a claim that private-LAN traffic is cryptographically secure.
    trust_plain_http_lan: bool = True

    @property
    def is_remote_cross_encoder(self) -> bool:
        """True when reranking is served by a remote HTTP endpoint."""
        from superlocalmemory.retrieval.remote_reranker import (
            is_remote_cross_encoder_backend,
        )

        return (
            is_remote_cross_encoder_backend(self.cross_encoder_backend)
            and bool(self.cross_encoder_endpoint)
        )

    # Agentic (Mode C only)
    agentic_max_rounds: int = 3
    agentic_confidence_threshold: float = 0.3

    # v3.8.2: Client-driven agentic (the recall spine's global flag).
    # The agent hot path (CLI / MCP / plugins) is consumed by a frontier
    # LLM (Claude Code, Copilot, Codex, …) that reformulates multi-hop /
    # low-confidence queries far better than the local Ollama model. So the
    # hot path DELEGATES the agentic reformulation loop to that calling LLM:
    # it returns fast local retrieval (all six channels + reranker) plus the
    # confidence signals (no_confident_match / answer_confidence / abstained),
    # and never spends an internal LLM round unless a caller asks for it.
    #   True  (default) → hot path skips the internal agentic round
    #                     (equivalent to fast=True) and the client drives
    #                     refinement. Consistent ~1.5-2s recall, no LLM tail.
    #   False           → hot path always runs the internal agentic round
    #                     when a query looks multi-hop / low-confidence
    #                     (equivalent to fast=False) — for deployments with
    #                     no smart client in front of SLM.
    # This ONLY sets the default when a caller does not pass ``fast``
    # explicitly. The dashboard human path (search-all → cluster summary)
    # passes fast=False directly and always keeps internal synthesis.
    # Env kill-switch: SLM_HOT_PATH_INTERNAL_AGENTIC=1 forces internal-on.
    client_driven_agentic: bool = True

    # Spreading activation
    spreading_activation_decay: float = 0.7
    spreading_activation_threshold: float = 0.1

    # Hopfield (Phase G: 6th channel)
    hopfield_top_k: int = 50

    # Trust weighting — apply Bayesian trust scores to retrieval ranking.
    # When enabled, each fact's score is multiplied by a trust weight in [0.5, 1.5].
    # Low-trust facts are demoted; high-trust facts are promoted.
    # Default trust = 1.0 (no effect when no trust data exists).
    use_trust_weighting: bool = True

    # Ablation channel control for experiments.
    # List of channel names to SKIP during retrieval (e.g., ["bm25", "entity_graph"]).
    # Used by s19_runner for ablation experiments. Empty = all channels active.
    disabled_channels: list[str] = field(default_factory=list)

    # v3.6.6: Evidence floor — gate on per-channel scores, not fused/RRF score.
    # Nonsense queries earn 0.0 on every primary channel; real matches earn
    # semantic >= 0.85 or bm25 > 0. The discriminator is earned channel evidence.
    # Env kill-switch: SLM_RECALL_NO_FLOOR=1 disables without release.
    evidence_floor_enabled: bool = True
    # Minimum RAW cosine for meaning-only evidence (the channel stores (cos+1)/2; the
    # floor is converted once in retrieval.time_window.has_primary_evidence). Measured
    # 2026-10-11 on a 26k-fact store: unrelated text peaks at raw 0.61, true answers
    # start at 0.62. Keyword, entity and time evidence pass regardless of this value.
    min_semantic_evidence: float = 0.60
    # 4.1.25: the answer-support gate (retrieval/support_gate.py). When no
    # recalled memory supports the question, recall returns nothing with a
    # plain reason (``show_weak`` shows the weak matches). Env kill-switch:
    # SLM_RECALL_NO_SUPPORT_GATE=1 disables it without a release.
    answer_support_gate: bool = True
    # 4.1.25: query rewriting for the keyword channel only (retrieval/
    # query_rewrite.py): base forms and entity aliases in every mode; in Mode B
    # optionally a few keywords from the LOCAL model, bounded by the timeout and
    # failing open. The gate and the cross-encoder always read the original
    # question, so a rewrite can never make nonsense answer.
    query_rewrite: bool = True
    query_rewrite_llm: bool = False
    query_rewrite_timeout_s: float = 0.8
    media_min_score: float = 0.30   # Picture similarity that counts as evidence

    # v3.6.6: Recall output budget — protect consuming agents from 585KB responses.
    recall_per_fact_max_chars: int = 2400  # ~600 tokens; head 70% + tail 30%
    recall_total_max_chars: int = 12000    # ~3K tokens; stubs beyond this

    # Wave Q2b: attach a precomputed community summary as thematic context when
    # the top results cluster in one community. Read-only lookup, gated, and
    # fail-open — never a per-query LLM call. Kill-switch for tuning.
    enable_community_context: bool = True

    # Recency query strategy.
    # When False, queries matching present-activity phrases fall through to
    # factual routing — one-line rollback without touching strategy.py.
    enable_recency_strategy: bool = True
    # Strength of the recency prior applied during final-score fusion.
    # 0.0 = no recency bias (restores previous ranking exactly).
    # Consumed by a separate ranking stage; this field makes the knob
    # configurable without further edits to this class.
    recency_prior_strength: float = 0.5
    # A fact written moments ago has no embedding yet, so it scores zero on the
    # semantic channel — the same score a genuinely unrelated fact gets. Inside
    # this window that zero is read as "not computed yet", not as "unrelated".
    write_recency_floor_enabled: bool = True
    write_recency_floor_minutes: float = 60.0

    # 4.1.19: kind-aware ordering (retrieval/kind_aware.py). False = recall's
    # order is exactly what it is without the pass. The boost is how far a
    # memory whose kind matches the question may pass a neighbour with a higher
    # ranking key, as a fraction of its own key; clamped to [0, 0.5], and a
    # non-number reads as 0.15. Only the boolean False turns the pass off.
    kind_aware: bool = True
    kind_aware_boost: float = 0.15
    # 4.1.20: the Answer Check tab's history — outcomes and timings of recent
    # checks (never questions or memories), kept on this machine. Days clamp to
    # 1..365, rows per profile to 1,000..10,000 (a data export carries at most
    # 10,000 rows per table). Names must not start with ``sufficiency_``.
    answer_check_history: bool = True
    answer_check_history_days: int = 30
    answer_check_history_max_rows: int = 10_000

    def __post_init__(self) -> None:
        from superlocalmemory.retrieval.kind_aware import validated_settings

        enabled, boost = validated_settings(self.kind_aware, self.kind_aware_boost)
        if (enabled, boost) != (self.kind_aware, self.kind_aware_boost):
            logger.warning("retrieval.kind_aware=%r, kind_aware_boost=%r is out of range; "
                           "using %r, %r", self.kind_aware, self.kind_aware_boost,
                           enabled, boost)
        self.kind_aware, self.kind_aware_boost = enabled, boost

    def reranker_enabled(self) -> bool:
        """Whether the cross-encoder reranker should run right now.

        `use_cross_encoder` is the user's persisted choice (config.json,
        ``slm reconfigure``). ``SLM_RERANKER_ENABLED`` is a process-only
        override for RAM-constrained shared hosts (the Cursor/Grok "lite" bot
        profile) — read here, at the point of use, rather than written into
        this field, so it can never leak into config.json through a later
        ``SLMConfig.save()``. Unset env = the persisted value, unchanged.
        Every caller that decides or *reports* whether the reranker is active
        goes through this one method, so the dashboard/doctor/MCP status can
        never disagree with what engine_wiring actually built.
        """
        override = os.environ.get("SLM_RERANKER_ENABLED")
        if override is not None:
            return override.strip().lower() not in ("0", "false", "no", "off")
        return self.use_cross_encoder


# ---------------------------------------------------------------------------
# Math Config
# ---------------------------------------------------------------------------

@dataclass
class MathConfig:
    """Configuration for mathematical layers."""

    # Fisher-Rao
    fisher_temperature: float = 15.0
    fisher_bayesian_update: bool = True
    # "simplified" = local Mahalanobis-like (fast, existing behaviour)
    # "full"       = Atkinson-Mitchell geodesic from FisherRaoMetric class
    fisher_mode: str = "simplified"

    # Langevin
    langevin_dt: float = 0.005
    langevin_temperature: float = 0.3
    langevin_persist_positions: bool = True
    langevin_weight_range: tuple[float, float] = (0.0, 1.0)

    # Hopfield

    # Ebbinghaus-Langevin coupling in maintenance (Phase 5 — P1-ELC)
    # When True, the maintenance cycle computes the combined Ebbinghaus-Langevin
    # coupled state for each fact and writes back the lifecycle zone.
    # Defaults to False to preserve existing maintenance behaviour.
    ebbinghaus_langevin_coupling_enabled: bool = False

    # Sheaf (at encoding time, NOT retrieval)
    # 4.1.18: off by default. A measured A/B on a real store showed it changes
    # no recall answer, while it runs on every store and every maintenance
    # pass. This one flag gates all three places it is used: the store-time
    # check, the maintenance pass, and Mode A contradiction detection in the
    # temporal validator (which finds none without it). True turns it back on.
    sheaf_at_encoding: bool = False
    sheaf_contradiction_threshold: float = 0.45
    # Max edges to check per fact during sheaf consistency.
    # At 18K+ edges, coboundary computation becomes O(N*dim^2) and hangs.
    # Facts with more edges than this skip sheaf check (still get contradiction
    # detection via consolidator UPDATE/SUPERSEDE path).
    sheaf_max_edges_per_check: int = 200
    # Every config saved before 4.1.18 wrote sheaf_at_encoding: true because
    # save() writes the whole section — a stored default, not a choice. A
    # section without this marker is read as that old default and switched
    # off once; a section with it is respected, so turning it back on sticks.
    sheaf_default_reviewed: bool = True

    # Rate-Distortion (production only, disabled for benchmarks)


# ---------------------------------------------------------------------------
# Store Config (v3.6.6)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StoreConfig:
    """Configuration for the remember/store write path (v3.6.6).

    Ingest gate: protect the DB from oversized facts and prompt-template
    pollution. Defaults ON; env kill-switch SLM_INGEST_NO_GATE=1.
    """

    # Max chars for the FACT content stored in atomic_facts.content.
    # Content above this is clamped to head 70% + tail 30% + truncation marker.
    # The FULL original is preserved in the memories table row. Set high (24K
    # ≈ 6K tokens) so only pathological pastes are touched; normal dense
    # session-handoff memories (6-15K chars) are stored 100% intact.
    max_verbatim_chars: int = 24000

    # Hard upper bound in bytes. Content above this is rejected outright.
    # Nobody's "memory" is a megabyte (MCP: success=False, HTTP: 413).
    max_ingest_bytes: int = 1_048_576  # 1 MB


# ---------------------------------------------------------------------------
# Context Injection (v3.4.65)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InjectionConfig:
    """Context-injection budgets & framing (v3.4.65).

    Single source of truth for what reaches the agent at session_init,
    prestage_context, and the recall hooks. Replaces scattered char caps.

    Budgets are in *estimated tokens* (chars/4 heuristic; see
    core/injection.estimate_tokens). Mode-aware: A=fast/cheap, C=rich.
    """
    enabled: bool = True

    # Mode-aware TOTAL budget (core block + recall), in estimated tokens.
    total_budget_tokens_a: int = 2000
    total_budget_tokens_b: int = 4000
    total_budget_tokens_c: int = 8000

    # Per-memory ceiling (estimated tokens). Whole-memory inclusion until
    # the total budget is hit; this only clamps a single oversized memory.
    per_memory_max_tokens: int = 600

    # Core Memory Block (Letta pattern).
    core_block_enabled: bool = True
    core_block_max_facts: int = 5
    core_block_max_tokens: int = 1000
    core_block_importance_min: float = 0.8
    core_block_min_access_count: int = 2

    # Lost-in-the-middle: place strongest at top & bottom edges.
    edge_ordering: bool = True

    # Trust framing. False (shipped) = cautious "reference only" wrapper.
    # True (Varun personal) = clean "memory context" framing.
    # redact_secrets ALWAYS runs regardless.
    trust_first_party: bool = False

    # prestage_context response byte cap (was hardcoded 16 KB).
    prestage_max_response_bytes: int = 64 * 1024


# ---------------------------------------------------------------------------
# Master Config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConsolidationConfig:
    """Configuration for sleep-time consolidation (Phase 5).

    Ships enabled by default. Users can disable via slm config.
    """

    enabled: bool = True
    step_count_trigger: int = 50            # Lightweight consolidation every N stores (L7)
    session_trigger: bool = True            # Run on session end
    idle_timeout_seconds: int = 300         # 5 min inactivity
    scheduled_sessions: int = 5             # Full consolidation every N sessions
    core_memory_char_limit: int = 2000      # Total chars across all blocks
    block_char_limit: int = 500             # Per-block character limit
    compression_similarity: float = 0.85    # Dedup threshold for compression
    promotion_min_access: int = 3           # Min access count for promotion
    promotion_min_trust: float = 0.5        # Min trust for promotion
    decay_days_threshold: int = 30          # Edge decay after N days


@dataclass(frozen=True)
class ForgettingConfig:
    """Ebbinghaus forgetting configuration."""

    enabled: bool = True
    # Strength coefficients
    alpha: float = 2.0              # Access frequency weight (log scale)
    beta: float = 1.5               # Importance weight (PageRank)
    gamma: float = 1.0              # Confirmation count weight
    delta: float = 0.5              # Emotional salience weight
    # Strength bounds
    min_strength: float = 0.1       # Floor (prevents instant forgetting)
    max_strength: float = 100.0     # Ceiling (numerical stability)
    # Zone thresholds
    archive_threshold: float = 0.2  # Below this -> ARCHIVE
    forget_threshold: float = 0.05  # Below this -> FORGOTTEN
    # Spaced repetition
    learning_rate: float = 1.0      # eta in spaced repetition update
    # Coupling
    forgetting_drift_scale: float = 0.5  # How strongly forgetting affects Langevin drift
    # Trust-weighted forgetting (Paper 3, Section 5.5)
    trust_kappa: float = 2.0  # Sensitivity: lambda_eff = lambda * (1 + trust_kappa * (1 - tau))
    # Scheduler
    scheduler_interval_minutes: int = 30  # How often to recompute retentions
    # Immunity
    core_memory_immune: bool = True  # Core Memory blocks never forget


@dataclass(frozen=True)
class ReaperConfig:
    """Process health & stale reaper configuration (Phase H0).

    Prevents zombie SLM processes from exhausting RAM.
    """

    enabled: bool = True
    heartbeat_interval_seconds: int = 60
    orphan_age_threshold_hours: float = 4.0
    pid_file_path: str = ""
    graceful_timeout_seconds: float = 5.0


@dataclass(frozen=True)
class PolarQuantConfig:
    """PolarQuant embedding quantization configuration.

    Random orthogonal rotation + recursive polar + scalar quantization.
    Reference: TurboQuant (ICLR 2026), PolarQuant (arXiv 2502.02617).
    """

    dimension: int = 768
    rotation_matrix_path: str = ""  # empty = ~/.superlocalmemory/polar_rotation.npy
    seed: int = 42                  # reproducible rotation matrix
    codebook_method: str = "turbo"  # "turbo" (default) or "polar_legacy"


@dataclass(frozen=True)
class QJLConfig:
    """QJL 1-bit residual correction configuration.

    Random projection + sign-bit quantization for asymmetric IP estimation.
    Reference: QJL (AAAI 2025, arXiv 2406.03482).
    """

    projection_dim: int = 128
    seed: int = 43  # separate from PolarQuant


@dataclass(frozen=True)
class QuantizationConfig:
    """Memory-aware embedding quantization (EAP + LP2E).

    Couples Ebbinghaus retention to embedding precision.
    """

    enabled: bool = True
    polar: PolarQuantConfig = field(default_factory=PolarQuantConfig)
    qjl: QJLConfig = field(default_factory=QJLConfig)
    default_bit_width: int = 32
    eap_enabled: bool = True
    #: Inert: no code reclaims vectors, so False changes nothing (EAP says so when it runs).
    #: Kept so a saved config that names it still loads.
    keep_float32_backup: bool = True
    auto_compact_interval_hours: int = 6
    polar_search_penalty: float = 0.97  # V3.3.8: 0.95→0.97, TurboQuant has lower MSE


@dataclass(frozen=True)
class CCQConfig:
    """Cognitive Consolidation Quantization configuration (Phase E).

    Ships enabled by default. CCQ runs as Step 7 of the consolidation cycle.
    Biological analogy: sleep-time hippocampal-neocortical transfer.
    """

    enabled: bool = True

    # Candidate identification
    retention_threshold: float = 0.5
    max_candidates_per_run: int = 200

    # Clustering
    min_entity_overlap: int = 2
    temporal_window_days: int = 7
    min_cluster_size: int = 3
    max_cluster_size: int = 20

    # Gist extraction
    use_llm_gist: bool = True
    max_gist_chars: int = 500
    min_entity_coverage: float = 0.5

    # Embedding compression
    target_bit_width: int = 2
    compress_embeddings: bool = True

    # Scheduling
    store_count_trigger: int = 100
    run_on_session_end: bool = True

    # Safety
    core_memory_immune: bool = True


@dataclass(frozen=True)
class SAGQConfig:
    """Spreading Activation-Guided Quantization configuration.

    Centrality formula:
        centrality(i) = w_pagerank * pr_norm + w_degree * deg_norm + w_sa_freq * sa_freq_norm

    SAGQ precision:
        sagq_bw = b_min + (b_max - b_min) * centrality, snapped to valid_bit_widths

    Combined precision (with Phase A EAP):
        final_bw = max(eap_bw, sagq_bw)
    """

    enabled: bool = True

    # Centrality weights (MUST sum to 1.0 -- validated in __post_init__)
    w_pagerank: float = 0.5      # PageRank structural importance
    w_degree: float = 0.3        # Degree centrality (connection count)
    w_sa_freq: float = 0.2       # Spreading activation frequency (7-day window)

    # Bit-width range
    b_min: int = 2               # Minimum bit-width (most aggressive quantization)
    b_max: int = 32              # Maximum bit-width (full float32 precision)

    # Valid bit-widths (snapping targets) -- must be sorted ascending
    valid_bit_widths: tuple[int, ...] = (2, 4, 8, 32)

    # SA frequency window (days to look back in activation_cache)
    sa_frequency_window_days: int = 7

    # Scheduler
    scheduler_interval_hours: float = 6.0   # How often to run combined scheduler

    def __post_init__(self) -> None:
        weight_sum = self.w_pagerank + self.w_degree + self.w_sa_freq
        if abs(weight_sum - 1.0) > 1e-6:
            raise ValueError(
                f"SAGQConfig centrality weights must sum to 1.0, got {weight_sum:.6f}"
            )
        if not self.valid_bit_widths:
            raise ValueError("SAGQConfig.valid_bit_widths must not be empty")
        if self.b_min < 1:
            raise ValueError(f"SAGQConfig.b_min must be >= 1, got {self.b_min}")
        if self.b_max < self.b_min:
            raise ValueError(
                f"SAGQConfig.b_max ({self.b_max}) must be >= b_min ({self.b_min})"
            )


@dataclass(frozen=True)
class ParameterizationConfig:
    """Soft prompt parameterization configuration (Phase F: The Learning Brain).

    Controls pattern extraction, prompt generation, injection, and lifecycle.
    Ships enabled by default. Pure text soft prompts — no LoRA, no weights.
    """

    enabled: bool = True

    # Pattern extraction
    min_confidence: float = 0.7        # Minimum pattern confidence [0.3, 1.0]
    min_evidence: int = 5              # Minimum evidence count for behavioral/workflow
    cross_project_boost: float = 1.2   # 20% confidence boost for cross-project patterns

    # Prompt generation
    max_prompt_tokens: int = 500       # Token budget for soft prompts
    max_memory_tokens: int = 1500      # Token budget for regular memories
    categories_enabled: tuple[str, ...] = (
        "identity", "tech_preference", "communication_style",
        "workflow_pattern", "project_context", "topic_interest",
        "decision_history", "avoidance",
    )

    # Lifecycle
    refresh_interval_hours: float = 24.0   # Min hours between parameterization runs
    effectiveness_tracking: bool = True     # Track prompt effectiveness via feedback


@dataclass(frozen=True)
class TemporalValidatorConfig:
    """Configuration for temporal intelligence (Phase 4).

    Ships enabled by default. Users can disable via slm config.
    """

    enabled: bool = True
    mode: str = "a"                              # "a" (sheaf), "b"/"c" (LLM)

    # Sheaf contradiction threshold
    contradiction_threshold: float = 0.45        # Mode A threshold (768d)

    # P5-INT-01: superseded facts are DEMOTED in recall, not hidden. A fact
    # marked system_expired_at keeps its channel evidence but its per-channel
    # score is multiplied by this factor, so current facts rank above it while
    # nothing valid silently vanishes (Mem0-2026 non-destructive design;
    # retrieval-time recency resolves conflicts). 0.0 restores the old hide
    # behaviour; 1.0 disables demotion.
    superseded_demotion_factor: float = 0.25

    # LLM pre-filter threshold (lower to catch more candidates)
    llm_prefilter_threshold: float = 0.30

    # Max LLM checks per new fact (cost control)
    max_llm_checks: int = 5

    # Trust penalty for expired facts
    expiration_trust_penalty: float = -0.2

    # Include expired facts in historical queries
    include_expired_in_history: bool = True

    # Event-time (valid_until) demotion factor, applied like
    # superseded_demotion_factor but for facts whose stated validity window has
    # elapsed. Default matches the prior hardcoded constant (0.5).
    event_time_demotion_factor: float = 0.5


@dataclass(frozen=True)
class EvolutionConfig:
    """Configuration for Skill Evolution Engine (v3.4.10).

    OFF by default — opt in via `slm setup` (interactive) or
    `slm config set evolution.enabled true` (CLI). Enabling makes
    background LLM calls; the enable flow surfaces a cost advisory.

    Backend auto-detection priority:
      1. `claude` CLI available → spawn `claude --model haiku` (ECC pattern, free)
      2. Ollama running → use Ollama (free, local)
      3. API key set → use Anthropic/OpenAI API (paid)
      4. Nothing → dashboard-only (show candidates, manual evolution)

    Model selection (v3.7.9): each pipeline step is configurable and
    defaults to the lowest-cost capable model for the active backend
    (Claude→haiku, Ollama→local). Leave a field empty ("") for "auto".
    The blind verifier is kept on a *different* model from the generator
    so it can't grade its own homework; see
    ``evolution.model_selection.resolve_evolution_models``.
    """

    enabled: bool = False                        # OFF by default, opt-in
    backend: str = "auto"                        # auto, claude, ollama, anthropic, openai
    max_evolutions_per_cycle: int = 3            # Budget cap per consolidation
    # Empty string == "auto" (resolve cheapest capable model at runtime).
    # Accepts short aliases ("haiku"/"sonnet") or allow-listed model ids.
    mutation_model: str = ""                     # generator (quality-sensitive)
    verify_model: str = ""                       # blind verifier (must differ from generator)
    confirm_model: str = ""                      # cheap yes/no gate


@dataclass(frozen=True)
class AutoInvokeConfig:
    """Configuration for the Auto-Invoke Engine (Phase 2).

    Ships enabled by default. Users can disable via slm config.

    References:
      - SYNAPSE: FOK gating (fok_threshold = 0.12)
      - ACT-R: base-level activation (act_r_decay = 0.5)
      - Zep/Hindsight: multi-signal ranking consensus
    """

    enabled: bool = True
    profile_id: str = "default"

    # Scoring weights (4-signal default) -- must sum to 1.0
    weights: dict = field(default_factory=lambda: {
        "similarity": 0.40,
        "recency": 0.25,
        "frequency": 0.20,
        "trust": 0.15,
    })

    # ACT-R mode (3-signal alternative) -- must sum to 1.0
    use_act_r: bool = False
    act_r_weights: dict = field(default_factory=lambda: {
        "similarity": 0.40,
        "base_level": 0.35,
        "trust": 0.25,
    })
    act_r_decay: float = 0.5                   # Power-law decay exponent

    # FOK gating (Feeling-of-Knowing)
    fok_threshold: float = 0.12                # SYNAPSE minimum score gate

    # Retrieval limits
    max_memories_injected: int = 10
    candidate_multiplier: int = 3              # candidates = limit * multiplier

    # Mode A degradation weights -- must sum to 1.0
    mode_a_weights: dict = field(default_factory=lambda: {
        "similarity": 0.00,
        "recency": 0.40,
        "frequency": 0.35,
        "trust": 0.25,
    })

    # Behavioral
    include_archived: bool = False
    relevance_threshold: float = 0.3           # Legacy compat with AutoRecall


# ---------------------------------------------------------------------------
# Deployment Config (v3.8.0)
# ---------------------------------------------------------------------------

_VALID_DEPLOYMENT_MODES = ("personal", "enterprise")


@dataclass(frozen=True)
class DeploymentConfig:
    """Deployment mode configuration.

    Personal (default, safe defaults):
        Single-user install. No login required, no PII redaction, no
        retention scheduler. Behaviour is identical to pre-3.8.0 installs.

    Enterprise:
        Multi-user / team / company install. Login required, PII redacted,
        retention scheduler active, audit enabled.

    SAFE DEFAULTS = Personal — an existing config.toml with no [deployment]
    section continues to behave exactly as before.  Adding a [deployment]
    section is opt-in; removing it reverts to Personal automatically.
    """

    mode: str = "personal"          # "personal" | "enterprise"
    require_login: bool = False
    pii_redaction: bool = False
    retention_enabled: bool = False
    audit: bool = True

    def __post_init__(self) -> None:
        if self.mode not in _VALID_DEPLOYMENT_MODES:
            raise ValueError(
                f"DeploymentConfig.mode must be one of {_VALID_DEPLOYMENT_MODES!r}, "
                f"got {self.mode!r}"
            )

    @property
    def is_personal(self) -> bool:
        """True when operating in personal (single-user) mode."""
        return self.mode == "personal"

    @property
    def is_enterprise(self) -> bool:
        """True when operating in enterprise (team/company) mode."""
        return self.mode == "enterprise"

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "require_login": self.require_login,
            "pii_redaction": self.pii_redaction,
            "retention_enabled": self.retention_enabled,
            "audit": self.audit,
        }


#: Canonical Personal preset — all permissive defaults.
DEPLOYMENT_PERSONAL = DeploymentConfig(
    mode="personal",
    require_login=False,
    pii_redaction=False,
    retention_enabled=False,
    audit=True,
)

#: Canonical Enterprise preset — all enforcement defaults.
DEPLOYMENT_ENTERPRISE = DeploymentConfig(
    mode="enterprise",
    require_login=True,
    pii_redaction=True,
    retention_enabled=True,
    audit=True,
)


def load_deployment_config(
    config_toml_path: Path | None = None,
) -> DeploymentConfig:
    """Parse [deployment] from config.toml with fail-closed invalid-state handling.

    config.toml is the installer-written performance config (separate from the
    daemon's config.json managed by SLMConfig). This function reads ONLY the
    [deployment] section. All other sections are ignored.

    Args:
        config_toml_path: Explicit path to config.toml. When None, resolved to
            ``~/.superlocalmemory/config.toml`` via the canonical data root.

    Returns:
        DeploymentConfig — Personal only when the file or deployment section is
        absent. A present but invalid deployment configuration resolves to the
        enterprise preset so startup controls cannot silently downgrade.
    """
    if config_toml_path is None:
        try:
            config_toml_path = _runtime_base_dir() / "config.toml"
        except Exception:
            return DEPLOYMENT_PERSONAL

    if not config_toml_path.exists():
        return DEPLOYMENT_PERSONAL

    try:
        import tomllib as _tomllib
        raw = config_toml_path.read_text(encoding="utf-8")
        data = _tomllib.loads(raw)
    except Exception as exc:
        logger.warning(
            "load_deployment_config: failed to parse %s: %s", config_toml_path, exc
        )
        return DEPLOYMENT_ENTERPRISE

    if "deployment" not in data:
        # No [deployment] section — personal defaults, no behaviour change.
        return DEPLOYMENT_PERSONAL
    dep = data["deployment"]
    if not isinstance(dep, dict):
        logger.warning(
            "load_deployment_config: [deployment] in %s is not a table — "
            "failing closed to enterprise",
            config_toml_path,
        )
        return DEPLOYMENT_ENTERPRISE

    raw_mode = str(dep.get("mode", "")).lower()
    if raw_mode not in _VALID_DEPLOYMENT_MODES:
        logger.warning(
            "load_deployment_config: unknown mode %r in %s — failing closed to enterprise",
            raw_mode, config_toml_path,
        )
        return DEPLOYMENT_ENTERPRISE

    # Use the preset for the mode as the base so omitted keys inherit
    # sensible values (enterprise → require_login=True etc.).
    base = DEPLOYMENT_ENTERPRISE if raw_mode == "enterprise" else DEPLOYMENT_PERSONAL

    def _strict_bool(name: str, default: bool) -> bool:
        value = dep.get(name, default)
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a TOML boolean")
        return value

    try:
        return DeploymentConfig(
            mode=raw_mode,
            require_login=_strict_bool("require_login", base.require_login),
            pii_redaction=_strict_bool("pii_redaction", base.pii_redaction),
            retention_enabled=_strict_bool(
                "retention_enabled", base.retention_enabled
            ),
            audit=_strict_bool("audit", base.audit),
        )
    except (ValueError, TypeError) as exc:
        logger.warning(
            "load_deployment_config: invalid values in [deployment] in %s: %s — "
            "failing closed to enterprise",
            config_toml_path, exc,
        )
        return DEPLOYMENT_ENTERPRISE


# ---------------------------------------------------------------------------
# Diagnostics Config (4.2.37)
# ---------------------------------------------------------------------------
#
# One switch, ``diagnostics.level``, decides how much bookkeeping a store keeps.
# ``standard`` (the default) keeps everything recall and remember READ and drops
# what is redundant or purely diagnostic; ``full`` keeps all of it, as 4.2.36
# did. Named overrides change one item and leave the rest on the level.
#
# Where it is set, highest first: ``SLM_DIAGNOSTICS_LEVEL`` /
# ``SLM_DIAGNOSTICS_<ITEM>`` in the environment, then the ``diagnostics``
# section of config.json, then the level's own value. Anything unreadable falls
# back to the next source and, for the level itself, to ``standard``: a typo
# never turns heavier bookkeeping on (nor, for an item, loosens a limit).
#
# Writers read it through :func:`load_diagnostics_config`, which re-reads the
# file only when its modification time changes, so asking on every save is one
# ``stat`` call.

DIAGNOSTICS_LEVELS = ("standard", "full")
_DIAGNOSTICS_ENV = "SLM_DIAGNOSTICS_"
_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


@dataclass(frozen=True)
class DiagnosticsConfig:
    """What bookkeeping this store keeps, resolved from level + overrides.

    A ``0`` in a count means "no limit" (``log_cap_mb``) or "never"
    (``tool_events_slim_days``). Derived-artifact history (``compiler/versions``:
    5 per key, 3 for scenes) is rollback depth, not bookkeeping, so it has no item here.
    """

    level: str = "standard"
    #: ``fact``: lineage only for facts (recall reads it). ``all``: every kind.
    lineage_scope: str = "fact"
    #: Days after which a tool event's long text is emptied; 0 = never.
    tool_events_slim_days: int = 30
    #: Days after which a repair's undo rows are deleted (they stay in memory.db until
    #: then; the backup taken before the repair is the way back afterwards); 0 = never.
    undo_expiry_days: int = 14
    #: ``security``: erasure, delete, permission change, export. ``all``: everything.
    audit_scope: str = "security"
    log_level: str = "WARNING"
    #: ``on_change``: the periodic health line only when it differs. ``always``.
    log_health_line: str = "on_change"
    #: Total size cap over the logs folder in MB; 0 = rotation only.
    log_cap_mb: int = 50

    def as_dict(self) -> dict:
        return asdict(self)


_DIAGNOSTICS_PRESETS: dict[str, DiagnosticsConfig] = {
    "standard": DiagnosticsConfig(),
    "full": DiagnosticsConfig(
        level="full", lineage_scope="all", tool_events_slim_days=0,
        undo_expiry_days=90,
        audit_scope="all", log_level="INFO", log_health_line="always", log_cap_mb=0,
    ),
}


def _choice(*allowed: str):
    def check(value: object) -> str | None:
        text = value.strip() if isinstance(value, str) else ""
        text = text.upper() if allowed == _LOG_LEVELS else text.lower()
        return text if text in allowed else None
    return check


def _whole_number(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        number = int(value)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


#: item name -> how a value for it is validated (a ``None`` result = unusable).
_DIAGNOSTICS_ITEMS = {
    "lineage_scope": _choice("fact", "all"),
    "tool_events_slim_days": _whole_number,
    "undo_expiry_days": _whole_number,
    "audit_scope": _choice("security", "all"),
    "log_level": _choice(*_LOG_LEVELS),
    "log_health_line": _choice("on_change", "always"),
    "log_cap_mb": _whole_number,
}


def resolve_diagnostics(section: object, environ: Mapping[str, str] | None = None,
                        ) -> DiagnosticsConfig:
    """Level and overrides from the environment, then ``section``, then the level."""
    env = os.environ if environ is None else environ
    fields = section if isinstance(section, dict) else {}
    level = "standard"
    for raw in (env.get(_DIAGNOSTICS_ENV + "LEVEL"), fields.get("level")):
        picked = _choice(*DIAGNOSTICS_LEVELS)(raw)
        if picked is not None:
            level = picked
            break
    resolved = _DIAGNOSTICS_PRESETS[level].as_dict()
    for item, check in _DIAGNOSTICS_ITEMS.items():
        for raw in (env.get(_DIAGNOSTICS_ENV + item.upper()), fields.get(item)):
            if raw is None:
                continue
            value = check(raw)
            if value is not None:
                resolved[item] = value
                break
    return DiagnosticsConfig(**resolved)


_SECTION_CACHE: dict[tuple[str, str], tuple[int, int, dict]] = {}


def _json_section(path: Path, name: str) -> dict:
    """The ``name`` object of the JSON file ``path``, re-read only when the file changed."""
    key = (str(path), name)
    try:
        stat = path.stat()
    except OSError:
        _SECTION_CACHE.pop(key, None)
        return {}
    stamp = (stat.st_mtime_ns, stat.st_size)
    cached = _SECTION_CACHE.get(key)
    if cached is not None and cached[:2] == stamp:
        return cached[2]
    section: dict = {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        found = data.get(name) if isinstance(data, dict) else None
        section = dict(found) if isinstance(found, dict) else {}
    except (OSError, ValueError):
        section = {}
    _SECTION_CACHE[key] = (*stamp, section)
    return section


def _diagnostics_section(path: Path) -> dict:
    """The ``diagnostics`` object of ``path``, re-read only when the file changed."""
    return _json_section(path, "diagnostics")


def config_flag(section: str, key: str, default: object = None, base_dir: Path | str | None = None) -> object:
    """One value of ``config.json``'s ``section`` (for example ``reranker.inline_respawn``).

    Cheap enough for a request path (the file is re-read only when it changes). Never raises:
    an unreadable file means ``default``. Environment overrides are the caller's business.
    """
    try:
        root = Path(base_dir) if base_dir is not None else _runtime_base_dir()
        return _json_section(root / "config.json", section).get(key, default)
    except Exception:  # noqa: BLE001 - a flag read must never break a request
        return default


def load_diagnostics_config(base_dir: Path | str | None = None) -> DiagnosticsConfig:
    """This store's diagnostics settings. Never raises: unreadable means ``standard``."""
    try:
        root = Path(base_dir) if base_dir is not None else _runtime_base_dir()
        return resolve_diagnostics(_diagnostics_section(root / "config.json"))
    except Exception as exc:  # noqa: BLE001 - bookkeeping must never stop a save
        logger.warning("diagnostics config unreadable (%s); using standard", exc)
        return _DIAGNOSTICS_PRESETS["standard"]


def diagnostics_for_db(db: object) -> DiagnosticsConfig:
    """The settings of the store ``db`` belongs to (its folder's config.json).

    A database handle that does not say where it lives (a bare ``sqlite3``
    connection) is read against the process's own data root.
    """
    path = getattr(db, "db_path", None)
    try:
        return load_diagnostics_config(Path(path).parent if path else None)
    except TypeError:
        return load_diagnostics_config()


# ---------------------------------------------------------------------------
# Background worker (4.2.37): the one low-priority process for work that is not a live request
# ---------------------------------------------------------------------------
#
# Where it is set, highest first: ``SLM_BACKGROUND_PROCESS=0|1`` in the environment, then the
# ``background`` section of config.json, then the default: ON where the machine has 8 GB of RAM or
# more and is not Windows, otherwise OFF (jobs then run on a thread inside the daemon, exactly as in
# 4.2.36). Anything unreadable falls back to the next source; a typo never switches the process on.

_BACKGROUND_ENV = "SLM_BACKGROUND_PROCESS"
_BACKGROUND_MIN_RAM_GB = 8.0
BACKGROUND_DEFAULT_MAX_RSS_MB = 1200
_BACKGROUND_MIN_RSS_MB = 256
_TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
_FALSE_WORDS = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True)
class BackgroundConfig:
    """Whether the background process runs, how much memory it may hold, and which job families are on.

    ``jobs`` holds only what was set explicitly (``background.jobs.<family>`` in config.json); a family
    that is not named there follows its own default (``JobFamily.default_on``).
    """

    process: bool = False
    max_rss_mb: int = BACKGROUND_DEFAULT_MAX_RSS_MB
    jobs: Mapping[str, bool] = field(default_factory=dict)

    def job_enabled(self, name: str) -> bool:
        if name in self.jobs:
            return bool(self.jobs[name])
        try:
            from superlocalmemory.core.bgworker import registry

            registry.load_builtin()
            return registry.get(name).default_on
        except Exception:  # noqa: BLE001 - an unknown family is off
            return False


def _word_flag(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower() if value is not None else ""
    if text in _TRUE_WORDS:
        return True
    return False if text in _FALSE_WORDS else None


def _background_process_default() -> bool:
    import sys

    if sys.platform == "win32":
        return False
    try:
        import psutil

        return psutil.virtual_memory().total / 1024 ** 3 >= _BACKGROUND_MIN_RAM_GB
    except Exception:  # noqa: BLE001 - RAM unknown: keep the 4.2.36 behaviour
        return False


def resolve_background(section: object, environ: Mapping[str, str] | None = None) -> BackgroundConfig:
    """The environment, then ``section`` (the ``background`` object of config.json), then the default."""
    env = os.environ if environ is None else environ
    fields = section if isinstance(section, dict) else {}
    process = _word_flag(env.get(_BACKGROUND_ENV))
    if process is None:
        process = _word_flag(fields.get("process"))
    if process is None:
        process = _background_process_default()
    limit = _whole_number(fields.get("max_rss_mb"))
    if limit is None or limit < _BACKGROUND_MIN_RSS_MB:  # a budget below this would drain the worker constantly
        limit = BACKGROUND_DEFAULT_MAX_RSS_MB
    jobs = fields.get("jobs")
    explicit = {str(name): flag for name, raw in (jobs.items() if isinstance(jobs, dict) else ())
                if (flag := _word_flag(raw)) is not None}
    return BackgroundConfig(process=bool(process), max_rss_mb=limit, jobs=explicit)


def load_background_config(base_dir: Path | str | None = None) -> BackgroundConfig:
    """This store's background-worker settings. Never raises: unreadable means the defaults."""
    try:
        root = Path(base_dir) if base_dir is not None else _runtime_base_dir()
        return resolve_background(_json_section(root / "config.json", "background"))
    except Exception as exc:  # noqa: BLE001 - settings must never stop the daemon from starting
        logger.warning("background config unreadable (%s); using the defaults", exc)
        return resolve_background({})


# ---------------------------------------------------------------------------
# Health Config (v3.6.9 BUG-A)
# ---------------------------------------------------------------------------

@dataclass
class HealthConfig:
    """Health-monitor tuning knobs.

    All values have safe defaults so an empty ``"health": {}`` JSON section
    silently inherits them. The ``global_rss_budget_mb`` default is computed
    at runtime (40% of physical RAM, floor 2500 MB) so low-RAM boxes keep the
    old behaviour while large machines are never accidentally throttled.
    """
    global_rss_budget_mb: int = 0          # 0 = compute at runtime (40% RAM, floor 2500)
    heartbeat_timeout_sec: int = 60
    health_check_interval_sec: int = 15
    enable_structured_logging: bool = True


# ---------------------------------------------------------------------------
# Graph Pruning Config (Workstream G — #84)
# ---------------------------------------------------------------------------

@dataclass
class GraphPruningConfig:
    """Graph thinning parameters.  Exposed via dashboard + CLI.

    Defaults reproduce the previous hard-coded behaviour so existing
    deployments see zero behavioural change after upgrade.
    """

    #: Maximum in- or out-degree per node.  Maps to the legacy module-level
    #: ``_MAX_DEGREE_PER_NODE = 100`` in graph_pruner.py.
    max_degree_per_node: int = 100
    #: Discard edges with weight strictly below this floor.
    #: 0.0 = no floor (current behaviour, always-safe default).
    min_edge_weight: float = 0.0
    #: Master kill-switch for all graph pruning.  ``False`` skips the entire
    #: prune step (useful for debugging graph bloat).
    enabled: bool = True


# ---------------------------------------------------------------------------
# Master Config
# ---------------------------------------------------------------------------

@dataclass
class SLMConfig:
    """Master configuration for SuperLocalMemory V3.

    Create via SLMConfig.for_mode(Mode.A) for mode-specific defaults.
    """

    mode: Mode = Mode.A
    base_dir: Path = field(default_factory=_runtime_base_dir)
    db_path: Path | None = None    # Computed from base_dir if None
    active_profile: str = "default"

    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    channel_weights: ChannelWeights = field(default_factory=ChannelWeights)
    scope_weights: ScopeWeights = field(default_factory=ScopeWeights)
    scope: ScopeConfig = field(default_factory=ScopeConfig)
    encoding: EncodingConfig = field(default_factory=EncodingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    math: MathConfig = field(default_factory=MathConfig)
    temporal_validator: TemporalValidatorConfig = field(
        default_factory=TemporalValidatorConfig,
    )
    auto_invoke: AutoInvokeConfig = field(default_factory=AutoInvokeConfig)
    consolidation: ConsolidationConfig = field(
        default_factory=ConsolidationConfig,
    )
    forgetting: ForgettingConfig = field(default_factory=ForgettingConfig)
    hopfield: HopfieldConfig = field(default_factory=HopfieldConfig)
    reaper: ReaperConfig = field(default_factory=ReaperConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    sagq: SAGQConfig = field(default_factory=SAGQConfig)
    ccq: CCQConfig = field(default_factory=CCQConfig)
    parameterization: ParameterizationConfig = field(
        default_factory=ParameterizationConfig,
    )
    injection: InjectionConfig = field(default_factory=InjectionConfig)
    store: StoreConfig = field(default_factory=StoreConfig)
    # v3.5.0: scaling backends — "sqlite" / "cozo" / "auto" / "lancedb" / "sqlite-vec" / "auto".
    graph_backend: str = "auto"       # "auto" = cozo if pycozo installed, else sqlite
    vector_backend: str = "auto"      # "auto" = lancedb if installed, else sqlite-vec
    # Scale Engine is installed separately from activation.  Existing roots
    # stay on SQLite until a staged parity check promotes these projections.
    scale_engine_state: str = "local_core"  # local_core | prepared | verified | promoted
    # v3.8.5: auto-promote Cozo+LanceDB when a DB grows past the scale at which
    # they actually help.  Auto-promotion is background, uses the same staged
    # parity gate as the manual path, and falls back to SQLite on any failure.
    #
    # 100,000 (was 1,000,000, set by Varun 2026-08-22). The old value gated every
    # store anyone actually has -- the author's is 140,000 edges -- so the
    # projection was built for nobody and, being unexercised, was wrong: it
    # carried 1,257 memories the store may not return and its graph search
    # disagreed with SQLite on every query.  A threshold no real store crosses is
    # not a safety margin, it is a feature nobody tests.
    #
    # What promotion now changes is narrow and measured.  The graph WALK does not
    # move: SQLite loads 130k edges in 141 ms against CozoDB's 252 ms, so the
    # adjacency read stays where it is fastest (retrieval/graph_adjacency.py
    # holds the seam for the day that flips).  What promotion switches on is the
    # LanceDB vector index, which is within noise of sqlite-vec at this size
    # (18.3 ms against 18.7 ms over 5,324 vectors) and is the one built to keep
    # going as the vector count grows.  So crossing this line is close to
    # latency-neutral today and buys the projection real exercise.
    scale_auto_promote_enabled: bool = True
    scale_auto_promote_min_edges: int = 100_000
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    health: HealthConfig = field(default_factory=HealthConfig)
    # v3.8.4-G: Graph thinning parameters (#84)
    graph_pruning: GraphPruningConfig = field(default_factory=GraphPruningConfig)
    # 4.1.19: memory kinds. Stored in memory_kinds.json (one file for every
    # mode, like the answer check), see core/memory_kind_config.py.
    memory_kinds: MemoryKindConfig = field(default_factory=MemoryKindConfig)

    # v3.4.3: Daemon configuration
    daemon_idle_timeout: int = 0       # 0 = 24/7 (no auto-kill). >0 = seconds before auto-kill.
    daemon_port: int = 8765            # Primary daemon port
    daemon_legacy_port: int = 8767     # Backward-compat redirect port
    daemon_enable_legacy_port: bool = True  # Set False to disable 8767 redirect

    # v4: auto-close orphaned application sessions during maintenance.
    # A session is stale when it has had no new atomic_facts for this many
    # hours. close_session is only invoked by the MCP tool otherwise, so
    # without this pass temporal summaries never form for abandoned sessions.
    session_idle_close_hours: float = 24.0
    session_idle_close_max_per_pass: int = 50

    # v3.4.3: Entity compilation
    entity_compilation_enabled: bool = True
    entity_compilation_retrieval_boost: float = 1.0  # 1.0 = disabled. >1.0 = boost score.

    # v3.4.3: Mesh
    mesh_enabled: bool = True
    # 4.2.8: mesh activity older than this many days is deleted from mesh.db
    # (config.json ``mesh.retention_days``); configuration rows never expire.
    mesh_retention_days: int = 7

    # Deployment policy overlay. Personal installs remain unchanged; the
    # daemon upgrades this to True before engine initialization when the
    # enterprise deployment preset requests PII redaction.
    pii_redaction: bool = False

    # GDPR / compliance: data-retention window in days.
    # Default 90 days (owner decision: "configurable through the UI, and
    # 90 days by default").  Units: days.  Value of 0 means no automatic
    # expiry.  Consumed by the backup/erasure obligation tracker and any
    # future retention scheduler.  Configurable via config.json (key
    # "retention_window_days") or the UI settings panel.
    # NOTE: this field is intentionally separate from
    # DeploymentConfig.retention_enabled — the enabled flag gates the
    # scheduler, while this window controls the duration.
    retention_window_days: int = 90

    def __post_init__(self) -> None:
        if self.db_path is None:
            self.db_path = self.base_dir / DEFAULT_DB_NAME

    @classmethod
    def load(cls, config_path: Path | None = None) -> SLMConfig:
        """Load config from JSON file. Returns default Mode A if file doesn't exist."""
        # V3.7: process namespace selection is authoritative. A persisted
        # base_dir may bootstrap a legacy custom root only when no environment
        # alias selected the process namespace.
        try:
            from superlocalmemory.infra.data_root import (
                canonical_data_root,
                environment_data_root,
            )
            _environment_base = environment_data_root()
            _runtime_base = canonical_data_root()
        except Exception:
            _environment_base = None
            _runtime_base = DEFAULT_BASE_DIR
        path = config_path or (_runtime_base / "config.json")
        if not path.exists():
            return cls.for_mode(Mode.A, base_dir=_runtime_base)

        # DASH-V4 (3.7.9): the ``current_mode`` file is the single source of
        # truth for the ACTIVE mode. If config.json drifted from it (a writer
        # bypassed switch_mode and reset the active config), load the
        # authoritative per-mode file so daemon/CLI/dashboard all run the user's
        # chosen mode — with its settings — instead of a stale one. Scoped to
        # config.json so explicit per-mode loads (switch_mode) are untouched.
        # Fail-open: any error falls through to the normal load below.
        if path.name == "config.json":
            try:
                import json as _json
                _disk_mode = str(
                    _json.loads(path.read_text(encoding="utf-8")).get("mode", "")
                ).lower()
                _active_mode = cls.read_current_mode(path.parent)
                if _disk_mode and _active_mode and _disk_mode != _active_mode:
                    _mode_path = cls._mode_config_path(
                        path.parent, Mode(_active_mode)
                    )
                    if _mode_path.exists():
                        logger.warning(
                            "config.json mode=%s disagrees with current_mode=%s;"
                            " loading authoritative %s",
                            _disk_mode, _active_mode, _mode_path.name,
                        )
                        return cls.load(_mode_path)
            except Exception:
                pass  # fail-open — fall through to the normal load below

        import json
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            # An already-corrupt/truncated config.json must NOT brick every `slm`
            # call — degrade to the Mode-A default and warn rather than raise.
            logger.warning(
                "config.json unreadable/corrupt (%s) — using Mode A default", exc
            )
            return cls.for_mode(Mode.A, base_dir=_runtime_base)
        mode = Mode(data.get("mode", "a"))
        llm_data = data.get("llm", {})
        emb_data = data.get("embedding", {})
        # V3.5.9: read base_dir before constructing config so for_mode() builds
        # db_path from the user's directory, not DEFAULT_BASE_DIR.
        if _environment_base is not None:
            raw_base_dir = _environment_base
        else:
            try:
                raw_base_dir = canonical_data_root(
                    configured_base_dir=data.get("base_dir", _runtime_base),
                )
            except Exception:
                raw_base_dir = _runtime_base
        config = cls._mode_template(
            mode,
            llm_provider=llm_data.get("provider", ""),
            llm_model=llm_data.get("model", ""),
            llm_api_key=llm_data.get("api_key", ""),
            llm_api_base=llm_data.get("base_url", ""),
            embedding_provider=emb_data.get("provider", ""),
            embedding_endpoint=emb_data.get("api_endpoint", ""),
            embedding_key=emb_data.get("api_key", ""),
            embedding_deployment=emb_data.get("deployment_name", ""),
            embedding_model_name=emb_data.get("model_name", ""),
            embedding_dimension=int(emb_data.get("dimension", 0) or 0),
            embedding_ollama_model=emb_data.get("ollama_model", ""),
            embedding_ollama_base_url=emb_data.get("ollama_base_url", ""),
            base_dir=raw_base_dir,
        )
        config.llm = replace(config.llm, reasoning_effort=_stored_reasoning_effort(llm_data))
        config.active_profile = data.get("active_profile", "default")
        config.graph_backend = data.get("graph_backend", "auto")
        config.vector_backend = data.get("vector_backend", "auto")
        state = data.get("scale_engine_state", "local_core")
        config.scale_engine_state = (
            state if state in {"local_core", "prepared", "verified", "promoted"}
            else "local_core"
        )
        config.scale_auto_promote_enabled = bool(
            data.get("scale_auto_promote_enabled", True)
        )
        try:
            config.scale_auto_promote_min_edges = int(
                data.get("scale_auto_promote_min_edges", 100_000)
            )
        except (TypeError, ValueError):
            config.scale_auto_promote_min_edges = 100_000

        # V3.3 config fields (additive — defaults work if missing from JSON)
        config.hopfield = load_hopfield_config(data.get("hopfield"))
        _load_coverage_settings(config.encoding, data.get("encoding"))
        _load_llm_cost_settings(config, data)
        fg = data.get("forgetting", {})
        if fg:
            config.forgetting = ForgettingConfig(**{
                k: v for k, v in fg.items()
                if k in ForgettingConfig.__dataclass_fields__
            })

        # quantization: nested PolarQuantConfig + QJLConfig are reconstructed
        # from their serialized dicts; scalar fields are passed through directly.
        # Unknown subkeys are filtered out for forward-compat safety.
        qt_raw = data.get("quantization", {})
        if qt_raw:
            try:
                polar_raw = qt_raw.get("polar", {})
                qjl_raw = qt_raw.get("qjl", {})
                polar = PolarQuantConfig(**{
                    k: v for k, v in polar_raw.items()
                    if k in PolarQuantConfig.__dataclass_fields__
                })
                qjl = QJLConfig(**{
                    k: v for k, v in qjl_raw.items()
                    if k in QJLConfig.__dataclass_fields__
                })
                qt_scalars = {
                    k: v for k, v in qt_raw.items()
                    if k in QuantizationConfig.__dataclass_fields__
                    and k not in ("polar", "qjl")
                }
                config.quantization = QuantizationConfig(polar=polar, qjl=qjl, **qt_scalars)
            except (TypeError, ValueError) as exc:
                logger.warning(
                    "Ignoring invalid quantization config (%s) — using defaults", exc
                )

        # sagq: valid_bit_widths is serialized as a list by dataclasses.asdict()
        # and must be coerced back to a tuple to satisfy the field annotation and
        # preserve identity through a round-trip.
        sq_raw = data.get("sagq", {})
        if sq_raw:
            try:
                sq_kwargs = {
                    k: v for k, v in sq_raw.items()
                    if k in SAGQConfig.__dataclass_fields__
                }
                if "valid_bit_widths" in sq_kwargs:
                    sq_kwargs["valid_bit_widths"] = tuple(sq_kwargs["valid_bit_widths"])
                config.sagq = SAGQConfig(**sq_kwargs)
            except (TypeError, ValueError) as exc:
                logger.warning(
                    "Ignoring invalid sagq config (%s) — using defaults", exc
                )

        # auto_invoke: dict fields (weights, act_r_weights, mode_a_weights) are
        # preserved as-is by asdict(); no special reconstruction required.
        ai_raw = data.get("auto_invoke", {})
        if ai_raw:
            try:
                config.auto_invoke = AutoInvokeConfig(**{
                    k: v for k, v in ai_raw.items()
                    if k in AutoInvokeConfig.__dataclass_fields__
                })
            except (TypeError, ValueError) as exc:
                logger.warning(
                    "Ignoring invalid auto_invoke config (%s) — using defaults", exc
                )

        rt = data.get("retrieval", {})
        if rt:
            # V3.3.2 migration: add ONNX cross-encoder backend field.
            # Pre-3.3.2 configs lacked cross_encoder_backend. Add it,
            # but NEVER override an explicit use_cross_encoder setting.
            # The user's explicit choice always wins.
            if "cross_encoder_backend" not in rt:
                rt.setdefault("cross_encoder_model", "cross-encoder/ms-marco-MiniLM-L-12-v2")
                rt["cross_encoder_backend"] = ""  # V3.3.18: PyTorch (ONNX CoreML leaks on ARM64)
                # Only auto-enable if user didn't explicitly set the field
                rt.setdefault("use_cross_encoder", True)
            config.retrieval = RetrievalConfig(**{
                k: v for k, v in rt.items()
                if k in RetrievalConfig.__dataclass_fields__
            })
        # 4.1.18: the answer check's settings have one home, whichever config
        # file this is (config.json or a mode_<x>.json) — see
        # core/answer_check_state.py. Nothing stored yet = this file's values.
        config.retrieval = _answer_check_state.overlay_safely(config.retrieval, path.parent)
        config.memory_kinds = _memory_kind_config.load_memory_kind_config(
            path.parent, data.get("memory_kinds"))

        # 4.1.0 (#124): restore the two sections save() now writes. This runs
        # AFTER for_mode() has applied its presets, so a value someone chose
        # beats the mode default -- the same ordering retrieval already relies
        # on. A malformed section falls back to the dataclass defaults rather
        # than raising, matching quantization and sagq above: a corrupt config
        # file must not make `slm` unrunnable.
        mth = data.get("math")
        if isinstance(mth, dict) and mth:
            try:
                fields = {
                    k: v for k, v in mth.items()
                    if k in MathConfig.__dataclass_fields__
                }
                # JSON has no tuple. Written as a list, it must come back a
                # tuple or every reader that unpacks a pair gets a list and the
                # difference surfaces somewhere far from here.
                rng = fields.get("langevin_weight_range")
                if isinstance(rng, list):
                    fields["langevin_weight_range"] = tuple(rng)
                fields = _config_upgrades.sheaf_reviewed(mth, fields, path.parent)
                config.math = MathConfig(**fields)
            except (TypeError, ValueError) as exc:
                logger.warning(
                    "Ignoring invalid math config (%s) — using defaults", exc
                )

        cw = data.get("channel_weights")
        if isinstance(cw, dict) and cw:
            try:
                config.channel_weights = ChannelWeights(**{
                    k: v for k, v in cw.items()
                    if k in ChannelWeights.__dataclass_fields__
                })
            except (TypeError, ValueError) as exc:
                logger.warning(
                    "Ignoring invalid channel_weights config (%s) — using defaults",
                    exc,
                )

        # V3.4.3 config fields (additive — missing keys get dataclass defaults)
        config.daemon_idle_timeout = data.get("daemon_idle_timeout", 0)
        config.daemon_port = data.get("daemon_port", 8765)
        config.session_idle_close_hours = float(
            data.get("session_idle_close_hours", 24.0) or 24.0
        )
        config.session_idle_close_max_per_pass = int(
            data.get("session_idle_close_max_per_pass", 50) or 50
        )
        config.daemon_legacy_port = data.get("daemon_legacy_port", 8767)
        config.daemon_enable_legacy_port = data.get("daemon_enable_legacy_port", True)
        config.entity_compilation_enabled = data.get("entity_compilation_enabled", True)
        config.entity_compilation_retrieval_boost = data.get(
            "entity_compilation_retrieval_boost", 1.0,
        )
        config.mesh_enabled = data.get("mesh_enabled", True)
        config.mesh_retention_days = _mesh_retention_days(data.get("mesh"))

        # v4.0.6: GDPR retention window (additive — defaults to 90 if absent)
        try:
            config.retention_window_days = int(data.get("retention_window_days", 90))
        except (TypeError, ValueError):
            config.retention_window_days = 90

        # V3.4.10: Evolution config
        evo = data.get("evolution", {})
        if evo:
            config.evolution = EvolutionConfig(**{
                k: v for k, v in evo.items()
                if k in EvolutionConfig.__dataclass_fields__
            })

        # V3.6.9: Health monitor config (BUG-A — previously silently ignored)
        hlth = data.get("health", {})
        if hlth:
            config.health = HealthConfig(**{
                k: v for k, v in hlth.items()
                if k in HealthConfig.__dataclass_fields__
            })

        # v3.8.4-G: Graph pruning config (#84) — additive, no migration needed.
        # Old configs without this section silently fall back to GraphPruningConfig()
        # defaults, which reproduce the existing _MAX_DEGREE_PER_NODE=100 behaviour.
        gp_raw = data.get("graph_pruning", {})
        if gp_raw:
            try:
                gp_kwargs = {
                    k: v for k, v in gp_raw.items()
                    if k in GraphPruningConfig.__dataclass_fields__
                }
                gp = GraphPruningConfig(**gp_kwargs)
                # Validate and clamp out-of-range values
                max_deg = gp.max_degree_per_node if gp.max_degree_per_node >= 1 else 100
                min_w = max(0.0, min(1.0, gp.min_edge_weight))
                config.graph_pruning = GraphPruningConfig(
                    max_degree_per_node=max_deg,
                    min_edge_weight=min_w,
                    enabled=gp.enabled,
                )
            except (ValueError, TypeError) as exc:
                logger.warning(
                    "graph_pruning config invalid (%s) — using defaults", exc
                )
                config.graph_pruning = GraphPruningConfig()

        # V3.4.65: Injection config (additive — defaults if missing from JSON)
        inj = data.get("injection", {}) or {}
        config.injection = InjectionConfig(
            enabled=bool(inj.get("enabled", True)),
            total_budget_tokens_a=int(inj.get("total_budget_tokens_a", 2000)),
            total_budget_tokens_b=int(inj.get("total_budget_tokens_b", 4000)),
            total_budget_tokens_c=int(inj.get("total_budget_tokens_c", 8000)),
            per_memory_max_tokens=int(inj.get("per_memory_max_tokens", 600)),
            core_block_enabled=bool(inj.get("core_block_enabled", True)),
            core_block_max_facts=int(inj.get("core_block_max_facts", 5)),
            core_block_max_tokens=int(inj.get("core_block_max_tokens", 1000)),
            core_block_importance_min=float(inj.get("core_block_importance_min", 0.8)),
            core_block_min_access_count=int(inj.get("core_block_min_access_count", 2)),
            edge_ordering=bool(inj.get("edge_ordering", True)),
            trust_first_party=bool(inj.get("trust_first_party", False)),
            prestage_max_response_bytes=int(inj.get("prestage_max_response_bytes", 64 * 1024)),
        )

        # Multi-scope memory: scope weights
        sw = data.get("scope_weights", {})
        if sw:
            # v3.6.15: a malformed value (e.g. negative weight) must NOT brick
            # every `slm` command via an uncaught ValueError out of load().
            # Fall back to defaults and warn — the config is recoverable.
            try:
                config.scope_weights = ScopeWeights(**{
                    k: v for k, v in sw.items()
                    if k in ScopeWeights.__dataclass_fields__
                })
            except (ValueError, TypeError) as exc:
                logger.warning(
                    "Ignoring invalid scope_weights in config (%s) — using defaults", exc
                )

        # Multi-scope memory: behaviour defaults (default scope + recall visibility)
        sc = data.get("scope", {})
        if sc:
            # Same guard: a typo'd default_scope must not crash the whole CLI.
            try:
                config.scope = ScopeConfig(**{
                    k: v for k, v in sc.items()
                    if k in ScopeConfig.__dataclass_fields__
                })
            except (ValueError, TypeError) as exc:
                logger.warning(
                    "Ignoring invalid scope config (%s) — using shared-off defaults", exc
                )

        # Preserve the raw loaded dict so save() can return every key that was
        # present in the file, including unknown forward-compat keys and nested
        # sections whose subkeys this version does not model.  The attribute is
        # intentionally private (leading underscore) and is not a declared field,
        # so dataclasses.asdict() and dataclasses.replace() ignore it — callers
        # that clone a config via replace() will lose unknown-key preservation,
        # which is acceptable: the primary contract is load→save round-trip.
        #
        # 4.2.14: _record_sync() also keeps, per file, what this object would
        # write for its modelled sections, so save() can tell a field this
        # object changed from one another writer changed (_three_way).
        config._record_sync(Path(path), data, from_load=True)
        _answer_check_state.remember_baseline(config)
        return config

    def save(
        self,
        config_path: Path | None = None,
        *,
        mode_change: bool = False,
    ) -> None:
        """Save config to JSON file.

        v3.4.34: mode protection. If the existing config.json has a mode
        that differs from ``self.mode`` and the caller did NOT pass
        ``mode_change=True``, the EXISTING mode is preserved.  This
        prevents accidental mode resets when code creates a fresh
        ``SLMConfig()`` (defaults to Mode A) and calls ``save()`` to
        persist an unrelated field change.

        Callers that intentionally switch mode (``slm mode b``, the MCP
        ``set_mode`` tool, the dashboard PUT ``/api/v3/mode``) MUST pass
        ``mode_change=True``.

        4.2.14: reading the file, merging and replacing it run under the lock
        ``slm config set`` takes (infra/config_lock.py); a CLI change committed
        between this method's read and its replace used to be undone. Only
        that runs under the lock. Everything that may write another file runs
        first: ``retrieval_to_save()`` can create answer_check.json and strip
        old copies out of config.json and mode_*.json through
        ``update_config``, which takes the config lock itself.
        """
        path = config_path or (self.base_dir / "config.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            **self._core_sections_to_save(path, mode_change=mode_change),
            **self._extra_sections_to_save(),
        }
        with config_file_lock(path):
            existing = _read_existing_config(path)
            merged = self._merge_with_disk(data, existing, path, mode_change=mode_change)
            _write_config_atomically(path, merged)
        # The file now holds ``merged``: later saves to it settle against that.
        self._record_sync(path, merged, from_load=False)

    def _record_sync(self, path: Path, written: dict, *, from_load: bool) -> None:
        """Remember ``path`` as holding ``written`` while this object holds
        what it holds now. New mappings each time, never mutated in place:
        copy.copy() clones share them."""
        key = str(Path(path).resolve())
        point = _SyncPoint(raw=deepcopy(written), baseline=self._modelled_snapshot(),
                           from_load=from_load)
        self._synced = {**getattr(self, "_synced", {}), key: point}  # type: ignore[attr-defined]
        self._loaded_from = key  # type: ignore[attr-defined]
        self._raw_preserved = deepcopy(written)  # type: ignore[attr-defined]

    def _modelled_snapshot(self) -> dict:
        """What save() writes for the modelled sections, from the same pure
        builders. Leaves out ``mode`` (settled by the mode protection) and
        ``retrieval``: building that may write answer_check.json and config
        files, so it keeps its object-wins behaviour."""
        core = {k: v for k, v in self._core_sections_pure().items() if k != "mode"}
        return deepcopy({
            **core,
            **self._extra_sections_to_save(),
            **{name: asdict(obj) for name, obj in self._typed_section_objects()},
        })

    def _core_sections_to_save(self, path: Path, *, mode_change: bool) -> dict:
        """mode (settled against the disk later), profile, backends, llm,
        embedding, retrieval. Runs outside the config lock (see save())."""
        return {
            **self._core_sections_pure(),
            # Persist the complete retrieval contract.  Saving only the
            # cross-encoder subset silently reset channel limits, evidence
            # floors, and agentic settings on the next mode/provider change.
            # The answer check's settings are the exception once they have
            # their own file (core/answer_check_state.retrieval_to_save).
            # This call may write answer_check.json and config files: it must
            # never run while save() holds the config lock.
            "retrieval": _answer_check_state.retrieval_to_save(
                self, path.parent, mode_change=mode_change),
        }

    def _core_sections_pure(self) -> dict:
        """The core sections save() writes before ``retrieval``, in file order.
        No side effects."""
        return {
            "mode": self.mode.value,
            "active_profile": self.active_profile,
            "graph_backend": self.graph_backend,
            "vector_backend": self.vector_backend,
            "scale_engine_state": self.scale_engine_state,
            "scale_auto_promote_enabled": self.scale_auto_promote_enabled,
            "scale_auto_promote_min_edges": self.scale_auto_promote_min_edges,
            "base_dir": str(self.base_dir),  # V3.5.9: persist so load() can restore custom paths
            "llm": {
                "provider": self.llm.provider,
                "model": self.llm.model,
                "api_key": self.llm.api_key,
                "base_url": self.llm.api_base,
                # Written only when set, so an unchanged config.json stays byte-identical.
                **({"reasoning_effort": self.llm.reasoning_effort}
                   if self.llm.reasoning_effort else {}),
            },
            "embedding": {
                "model_name": self.embedding.model_name,
                "dimension": self.embedding.dimension,
                "provider": self.embedding.provider,
                "api_endpoint": self.embedding.api_endpoint,
                "api_key": self.embedding.api_key,
                "deployment_name": self.embedding.deployment_name,
                "ollama_model": self.embedding.ollama_model,
                "ollama_base_url": self.embedding.ollama_base_url,
            },
        }

    def _extra_sections_to_save(self) -> dict:
        """Evolution, injection, scope, pruning and scalar settings, written
        explicitly so a load-then-save is lossless for them."""
        data: dict = {}
        # V3.4.11: Persist evolution config (C-CONFIGSAVE fix)
        data["evolution"] = {
            "enabled": self.evolution.enabled,
            "backend": self.evolution.backend,
            "max_evolutions_per_cycle": self.evolution.max_evolutions_per_cycle,
            "mutation_model": self.evolution.mutation_model,
            "verify_model": self.evolution.verify_model,
            "confirm_model": self.evolution.confirm_model,
        }

        # V3.4.65: Persist injection config
        data["injection"] = {
            "enabled": self.injection.enabled,
            "total_budget_tokens_a": self.injection.total_budget_tokens_a,
            "total_budget_tokens_b": self.injection.total_budget_tokens_b,
            "total_budget_tokens_c": self.injection.total_budget_tokens_c,
            "per_memory_max_tokens": self.injection.per_memory_max_tokens,
            "core_block_enabled": self.injection.core_block_enabled,
            "core_block_max_facts": self.injection.core_block_max_facts,
            "core_block_max_tokens": self.injection.core_block_max_tokens,
            "core_block_importance_min": self.injection.core_block_importance_min,
            "core_block_min_access_count": self.injection.core_block_min_access_count,
            "edge_ordering": self.injection.edge_ordering,
            "trust_first_party": self.injection.trust_first_party,
            "prestage_max_response_bytes": self.injection.prestage_max_response_bytes,
        }

        # Multi-scope memory: scope weights
        data["scope_weights"] = {
            "personal": self.scope_weights.personal,
            "shared": self.scope_weights.shared,
            "global_": self.scope_weights.global_,
        }

        # Multi-scope memory: behaviour defaults
        data["scope"] = self.scope.as_dict()

        # v3.8.4-G: Persist graph pruning config (#84).
        # Always written — additive key, never overwrites unrelated sections.
        data["graph_pruning"] = {
            "max_degree_per_node": self.graph_pruning.max_degree_per_node,
            "min_edge_weight": self.graph_pruning.min_edge_weight,
            "enabled": self.graph_pruning.enabled,
        }

        # Daemon, entity-compilation, and mesh scalar settings were loaded by
        # load() but omitted from earlier versions of this method. Write them
        # explicitly so a load-then-save is lossless for these fields.
        data["daemon_idle_timeout"] = self.daemon_idle_timeout
        data["daemon_port"] = self.daemon_port
        data["session_idle_close_hours"] = self.session_idle_close_hours
        data["session_idle_close_max_per_pass"] = self.session_idle_close_max_per_pass
        data["daemon_legacy_port"] = self.daemon_legacy_port
        data["daemon_enable_legacy_port"] = self.daemon_enable_legacy_port
        data["entity_compilation_enabled"] = self.entity_compilation_enabled
        data["entity_compilation_retrieval_boost"] = self.entity_compilation_retrieval_boost
        data["mesh_enabled"] = self.mesh_enabled
        data["mesh"] = {**(data.get("mesh") or {}), "retention_days": self.mesh_retention_days}
        # v4.0.6: GDPR retention window — always written so load→save is lossless.
        data["retention_window_days"] = self.retention_window_days
        return data

    def _merge_with_disk(
        self, data: dict, existing: dict, path: Path, *, mode_change: bool,
    ) -> dict:
        """``data`` settled against the file as it is now: the mode
        protection, sections this version only partly models, and keys it does
        not model. Called by save() under the config lock."""
        # v3.4.34: mode protection — preserve user's mode unless explicitly changing
        effective_mode = self.mode.value
        existing_mode = existing.get("mode")
        if existing_mode and existing_mode != effective_mode and not mode_change:
            logger.warning(
                "SLMConfig.save(): mode change blocked (%s → %s). "
                "Pass mode_change=True to override. Preserving '%s'.",
                existing_mode, effective_mode, existing_mode,
            )
            effective_mode = existing_mode
        data = {**data, "mode": effective_mode, **self._typed_sections_with_disk(existing)}

        # 4.2.14: saving to a file this object last loaded from or saved to,
        # each modelled value it did not change since keeps the file's current
        # value; another writer (`slm config set`) may have set it. Values it
        # did change win. A file it never synced with keeps object-wins: the
        # mode switch writing mode_<x>.json must write the loaded values.
        _point = getattr(self, "_synced", {}).get(str(path.resolve()))
        if _point is not None:
            data = _three_way(data, _point.baseline, existing, _point.raw,
                              from_load=_point.from_load)

        # Merge any keys from the last load() that are not covered by the
        # explicit serialization above.  This includes unknown forward-compat
        # top-level keys and nested sections whose subkeys this version does
        # not model (e.g. a "health" dict that carries vendor-extension fields).
        # Explicitly serialized keys always take precedence; preserved keys are
        # only written when the slot is vacant in the output dict.
        #
        # 4.2.14: saving to a file this object last loaded from or saved to,
        # the file as it is NOW wins for those keys: another writer (`slm
        # config set`, the CLI, a hook) may have changed one since, and the
        # daemon's start-up copy used to undo it silently. Saving to a file it
        # never synced with (a mode switch writing mode_<x>.json) keeps the
        # loaded values, exactly as before (the 4.2.9 round-trip fix).
        _raw = getattr(self, "_raw_preserved", None) or {}
        _fill = {**_point.raw, **existing} if _point is not None else _raw
        for _k, _v in _fill.items():
            if _k not in data:
                data[_k] = _v

        # embedding_signature has no typed in-memory model — it is an opaque blob
        # written by external tooling.  Preserve the on-disk value verbatim so a
        # load→save cycle does not erase externally written metadata.
        if "embedding_signature" in existing:
            data["embedding_signature"] = existing["embedding_signature"]
        return data

    def _typed_sections_with_disk(self, existing: dict) -> dict:
        """The typed sections, each over its on-disk (or loaded) subkeys."""
        data: dict = {}
        # Typed in-memory config sections.  Preserve any on-disk subkeys this
        # version does not model (forward-compat or externally-tuned fields such
        # as forgetting.half_life_days), then overlay the current in-memory
        # dataclass values so a programmatic mutation still survives a
        # save/load cycle while unmodeled subkeys are never dropped.
        # dataclasses.asdict() recurses into nested dataclasses
        # (quantization.polar, quantization.qjl).
        #
        # embedding_signature: has no typed in-memory model — it is an opaque blob
        # written by external tooling (see below).
        # ``math`` and ``channel_weights`` join this loop as of 4.1.0. Both are
        # read by engine wiring -- ``math.sheaf_contradiction_threshold`` by the
        # consistency checker, ``channel_weights`` as the retrieval base weights
        # -- and neither was ever written here or restored in ``load()``. Tuning
        # either one, by hand or by switching mode, survived until the next
        # restart and then silently reverted to the dataclass default, with
        # nothing said. Reported as #124.
        for _section, _obj in self._typed_section_objects():
            # Saving to a new path has no on-disk section yet: start from the
            # section this config was loaded with so unknown keys survive.
            _base = existing.get(_section)
            if not isinstance(_base, dict):
                _base = (getattr(self, "_raw_preserved", None) or {}).get(_section)
            _merged = dict(_base) if isinstance(_base, dict) else {}
            _merged.update(asdict(_obj))
            data[_section] = _merged
        return data

    def _typed_section_objects(self) -> tuple[tuple[str, object], ...]:
        """The sections save() writes as asdict() over their on-disk subkeys."""
        return (
            ("hopfield", self.hopfield),
            ("forgetting", self.forgetting),
            ("quantization", self.quantization),
            ("sagq", self.sagq),
            ("auto_invoke", self.auto_invoke),
            ("math", self.math),
            ("channel_weights", self.channel_weights),
        )

    @staticmethod
    def provider_presets() -> dict[str, dict[str, str]]:
        """Provider presets for setup wizard."""
        return {
            "openai": {
                "base_url": "https://api.openai.com/v1",
                "model": _catalog.OPENAI_LLM,
                "embedding_model": _catalog.OPENAI_EMBEDDING,
                "env_key": "OPENAI_API_KEY",
            },
            "anthropic": {
                "base_url": "https://api.anthropic.com",
                "model": _catalog.ANTHROPIC_LLM,
                "embedding_model": "",
                "env_key": "ANTHROPIC_API_KEY",
            },
            "ollama": {
                "base_url": "http://localhost:11434",
                "model": _catalog.DEFAULT_LOCAL_LLM,
                "embedding_model": "nomic-embed-text",
                "env_key": "",
            },
            "openrouter": {
                "base_url": "https://openrouter.ai/api/v1",
                "model": _catalog.DEFAULT_HOSTED_LLM,
                "embedding_model": "",
                "env_key": "OPENROUTER_API_KEY",
            },
        }

    @classmethod
    def default(cls) -> SLMConfig:
        """Create default Mode A configuration."""
        return cls.for_mode(Mode.A)

    @classmethod
    def for_mode(cls, mode: Mode, base_dir: Path | None = None, **overrides) -> SLMConfig:
        """Create config with mode-appropriate defaults.

        4.1.18: the answer check's settings are the person's, not the mode's,
        so the template carries what is stored for them (core/answer_check_
        state.py). A dashboard mode switch builds the new engine from this
        template's ``retrieval``; without this it reset the check to defaults.
        """
        config = cls._mode_template(mode, base_dir, **overrides)
        config.retrieval = _answer_check_state.overlay_safely(config.retrieval, config.base_dir)
        config.memory_kinds = _memory_kind_config.load_memory_kind_config(config.base_dir)
        _answer_check_state.remember_baseline(config)
        return config

    @classmethod
    def _mode_template(
        cls,
        mode: Mode,
        base_dir: Path | None = None,
        *,
        llm_provider: str = "",
        llm_model: str = "",
        llm_api_key: str = "",
        llm_api_base: str = "",
        embedding_provider: str = "",
        embedding_endpoint: str = "",
        embedding_key: str = "",
        embedding_deployment: str = "",
        embedding_model_name: str = "",
        embedding_dimension: int = 0,
        embedding_ollama_model: str = "",
        embedding_ollama_base_url: str = "",
    ) -> SLMConfig:
        """The mode's presets alone — nothing read from disk."""
        # resolve base dir via slm_home() at call time when base_dir is not explicit.
        if base_dir is None:
            try:
                from superlocalmemory.cli._lazy_init import slm_home as _slm_home
                _base = _slm_home()
            except Exception:
                _base = DEFAULT_BASE_DIR
        else:
            _base = base_dir

        if mode == Mode.A:
            # V3.4.24: If user chose "openai" provider, honour their custom
            # endpoint/model/dimension. Otherwise use local defaults.
            _a_provider = embedding_provider or "sentence-transformers"
            if _a_provider == "openai" and embedding_endpoint:
                # #302: a provider gets its own model id or none at all, never
                # another provider's. The bundle's nomic id and 768 are not
                # something an endpoint is known to serve, so blank stays blank
                # and the save doors ask for both (embedding_endpoint_check).
                _a_emb = EmbeddingConfig(
                    model_name=embedding_model_name,
                    dimension=embedding_dimension,
                    provider="openai",
                    api_endpoint=embedding_endpoint,
                    api_key=embedding_key,
                )
            elif _a_provider == "ollama":
                _a_emb = EmbeddingConfig(
                    model_name="nomic-ai/nomic-embed-text-v1.5",
                    dimension=768,
                    provider=_a_provider,
                    ollama_model=embedding_ollama_model or "nomic-embed-text",
                    ollama_base_url=embedding_ollama_base_url or "http://localhost:11434",
                )
            else:
                _a_emb = EmbeddingConfig(
                    model_name="nomic-ai/nomic-embed-text-v1.5",
                    dimension=768,
                    provider=_a_provider,
                )
            return cls(
                mode=mode,
                base_dir=_base,
                embedding=_a_emb,
                llm=LLMConfig(),  # No LLM
                # Mode A's promise is that nothing puts a model on any path, and
                # a subsystem should refuse because the mode says so, not because
                # it happened to be handed llm=None. Three of the four places
                # that build the consolidator pass only a database, so today the
                # guard holds by accident of wiring; this makes it hold by
                # configuration, which is the thing a reader can check.
                ccq=CCQConfig(use_llm_gist=False),
                temporal_validator=TemporalValidatorConfig(mode="a"),
                retrieval=RetrievalConfig(
                    # V3.3.2: ONNX cross-encoder enabled for all modes (~200MB)
                    use_cross_encoder=True,
                    # V3.3.19: Enable 1 round of rule-based query decomposition.
                    # The enhanced _heuristic_expand generates entity+action
                    # sub-queries that dramatically improve multi-hop retrieval.
                    agentic_max_rounds=1,
                ),
                math=MathConfig(
                    sheaf_contradiction_threshold=0.45,  # 768d threshold
                ),
            )

        if mode == Mode.B:
            # V3.4.24: If user chose "openai" provider with a custom endpoint
            # (e.g. local vLLM, LiteLLM, Ollama /v1), honour it.
            _b_provider = embedding_provider or "ollama"
            if _b_provider == "openai" and embedding_endpoint:
                # #302: same rule as Mode A above.
                _b_emb = EmbeddingConfig(
                    model_name=embedding_model_name,
                    dimension=embedding_dimension,
                    provider="openai",
                    api_endpoint=embedding_endpoint,
                    api_key=embedding_key,
                )
            elif _b_provider == "ollama":
                _b_emb = EmbeddingConfig(
                    model_name="nomic-ai/nomic-embed-text-v1.5",
                    dimension=768,
                    provider=_b_provider,
                    ollama_model=embedding_ollama_model or "nomic-embed-text",
                    ollama_base_url=embedding_ollama_base_url or "http://localhost:11434",
                )
            else:
                _b_emb = EmbeddingConfig(
                    model_name="nomic-ai/nomic-embed-text-v1.5",
                    dimension=768,
                    provider=_b_provider,
                )
            return cls(
                mode=mode,
                base_dir=_base,
                embedding=_b_emb,
                llm=LLMConfig(
                    provider=llm_provider or "ollama",
                    model=llm_model or _catalog.DEFAULT_LOCAL_LLM,
                    api_base=llm_api_base or "http://localhost:11434",
                    api_key=llm_api_key or "",
                ),
                temporal_validator=TemporalValidatorConfig(mode="b"),
                retrieval=RetrievalConfig(
                    # V3.3.2: ONNX cross-encoder enabled for all modes (~200MB)
                    use_cross_encoder=True,
                ),
            )

        # Mode C — FULL POWER, UNRESTRICTED
        # Don't carry over local-only providers (ollama) to cloud mode
        c_provider = llm_provider if llm_provider not in ("ollama", "") else "openrouter"
        c_model = llm_model if llm_provider not in ("ollama", "") else _catalog.DEFAULT_HOSTED_LLM
        # V3.4.24: If user chose "openai" provider, honour it in Mode C too.
        _c_emb_provider = embedding_provider or ""
        if _c_emb_provider == "openai" and embedding_endpoint:
            _c_emb = EmbeddingConfig(
                model_name=embedding_model_name or _catalog.OPENAI_EMBEDDING,
                dimension=embedding_dimension or _catalog.OPENAI_EMBEDDING_DIMENSION,
                provider="openai",
                api_endpoint=embedding_endpoint,
                api_key=embedding_key,
            )
        elif embedding_endpoint:
            _c_emb = EmbeddingConfig(
                model_name=embedding_model_name or _catalog.OPENAI_EMBEDDING,
                dimension=embedding_dimension or _catalog.OPENAI_EMBEDDING_DIMENSION,
                provider=_c_emb_provider,
                api_endpoint=embedding_endpoint,
                api_key=embedding_key,
                deployment_name=embedding_deployment,
            )
        else:
            # Mode C upgrades LLM capability; it must not silently require a
            # second paid embedding provider.  A 3072-dim cloud embedding
            # contract without an endpoint/key was auto-routed to the local
            # 768-dim Ollama embedder, which made ingestion fail at vector
            # materialization. Cloud embeddings remain an explicit opt-in.
            _c_emb = EmbeddingConfig(
                # Honour an on-disk embedding model when one was configured (the
                # load() path passes it through); default to the local nomic
                # model so Mode C never silently requires a paid cloud embedder.
                model_name=embedding_model_name or "nomic-ai/nomic-embed-text-v1.5",
                dimension=embedding_dimension or 768,
            )
        return cls(
            mode=mode,
            base_dir=_base,
            embedding=_c_emb,
            llm=LLMConfig(
                provider=c_provider,
                model=c_model,
                api_key=llm_api_key,
                api_base=llm_api_base,
            ),
            temporal_validator=TemporalValidatorConfig(mode="c"),
            channel_weights=ChannelWeights(
                semantic=1.5,
                bm25=1.2,
                entity_graph=1.3,
                temporal=1.0,
                spreading_activation=1.2,  # Phase 3: SA boost in Mode C
                hopfield=1.0,  # Phase G: Hopfield in Mode C
            ),
            retrieval=RetrievalConfig(
                use_cross_encoder=True,
                semantic_top_k=80,
                agentic_max_rounds=2,  # EverMemOS 2-round
            ),
            math=MathConfig(
                sheaf_contradiction_threshold=0.65,  # Higher for 3072d embeddings
            ),
        )

    # ------------------------------------------------------------------
    # 3-Mode config system (v3.4.54)
    # ------------------------------------------------------------------

    @staticmethod
    def _mode_config_path(base_dir: Path, mode: "Mode") -> Path:
        """Return the per-mode config file path."""
        from superlocalmemory.storage.models import Mode as _M
        _names = {
            _M.A: "mode_a.json",
            _M.B: "mode_b.json",
            _M.C: "mode_c.json",
        }
        return base_dir / _names.get(mode, "mode_a.json")

    @staticmethod
    def read_current_mode(base_dir: Path | None = None) -> str:
        """Read the current mode from the ``current_mode`` file.

        Returns ``\"b\"`` (the default) if the file doesn't exist.
        """
        # resolve via slm_home() at call time when base_dir is not explicit.
        if base_dir is None:
            try:
                from superlocalmemory.cli._lazy_init import slm_home as _slm_home
                _base = _slm_home()
            except Exception:
                _base = DEFAULT_BASE_DIR
        else:
            _base = base_dir
        _f = _base / CURRENT_MODE_FILE
        try:
            return _f.read_text(encoding="utf-8").strip().lower() or "b"
        except (OSError, FileNotFoundError):
            return "b"

    @staticmethod
    def write_current_mode(mode: str, base_dir: Path | None = None) -> None:
        """Write the current mode letter to ``current_mode``."""
        # resolve via slm_home() at call time when base_dir is not explicit.
        if base_dir is None:
            try:
                from superlocalmemory.cli._lazy_init import slm_home as _slm_home
                _base = _slm_home()
            except Exception:
                _base = DEFAULT_BASE_DIR
        else:
            _base = base_dir
        _base.mkdir(parents=True, exist_ok=True)
        (_base / CURRENT_MODE_FILE).write_text(
            mode.lower().strip(), encoding="utf-8",
        )

    @classmethod
    def switch_mode(
        cls,
        new_mode: str,
        base_dir: Path | None = None,
    ) -> "SLMConfig":
        """Switch to a different mode, preserving ALL non-mode settings.

        v3.4.58 fix: Only ``config.mode`` changes. The previous implementation
        called ``for_mode()`` (which resets embedding/LLM/retrieval to mode
        defaults) whenever the target mode's per-mode file didn't exist.
        This silently clobbered custom embeddings, endpoints, and LLM config.

        Correct behavior:
          - Load the current (old) config from config.json.
          - Save it to mode_{old}.json for the 3-mode system.
          - If mode_{new}.json exists, load it (user had a prior config for that mode).
          - If mode_{new}.json does NOT exist: start from the OLD config, change
            only the mode field. This preserves embedding, retrieval, forgetting, etc.
          - Exception: if user has NO LLM provider AND is switching to B/C, populate
            sensible LLM defaults so the daemon doesn't start dead.
          - Write the result to config.json (backward compat) and current_mode.

        Returns the new active config.
        """
        import copy
        import dataclasses

        from superlocalmemory.storage.models import Mode as _M
        # resolve via slm_home() at call time when base_dir is not explicit.
        if base_dir is None:
            try:
                from superlocalmemory.cli._lazy_init import slm_home as _slm_home
                _base = _slm_home()
            except Exception:
                _base = DEFAULT_BASE_DIR
        else:
            _base = base_dir
        _base.mkdir(parents=True, exist_ok=True)

        old_config = cls.load(_base / "config.json")
        new_mode_val = _M(new_mode.lower())

        # 4.1.18: the answer check's settings get their one home before any
        # per-mode file is read, seeded from what is in effect now — so the
        # target mode's copy can never bring back a withdrawn consent.
        _answer_check_state.ensure(
            _base, seed=lambda: _answer_check_state.snapshot(old_config.retrieval))

        # 1. Save current config to its per-mode file (preserve customizations).
        #    4.2.9: also when switching to the mode already active. Skipping it
        #    then loaded a stale mode_<x>.json and reverted every change saved
        #    since the last switch (dashboard, wizard, `slm provider set`).
        old_config.save(cls._mode_config_path(_base, old_config.mode))

        # 2. Determine new config:
        #    a) mode_{new}.json exists → user had prior config for this mode, use it
        #    b) otherwise → copy old config, change only mode
        new_path = cls._mode_config_path(_base, new_mode_val)
        if new_path.exists():
            try:
                new_config = cls.load(new_path)
                if new_config.mode != new_mode_val:
                    # Corrupt/mismatched mode file — rebuild preserving old values
                    new_config = copy.copy(old_config)
                    new_config.mode = new_mode_val
            except Exception:
                new_config = copy.copy(old_config)
                new_config.mode = new_mode_val
        else:
            # First time switching to this mode: start from old config, change mode only.
            # Use dataclasses.replace() to produce a new frozen-compatible object.
            # 4.2.14: replace() drops the copy of the loaded file, so sections
            # no dataclass models (temporal_validator, encoding, forward-compat
            # keys) were left out of config.json; carry it over. Not
            # _loaded_from: this config is saved to another file than the one
            # old_config came from.
            new_config = _carry_raw_preserved(
                dataclasses.replace(old_config, mode=new_mode_val), old_config)

        # 3. LLM default population — ONLY if user has no provider AND switching to B/C.
        #    Never overwrites an existing provider.
        if new_mode_val in (_M.B, _M.C) and not new_config.llm.provider:
            if new_mode_val == _M.B:
                _default_llm = LLMConfig(
                    provider="ollama",
                    model=_catalog.DEFAULT_LOCAL_LLM,
                    api_base="http://localhost:11434",
                )
            else:  # Mode C
                _default_llm = LLMConfig(
                    provider="openrouter",
                    model=_catalog.DEFAULT_HOSTED_LLM,
                )
            new_config = _carry_raw_preserved(
                dataclasses.replace(new_config, llm=_default_llm), new_config)

        # 4. Save as active config.json (backward compat)
        new_config.save(_base / "config.json", mode_change=True)

        # 5. Write current_mode
        cls.write_current_mode(new_mode, _base)

        return new_config

    @classmethod
    def migrate_to_3mode(cls, base_dir: Path | None = None) -> bool:
        """One-time migration: config.json → 3-mode system.

        Called on daemon boot. Idempotent — if ``current_mode`` already
        exists, this is a no-op. Returns True if migration was performed.
        """
        # resolve via slm_home() at call time when base_dir is not explicit.
        if base_dir is None:
            try:
                from superlocalmemory.cli._lazy_init import slm_home as _slm_home
                _base = _slm_home()
            except Exception:
                _base = DEFAULT_BASE_DIR
        else:
            _base = base_dir
        _current = _base / CURRENT_MODE_FILE
        if _current.exists():
            return False  # already migrated

        legacy = _base / "config.json"
        if not legacy.exists():
            # No config at all — write defaults and current_mode.
            #
            # This is the path every fresh install (and every CI runner,
            # which never has a prior config.json) takes on first boot.
            # It used to default to Mode B — pointed at
            # http://localhost:11434 for both the LLM and embeddings — with
            # no reachability check (LLMBackbone.is_available() always
            # returns True for the "ollama" provider; see llm/backbone.py).
            # A machine with no local model silently got Mode B anyway,
            # breaking Mode A's own promise ("no language model runs") and,
            # on a machine where nothing answers at all on 11434, leaving
            # enrichment unable to ever reach a terminal "complete" state.
            # Every other zero-config default in this module (SLMConfig.
            # default(), SLMConfig.load() with no file, the setup wizard's
            # non-interactive path) is Mode A; this one now matches them.
            from superlocalmemory.storage.models import Mode as _M
            _def = cls.for_mode(_M.A, base_dir=_base)
            # First run only, off until the memory check passes (core/one_model_default.py).
            from superlocalmemory.core.one_model_default import apply_first_run_default
            _one_model = apply_first_run_default(_def, _base)
            _def.save(legacy)
            cls.write_current_mode("a", _base)
            for _m in (_M.A, _M.B, _M.C):
                _mp = cls._mode_config_path(_base, _m)
                if not _mp.exists():
                    try:
                        _mc = cls.for_mode(_m, base_dir=_base)
                        if _one_model and _m == _M.A:
                            _mc.embedding = _def.embedding
                        _mc.save(_mp)
                    except Exception:
                        pass
            return True

        # Migrate existing config.json → mode_{current}.json
        try:
            config = cls.load(legacy)
            current = config.mode.value.lower()
            cls.write_current_mode(current, _base)

            # Save current config to its mode file
            mode_path = cls._mode_config_path(_base, config.mode)
            config.save(mode_path)

            # Generate other mode files from defaults
            from superlocalmemory.storage.models import Mode as _M
            for _m in (_M.A, _M.B, _M.C):
                _mp = cls._mode_config_path(_base, _m)
                if not _mp.exists():
                    try:
                        _mc = cls.for_mode(_m, base_dir=_base)
                        _mc.save(_mp)
                    except Exception:
                        pass

            logger.info(
                "3-mode config system migrated: config.json → mode_%s.json. "
                "All three mode configs generated.", current,
            )
            return True
        except Exception:
            return False
