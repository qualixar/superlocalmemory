# Changelog

All notable changes to SuperLocalMemory will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [4.2.47] - 2026-12-31

SuperLocalMemory needs far less memory, with the same answers; a new session opens where the last one stopped, in any app; and four reported defects are fixed. Measured on a copy of a real store (65,518 memories, 957,000 links): the service and its models went from 4,870 MB to 2,997 MB after 60 searches, and the six-hourly maintenance peak from 6,073 MB to 994 MB. The same 60 questions returned the same results before and after.

### Added
- **A new session opens where the last one stopped, whichever app it was in.** What you asked, how the last reply ended, the branch, commits and uncommitted files of the last session in this project. Leave work in Antigravity and Claude Code opens with it. `session_init` returns it too, so apps without hooks (Cursor, VS Code) get it. One small private file per project on your computer: three sessions, 30 days, secrets redacted, removed by any erasure, off with `capture_session_summary`.
- **Memory comes before the web search.** When memories cover a search, the agent gets them first and the search is returned once; the same search asked again runs. Page fetches are never stopped. At most five times in a conversation.
- **Once in a conversation**, when nothing matched your message, the agent is told that memory can still be asked.

### Changed
- **Only feedback and outcomes are captured, not every word.** `observe` kept a whole message for containing a word like "using", "issue" or "error". It now keeps the sentences that decide, fix or prefer something, and never questions, pasted text, code or an app's own notices. On 1,432 real captures this keeps 2% of the text. It also obeys the `auto_capture` settings, which the service ignored.
- **An edited file is no longer a memory.** "File changed: x.py" was 10,688 of 27,538 memories in one real store, and nothing reads them. `auto_capture.capture_file_changes` brings it back. Memories you already have are not touched.
- **Maintenance reads memories a page at a time.** It loaded up to 50,000 complete memories, vectors included, every six hours. The state it leaves is unchanged.
- **The entity graph is read in pages from the store**, not as one document from the Cozo copy: 26 MB instead of 712 MB at the peak, and 0.55 s instead of 2.2 s. The Cozo copy is now the fallback.
- **The ranking model takes the graphics memory it needs** on Apple Silicon, not a 1 GiB block: about 830 MB instead of 1,800 MB. Scores are bit for bit the same. Your own `PYTORCH_MPS_LOW_WATERMARK_RATIO` is kept.
- **The in-memory vector index is a mapped file** on macOS and Linux, so the system can take its memory back when it is short. The file has no name while it is in use.
- **Each `slm mcp` process is about 14 MB smaller**: it no longer loads numpy or the web framework.

### Fixed
- **Memories found before a web search now reach the agent.** The hook printed them as plain text, which Claude Code and Codex drop for that event, without an error. Copilot's session start had the same fault. Grok discards what a session start or a message hook returns, so there the text is handed over at the next tool call.
- **The last session's summary was never shown at a session start**: it was dropped for want of a prompt to compare it with.
- **Antigravity: your first message gets its own memories**, as in Claude Code. It got only the session start.
- **Short fragments are shown as the memory they came from** ("release SuperLocalMemory V4" said nothing), unless part of that memory was since corrected.
- **An incomplete or unreadable LanceDB copy is no longer used for recall (#368).** At start the copy is compared with the store in every profile. If vectors are missing, recall reads the store directly while they are added, then switches over. An unreadable copy is renamed to `lance.unreadable-<time>` and rebuilt; nothing is deleted. `slm doctor` reports a copy that is not in use.
- **Exact quotes with a speaker label are no longer withheld (#366).** A sentence SLM copied as `[Assistant]: ...` failed its own source check. Facts withheld before this release: stop SLM and run `slm db fidelity --release-quotes`.
- **One long text no longer switches off a remote reranker (#369).** When the endpoint answers 400, the texts are shortened and sent again, as the local reranker does, and the endpoint is not paused.
- **Mode B summaries use the configured local provider (#367)**: consolidation, entity profiles, daily reflections, session summaries and project logs. They always called Ollama's API before. A provider that is not on this computer or the local network now gets nothing from these summaries in Mode B.

- **Antigravity: memories are added once per message, not at every model step.** Antigravity runs the hook before each model call and repeats your message, so since 4.2.45 SLM searched and could inject again after every tool result. A reminder tied to a tool still arrives mid-turn.
- **Date reminders end.** A memory saved with a `date:` cue came back in every new conversation and subagent, on any subject, from that day on. It now comes back once a day for a week. All apps.

Thanks to @refract99 for four precise reports, and for the patches that the fixes for #366, #367 and #369 build on.

### Known limits
- The Copilot hooks follow GitHub's published contract and were not run inside Copilot. Copilot and Cursor accept no memories on a message; there the agent asks with `recall`.
- The memory figures are from one Apple Silicon Mac; Linux and Windows were not measured. Windows keeps the previous vector index loading.

## [4.2.46] - 2026-12-22

Correct an agent once, and your agents get a second look before they do it again. [docs/lessons.md](docs/lessons.md)

### Added
- **Lessons.** A lesson ties your correction to the action it is about: starting an agent, running a command, editing a file, using the web, sending something, or any named tool. When an agent is about to repeat it, SLM returns that step once with your words; the same call then goes through. It is a reminder and never a permanent block, you see no approval, and any failure lets the step run. Works in Claude Code, Codex, Muse, Antigravity and Hermes; a lesson learned in one works in the others and survives a change of model.
- **Your words decide.** Asking for the thing keeps its lesson quiet for your next messages, and a complaint about it does not. A lesson an agent saves speaks only when its quote is found in your own recent messages; otherwise it waits for your yes. Nothing is learned from usage statistics.
- **You can see and choose.** `slm lessons` and **Memories, Lessons** in the dashboard show each lesson, how often agents changed course or went ahead, and by which model. Modes: on, learn only, off. An agent that ignores a lesson cannot switch it off; you are asked.
- `remember(lesson=...)` over MCP, `slm lessons add|accept|pause|delete|rules|on|suggest|off`, and `/api/v3/lessons`. No new MCP tool.

### Changed
- The before-tool hook also runs for starting an agent, sending a message and MCP tools (about 0.1 s each). Before, saved cues could not fire there.
- **Upgrading changes the store.** Schema 89 adds two tables (M089) on first start; memories, recall and ranking are untouched. As with every schema change, an older build refuses the upgraded store: to go back, use the restore point.

### Security
- Two new advisories, for LightGBM's SHAP prediction and the `transformers serve` web server, do not affect SuperLocalMemory, which uses neither. They are recorded in [dependency audit exceptions](docs/security/dependency-audit-exceptions.md); the tested, pinned versions are unchanged.

### Known limits
- Lessons cover actions. Corrections about taste have no tool call to catch.
- Automatic spotting of corrections reads English; you can teach a lesson in any language.
- Copilot, Cursor and VS Code cannot return a step, so lessons can be kept there but do not speak.

## [4.2.45] - 2026-12-19

### Fixed
- **Native Antigravity subagent detection & prompt extraction (B15).** Updated `antigravity_hook_adapter.py` (`scripts/build-antigravity-plugin.mjs`) to detect child subagents deterministically via Antigravity's native `rootConversationId != conversationId` field (falling back to the 600 s `recent_full_start` heuristic only when `rootConversationId` is absent), preventing back-to-back root chats from being falsely downgraded to lite starts. Also added `"lastUserInput"` first in `extract_user_prompt` so Antigravity's native prompt field reaches `slm hook start` and `auto_recall`.
- **Config golden test.** Updated `tests/test_core/data/config_three_way_golden.json` for the four `sufficiency_cascade_*` fields added in `7e6b4d93a`.

## [4.2.44] - 2026-12-18

### Changed
- **Semantic relevance floor 0.65 to 0.60 (B3).** Measured with the real embedding model on 120 prompt-and-memory pairs (20 prompts, 27 relevant pairs): at 0.65 the gate kept 37% of the relevant memories; at 0.60 it keeps 78% at about the same precision (0.64 against 0.67), and 5 of 6 prompts with no relevant memory still inject nothing. `relevance_floor_sem` in the rules config sets it; an explicit value you saved is kept. The sweep is repeatable: `python scripts/relevance_check.py report --kind sem`.
- **Known limit.** 20 prompts is a sanity check, not a statistical fit; the keyword floor (0.50) still has low recall on chat prompts.

## [4.2.43] - 2026-12-18

The per-prompt recall hook now follows the same rules as the session start. In 4.2.42 it still asked for 15 results and injected 14 of them whatever the prompt said: 5,845 bytes on a real prompt in Claude Code.

### Fixed
- **Per-prompt hook (B16).** `slm hook auto_recall`, the hook daemon and the before-web hook render through one function, which now keeps only the memories that are about the prompt (the 4.2.42 relevance gate: raw cosine when the result carries one, else keyword coverage), at most 3 memories and 1,500 bytes, each cut at a word. A prompt that matches nothing injects nothing; an unreadable store injects nothing. On a copy of the live store the block went from 5,845 bytes and 14 memories to 0 bytes (chat prompt) and 785 bytes and 2 memories (on-topic prompt).

## [4.2.42] - 2026-12-18

Session start and `session_init` now put in an agent's context only what is about the prompt, in a size that is capped. On a copy of the author's store the hook block went from 8,834 bytes (21 memory lines, 4 source-changed lines) to 1,043 bytes; the `session_init` fixture went from 41,857 bytes to at most 6,000.

### Behaviour changes
- **SessionStart without a prompt no longer injects dynamic memories.** Only the profile summary is shown. The hook sends the cleaned prompt on stdin (`slm session-context --query-stdin`); the folder name is never a query.
- **A real relevance score (B1, B2, B8, B9).** Memories are chosen by raw cosine or keyword coverage, not by the rank score (which was never below 0.5). A memory must reach its floor (`relevance_floor_sem` 0.65, `relevance_floor_lex` 0.50) and be within 0.10 of the best of its kind. The old `relevance_threshold` setting is ignored, with one warning.
- **Budgets (B5, B6).** The hook block is at most 1,500 bytes and 3 memories, each cut at a word. `session_init` sends at most 4,000 bytes of context and 8 rows (1,920 bytes), and a fact's text once.
- **Standing rules (B7).** At most 3 rules and 2 decisions, and only those about the prompt.
- **No pin loop (B10).** How often a memory was shown no longer makes it a core memory.
- **Profile summary (B11, B12).** The block header is now "Profile summary" (was "Core Memory (pinned, high-value)"). `project_context` is compiled for one project only and is no longer shown at session start. Mode A no longer overwrites blocks the LLM wrote.
- **Projects (B14).** Only a git repository is a project; home and parent folders are not.
- **One stale line (B15).** "N files changed since saved memories; run slm stale to list" replaces one line per file. A second start in the same folder within 600 s is a short start.

### Added
- **`run_log` memory kind (B13)** for what an agent run leaves behind; never injected, never assigned by a model. `slm run-log-relabel [--dry-run|--down]` marks existing run logs (reversible). `slm remember --project`.
- **`slm stale`**, **`scripts/relevance_check.py`** and **`scripts/measure_injection.py`** (B3, SLM-PROVE).

### Known limits
- Keyword coverage alone has low recall on chat prompts (pair recall 0.07 at the 0.50 floor on a 20-prompt check); the semantic floor (0.65) was not measured.
- No subagent flag was found in the Antigravity payload; the short start uses a time rule.

## [4.2.41] - 2026-12-17

### Added

- **Shadow GD2 answer-sufficiency cascade (`laya_gd2_cascade`).** Retrieval can now run local Laya checks alongside shadow GD2 escalation through the Decision Layer broker (`slm.answer-sufficiency`), wired across `RetrievalConfig`, `judge_selection`, `engine_wiring`, and the Answer Check dashboard controls. Shadow mode is the default: Laya answers the request while shadow metrics track disagreements until calibration passes.
- **Shared warm Laya UDS client.** Added `shared_laya_uds.py` pointing at the shared `laya-uds/laya-v2.sock` socket used by Decision Layer so both processes reuse one warm local worker instead of duplicating model loads.
- **Persistent SQLite shadow calibration store and labeling endpoints.** Shadow cascade metrics now write to `cascade_shadow.db` with zero memory text stored, 30-day retention, and a bounded in-memory deque. Active cascade mode stays locked until the store reaches at least 59 labeled disagreements and a Clopper-Pearson lower confidence bound of 0.95 or higher. Reviewers can inspect unlabeled disagreements via `GET /api/v3/answer-check/cascade/disagreements` and record outcomes via `POST /api/v3/answer-check/cascade/label`.

### Changed

- **Explicit `may_egress` gating replaces `backend == "jev"` checks.** The answer-check stage, memoization key, and egress notice now check explicit `may_egress` capability rather than hardcoding a backend name.
- **Per-document multi-item GD2 scoring and dashboard consent controls.** Multi-document cascade requests score each document explicitly and never synthesize numeric scores from capped raw actions. The Answer Check dashboard exposes explicit cascade consent and data-classification controls.

### Security

- **Classification clamping against active Decision Layer policy.** Single-document and multi-document cascade requests propagate the selected `data_classification` to the broker and clamp it against the active Decision Layer policy so a caller cannot silently downgrade workspace classification.
- **Contradiction quarantine for flagged items.** Items with `q_contradicted >= 0.5` are rejected during cascade scoring and recorded under `GD2_ITEM_INJECTION_FLAGGED`.

## [4.2.40] — No false "truncated write" warning on wider vectors

### Fixed

- **No more false "truncated write" warnings on a store with wider vectors** ([#361](https://github.com/qualixar/superlocalmemory/issues/361)). A process that opened the store without the full engine (a CLI command, a hook, the light daemon path) still expected 768 floats, so every 1024-float vector from a model such as Qwen3-Embedding was reported as damaged, though nothing was wrong with it. The engine now reads the store's own vector width when it opens the database, from the live embedding space, its signature or the stored vectors. Until a process knows the width, a length it has not checked is logged at debug level, not reported as damage. A vector that really is the wrong width for the store is still reported, once per length.
- **The Windows test lane no longer fails at random on the daemon start test.** The test's stand-in daemon stopped for good when a dropped probe connection raised a connection reset, which Windows does and Linux and macOS do not. The stand-in now ignores that connection and keeps serving. No product code changed.

## [4.2.39] — Fewer doubled skills in Codex, Antigravity reminders that arrive

### Fixed

- **`slm upgrade-hosts` no longer copies skills the Codex plugin already supplies.** When the SuperLocalMemory plugin is enabled in `~/.codex/config.toml`, the Codex refresh (and `slm codex install`) writes the subagent files and hooks as before but leaves `~/.agents/skills` alone, so Codex stops listing every skill twice. The answer says the skills come from the plugin and that none were written. Copies from an earlier install are not removed. `slm codex status` and `slm doctor` no longer complain about missing or older skill copies when the plugin supplies them. If the plugin itself is older than the package, `slm doctor` says so and gives the Codex command that updates it.
- **Antigravity no longer offers a tool it always rejects.** `observe_bounded_loop_evidence` becomes a 67-character name in Antigravity, which allows 64, so every call failed. The Antigravity plugin now switches that one tool off (`disabledTools` in its `mcp_config.json`); every other tool in the default set fits.
- **Antigravity now gets the reminders SuperLocalMemory prepares before a tool runs.** Antigravity ignores a message returned from a pre-tool hook, so those reminders never reached the agent. The plugin now holds the text and hands it over, once, at the start of that conversation's next turn, ahead of any recalled memories. If it cannot be stored, the reminder is dropped and the tool call goes ahead.
- **Antigravity no longer starts a second SuperLocalMemory server when the plugin is installed** (the change that went in just before this release).

## [4.2.38] — Each app keeps its own profile

### Changed

- **`switch_profile` now moves only the app that calls it.** Antigravity can work in one profile, a Claude bot in another and Hermes in a third, all at the same time, on one SuperLocalMemory. Before, a switch from any app moved every app, the CLI and the dashboard with it. The answer says `"scope": "connection"`; the choice lasts until that app's SuperLocalMemory connection restarts. `switch_profile` with `"everyone": true` moves the whole installation, as before; so do `slm profile switch` and the dashboard.
- **An app can start in its own profile.** Set `SLM_PROFILE_ID=<name>` in its MCP server entry (and in its own environment, so its hooks follow). An app connected over HTTP can send `X-SLM-Workspace: <name>` instead. The daemon honours that header only from this computer, never through Web access or a proxy, never with sign-in required, and only for a profile that exists. See [Profiles](docs/profiles.md).
- **An app's profile covers everything it does with a memory:** saving (text, pictures, PDFs), search and recall, delete, edit, review, and the status tool.
- In company mode (sign-in required) a switch works as before: per signed-in user, with a role needed on the target workspace.

### Fixed

- **Switching the installation's profile failed with "1 in-flight operation(s) did not drain"** whenever a memory was still being saved in the background, which on a large store (each memory taking 30 to 45 seconds) was nearly always. A switch now waits for that memory to finish, up to 30 seconds, instead of giving up after 5.
- **Delete, edit, review, picture and PDF saves, and status used the installation's profile** for a caller whose own profile differed (an app on another profile, or a signed-in person in company mode). They now act on the caller's profile.

### Known limits

- On a large store, finishing one saved memory (linking it to similar memories and to its scene) can take 30 to 45 seconds, so a whole-installation switch can still be refused when one takes longer than 30 seconds; try again. A per-app switch never waits.
- An app's hooks follow its profile only when `SLM_PROFILE_ID` is set in that app's environment; a `switch_profile` call moves its MCP tools, not its hooks.
- `X-SLM-Workspace` does not change dashboard-only routes (export, chat, trust and learning pages); they follow the installation's profile.

## [4.2.37] — A large memory store stays fast and gets smaller

**Upgrading changes the store.** Schema 86 is applied on first start. Vectors then move into their own table in the background, and redundant provenance rows are removed a few at a time. The freed space goes back to the disk by itself: once, at a daemon start when nothing else has the store open, and a little every minute after that. `slm db vacuum` does the first step by hand, with SuperLocalMemory stopped. `SLM_AUTO_VACUUM=0` switches the automatic step off. To go back to 4.2.36, run `slm db restore-inline-vectors`, then `slm db backfill-lineage`, then `slm db prepare-downgrade`.

### Changed

- Vectors live in `fact_vectors`, so the memory table that every search reads is far smaller.
- At the default `diagnostics.level` (`standard`), provenance is stored for facts and worked out on demand for graph edges, summaries, scenes and the search index.
- A save's write goes ahead of background writes, so it no longer queues behind maintenance.
- A supervised background process does the graph metrics, entity communities, learning miners and the retention search. SuperLocalMemory alone still writes the store. `SLM_BACKGROUND_PROCESS=0` turns it off.
- Recall no longer waits for a model worker to start.
- The supersedes-chain collapse is bounded per pass and leaves very large hubs as they are.

### Added

- `slm db size`, `slm db vacuum`, `slm db prune-lineage`, `slm db backfill-lineage`, `slm db restore-inline-vectors`.
- `GET /api/background/status` (full detail for whoever may manage the daemon).
- `slm doctor` and the dashboard say when the background process is in trouble.

### Fixed

- **macOS: a daemon started at login or by `launchd` read the disk about seventy times slower than one started by hand**, so recall on a large store could time out and a first start after an upgrade could run for hours. The job now says `ProcessType: Interactive`. An existing job is updated and reloaded once when the daemon starts.
- `slm restart` and `slm serve stop` now wait up to two minutes for a daemon that accepted the stop to exit. On a large store it could take longer than the old 25 seconds, and the restart reported failure.
- The Cursor plugin, and the Claude plugin's `uvx` fallback, no longer fail to install on a machine whose Python is 3.15: they now ask `uvx` for Python 3.12 to 3.14.
- Maintenance holds the write lock for much less time.
- Mining behaviour patterns no longer keeps the store locked while it reads.
- A worker released under memory pressure is no longer counted as a crash.
- A keychain that cannot be reached, or that refuses a secret, no longer leaves it in a plain file.
- A model switch no longer fails, or leaves an old vector behind, when memories are saved or erased while it runs.

### Security

- `orjson` is no longer a dependency. Every release of it up to 3.13.0, the newest, carries PYSEC-2026-4403, 4405 and 4406, and SuperLocalMemory never imported it. `pip install --upgrade` leaves an already installed copy in place; `pip uninstall orjson` removes it if nothing else of yours needs it.

### Known limits

- On a large store a save can take more than 300 ms to answer while recalls run, because it waits up to 1.2 s to make the memory searchable by meaning. The memory is on disk and searchable by its words before that.
- A new store grows about as fast as it did on 4.2.36. The space savings are for stores that already hold data.

## [4.2.36] — Deleting a profile works on a long-used data folder, and `llm.reasoning_effort`

Nothing to migrate. A profile that could not be deleted before (HTTP 409 "no recorded decision for ...") can now be deleted.

### Fixed

- **Deleting a profile no longer fails with 409 on a data folder that has been in use for a while (#356).** The delete folds the profile into `default` and, by design, refuses if any table that holds profile rows has no recorded decision. Many of those tables are created by the feature that first uses them (the event bus, retention rules, skill evolution, workflow mining, source quality, cross-project learning), so a fresh store did not have them and the completeness test passed while every long-used folder was refused. All 14 tables named in the report are now classified, and so are 30 more that a scan of the source found: legacy V3.0 tables from a V2 migration, ABAC policies, loop receipts, the erasure ledgers, the admission journal, the optimize cache and upload links. A few of those (pictures, pending saves, the context cache) were already handled by their own stores and are now recorded too.
  - Memories and their facts move to `default` as before. Learned and derived state is deleted, including `memory_events` (an activity log that can hold memory text) and learning.db's derived `memories` copy. Immutable logs and erasure evidence (`skill_evolution_transitions`, loop receipts, the audit chain, erasure ledgers) are kept unchanged.
  - **Retention is applied before the move.** A profile's own retention rules (a 30-day GDPR limit, for example) are enforced on its facts before they move, so moving them into `default` cannot extend how long they are kept. The rules themselves are then removed, so `default`'s retention does not change.
  - The delete is refused, with nothing changed, while a save for that profile is still being written (its replay would target a deleted profile). Settled journal entries, the profile's optimize-cache entries and its open upload links (with their partial files) are removed.
  - Image regions now move with their pictures; before this they kept the deleted profile's id.
  - A new test reads every `CREATE TABLE` in the package and fails if a table with a `profile_id` column has no decision, so a new table cannot bring this back.

### Added

- **`llm.reasoning_effort` (#355).** Set `"reasoning_effort": "none" | "minimal" | "low" | "medium" | "high"` in the `llm` block of `config.json` or in the dashboard's settings save. It is sent to OpenAI-compatible and Azure providers. Unset (the default) sends exactly the same requests as 4.2.35, and Azure gpt-5 deployments keep `"none"`. Anthropic and Ollama are unaffected (Ollama keeps its own `think` control). An unknown value is refused with HTTP 400 from the dashboard and ignored with a warning in `config.json`. Switching provider from the CLI or the dashboard keeps the setting.

## [4.2.35] — Cross-IDE L2 Cache Engine, 3h/6h/9h Keep-Alive, and Full Antigravity 2.x Plugin Parity

Nothing changes in `memory.db`, and existing `llmcache.db` entries remain readable with zero migration needed.

### Added

- **Zero-degradation L2 Cache Engine (`slm_cache_set`, `slm_cache_get`, `slm_optimize_stats`)**:
  - File-backed KV entries (`source_path` or `file:<abs_path>` keys) now store an `(mtime_ns, size)` freshness envelope and register a `file:<realpath>` invalidation tag automatically. On read, any file modified or removed on disk is auto-evicted immediately and returned as a clean miss (`stale_evicted: true`) so stale code is never served.
  - Scoped semantic L2 fallback for non-code keys (`search:`, `url:`, `query:`, `doc:`) at cosine similarity `>= 0.92` when semantic caching is enabled or `semantic_fallback=True`. Strictly disabled for `file:`, `code:`, `diff:`, `patch:`, `ast:`, and `symbol:` keys.
  - Durable KV telemetry (`cache_kv_semantic_hits`, `cache_kv_stale_evictions`, `tokens_saved_kv`, and active `keepalive` status) persisted in `llmcache.db` and exposed in `slm_optimize_stats` and `slm cache status`.
- **Automatic Edit-Time Cache Invalidation & Pre-Web L2 Cache Check**:
  - `post_tool_outcome` hook now invalidates matching `file:<realpath>` entries in `<1ms` whenever any IDE runs `Edit`, `Write`, `MultiEdit`, `NotebookEdit`, `edit_file`, `write_file`, `write_to_file`, `replace_file_content`, or `multi_replace_file_content` (fail-open; no-op when `llmcache.db` is absent).
  - `before_web` hook now checks `llmcache.db` for fresh `url:` / `search:` hits alongside recalled memories before issuing a web search or fetch.
- **Configurable 3h / 6h / 9h Cache Keep-Alive (`slm cache keepalive 3h|6h|9h|off|status`)**:
  - Extends active L2 entry TTLs across an unbroken 3-hour, 6-hour, or 9-hour work window at zero API cost, auto-expiring cleanly at window end.
  - Optional `--upstream-ping` flag for proxy-routed Anthropic sessions (`slm proxy`): tracks active cacheable prefixes in RAM only (never written to disk) and sends minimal 1-token refresh pings before 5m L1 prompt-cache expiry while inside the chosen window, pausing immediately on any upstream error.
- **New `/slm-cache` Command & Updated `slm-cache` Skill / `slm-optimize-advisor` Agent**: rebuilt across all 8 editor plugin packages (Claude Code, Codex, Antigravity, Cursor, Copilot, VS Code, Hermes, Muse).

### Fixed

- **Antigravity Plugin Full Parity (`antigravity-plugin/`)**:
  - Persists session markers under `$SLM_DATA_DIR/.agy_session_markers` (default `~/.superlocalmemory/.agy_session_markers`) with `invocationNum > 1` and `transcriptPath` guards, and no longer deletes markers on `Stop` (which Antigravity fires after every turn).
  - Emits Antigravity 2.x `{"injectSteps": [{"systemMessage": {"systemMessage": ...}}]}` instead of legacy `ephemeralMessage`.
  - Forwards `session_id` (`conversationId`), `cwd`, and normalized Antigravity 2.x + legacy tool names (`read_file`→`Read`, `write_file`→`Write`, `edit_file`→`Edit`, `run_command`→`Bash`, `search_web`→`WebSearch`, `invoke_subagent`→`Task`) to `post_tool_outcome`, `checkpoint`, `cue`, `before_web`, and `stop_outcome` (fixing silent `"no_session"` drops).
  - Returns `before_web`, `cue`, and turn-2+ `auto_recall` context back to Antigravity instead of discarding hook stdout.
  - Expands root `hooks.json` matchers to cover both Antigravity 2.x and legacy tool names.

## [4.2.34] — SLM from any shell, and saves that survive stray bytes

Nothing changes in the store, and there is nothing to run. After upgrading, `slm doctor` shows whether your store holds any of the damaged values described below.

### Added

- Every `slm` command answers in JSON for agents. Add `--json` after it, put `slm --json` before it, or set `SLM_JSON=1`. Each command prints one JSON document (`success`, `data` or `error` with `code` and `message`), sends everything else to stderr, and exits 0 for success, 1 for a failure (`error.exit_code` keeps a more specific code), 2 when it could not run and 130 when interrupted. Under JSON a command never asks a question: it answers `confirmation_required` or `input_required` and names the flag. `slm help --json` lists every command with its options. `slm mcp`, `slm session`, `slm session-context` and the hooks ignore `SLM_JSON`, so servers and hooks behave the same when a host sets it for everything (#349).
- SLM's agents and all 17 skills, in every host's plugin (Claude Code, Cursor, Copilot, VS Code, Codex, Antigravity, Hermes and Muse), now say what to do when SLM's MCP tools are not in the tool list: run `slm status --json`, then call any tool with `slm tool <name> --json`. The four agents can run `slm`, which the memory advisor could not before, and so can the two bot skills. The shared rules and `llms.txt` say the same (#350).
- `slm doctor` has a read-only row, "Stored JSON values", that counts stored values which are bytes rather than text, per column, and says what happens to each (#351).

### Fixed

- Saves no longer fail with `'utf-8' codec can't decode byte 0x81`. A stored list or label that holds bytes which are not text is now read safely everywhere, including recall, the dashboard and exports. A save rebuilds such a value from its source instead of starting empty, keeps the original bytes first, and never makes a hidden memory visible. Saving the same text again no longer fails on a damaged earlier copy. A save already dead-lettered this way completes with `slm ops resolve <id> --action retry` (#351).
- The embedding, recall and reranker workers reply on a private channel, so a model library printing to the console can no longer break a reply (#351).
- `slm hooks install --dry-run` and `remove --dry-run` no longer write Claude Code's settings (#349).

### Changed

- A failed `slm tool` call now reports `error` as `{"code", "message"}` instead of a plain string, in every way of calling it. The top-level `code` is kept where a tool gave one. A script that read `error` as text needs a small change (#349).
- A full-suite run started for some shards no longer cancels a running one, and the release reads GitHub's host keys with its token, so a busy anonymous limit cannot fail a publish step (#348).

## [4.2.33] — Deletes that finish, and a service that stays SLM's own

Nothing changes in the store, and there is nothing to run. This release fixes the four known issues listed for 4.2.32.

### Fixed

- Deleting a memory that a backup already holds now succeeds. Before, the delete removed the memory and recorded it outside the backups, then answered "busy, retry" for as long as the backup existed, so a client that followed the retry advice never saw success. The answer now names the backups that still hold the memory (`backup_obligations_pending`); restoring one of them removes the memory again. A delete whose record could not be written still asks for a retry, because a restore would then bring the memory back (#342).
- Auto-start no longer reloads the service while `slm serve uninstall` is removing it. Auto-start now takes the same lock as `slm serve install` and `uninstall`, and never waits for it: while an installer holds it, the daemon starts directly with the service's settings (#337).
- When one data folder has services installed for two ports, the hand-over and `slm doctor` now count both. Before, a daemon run by the other port's service looked unowned and was asked to stop, and the two services could keep taking the folder from each other (#338).
- On Fedora, RHEL, AlmaLinux and other distributions that ship a user-wide systemd drop-in, the service `slm serve install` writes is recognised again by `slm serve status`, `slm doctor`, auto-start and uninstall. A drop-in that only sets timeouts is accepted. One that changes the command, the settings, the user or the files the daemon can reach, or that sits in the unit's own folder, still is not (#339).

### Changed

- Tests no longer inherit a logger level that an earlier test set, and the dashboard load test holds each request to its own idle time on the same machine, so two tests that failed at random on slow CI runners are steady (#343).

## [4.2.32] — Every tool from the shell, no lost hook events, and one daemon the service owns

Nothing changes in the store, and there is nothing to run.

### Added

- `slm tool` reaches every MCP tool from the shell: `slm tool list`, `slm tool describe <name>` and `slm tool <name> --json '{...}'`. Where a client cannot load SLM's MCP server, the pictures-and-documents, mesh, code-graph and learning tools are still available. A new `slm-cli` skill teaches agents the same route (#336).

### Fixed

- A hook no longer loses its events when the spool lock is busy. It writes the batch beside the lock and the next run picks it up. Under heavy load a stress run that kept 19 of 30 events now keeps all 30 (#340).
- SLM's four Claude Code sub-agents (memory advisor, loop runner, optimize advisor and governance advisor) now receive SLM's memory tools. They named their tools in a form Claude Code does not resolve, so they ran with file tools only. Each now names every tool in both forms Claude Code uses, for the plugin and for a directly configured server (#330).
- `slm upgrade-hosts` and the once-per-version step now keep Claude Code's SLM skills, advisors and `/slm-loop` current when SLM is set up without the plugin. Before, only the hooks were refreshed, and the report said "already current" while the skills were older. Files SLM wrote and you never changed are refreshed; a file you edited is kept and named; a skill you removed is not put back; anything linked from outside `~/.claude` is left alone. Advisors are installed with the tool names a directly configured server needs (#333).
- `slm upgrade-hosts` no longer stops with an error when Claude Code uses SLM's plugin (#335).
- Auto-start now asks the installed service (launchd, systemd or Task Scheduler) to start SLM, so one daemon runs with the service's own settings. A daemon started directly no longer inherits the settings of the app that started it. A daemon started outside the service hands over to the service's daemon when the service starts, and `slm doctor` reports a daemon the service does not own. On macOS the service's state is now read correctly, which also lets `slm serve uninstall` unload a running service again. When the service starts nothing, auto-start falls back to a direct start and says which service needs `slm serve install` (#332).
- The pictures-and-documents skill, the Codex rules and the guides now say what the code does: the feature is on by default, sets itself up on a computer with 16 GB of memory or more, and is one click below that, never refused (#331).
- Test fixtures and docstrings use fictional names (#341).

### Changed

- The README links SLM's listing in Awesome AI Agents (#334).
- Test budgets that a slow CI runner could exhaust were raised (#329).

### Known issues

- Auto-start can reload a service while `slm serve uninstall` is removing it (#337).
- Hand-over ignores a second service installed for the same data folder on another port (#338).
- On Linux distributions that ship a user-wide service drop-in, the installed service is not recognised (#339).
- Deleting a memory that a backup already holds removes it, but the API answers "busy, retry" until that backup is gone (#342). This predates 4.2.32.

## [4.2.31] — Hooks that fit their time limits and find SLM's tools

A small release of three fixes found on a real Mac the day after 4.2.30. Nothing changes in the store, and there is nothing to run.

### Fixed

- The memory check before a web search no longer times out. Claude Code stops a hook after 5 seconds, and this one could take 6: it waited up to 3 seconds for SLM's fast recall, then ran a second, slower recall with its own 3 seconds. In one day of Claude Code sessions it was 42 of 50 hook timeouts, each shown as a hook failure notice. The whole hook now ends within 4 seconds, and the slower recall runs only when the fast one cannot answer. Measured on a 45,000-memory store, it now takes 1.3 to 2.8 seconds.
- The same hook no longer replaces "nothing relevant" with weak matches. The fast recall shows only memories the answer check supports, as the per-prompt hook does; when it found nothing relevant, the hook used to run the slower recall and add up to 3,000 characters of loosely related memories to the agent's context. That answer now stands.
- SLM's hints work when SLM comes from the Claude Code plugin. There its tools are named `mcp__plugin_superlocalmemory_superlocalmemory__<tool>`, but the session-start hint asked for `mcp__superlocalmemory__session_init` by exact name, which a plugin-only install does not have, so the agent could not load the tool. The hints now search for `superlocalmemory session_init`, which finds it under either name, and the optional session gate lets both names through.
- `slm doctor` and `slm upgrade-hosts` print a Codex plugin update that works. `codex plugin marketplace add` keeps an existing copy of the marketplace, so on its own it installed the old plugin again; the commands now include `codex plugin marketplace upgrade qualixar`.

## [4.2.30] — Measurement, a trust layer, disputes and imports

This release adds a way to measure whether memory helps the agents that use it, a layer that records where each memory came from, disputes between memories that say different things, a judge ladder with audits, a living wiki, importing from other apps, picture and document models that set themselves up, and one kill switch that turns all of it off. Everything new is on by default.

The store moves from schema 68 to schema 85. All seventeen migrations (M069 to M085) only add tables, columns and indexes, plus a few data steps with undo records, and every update that changes the store first takes a verified restore point. The migrations run by themselves the first time the new version starts; there is nothing to run. On a copy of a 45,286-memory store the whole upgrade took about 37 seconds, 35 of them the safety copy, and every memory was still there afterwards. A 4.2.19 or older build refuses to open a store stamped 85, with the message that the installation is too old for the database. To go back, run `slm db prepare-downgrade` first: it takes a verified copy, stamps the store back to schema 51, and leaves the new tables in place, where an older build ignores them. Memories saved by the older build in the meantime carry none of the new records.

Everything new in this release is on by default, and each part has its own off switch (`slm flags set <flag> off`, or `SLM_FEATURE_<FLAG>=off`). The parts that act on your memories only act once they have the evidence they need: until then they watch and report, as each entry below says. Four of them measure. SLM writes a receipt each time it hands memories to an agent (ids, rank, score, never text), compares an agent's reply with the memories it was given to see which were used, leaves out one eligible memory or one retrieval channel in about 1 in 10 session starts, and swaps two neighbouring results in about 1 in 20 of an agent's explicit recalls. All of it stays on your computer. `slm measurement off` turns off the withholding, the swaps and the usage check, `slm measurement off --receipts` turns the receipts off too, and the dashboard has the same switch under Settings, "Help SLM measure what works". The notice that says this is printed on the first terminal run after an upgrade and at npm install.

The kill switch is `slm flags kill on`, or `SLM_4230_OFF=1` in the daemon's environment. It stops every 4.2.30 background pass and makes reads ignore slots, source leases, disputes and taint, so SLM reads your store the way it did before this release, without a downgrade. It does not bring back memories that 4.2.30 already retired (`slm flags rollback-retirements` does that), and it does not change the schema.

### Added

- Per-prompt memory. The UserPromptSubmit hook (`slm hook auto_recall`, registered in the Claude Code family of plugins, Codex, Antigravity and Muse) asks memory before the agent answers, but only when the prompt needs it. Fixed rules skip acknowledgements, greetings, arithmetic, translation requests and slash commands. Of the rest, a prompt is skipped only below a threshold that is set from your own logged prompts so that at most 10% of the prompts that needed memory are skipped, and until enough prompts have a known outcome the score skips nothing. A memory the conversation already received is never shown again, and a hook that cannot answer within its budget adds nothing. On by default (`delivery.need_gate`); `shadow` still injects memories on every prompt the fixed rules let through.
- Cues. A memory can be saved with cues (`remember(cues=[...])`, `slm remember --cue`): a file path pattern, a tool and command text, an error text, a repository name or a date. The memory comes back right before or after the matching step, at most once per conversation and at most five per step. Editing a file that memories were saved from also warns that those memories may be out of date. `slm cues list` shows them.
- Every recall result says why it came back: which channels found it, whether the answer check judged it supported, weak or related, whether it is current, disputed or from a source that changed, and how long ago it was saved. A memory enters an agent's context in whole sentences, any cut is marked, and a remembered opinion is labelled as a view someone stated and not as a checked fact.
- A session start chosen for the project the agent is in: the repository and branch, this project's memories, its recent session summaries that say more than a date, its open disputes and the files that changed. It never pulls in another project's memories. `slm session-context` takes `--project-dir`.
- Memory Health, `slm health --memory` (also `GET /api/outcomes/health`, MCP `health(memory=true)` and a dashboard card). It reports deliveries, how often each memory is used with a range, the measured effect of including a memory or a retrieval channel with fixed and anytime-valid intervals, the state of every judge certificate, whether each learner is still learning, and what the harm gate sees. The harm gate only reports; it never removes a memory from what an agent sees. A claim needs at least 20 sessions in each arm.
- Learning from use. The ranker now retrains in the background on labels from what agents used, weighted by the logged probability of each delivery, and it can reach live recall only after an offline test on held-out deliveries shows a lower bound above zero. Ranking itself stays off unless `SLM_RANKING` is set. Co-retrieval links now learn from agents' recalls as well as from the dashboard, the bandit settles each play from whether a memory it surfaced was used, and workflow patterns are mined in shadow. Cross-project transfer is retired on purpose, because it would carry one workspace's preferences into another.
- Where a memory came from. Every memory records how it arrived and is classed from `user_direct` down to `model_generated`. A memory saved before your store took 4.2.30 is `legacy` and is trusted exactly as it was before, decided by its date; a memory saved later with no origin record is `unknown` and is still shown, but cannot become an instruction by itself. Its taint is the lowest class among it and everything it was built from. Nothing replaces a memory automatically unless the newer one is at least as trusted, and a mismatch opens a dispute instead. `slm why FACT_ID`, `fetch(why=true)` and `GET /api/trust/why/{id}` explain one memory: its origin, signature, disputes, source state and the last times it was shown to an agent, with the reason.
- A minimal instruction firewall, on by default. It never hides anything from SLM: every memory, whoever or whatever saved it (an agent, a hook, a bounded loop, an import), reaches recall, session start and cues, as in 4.2.19, so learning is never blocked. The one thing it does: text from a web page, a tool's output, another agent's message, an imported file or a model's rewrite cannot by itself become an instruction (a pin, a standing rule or decision, or a core block) until one explicit, recorded promotion (`slm trust promote`, `core_memory(action="promote")`, `POST /api/trust/promote/{id}` or the dashboard card "Held back from instructions"), which `slm trust withdraw` takes back. Your own words, an agent's own words and everything saved before the upgrade can be instructions directly, so a rule an agent saves works at once.
- The secret screen, on by default. Every door that saves text replaces anything shaped like a credential with a typed placeholder such as `[REDACTED:GITHUB:ab12]` before it is stored. The original is kept nowhere, and a save is refused if the screen cannot run. It matches known key formats and long random-looking tokens, not sentences such as "the password is hunter2"; public material (SSH public keys, public certificates, SRI hashes) is left as it is.
- Signed memories, on by default. The daemon signs each memory with a key from your operating system's keychain and makes each new audit-chain link an HMAC under the same key. This detects a memory changed by something that has your files but not your login session, such as a synced copy or a disk image; it does not stop a process running as you. There is never a key file. On macOS the keychain may ask once to allow access, for example after Python itself is upgraded; SLM never waits for it: it starts normally and signing begins once the keychain answers. When the computer has no keychain to ask (for example a session without a login keychain), SLM does not ask at all and says signing is unavailable. `slm signing status` and `slm doctor --truth` report modified or unsigned memories by id, and `slm signing resign` signs again after a lost key.
- Agents decide, and every decision is recorded and can be undone. Any caller (an agent through MCP, CLI or HTTP, a script, or a person on the dashboard) can settle a dispute, release a held memory, give a blind audit label, apply or roll back a set of proposed changes, start an import, change the kill switch and sign again. Each is recorded with who, which channel and when in a decision log (M084), listed on the dashboard under "Recent decisions by your agents" with an Undo button, and undone through `POST /api/decisions/{id}/undo`. The one exception is `slm signing resign`, which is recorded but has no undo. The channel comes from the connection, never from a parameter, and a caller on another machine keeps its API-key role. The one thing that stays with the owner is consent to send memory text off the machine (`slm consent`).
- Explicit slots and disputes in recall. `remember(slot="subject/relation", slot_value="...")` states the current value of one thing. The same value later is a restatement, and a different one opens a dispute. A recall result whose slot is disputed carries both sides, newest first, with the other side's text and a stated next action, and `list_disputes` and `settle_dispute` (MCP), `slm disputes` and the dashboard card "Needs your answer" settle it. A stale dispute is closed and reported, never applied. On by default (`truth.slots`, which also covers the source leases below). A settled dispute is filed through the correction ledger (`truth.slots.auto_apply`) and can be rolled back.
- Source leases. A memory saved with `source_file` (MCP, CLI, HTTP, and documents saved from a local path) records the file's fingerprint, and recall marks the result when the file changed or went missing, using one `stat` and never a write.
- Judges and audits, on by default. Typed questions (does the newer memory replace the older one, are these duplicates, may this be admitted, and three more) go through rules, then the on-device Laya judge, then the online Jev judge, each answer receipted. A judge acts on a memory only when blind audit labels support it at a stated error rate and confidence: with the defaults (0.05 to retire, 0.01 to close, confidence 0.95) a judge needs 73 clean labels before it can retire anything. Certificates are voided when labels or drift stop supporting them. `slm audit` and the dashboard card "Help it get things right" ask the questions without showing the judge's answer, and `slm consent give judge_ladder_hosted` is the owner's yes before any pair of memories goes to Jev. Jev is asked one pair per request, because its batched answers moved with order and partners. Until a judge holds a certificate it only watches, and nothing leaves your computer until the owner says yes.
- Proposals and the living wiki. Changes to derived text are made as sets of proposals, with the earlier version of every overwritten summary, profile or page kept, and `slm proposals rollback` puts a set back exactly. `slm wiki` compiles pages (current state, a family of decisions, a topic) in which every sentence is a word-for-word piece of a memory it cites or a fixed template, re-checked on every read, with the count of withheld sentences on each page. Pages are written as Markdown into the `wiki` folder of your SLM data folder (or `SLM_WIKI_DIR`) and your edits are read back as proposals, never as writes, and a deleted line forgets nothing. In the background, `compiler.dream` queues page and duplicate-merge proposals for review at most every six hours and applies nothing.
- Importing. `slm import preview|run|status|cancel|undo|list` (and the dashboard card "Bring your memories from another app") brings in ChatGPT and Claude exports, Mem0, Letta `.af` files, OKF folders and plain Markdown such as `AGENTS.md` and `CLAUDE.md`. A preview says what a file holds and saves nothing, a run is a cancellable background job that yields to recalls, and one Undo removes everything that run saved. Imported memories get the origin `imported_file`, a low class, never overwrite what you remember, and a contradiction opens a dispute instead of moving a value. An upload through the dashboard is capped at 64 MB. On by default. Letta's archival memory is not in an `.af` file and cannot be imported.
- Pictures and documents set themselves up. On a computer with 16 GB of memory or more, once SLM is running and idle, it downloads and sets up images and documents (about 1.5 GB of model plus its Python packages) and then the two optional models, about 3.9 GB in all, without asking, one download at a time, and never while the machine is short of memory: `media.captions` writes a short description of each picture, labelled as written by a model (a 0.5 GB download), and `media.document_pack` reads scanned pages with PaddleOCR-VL, with the standard reader as the fallback (1.9 GB). `media.regions` keeps the page and place each piece of read text came from. A failed download is tried again later, waiting longer each time. Anything you or an agent turned off stays off. Below 16 GB it is one click (`slm media enable`, `slm media pack enable` or the dashboard), with a note that it may be slow; it is no longer refused. `slm media status` and `slm media pack status` say how far it is in plain words. Both models were run on a copy of a real store: a caption takes a few seconds and the caption worker needs about 3.2 GB; reading one A4 page takes about 2 to 3 minutes on a busy CPU and about 6 GB, so it runs only in the background page jobs.
- `slm doctor --truth` checks the store's invariants read-only, including that every memory change names a certificate or a recorded decision, and the dashboard's Truth checks and Trust overview cards say the results in plain words.
- The kill switch is on every surface: `slm flags kill on|off`, `slm flags rollback-retirements [--dry-run]`, `POST /api/flags/kill`, the Settings card "Turn off everything new in 4.2.30", and `kill_switch` in MCP `get_status` and `health`. Turning it on or off is itself a recorded decision. `slm flags rollback-retirements` says first how many memories would come back, touches only retirements the truth layer made, and works with the switch on or off.
- Hooks reach people who upgrade. The new per-prompt (`auto_recall`) and cue hooks are added by themselves: once per version, after it starts, SLM replaces only its own entries in the Codex hooks file, and in the Claude Code `settings.json` when SLM's hooks were installed there rather than through the SLM plugin, and adds the missing ones. Where the SLM plugin is installed, the plugin carries the hooks and `settings.json` is left exactly as it is. Every other hook, key and setting in those files stays exactly as it was, a backup (`<file>.bak-slm-4.2.30`) is written before the first change, and a file without SLM's hooks is never touched. `slm upgrade-hosts --apply` does the same on demand, `slm doctor` says per host whether SLM's hooks are current, and for hosts whose hooks come in a plugin (the Claude Code and Codex plugins, Hermes, Antigravity, Muse) both print the exact update command. `SLM_NO_HOOK_UPGRADE=1` turns the automatic step off.
- New settings: `SLM_4230_OFF`, `SLM_NO_HOOK_UPGRADE=1`, `SLM_NO_AUTO_DOWNLOAD=1` (no automatic model download on this computer), `SLM_FEATURE_<FLAG>` (for example `SLM_FEATURE_OUTCOMES_HOLDOUT=off`, which overrides `features.json`), `SLM_HOOK_RECALL_WORKERS` and `SLM_WIKI_DIR`. `slm flags` lists every flag and its state. The plugins' skills, agents and rules are updated for all of this and rebuilt for every host.

### Changed

- Recall now always respects `limit`. Until now a query containing a bare word such as "all" ("all passed", "in all") was read as an aggregation question and returned 36 to 86 results for `limit=10`. A bare "all", "every", "different", "many", "several", "multiple" or "various" is no longer an aggregation intent unless a question or an instruction opens the query, and "at all", "in all" and "after all" never are. A caller that wants a wide answer now passes a larger `limit`.
- Per-prompt recall is about twice as fast. On a copy of a 43,888-memory store, one session's per-prompt hook went from a median of 1.27 s to 0.54 s (95th percentile 2.28 s to 1.16 s); four sessions at once, measured in one process, went from a median of 3.74 s to 1.63 s. The recall queue now wakes its consumer at once instead of polling, the daemon serves two sessions at a time (`SLM_HOOK_RECALL_WORKERS`, 1 to 4), and the erasure check in community context went from 88 ms to 3 to 6 ms. Idle recall already met its targets (median 617 ms before, 598 ms after on a quiet machine). Against a same-day control, rank 1 and the top 10 are identical for 188 of 188 golden queries outside the `limit` change above. On a real 45,295-memory store after the upgrade (19 Nov, machine idle), an agent's recall took a median of 0.98 s against 2.20 to 2.39 s for 4.2.19 the same day, and the hook-style recall 0.53 s.
- Every recall result carries a new `why` block, and results carry dispute, source and origin notes. A client that validates results against a fixed schema will see the new keys. With the kill switch on they are absent.
- Every 4.2.30 feature defaults to on, as described above. Deliveries that answered a recall (pulls) older than 180 days are removed together with their receipts, except those with a logged swap; randomised deliveries are kept for good.
- Memories retired by an applied correction now carry the time they stopped being true, with the source of that time recorded, and rolling the correction back restores the earlier value exactly. Existing retirements are backfilled with an undo record.
- `list_disputes` is in the `full`, `power` and `whole` MCP profiles and not in `core`, which keeps the core set under the 40-tool ceiling of the shipped Cursor config. `settle_dispute` stays in `core`.
- The Codex hook installer now replaces SLM's own entries instead of skipping an event that already has one, so changed settings (the prompt hook's timeout, 5 to 7 seconds) reach existing installs; one prompt still makes one recall.
- Images and documents no longer need a restart after they are turned on: the dashboard shows them as on at once. The picture worker is released after 2 idle minutes instead of 30, and the reranker is not reloaded or swapped while the machine is short of memory.

### Fixed

- Failed saves that no retry could clear (#325). A save whose embeddings were written a moment after it was recorded as "incomplete derivation stages: embeddings", and a retry never looked again, so it failed every time. A save one of whose facts was archived later failed with "external projection facts are missing" for the same reason: the archived fact was counted as lost. A retry now reads the embeddings again and treats archived or erased facts as retired. A fact that is really gone, or that sits in another profile, still fails. After the upgrade SLM retries these saves by itself in the background: up to 20 every five minutes, each one once per version, and never while the kill switch is on. On the author's store, one save that had failed ten times cleared on its first retry.
- A laptop could hang with its swap full while SLM held a 3.3 GB picture worker and a 2 GB reranker that its own memory budget never weighed against the machine. SLM now reads the operating system's memory pressure (macOS) or the available memory, and releases one loaded model per health check, picture worker first and then the reranker, never the embedder. All three workers now exit at once on SIGTERM.

### Security

- Text from a web page, a tool's output, another agent's message, an imported file or a model's rewrite cannot become a pin, a rule, a decision or a core block by itself, and a lower-origin memory cannot retire a higher-origin one. Origin fails closed: a save with no positive evidence of its door is classed `agent_inferred`.
- Credentials are stored only as typed placeholders across every save door, the hook spool and the fields of a save that are stored outside its text (a slot, a slot value, a cue).
- A removed signature is noticed: signing keeps a mark of the highest memory it has signed, and the keyed audit chain makes a relabelling attack fail. Both are tamper evidence for a copy of your files, not protection against a process running as you.
- New API routes sit behind the existing role checks: the measurement route sits behind the consent-route gate, the route for the background judges' consent behind the owner or admin gate, `/api/whatsnew/state` is behind the company-mode read gate, remote callers cannot open the detail of a hidden memory, only a caller on this computer can name a file path, and the new MCP arguments are classified for remote profile binding.
- Pack models are loaded from a local folder only, `trust_remote_code` is never set, and a picture description is stored with the origin `model_generated`.

## [4.2.19] — Merge an evidence bundle into a profile that has memories

One new option for moving memories between machines. No data migration: the
store stays at schema 68, so 4.2.18 and 4.2.19 can open each other's stores.

### Added

- `slm evidence import <bundle> --merge` adds a bundle to a profile that
  already has memories, for example one exported on another machine. Rows the
  profile already has are kept exactly as they are, so merging the same bundle
  twice changes nothing. Without `--execute` it previews the exact counts and
  writes nothing; with `--execute` it needs `--rollback-dir` and writes the
  profile's current state there first. If an id in the bundle belongs to a
  different profile, the merge stops before writing. Entities are not combined
  across machines. Restart the daemon afterwards so it loads the new memories
  and computes their embeddings (#322).

### Fixed

- `slm evidence export` could write a bundle that `slm evidence verify` then
  rejected. A memory edited after it was saved (by a correction, a supersede or
  an update) kept a record pointing at its old text, and export trusted it.
  Export now uses that record only when it still matches, searches the source
  otherwise, and reports the link as unresolved when the text is no longer
  there. On a real store of 43,000 memories, 24 such memories made the export
  invalid; it now verifies (#322).
- `slm evidence rebuild` wrote keyword-index rows with a different tokenizer
  from the live index, keeping common words such as "the", and wrote a row for
  memories with no words. It now writes exactly the rows a normal save writes.

## [4.2.18] — Windows service install and health checks; imports that finish

Fixes reported from a Windows install in #319, batched into one release. No
data migration: the store stays at schema 68, so 4.2.17 and 4.2.18 can open
each other's stores. One new optional setting, `SLM_DAEMON_HEALTH_PROBE_S`.

### Fixed

- Windows: a ready daemon that was busy but alive was reported as unavailable,
  because its `/health` check got 0.5 seconds. That short wait is meant only for
  a port nobody is listening on, which Windows is slow to refuse. A ready daemon
  whose process is alive now gets the same 2 seconds as on macOS and Linux, and
  `SLM_DAEMON_HEALTH_PROBE_S` (0.25 to 10 seconds) sets it on any platform. On
  Windows a short connect is tried first, so a port nobody is listening on is
  still reported within half a second. A starting daemon still gets the short
  check (#319).
- Windows: `slm serve install` could not install the service. Its safety check
  compared the file's ctime, which CPython can report differently through a path
  and through an open handle for the same unchanged file, so every install
  refused its own new wrapper. On Windows the check no longer uses ctime. The
  file is still pinned by its SHA-256 and held open against writes and deletes,
  so the check is no weaker. A failed install or uninstall now exits with code 1
  instead of 0, and the reason is printed instead of only "Check logs" (#319).
- A memory with no searchable words (for example a Markdown divider of 99
  hyphens) left a keyword-index obligation that failed verification forever,
  because the keyword index rightly skips text with no words. Such a memory no
  longer owes a keyword-index entry, and stale keyword tokens of a memory edited
  down to no words are removed. Obligations already stuck this way clear on
  their next automatic retry (#319).
- Importing a saved conversation that quotes agent-harness notices (a
  `<task-notification>` block) stopped part-way, because the filter for prompt
  machinery treated quoted history in a file you chose to import as machinery.
  Folder and document imports now keep that text as untrusted source text.
  Automatic capture still refuses it, and prompt templates are still refused
  from every source (#319).
- A refused save now says why. The admission journal records the reason (for
  example `COMMAND_REJECTED:ingest_gate:prompt_template`) instead of a bare
  code, and the folder report names it along with the part where the file
  stopped (`at part 61/821`) (#319).
- A file refused under the old rule could never finish, even after the rule was
  fixed. A refusal is stored under its idempotency key, and a folder retry
  re-sends the same keys so that parts already saved are not saved twice. A
  refusal recorded before this release (with no reason) is now judged once more
  when the same request arrives, so the next scan finishes the file without
  duplicating the parts already saved (#319).

- The Claude Code Stop hook saved its session summary without a session id: it
  read only the `CLAUDE_SESSION_ID` environment variable, while Claude Code sends
  the id in the hook payload. A session-summary lookup for the live session
  therefore found nothing. The hook now reads the payload first and falls back
  to the variable (#319).

### Security

- NLTK (pulled in by LLMLingua) is pinned to 3.10.4, which fixes nine advisories
  against 3.10.3, including the one the dependency audit had been ignoring
  because no fix existed. The audit now has no exceptions. SuperLocalMemory
  never called the affected NLTK APIs.

### Added

- A Windows CI lane runs the Windows-specific tests on a real Windows runner on
  every pull request (#319).

## [4.2.17] — Replaced memories leave session start; one command to hide a memory

The last fixes of this cycle, batched into one release. No new settings and no
data migration: the store stays at schema 68, so 4.2.16 and 4.2.17 can open
each other's stores.

### Added

- `slm hide <fact_id>...` keeps memories out of recall answers and session
  starts without deleting or editing them; `slm hide --undo` shows them again.
  Both are stored as your own decision, which the automatic bookkeeping rule
  and every repair leave alone. Until now this needed hand-written SQL.
- Jev can order the memories a session starts with. If you chose Jev as the
  answer check and turned on its reordering (with its consent), the SessionStart
  hook and `session_init` ask Jev once for the order of their memories, against
  your first message or the project. Only the order is used: the answer-check
  verdict is discarded, so a session start never says "that isn't in
  SuperLocalMemory", and nothing is hidden. It waits at most 1.5 seconds and
  keeps the usual order on any failure. With reordering off, a session start
  makes no Jev request and nothing changes.

### Fixed

- A replaced memory no longer stays pinned at session start. When
  `remember(replaces=...)` or a correction retired a fact, recall and pinned
  facts already left it out, but the session-start context (`slm
  session-context`, which the Claude Code and Codex SessionStart hooks print)
  and the Core Memory blocks read the store with their own queries and kept
  showing the old fact under "Core Memory (pinned, high-value)". Both now skip
  retired facts, and a block compiled before its fact was retired is not shown.
  Nothing is deleted: the retired fact stays in history and audit.
- A question that names a version is no longer answered by another version.
  "SLM 4.2.15 release" ranked "SLM 4.2.0 released" and six more other-version
  notes first, because embeddings and the entity graph see 4.2.0 and 4.2.15 as
  the same thing. A result that names only other versions now goes below the
  rest, both before recall cuts to your limit and in the final order. An exact
  match still comes first, and nothing is dropped.
- Recall records which memories it returned again. 3.8.6 made recall
  write-free so it never waits behind `remember`, and the record in
  `fact_access_log` went with it; on one store the last recall row was dated
  26 July 2026. Retention's access clock and the "active decisions" Core Memory
  block read that table, so every recall since then counted as unread: a memory
  you kept recalling still aged as unused, and no new decision reached the
  block. The record is now queued on SLM's background writer, so recall itself
  stays write-free. SLM's own warm-up recalls are not counted.
- `PromptInjector.inject_into_context` ignored its documented `total_budget`
  override; it is now split between soft prompts and memories in the configured
  ratio.
- Cloud backup sync reports the size it uploaded (`size_mb`).

### Changed

- The code base is lint-clean (`ruff check src tests` reports nothing), and CI
  now runs a pinned ruff on every change. Line length is 120.

## [4.2.16] — Session starts without bookkeeping

A small follow-up to 4.2.15. No new settings. One automatic data repair runs
on first start (M068, no command): it only marks machine-written session lines
so they stop being returned as answers. Nothing is deleted or edited.

Upgrade every copy of SuperLocalMemory on a machine together: once 4.2.16 has
opened a store, an older copy refuses to open it and its error lists every copy
it finds. To go back to 4.2.15, run `slm db prepare-downgrade` first.

### Fixed

- **Session-end lines with only git details no longer count as memories.** The
  end-of-session summary that names just the branch and the uncommitted-file
  total ("session ended ... | branch: main | uncommitted: 2 files changed, 0
  insertions(+), 0 deletions(-)") was treated as real content, so these lines
  were returned by recall and shown at session start. They are now bookkeeping
  like the plain "session ended" line, as are the copies made from them ("the
  user's session ended ...", "The session ended on <date>", "<date> is the date
  when the session ended", a bare "2 files changed, ..." line). A summary that
  lists recent commits still counts: that is what "what did I ship last
  session?" needs.
- **Bookkeeping saved before the rule learned its shape is now flagged too.**
  A one-time migration (M068, no command needed) checks the rows already in
  the store against every shape the rule knows, including the agent checkpoint
  and "the session ended" forms added in 4.2.14 and 4.2.15. On one real store
  it flagged 2,030 rows, every one a bare session-end time or git total.
  Nothing is deleted or edited: flagged rows stay in lists and on the
  dashboard and only leave recall answers, and a row you marked yourself is
  never touched.

## [4.2.15] — Clean session starts, patched dependencies

A small follow-up to 4.2.14. No migration, no new settings, nothing to
re-index. The next daily refresh retires stale auto-learned prompts on its own.

### Security

- Raised the floors for four packages SuperLocalMemory pulls in indirectly,
  so clean installs and upgrades both get the patched releases: `filelock`
  4.2.1 or later (via huggingface_hub, torch, transformers), `dnspython` 2.9.0
  or later (via email-validator), `opentelemetry-api` 1.45.1 or later (via
  mcp) and `setuptools` 84.1.0 or later (via torch). SuperLocalMemory does not
  import any of them directly.

### Fixed

- **Old auto-learned prompts were never retired, so sessions kept starting
  with them.** Every daily refresh of the auto-learned "soft prompts" stopped
  with a database error before its clean-up step: it tried to store a category
  the table does not accept. Nothing reported it, so a prompt like "The user's
  preferred technology stack includes: file, session, ended, ..." stayed
  active for months and every session started with it. The refresh now only
  produces categories the store accepts, the clean-up always runs, and old
  prompts are retired on the next refresh.
- **Session start no longer includes tool-usage statistics** ("frequently uses
  Read (6816 times)"). They are still recorded and shown on the dashboard.
- A copied session marker in the form "the session ended <date> <time>" is now
  recognised as bookkeeping, like the other marker forms.

## [4.2.14] — No more hangs on unusual text, repairable old saves, Mode B cost control

Fixes for #310, #308 and #309, and two problems found while working on them.
Every new setting defaults to what 4.2.13 did, so nothing changes until you
choose. No migration. Nothing needs re-indexing: the stored output of every
fixed text matcher is identical.

### Fixed

- **A save or a recall question could hang on one unusual word** (#310). The
  matcher that finds lower-case technical names ("llama3.2", "snake_case")
  backtracked exponentially on a word with a long run of digits followed by
  `-`, `/` or `_`: `img2026100418461234567890-edit` took minutes, and every
  retry of that save hung again. It now runs in milliseconds and returns
  exactly the same names. That was checked on all 48 million strings up to
  length 8 over its alphabet and on every text of a 57,000-text store.
- **Two more slow matchers, found by auditing every pattern after #310.** The
  date-range readers ("from X to Y", "between X and Y") took 29 seconds on a
  save whose text had a long run of spaces, as text copied from a PDF often
  does. They now finish in milliseconds and return the same dates. That was
  checked on 23.5 million strings and on every text of the same real store.
  The trade: a memory over 5,000 characters spends up to about 70 ms more
  reading its dates; shorter text is unaffected.
- **`slm ops repair-saves` repairs the saves the one-time store repair
  missed** (#308). Saves from 4.1.1x builds whose text was blanked with
  `[REDACTED:…]` markers stayed failed forever when they failed after the
  4.1.19 store repair had already run. `repair-saves` now restores them from
  the save itself and re-files them. It uses the same guarded writes the store
  repair used, with a dry run first and a backup before `--apply`. An original
  that looks like it holds a secret, or that the ingest gate rejects, is
  listed for you to review and never restored automatically. The review reason
  "its text was changed after saving" was wrong (no SLM path rewrites a
  memory's text after a save) and now says what is known and what to do.
- **Session start showed sentence fragments as rules, and dropped recall
  results.** Since 4.2.5 every sentence of a memory is also stored as its own
  fact, and each carried the memory's "rule" label, so one seven-sentence rule
  took seven of the ten rule slots, fragments included. Each rule is now one
  entry. When there are more than ten, rules saved in this project come first,
  then the ones this session's recall found relevant, then the newest. Recall
  results always keep their places in `memories`.
- **Session start no longer injects your own prompts and the hooks' markers
  as "Core Memory".** The pinned Core Memory blocks that every Claude Code and
  Codex session starts with were compiled from the most-read, newest and most
  confident facts of any origin. On a real store, 14 of the 15 facts behind
  them were fragments of prompts the auto-capture hook stored ("You need to
  give me a google flow avatar prompt.") or the hooks' own "session ended" and
  "File changed" markers. The blocks are now built only from memories, and
  the behaviour-telemetry block ("time_of_day: hour_21") is no longer
  injected. Captured prompts stay stored and searchable. A block compiled
  before upgrading is held back until its daily recompile.
- **`slm config set` could erase your settings.** On an unreadable
  `config.json` it started from an empty file and wrote that back. It now
  stops and changes nothing, and every write is locked and atomic.
- **A dashboard setting could undo a `slm config set` change.** The daemon
  saved the whole configuration as it was when it started, so changing, say,
  recall depth in the dashboard put back any value the CLI had changed since.
  The dashboard now writes only the setting you changed.
- **The one-time store repair could put a blanked secret back.** On a store
  upgraded from a 4.1.1x build, the repair that runs once at start-up restored
  every `[REDACTED:…]` span from the original save, including one that held a
  real credential. A save whose original looks like it holds a secret is now
  left as it is, in that repair and in `repair-saves`.
- **Profile erase left overtaken correction cases behind**, and restoring a
  snapshot could reopen correction cases you had closed or bring back ones you
  had dismissed. All three are fixed.

### Added

- **Two Mode B/C cost settings** (#309). Each stored fact costs one model call
  for its context sentence and up to five for contradiction checks.
  `slm config set temporal_validator.max_llm_checks 0` keeps only the
  embedding-based check, and `slm config set encoding.context_generation_llm
  false` writes context sentences by rule. Run `slm restart` to apply. Each
  mode keeps its own value. The defaults (5 and true) are 4.2.13's.
- **`slm corrections dismiss`** (#309) closes the correction proposals SLM
  made by itself and nobody reviewed. Filter with `--reason`, `--older-than`
  and `--before`. It shows what it would do first; `--apply` takes a backup.
  Each case can be put back with `slm corrections restore-overtaken`. There is
  deliberately no bulk reject: a rejected case counts as decided, and a decided
  case keeps its facts from ever being deleted.

## [4.2.13] — Lighter ingestion on large stores, fresh graph scores

Three fixes for large stores, from reports on #306 and #304. No migration and
no command to run.

### Fixed

- **Alias keys find their entities** (#306). Facts store entity IDs, and the
  key expander looked each one up as a name, so every lookup missed and no
  alias reached the keyword index. The name lookup also skipped its index and
  scanned every entity: about 3 seconds for 45 lookups on a store with 38,000
  entities. IDs now resolve directly and names use the index.
- **The graph copy gets a fact's edges in one write** (#306). Projecting a
  fact wrote each of its edges in its own database transaction, 40 on average
  and up to 203, which kept the disk busy during ingestion. It is now one write
  per fact.
- **Graph scores are recomputed on large stores** (#304). The memory watchdog
  stopped the graph-metrics helper at 2.5 GB, which a graph of 3.6 million
  edges passes, so PageRank and communities were never refreshed. The helper
  now gets a limit sized to the graph, within the daemon's memory budget.

## [4.2.12] — Large stores answer, purges finish, the mode says where data goes

Fixes for six reports filed after 4.2.11. No migration and no command to run.

### Fixed

- **A slow recall answers instead of saying busy** (#304). On a store of 37,000
  memories every explicit recall ran past its time limit and came back as HTTP
  503 "ask again in 2 seconds", on an idle daemon, and every retry did the same.
  A recall that runs out of time now answers with keyword matches, labelled
  `degraded_lexical` and unchecked. "Busy" is kept for when every slot really is
  taken, the one case where asking again helps.
- **Recall does a third of the vector work** (#304). Three search channels ran
  the same nearest-neighbour search at the same moment on every recall. They
  now share one, and the channel phase stops waiting before the caller gives up.
- **A purge finishes after fast note changes** (#297). Editing or deleting a
  note while its save was still being enriched made that save fail three times
  with "queryable fact profile mismatch or missing fact", and
  `sources remove --purge` refused until the retries ran out. Such a save now
  settles at once and puts nothing back.
- **A custom embedding endpoint keeps the model you chose** (#302). In Modes A
  and B a blank model name was filled with the local model's id and width, which
  an endpoint like Ollama's does not serve, so every embedding call failed.
  Saving such an endpoint without a model name or width is now refused with a
  message saying what to fill in.
- **Modes A and B say when data leaves this computer** (#303). A remote
  embedding endpoint, or a hosted language model in Mode B, was accepted while
  the mode still reported local-only. The dashboard card, the mode status, the
  configuration warnings and the EU AI Act check now follow the configuration.
- **Every MCP tool has a title and all four behaviour hints** (#300), as the
  Claude and ChatGPT directories require. `slm_cache_set` no longer claims to be
  read-only.
- **The web sign-in tells identical connections apart** (#301). After
  reinstalls the connection picker listed several identical entries. Each now
  shows a short ID and its expiry, and an opt-in box removes the older ones for
  that profile and app. Patch by @DannyGi82.

## [4.2.11] — Removed notes stay removed, the graph copy stays in step, edits are recalled

Three fixes for things that looked done but were not. Upgrading runs one
migration (M067, one trigger) and needs no command; a graph copy that already
drifted is rebuilt by the daemon on its own within about ten minutes.

### Fixed

- **Revising, deleting or purging an Obsidian or folder source removes every
  fact it made** (#297). A save is enriched after it returns, and the source
  only knew the first fact, so the later ones stayed in recall. Removal now
  reads the memory's facts again, and an unfinished save counts as pending:
  `remove` and `--purge` refuse instead of reporting success.
- **`--purge` finishes on a store with backups** (#297). A snapshot in
  `backups/` or `pre-migration-snapshots/` cannot be rewritten, so purge kept
  asking you to try again. It now completes, writes the erasure receipt, and
  names the snapshot folders still holding a copy.
- **`injection.enabled false` turns off automatic memory** (#297). The switch
  was saved but read by nothing. It now stops per-prompt hooks, `before_web`,
  the SessionStart context, `session_init` and prestaging. Explicit recall and
  search still work. `slm config set` accepts `injection.enabled` and
  `auto_invoke.enabled`.
- **Graph removal no longer scans every edge** (#296). Removing a fact from
  the Cozo copy took 428 ms at 800k edges; it now takes about 0.1 ms.
- **The Cozo graph copy stays in step with the store** (#296). Edges to
  archived or quarantined facts were put back on every edit, and archive,
  merge and quarantine never reached the copy. Both are fixed, the daemon
  checks the copy each maintenance cycle and rebuilds a drifted profile, and
  `slm db regraph` works while the daemon runs.
- **`slm db scale promote` and `rollback` refuse while the daemon runs.**
- **The daemon keeps answering while a session closes.** Every agent session
  end asked the daemon to summarise the session, and it did so on the thread
  that answers requests, reading every memory in the store and every past
  summary. On a store of 30,000 memories the daemon stopped answering for
  seconds to minutes, many times an hour. Closing now reads only that
  session's memories, off the request thread, and an older session is no
  longer skipped on a store larger than 50,000 memories.
- **A remote MCP call no longer stalls the daemon after a restart.** The MCP
  endpoint inside the daemon built a second memory engine on its first call,
  re-checking every migration on the thread that answers requests. It now uses
  the daemon's own engine.
- **The graph check no longer holds up saves.** It counted the store's
  connections on the connection used for writing; it now reads on its own.
- **Recall returns an applied correction.** 4.2.10 indexed edited memories,
  but recall's source check compared the new text with the text it replaced
  and withheld every edit. An applied correction now counts as your own
  decision; the retired original stays hidden.

### Security

- certifi 2026.10.19 (GHSA-6q48-6c7w-9gw2).

## [4.2.10] — An edited memory can be found again

If you edited a memory (the dashboard's Edit button, the `update_memory` tool
or `slm update`) and applied the correction, a question could no longer find
it. The old text was retired and the new text was saved, but the new text was
never added to the search index, so only exact word matches reached it until
the daemon restarted. Nothing to run after upgrading: the restart that comes
with the upgrade indexes every edit made so far.

### Fixed

- **Applied corrections are indexed right away.** Applying a correction now
  adds the corrected memory to the vector index, the ANN index and BM25, the
  same way `remember` does. A proposal that is still waiting for review stays
  out of search, as before. Saving with `remember`, including `replaces=`, was
  never affected.

## [4.2.9] — Mode B stops keeping your local model busy for nothing

If you run Mode B with Ollama, every saved memory used to cost up to eleven
model calls, most of them wasted. A machine with a steady stream of memories
kept Ollama busy all day, and recalls waited behind it. Nothing to run after
upgrading.

### Fixed

- **Linked memories no longer trigger model calls that were never saved.**
  Each new memory links to up to ten similar older ones, and Mode B asked the
  model to rewrite every one of them. The request never included the new
  memory, and saving the answer always failed without a visible error, so none
  of that work was ever kept (since 3.2.2). Linked memories now get the new
  memory's keyword added, as in Mode A, with no model call.
- **Thinking models answer directly.** SLM never told Ollama to skip a model's
  thinking step, so models that think by default (Gemma 4, Qwen 3) reasoned
  for ~400 tokens before every short answer: about 5 s instead of under 1 s on
  `gemma4:e2b`, and an empty answer when the reply had a length limit. Thinking
  is now off for every SLM request. Set `SLM_OLLAMA_ALLOW_THINK=1` to give the
  model its default back.
- **Memory descriptions from Gemma 4 are kept.** Gemma 4 wraps its answer in a
  code fence, which SLM could not read, so the description fell back to a
  template every time. Fenced answers are now read.
- **`slm provider set ollama --mode b --model <name>` does what it says.**
  Named providers were always saved as Mode C with the preset model: `--mode`
  and `--model` were read only for `custom`. A local provider now defaults to
  Mode B, `--mode` and `--model` are honoured, and an unknown mode is refused.
- **A model or embedder you change stays changed when you switch modes.**
  SLM keeps one settings file per mode. Running `slm mode b` while already in
  Mode B, or switching modes from the dashboard, skipped saving the mode you
  were in, so the next switch could bring back the old model or embedder. The
  mode you leave is now always saved first, from the CLI and the dashboard.
- **Setup recommends the model that tested best.** An installed `gemma4:e2b`
  was put first in the model list and offered as a 7.2 GB download, although
  SLM has not tested it. The list now puts models that kept facts intact in
  SLM's extraction test first, then untested ones, then models the test caught
  inventing details (such as `llama3.2`).

Measured on one Mac with `gemma4:e2b`: a memory's description took 11.7 s and
was discarded; it now takes 2.2 s and is kept. The calls for three linked
memories took 28.7 s; they now take none.

## [4.2.8] — No more lock errors, nothing dropped silently, and your own forgetting settings decide what archives

Upgrading runs a few one-time repairs automatically the first time the daemon
starts. Nothing to run. Every repair keeps an undo record, and `slm doctor`
shows what each one did.

### Automatic on first start

- **Mesh gets its own database file.** Agent-to-agent messages, heartbeats and
  locks move from `memory.db` to `mesh.db`, so mesh traffic can no longer make a
  memory write wait or fail with "database is locked". Mesh settings (peer
  names, mutes, web-app connections, shared state) are kept for good; activity
  older than `mesh.retention_days` (default 7) is cleared, because mesh is live
  coordination, not memory. `mesh.db` is included in backups.
- **Made-up dates are removed.** Before 4.1.6 the extraction step sometimes
  wrote a placeholder date (14 or 15 January 2024, or 15 January 2026) into a fact when it did not
  know the real one. Those dates are removed from the fact and its date record;
  the fact itself stays. A date that also appears in the text the fact came
  from is left alone.
- **Memories archived against your own settings come back.** One maintenance
  pass decided archiving with built-in defaults instead of your `forgetting`
  settings, and an older clock bug archived some memories a day after they were
  saved. Those memories are restored to the zone your settings give them. Never
  restored: anything you deleted, forgot or erased.
- **Leftover search-index rows** from a delete that stopped partway are removed.

### Memory

- **Every part of SLM that can archive a memory now follows your settings.**
  How often a memory is recalled is not, on its own, a reason to archive it. A
  test keeps the archive decisions in agreement.
- **The overnight forgetting pass used the wrong clock** when Ebbinghaus–Langevin
  coupling was turned on, and could archive months-old memories that should have
  stayed warm. Thanks to @kenyonxu (#266).
- **Test strings, placeholder dates and empty facts can no longer be scored as
  "worth keeping".** They stay searchable; they just don't outrank your notes.
- `slm delete --profile <name>` deletes a memory in another profile, and the
  doctor's hidden-memory list names the profile of each row.

### Nothing dropped silently

- **Hook events went missing under load.** The tool-result hook gave the
  database 50 ms and quietly dropped the event when it was busy. Hooks now hand
  events to the daemon, which writes them through its single writer; if the
  daemon is not running, events wait in a small local queue and are written
  later, once. `slm doctor` has a "Hook events" row.
- Learning-store writes that gave up after under a second now wait like every
  other writer.

### Connect more agents

- `slm connect qwen-code`, `kimi-code`, `kimi-cli` and `kiro`.
- The plugin now ships native manifests for Qwen Code and Kimi Code, and an
  Agent Plugins manifest, so it installs as a Kiro power.
- New guide: [OpenCode setup](docs/opencode.md).
- **Codex printed "Ignoring malformed agent role definition" on every run.** SLM's
  Codex agent files used the key `instructions`; Codex reads
  `developer_instructions`. The next `slm upgrade-hosts` rewrites the files SLM
  wrote; files you edited yourself are left alone.
- **MCP registry clients start SLM with `uvx` first.** Apps that install
  servers from the official MCP registry (VS Code, Copilot, Zed) used to run a
  first-time `npx` install that took longer than they wait. `uvx
  superlocalmemory mcp` now works.

### Security

- `mcp` 2.0.0 → 2.2.0 for GHSA-84m7-p3x7-pcfv (medium): stateful
  Streamable-HTTP sessions could pile up. SLM serves stateless by default, so
  only `SLM_MCP_STATEFUL` users were exposed.
- The Claude plugin's launcher no longer exports a variable whose name looked
  like a credential to Anthropic's plugin directory.

### Releases

- A release now publishes itself everywhere: PyPI, npm (trusted publishing),
  the GitHub release, the MCP registry, Open VSX, the Claude plugin repository,
  the DeepSeek Harness bundle and ClawHub, and opens a checklist for the
  listings that need a person. See `docs/release-distribution.md`.

## [4.2.7] — An agent's "I" stays the agent's, and a damaged keyword index no longer stops an upgrade

No migration. Nothing is moved or deleted.

### Memory

- **An agent's own first person was saved as the user's (#265).** Every save
  through the tool interface was extracted as if the user had said it, so an
  agent writing "I prefer short answers" produced the fact "the user prefers
  short answers". A save from an agent now speaks as that agent. The stored
  text never changed; only the derived facts were wrong.
  - `remember`, `slm remember --speaker` and `POST /remember` take an optional
    `speaker`: a name, or `user` when an agent saves the user's own words.
  - `slm repair-speaker` lists memories whose facts were affected (dry run) and,
    with `--yes`, re-derives them. Each repair can be undone with
    `slm review-correction`.
  - Saves from the command line, hooks and the dashboard are unchanged.

### Upgrades

- **A damaged keyword index stopped the daemon from starting (#204).** The
  safety copy taken before a migration reproduced the damage, failed its
  integrity check, and the upgrade stopped there. When the keyword index is the
  only damage, the copy is now taken with that index rebuilt from the stored
  facts, and the log says to run `slm db repair --apply` for the store itself.
  Any other damage still stops the migration.

### Everything else

- A one-time GitHub star request after `slm setup` and your first successful
  recall in a terminal, a link in `slm help` and the dashboard, and a one-time
  note in the VS Code extension. Never in tool output, hooks or `--json`.
- Mesh: under heavy load a heartbeat or registration could lose the race for
  the database and return an error. Mesh writes now retry longer, and a busy
  moment answers "retry shortly" (503) instead of an error trace. No message
  was ever affected.
- The daemon raises its open-file limit at start (macOS gives a launchd
  service only 256). Under load the vector store ran out and a new memory's
  vector copy waited for a restart; it was always findable by keyword.
- Tool counts in the docs: `full` is 58 tools, 5 more while images are on.
- `docs/RELEASE-CHECKLIST.md` lists every registry a release goes to.

## [4.2.6] — The Hermes plugin works on a default install, and every host package meets its directory's rules

No migration. Nothing is moved or deleted.

### Hermes

- **The plugin did nothing on most installs.** Hermes refuses a plugin's MCP
  calls until `config.yaml` grants the server under
  `plugins.entries.superlocalmemory.mcp_allowlist`, and it does not ask for
  that grant; the install guide said it would. The plugin treated the refusal
  like any failure, so recall, session tracking, tool logging and turn capture
  were silently off, and `slm upgrade-hosts` reported Hermes as verified. Now:
  - `slm upgrade-hosts --host hermes --apply` writes the grant (a backup is
    kept; a config with hand-written comments is never rewritten, you are shown
    the line instead);
  - `slm doctor` has a "Hermes plugin access" check;
  - the plugin warns once in Hermes's log with the fix, and `/slm status` leads
    with it;
  - the guide shows the step.
- **`capture_turns: true` kept almost nothing (#263).** Turns went to the
  auto-capture path, which keeps only English sentences about a decision, a bug
  or a preference. Every completed turn is now saved as a memory, in any
  language, with secrets and email addresses redacted first; a retried turn is
  saved once.

Checked on a real Hermes: its hooks (tool logging, turn capture, recall from an
earlier session), 16 skills, the `/slm` commands and 4 agent tools.

### Plugin directories

- **Claude Code:** the plugin passes `claude plugin validate --strict`. It now
  has a README stating what each hook does and where data goes, its licence
  file, and licence and homepage in the manifest. The agent rules no longer sit
  in a root `CLAUDE.md` that Claude Code never loaded; the skills teach them.
- **Cursor and Grok Bot:** the Cursor-format plugin is its own folder,
  `cursor-plugin/`, under the MIT licence (Cursor's marketplace does not accept
  copyleft). It is a launcher for the separately installed engine, which stays
  AGPL-3.0-or-later.
- **VS Code and Antigravity IDE extension:** a new MIT extension,
  `vscode-extension/`, adds SuperLocalMemory's MCP server to the editor
  (VS Code 1.101 or later) when `slm` is installed. It adds nothing when that
  editor's own MCP config already has SuperLocalMemory (VS Code's `mcp.json`,
  Antigravity's `mcp_config.json`), so there is never a second copy. Cursor
  does not support the VS Code MCP provider API the extension uses; in Cursor
  use the Cursor plugin or `slm connect cursor`. The `.vsix` is attached to the GitHub release. (A first build
  left one of its two modules out of the package, so it failed to start in
  VS Code; a test now checks every module it loads is packaged.)
- **Codex:** the plugin carries its icon, logo, privacy and terms links.
- **Official MCP Registry:** `server.json` ships in the repository and moves
  with every release.

### One tool set for every app

- **`slm tools`** shows which MCP tool set your apps get and how many tools
  each set has; **`slm tools set <name>`** changes it for every app at once
  (`slm tools set default` goes back). Restart the apps to see it. An app whose
  own config sets `SLM_MCP_PROFILE` keeps that value.
- The default stays **`full`, 58 tools**: all of memory, SLM-Mesh, optimize and
  loops, under the roughly 100-tool limit some hosts put on all MCP servers
  together. No plugin or extension forces a set any more: the Cursor and Grok
  Bot plugin used to give 19 tools and 6 skills (now the default and all 16
  skills), the Antigravity plugin 70.
- The code-graph and governance skills now tell the agent what to say when
  their tools are not in the current set (`slm tools set code` or `power`).

### New hosts

- **Grok CLI:** `slm connect grok-cli` writes the MCP server into
  `~/.grok/config.toml`, and Grok CLI runs the Claude Code plugin as is
  (`grok plugin install <path>/plugin --trust`): 16 skills, 4 agents and the
  hooks. One hook did not start there, because Grok runs a command that is only
  a quoted path as a file name with the quotes kept; every hook command now
  starts in Grok CLI and Claude Code alike. Grok sends hook data in camelCase
  (`sessionId`, `toolName`); every `slm hook` now reads both spellings, so tool
  outcomes are recorded there too. `slm connect grok-cli` honours `$GROK_HOME`.
- **Muse CLI:** `slm connect muse` writes the MCP server into Muse's
  `settings.json` and keeps every other setting. A file that still has the old
  `mcp_servers` key gets it renamed to `mcpServers` in the same write, since
  Muse ignores every server when both are present. A new `muse-plugin/` brings
  the 16 skills, 4 agents, `/slm-loop` and the hooks: the Claude Code plugin
  without the `allowed-tools` lines Muse rejects and without an MCP launcher,
  and with a session-start hook that answers in JSON (Muse drops output that
  starts with `[`, which the plain-text one does). Its MCP entry is marked
  optional, so Muse never aborts a run because SuperLocalMemory did not start,
  and its agents name the tools the way Muse does (`mcp__superlocalmemory__…`).

- **VS Code's Agents window and GitHub Copilot CLI:** `slm connect copilot-cli`
  writes `~/.copilot/mcp-config.json`, which both read (the Agents window does
  not see servers from editor extensions). `vscode-agent-plugin/`, listed by
  `.github/plugin/marketplace.json` where VS Code looks first, brings the skills
  and agents with a plain `slm mcp` server: the Claude Code plugin's launcher
  uses a shell default VS Code cannot run.
- **OpenClaw:** `slm connect openclaw` adds the server under `mcp.servers` in
  `openclaw.json` and copies 14 skills into `~/.agents/skills`, where OpenClaw
  loads them. A JSON5 file with comments is never rewritten; the command to run
  is printed instead.

### Packaging

- **The npm package would have shipped no Cursor plugin.** It moved to its own
  `cursor-plugin/` folder in this release, and `package.json` still listed only
  the old folders. Both `cursor-plugin/` and `.cursor-plugin/` ship now, and a
  test checks every plugin folder the guide points at.

### Fixes

- **Rolling back the text model could start the picture model's worker**
  (#262). A previous model saved under the picture worker's provider was loaded
  through that worker, which already held its own model; on a small machine the
  rollback stopped for lack of memory. Rollback now loads it under the automatic
  provider. The CLI and the dashboard share this path.

## [4.2.5] — Every sentence you save can be found, and saves no longer hold up the store

No migration. Nothing is moved or deleted.

### Every sentence is findable

- **A long memory kept only a few of its sentences as facts.** A 767-character
  launch note was saved as the whole note plus four facts, its first two
  bullets; asking "Product Hunt license fix" found nothing, because that line
  lived only inside the whole-note fact. Three hard-coded limits of five facts
  per memory overrode the configured ten. The configured limit is back, and
  after extraction every sentence or bullet that no extracted fact already
  holds is kept as a fact of its own, word for word (up to 40 per memory;
  greetings, fragments and markup lines are skipped). Word-for-word text cannot
  misstate what was saved, so it needs no model call.
- **Memories saved before this release can gain the same**, and this is off
  by default. On a 27,700-fact store it adds about 14,800 facts (half again
  the store), and its effect on recall time has not yet been measured on a
  quiet machine, so it is not switched on for everyone. To turn it on, add
  `"encoding": {"coverage_backfill_per_memory": 10}` to `config.json` in the
  data folder and run `slm restart`. It then adds up to ten facts per memory,
  newest first, in small batches that give way to every recall. It only
  touches memories whose full text is already searchable, so nothing becomes
  findable that was not before; anything erased, archived, corrected or held
  for review is left alone. Each added fact is listed in
  `backfill/coverage-backfill.jsonl` in the data folder.

### Saves no longer hold up the store

On a copy of a 27,700-fact store, two steps of every save scanned the whole
store while holding the write lock, so under load other writes waited, mesh
heartbeats failed with "database is locked" and accepted memories retried:

| Step, same store | 4.2.4 | 4.2.5 |
|---|---|---|
| Duplicate check on each save | 1.3-1.7 s (5-30 s under load) | under 1 ms |
| Keeping a scene's member list (1,607 members) | 4.26 s | 16 ms |
| Lock holds over 1.5 s while 52 memories were saved (load 25-53) | 41, longest 5.9 s | 0 |

- A write whose caller has already given up now stops at its deadline and lets
  go of the lock, instead of finishing work that is rolled back anyway.
- The background re-read of upcoming plans reads and classifies outside the
  write lock; it locks only for its own update.

### Fixes

- **`slm doctor` warned about memories saved minutes ago** as "missing from the
  search index". They are indexed in the background, a minute or two behind
  on a busy machine. Memories from the last ten minutes are now reported as
  being indexed; older ones still warn.
- **Repair checks were skipped on a machine up less than half an hour.** "Never
  checked" was stored as 0 and compared with a clock that counts from boot.

## [4.2.4] — Recall in under a second on large memories, with the answer check on every question

A performance release. Nothing is moved or deleted. One data-only migration
(M063) stores blank temporal dates as NULL.

Measured on a real store of 27,000 memories and 16,800 entities, the same 24
questions, through the daemon's recall endpoint:

| | 4.2.3 | 4.2.4 |
|---|---|---|
| Median recall, idle machine | 5.29 s | 0.41 s |
| 90th percentile, idle | 7.02 s | 0.55 s |
| Three agents recalling at once (median / p90) | — | 0.72 s / 0.90 s |
| While the Mode B language model works (median / p90) | — | 2.15 s / 2.92 s |
| Questions whose answer check ran | 0 of 24 | 24 of 24 |

### Fixes

- **The answer check now runs on every question.** It was held to the
  three-second budget while the question itself may run longer, so on a large
  store it was skipped ("budget_exhausted") on nearly every recall, though it
  takes 30-140 ms. It now shares the question's own time.
- **Entity name lookups were rebuilt on almost every recall.** They were kept
  only while nothing at all had been saved, so any save, hook note or access
  count threw them away; on a store with 16,800 entities that cost up to several
  seconds of a recall. They are now kept while the entities themselves are
  unchanged, grow in place when new entities arrive, and are built when the
  service starts instead of inside the first recall.
- **The time-based search never reused its work** on a store holding a blank
  date: one empty date switched its cache off for good. Blank dates are now
  stored as no date (migration M063 cleans the existing ones).
- **Concurrent recalls queued behind each other** in one search layer (the
  associative "Hopfield" layer) on large stores. They now run side by side.
- **The vector store kept a week of history**, one version per saved memory:
  a busy store reached 7,194 versions and 4.1 GB, and every semantic search
  walked them. It now keeps an hour (`SLM_VECTOR_HISTORY_DAYS` still sets it).
  A store that already grew can be shrunk at once with SuperLocalMemory
  stopped: `slm db compact --offline`.

## [4.2.3] — Recall answers on large memories from every agent, hook and harness

A fix release. Nothing is moved or deleted, and no setting changes.

### Fixes

- **A quick look at memory came back empty on large stores.** An agent's
  `recall` at `depth=0` (the cheap one-line glance the tool suggests starting
  with) was treated like the prompt hook and given its three-second limit. On a
  store where full recall takes about 2.5 seconds (27,000 memories), it timed
  out and returned nothing, with every search channel marked "timeout". A
  glance is now a question like any other and waits for the full answer.
- **`session_init` lost its search on large stores.** The first call every
  agent makes loaded only pinned rules: its search ran under the same short
  limit and timed out. It now gets the full time. It is still never judged by
  the answer check.
- **When the prompt hook ran out of time it injected nothing.** The keyword
  backup only started after the full search was given up, with about 0.2
  seconds left, so it never finished. Now, when a hook's search is still running
  a second before its limit, the keyword backup starts beside it, and whichever
  is ready first answers. The hook still never holds up a prompt longer than
  before. This is the same for every harness (Claude Code, Codex, Cursor,
  Copilot, Antigravity, Hermes).
- **Hermes prefetch gave up before recall answered.** Hermes waits 3 seconds
  for the memory it adds to each turn, but asked for a full recall. It now sends
  its time budget (`budget_s`, a new optional `recall` parameter), and recall
  answers inside it.
- **`prestage_context` always said `recall_error`.** It recalled inside the
  MCP process, which may not; it now recalls through the memory service, as
  `session_init` does.
- **Smaller tool fixes found by an end-to-end run of every MCP tool:**
  `skill_lineage` reports an empty history instead of an error on a store where
  no skill has evolved; `correct_pattern` refuses a pattern that does not exist
  instead of reporting success; `review_correction` no longer tells an agent to
  retry a review the memory service refused (an unknown or settled case).
- **Docs:** the `slm-loop` skill and the MCP tool reference now say what
  `slm_loop_run` needs to finish: an operator-registered check
  (`gate_contract`). A matching memory alone never ends a loop.

## [4.2.2] — Recall never refuses answers it has after a model change, and "What am I working on?" answers from your work

A fix release. Upgrading never moves or deletes memory. Text stays on the model it uses today.

### Fixes

- **Moving text to the newer memory engine could make recall refuse answers it had.**
  Recall decides "this is in your memory" with a check fitted on one text model
  (nomic). After "Upgrade memory engine" (the Settings card, or `slm embedder upgrade`)
  moved text to EmbeddingGemma 2, that check scored correct memories far
  below its bar, and recall said "That isn't in SuperLocalMemory" to questions it
  had answered before. The check is now chosen by the text model in use, and
  SuperLocalMemory no longer moves text to a model the check was not fitted for,
  whichever way it is asked (the Settings card, the embedding picker, the config file,
  the CLI or MCP); only `slm embedder switch --force` does. Measured on the release harness (a synthetic store): with the old check, EmbeddingGemma 2 refused all 203 real questions. A check fitted for it found every real answer on questions it had not seen, but also answered questions with no answer (it refused 69% of made-up questions; nomic refuses 98.5%), so it is not used: text stays on nomic, and Gemma keeps serving pictures and documents.
- **Two models, one memory.** Text is searched with the text model (nomic); if you
  turn on pictures and documents, EmbeddingGemma 2 reads those, and one recall returns
  both. The picture model unloads after 30 minutes unused. "Upgrade memory engine" is
  no longer offered: the Settings card now appears only for a store whose text already
  moved, the npm installer no longer offers it, and `slm embedder upgrade` is hidden.
- **Install, three ways, the same result.** The README now has a prompt to paste into
  any agent (Claude Code, Codex, Cursor, …), and the npm and pip commands. The agent
  setup steps ask the person one question, whether to turn on pictures and documents,
  and `npm install -g superlocalmemory --media` turns them on from the start.
- **If your text already moved,** the Settings card, `slm doctor` (new check
  "Answer check fit") and the MCP `health` tool say so and how to go back: Roll back on the card, or
  `slm embedder rollback`. Your previous vectors are kept, so it takes minutes, and
  the rollback message now says that instead of promising a full re-index.
- **A model switch kept its hub baselines.** Each memory carries a baseline that
  stops a few "close to everything" memories from looking like answers. A switch
  renamed the vector columns, a trigger followed the old column, and the clean-up
  afterwards deleted every baseline (27,236 to 0 on one store). The trigger is now
  re-bound on every switch, a store an earlier switch damaged is repaired by itself,
  and the new model's baselines are measured before the switch finishes.
- **`slm embedder calibrate` works on a real install.** It stopped on two settings
  that only its own tests had (`config.profile_id`, `RetrievalEngine._channels`). It
  is now tested against a real engine, and a test checks every setting it reads
  exists.
- **"What am I working on?" answers from your work.** The newest rows on a busy
  store were the hooks' own bookkeeping ("[project] session ended …",
  "File changed: …", "files: …") and the prompts you typed to an agent, so they
  won a question about the present. Bookkeeping is now recognised in all its shapes,
  flagged when it is saved, and the rows already stored are flagged once on upgrade
  (nothing deleted; they stay listable). Your captured prompts stay searchable but
  rank as requests: below what you and your agents saved, and never as the answer
  to "what am I working on?". Ask "what did I ask for…" and they come back first.

### Upgrading

- The store's schema version moves to 62 (a data repair, no new table). Going back
  to 4.2.1 needs `slm db prepare-downgrade` first, as for earlier releases.

## [4.2.1] — Each person sees only their own workspace, and moving to the newer memory engine finishes

A fix release. Upgrading never moves or deletes memory.

### Security

- **Recall Lab, Memories search and memory chat stay in the signed-in person's
  workspace.** These three dashboard requests checked that a signed-in person could
  read their workspace, then searched the machine's active workspace instead. With
  more than one workspace, someone signed in to one could read another's memories.
  They now search only the workspace that was checked, and a test signs in two people
  in two workspaces and fails if either sees the other's memories. Saved views, the
  REST `/recall` route, MCP and the CLI were not affected.

### Fixes

- **Moving to the newer memory engine no longer stops at a long memory.** A memory
  over 8,000 characters made the EmbeddingGemma 2 worker refuse its batch, and the
  whole re-index stopped. It is now embedded from its start (the model reads about
  that much anyway), the same way the previous engine handled it.
- **Hermes plugin keeps working after an SLM upgrade.** It refused every `/slm`
  command unless SLM was exactly the release it shipped with. It now works with that
  release and every newer one of the same major version, and its message says how to
  move a pinned plugin ([Hermes](docs/hermes.md#upgrade)).
- **Recall Lab:** clicking a result opens the whole memory, not the shortened text.
- **Dashboard:** a source opened from "Ask your memory" opens that memory in the
  Memories tab. Settings no longer comes up blank after moving between panes.
- **Choose folder:** while remote access is on, folders cannot be connected; the page
  now says so next to the button before anyone clicks, instead of after a click below
  the fold.
- **Sign-in:** when every person must sign in (company mode), a signed-out visitor
  gets one sign-in screen instead of panes that never load, and a signed-in person
  sees who they are, their role and workspace, with Sign out. On a personal computer
  nothing changes: the owner never signs in. Governance says so plainly, and the first
  person you add starts as an admin. There is no default account or password.
- **README:** the product film follows the twelve superpowers; the architecture
  diagram is redrawn.

## [4.2.0] — Recall that says "That isn't in SuperLocalMemory", memory that looks after itself, pictures and documents

This release changes what recall does when memory cannot answer, adds a Memory
health service that improves older memories without touching what you wrote,
and lets SLM remember pictures and documents. It also closes a long list of
erasure, access-control and backup gaps. Upgrading never moves or deletes
memory, and an update that changes the store takes a restore point first.

### Many agents at once

- **A question waits for its full answer instead of getting a keyword guess.** When
  several agents ask at once, an agent's recall, `slm recall`, the Recall Lab and
  saved views now wait their turn (up to about twelve seconds) and run the full
  pipeline. If every slot is still busy, they get a plain "SuperLocalMemory is
  answering other questions right now. Ask again in about N seconds" (HTTP 503 with
  `Retry-After`, `code: RECALL_BUSY` over MCP, exit code 75 from the CLI), never a
  stale keyword answer presented as recall. Hooks that run before a prompt keep their
  three-second limit, so typing is never held up. Measured on a 27,000-memory store
  with twelve agents asking at once: twelve full answers in 2.4 to 5.4 seconds, where
  before two of the twelve fell back to keywords.
- **The same question asked twice at once runs once.** Identical recalls in flight
  share one run, and a complete answer is reused for a few seconds while nothing is
  written. Any write (remember, update, delete, forget, a scope change) drops it at
  once, so an agent never reads an answer from before its own write.
- **Background work steps aside for questions.** Local-model extraction and summaries
  in Mode B now wait while a recall is running (never more than twenty seconds), so a
  long generation no longer sits in front of every recall.
- **The dashboard reads once for everyone.** Memory health, totals and the compliance
  pane are computed once and shared for a few seconds between every open dashboard;
  a repeat look answers in milliseconds. The audit trail is opened once, with an
  index for the workspace it is read for.
- **"What am I working on" answers with your newest memories.** A present-tense
  question no longer faces the word-match test (its answer shares no word with it),
  so it stops saying "That isn't in SuperLocalMemory."
- **Dashboard:** a "please wait" bar with the mascot while SLM starts or warms up;
  loading and error messages carry the mascot; the folder dialog comes to the front
  instead of opening behind other windows; Settings rows wrap instead of squeezing a
  label to one letter per line.

### Recall quality

- **Recall says so when nothing supports the question.** Every recall now comes back
  in one of three tiers. *Supported*: at least one memory is strong enough evidence.
  *Closest memories*: nothing supports it, but the question is a real one and a few
  memories are close, so you see up to three, labelled, under "I don't have this
  exactly — here are the closest memories." *Not in memory*: a nonsense question, or
  nothing close, returns no results and the sentence "That isn't in
  SuperLocalMemory." Before this, a nonsense question could still return the nearest
  memories. Each memory is scored on several signals together (meaning, keywords,
  names, rare terms, how the question is phrased, and how often the memory matches
  everything); pinned memories are always returned. The command line and the
  dashboard show the closest memories by default; over MCP and the REST API an agent
  gets them when it asks (`include_related`). It is far better at rejecting nonsense
  than at spotting an on-topic question memory has no answer to, which is what the
  answer check is for ([Recall](docs/recall.md#when-memory-cannot-answer)).
- **`slm recall --show-weak`** (the `show_weak` option on the MCP recall tool, the
  REST API and the dashboard's "Show closest matches") returns the closest weak
  matches when nothing supports the question, each marked weak, with the same
  sentence on top.
- **A recall that runs before SLM is ready says so.** For a few minutes after a start
  the models, probes and memory graph are still loading. Recall then shows the
  keyword finds it has (up to five) under "SuperLocalMemory is still warming up —
  results may be incomplete", and never says the memory is empty. The response
  carries `warming_up` and `status_note` for agents.
- **Layered recall.** `depth` 0 returns ids, the tier and a one-line preview; 1 (the
  default) the full facts; 2 adds the source memory, up to three neighbours from the
  same session, up to three facts about the same entities and the correction that
  replaced it. `max_tokens` is a hard cap that is never exceeded, a new `expand`
  tool drills into one result, and every injected context block is capped too.
  `slm recall --depth 2 --max-tokens 1500`.
- **A recall that matches by keyword alone is no longer written off**, and the
  keyword fallback serves only memories that cover the words you asked with.
  Questions are also rewritten into base forms and known aliases for the keyword
  search; the check that decides whether a memory answers always reads your
  original words, so a rewrite can never make nonsense answer.
- **The on-device answer check (Laya) is installed by default where it can run.** On
  an Apple Silicon Mac, setup installs it (about 1.1 GB) without asking in unattended
  runs, and the first command after an upgrade offers it the same way: it asks in a
  terminal and starts a background install without one. It is independent of the
  operating mode, so Mode A and Mode B both run it entirely on your computer. Opt out
  with `slm setup --no-laya` or `SLM_SKIP_LAYA=1`; answering no once is remembered. It is
  never installed on other hardware, over an install you already have, or when you chose
  Off or the online check. The check has its own time budget, so a slow check can no
  longer eat the recall ceiling. The online option (Jev) stays off until you choose it
  and tick its consent.
- **Local checks are calibrated in the background**, with visible progress and a
  cancel button, and a new calibration is rejected if it does worse than the
  current one on held-out questions.
- **Recall stays fast while you write.** A save no longer forces the whole graph
  to rebuild on the next recall: the cached graph follows writes, deletes and
  erasures, and full rebuilds run in the background. On a 26,000-fact store with
  a write every 2 seconds, p95 recall fell from 4.3 s to 0.94 s and peak memory
  from up to 1.7 GB to about 260 MB. Large stores get new recall indexes, and
  recall waits are bounded all the way through the HTTP layer.
- **Entity matching is exact.** A name matches exactly, then after
  normalisation, then with one typo in one word. It never merges different
  numbers or versions, never chains near-miss names into an unrelated person or
  project, and timestamps, hashes, paths, status words and sentence fragments
  are no longer saved as people or projects. `slm db repair-entities` previews,
  applies (after a backup, with an undo record) and undoes the clean-up of links
  left by the older rules.
- **Saving is checked against what you wrote.** Every statement SLM extracts is
  checked against its source before it is stored: no added names, numbers or
  dates, no flipped negation. The original note is always kept. Quoted speech is
  never rewritten, relative dates ("last Tuesday") resolve against the memory's
  own date, and saving the same text twice adds no row.
- **The learning loop learns from real outcomes.** One query id runs from recall
  to the reward, and each outcome settles exactly one recall, across restarts.
  `slm outcome success|partial|failure <fact_id>...` tells SLM whether the
  memories a recall gave you helped; MCP, the REST API, the dashboard and the
  command share one writer. Health shows "Not demonstrated" until an outcome has
  settled.
- **Upgrade memory engine** (preview, opt-in): `slm embedder upgrade` or the
  Settings card re-reads memories with the one-model engine in the background,
  with recall working throughout and one-click rollback.
- **Quantized retrieval is used when configured**, the status says when a tier is
  degraded, and damaged or older sketches are repaired by `slm quantize` instead
  of hiding the memory from search.

### Memory health

- **A Memory health card** in the dashboard shows what SLM can improve in older
  memories and what it is doing about it. A background worker runs only when the
  computer is idle and **only adds**: it fills in missing observation and event
  dates, names of people and tools, tags, a project and a kind on older memories,
  and never edits the text you saved or replaces a value you set. It stops when you
  are working and when memory is tight ([Memory health](docs/memory-health.md)).
- **Stubs are marked, not hidden.** A memory that is only a label and an id
  (for example a session receipt) carries a **stub** badge in lists and counts.
  Only recall leaves stubs out of its answers.
- **Anything that deletes or moves something waits for your explicit Fix.**
  Repairs that remove junk entity links, re-file hidden memories or repair failed
  saves are offered as a count with a **Fix** button, and every run that changed
  something has an **Undo** that restores exactly what it changed (anything you
  edited since is kept).
- **`slm enrich`** is the command-line side: `status`, `pause`, `resume`,
  `undo`, and `fix entity-links|refile-hidden|repair-saves` (the last has no
  undo, so it takes a safety copy first and says so). `--include-undone`
  applies items from a repair you undid earlier.
- **One safety copy per store**, taken before the first automatic change and
  reused by every later run.
- **`slm doctor`** reports the same state, a **Failed saves** row (it warns when
  saves were given up on after repeated attempts and fails at 50 or more), and
  `slm doctor --refile-hidden` lists memories that were moved out of sight
  although their retention score says to keep them; `--yes` moves exactly those
  back.

### Privacy and erasure

- **Erasing a person leaves no readable copy.** The bytes of the data folder are
  checked after an erasure and everything they found is closed: queued saves,
  the encrypted request journal, the recall queue, caches, reversible
  compression originals, free pages inside the side databases, event previews,
  the vector index itself, the Lance history, the graph's entity nodes, an erased
  picture's backup mirror and the prompt text two logs kept.
- **Erasure says exactly what it did.** `slm gdpr erase --json` reports
  `success: false` for an incomplete erasure, the dashboard lists what was
  removed and what remains, and the stored receipt is written after every step.
  A backup keeps its erasure obligation until it is deleted or re-read clean, and
  a restore replays targeted erasures as well as profile ones.
- **Exporting your data works on a real store.** Export writes plain JSON,
  leaves embeddings out unless you ask (`--include-embeddings`), streams to
  disk, and reports failures instead of "Export started". The full export now
  carries the audit records about you, pictures, documents, folders and jobs,
  and lists what it leaves out under `export_manifest`.
- **Personal data is redacted on every save path** when redaction is on,
  including metadata, tags, keys and events, for pictures as well as text.
- **Mode A says what it is:** "Memories are saved and recalled without a
  language model — nothing leaves this device." The server serves that one
  sentence and the dashboard shows it, and it stays true when the on-device
  answer check is running.

### Access control

- **Company mode checks a role on every change and every data route.** Every
  state-changing route asks for a role before the request body is read, so a
  refusal is 401 or 403, never 422 or 500; with login required, every page of
  data needs a signed-in user. While users are enrolled, the install token or an
  API key alone no longer administers the workspace; use an admin account, or
  `slm team` on the SLM computer (`slm team status`, `slm team policy
  --require-login on|off`, so the owner can never be locked out).
- **Skill approvals and maintenance are scoped to the workspace.** Skill
  evolution keeps each workspace's skills, backups and quarantine apart; an
  approval applies to the workspace it was made in, and installation-wide
  settings need authority over every workspace.
- **Roles and profiles apply to every picture, document, folder and feature
  route.** Reading a file by path, connecting a folder and turning features on
  need the owner or an admin, and SLM's own data folder can never be named.
- **A connected web app cannot see or change what it may not read.** It cannot
  update, delete, pin, replace or give feedback on a memory by id when it may not
  see that memory; it is answered as if the memory did not exist. Pictures saved
  before this release are held back from web apps until they are re-checked in
  the background.
- With `SLM_REQUIRE_CREDENTIALS=1` the dashboard key is no longer handed to other
  programs on the computer; the dashboard asks for it once (`slm token show`).

### Backup and restore

- **A restore is all or nothing.** While it runs, the store is held so no daemon
  can start and write part-way; everything the restore may change is copied
  first, and a failure puts those files back. Only if that put-back also fails
  does `slm backup restore-safety-copy` bring back the safety copy taken after
  the service stopped. The dashboard and the command line say in plain words
  what happened and what to run next.
- **Backups are complete and honest.** Local backups copy picture and PDF
  originals (never the upload-link database), a backup just taken is no longer
  "overdue", and the dashboard export is one archive with every store, the
  originals and a manifest.
- **A damaged keyword index is repaired for good.** On SQLite 3.44.0 to 3.46.0,
  `slm db repair --apply` turns off the setting that damages the index, rebuilds
  it, checks it again and says plainly if it is still damaged. Your memories are
  kept.

### Dashboard

- **Documents & Images** pane with progress, a drop zone, **Find a picture**,
  connected folders and a **Choose folder** button that uses the computer's own
  picker; **Bot messages** tab listing every bot by name with mute, rename and
  retire; a **What's new** card that knows what is already on.
- **Connected apps shows which apps are connected right now**: live MCP
  processes by host with a count, a flag on apps still running older SLM code,
  and a reconnect. Connect, doctor, repair and restart are buttons.
- **Search says why it found nothing.** The Memories search shows the tier's sentence
  ("That isn't in SuperLocalMemory.", the closest memories, or the warming-up note)
  instead of an empty list, and has a **Show closest matches** switch.
- **Answer Check** tab, Settings → Answer check with a test for each option and
  **Calibrate on my store**, and the Memory health card described above.
- Memory guards read real memory use on macOS (physical footprint); the
  resident size under-reported up to 15 times on a busy Mac.

### Pictures and documents

- **Save screenshots, photos and PDFs and find them by describing them.** A
  picture model runs on your computer (EmbeddingGemma 2), OCR reads the text
  inside pictures, and each PDF page is indexed by its picture and its text. No
  generative model looks at your files. Off by default; turn it on from the npm
  installer or upgrader, the dashboard, or `slm media enable`. Pictures live in
  their own database, so your existing memories and embeddings are never
  changed. It needs a computer with 16 GB of memory and downloads about 1.5 GB the
  first time; limits are in `docs/pictures-and-documents.md`.
- `slm media status|disable|gc|repair`; `slm sources add` mirrors **folders and
  Obsidian vaults** read-only (properties, links and canvases kept) and re-reads a
  file as soon as it changes.
- **Recall finds pictures and pages** beside text memories, shows them to local AI
  apps, and counts a picture as evidence only above the model's own similarity
  floor. The generated picture caption stays in the picture's metadata and never
  becomes searchable words or facts.
- **Erasing a memory erases its picture**, and a replaced picture or PDF is
  erased for good at the end of its grace period.
- Pictures and documents work on Linux 64-bit ARM, are refused with a plain
  reason on computers under 16 GB, and the picture tools are stopped before they
  pass their memory cap. The picture model embeds in small passes; its peak fell
  from about 12 GB to under 4 GB on large batches.

### Bots and web apps

- **Bots that talk to each other.** Web apps connected through Web access
  (ChatGPT, Claude on the web, Grok Bot, Muse, Composio) can join SLM-Mesh beside
  the agents on your computer: see peers, send a named bot a message, wait for a
  reply and read shared state. Each app needs two yeses: a box on the approval
  page and a switch on the **Web access** row in Connected apps (or `slm remote
  keys allow <key> mesh`). Messages reach a web app at least once, marked as a
  repeat if it did not acknowledge them.
- **Web apps save real files.** A connected app can ask for a one-time upload
  link: you open it, pick the file, and it streams to your computer through the
  connection gateway, which keeps no copy. A link belongs to the app that asked
  for it, works once and expires in 10 minutes. ChatGPT can hand over an
  attached file directly once its file hosts are on your allowed list.
- **Frameworks and editors.** Google ADK, CrewAI and Semantic Kernel run through
  an isolated engine bridge instead of failing to install next to SLM; Continue,
  OpenCode, Antigravity, VS Code and Gemini CLI setup write each host's current
  schema; and Claude Desktop on Windows is configured in `%APPDATA%\Claude`.
- Every plugin, skill and setup text now teaches this release: a new `slm-media`
  skill, and the mesh, web access, governance and bot skills cover upload links,
  `mesh_wait` and the Connected apps switches. Hermes registers all 16 skills
  and its four advisor tools load again.

### Reliability

- **Windows reads and writes SLM's own files as UTF-8**: the dashboard, the
  answer-check settings and the backup reader no longer depend on the Windows
  code page, so text outside it round-trips.
- Services and ports belong to one install: `slm dashboard`, Health, Settings and
  HTTP setup use the configured port, strict credential settings survive
  auto-start, and a second install gets its own service name. A daemon started
  with `python -m` publishes its ready record, so `stop` no longer waits 90
  seconds.
- `--sync` saves return after enrichment completes, the Python API shares the
  daemon's embedder, failed session opens exit non-zero, and a queued embedding
  upgrade says why it waits. A model refused for lack of memory says so instead
  of "no vector", and an embedding pause explains itself in the model status.
- `npm install` says plainly when the Python it found cannot work (an Intel Mac,
  32-bit Windows, Windows on ARM, 32-bit Linux, Node under Rosetta) and how to
  install a supported one; pip installs on 64-bit ARM Linux.
- `slm doctor` makes at most one short health probe of the daemon, never starts
  it, and prints a full report within a hard deadline instead of hanging.

## [4.1.24] — Connecting ChatGPT, Grok Bot, Muse and dots works the first time

### Added

- **One setup prompt for bots and web apps.** Muse, Grok Bot, ChatGPT and
  ChatGPT dots cannot be connected by a button alone: the connection gives
  them the tools, not the judgment to use them. Paste
  [the setup prompt](docs/web-agents/setup-prompt.md) into a chat with the app
  once it is connected. It asks the app to keep the SuperLocalMemory skill
  permanently, then tests saving and recall, showing the raw tool output at
  each step. A test keeps the skill in it identical to the other copies.
- **Step-by-step guides for each app** in
  [Connect each app](docs/remote-access/hosts.md): ChatGPT (custom MCP server,
  base scopes, a removed plugin's name stays taken), ChatGPT dots, Grok Bot,
  Composio and Muse, with what to do when something goes wrong.

### Changed

- The instructions for web agents now say to report tool results as the tool
  returned them, and never to say a save or recall worked unless a tool
  returned that result.
- The README opens with one centred block: name, tagline, badges, links and
  a picture of the answer check.
- The framework adapter READMEs say which adapters are on PyPI and how to
  install the others, instead of an old version label.

### Fixed

- **Web apps were offered reading only.** The memory server advertised only
  the read permission, so ChatGPT, Grok Bot and other apps never asked to
  save, and the approval page could not offer it. The server now advertises
  reading, saving and session tools; saving and session tools stay unticked on
  the approval page until you tick them. ChatGPT keeps the permissions it
  discovered when a plugin was created: if yours can only read, remove the
  plugin and create it again (the guide shows how). This was fixed on the
  connection gateway on 8 October, so it works with every SLM version.
- **"This sign-in session is no longer valid" after a sign-in that worked.**
  Going back to, refreshing or resubmitting the approval page after it
  finished now says the sign-in already finished and that you can close the
  page.
- **Connected apps listed an app's old approval next to its new one.** When
  an app connects again, the older approval is now marked "Replaced by a newer
  approval" under the current one, with **Remove access**. Nothing is removed
  for you; the older approval keeps working until you remove it.
- The Hermes plugin manifest carries the release version.

## [4.1.23] — Your web apps and bots use the same memory, and it stays on your computer

### Added

- **Web access.** ChatGPT, Claude on the web, Claude Code on the web, Muse,
  Composio and any MCP client that supports remote connections with OAuth can
  use the memory on your computer. Turn it on from the dashboard's new
  **Connected apps** page, sign in with GitHub, and choose per app whether it
  may only read, also save, and use session tools. Your computer keeps one
  outbound link to SLM's connection gateway; there is no port to open and no
  tunnel or Cloudflare account to set up. The memory database never leaves the
  computer, and SLM works fully without Web access. Each connection has a free
  daily allowance of tool calls.
- Web access renews its own credentials while your computer is online. If the
  computer stays offline long enough for access to lapse, the Connected apps
  page warns before it ends and says what to do after. Once the computer has
  been silent for 45 seconds, for example asleep, a web app is told at once that
  it is unavailable. A relayed recall answers inside the relay's time budget,
  and remote answers are compact JSON with host details redacted.
- **Connected apps** lists every app that can reach your memory and removes
  any of them with immediate effect. Memory and local configuration are kept.
- **Instructions for web agents.** `docs/web-agents/` has a full and a short
  instruction block and an Agent Skill folder that tell a connected app when to
  recall, when to say it has no answer, what to save (with kind, tags and an
  idempotency key) and what to do when your computer is asleep or the daily
  allowance is used up. The dashboard copies the short block for you.
- **`slm-web-access` skill** in every editor plugin, so a local agent can help
  you set up Web access and diagnose a connection.
- **`slm db repair` brings the two vector indexes back in line with the
  memories.** It rewrites sqlite-vec rows that no longer match their memory's
  embedding and removes LanceDB rows for memories that are gone, withheld or
  soft-deleted; `slm db integrity` reports both counts.
- **SLM checks your memory store after an upgrade, and Health offers Repair
  now.** A few minutes after the first start of a new version, the store is
  checked in the background; the check only reads. The dashboard's Health page
  lists what it found in plain words, the sidebar marks Health while something
  can be repaired, and **Repair now** saves a full backup copy first, runs the
  same repair as `slm db repair`, and checks again. If the backup copy cannot
  be made, nothing is changed.
- **Every editor plugin ships in the npm package**: Codex, VS Code / Copilot,
  Hermes and Antigravity alongside Claude Code, with all skills, agents and
  rules. `slm codex install` now installs every skill and all four sub-agents.
  [Editor and agent plugins](docs/plugins.md) gives each host's install
  commands.
- **Model advice carries SLM's own measured results**, and a model measured on
  a small sample is ranked conservatively.

### Changed

- The editor plugins' skills, agents and rules were checked against the
  current tools and corrected where they had drifted.

### Fixed

- **4.1.22 could corrupt `memory.db` or lose saves (GitHub #153).** The start-up
  cache read opened and closed `memory.db` inside the daemon. SQLite's locks
  belong to the process, so that close dropped them: another process (a hook,
  `slm mcp`, `slm doctor`) could then delete the WAL under the running daemon,
  which logged "database disk image is malformed" or "disk I/O error" and could
  write stale pages back into the store. The read now runs in a child process.
  Thanks to @MelleKoning for the detailed report and an independent fix (#154).
  **If you run 4.1.22, upgrade.** If `slm doctor` then reports a malformed
  database, list restore points with `slm db restore-points` and go back to the
  newest one with `slm db restore <id>`; then run `slm db integrity`. Upgrading
  is the supported path: migrations are forward-only, so going back to an older
  release needs a backup taken before it.
- On SQLite older than 3.42 (for example Ubuntu 22.04), every start and every
  erasure logged "keyword index secure delete not enabled: SQL logic error".
  That SQLite cannot remove deleted words from the keyword index at once;
  SLM now says so once at info level, and `slm db repair` removes them.
- The "Lance semantic projection diverged from SQLite" warning at every start
  is gone: LanceDB search now covers every tier the canonical search ranks.
- Semantic search on LanceDB now finds cold and archived memories too.
- A rebuilt vector projection leaves out withheld and soft-deleted memories.
- An erasure also blanks the preview of the erased memory in auto-observe
  activity events, and `slm db repair` blanks previews that earlier erasures
  left in activity events.
- A web app's save or recall is never filed under the session of an agent
  running on your computer.
- A second suggestion about the same memory no longer logs a warning on every
  save.
- A memory saved with the same words as another memory is no longer counted as
  repair work that the repair could never do.
- Maintenance never creates an empty database at a path where no store exists.
- The Hermes guide named a release download that was never published; it now
  installs the plugin from the repository. The VS Code guide named a connect
  command that does not exist; it is `slm connect vscode-copilot --here`.
- The laptop link no longer fails at start when two parts read its credential
  at the same time.
- The `remember` tool is declared additive, so clients do not treat saving as a
  destructive action.

### Security

- The remote connector's HTTP clients never follow a redirect, and tests pin
  that the API key cannot be sent to another host.
- Web access grants are narrowed to the scopes you consented to, for one MCP
  resource; client registration keeps no diagnostic records.

## [4.1.22] — Faster recall from the first second, memories that stay findable, deletes you can trust

### Added

- **Filter by exact tags.** `recall`, `search`, `list` and `slm recall/list`
  take a tag filter, over MCP, HTTP and the daemon proxy. A tag filter searches
  inside the tagged memories and says why a result is empty.
- **Switch the embedding model without losing recall.** `slm embedder`
  re-indexes in the background, keeps the previous vectors, gives way to
  recall while it works, resumes after a crash and can roll back.
- **Model recommendations for this computer.** A model catalogue with current
  defaults and each local model's result in SLM's extraction test; the setup
  wizard offers your installed Ollama models, best first, and `slm models` and
  the dashboard suggest installed and recommended models.
- **Every recall says whether its answer was checked**: supported,
  unsupported or unjudged, and why.
- **`slm db integrity` and `slm db repair`** show store health in five parts
  and fix leftover rows, erased words, unfinished deletes and memories that
  lost their searchable fact, with receipts and undo. A repair never brings
  back anything that was erased, deleted or withheld.
- **`slm corrections overtaken`** lists corrections SLM had only proposed
  itself that a delete, replace or edit overtook; `restore-overtaken` puts one
  back.
- Older memories in an upgraded store are classified by kind once, on this
  device, in the background.
- SuperLocalMemory installs as a Cursor-format plugin for Grok Bot, with a
  low-RAM profile for shared bot hosts and two skills for bots sharing one
  computer.

### Changed

- **Recall is about 2.6 times faster, with the same answers.** On a copy of a
  real store, typical recall went from 849 ms to 321 ms (slowest 5%: 1.2 s to
  0.49 s), and on 124 held-out questions from 923 ms to 340 ms (slowest 5%:
  2.0 s to 0.77 s). Every speed change returns the same top ten memories as
  before on all 184 test questions.
- **Fast from the first second after a start, and while you save.** The store
  is read into memory once at start, graph rankings and stored vectors are
  prepared in separate background processes, background work yields to a
  running recall at fine grain, requests no longer open the database to check
  the login setting, and several slow store queries now use indexes. On a
  22,000-memory store with the answer check on, a recall every second and a
  save every half second: recalls slower than 3 s went from 13 of 318 to 7 of
  297, with none in the first minute after a start (3 before), and saves slower
  than 1.5 s from 7 of 56 to 1 of 87.
- **Background enrichment keeps up.** Saved memories finish enrichment while
  you keep recalling, instead of waiting for a quiet moment that never came:
  about six times as many per minute under steady recall.
- **A stated rule answers a yes/no permission question.** "May the agent
  publish without approval?" is answered by a memory that says "Never publish
  until the owner approves", with the same answer-check threshold as before;
  the answer says it came from a rule. A rule about one named thing does not
  answer a general question.
- A memory that says it corrects an earlier one keeps that suggestion when the
  model's check is unsure.
- Local models copy the extraction prompt's example into your memories no
  more, and invent fewer dates and numbers (llama3.2: sources with a fact the
  source did not support went from 36 to 22 of 102; gemma3:4b from 1 to 0;
  qwen2.5:7b 6 before, 7 now).
- A fresh install (and CI) starts in Mode A.
- `slm --json` and MCP tool responses are no longer pretty-printed.

### Fixed

- **A note that looked like an older one no longer loses its searchable fact.**
  Enrichment deleted a new memory's only fact when it resembled another
  memory's, so notes that differed only in a number or a declared kind could
  not be found a moment after saving. `slm db repair` gives existing ones back.
- **A question that mentions a time like "recently" still finds an older
  memory it matches**, instead of returning nothing.
- **A memory you save stays findable while SLM's own guess that it updates an
  older one waits for review.** Approving the guess retires the older memory;
  rejecting it keeps both. In one real store this made 406 saved memories
  findable again; how often the right memory comes first is unchanged.
- **Saves are not refused when the computer briefly stalls**, and a save
  acknowledged just before the service was killed is enriched as soon as it
  restarts.
- **Deleting and erasing.** Erasing a memory removes its words everywhere
  (keyword index, journal, event previews, entity summaries, logs, soft-forget
  copies, vectors kept for a model switch). Erasing a person also erases the
  memories they corrected, and erasing a whole profile no longer stops partway.
  A delete refused at the last moment no longer leaves a memory unfindable.
  Deleting a profile moves its memories to default, still findable, linked and
  correctable.
- A save sees the people and things it just added, so it does not create them
  twice; a cancelled save leaves no trace in recall's lookups.
- A background computation that times out, or whose service was stopped, no
  longer keeps running.
- Two recalls at the same moment are both reranked.
- Measurements like 2004.6 ms are kept as measurements, never turned into
  dates.
- Bounded Loops runs with a node that never ran (an approval or a join) are no
  longer rejected, and a gate verdict must be a real true or false.
- The first memory call after a fresh start waits for SLM to finish starting;
  a tool call no longer waits 60 s when two starts race; stopping a daemon
  stuck in start-up no longer hangs.
- Windows: SLM notices a stopped daemon at once, and Codex and Claude Code
  hooks run SLM's own command.
- Linux hosts with no GPU install CPU-only torch.
- The remote listener closes a connection that floods data before its first
  request; which cached answers get re-checked can no longer be predicted from
  outside this install.
- Plugin listings state the tool counts they really serve; the Hermes plugin
  reaches the new `slm models`, `slm corrections` and `slm embedder` commands.

### Known issues

- On very large stores under heavy saving, a few recalls can still take longer
  than 3 s while the store is busy committing a large write.


## [4.1.21] — Recall that knows your project, and memories that stay findable

### Added

- **Recall knows your project** (#150). Memories saved for the project you are
  working in rank ahead of cross-project trivia; `project=` filters to one
  project, and a filter that matched nothing says so instead of returning an
  empty list. Recall trace explains the same order recall returns.
- **Saved views and summaries** (#113). Save a recall query as a named view and
  re-run it from the CLI (`slm view`), MCP or the dashboard, with the same
  answer from each. Daily, session and project summaries trace every line back
  to the memories it came from.
- **`slm provider set custom`** (#112): point Mode B or Mode C at your own
  OpenAI-compatible server (llama.cpp, vLLM, LM Studio) from the CLI, with or
  without a key. Its connection test goes through the same no-redirect gate as
  every other request.
- **Measure answer quality on your own memories.** Label your own questions and
  see whether the right memory comes first, and set each answer check's
  threshold from your own results instead of a default.

### Changed

- **The same question returns the same memories every time.** Linking
  memories through the people, projects and things they share used to stop at
  a time limit, so a busy machine could return different memories for the same
  question. It now does a fixed amount of work in a fixed order, and a
  background fill of the entity index after the upgrade keeps it fast. Until
  that fill finishes, a few minutes after the first start, recall uses the
  exact scan, which can be slower on a busy machine.
- **Better first answers.** Memories a search actually found can no longer be
  pushed out of the reranker's shortlist by loosely related neighbours, and
  when the reranker clearly puts one memory first, recency and quality
  adjustments can only break near-ties, not overturn it. On a large real
  store: right memory first on 27 of 50 questions (was 23), and the right
  memory in the top 3 on 17 of 97 held-out questions (was 11).
- A question that resembles none of your memories no longer gets graph matches
  started from unrelated memories, so the result is the same with and without
  the vector extension.
- **The semantic cache makes the same choice on every platform and every
  run.** After a run of correct hits it serves a stored answer at similarity
  0.98 and above every time, where before it skipped it at random (up to 43% of
  the time at 0.98).
- **Modes are named by what you get, not by a vendor** (#112), in setup, the
  CLI and the dashboard.
- **Remote access works on the key's profile for every tool**, whatever profile
  this computer is using.
- In Settings, ticking a Jev option while Laya is chosen asks whether to
  switch; "Try it" shows where the time went; a memory kind below the shared
  confidence threshold shows as unconfirmed.
- The dashboard's live events show saved, captured, corrected and deleted
  memories from every surface, and its filter offers only events SLM sends.
- Every dashboard text meets readable contrast in light and dark themes.
- The README leads with the answer check (Laya on your Mac, Jev on Windows,
  Linux and macOS), lists platform support plainly, and brings back the
  architecture diagram and the walkthrough video.

### Fixed

- **Background maintenance no longer moves memories you still use into the
  archive**, where recall could not find them. On a large store most memories
  had drifted there, and questions about them came back with the wrong answer
  or none.
- A question about a version number ("what changed in 4.1.20") finds the memory
  about that version.
- A new or changed link is used by the next recall instead of a cached answer.
- Erasure: unfinished deletions are re-checked and closed in every profile,
  back off instead of retrying forever, heal entity erasures, and an unreadable
  vector store never counts as erased (PR #149, thanks @bgausden). `slm ops`
  and the Ops Health page say what each entry is and what to do.
- `slm ops resolve` rejects a bad operation ID cleanly instead of crashing
  (#148); a broken daemon response is no longer reported as a bad ID.
- Re-verified the Mode B / Ollama, daemon-start and migration fixes reported in
  #128 and #125.
- On a computer shared by several accounts, SLM never sends data to, starts
  against, or adopts another account's daemon.
- Restore points, backups, remote secrets, the answer-check key and config are
  readable only by you, including files older versions left open.
- Remote access closes a connection that stalls before TLS within 10 seconds.
- Shutting down while another program holds the memory database no longer
  fails; a save waiting for it is kept for the next start.
- **Windows:** output to a pipe or file is UTF-8 and never crashes on a
  character; the dashboard and SLM's files read and write UTF-8; process checks
  never send Ctrl+C; profiles, restores, embedding migrations, backups and the
  benchmark close their database files so they can finish; the code graph
  records forward-slash paths; bounded-loops receipts import; the Answer Check
  demo says plainly that it needs an Apple silicon Mac.
- **macOS:** no native matrix factorization on the recall and cache paths can
  corrupt process memory.
- **Windows:** `slm serve stop` and the idle timeout shut the daemon down
  cleanly instead of killing it, so it leaves no stale state behind; a model
  download started by the daemon's self-repair stops when the daemon stops.
- The Summaries picker lists projects saved on your memories, not only the
  folders an agent worked in.
- Each dashboard page opens at its first line instead of under the top bar.

### Security

- Installs and upgrades get fsspec 2026.6.0 or later, which closes a remote
  code execution advisory (GHSA-27vj-qcqg-25rc) in a package SLM uses
  indirectly.
- `config.json` and the answer-check and feedback keys that an older release
  left readable by other accounts are made private when SLM starts.

Thanks to @bgausden for the erasure fix in PR #149 and for #148 and #150, to
@tianjueak for #128, and to @unfall103-debug for #112, #113 and #125.

## [4.1.20] — Answers you can check, from any computer

### Added

- **Answer Check tab** in the dashboard: which check is running, a "Try it" box
  that shows raw results next to the verdict, how often SLM said "I don't have
  that", time against the 3-second limit, and the recent checks with where each
  recall's time went. History is kept 30 days on this machine; questions and
  memories are never stored in it.
- **Answer-check settings anyone can use.** Each option says whether it is
  ready and what to do next, has its own Test button with a visible result, and
  one Save applies everything without a restart. Only the option you choose
  runs: Laya on this Mac, or Jev online, never both. A setup that stalls stops
  by itself and offers to use an install you already have.
- **Use SuperLocalMemory from another computer** (`slm remote`): an encrypted
  listener that is off by default, a certificate helper, and named keys you can
  revoke. Each key is read-only or read-write and is bound to one profile.
  Remote callers never see this computer's paths, account or environment.
- **Hermes can use an SLM on another computer** (#138). A save that did not land
  says NOT SAVED.

### Changed

- **The same question gets the same answer.** Learned ranking no longer
  reshuffles results between runs, a repeat question keeps its top answer, and
  the answer check gives the same verdict on a repeat. A check that did not run
  says why.
- **Recall right after a save finds it.** On a fresh install, recall answers
  while the embedding model is still loading, within 3 seconds, and says which
  parts of the search were still warming instead of "No confident match".
- **Saves under heavy load are accepted and saved**, never refused. A save the
  disk refuses says so.
- **Upgrades are faster.** An update copies only the databases it changes and
  says how long that will take.
- Cross-scope recall reads only what it scores and seeds the graph from the
  best matches (#146, #147).
- The README is rewritten for developers, with new guides for memory kinds,
  recall and restore points.

### Fixed

- **macOS:** building the memory compression rotation no longer corrupts
  process memory, which could crash SuperLocalMemory later at random.
- On Windows the plugin starts the SuperLocalMemory you installed (#139). The
  plugin no longer requires Python 3.12 when it uses your installed `slm`
  (#140), and its hooks find SuperLocalMemory wherever the plugin's server does
  (#141).
- Saves accepted for another profile, or with `--replaces` while busy, are
  completed after a restart. One unreadable saved memory no longer blocks
  start-up. Re-running `slm remember` never stores the same memory twice.
- A data export includes everything: the whole code graph and every learning
  record, from the CLI and the dashboard.
- A date range includes its last day; an unreadable time filter is refused
  instead of ignored, on every surface.
- `slm warmup` reports PASS only when recall is ready. `slm list` shows each
  memory's ID and kind. `slm delete` and `slm update` report an unknown ID as
  not found. `slm remember --replaces` prints the exact undo command.
- The dashboard's Memory activity uses your local time zone; on a phone the
  menu closes after you choose a page.
- Mesh peers can sync shared state again. Dashboard search finds the same
  memories as recall. A shut-down embedding service stays shut.
- `slm recall` prints only results; error hints name commands that exist; an
  unknown MCP tool profile is refused with the valid names; the
  consistency-check notice is shown once.

### Security

- Other computers must sign in to read memory, not only to write it.
- On team workspaces, search, memory chat, recall trace, summary, timeline,
  `slm list` and mesh reads all require read permission.
- Requests carried by a proxy are never treated as local unless you name a
  trusted proxy.
- SuperLocalMemory's own requests never follow redirects, so a key is never
  sent through one. A refused request never repeats the value it was sent.
- Restore points and remote keys are readable only by you, on macOS, Linux and
  Windows.

### Upgrade notes

- The first start after upgrading writes a restore point and adds the Answer
  Check history. `slm db prepare-downgrade` returns your data to 4.1.19 if
  needed, and prints the exact install command.

## [4.1.19] — Memories know what kind they are

### Added

- **Nine memory kinds.** A memory can be a fact, an event, a current status, an
  opinion, a standing rule, a decision, a how-to, a plan or a correction. You
  or your agent can say which when saving (`kind` on `remember`, `--kind` on
  the CLI); otherwise SLM suggests one. A suggestion changes nothing until
  someone confirms it.
- **Standing rules at session start.** Rules and decisions you confirmed are
  given to every new agent session, up to ten rules and five decisions.
  Proposed, rejected, archived, quarantined and replaced items are never
  included.
- **Classify existing memories** in the background (`slm kinds backfill`, or
  HTTP), with progress, pause, cancel and an exact undo. It never changes a
  kind you confirmed. Classifying online with Jev needs its own consent and a
  confirmation that memory text leaves this machine.
- **Review and confirm kinds** from agents (four new tools in the default,
  code, full and power tool sets), the CLI (`slm kinds set | review | confirm`)
  and HTTP.
- **Ask for a kind of memory.** Recall, search and list take a `kind` filter.
  "What did we decide" favours decisions, "how do I" favours how-tos, and "what
  is the current state" puts the newest confirmed status or decision first.
  Questions that ask for no particular kind are ranked exactly as before.
- **Narrow a recall** by project, by the agent that saved a memory, or by who
  or what it is about (`project`, `saved_by`, `about`). The filter applies on
  every recall path and before the answer check, so the check judges only what
  you will see.
- **Say which memory a new one replaces.** `remember(..., replaces=<id>)`
  retires the old memory (kept, never deleted) and recall shows the new one.
  Undoing it through correction review brings the old memory back exactly.
  It works with a per-request `profile_id` too: a client routed to its own
  profile can replace a memory and undo it there (`review_correction` and
  `list_corrections` take the same `profile_id`), without switching the
  daemon's active profile.
- **Upgrades keep a verified copy you can go back to:** restore points, a
  restore that also brings back memories saved since the copy, and a prepared
  path back to the previous version (`slm db restore-points | restore |
  prepare-downgrade`).
- **Encrypted cloud backups** (see Security), with `slm backup recovery-key` and
  `slm backup decrypt`.

### Fixed

- **Recall never writes.** Asking about an unknown name no longer creates
  entities or calls a model, which also removes a multi-second delay on the
  first question about a new name.
- **Enrichment no longer gets stuck** on memories that hold credentials.
- **Memories blanked by an earlier release are repaired once**, after a
  verified safety copy: their text, the facts searched from it, and wrongly
  set "replaced" marks.
- **A restore never repeats a loss.** It deletes again only what you or a
  privacy erasure deleted, works when the live store is damaged, refuses a copy
  made by a newer version, keeps kinds you confirmed after the copy, keeps
  erased profiles erased in learning data, and cannot be cancelled half-way
  through. Its messages say what actually happened.
- **A kind you confirmed is never overwritten** by background work, and a
  machine suggestion never changes a memory's type.
- **The same request gives the same answer on MCP, the CLI and HTTP**,
  including refusals. Every `--json` command prints JSON on errors too.
- **The Hermes plugin works with the release it ships with**, and asks for
  confirmation before `remember --replaces`.
- **Windows:** the test suite runs on Windows again, and a read timeout in the
  embedding worker no longer freezes it.
- **npm install on Linux finds `python3.12` and newer** next to an older
  `python3`, and honours `SLM_PYTHON`.

### Security

- **Credentials leave this machine redacted on every path.** One outbound gate
  covers model providers, cloud embedders, summaries, the reranker, the
  answer check, a LAN Ollama and mesh peers; a model provider's key is sent only
  to that provider. Context given to agent sessions is redacted the same way,
  with no last-four-character tails. Requests to this machine never go through
  an environment proxy.
- **Cloud backups are encrypted on this machine before upload** to GitHub or
  Google Drive. You get a recovery key; keep it to restore on another
  machine. Backups made by earlier releases still restore.
- **Every new read route checks permission.**
- **Error responses no longer include file paths or internal messages.**

### Changed

- **Credentials you save are stored as written.** Up to 4.1.18, known key
  formats were removed on save. SLM keeps them so your agents can recall them,
  and redacts them on the way out.
- **Python 3.12 or newer is required**, and every check now says so.
- **Tool sets:** default and full 54 tools, code 38, power 66. The Antigravity
  plugin uses the power set (within Antigravity's limit) and the Cursor
  configuration uses the code set.
- **Recall's ceiling is 3.0 seconds** including the answer check.

### Known limits

- **Macs shared by several user accounts:** the per-account check is still not
  in this release. Turn on company mode (Team → Access policy) on a shared Mac.
- **Classifying existing memories with a cloud model** uses on-device rules.
- **Drive does not rotate old backups**: delete plain-text backups made before
  this release yourself.

## [4.1.18] — Recall can say "I don't have that"

### Added

- **Answer check.** Recall now says whether the memories it found actually
  answer the question, instead of handing back the best of a bad set. Results
  are never removed or hidden: each recall reports `abstained`, the reason,
  a confidence, and `answer_check_status` (judged, off, skipped, busy,
  warming or unavailable), and every connected agent is told not to present
  memories that do not answer as the answer.
- **Two ways to run it, one at a time.** "On this Mac" runs privately on Apple
  Silicon and nothing leaves the machine. "Online with Jev" works anywhere with
  your own TypeSafe or OpenRouter key; it is off until you choose it and tick a
  consent box, and it sends only the question and its top three memories,
  with credentials stripped out first. It never sends another profile's
  memories, and recalls that only load context (session start, auto-loaded
  context, the per-prompt hook) are never sent. Turning one on turns the
  other off.
- **Optional: let Jev reorder results.** Inside "Online with Jev" there is a
  separate switch, off by default with its own notice, that also asks Jev
  which of the top results answers the question most directly and returns
  them in that order. Still one request per recall. On a public benchmark of
  long conversations (LoCoMo, 1,531 questions) the memory that answers came
  first 62% of the time instead of 49%; it adds about 0.4 seconds to a
  recall. If the provider is slow or unreachable, results keep their usual
  order.
- **Set up from the dashboard.** Settings → Answer check: choose, set up with a
  progress bar, use an existing install on networks that block downloads,
  save and test a key (only its last four characters are ever shown), or turn
  it off. The dashboard home shows what is actually running. Changing it
  needs the manage permission, and withdrawing consent stops the online
  check at once, in every mode.
- **First-time setup installs it** on Apple Silicon (about 1.1 GB to
  download, about 1.1 GB of memory while on). If the download is blocked or
  interrupted, setup finishes and Set up again picks up where it left off.
  Unattended setup skips it unless `SLM_INSTALL_LAYA=1` is set.
- **Every recall response says what chose its order** and what became of
  the answer check, from the MCP tools, the CLI and the HTTP API alike.

### Fixed

- **Archived memories stay archived after a restart.** A repair that should
  have run once ran on every start and put archived memories back into
  recall.
- **Upgrades keep one safety copy instead of two**, and copies left by
  earlier upgrades are cleaned up.
- **Ranking no longer loses its second pass.** After a crash, a restart of its
  helper, or an idle shutdown, the reranking step recovers on its own, and it
  keeps ranking while its helper restarts. It also uses much less memory on
  long, mixed-length requests.
- **A configured remote reranker is now used**, and one that stops answering
  no longer slows every recall: recall falls back to its usual ranking right
  away and checks the endpoint again in the background.
- **A newer memory is no longer pushed down by an older one** about the same
  subject.
- **Health checks** report the reranking step and no longer raise false alarms
  when a working search simply has no match.
- **No more project files at the root of the disk.** Background context sync
  only writes into real project folders.
- **Bounded loops** waiting on memory no longer finish on a recall that does
  not answer their question.
- **Restoring a backup** no longer loses or corrupts recent memories, takes
  effect while the store is in use, and no longer leaves a large temporary
  file next to the store.
- **Stored memories keep their links and file paths.** Saving a memory no
  longer blanks out long URLs and paths.
- **`slm db compact` works while SLM is running.**
- **Hooks work when the data folder has a long path.**
- **Maintenance no longer reports a step that does not apply to your store
  as a failure.**
- **Windows:** safety copies are flushed to disk properly.

### Security

- **A web page on another site can no longer reach SLM through your
  browser.** SLM now answers only requests addressed to this computer. To
  reach a LAN install by a host name, list the name in `SLM_ALLOWED_HOSTS`;
  reaching it by address, or by a name already allowed for network access,
  is unchanged.
- **The per-prompt hook only talks to your own SLM service.** Its fallback
  path could send a prompt to any program listening on the service's port.
- **Known API key formats, webhook links and private-key bodies are removed
  when a memory is saved**, not only before anything is sent online.
- Dependencies updated to versions that fix published security advisories.

### Changed

- **A background consistency check is off by default**, including on upgraded
  installs. It changed no recall result in testing and ran on every save. It
  can be turned back on, and turning it back on now sticks.
- **Answer-check settings live in one file for every mode**, so switching
  modes never changes them.
- **Mode A says when it is not local-only:** with the online answer check on,
  the mode description says so instead of "zero-cloud".

### Known limits

- **Macs shared by several user accounts:** another account on the same Mac
  can reach the local SLM service. Turn on company mode (Team → Access
  policy) on a shared Mac; a per-account check is planned for the next
  release. See the "Shared Macs" section of the security notes.

## [4.1.17] — Vector history that actually gets pruned

### Fixed

- **The vector store's version history now prunes after a restart.** 4.1.16
  added a maintenance tick that drops old LanceDB versions, but the first tick
  was armed from boot and only re-armed when that pass finished. A LaunchAgent
  with KeepAlive that restarts inside `scheduler_interval_minutes` (360 by
  default) never got a first pass. Measured on one machine: 3,517 scheduler
  starts, zero compact log lines, 37,040 versions, a 48 GB `_versions/`
  directory for 19,701 memories. A one-shot ~270s after boot now runs the same
  prune, records the outcome in `failing_steps()`, and the periodic tick
  compacts the one global table once — before the per-profile Langevin/Ollama
  work that previously ran for 11+ minutes and never reached it. This is the
  rest of GitHub #137.
- **`compact()` no longer parses every version to count them.** `list_versions()`
  reads each manifest. On the leaked store each manifest listed tens of
  thousands of fragments and was ~1.3 MB, so counting was ~48 GB of I/O before
  prune started. Counts now come from the `*.manifest` files on disk.
- **`POST /maintenance/run` actually compacts the vector store.** It ran
  Langevin, forgetting, and behavioral mining only. Operators who "ran
  maintenance" were not reclaiming disk. The JSON now includes `vector`.
- **A skipped compact is no longer silent.** `no orchestrator` and `backend
  cannot compact` now log a warning, so "never ran" and "ran and failed" are
  distinguishable.

### Added

- **`slm db compact [--offline]`.** The live path uses the daemon and never
  sets `delete_unverified`. `--offline` refuses to run while the daemon is
  alive, then may. That is the supported repair for a store that already
  leaked. On the same machine, offline `optimize(cleanup_older_than=0,
  delete_unverified=True)` with the LaunchAgent unloaded went 37,040 manifests
  / 48 GB → 1 manifest / 51 MB in 430s, row count unchanged.

## [4.1.16] — A memory's tier finally means something

### Fixed

- **Forgetting is measured on the store's clock.** The decay curve models
  working memory — its strongest setting is about four days — but it was fed
  real elapsed time from a store that keeps memories for years. Anything older
  than a few days scored as fully forgotten: on one store, **5,546 of 5,561
  memories**, which the rest of the system read as archived, so every feature
  that shows only active memories showed almost nothing. A memory is now still
  fully available after a month and only reaches the archive threshold after a
  year, with use pulling it back. (#136)
- **Archived and forgotten are no longer one-way.** A memory being used again
  could never climb back out of either, so a mis-scored memory stayed wrong
  forever even after the scoring was corrected. Demotion stays one-way;
  promotion no longer is.
- **A recomputed tier is no longer discarded on the same cycle.** 4.1.15 wrote
  the recomputed tier to the mirrored column rather than the authoritative one,
  so the reconcile step later in the same cycle replaced it with the old value
  — the corrected tiers appeared and were gone again within one cycle. All four
  places that write a tier now write both, and a check fails the build if a new
  one writes only the mirror.

### Note

4.1.15 fixed how a memory's tier is *decided* but not how it is *stored* or how
it *decays*, so on an existing store the correction undid itself within
minutes. 4.1.16 completes it. Measured on a real 5,561-memory store: active
went from 9 to 5,381 and held through a full maintenance cycle.

## [4.1.15] — Retrieval-honesty release

### Fixed

- **A corrected memory stops being served as current.** Correcting a memory
  made search worse than leaving the wrong one in place: the retirement was
  recorded and recall honoured it, but every other read path kept serving the
  old memory at full weight, and no amount of waiting changed that. On a real
  5,560-memory store, 4.8% of search results were memories the store had
  already decided were wrong — up to 12% on a topic-specific search. Search,
  pinned context, the degraded start-up path and the scheduled-memory surface
  now all resolve visibility from one place. (#136)
- **The degraded start-up path filtered nothing.** When the daemon is
  unreachable, session start-up falls back to a direct search. That fallback
  applied no visibility rules at all, so it could hand an agent a withheld or
  retired memory as opening context.
- **`fetch` says which ids it could not find.** It returned success with an
  empty result for an id it could not read — indistinguishable from the
  answer for a memory that does not exist, on the one call an agent uses to
  check that a write landed. It now names what it could not resolve, reports
  partial misses, and accepts a list as well as a comma-separated string.
  (#135)
- **A new memory starts active instead of landing anywhere.** Where a memory
  sat in its lifecycle was decided by a random simulation rather than by how
  it had been used. Memories saved seconds apart could land in three
  different tiers, and a freshly written memory could never reach the
  most-available tier at all — on one store, 2 memories out of 5,560 were
  active and 93.6% were marked archived, so features that read only active
  memories were reading almost nothing. A memory now starts fully available
  and moves down only as it goes unused, recovering when used again. The same
  memory always lands in the same place. Existing stores are recomputed on
  the next maintenance pass. (#136)
- **Two causes of wasted background work.** Reconfiguring or switching profile
  built a new set of storage backends and abandoned the old ones without
  closing them, leaving a native thread pool and an orphaned background worker
  running for the life of the process. Two background loops also treated a
  failure as a reason to retry immediately, holding them at full speed on work
  that could never succeed. Both are fixed.

  **This does not close #137.** The dominant cause of the reported high CPU is
  separate and still open: the vector projection is written one memory at a
  time, each write creates a new version of the vector store, and nothing ever
  removes old versions. Measured on the author's machine: 5,561 memories, a
  610 MB database — and a 17 GB vector store holding 50,580 versions. Every
  vector operation walks that history, which is why CPU stays pinned with no
  work queued. Setting `vector_backend` to `sqlite-vec` avoids it today.

### Added

- **Ask a busy daemon what it is doing.** `kill -USR1 <pid>` writes every
  thread's stack to `thread-dump.log`. Diagnosing the high-CPU report needed
  root on macOS and defeated the standard profiler on Linux, so on both
  machines nobody could see inside the process. Python frames only — a native
  thread with no Python frame stays invisible.

## [4.1.14] — Profile-correctness and reliability release

### Added

- **Per-request profile routing.** `remember`/`recall` (engine, daemon, MCP)
  accept an optional `profile_id` that routes one request to that profile
  without moving the machine-wide active pointer — two clients on one data
  root can no longer silently redirect each other. Unknown profiles get
  `404 unknown_profile`, never implicit creation; the adjacency cache is a
  profile-keyed LRU. Every response echoes the profile that served it,
  including degraded and empty paths.
- **Thinking-model extraction.** Ollama reasoning models (qwen3 family) that
  answer inside `message.thinking` no longer silently degrade Mode B to
  Mode A: the trace is parsed for the answer array (schema-fit selection),
  extraction requests content-only answers with a one-shot downgrade on
  servers that reject the flag, and empty responses warn instead of
  vanishing.
- **Ingestion lease self-healing.** Expired enrichment leases are reaped
  unconditionally at daemon boot and at the top of every materializer pass
  — recovery no longer waits on embedder warmth. Kill-simulation tests
  prove the wedged pipeline unblocks itself.
- **Migration self-heal.** Every migration ships `repair()` or a written
  `REPAIR_NOT_APPLICABLE` justification (enforced by a coverage guard);
  justified drift skips instead of failing while blocking modules still
  refuse to serve; destructive repairs carry crash-resume round-trip proof.
  `slm db migrate` runs the same path the daemon uses at startup.
- **npm single source of truth.** The npm tarball no longer bundles Python
  sources; the package-owned venv installs the pinned
  `superlocalmemory==X` wheel (`SLM_LOCAL_WHEEL` override for air-gapped
  installs). `slm doctor` names the resolved package directory per install
  and warns when the npm wrapper and its venv wheel disagree.

### Fixed

- Port-conflict startup now probes the configured port and fails fast and
  loud on an answering foreign occupant (including a stale-pid diagnosis);
  the probed port travels into the spawned daemon, and restart reuses the
  owned port.
- MCP `unknown_profile` answers surface end-to-end instead of collapsing
  into `DAEMON_UNAVAILABLE`, with no hopeless retries.
- RABAC `READ` is enforced on routed recalls, permission-before-existence,
  closing the profile-existence oracle.
- Daemon identity checks reject stale descriptors on PID reuse; status
  never reports success without identity agreement.
- vec0 operator guidance: row deletes by `rowid` are supported, bare
  full-table `DELETE` is a sqlite-vec limitation (not corruption); the
  error reference documents the supported clearing paths.

## [4.1.13] — Hermes public-install compatibility repair

### Fixed

- **Public Hermes installation.** The native plugin now uses Hermes manifest v1,
  compatible with the current Hermes installer. The release includes a tested,
  immutable two-plugin pack asset. Upgrade with `pip install --upgrade
  superlocalmemory==4.1.13`; users of 4.1.12 should upgrade before attempting
  the Hermes-native install.

## [4.1.12] — Native Hermes lifecycle and verified execution learning

### Added

- **Native Hermes plugin.** The release ships 12 namespaced SLM skills, four
  real Hermes child-agent roles, the complete SLM command router and generated
  aliases, and lifecycle hooks that preserve one exact Hermes session across
  recall, tool telemetry, optional turn capture, outcome settlement, reset,
  and finalization. It installs additively from the immutable GitHub release
  commit; it never replaces Hermes's memory provider, model, configuration, or
  existing hooks.
- **Explicit host session identity.** `session_init`, `observe`, and
  `log_tool_event` now accept additive host session/agent identifiers, and
  `settle_session_outcomes` settles only one exact session's pending outcomes.
  Concurrent Hermes conversations cannot share attribution.
- **`bounded-loops.dev/slm-bridge/v2`.** V2 is negotiated beside unchanged
  observation-only v1. It stores validated, bounded execution receipts and
  derives reversible execution-reliability learning only; it never writes
  semantic user memory or preferences from a gate result.

### Fixed

- Profile erasure and global learning reset now remove bridge-v2 receipts and
  derived events. V2 evidence validation rejects demonstrations, cancellations,
  malformed digests, unknown nested fields, and oversized payloads before any
  data is persisted.

## [4.1.11] — MCP loops use the owned runtime

### Fixed
- MCP bounded loops now route both recall gates and ledger writes through the
  daemon, and normalize ledger tags at the HTTP boundary.

## [4.1.10] — MCP loops use the owned writer

### Fixed
- MCP bounded loops now persist their ledger through the daemon/worker writer
  instead of calling a write method on the intentionally LIGHT MCP engine, and
  reject stale cross-profile writes rather than misplacing audit records.
- The benchmark bundle now runs experiments 12 and 13; the emergency-recall
  fixture no longer expires as the calendar advances, and trial totals reflect
  every executed ablation round.

## [4.1.9] — Silence is not a verdict

### Fixed
- **A recall nobody engaged with was scored as an average one.** How useful a recall
  was is worked out from what happened next — whether a memory was quoted, edited, or
  asked about again. When nothing at all had happened, that calculation still landed
  on a middling score, and it was saved as if it had been measured. That is not a
  blank: downstream it reads as mild approval, nudging results toward whatever was
  shown and making the system steadily more certain it has no preference either way.
  Recalls with nothing observed are now closed without a score, which is what the
  batch pass already did — the two paths simply disagreed. On a store in daily use,
  every one of 492 saved scores turned out to be this value, so nothing recorded there
  reflected real use.
- **Signals recorded as explicitly absent were counted as present.** A recall whose
  signals were all recorded as "did not happen" was treated as having something to
  say, and scored, because the record existed even though everything in it was empty.
  Both paths now ask whether anything actually happened rather than whether a record
  was written.

## [4.1.8] — The same question, answered the same way

### Fixed
- **Recall could return the same memories in a different order each time it was
  asked.** Adaptive ranking became the default in 4.1.7, which let a contextual
  bandit choose how much to weigh each retrieval channel per query. That choice
  is sampled from what an arm has learned, and arms that have settled no rewards
  yet hold only their starting assumption — so the sample varied, and two
  identical questions could weigh semantic against keyword evidence quite
  differently for no reason drawn from anything observed. Adaptive ranking is
  opt-in again: set `SLM_RANKING=v2-ensemble` to enable it. Nothing else about
  retrieval changed, and no stored memory is affected.
- **One out-of-date label could make the whole store refuse to answer.** A
  memory filed as a plan stops reading as a plan once its date passes — ordinary
  use, and the maintenance pass re-reads those on its own. That check was
  treated like a missing table: every route answered `503 Service unavailable`
  until the daemon was restarted, and because the readiness answer was decided
  once at startup, the repair that had already run could not lift it. The check
  now reports what it is, a data quality signal, and the store keeps serving
  while the next maintenance pass settles it.
- **Tool usage stopped being recorded.** Behavioural patterns, per-skill
  performance, and the engagement measures that tell a recall whether it helped
  all read the same record of which tools ran. Nothing on a normal install was
  writing it, so those readings kept reporting from progressively older activity
  and eventually stood still. Each completed tool call is recorded again, with
  credential-shaped text removed and summaries capped before they are stored.

## [4.1.7] — Recall that improves with use

### Added
- **Adaptive ranking is on by default.** Recall now learns which memories
  actually helped and ranks accordingly. Set `SLM_RANKING=off` to opt out.

### Fixed
- **Ranking never learned anything.** Recalls were not attributed to the
  conversation they came from, so nothing could tell whether a memory had been
  useful, and every result was scored the same regardless. Recalls are now
  attributed correctly and scored from real use.
- **Unused results are no longer scored as average.** When there is no evidence
  either way, a result is left unscored instead of being recorded as
  middling — which had made the ranking progressively harder to change.
- **Frequently shown memories no longer reinforce themselves.** A memory that
  was going to be shown regardless now counts for less than one that was not.
- **Codex subagents install complete.** Installing from a published package
  produced one-line advisor definitions instead of the full ones.

## [4.1.6] — A learning loop that never learns looks identical to one that works

### Fixed
- **The engagement-learning loop settled every outcome at neutral, regardless of
  real usage.** `SESSION_ENV_VARS` checked `SLM_SESSION_ID` and `CLAUDE_SESSION_ID`
  but not `CLAUDE_CODE_SESSION_ID` — the variable Claude Code's own MCP subprocess
  actually sets. Every recall from Claude Code fell through to the synthetic
  `mcp:<agent_id>` id, which step 4 of the resolution ladder deliberately excludes
  from ever matching a pending outcome, by design — a real session should never be
  confused with a placeholder. The result: measured on a live store, 6,013 of 6,039
  settled outcomes carried exactly `reward=0.5`, and all 414 bandit arms held
  `alpha == beta` at every play count. Adding the missing name is what closes the
  loop; two test files that had never isolated session resolution from the ambient
  environment were also hardened, since a live Claude Code session now genuinely
  satisfies the check they'd only ever run without.
- **Auto-captured facts could assert a date nothing in the source text contained.**
  The fact-extraction system prompt taught relative-date resolution with a fixed
  worked example — `'Yesterday' with session date 2024-01-15 becomes '2024-01-14'`
  — sent identically on every extraction call. A smaller local model under
  uncertainty would echo that literal example date back as if it were extracted
  content, rather than resolving against the real conversation date already present
  in the same prompt. Reproduced live and fixed by removing the concrete date from
  the instruction entirely, teaching the same rule without anything to leak.
  Several existing memories carrying this exact signature — including one date
  claim accessed 28 times — were identified and quarantined.
- **A store that drifted from M048's classification rule stayed unready for up to a
  full maintenance interval (6 hours) after every restart.** The migration itself
  is idempotent and safe to replay — its own `verify()` docstring says so — but the
  migration runner never replays a completed migration, and the periodic
  maintenance cycle that's supposed to reconcile it only runs once every
  `scheduler_interval_minutes`. A restart landing between cycles reported
  `ready=false, migrations=false` with "automatic replay is disabled" and stayed
  that way until the next scheduled tick. A third staggered one-shot startup timer,
  matching the two that already exist for the same reason (cache GC, graph
  metrics), now runs the same reconciliation pass within seconds of boot instead.

## [4.1.5] — Ask whether a feature is working, not whether it is present

### Added
- **`slm diagnostics reliability`** — two read-only checks that answer a question
  neither a code search nor a call trace can: is a wired feature actually taking
  effect on *your* store?
  - The first asks whether the retrieval learner's posteriors have moved away from
    where they started. A learner that records activity and never shifts its
    distribution looks healthy from every counter it keeps; this reports it plainly.
  - The second asks whether a feature gated on a table or column can run here at
    all, and when it cannot, searches the rest of the store for the data it needs
    and tells you where it is, how much of what is needed it covers, and whether
    connecting it would need a backfill.
  Both are read-only, run in a second, and print what they found in plain language.
  Run it on your own store: it may tell you something you assumed was on is not.

### Fixed
- **A refused write said only "temporarily unavailable."** Three unrelated causes
  produced that one message — a busy write journal, another process holding the
  writer, and a rejected stale write. They call for different responses, and one of
  them is not a fault at all. The cause is now named, so a log line says which
  happened instead of leaving you to guess.
- **The Codex and Antigravity plugins still advertised 4.1.3 after 4.1.4 shipped.**
  Their manifests are generated from a shared source and were not regenerated during
  that release, so both surfaces reported a version they were not. All four editor
  surfaces are regenerated and checked against the package version on every release.
- **The benchmark instructions could not be followed.** The documented command named
  a directory that does not exist and an interpreter path pointing outside the
  project, and the environment it suggested carries an older release — so anyone
  following it measured the wrong code. Corrected, with a check that the interpreter
  you choose has the version you mean to test.

## [4.1.4] — A busy daemon is not a dead daemon

### Fixed
- **`slm serve stop` and `slm restart` could report a live daemon as "not
  running."** `daemon_request()` preflights every call with `GET /health`,
  which needs the daemon's single-threaded event loop to be free to answer.
  `/maintenance/run` and `/consolidate/cognitive` run multi-second (sometimes
  multi-minute) work directly inline in their handlers with no thread
  offload — unlike `/recall`, fixed for exactly this in v3.4.52 — so every
  request blocks for as long as they run, health included. Reproduced live: a
  genuine `/maintenance/run` call held the loop long enough that 15 of 15
  health polls in that window timed out at the 2s cap while the process never
  stopped listening. `stop_daemon()` now checks process liveness directly
  (PID plus a clock-independent start token, no HTTP) before deciding whether
  a stop is owed, and sends the stop itself without the health preflight —
  the daemon still authenticates the request by its capability header on
  arrival, so no ownership guarantee is lost, only the stall-prone round
  trip. `cmd_restart`'s Step 1 uses the same liveness check, so a busy-but-alive
  daemon is no longer skipped as "already stopped," which previously cascaded
  into Step 3 refusing to start a second daemon and failing the whole restart.
  The underlying blocking handlers are unchanged by this fix — recall and
  remember calls can still be delayed by a running maintenance pass, just not
  misreported as a dead daemon.

### Added
- **A one-command Antigravity plugin install.** `agy`'s plugin installer only
  accepts a local directory — there is no marketplace or remote-install
  path — so Claude Code and Codex had a real one-liner and Antigravity did
  not. `scripts/install-antigravity-plugin.sh` closes the gap: a shallow,
  sparse checkout of `antigravity-plugin/` into a local cache, then
  `agy plugin install` against it. Idempotent; safe to re-run to update.

## [4.1.3] — Your install, your tools, your memories

### Fixed
- **Installing the plugin could point your editor at a different, empty set of
  memories.** Its server configuration pinned a data directory of its own, so on
  a machine already using SLM the editor read somewhere else entirely — measured
  here, that directory held 28 KB while the real one held 611 MB and 5,370
  memories. Nothing failed and nothing warned; it simply looked like everything
  was gone. The plugin no longer says where your memories live.
- **Installing the plugin could take away tools you had turned on.** Three of the
  four editor builds forced a narrower tool set — 31 tools, without the eight for
  coordinating between sessions. If you had deliberately enabled more, installing
  something removed them. No build states an opinion about this any more.
- **Installing the plugin could give you a second copy of SuperLocalMemory.** Two
  launchers preferred a private environment of their own over the one you already
  had from `pip`, `pipx` or `npm`. So a machine that had ever created one kept
  using it — including after you upgraded properly — and two copies read the same
  memories, with whichever started first deciding which one answered. Both now
  use what you already have, in either install order, and fall back to their own
  only on a machine with none. When a leftover copy is found beside a real
  install, it is named, with both version numbers, instead of being used quietly.
- **The plugin would not start at all outside Claude Code.** The path it built
  came from a setting only Claude Code provides, so on Codex and Antigravity it
  pointed nowhere and the server never came up — with no error explaining why.
- **Codex reported itself as Claude Code.** The catalogue offered one build, the
  Claude Code one, so Codex installed that and every memory written from Codex was
  filed under the wrong tool. Codex now has its own entry and its own build,
  with the Codex-shaped rules, hooks and launcher that were never being delivered.

### Changed
- **Antigravity is supported.** It had no plugin at all. It now has the same
  twelve skills, four sub-agents, command and hooks as every other editor.

## [4.1.2] — The monitor that was watching nothing

### Fixed
- **A killed embedding worker was never brought back, and nothing said so.** The
  worker is stopped on an idle timeout roughly every hour, by design, and a
  background monitor exists to revive it. That monitor decided whether anything
  was wrong by looking at a probe search: results with no meaning-score meant a
  broken embedder. But it explicitly did not count *no results at all* — and no
  results is what a dead embedder produces, because the meaning channel returns
  nothing and the probe phrase appears in nobody's memories. So the one symptom
  that should have started a repair was read as proof that none was needed, and
  because a clean verdict is silent, it left no trace. Observed on a machine that
  sat for over an hour, across two restarts, with searching by meaning switched
  off, no explanation in the log, and a manual restart the only cure. The monitor
  now asks the embedder directly, which is a question a search cannot answer.
- **There was no way to tell a quiet monitor from a dead one.** A check that
  finds nothing wrong writes nothing, which is right — a monitor that narrates
  every success is one whose warnings get skimmed past. But it left "is it even
  running?" unanswerable except by waiting for something to break. The time of
  the last check is now reported, so it can be looked at instead of inferred.
- **A failing repair would not say what it was failing.** When a completed
  upgrade step stops holding, the report named the step and not the condition —
  and that step checks five separate things. Anyone who hit it had to come back
  and ask which. It now says which.
- **One drifted row could make the whole store unreachable.** Any failed upgrade
  step made every request return "service unavailable". That is right when a
  table is missing. It is wrong for the checks that guard *data* rather than
  structure — ordinary use can undo those, a single background pass being
  enough — and it left people restarting a daemon to fix something a restart
  could not fix. Structural failures still refuse; a data check that drifted now
  reports itself and keeps serving while it is repaired. Anything that does not
  say which kind it is still refuses, so nothing became more permissive by
  accident.

### Changed
- **The plugin now installs and lists everywhere it should.** It is the main way
  to get SLM, and it was only half-delivered:
  - **Codex could not see it at all.** Codex reads `.codex-plugin/plugin.json` to
    register a plugin and that file did not exist, so twelve skills, the hooks,
    the launcher and the server config were all installed and none of it appeared
    under Plugins. There was nothing to enable.
  - **Codex was also missing two thirds of the product.** It shipped skills and
    neither the four sub-agents nor the slash command. Both come from the same
    single source as the Claude Code copies now, so they cannot drift.
  - **Antigravity had no plugin at all.** It has one now, with the same skills,
    agents, commands and hooks as every other surface.
  - **VS Code was missing the slash command.**
  - **Every release looked like no release.** The marketplace entry carried no
    version, so a client had nothing to compare and an installed plugin never
    appeared out of date. This reverses a rule of our own making; the version is
    now stated, and one script owns every place that states it.
- **`slm doctor` now says whether your skills are as new as your install.** The
  skills, agents and commands are delivered by your editor, not by `pip`, so
  upgrading the package leaves them untouched — and nothing had ever mentioned
  that. This release changed 76 files across them. Doctor now reports the plugin
  version beside the package version and names the command that updates it.

## [4.1.1] — A store older than its own indexes

### Fixed
- **A store from an early version could not be opened at all, and there was no
  way out of it.** Starting up creates the indexes, one of which is on a column
  that arrives with a migration scheduled to run *after* the engine is up. On a
  store old enough to predate that column, the index could not be created, so
  startup failed — and the migration that would have added the column could not
  run, because it runs after a startup that never finished. `slm db migrate` did
  not help either: it reports nothing failed and skips that class of migration by
  design. Any store in that state was stuck on the version it was already on.
  The column is now added before the index that needs it, so those stores open
  and finish upgrading on their own. Measured on a real 637 MB store: it went
  from refusing to start to a complete upgrade in 19 seconds, with all 7,707
  memories, 2,590 records and 848,945 connections unchanged and the integrity
  check clean.

## [4.1.0] — Every door asks the same question

### Fixed
- **Nothing was recording which memories a recall actually returned, so nothing
  could learn from it.** The step that notes "these memories were shown, for this
  question, in this session" had no caller anywhere — a worker started with the
  service and waited for events that were never sent. On a real store that left
  every one of 162 recorded outcomes with no way to trace back to the recall that
  produced it, every per-memory usefulness score sitting at its untouched
  starting value, and the ranking model unchanged for eleven weeks. Recalls now
  leave that record. It costs 1.6 microseconds and is written outside the reply,
  so recall returns the same answers in the same time — measured across 30 warmed
  queries, the difference was 3.5 ms in favour of the change, which is to say
  none. It records only: whether what is learned may reorder your results remains
  a separate setting that stays off unless you turn it on.
- **Memories stored since the last graph analysis were ranked as unconnected.**
  Recall weighs a memory partly by where it sits in your knowledge graph. That
  position was only recalculated when a consolidation happened to run or you
  asked for it by hand, so on a real store 1,036 of 4,034 memories had no
  position recorded — including every memory from the previous four days. They
  were still found, then ranked as though nothing linked to them. The
  calculation now runs on a schedule and again shortly after startup, it covers
  every memory including ones with no links yet, and it no longer ranks memories
  the store is not allowed to return, which had been diluting the scores of the
  ones it can.
- **One small calculation could push a handful of memories above everything
  else.** A separate routine gave every memory in a group the same score and
  wrote it where the ranking reads. On a real store that score was more than ten
  times the highest genuine one, so those memories took the largest ranking
  bonus available for no reason beyond having shared a subject with a few
  others. It has been removed; nothing depended on it.
- **Turning on per-user access did not apply to agent connections.** Company
  mode is set from the dashboard, and the setting it writes was read by the web
  interface but not by the connection your AI tools use — so with per-user access
  on, two users configured, and one of them restricted to read-only, a write
  arriving over the tool connection was accepted as the machine owner while the
  same write through the dashboard was refused. Both now read the same setting,
  and a tool connection that cannot identify who is calling is refused. Personal,
  single-user use is unchanged and needs no login.
- **The settings could claim a storage engine that was not there.** A store
  recorded the fast graph and vector engines as active with neither present on
  disk and nothing in progress to explain it, so the dashboard reported one thing
  while retrieval used another, on every restart. The claim is now checked
  against what is actually on disk when the service starts, and dropped if there
  is nothing behind it. Nothing is disabled: an engine that is installed is still
  detected and used.
- **A note about which schema versions had been applied was stored thousands of
  times over.** Seven versions were recorded as 3,496 rows on one store and
  234,348 on another, because the six places that write it all assumed a
  uniqueness rule the table did not have. The rule is now there, so those writes
  do what they always intended, and the duplicates are collapsed to one row each
  keeping the original date.
- **A second workspace could take over a memory belonging to the first.** Where
  two workspaces on one store were handed the same identifier for a memory or a
  fact — an import keyed on an external record id, feeding one source into two
  workspaces, does exactly this — the later write could claim the first
  workspace's entry outright: new owner, new content, and the notes attached to
  it discarded, with nothing raised. Whether it was refused or went through in
  silence depended on unrelated details of the entry, so neither outcome could
  be relied on. A write that would move an entry from one workspace to another
  is now refused, and says which workspace owns it.

- **Restricting someone to read-only did not restrict every way in.** Per-user
  access was applied where a memory is written, and not where one is deleted or
  corrected over the network, not on four of the compliance controls, and not on
  bulk import — which established who was calling and then never asked whether
  they were allowed to write. Three ways of reading stored memories back asked
  nothing at all. Every entrance now asks the same question of the same setting.
- **A workspace that could not answer "what is this person allowed to do?"
  assumed the most permissive answer.** If that lookup failed — a busy store, a
  locked file — the caller was treated as able to write. A lookup that fails is
  not a lookup that said yes; it is now refused outright and says so, and the
  caller can retry.
- **Deleting a memory left its connections behind.** The connections were
  expected to be removed along with it and nothing removed them, so recall kept
  walking links to memories that no longer existed. Both kinds of connection are
  now removed with the memory. Erasing a person had the same shape: their entry
  was removed from the store and left in the copy that search reads, name and
  all, which is not what an erasure request means.
- **Housekeeping could remove connections it had no way to announce.** If the
  copy that search reads could not be told what had gone, the removal was
  committed anyway and the two drifted apart silently. It is now undone and
  retried instead. `slm db regraph` rebuilds that copy from the store if they
  have already drifted.
- **A request to be told what is held about you left out what had been learned
  about how you work.** Erasure removed it; the export did not include it. Both
  now cover the same ground.
- **Storing a memory waited on a model that was still loading.** A write
  computes the memory's vector on the spot so it can be found by asking a
  question rather than only by quoting its own words, and gives that one second
  before handing the job to the background worker. It started that wait even
  when the model had not loaded, which it could never win — loading takes about
  ten seconds. On a copy of a real store the first twelve writes after a fresh
  start took a median of 1,055 ms and eleven stored no vector; they now take
  34 ms. Writes against a loaded model are unchanged at about 75 ms. The service
  now loads the model on startup, in the background, so the wait is not simply
  moved onto whoever searches first.
- **The dashboard reported "Healthy" whenever the service answered at all**, and
  the page never reloaded after an upgrade because the version it looked for was
  never filled in — so an upgraded install kept showing the previous version's
  page until someone cleared their cache by hand. Both fixed; the card now
  reports what the service is actually doing, including how far the search copy
  is behind.
- **An unrecognised result was recorded as a mildly positive one.** A client
  reporting "ok" instead of one of the three accepted words had that counted as
  partial success and fed to the ranking as though somebody had meant it. It is
  now refused. An answer can also be reported on by name: recall returns an
  identifier and a result quoting it is matched to that exact answer rather than
  guessed at from overlap within a time window.
- **A hosted model was reported as available before a key was set for it.**
  Switching to Mode C names a provider and leaves the key empty until you supply
  one, and every surface said nothing was wrong while each model-backed feature
  was about to fall back to assembling from your notes. It now says which step
  is missing.
- **Repeated failures in a background task looked the same as one hiccup.** A
  step failing every cycle for days reported exactly what a single transient
  failure reported. It now says how long it has been failing.
- **Upgrading a large store could appear to hang.** Collapsing duplicated
  schema-version records compared every record against every other of the same
  version; on a store with 234,348 of them that had not finished after 25
  minutes. It now takes 324 ms, and the whole upgrade of that store takes 40
  seconds with every memory, fact and connection preserved.
- **A refusal from the service was reported as a crash.** Commands that were
  correctly denied printed a stack trace instead of the reason, and one denial
  told users to run a command that does not exist.
- **`slm connect claude-code` told you to run a command that does not exist.**
  It pointed at `slm plugin install`; there is no `slm plugin` subcommand, so
  the only instruction it gave ended in an error with nothing else offered. It
  now names the two Claude Code commands that actually install the plugin, and
  the setup wizard that runs both for you. Reported by @barrygfox (#123).
- **The bridge install in the IDE guide named a package that is not on npm.**
  `@modelcontextprotocol/client-cli` has never existed, so the documented
  install could not produce the `mcp-remote` binary that the config we write
  points at. All three places now name `mcp-remote`, which does provide it.
  Reported by @tonydzi (#122).
- **Two settings did not survive a restart.** The consistency threshold and the
  per-channel retrieval weights were never written to the config file and never
  read back, so tuning either one — by hand or by switching mode — lasted until
  the next restart and then reverted to the default with nothing said. Both are
  now saved and restored, a pair stays a pair through the file, and a section
  someone has hand-edited into nonsense falls back to defaults instead of
  stopping `slm` from running. Reported by @barrygfox (#124).
- **A migration failure said which, never why.** A migration recorded complete
  is re-checked by its own verification on every start; when that check stops
  passing, the log still reads complete while the health endpoint reports a
  failure, and nothing said the two were answering different questions. The
  health output now carries the reason for each failure, and `slm db migrate
  --status` marks any migration whose recorded state and actual end-state
  disagree instead of only reprinting the log. Reported by @unfall103-debug
  (#125).
### Changed
- **Every table that only grows now has a stated limit, or states why it has
  none.** Three of them had a cleanup routine, each written and wired
  separately; the fourth was found by reading a disk-usage report and the fifth
  by reading the fourth. All 45 are now declared in one place with the reasoning
  attached, one pass enforces them, and a table added without a decision is
  something the tests can see. On a real store the first pass removed 7,342 rows
  in 0.4 s, and 123,918 on a larger one — the biggest single group being 83,623
  records describing memories that had already been deleted.
  Nothing that holds your memories, your corrections, an erasure record, or the
  feedback that improves ranking is touched; each of those says so explicitly.
  Two tables are recorded as growing faster than the store with no rule decided
  yet, rather than being quietly given one.
- **Recall assembles your knowledge graph from the graph store.** On a store with
  208,000 connections that assembly took 2.5 seconds and now takes 0.4. It runs
  whenever the graph changes, so it was on the path of a recall. The answers are
  the same — every probe query returns the same memories with the same scores
  from either source. Recalls that also span shared or global memories continue
  to read SQLite, which is the only store that holds them.

## [4.0.10] — Your memories, not the summarizer's

### Fixed
- **A background pass had been writing its own summaries into your memory, and
  they answered your questions.** SuperLocalMemory groups related memories and
  writes a short summary of each group, meant for the dashboard. Since June
  those summaries were being stored as memories, where they competed with your
  own notes — and won, because each one carried the combined subjects of
  everything it summarised and so looked more connected than any single note you
  had written. Asked what you were working on, a store could answer with the
  summarizer apologising for having nothing to say. Summaries now live
  separately and are shown on the dashboard only. They are never returned as
  answers, by any route: recall, search, the recent list, pinned context, an
  export, or the memory count.
- **Summarising a group set aside the memories in it.** That made sense while
  the summary stood in for them in your answers. It does not now, so it has
  stopped — and upgrading brings back the memories it had already set aside.
  Where a store had been running long enough for those memories to have faded on
  their own, they are restored to whatever standing their own history warrants,
  not promoted.
- **Upgrading repairs an affected store by itself.** No commands, no files to
  edit. A verified backup is taken first, the repair is safe to interrupt and
  safe to repeat, and it reports in plain language what it changed. It also
  keeps checking: if the problem ever reappears, the next start handles it.
- **The setting that turns summarising off did nothing.** It has been
  documented and ignored since it was added.
- **A summary that is a refusal is no longer stored as one.** When a group has
  nothing in common, a model does not fail — it answers in prose, and that prose
  was indistinguishable from a summary to anything that only checked whether
  text came back. Model output is now cleaned of chat framing and rejected if it
  turns out to be about the request rather than about your memories. A summary
  assembled from your own sentences is exempt, so a note that happens to be
  phrased like a chatbot is not thrown away.
- **A summary of a group could pull real memories into a later grouping pass
  and set them aside with it.**
- **Summarising an unchanged group repeated its work indefinitely**, including
  calling a language model to regenerate text it already had. It now recognises
  that nothing has changed and stops.
- **An exported backup carried the summaries**, and importing it would have
  turned them back into memories on a machine where nothing was wrong.
- **A memory can now be dated to when it happened**, not just to when it was
  written. Everything was previously stamped with its ingestion date, so a note
  written today about something from March filed itself under today. A date that
  cannot be understood is refused rather than quietly dropped.
- **A dated memory is now findable by its date even when nothing in it was
  recognised as a name.** Roughly a quarter of a typical store was reachable
  only by being recent, rather than by being about the right time.
- **Stored memories now record which conversation they came from.** Reading
  memories worked this out; writing them did not, so almost nothing carried it —
  which left the feature that spreads an answer across different conversations
  with nothing to work with.

### Added
- **`slm doctor` and the dashboard now tell you whether your memories can
  actually be found**, with the counts behind the answer: how many you have, how
  many are searchable by meaning, and how many are being held back and why. This
  was previously unknowable without writing your own queries against the
  database — one machine ran for months with 44% of its memory unreachable while
  every status line said it was healthy.
- **A Knowledge Overview on the Summaries tab.** What your memory knows, how
  many memories each summary covers, and the stretch of time it spans. Summaries
  that came back empty are counted rather than shown, and near-identical ones
  are collapsed, so the page reflects what is there instead of padding itself.

### Changed
- **Searching by meaning no longer spends its results on held-back summaries.**
  On a store with a lot of them, a question close to their subject matter could
  come back with nothing usable at all while appearing to have answered.
- **The startup repair no longer reports itself finished while memories remain
  unsearchable.** It says how many are left, why, and that it will retry — and
  it does retry, instead of recording success and never looking again.
- **Dashboard files now carry a version taken from their own contents**, so a
  changed script or stylesheet is always served as a new address. The version
  numbers were maintained by hand and had stopped matching the files they named.

## [4.0.9] — Findable the moment you write it

### Fixed
- **A memory you just wrote could not be found by asking for it.** Until a
  background pass caught up, a new memory was reachable only by quoting its own
  wording — which is not how anyone asks a question. "What am I working on"
  shares no distinctive word with any particular note, so the memory describing
  what you are doing right now was the hardest thing in the store to find. Every
  way of storing one — command line, tool interface, dashboard — now makes it
  searchable by meaning before it answers, bounded so that a slow or missing
  model costs a short wait and never the write itself. The receipt says which of
  three states a memory is in: stored, findable by its wording, findable by
  meaning.
- **"What am I working on" answered with notes from a month ago.** Four separate
  faults sat between the question and the answer. The present-tense path weighted
  word-matching more heavily than the path it replaced, so a stale note
  containing the word "working" beat a fresh one. A recency lookup was switched
  off by an unrelated condition that is almost always true. A fact carrying
  several dated events crowded out other recent facts with copies of itself. And
  the lookup drew its candidates from a list that is only assembled later, and
  only for notes that mention a recognisable name and a date — so a plain note
  written seconds ago was not merely ranked low, it was not a candidate at all.
  Recent notes are now read from the memories themselves. Questions about topics
  still answer on topic — asking about the schema does not return whatever is
  newest.
- **A memory could be reported as findable by meaning when it was not.** Two
  things have to agree before a search on meaning can reach a memory, and one of
  the two ways of storing one wrote them in the wrong order: if the second write
  was refused — because the store was at a different size, or the search
  extension was unavailable on the platform — the memory was left in a state that
  reads as complete, so the pass that repairs missed memories skipped it forever
  while the receipt claimed success. Both writes now happen in the one order that
  is safe, through shared code rather than two copies of it, and if the second
  fails the first is undone so the repair pass can retry. "Already findable" is
  now decided by asking whether a search could actually return the memory.
- **Questions like "what is the latest authentication design" returned the newest
  notes rather than an answer.** Two words routed any question containing them
  down the time-based path, where a question with no recognisable name in it fell
  back to listing recent memories with no regard for the topic. Asking what is
  latest about something now answers about that something. "What am I currently
  focused on" still answers with current work.
- **A question about a span of time missed anything recorded as spanning it.** An
  entry describing a period rather than a moment carries no single date, and the
  lookup for date-anchored questions required one — so "what happened in March
  2024" could not return an entry that says it covers March 2024.
- **The documented switch for turning the present-tense ranking off did nothing
  when set in configuration.** It worked only as an environment variable, which
  is not what it is documented as. Both now work, and the environment variable
  still wins.
- **Converting a store could stop making progress instead of finishing.** A row
  that cannot be converted — malformed, or the wrong size — was left in place and
  then selected again on the next pass, so a single bad row meant the conversion
  ran indefinitely without converting anything further. It now moves past what it
  cannot convert, reports how many, and finishes.
- **Retention could delete half of a safety copy.** The two files taken before an
  upgrade were sometimes counted as two separate copies rather than one, so
  retention could keep one file of a pair and discard the other, leaving a copy
  that cannot be restored from. Choosing the newest copy also relied on file
  timestamps, which on some filesystems cannot tell two copies apart; it now uses
  the timestamp in the name, which can.
- **An upgrade could be refused on a disk with room for it.** The space check
  asked for roughly twice what the copy actually needs.
- **Retrying an upgrade that had failed did not take a fresh copy first.** A
  failed step was treated as a finished one, so the retry ran against the
  half-changed store with no new copy taken. The message now also says where the
  copy from the first attempt is.
- **Shutting the service down could exceed its shutdown budget** and be killed
  mid-write, because the workers that make new memories searchable were never
  released. They are now released on shutdown, and a memory arriving during
  shutdown is declined rather than starting new work.
- **A question about a particular time missed anything older than the most recent
  few thousand events**, returning nothing rather than answering slowly.
- **`slm remember --sync` promised to wait and did not.** The flag is now
  honoured, and asking to wait buys a longer attempt at making the memory
  searchable.
- **A failed upgrade could report that your data was untouched when earlier steps
  had already been applied.** The message now distinguishes a partial change from
  no change, and points at the copy taken beforehand.
- **The copy taken before an upgrade could be deleted by a later start.** It was
  being retaken on every ordinary start and pruned by retention, so two restarts
  after an upgrade removed the last copy of the original. It is now taken only
  when something is actually about to change.

### Changed
- **Embeddings are stored in binary rather than text** — the same values to the
  last decimal, five and a half times smaller. Existing stores are converted in
  place; the conversion copies the store aside and verifies the copy first,
  refuses while a service still holds it, and asks before rewriting anything.
- **Recall tail latency is roughly halved**, and the time a write may spend
  making itself findable has been raised rather than lowered. Giving up early on
  that was never free: it decided whether a memory could be found by asking a
  question or only by quoting its own words. A retrieval channel is likewise
  given more time to answer, because a channel that runs out of time contributes
  nothing at all and the answer silently loses whatever only it could see. That
  limit is now what it was always described as — a guard against one part of
  retrieval getting stuck, set far above how long any of them actually takes,
  rather than a cutoff that trims the wait by dropping part of the answer.
- **When part of an answer is missing, the reply now says which part.** If one
  source of results has to be abandoned, its memories are absent from that
  answer rather than merely late — so asking again can legitimately give
  something better. Replies carry the list of anything that was abandoned, which
  is empty on a healthy answer, so it is possible to tell an incomplete answer
  from a changed one instead of guessing.
- **Asking the same question twice gives the same answer.** This had two
  separate causes. Several points in retrieval ordered results by score alone,
  so memories that scored equally were ranked by where they happened to sit on
  disk or which thread finished first. And two stages that improve an answer —
  one that brings in related memories, one that re-scores results by how they
  connect to the things your question mentions — ran only if the answer was not
  already taking too long. Both stages change which memory comes first, so
  whether they ran decided the answer, and the time they were measured against
  was close to how long a typical question takes anyway. The same question
  asked twice took different paths depending on how busy the machine was, and
  nothing in the reply said so. Ordering is now decided only by the data, and
  those stages always run. Measured over 140 questions on a 1 GB store, asked
  twice: the top answer changed on 15% of them before and 5.7% after, and the
  top ten changed on 41% before and 13.6% after. Answering takes roughly a
  tenth of a second longer.
- **A ranking adjustment for questions about time now actually affects the
  order results come back in.** It was being calculated and then discarded.
- **Storing a memory stays inside its time budget.** The durable write and the
  work that makes the memory findable by meaning run one after the other, and
  each had been given the whole budget, so a slow write could push the reply to
  several seconds. The second now takes what the first left.
- **Converting a store can no longer report success while storing nonsense.**
  Two malformed shapes — a vector of one-element lists, and numbers too large to
  represent — passed the size check and would have been written as garbage.
  Both are now rejected and reported, and the memory keeps its original value.
- **A memory is no longer reported findable by meaning unless both of its stored
  forms agree.** Either one alone could be present without the other, and each
  case was invisible to the pass that repairs it.
- **Shutting the service down twice in one process no longer halves the capacity
  that makes new memories findable.**
- **More of your memories can be reached at all.** One stage of retrieval decides
  the final set of results, and the number of candidates handed to it had been cut
  to save time — which quietly meant anything ranked below that cut could never be
  returned, no matter how well it matched. The cut is undone. Recall spends a
  little longer and can reach everything.
- **Questions about the past distinguish two days ago from a month ago again.**
  The adjustment applied to time-based questions was capped so low that it landed
  on the same value for everything inside about five weeks, so it could not tell
  recent from distant. Note that this changes ranking order for such questions.
- Storing a memory reports whether it is searchable by meaning yet, so a caller
  no longer has to assume.

## [4.0.8] — Where you were actually looking

### Added
- **Summaries reach agents and the dashboard.** 4.0.7 gave the summary layer a
  command; an agent still had no way to ask for one, and neither did anyone
  reading the dashboard. Adds the `get_memory_summary` tool and a **Summaries**
  tab under Memories with Today, Yesterday, and a picker listing the projects
  SuperLocalMemory has actually recorded activity in. Every result states how
  many memories it was built from and how much it covered.
- **Bounded Loops has its own page**, alongside the other integrations. It shows
  whether Bounded Loops is installed, which agreement the two products
  negotiated, and which finished runs have been imported — and states plainly
  that imported evidence is read-only: SuperLocalMemory never learns from it, no
  file paths leave your workspace, and the tamper-evidence it carries is not the
  same thing as independent verification.
- **Mesh shows its history**, not only who is connected this second. Sessions
  leave the mesh when they end, so the page was empty between sessions even on a
  machine with plenty of mesh activity.

### Changed
- **Recall Lab is the first thing you see under Memories**, with example
  questions to start from. Summaries sits next to it. The three browsing views
  follow.

### Fixed
- **Memory stopped learning from use.** Recall marks which memories it returned
  so that later use can be credited back, but the mark never reached the
  assistant, so nothing was ever credited. Every recall was scored as neither
  good nor bad, which is why recall quality sat at its starting value and no
  source ever showed a settled quality signal however much the memory was used.
- **The behavioural half of consolidation had never run.** Nothing triggered it,
  and when it did run, two of its four steps failed without reporting anything.
  SuperLocalMemory now runs it on a schedule while idle — never while you are
  storing or recalling — and at session end.
- **"This project" summaries could not work.** The button sent no project, and
  the answer was always an error. SuperLocalMemory installs once for your whole
  machine, so a browser tab has no way to know which project you mean; it now
  lists the ones it has seen.
- **Locally written summaries began with an apology.** The local model was never
  told what it was writing, so it replied as if in a chat. It now returns the
  summary and nothing else.
- **A summary built from nothing claimed to cover everything.** A project with
  recorded activity but no saved facts is now reported as a partial view.
- **Multi-Agent Memory showed access tokens instead of agent names**, and because
  one agent uses many tokens over time, a single agent appeared as dozens.
- **Optimize invented a chart.** The cache hit-rate graph drew a rising trend
  generated from the current value rather than measured; no history is recorded,
  so it is gone until there is something real to plot. "Tokens saved" was
  labelled as a monthly figure with an upward arrow that nothing ever set — it is
  a total since install, and now says so. The page also explains why its numbers
  are zero while its switches are on.
- **One kind of memory pattern was never produced.** The query that finds it
  asked for columns that do not exist, so it failed on every run and was skipped
  silently.
- **Code links never appeared for anyone.** Two separate reasons. The pass that
  creates them matched no facts at all on a real store — it looked for an empty
  archive marker, while live facts carry `live`, so every fact was excluded. And
  the panel that displayed them was the search-results view, not the memory
  drawer people actually open. Both fixed; on a real store this produces 7,470
  links across 3,603 memories.
- **"Atomic facts" always read "No atomic facts recorded for this memory."** The
  drawer looked up child facts using the row's own id, but a row in that pane is
  itself an atomic fact and its parent is a separate field. Records stored
  directly, which have no parent, now say so rather than reporting missing data.
- **Summaries ignored your mode.** The command never passed the configuration, so
  every summary took the no-model path — a Mode B user got Mode A output. Ollama
  now writes them when configured, falling back if it is unavailable.
- **Summary highlights were unreadable.** Truncation counted characters but
  ignored newlines, so one fact containing headings and blank lines rendered as
  six lines and the list stopped being a list.
- **"Active entities" listed internal identifiers** instead of names. It now
  reads `Fixed (127), Gateway (124)`.

## [4.0.7] — Reachable

Everything here was already built. None of it could be used.

### Added
- **`slm summary` — the readable layer over your memories.** Requested in #113
  and shipped without a way to call it in 4.0.6.
  - `slm summary day` — what you recorded today (also `yesterday`, or a date)
  - `slm summary project` — what was worked on, for a directory
  - `slm summary session <id>` — what one session covered

  Every summary says how much of the underlying data it could actually see, and
  `--json` lists the exact memories it was built from. Session data is sparse —
  roughly 4% of facts carry a session id — so a session summary reports that
  rather than presenting a fraction as the whole. No language model needed, so
  these work in the fully offline mode.
- **Memories now link to the code they mention.** A memory that names a
  function, method or file is connected to it in the code graph, with a short
  description of what it points at and a marker when the code has since changed.
  Expanding a memory in the dashboard shows this; nothing appears if you have no
  code graph. Runs during background maintenance, never when a memory is saved,
  and requires no language model.
- **`scripts/bump_version.py`** sets the release version in all fifteen places
  that declare one, with `--check` for CI.

### Fixed
- **The code↔memory bridge never ran.** Four things were missing at once: setup
  wrote a `bridge_enabled` flag no code read, the code-graph build discarded it,
  the code-graph settings had no loader at all, and the method the bridge was
  written against was an unimplemented placeholder. Enabling the code graph
  during setup left the flag on disk and the feature inert, with nothing to
  indicate it.
- **Version numbers disagreed across the project.** 4.0.6 shipped with the pip
  requirements pins, the npm lockfile, the editor plugin manifest, the citation
  metadata and the lockfile all still reading 4.0.5, and the agent rule footers
  reading 4.0.4. Installing from `requirements.txt` fetched the wrong release.
- **Stale-memory checks reported "nothing is stale" when the feature was off.**
  They answer entirely from code links, so with linking disabled they returned an
  empty list — the most reassuring possible answer, from something that never
  ran. They now say the feature is off, and the remediation message names a
  setting that exists (it previously named one that did not).
- **`slm help` did not mention `gdpr`**, which shipped in 4.0.6. The drift guard
  that should have caught it only read one file, so a command registered
  elsewhere was exempt from the check.
- **Consolidation could create a database file named after a bad argument.**
  Given something that was neither a database handle nor a path, it stringified
  the object and let SQLite create that filename. It now refuses the argument.

## [4.0.6] — The Connected Brain

### Added
- **The Living Brain, rewritten for people who do not read telemetry.** The Brain
  section now leads with the number of questions your memory has answered rather
  than a raw event count, names its ranking phase in words, and stops presenting
  a starting value as a measured result. Source quality no longer lists internal
  identifiers; when nothing has been measured yet it says so and explains what
  would change that.
- **Session, daily and project summaries — generators only, not yet reachable.**
  A readable layer over your memories: what a session covered, what a day's main
  topics were, and what was worked on per project. Each links back to the
  memories it came from and states how much of the underlying data it could
  actually cover. Corrected after release: 4.0.6 ships the generators but no
  command, tool or endpoint that calls them, so there is no way to use this yet.
  The surface lands in 4.0.7. Requested in #113.
- **Entity-level memory consolidation now runs.** Repeated facts about the same
  entity are merged during maintenance, and the originals are archived rather
  than deleted.
- **Codex and Bounded Loops appear in Connected clients.** Codex is listed with
  the configuration that proves it, and Bounded Loops is detected when installed,
  with its version and the bridge it speaks.

### Fixed
- **The knowledge graph no longer opens blank.** Previously the graph could
  render nothing on first open — and again when you returned to it — until you
  moved the node slider. Two separate causes: the view framed itself against a
  canvas that had no size yet, and re-entering the pane cleared the canvas
  without redrawing it. Default node count is now 50.
- **The graph's details and chat panel is reachable on smaller screens.** Below
  1100px it stacks under the graph, a full screen-height out of view; there is
  now a control to reach it and a way back.
- **Presence tells you when it has stopped being recorded.** A gap in recording
  previously looked identical to "no agents are active".
- **Recall no longer fails when the reranker returns no scores.** It falls back
  to its existing ranking instead of raising.
- Storage: per-call connections now disable checkpoint-on-close
  (`SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE`), removing a version-dependent blocking
  close path. On SQLite builds whose close-path checkpoint can block, closing a
  WAL-mode connection may wait on reader marks pinned by another connection
  while holding SQLite's process-global VFS mutex, convoying every later
  connection in the process; `PRAGMA busy_timeout` does not apply to that path.
  Reported, diagnosed and fixed by **@kenyonxu** (#118), from a production
  postmortem plus an in-suite reproduction.
  Scope note: on SQLite 3.49.1 the close-path checkpoint is passive — measured
  at 0.075 ms with a full WAL and a pinned reader mark — so the convoy is not
  reproducible there. This change is therefore hardening: it makes the
  non-blocking close explicit rather than depending on the behaviour of a
  particular SQLite build.
- Storage: per-call connections now also set `PRAGMA wal_autocheckpoint=400`.
  This pragma is per-connection and is not persisted in the database file, so
  it previously applied only to the short-lived initialisation connection and
  every working connection silently fell back to SQLite's default of 1000
  frames. With checkpoint-on-close disabled, autocheckpoint is the only
  remaining checkpoint path, so the intended value must be set where the
  writes actually happen.
- Storage: when checkpoint-on-close cannot be disabled (Python 3.11, which
  predates `Connection.setconfig`), this is now logged once instead of failing
  silently, so operators know the deadlock hardening is inactive.

## [4.0.5] - 2026-08-16 — Reviewed time-aware corrections

### Added
- M042 adds a profile-scoped, append-only correction ledger in `memory.db`.
  CLI, MCP, and authenticated HTTP expose a propose/list/review lifecycle with
  compare-and-swap versions; no correction stores raw fact text in its ledger.
- `BrainTruth v1` is now shared by `slm brain`, MCP, HTTP, and the Living Brain
  dashboard. It reports memory activity, feedback, receipt claims, external
  evidence, and correction quality independently and marks unavailable sources
  instead of fabricating zeroes.
- A generated isolated performance/liveness gate records 50 warm recalls, 50
  canonical remember acknowledgements, current-truth admission overhead, and
  a 60-second 10-reader/2-writer run without opening user memory data.

### Changed
- Direct memory edits create immutable review-required successors. `apply`
  makes the successor current and transaction-expires the predecessor;
  `reject` preserves current truth; `rollback` restores the predecessor's
  temporal state.
- Current truth admission covers channel results, profile shortcuts, bridge and
  scene expansion, pins, and cache hits. Admission failures abstain rather
  than returning potentially stale facts. The hot path uses one bounded
  lifecycle read per recall and rechecks only newly expanded candidates.
- Default ranking remains `off` unless an operator explicitly configures a
  ranking mode. M040/M041 observations and correction cases do not become
  ranking or model-routing inputs.

### Safety
- Correction history prevents an ordinary forget from producing an opaque
  writer failure; it returns an explicit conflict for any correction-linked
  fact. A dedicated erasure workflow remains responsible for privacy deletion
  across both fact and ledger.

## [4.0.4] - 2026-08-15 — Optional Bounded Loops evidence bridge

### Added
- An optional MCP 2 bridge discovers the separately installed
  `bounded-loops-mcp` producer at call time and negotiates the public
  `bounded-loops.dev/slm-bridge/v1` capability rather than pinning a producer
  package version.
- `observe_bounded_loop_evidence(workspace)` explicitly imports sanitized
  terminal graph evidence using the producer's `run_ref` address. It is
  available in the default, `code`, `full`, and `power` MCP surfaces.
- M041 stores typed, profile-scoped external evidence in `learning.db`; Living
  Brain displays honest Bounded Loop observation totals and documentation
  explains the independent-product contract.

### Safety
- The bridge accepts no caller-supplied executable or shell arguments, has a
  five-second producer timeout, validates the exact v1 evidence shape, and
  preserves `eligible_for_learning: false`.
- External receipts never enter recall, ranking, routing, reward, or automatic
  learning. Profile erasure removes them and a durable tombstone blocks stale
  processes from recreating them.

## [4.0.3] - 2026-08-15 — Consented host integration upgrades

### Added
- `slm upgrade-hosts` provides a read-only preview of existing SLM host
  integrations. `--apply` requires either explicit `--host` targets or
  `--all-detected`; unbounded host mutation is rejected.
- The npm runtime installer and interactive setup checklist direct existing
  users to the upgrade preview. README, source docs, and Wiki source document
  the host-specific upgrade and restart path.
- Portable Brain evidence is now reachable from the `code`, `full`, and
  `power` MCP profiles used by installed agents. Profile counts are now code
  28, full 46, power 58, and whole 91; legacy count-suffixed aliases remain
  supported.
- The separately packaged Codex rules and skills are synchronized from the
  shared plugin source for this release.

### Changed
- Existing portable MCP blocks are verified and preserved, retaining their
  host-specific command paths, environment variables, and unrelated servers.
  Codex refreshes only SLM-owned skills, agents, and lifecycle hooks.
- Claude Code plugin updates remain owned by its native plugin manager.

### Safety
- Normal CLI commands and MCP startup no longer auto-install or update Claude
  Code hooks. Host configuration changes require explicit operator action.

## [4.0.2] - 2026-08-15 — Portable Living Brain evidence

### Added
- Profile-scoped Agent Experience and Cognitive Turn receipts live in the
  separate `learning.db` plane, with contract validation, short bounded writes,
  idempotency, migration verification, and profile-erasure cleanup.
- A portable Brain evidence interface for MCP clients, a read-only
  `slm brain --json` CLI view, and an honest Living Brain dashboard panel.
- A bounded-loops 0.5.1 public-CLI observation adapter that preserves the
  unverified boundary: imported loop output cannot teach SLM automatically.

### Fixed
- Current recall now excludes system-superseded facts, including candidates
  reintroduced by bridge/scene expansion and stale session pins. Historical
  `as_of` recall preserves the prior record where appropriate.
- Dashboard model configuration preserves unspecified provider/mode fields and
  does not overwrite redacted endpoint values on a reload/save cycle.

### Safety
- Receipt writes use a separate SQLite writer domain with a sub-second busy
  deadline. Mixed foreground memory traffic under receipt load is regression
  tested with a p95 budget below two seconds; receipt evidence remains
  observation-only and never changes retrieval, ranking, or routing by itself.

## [4.0.1] - 2026-08-09 — Dashboard and operations-status correctness

### Fixed
- The packaged dashboard identifies itself as SuperLocalMemory V4 and uses an
  absolute packaged favicon path. Both unified and standalone dashboard servers
  now provide the conventional `/favicon.ico` route by redirecting to the
  packaged SVG icon.
- The daemon's operations-status counters now receive their FastAPI application
  explicitly, so persisted dead-letter, degraded-manifest, and exhausted-
  obligation counts cannot be silently reported as zero.

## [4.0.0] - 2026-08-01 — Verifiable memory transactions

Version 4.0 hardens the full lifecycle of a memory operation — admission,
canonical commit, projection to every store, migration, backup, and erasure —
so each step is authorized and verifiable. Existing memories and
configuration are preserved; M038 (eager) and M039 (deferred) migrations are
automatically applied at startup — no manual migration is normally required
(see `src/superlocalmemory/storage/migration_runner.py`; `slm db migrate` is
forward-only: `status`/`--dry-run`/apply, no rollback). Schema downgrade is
unsupported — restore a verified pre-upgrade backup instead.

### Changed
- **MCP SDK 2.0.0 (fully-stateless Streamable HTTP).** Pinned `mcp==2.0.0`.
  Replaced deleted `mcp.server.fastmcp.FastMCP` with
  `mcp.server.mcpserver.MCPServer` (same `@tool` decorator and
  `run(transport="stdio")`). Transport knobs
  (`stateless_http`, `json_response`, `streamable_http_path`,
  `transport_security`) are now kwargs to `streamable_http_app()` —
  `_configure_mcp_transport_settings()` returns that kwargs dict.
  **Stateless is the default** (opt out with `SLM_MCP_STATEFUL=1`). Session
  idle-timeout and EventStore SSE resumability are unused under
  `stateless_http=True`. Application-level `session_init` / `close_session`
  are unchanged (orthogonal to transport sessions). SDK lowlevel already
  registers `server/discover` — not hand-written. Product version is passed
  as `MCPServer(version=...)` (no private `_mcp_server.version` poke).

### Added
- A unified admission gateway resolves one authenticated actor, active profile,
  and policy decision for every write across the CLI, MCP, HTTP, WebSocket, and
  hook surfaces.
- Every completed operation carries a durable receipt and a hash-verifiable
  completion manifest spanning all representations.
- **BackupCoordinator** is available as a coherent, checksum-verified backup
  set primitive (`src/superlocalmemory/infra/backup.py`: `BackupCoordinator.create_backup_set()` /
  `restore_from_manifest()` — shared epoch, per-store SHA-256, manifest hash,
  atomic publish, pre-restore snapshot + rollback). Production backup,
  dashboard, cloud, and export routes currently use the **legacy
  `BackupManager`** independent per-file SQLite `sqlite3.backup()` snapshots
  (one file at a time); companion-store failures are logged as non-critical
  and do not fail the primary `memory.db` snapshot (`_backup_all_dbs`). See
  correction note below.
- **SLM-Mesh** remains the peer-coordination plane (cross-session / cross-machine
  messages, locks, shared state, inbox/outbox) with mesh MCP tools on the
  `full` / `power` / `mesh` profiles.
- Documented MCP profile counts for the V4 surface: `full` 42 (default everyday),
  `power` 54, `whole` 87 registered tools; `core` 14, `code` 24, `mesh` 8.
- Product documentation reframes the release as V4: multi-scope memory and
  profiles, cache/compress context optimization, Entity Explorer and skill
  evolution, Modes A/B/C locality choices, GDPR export/erasure/retention and
  hash-chained audit controls, and the seven-layer retrieval/operations stack.

### Security
- Outbound provider requests are validated against server-side request forgery,
  blocking internal metadata endpoints and unresolved hosts.
- Secrets are scrubbed from content before it is persisted or indexed, on both
  the canonical write path and import.
- Profile erasure removes every representation — main store, projections,
  full-text and semantic indexes, and the context cache — and reports each count.
- Mesh peers receive server-assigned identities bound to tenant and project;
  production remote transport rejects plaintext, and shared state rejects
  secret-looking values.

### Fixed
- A corrected fact is re-indexed everywhere, so semantic and keyword recall
  reflect the new content instead of a stale copy.
- Archived facts are excluded from every read path, including keyword search
  and direct fetch.
- Schema migrations refuse to run against a database written by a newer build,
  and a migration whose dependency did not complete is held back.
- In-memory configuration changes are preserved across a save, and unknown or
  externally tuned settings survive a load/save cycle.

### Backup scope and offline guidance (correction)

*Correction 2026-08-08 — the 2026-08-01 text “Backups are captured as a
coherent, checksum-verified set and restored atomically …” described the
`BackupCoordinator` primitive, not the wired production path. The production
path ( `BackupManager.create_backup()` / `server/routes/backup.py` /
`maintenance_scheduler` auto-backup / cloud sync / dashboard **Export**
) remains independent per-file `sqlite3.backup()` snapshots; this entry is
preserved with this pointer rather than silently rewritten.*

- Included stores (legacy path): `memory.db`, `learning.db`, `audit_chain.db`,
  `code_graph.db`, `pending.db`, `audit.db` — only those present on disk; no
  other files are backed up. `memory-*.db` is the primary snapshot;
  `_backup_all_dbs()` copies remaining managed DBs one-by-one.
  Companion-copy exceptions are caught and logged at `warning` as non-critical.
  `lance/` (LanceDB directory) is **not** included by the legacy path; the
  coherent primitive handles it as an out-of-manifest companion.
- Exclusions: nothing outside `MANAGED_DATABASES`; no coherent epoch or
  cross-store manifest/rollback claim for the production path.
- Dashboard **Export** (`POST /api/backup/export`) creates a single compressed
  `.db.gz` from the latest `memory.db` snapshot only (`memory-*.db` → gzip).
  It is not a coherent whole-root export.
- No `BackupCoordinator` epoch/atomic-set / whole-root backup is wired to
  production routes or `slm` subcommands in this release.
- Legacy backup destination files follow the process **umask**, not source-file
  permission inheritance; there is no unwired whole-root restore route. For
  offline whole-root backup/restore, `slm serve stop` (stop the daemon) first
  so WAL/SHM are checkpointed, then copy the complete data-root store set
  (all present `*.db` plus `-wal`/`-shm` sidecars and `lance/` if present)
  with the destination directory on an encrypted/private volume; verify
  resulting files are owner-only (`0600`/`0700`) after copy.
- Legacy backup destination follows process umask; do not claim source
  permission inheritance.

### Notes
- Existing memories and configuration are preserved. V4.0.0 M038 (eager) and
  M039 (deferred) are auto-applied at startup; no manual `slm db migrate` is
  normally required. Downgrade requires a verified pre-upgrade complete backup
  (stop daemon before offline copy, include WAL/SHM). No `slm db migrate
  --rollback`; use restore of that backup instead.

## [3.8.10] - 2026-07-29 — Reliable startup and MCP writes

### Fixed
- Concurrent remember calls now share one bounded SQLite writer deadline
  across local and database contention. Idempotent retries avoid redundant
  journal writes, and the advisory dispatch marker no longer adds a second
  full disk sync before the canonical write.
- A remember that has already committed now returns its durable receipt even
  if auxiliary journal reconciliation reaches the caller deadline. Retrying
  returns the same fact instead of reporting an ambiguous failure.
- Streamable HTTP `remember` calls no longer risk freezing the daemon when a
  transient daemon request fails. Fallback discovery and storage now run away
  from the server event loop, and the running daemon remains the sole writer.
- Startup failures now preserve and report their original cause instead of
  being replaced by a secondary `profile_runtime` error.
- Embedding repair now marks a fact complete only after its searchable vector
  projection is durable. A failed projection remains pending and is retried
  instead of silently reducing recall quality.
- Embedding providers that return the wrong vector dimension are rejected
  before caching or storage, preventing mixed-dimension indexes.
- Windows shadow capture now preserves its owner-only file protection without
  failing on newly created files on current Windows hosts.
- Release builds now reject extra, missing, or byte-different Python modules
  across the npm package, Python wheel, and source distribution.

### Notes
- Existing memories and configuration are preserved. No database migration is
  required.

## [3.8.9] - 2026-07-27 — Reliable MCP recall and background processing

### Fixed
- MCP recall is reliable through both supported connection methods: local
  stdio and Streamable HTTP. HTTP tool calls no longer hang the daemon.
- Changing dashboard memory or model settings no longer leaves background
  processing stuck. Your saved memories stay available while processing resumes
  safely with the updated settings.
- Newly saved memories remain immediately searchable while their richer
  background indexing completes.

### Notes
- Existing memories and configuration are preserved during upgrade. No manual
  migration is required.

## [3.8.8] - 2026-07-27 — Live-database recall and vector integrity

### Fixed
- Foreground recall now retains priority while startup repair and canonical
  remember enrichment are active. Background embedding work yields between
  items and cannot cold-start the shared local model ahead of a user query.
- Daemon readiness now verifies that the local embedding subprocess is
  actually alive and has served a request instead of trusting a stale startup
  flag.
- Scene clustering reuses durable fact embeddings and ignores legacy scene
  rows whose facts were already consolidated away. Mature databases no longer
  issue thousands of redundant model requests or repeatedly recycle the
  embedding worker after restart.
- sqlite-vec row allocation is serialized across processes, and every metadata
  pointer is validated against the vector payload's profile. Cross-profile
  row-id collisions are repaired without exposing another profile's memory.
- Vector writes roll back abandoned transactions, missing vectors are repaired
  exactly, and semantic search expands past legacy orphan payloads.
- Entity-cache startup reads are bounded and load only the columns used by the
  entity channel.
- Exact lexical evidence remains protected after learned ranking so a freshly
  remembered exact marker cannot be displaced by a weaker semantic match.

### Notes
- Recall remains physically query-only; remember owns durable writes and
  continues full canonical enrichment asynchronously after immediate queryable
  admission.
- This candidate must pass the installed wheel, installed npm tarball,
  dashboard, MCP, CLI, and mature live-database gates before publication.

## [3.8.7] - 2026-07-27 — Existing graph-store compatibility

### Fixed
- Upgrades now retain the PyCozo 0.3.0 native binding used to create existing
  Cozo graph stores. Version 3.8.6 selected PyCozo 0.7.6, whose incompatible
  on-disk format could stop the daemon at startup with
  `Unknown storage version 1`.
- A native Cozo panic is now contained at the optional projection boundary.
  The daemon remains available on canonical SQLite and preserves the graph
  files unchanged instead of losing access to memory.

### Notes
- Existing PyCozo 0.3.0 graphs require no rebuild or database migration.
- All serialized-write, read-only recall, admission-journal, and dead-letter
  fixes from 3.8.6 are unchanged.

## [3.8.6] - 2026-07-27 — Serialized writes and read-only recall

### Fixed
- Remember requests and dashboard fact mutations now enter one bounded,
  priority-aware coordinator. Durable idempotency receipts make retries safe,
  while accepted admissions survive daemon interruption and replay once.
- Recall paths now use query-only SQLite connections and no longer update
  diagnostics, bandit state, access counters, or other canonical tables.
- Dashboard, CLI, and MCP mutations use the running daemon instead of opening
  competing writable engines. When the daemon is unavailable, writes fail
  explicitly instead of silently switching to another database path.
- Mode and profile changes rebind the canonical writer before the new runtime
  is exposed, and roll back cleanly when persistence fails.
- Stuck background enrichment work is moved to a bounded failed/dead-letter
  state instead of retrying forever (#77).
- Daemon shutdown now closes deferred writers and terminates embedding and
  reranker workers within bounded time, including Mode B container deployments
  (#91).
- CozoDB now installs on Linux ARM64 by using the current embedded wheel series.

### Added
- A separate authenticated admission journal protects accepted remember
  requests before canonical SQLite work begins.
- Runtime readiness now distinguishes full retrieval readiness from degraded
  or warming operation without breaking existing status clients.
- Concurrency regression coverage for duplicate remember requests, foreground
  priority, read-only recall, legacy writer coexistence, mode/profile isolation,
  and bounded child-process shutdown.

### Notes
- Upgrades apply automatically on daemon start; no manual migration is needed.
- Existing memory databases are preserved. The new coordinator ledger and
  admission journal are additive.

## [3.8.5] - 2026-07-26 — Reliable, full-quality recall

### Fixed
- Recall now consistently uses full-quality relevance ranking. The ranking model
  warms up in the background with automatic retries, so recall no longer quietly
  falls back to basic scoring when the model is slow to load, is recycled, or is
  restarted. Full ranking resumes on its own within seconds if it is ever interrupted.
- The first recall after startup is now fast. The memory graph is fully warmed in
  the background before queries arrive, instead of the first query paying a
  multi-second load — and the graph no longer reloads on the query path during
  normal use, so recall latency stays consistent.
- Recall stays responsive under heavy concurrent load. A startup contention issue
  that could make the first queries slow on busy multi-agent systems has been removed.
- The internal recall cache is now cleaned up automatically. It could previously
  grow without bound over months of use; on upgrade, stale entries are compacted away.

### Added
- Automatic scale-up for very large memory graphs. A database that grows past
  millions of connections switches to a high-performance graph backend on its own;
  smaller databases stay on the fast built-in engine, which is quicker for them. The
  switch runs in the background, is verified for correctness before it takes effect,
  and falls back safely to the built-in engine if it cannot complete.

### Notes
- Upgrades apply automatically on daemon start — no manual migration command needed.
- Recommended upgrade for all 3.8.x users.

## [3.8.4] - 2026-07-26

### Fixed
- Frequent "database is locked" errors under heavy or concurrent multi-agent use.
- MCP connections dropping when idle; connections now stay stable and recover cleanly.
- A just-saved memory is now instantly findable by meaning, not only by keyword (on a warm instance).
- HTTP write endpoints (dashboard Save / API) were rejected on some networked/containerized setups (#90).
- Background ingestion operations that failed no longer retry forever; failures move to a dead-letter queue (#77).
- Stale agent locks are cleared on restart; daemon shutdown no longer logs spurious import errors; the dashboard UI serves reliably on restricted filesystems.
### Added
- A choice of connection transport (stdio or HTTP) when connecting IDEs.
- Configurable graph-memory pruning (max edges per node, minimum edge weight) (#84).
### Notes
- Upgrades apply automatically on daemon start — no manual migration command needed.

## [3.8.3] - 2026-07-24 — Recall stays responsive under heavy load

### Fixed

- **Recall no longer hangs when the system is busy.** Search and recall now
  complete within a generous time budget even during background maintenance or
  when many agents are querying at once. If a query can't finish in that window,
  SLM returns keyword-matched results and marks them clearly instead of leaving
  the request to time out. This applies everywhere recall runs — the dashboard
  search, the CLI, and connected assistants — so results are consistent across
  every surface.
- **Dashboard search waits long enough for a real answer.** The dashboard now
  allows recall the full server-side budget before giving up, so heavy-load
  queries return results rather than an aborted-request error.

## [3.8.2] - 2026-07-24 — Self-healing upgrades & faster, consistent recall

### Added

- **Self-healing on startup.** After an upgrade the daemon quietly repairs its
  own index in the background — backfilling any missing embeddings and rebuilding
  vector indexes — with no manual steps and no interruption to recall. Progress
  is visible in the dashboard. Upgrading is now genuinely zero-touch.
- **Confidence-aware recall.** Every recall result now carries clear confidence
  signals (`no_confident_match`, `answer_confidence`, `abstained`). Connected
  assistants are guided to sharpen and re-run a query when confidence is low
  rather than guessing — better answers, with no extra server-side wait.
- **New `client_driven_agentic` setting** controls whether query refinement is
  delegated to the calling assistant (default) or performed inside the server.
- **Self-repairing components.** On startup SLM checks that the models and
  dependencies it needs are present and quietly re-downloads or reinstalls the
  ones it can, in the background — no commands to run. Anything it can't fix on
  its own (for example a missing Ollama install) is reported with the exact
  command to fix it.
- **Dashboard “System Health” report.** A new panel in the dashboard Help area
  shows every component as ready / missing / degraded, with copy-paste fixes and
  a “Retry now” button.
- **Editable memory settings in the dashboard.** A new “Recall & Memory
  Behaviour” group lets you tune recall depth, the quality reranker, and memory
  injection from the UI. Changes apply immediately and persist — no config files
  to edit by hand.
- **`slm help` and `slm doctor --fix`.** `slm help` now prints a grouped guide to
  every command plus focused topics (`slm help modes | config | self-heal`), and
  `slm doctor --fix` auto-repairs the components it can.
- **Friendlier first-time setup.** `slm setup` detects a local Ollama and offers
  Smart-Local mode in one keypress, summarizes what will download and asks before
  the large optional compression model, can connect all your detected IDEs in one
  step, and finishes with a health check. Skill Evolution is now off by default.

### Changed

- **Recall is faster and consistent across every surface.** The CLI, MCP, and
  editor integrations now return the same fast local results (all retrieval
  channels plus reranking) in about 1–2 seconds and behave identically. The
  occasional multi-second tail on some queries is gone.
- **Dashboard search stays snappy.** The search box returns a quick result list;
  richer synthesis remains available in the memory chat and knowledge-cluster
  summaries.

### Fixed

- **Large databases no longer produce an occasional multi-second recall spike**
  (graph bridge discovery is now time-bounded).
- **Upgrades that only relabel an embedding model no longer trigger a full
  re-embed** of every stored memory.
- Dashboard search now reliably reflects the active profile.

## [3.8.1] - 2026-07-23 — Existing-install stability

### Fixed

- **Large existing databases no longer delay daemon readiness for a full tier
  rebalance.** Startup now initializes bounded backend state and leaves the
  scheduled full-database tier evaluation to maintenance.
- **Failed enrichment can no longer retry forever.** Automatic durable-ingestion
  materialization stops after ten attempts; an operator can still request an
  explicit retry after correcting the underlying issue.
- **Background enrichment no longer monopolizes SQLite.** Durable
  materialization now uses short saga checkpoints instead of holding one
  database write transaction across model extraction and embedding work, so
  remember, update, delete, and dashboard actions remain writable while
  enrichment continues.
- **Durable enrichment retries are idempotent after partial failure.** Fact,
  evidence, provenance, graph, temporal, and entity-association effects are
  checkpointed or keyed so retries and process recovery cannot inflate them.
- **Entity counts stay O(1) on mature databases.** A normalized, indexed
  fact/entity association ledger replaces per-entity scans of the full facts
  table; existing associations are backfilled once during upgrade.
- **Newly queryable memories are immediately visible to recall.** A strong
  exact BM25/FTS hit now retains one bounded result slot even when semantic
  candidates would otherwise fill a small `limit`, preserving the
  queryable-before-enrichment contract.
- **Mesh heartbeat writes no longer block the async HTTP event loop.** SQLite
  work runs in FastAPI's worker thread pool, keeping health, token, dashboard,
  recall, and remember endpoints responsive during peer activity.
- **Dashboard navigation preserves mounted pane state.** Brain, Knowledge Graph,
  Memories, and Entity Explorer do not remount and refetch on every return.
  Successful writes and configuration changes invalidate pane state once so
  the next visit refreshes deliberately.
- **Brain telemetry is historical and provenance-backed.** Existing reward
  outcomes are repaired into source-quality observations in resumable bounded
  batches, and transient database errors can no longer be reported as a
  completed repair.
- **Company-mode learning controls enforce workspace permissions.** Learning
  and behavioral reads and mutations now apply the same read, write, delete,
  and manage gates as the rest of the control plane.
- **Large graph views have a fixed browser-compute budget.** The dashboard can
  render the requested graph result while force simulation is bounded, with a
  short initial settle and finite animation window; selecting a large graph can
  no longer monopolize the browser main thread.
- **Interactive model workers stay warm instead of repeatedly cold-starting.**
  Embedding and reranker workers now remain resident for a 30-minute working
  session by default, and the embedding peak guard matches the daemon's
  2.5 GB per-worker watchdog. Low-RAM installations can retain shorter idle
  windows and stricter recycling through the existing environment overrides.
- **CLI mutations use the resident daemon as the single database writer.**
  Exact delete and update commands no longer initialize a competing engine
  beside a running daemon, preventing lock failures on active existing
  installations.
- **Skill Evolution repairs incomplete historical schemas.** The migration
  runner verifies a completed migration's promised end-state before skipping
  it and reapplies additive DDL when an older upgrade left a required table
  missing.
- **Release packages are deterministic again.** Canonical data-root routing,
  generated plugin parity checks, truthful integration instructions, and the
  bounded npm package surface are restored.

## [3.8.0] - 2026-07-23 — Teams, bounded loops, and nine framework adapters

### Added

- **Team & company memory with real access control.** A workspace (profile) can
  now have multiple users, each with a role — **admin**, **member**, or
  **viewer**. Admins manage people and settings, members read and write, viewers
  read only. Everything is managed from the dashboard's new **Team & access**
  panel: add a person, set their role, sign in, or remove them — no config files
  or command line needed.
- **Sign-in for shared workspaces.** Turn on *"require sign-in"* (company mode)
  and everyone must log in before reading or writing memory, so every action is
  attributable to a person. Single-user setups are unchanged and need no login.
- **Private, shared, and global memories across a mesh.** Memories keep their
  personal / shared / global visibility consistently when several SuperLocalMemory
  instances are connected, and one team's coordination never bleeds into another's.
- **Optional personal-data scrubbing on save.** Enable PII redaction and emails,
  phone numbers, national IDs, payment cards, and IP addresses are stripped from
  content before it is ever stored.
- **Bounded loops — gate-verified iteration.** A loop terminates only when an
  independent gate passes (a test exit code, a linter, a JSON-schema check, or
  an SLM-recall condition) — never when the agent reports completion. Every lap
  is persisted to SLM memory under the tag `loop:<name>`, making runs auditable
  and resumable across sessions. Ships on three surfaces: the `slm loop` CLI
  (`demo` / `history` / `show`), the `/slm-loop` skill with the
  `slm-loop-runner` agent, and the MCP tools `slm_loop_run` /
  `slm_loop_history` / `slm_loop_show` (available in the `code` and `full`
  profiles).
- **Nine framework adapters.** SLM now ships adapters under `ide/integrations/`
  for LangGraph, Semantic Kernel, Microsoft Agent Framework, LangChain,
  LlamaIndex, CrewAI, AutoGen, Google ADK, and OpenAI Agents. Each adapter
  wires SLM as the memory and history provider without replacing the framework's
  agent runtime. Pydantic AI is intentionally not included — it does not expose
  a formal memory interface for external providers.
- **Multi-Agent Memory dashboard page.** A new dashboard workspace shows
  per-agent write activity and attribution for environments where multiple
  agents share one SLM deployment. Memory entries are stamped via
  `SLM_AGENT_ID`; the page surfaces per-agent write counts, recent activity,
  and agent trust signals.

### Changed / Fixed

- **Strict tenant isolation across the whole product.** Coordination between
  agents (peers, messages, shared state, file locks, activity log) is now scoped
  per workspace, so different teams or companies sharing one deployment can never
  see each other's activity.
- **A person can only enter a workspace they belong to.** Switching into a
  workspace now requires membership.
- **Tighter file permissions.** Memory, audit, and learning databases are now
  owner-only on disk.

## [3.7.9] - 2026-07-20 — Dashboard, skill-evolution, and security hardening

### Fixed

- **Skill evolution now produces output.** A token-limit mismatch made every evolution attempt fail silently and produce nothing; the ceiling is corrected and the underlying misconfiguration is logged instead of masked.
- **Manual evolution respects its cost caps.** Triggering `evolve_skill` directly now runs under the same per-cycle, wall-time, and per-day LLM caps as automatic evolution (previously it could run uncapped).
- **Dashboard landing page loads on first open.** The Operating Mode, LLM Provider, Memories, and Version cards now populate immediately instead of staying on "Loading…".
- **Operating mode is consistent everywhere.** The active mode is read from a single source of truth, so the CLI, daemon, and dashboard always agree and the chosen mode and provider are actually used.
- **Code-graph updates are safe against hostile repositories.** `update_code_graph` rejects paths outside your home directory and runs `git` with hook and config execution disabled.
- **LanceDB tier updates escape identifiers**, closing a filter-injection path.
- **Optimize savings** no longer errors when no model is configured.

### Added

- **Configurable, lowest-cost skill-evolution models.** Each step (generate / verify / confirm) defaults to the cheapest capable model for your backend, keeps the blind verifier independent of the generator, and is settable from the CLI or dashboard. Enabling evolution shows a cost advisory.
- **Dashboard write endpoint** (`POST /api/evolution/config`) for evolution settings, validated against the same allow-list as the CLI.
- **Test coverage** for the Gmail and Calendar ingestion adapters.

## [3.7.8] - 2026-07-20 — Profile-isolation leak fix, loopback auth opt-in, hardening

### Fixed

- **Cross-profile recall leak (critical).** After a profile switch, the dashboard Chat, memory-facts, and cluster-summary routes read from a long-lived `WorkerPool` subprocess that cached the previous profile for up to 120 seconds, so those views could return the prior profile's memories while the UI reported the new one. Those routes now read the daemon's resident, lease-protected engine — which `commit_daemon_profile_switch` rebinds synchronously on every switch, exactly as the `/recall` and `/remember` endpoints already do — so recall always reflects the current profile. Added full-daemon isolation regression tests that store under one profile, switch, and assert the other profile's data is never returned.
- Removed a dead consolidation-trigger fast path (`WorkerPool.send_command`, a method that never existed and silently fell through on every call) and placed the remaining direct-consolidation path under the profile-runtime lease so a concurrent switch cannot commit mid-consolidation.
- The MCP `switch_profile` tool now synchronizes local engine state only to the profile the daemon actually acknowledged, and re-validates that the profile exists locally before adopting it, instead of trusting the response body.

### Added

- `SLM_REQUIRE_API_KEY_LOOPBACK` opt-in. When set together with a configured `api_key` file, uncredentialed loopback writes must also present a matching `X-SLM-API-Key`, restoring the strict posture for shared-host operators. Default behavior is unchanged (local-first): the flag is a no-op unless explicitly enabled. This is a single, explicit control rather than overloading "an api_key file exists" with two meanings — the overload that caused the 3.7.6 write-auth regressions.

### Changed

- Removed the dead `V32_VEC0_DDL` schema constant and retired the now-inert unconditional `check_api_key` write gate (repurposed as the sole enforcement point for the loopback opt-in). The legacy `api.py`/`ui.py` app factories are documented as not served by the daemon.

## [3.7.7] - 2026-07-20 — Profile isolation and runtime integrity

### Fixed

- Fixes daemon-aware profile switching and profile-isolated CLI reads/writes. Profile transitions now drain admitted operations, atomically rebind the resident engine, persist only after a successful transition, and return a generation-stamped acknowledgement to CLI, dashboard/API, and MCP callers without restarting the daemon.
- Dashboard mode, provider, embedding, and memory-visibility changes now take effect through the same daemon-owned runtime transition boundary. Existing custom embedding settings survive setup-mode changes, and Optimize cache vectors follow the configured embedding dimension instead of assuming 768 dimensions.
- Migration reconciliation now accepts only explicitly allowlisted historical hashes and verifies the complete required schema before updating migration metadata; unknown or structurally incomplete drift fails closed.
- Restored cross-platform UI test discovery and added dependency and high-severity static security gates to CI.
- Upgraded the audited web, MCP, cryptography, and Transformers dependency stack to patched releases. Three narrowly scoped NLTK, setuptools, and PyTorch advisories are tracked as exact, dated exceptions; PyTorch remains on the proven 2.11 runtime because the combined native/ML upgrade produced a full-suite process crash and could not be attributed safely to one package.

### Added

- Dashboard controls and API/CLI configuration support for the default write scope and explicit shared/global recall opt-ins. Personal-only recall remains the default.

## [3.7.6] - 2026-07-19 — Auth, upgrade, and embedding-dimension fixes

### Fixed

- Writes authenticated by the daemon capability or the dashboard install token are no longer rejected once an `api_key` file is configured. The write path ran a redundant second gate that only understood `X-SLM-API-Key`, so capability-authenticated MCP `remember` write-throughs and install-token dashboard writes / config tests returned 401 "Invalid or missing API key" whenever opt-in API-key auth was enabled. The mutation-actor gate — which already accepts the daemon capability, the install token, a matching API key, or an uncredentialed loopback caller — is now the single authoritative write boundary. (#71, #73, #74)
- Upgrading an install across a benign migration DDL change no longer leaves the daemon permanently `not_ready`. On a `ddl_sha256` mismatch for a migration already marked complete, the runner now consults the migration's `verify()`; when the schema end-state is present it reconciles the log to the current hash instead of failing readiness. Real drift with an absent schema is still surfaced as a failure. (#70)
- The LanceDB vector backend now follows the configured embedding dimension instead of a hardcoded 768, so custom OpenAI-compatible endpoints (for example 1024-d Qwen3-Embedding) no longer hit a vector-dimension mismatch on initialization. An existing store's on-disk width is always honored, keeping already-materialized data readable after a configuration change. (#72)

### Improved

- `slm setup` skips the local 768-d embedding-model download when a remote/OpenAI-compatible embedding endpoint is configured, instead of forcing an unnecessary model fetch. (#72)
- Aligned retrieval documentation and docstrings with the shipped architecture: five parallel candidate producers (semantic, BM25, temporal, spreading-activation, Hopfield) feed single-pass RRF fusion, followed by optional cross-encoder rerank and an entity-graph post-fusion score enhancement. The entity graph is not a sixth parallel candidate producer.

## [3.7.5] - 2026-07-18 — Complete Scale Engine projection parity

### Improved

- Scale Engine vector preparation now reads the supported sqlite-vec virtual-table contract and joins vectors through canonical embedding metadata.
- LanceDB projection imports are profile-scoped, lifecycle-aware, and processed in bounded batches to keep migration memory stable.
- Scale verification and fingerprints now cover the same canonical vector rows that are written to LanceDB, so a partial vector projection cannot pass parity.

## [3.7.4] - 2026-07-18 — Scale Engine projection-parity release

### Fixed

- Aligned CozoDB projection parity with SLM's logical graph-edge identity while retaining the strongest relationship weight.
- Preserved canonical SQLite history when normalizing legacy repeated graph rows into derived scale projections.
- Kept rejected projection manifests inspectable, retired replaceable stage payloads, and allowed a corrected, explicitly confirmed adoption retry.
- Removed stale CozoDB graph edges when a fact is deleted and kept shadow-error telemetry side-effect free.

## [3.7.3] - 2026-07-18 — Scale Engine integrity release

### Fixed

- Added explicit, structurally verified adoption for pre-v3.7 CozoDB/LanceDB projections.
- Added durable promotion recovery, lifecycle serialization, and a final canonical-source consistency fence.
- Made Scale Engine status distinguish installed projection paths, lifecycle state, and live daemon backend health.
- Unified shipped runtime identity metadata at the release version.

## [3.7.2] - 2026-07-16 — Reliability release

### Fixed

- Strengthened daemon-owned local write coordination across Mesh and MCP paths.
- Kept durable facts queryable when optional enrichment needs a controlled retry.
- Preserved graph-aware retrieval through the canonical fallback when sqlite-vec is unavailable.
- Bounded local embedding-worker dependency failures to prevent repeated worker respawns.
- Hardened Windows RAM reservations and cross-platform installer validation.

## [3.7.1] - 2026-07-16 — Installer-parity hotfix

### Fixed

- Included the full `plugin-src/` build inputs in the npm artifact so the npm-owned Python runtime can build with the same Codex skill data files as the PyPI artifact.
- Added a release gate that fails when any Python `data-files` build source is absent from `npm pack` output.
- Corrected first-run configuration metadata to use the installed runtime version instead of a stale historical version.
- Kept background reranker warmup informational on first run; fallback retrieval remains explicit and `slm doctor` remains the diagnostic path.

## [3.7.0] - 2026-07-16 — Release package

V3.7 packages the audit-hardening stream: fail-closed release promotion,
exact artifact testing, evidence and checksums, canonical version/license
guards, daemon identity and mutation authorization, and retrieval/ingestion
integrity fixes. Publication remains gated on the final evidence bundle and
registry verification.

## [3.6.23] - 2026-07-12 — Cross-platform data-root and maintenance hardening

### Fixed

- Resolved the server data directory from the supported environment variables instead of a hard-coded path.
- Made Langevin maintenance backfill tolerate timezone-naive `created_at` values.
- Applied the coordinated cross-platform release patch and reconciled package metadata at 3.6.23.

## [3.6.22] - 2026-06-30 — Provider response hardening

### Fixed

- Treated an empty HTTP 200 provider body as a controlled provider error instead of leaking a `JSONDecodeError`.
- Completed the remaining dashboard audit fixes included in the 3.6.22 release tag.

## [3.6.21] - 2026-06-30 — Dashboard audit and settings preservation

### Fixed

- Preserved unrelated user settings when dashboard and MCP configuration paths write updates.
- Completed the dashboard UI audit and browser-side mesh authentication repair for issue #60.

## [3.6.20] - 2026-06-26 — Remote mesh authentication repair

### Fixed

- Accepted the supported bearer-token authentication path in the mesh broker and removed the superseded validation path.

## [3.6.19] - 2026-06-24 — Plugin hook source correction

### Fixed

- Moved the session mandate hook into `plugin-src`, the actual build source, so npm prepack no longer overwrites the shipped hook with stale content.

## [3.6.18] - 2026-06-24 — Session mandate and atomic installer state

### Added

- Added the `session_init` mandate, plugin auto-install support, migration M017, and garbage-collection-safe tests.

### Fixed

- Made `settings.json` replacement atomic and hook installation idempotent across repeated installer runs.

## [3.6.17] - 2026-06-21 — Community PR round + dashboard-feedback fix + SQLite tuning

Eight community pull requests merged after line-by-line review, plus fixes for the open issues. Every change was validated against the full test suite under the real 3.12 runtime; default single-machine behavior is unchanged.

### Added

- **HTTP write-path observability** (PR #52, @barrygfox). The HTTP fast paths (`/observe`, `/remember`, the AutoCapture pipeline, the materializer) now emit `EventBus` events tagged `source_protocol="http"`, so the dashboard event stream is no longer structurally empty. New event types: `memory.observed`, `memory.captured`, `memory.dropped`, `memory.queued`. Emission is best-effort and never affects the caller's response.
- **Marker-bounded adapter writes** (PR #54, @barrygfox). `CopilotAdapter` now wraps its content in `<!-- SLM-START -->` / `<!-- SLM-END -->` markers and merges into `.github/copilot-instructions.md` instead of overwriting it, preserving user- and agent-curated content. `disable()` strips the SLM block instead of deleting the file. New `hooks/memory_protocol.py` is the shared single source of truth for the marker contract.

### Fixed

- **Dashboard feedback was completely broken** (issues #53/#59). The dashboard thumbs-up/down/pin and dwell handlers called `FeedbackCollector.record_dashboard_feedback()` — a method that did not exist, so every write raised `AttributeError` (caught by the route, so no lock leak, but the feature was dead). Implemented the method, mapping the dashboard vocabulary onto stored `(signal_type, value)` pairs; the raw query is hashed, never stored.
- **NULL columns reloaded as `[]` instead of `None`** (PR #50, @barrygfox). `_jl()` collapsed "no default" and explicit `default=None`, defeating downstream `is None` guards and causing `Mean of empty slice` warnings in the Fisher–Langevin coupling. Fixed with a `_MISSING` sentinel + an empty-array guard.
- **Lifecycle hooks hard-coded daemon port `:8765`** (PR #51, @barrygfox). Hooks now resolve the port from the per-user `~/.superlocalmemory/daemon.port` file; the non-loopback SSRF guard on `SLM_HOOK_DAEMON_URL` is preserved.
- **`atomic_write` honored a stale sync-log skip** (PR #55, @barrygfox). The on-disk file is re-hashed before a durable skip, so an out-of-band edit (`git restore`, manual edit) is no longer silently ignored.
- **Embedding/reranker workers ran single-threaded** (PR #56, @barrygfox). `OMP_NUM_THREADS` is restored in those subprocess workers (which load torch but never lightgbm, so the libomp SIGSEGV cannot occur).
- **Anthropic provider ignored `api_base`** (PR #57, @barrygfox). The Anthropic backbone now honors a configured base URL (Anthropic-compatible proxy), mirroring the OpenAI provider.
- **Dashboard screenshot committed as a raw binary** (PR #58, @MelleKoning). Converted to a Git LFS pointer per the existing `.gitattributes` rule.
- **"Test Connection" blocked for remote dashboards** (issue #40 residue). In `SLM_REMOTE` mode, an allowlisted LAN client may probe its own LAN LLM endpoint, exactly like the loopback dashboard. The SSRF guard is not relaxed for any non-allowlisted caller.

### Changed

- **SQLite endurance knobs are env-tunable** (issue #53). `SLM_DB_BUSY_TIMEOUT_MS`, `SLM_DB_MAX_RETRIES`, and `SLM_DB_RETRY_BASE_DELAY` override the defaults for operators on slow/contended I/O. Unset env is byte-identical to the prior hard-coded constants.
- **`outcome_queue` polling backs off when idle** (issue #53). The drain worker now relaxes its 0.25s poll (doubling, capped at 2s) when the queue drains empty and snaps back to 0.25s the instant there is work, reducing idle contention on the shared SQLite file.

## [3.6.14] - 2026-06-18 — Audit-hardened: memory bounds, cross-tenant cache isolation, atomic credentials

Default single-machine behavior is unchanged.

### Security

- **Cross-tenant cache isolation.** The optimize proxy cache now derives a per-credential tenant from the raw inbound API key (before header redaction); two users sending the same prompt with different keys never share a cache entry, and requests with no credential are never cached. Previously every proxy response was keyed under a single shared `default` tenant — on a LAN-shared proxy that could serve user A's completion to user B.
- **Hardened the isolation against internal hook errors.** A tenant-aware cache hook is never silently downgraded to the shared namespace when it raises an internal error — the safe path is a cache miss, decided by signature inspection rather than catching an ambiguous `TypeError`.
- **Vertex cache keys isolate by project + region.**

### Fixed — memory (bounded-memory lifeline)

- **Bounded the optimize caches.** Per-tenant LRU caps on the semantic vector index and the boundary-MLE cache, plus a cap on the *number* of tenants held in memory (centroid + index shards). Eviction is lossless — the DB remains the source of truth and evicted tenants rebuild on next access. Prevents unbounded RAM growth on long-lived shared-proxy daemons.
- **Restored the SAFE-CACHE adversarial defense**, which a 3-tuple unpack bug had been silently disabling on every warm-start with vectors present.

### Fixed — reliability

- **Atomic, 0600 credential writes** (`cloud_backup`): no world-readable window, no torn-write corruption of the credential store, and a fixed `UnboundLocalError` that broke the credential fallback entirely on keyring-less hosts (headless Linux / minimal Docker).
- **ObserveBuffer** surfaces flush failures and reports an honest `evaluated/captured/failed` count instead of treating skipped items as successes.
- **Cloud embedding** reuses a pooled HTTP client instead of opening a fresh TLS connection per call.
- **`check_status`** distinguishes a corrupt `settings.json` (`installed=None`) from "not installed".

### Fixed — packaging / platform

- **Cross-platform plugin launcher** (POSIX + Windows) and a Windows venv bootstrap, so the plugin's MCP server resolves the correct `slm` binary on Windows (`Scripts/slm.exe`) as well as POSIX.
- **Declared `tomli-w`** so the codex IDE integration can write its `.codex/config.toml`; previously `connect_ide('codex')` failed silently because the TOML writer was never a declared dependency.
- Version reconciled to **3.6.14** across `package.json`, `pyproject.toml`, and `__init__.py`; a consistency test guards against future skew.

## [3.6.13] - 2026-06-14 — Hotfix: MCP server failed to start after upgrade

### Fixed

- **MCP server (`slm mcp`) failed to start in Claude Desktop / Cursor right after an upgrade** with errors like `Unexpected token 'S', "SuperLocal"... is not valid JSON`. The one-time post-upgrade banner (and the data-migration notice) were written to **stdout**, which corrupts the MCP stdio JSON-RPC stream on the first `slm mcp` launch after a version change. The banner now goes to **stderr** and is skipped entirely on the `slm mcp` path, so stdout carries only JSON-RPC. Added a regression test. (Anyone hit by this on 3.6.12: `pip install -U superlocalmemory` / `npm i -g superlocalmemory` then restart your MCP client.)

## [3.6.12] - 2026-06-14 — Distributed-ready + stability fixes

Makes SuperLocalMemory work correctly across a LAN / distributed deployment (issues #39, #40) and fixes a set of stability and security defects. Default single-machine behavior is unchanged.

### Added

- **`SLM_REMOTE=1` — one-switch LAN mode** (default OFF). When enabled, SLM serves the dashboard install token to allowlisted LAN clients, runs the MCP transport statelessly so a gateway/hub can forward tool calls, allows trusted LAN dashboard origins, and exempts the trusted LAN dashboard from rate limiting. LAN access stays gated by `SLM_MCP_ALLOWED_HOSTS`. Granular flags: `SLM_MCP_STATELESS=1`, and tunable rate limits `SLM_RATE_LIMIT_WRITE` / `SLM_RATE_LIMIT_READ` / `SLM_RATE_LIMIT_WINDOW`. See `docs/distributed-deployment.md`.
- **`slm search`** CLI command (parity with the MCP `search` tool).

### Fixed — Distributed / LAN (#39, #40)

- **The Brain page now loads from a remote browser** on the LAN (the install-token endpoint serves allowlisted LAN clients in remote mode instead of being loopback-only).
- **Mesh tools no longer fail with `-32600 Session not found`** when called through an MCP gateway/hub (the transport can now run stateless so the session id need not be replayed).
- **Custom LLM endpoints (llama.cpp / LM Studio / Azure) can now be configured from the dashboard** — the Settings page shows, sends, and saves the endpoint, and switching mode actually persists.
- **The dashboard rate limit (`429 Too Many Requests`) is now configurable** and trusted LAN clients are exempt in remote mode.

### Fixed — Stability & security

- **Authentication now fails closed.** A failure to install the auth gate could previously leave write endpoints unauthenticated; it now logs and denies non-loopback writes instead.
- **Mesh peer registration fixed** — sessions now register with the correct peer id, so heartbeat, direct messages, and inbox work reliably (previously they could silently target a non-existent peer).
- **`SLM_MESH_SHARED_SECRET` is now enforced** on inbound mesh requests from non-loopback callers.
- **The cache no longer raises on a corrupted or wrong-key entry** — it degrades to a cache miss.
- **SSRF protection** added to the provider connection test (cloud-metadata and internal addresses are blocked for remote callers; the local dashboard can still test local/LAN endpoints).
- **Mode B no longer silently falls back to Mode A** when using a keyless local LLM endpoint.
- **Memory search no longer errors on punctuation** (`?`, `-`, quotes, etc.).
- **Mode B honors the configured LLM endpoint and timeout** in summarization and consolidation (previously hardcoded to localhost).
- **Math-health dashboard reports real status** instead of always showing green.
- Mesh lock release and inbox now behave correctly (no false success, no re-listing of already-read messages); switching profile takes effect immediately for recall.

### Removed

- Removed legacy dead code (an unused in-process daemon handler and superseded duplicate API routes) for a cleaner, more maintainable codebase. No functional change. — Optimize Everywhere: three surfaces (proxy · MCP tools · skill)

Cache + compress across **every setup** — proxy, MCP tools, or skill. Five new MCP tools land directly inside `slm mcp` (no proxy, full 1M context window preserved). A new `slm-optimize` skill makes compression and routed-result caching zero-config for Claude Code users. Overclaim in prior docs fixed; three-surfaces table added.

### Added — Surface B: MCP Optimize Tools (proxy-free)

Five new tools registered in `slm mcp` from v3.6.11+:

- **`slm_compress`** — compress text or tool output. `mode=normalize` is lossless whitespace normalization; `mode=auto`/`aggressive` delegates to the existing CompressRouter engine. Lossy + reversible stores the original in CCR and returns a `ccr_id`. Content >1 MB is stored unreversed. All fail-open.
- **`slm_retrieve`** — recover the exact original bytes from a `ccr_id` UUID4 returned by `slm_compress`. Validates UUID format before lookup.
- **`slm_cache_set`** — cache any string result the agent routes through SLM (file reads, bash output, search results, sub-model calls). Key is SHA-256 namespaced `mcpkv:{agent_id}:{key}` — no cross-agent collisions. TTL default 24 h.
- **`slm_cache_get`** — retrieve a cached result by key. Returns `hit:True/False`. Increments in-module `_kv_hits`/`_kv_misses` counters for stats.
- **`slm_optimize_stats`** — session compression + cache statistics. Proxy counters read from `CacheDB.metrics_load()` (daemon-persisted, accurate across restarts); KV counters are in-module for this MCP process session.

All five are **fail-open**: any internal error returns `{ok: False, note: <error>}` with the original content unchanged — never raises to the agent.

### Added — Surface C: slm-optimize Skill (zero-config)

- **`skills/slm-optimize/SKILL.md`** and **`ide/skills/slm-optimize/SKILL.md`** — agent-behavior instruction file. Eight behavioral rules: compress CLAUDE.md at session start, compress large tool outputs via `slm_compress`, KV-cache repeated file reads and bash/search results, recover originals with `slm_retrieve`, never-compress list (secrets, JSON, code/Edit/Write outputs), emit stats on request, fail-open on `ok:False`. Compatible with Claude Code, Cursor, Antigravity, Codex, and any IDE that supports MCP tool calls.
- **`skills/slm-optimize/README.md`** — human install guide: prerequisites, install steps, activation options, feature table, and explicit "what it does NOT do" section.

### Changed — `CacheDB` (new public method)

- **`CacheDB.get_value(cache_key, tenant_id)`** added to `optimize/storage/db.py` — pure `SELECT` lookup with no `hit_count` side-effect (unlike `get()`). Used by `slm_cache_get` to avoid inflating proxy cache counters when agents read KV entries. Fail-open: returns `None` on any SQLite/decryption/zlib error.

### Changed — MCP server registration

- Five optimize tool names added to `_ESSENTIAL_TOOLS` frozenset in `mcp/server.py` (v3.6.11 Surface B). Without this the `_FilteredServer` wrapper silently drops tools whose names are not in the set.
- `register_optimize_tools(_target)` call added after other `register_*` calls.

### Fixed — Overclaim in README / docs

- Replaced "Save up to 90% on every LLM API call" headline with accurate three-surfaces framing: proxy (full-turn caching on metered API), MCP tools (routed-result caching + compression), skill (auto-applied compression). Hard constraint documented: primary Claude conversation turn cannot be cached without a proxy — never implied otherwise.

## [3.6.10] - 2026-06-14 — Optimize correctness (cache + lossless compression) · MCP per-agent identity · runtime toggles · benchmark + shadow-capture · Issue #38

This release makes the **Optimize** subsystem (the HTTP proxy that caches and compresses LLM API calls) correct, observable, and **independently controllable at runtime**, adds **per-agent identity** to the HTTP MCP transport, ships a **benchmark + shadow-capture** harness that proves the cache and compression behaviour, and fixes GitHub issue #38. Cache and compression remain **default-OFF** and are now separately toggleable from the dashboard.

### Added — Independent runtime control of cache vs compression

- **Cache and compression are separate switches**, both live at runtime from the dashboard — enable caching only, compression only, both, or neither, without restarting the daemon. The config watchdog rebuilds the proxy hook chain in place on change.

### Added — MCP per-agent identity over HTTP (`/mcp/{agent_id}`)

- **Per-agent attribution without per-agent processes.** The HTTP MCP endpoint accepts an agent-id path segment — `http://127.0.0.1:8765/mcp/claude`, `/mcp/hermes`, `/mcp/gemini`, etc. The daemon extracts it (root_path-aware ASGI wrapper) into a per-request `ContextVar`, so `remember`, `recall`, `observe`, `delete_memory`, `update_memory`, `session_init`, and event emission all tag the correct agent. Many agents share one daemon instead of one `slm mcp` stdio process each. Bare `/mcp/` is unchanged → default `mcp_client` (backward compatible). Precedence: URL path → `SLM_AGENT_ID` env (stdio) → `mcp_client`. URL agent-ids are sanitized (charset-restricted, 64-char cap). See `docs/distributed-deployment.md`.

### Added — Benchmark + shadow-capture (`benchmarks/optimize/`)

- **Correctness benchmark** drives the shipped cache + compression code: exact-cache replay is 100% hit + byte-identical, exact false-hit rate is **0** (the wrong-answer guard), semantic-tier wiring honours its threshold, and safe-mode compression is **lossless** for JSON/code/prose (code forwarded unchanged). Enforced in CI by `tests/optimize/test_benchmark.py`.
- **Shadow-capture mode** (`SLM_OPTIMIZE_CAPTURE=1`): pure-passthrough proxy records real `{request, response, model, tokens, content_type}` exchanges to `~/.superlocalmemory/optimize_capture.jsonl` (0600, `O_NOFOLLOW`, git-ignored, 1 MB/side cap, secrets never recorded) for replay into the benchmark. No cache/compress while capturing.

### Changed — Compression rebuilt on a research-backed layered design

- **Removed the homegrown extractive JSON/code compressors** (they truncated JSON strings, capped arrays, and stubbed code bodies — lossy and unsafe). Safe mode is now **lossless** (whitespace + compact-JSON normalization only; code untouched). Aggressive mode adds **LLMLingua-2** (`microsoft/llmlingua-2-xlm-roberta-large-meetingbank`) for **prose only** — never code, numbers, structured data, instructions, or the current turn. Dead `compress_json`/`compress_code` toggles removed.

### Fixed — Cache correctness & observability

- **Semantic cache tier is now wired** into the proxy `get/check/set` path (was dead code); default-off, conservative 0.98 return threshold, benchmarked false-hit guard. See `docs/optimize-config.md` for threshold-tuning guidance.
- **Token accounting corrected** — input tokens (the biggest save) and real output tokens are now counted on cache hits instead of 0/estimates.
- **Cache survives machine-id changes** — the AES-GCM key/salt is persisted (0600), fixing the total-miss after VM clone / container / OS reinstall.
- **UI opt-in is real** — a `proxy_enabled` toggle now actually mounts the proxy.

### Fixed — Issue #38 (frontend)

- **Brain page no longer stuck on "Couldn't load Brain"** on a healthy backend — pane activation fires `fetchBrain` and reads the install token from the same source as the working endpoints.
- **"Test Connection" no longer 401s on an empty API key** in no-auth (Mode B) — when the key is empty no `Authorization` header is sent.

### Security (v3.6.10 audit, Stage 8/9)

- Capture file: `O_NOFOLLOW` + unconditional `0600` (symlink-append + TOCTOU closed); in-memory stream accumulator bounded (CWE-400); synchronous capture writes offloaded off the event loop; `extract_usage` uses an explicit provider allowlist (no silent mis-parse). URL agent-ids sanitized at the single extraction chokepoint.

## [3.6.9] - 2026-06-11 — Full 7-layer recall quality · event-loop safety · health watchdog

This release fixes seven GitHub issues, one critical production incident, five post-implementation audit bugs, and two event-loop deadlocks introduced in v3.6.7. All 7 retrieval layers (semantic, BM25, temporal, spreading activation, Hopfield, entity graph, cross-encoder reranker) now operate at full designed quality with no capability tradeoffs.

### Fixed — Production incident

- **BUG-A (CRITICAL): Health monitor RSS watchdog no longer kills the embedding worker.** On machines with <16 GB RAM the hardcoded 2500 MB budget caused the watchdog to kill the ~1 GB ONNX embedding worker during recall bursts. Semantic channel silently scored 0.0, recall fell back to keyword-only FTS5/BM25 ("DEGRADED MODE"), and the v3.6.8 health monitor reported false-healthy because it checked worker liveness rather than semantic signal quality. Fixed by: (1) defaulting the budget to 40% of physical RAM (floor 2500 MB) with `SLM_RSS_BUDGET_MB` env override; (2) protecting the embedder from the kill list — the reranker is targeted first as it can be recreated without losing recall quality; (3) adding `HealthConfig` dataclass and `SLMConfig.load()` parsing so `config.json` `"health"` keys now actually take effect.

### Fixed — GitHub issues

- **#34: Mesh tools no longer deadlock the daemon.** All 8 async mesh MCP tools called blocking `urllib.urlopen` loopback HTTP against the daemon's own `/mcp` endpoint introduced in v3.6.7. From inside the event loop this self-deadlocked uvicorn's single-thread executor, causing a graceful-shutdown timeout that killed the daemon. All 8 call sites wrapped in `asyncio.to_thread`. MCP lifespan hardened so a tool-level exception cannot propagate to uvicorn's shutdown handler. `heartbeat_active` and `registered` return live state instead of hardcoded literals.
- **#35: `session_init` now returns a `session_id`.** Three spots fixed: (1) `tools_active.py` — `session_init` now passes `session_id` through to callers; (2) `engine.py` `store_fast` — lifts `session_id` from metadata onto the `MemoryRecord` row so facts are correctly attributed to sessions; (3) `close_session` — queries the DB for the most recent session instead of chasing a phantom `_last_session_id` that was never assigned, and `summary_events_created` now returns real counts.
- **#36-1: HTTP MCP now reachable from LAN hosts.** The new `SLM_MCP_ALLOWED_HOSTS` env (opt-in, default localhost-only) overrides FastMCP's DNS-rebinding protection that rejected non-`127.0.0.1` `Host` headers on LAN deployments. Accepts comma-separated `host:port*` patterns or `*`. Security default is unchanged — the endpoint stays localhost-only without explicit opt-in.
- **#36-2: `slm mcp` and the HTTP daemon no longer race for port 8765.** `ensure_daemon` now checks TCP connectivity in addition to PID file + HTTP health, detecting systemd-started daemons mid-startup before attempting a second bind. `SLM_DAEMON_PORT` is now fully wired end-to-end (previously only read in `commands.py` URL construction, ignored in the actual uvicorn bind and `_start_daemon_subprocess`). Wrapped in `try/except ValueError` so a malformed env value fails with a clear message rather than a silent zero-port bind.
- **#33 + #37: Environment variable reference table published.** All ~90 `SLM_*` variables documented in `docs/distributed-deployment.md` with type, default, scope, and example. Closes both issues.
- **#32: Python version requirement corrected.** Docs previously stated "3.10 or later" — the codebase enforces 3.11+. Updated `getting-started.md`, added Ubuntu 22.04 deadsnakes install path and a new `docs/install-linux.md`.

### Fixed — Event-loop blocking (post-v3.6.7 audit)

The v3.6.7 in-process HTTP MCP transport changed the execution context of all MCP tools from stdio subprocess threads to async event-loop coroutines. Three core tools made blocking HTTP or I/O calls that safe in a subprocess become event-loop deadlocks in the new context.

- **`session_init` no longer blocks the event loop.** `pool_recall` called `DaemonPoolProxy.recall` which uses blocking `urllib.urlopen` internally. Wrapped in `asyncio.to_thread`.
- **`observe` no longer blocks the event loop.** `auto.capture()` is a synchronous function that makes an internal HTTP call. Wrapped in `asyncio.to_thread`.
- **`remember` no longer blocks the event loop.** Both `is_daemon_running()` (file-system check + HTTP probe) and `daemon_request()` (blocking HTTP POST) wrapped in `asyncio.to_thread`.

### Fixed — Post-implementation audit (5 bugs)

- **`close_session` crash eliminated.** `tools_active.py` `close_session` called `engine._db._get_conn()`, a private method removed in a prior refactor. Changed to the public `engine._db.execute()` API.
- **`TransportSecuritySettings` import no longer fails on older MCP SDK versions.** The import was at module level in `unified_daemon.py`, causing an `ImportError` on MCP SDK < 1.27. Moved inside the `if _mcp_allowed:` conditional so it only loads when the HTTP transport is actually being activated.
- **`SLM_DAEMON_PORT` no longer silently becomes 0 on invalid input.** `int(os.environ.get("SLM_DAEMON_PORT", "") or 8765)` evaluated to `int("")` → `ValueError` → port 0. Wrapped in `try/except ValueError` with a fallback to 8765 and a log warning.
- **Health monitor cmdline truncation increased.** `cmdline[:80]` silently dropped long Python command lines (common with virtualenv paths), producing false "not SLM" negatives. Increased to `cmdline[:200]`.
- **Daemon `_DEFAULT_PORT` no longer crashes on malformed env.** Same `ValueError` guard added to the module-level `_DEFAULT_PORT` assignment in `cli/daemon.py`.

### Changed — Recall performance (zero quality tradeoff)

- **SpreadingActivation: 418ms → 36ms (12×).** Neighbor lookups for each graph node are now cached across propagation iterations. The neighbor list is static within a single recall — re-querying SQL per iteration (up to ~120 queries per propagation) was pure waste. The cache is local to the call, so correctness is unchanged.
- **`fast=True` deprecated.** `fast=True` was added in v3.4.40 when SpreadingActivation took 418ms. With SA now completing in ~36ms, `fast=True` (which disables SA) is actually *slower* than `fast=False` and reduces recall quality by dropping a full retrieval channel. `MemoryEngine.recall()` now logs a `WARNING` and silently treats `fast=True` as `False`. The parameter is retained for API backward compatibility and will be removed in v3.7.x. All built-in callers already passed `fast=False`.
- Hopfield `prefilter_candidates` and entity-graph scoring candidates retain their original designed values (1000 and 100 respectively) — no quality tradeoffs were made in pursuit of latency targets.

### Added

- `HealthConfig` dataclass in `core/config.py` and `"health"` section parsing in `SLMConfig.load()`.
- `SLM_RSS_BUDGET_MB` environment variable for operator control of the health watchdog kill threshold.
- `docs/distributed-deployment.md` — complete guide for LXC/container/multi-machine setups with full `SLM_*` environment variable reference (closes #33 + #37).
- `docs/install-linux.md` — Ubuntu 22.04 / Debian install guide with venv, pipx, and pyenv paths plus a systemd unit template.

## [3.6.8] - 2026-06-11 — Runtime recall-health monitor (self-healing recall)

### Fixed
- **Silent recall degradation eliminated.** On a long-running daemon the cold full-fusion recall could exceed the MCP pool's 30s timeout, so `session_init` silently fell back to FTS5/BM25 keyword-only ("DEGRADED MODE") — observed 7× in 2 days in production logs. Two root causes are now repaired in-life rather than only at boot:
  - **Page-cache eviction:** the graph/`association_edges` table gets evicted under memory pressure, so the first recall after idle re-reads it from disk (15–24s+).
  - **Warm-but-broken embedder:** `OllamaEmbedder.embed` returns `None` on a transient Ollama failure while the boot `_embedding_warm` flag still reports `True`; with `q_emb is None` the engine skips the semantic, hopfield and spreading_activation channels, silently degrading to keyword-only (semantic score `0.0` on every result).

### Added
- **`server/recall_health.py` — runtime recall-health monitor** (industry-standard 3-tier, validated against Ollama keep-alive, Chroma's active heartbeat, LangChain's circuit breaker and the K8s liveness/readiness split):
  - **Tier 1 — re-warm:** fires a real `engine.recall` every 5 min to keep the graph page cache hot and nomic-embed resident.
  - **Tier 2 — readiness probe:** asserts the semantic channel actually fired (`max semantic > 0`); rows-with-`semantic==0` everywhere is the warm-but-broken signature.
  - **Tier 3 — circuit-breaker self-heal:** resets the embedder's cached `_available` flag (the "available once, cached forever" bug), re-exercises `embed()`, tracks consecutive failures, and logs **CRITICAL** so degradation is never silent.
- **`/health` now reports `recall_health`** (`recall_healthy`, `consecutive_failures`, `total_heals`, `checks`, `last_semantic_score`) — degradation is visible to operators, not hidden.
- 8 new tests in `tests/test_core/test_recall_health.py`.

## [3.6.7] - 2026-06-10 — MCP Streamable-HTTP Transport (Embedded)

### Added
- **Embedded MCP HTTP Transport:** The FastMCP server is now mounted directly inside the unified daemon at `/mcp`. All MCP clients (Claude Code, subagents, desktop, Hermes) now share a single daemon process instead of spawning separate `slm mcp` subprocesses per connection, eliminating process overhead and orphaned process risks.
- **Graceful Fallback:** If the HTTP mount fails, the daemon continues to operate normally, preserving stdio transport compatibility.

### Changed
- **Thread Suppression in Daemon Context:** Three background threads that are safe in a standalone `slm mcp` subprocess but harmful inside the daemon are now suppressed when `SLM_MCP_EMBEDDED=1`:
  - `mcp-warmup` thread (prevents duplicate LIGHT engine creation)
  - `parent-watchdog` thread (prevents accidental daemon termination via `os._exit(0)`)
  - `stdin-eof-monitor` thread (irrelevant inside the daemon process)
- **Session Manager Idempotency:** Added defensive reset of `_session_manager` during app creation to guarantee safe re-initialization if the app factory is called multiple times in the same process.

### Fixed
- **Lifespan Ordering:** Ensured the MCP Streamable-HTTP session manager lifecycle is correctly wrapped in an `AsyncExitStack` within the daemon's lifespan, preventing "Task group is not initialized" errors on `/mcp` requests.
- **Route Prefix Stripping:** Explicitly set `streamable_http_path="/"` on the FastMCP instance so that FastAPI's mount prefix stripping correctly routes requests to the sub-app's root endpoint.

## [3.6.6] - 2026-06-10 — Recall precision & memory hygiene

Memory means providing the best data, not the most data. v3.6.6 makes recall
output disciplined and the write path quality-gated, with full parity across
MCP, CLI, the daemon HTTP route, the in-process adapter, and the WorkerPool
fallback (identical output regardless of surface or mode A/B).

### Added

- **Evidence floor (recall):** results must earn retrieval evidence — semantic
  cosine ≥ 0.60, or BM25 / entity-graph / temporal signal, or a pinned fact.
  Associative-only channels (spreading-activation, hopfield) no longer fabricate
  matches. A query with no confident match returns an empty result set plus
  `no_confident_match: true` instead of filler. Config:
  `retrieval.evidence_floor_enabled`, `retrieval.min_semantic_evidence`.
  Kill-switch: `SLM_RECALL_NO_FLOOR=1`.
- **Recall output budget:** per-fact content clamp (default 2,400 chars,
  head+tail preserved) and per-response budget (default 12,000 chars; remaining
  results returned as stubs). New optional `full=true` parameter bypasses
  clamping; clamped results carry `truncated: true`. Config:
  `retrieval.recall_per_fact_max_chars`, `retrieval.recall_total_max_chars`.
- **source_content discipline:** `source_content` defaults to a ≤280-char
  preview (`include_source=true` restores full); internal prompt-template
  content is never returned.
- **Ingest gate (remember):** content over 24,000 chars is stored as a
  head+tail-clamped fact while the full original is preserved in the source
  memory record; content over 1MB is rejected. Prompt-template text can no
  longer be stored as a memory. Config: `store.max_verbatim_chars`,
  `store.max_ingest_bytes`. Kill-switch: `SLM_INGEST_NO_GATE=1`.
- **Core-block hygiene:** core memory blocks now deduplicate lines at compile
  time, drop low-quality/template source facts, enforce a per-block char cap,
  and recompile on the daily maintenance schedule.

### Compatibility

- All MCP/HTTP/CLI signatures unchanged; new parameters and response fields are
  additive. No database schema migrations. Every new behavior has a config
  field and an environment kill-switch.

## [3.6.5] - 2026-06-09 — Dependency-check hardening

### Fixed

- Dependency version check no longer eager-imports `torch` into every process
  (caused a Python 3.14 test segfault and Apple-Silicon memory blow-up); now
  uses `importlib.metadata.version()`.

## [3.6.4] - 2026-06-09 — Memory-integrity & reliability hardening

### Fixed

- **`remember` write-path integrity:** fact storage is now idempotent across all memory
  lifecycle states and every write path — storing the same fact twice is one fact. A transient
  backend error during extraction or consolidation can no longer leave a memory without a
  retrievable fact (graceful fallback).
- **Graph & vector consistency:** edges and embeddings stay correct as memories age,
  consolidate, and are archived (no stale or orphaned graph/vector entries influencing recall).
- **MCP stdio stability:** resolved a connection-lifecycle edge case that could prematurely
  end a session with strict MCP hosts.

### Performance

- Faster recall on large knowledge bases; tighter memory bounds in hot paths.

### Internal

- Expanded automated test coverage for write-path and graph integrity.

## [3.6.3] - 2026-06-08 — Cache + compression now work for Claude Code, Claude Desktop, Codex CLI

### Fixed

- **CRITICAL — Cache permanently bypassed for ALL tool-bearing clients (Claude Code, Claude Desktop, Codex CLI):**
  `anthropic_surface.py` and `openai_surface.py` both wrapped every cache operation with
  `if not has_tools and proxy.hooks.cache:`. Because Claude Code ALWAYS sends a `tools` array,
  caching was structurally impossible — zero savings regardless of how many identical prompts
  were sent. Fix: removed all four `has_tools` guards across both surfaces. Cache now fires
  unconditionally for every request on both streaming and non-streaming paths.

- **CRITICAL — Anthropic streaming SSE parser returned `None` for tool_use responses:**
  `_parse_sse_to_json()` only accumulated `text_delta` events. Any response containing a
  `tool_use` content block (every Claude Code response) caused the parser to emit an empty
  content array and return `None`, meaning the completed SSE stream was never stored even if the
  `has_tools` guard had been removed. Full rewrite: the parser now tracks content blocks by
  index, handles both `text_delta` and `input_json_delta` events, and assembles complete
  `tool_use` entries (with `id`, `name`, `input` JSON object) in the stored JSON. Returns
  `None` only on genuinely incomplete streams (missing `message_start` or `message_stop`).

- **CRITICAL — Anthropic SSE cache replay did not emit tool_use blocks:**
  `_sse_from_cached_json()` only replayed `text` content blocks. Tool-use blocks were silently
  dropped, producing a truncated response on cache hits. Fixed: the replay function now handles
  `tool_use` blocks — emits `content_block_start` with `{type:"tool_use", id, name, input:{}}`,
  then `input_json_delta` chunks (50-char pieces), then `content_block_stop`. Clients receive
  a byte-for-byte equivalent of the original SSE stream.

- **CRITICAL — OpenAI SSE parser returned `None` for tool_calls responses:**
  `_parse_openai_sse_to_json()` detected `tool_calls` in the delta and returned `None`
  immediately. OpenAI-compatible clients (Codex CLI, Antigravity) were therefore never cached.
  Fixed: parser now accumulates `tool_calls` by `choice_index → tc_index → {id, type, function}`
  and stores them in the assembled `chat.completion` JSON. Tool call arguments are joined from
  streaming `arguments` deltas.

- **CRITICAL — OpenAI SSE cache replay dropped tool_calls entirely:**
  `_openai_sse_from_cached_json()` only replayed text content. Tool calls were silently dropped.
  Fixed: replays `tool_calls` as proper OpenAI SSE delta events — first chunk with role +
  tool_call headers (id, type, name, empty arguments), then argument chunks (50-char pieces),
  then finish chunk. Preserves the streaming contract with clients.

- **CompressRouter never instantiated — `compress_hook=None` always:**
  `_load_hooks()` in `server.py` had dead code: `if config.compress_enabled: pass`. The
  `CompressRouter` singleton was never created, so compression was silently a no-op for every
  session since v3.6.0. Fixed: `_load_hooks()` now calls `CompressRouter.get_instance()` and
  wires it into the `HookChain`. Daemon log now correctly reports `compress_hook=CompressRouter`.

- **MetricsCollector never wired to CompressRouter — `compress_runs=0` always:**
  `CompressRouter.set_metrics()` was never called during proxy startup, so
  `_metrics_counters=None` permanently. Result: `compress_runs` counter was always 0 in the
  dashboard even when compression was running. Fixed: `_load_hooks()` calls
  `compress_hook.set_metrics(MetricsCollector.get_instance())` immediately after instantiation.

- **`on_compress` signature mismatch — metrics counter never incremented:**
  `CompressRouter._compress_messages()` called `self._metrics_counters.on_compress(saved, lossy)`
  where `saved` was bytes-saved and `lossy` was a bool. `MetricsCollector.on_compress()` expects
  `(bytes_original, bytes_after)`. The mismatch meant `compress_runs` and `bytes_saved` were
  always wrong even after wiring. Fixed: caller now passes `(before_tokens, after_tokens)`.

- **`is_tool_msg` in `CompressRouter` skipped ALL user messages from compression:**
  The original guard was `is_tool_msg = (role == "tool" or role == "user")`. This silently
  skipped every `user` turn, including long tool-result messages (the main source of savings
  in Claude Code sessions). Fixed: only OpenAI `role=="tool"` messages are skipped. Anthropic
  `tool_result` blocks (embedded in user message content arrays) are now compressed by
  `_compress_content_block()`, which handles the nested structure correctly.

### Tests

- `tests/optimize/proxy/test_openai_surface.py`: updated `test_parse_openai_sse_to_json_tool_calls_returns_none`
  → renamed to `test_parse_openai_sse_to_json_tool_calls_cached`, asserts valid JSON returned
  with `tool_calls` array preserved instead of `None`.
- `tests/optimize/proxy/test_server.py`: updated `test_load_hooks_compress_enabled_placeholder`
  → renamed to `test_load_hooks_compress_enabled_loads_router`, asserts `hooks.compress is not None`
  and `isinstance(hooks.compress, CompressRouter)`.
- All 83 proxy tests pass (0 failures).

### Documentation

- `docs/proxy-setup.md`: removed "Cache fires only for requests WITHOUT tools" caveat. Updated
  "What Gets Cached" table — Claude Code, Claude Desktop, Codex CLI now show `✓ Yes`. Added
  explanation of how tool-use caching works (SSE accumulate → parse → store → replay as SSE).
  Updated troubleshooting section — removed stale "tool-bearing requests are bypassed" note,
  added actionable checklist for diagnosing zero-savings scenarios.

---

## [3.6.3] - 2026-06-08 — Proxy streaming cache fix for Anthropic, OpenAI surfaces

### Fixed

- **CRITICAL — Anthropic streaming cache never populated (miss permanently 0 savings):**
  `anthropic_surface.py`'s streaming path called `_stream_forward()` (no-op passthrough)
  instead of the new `_stream_and_cache_forward()`. Claude Code, AGY, and every other
  streaming Anthropic client could never populate the cache because the response body was
  never accumulated. Cache was always empty, `tokens_saved` was always 0, regardless of how
  many identical prompts were sent. Fix: streaming path now checks cache on the way in
  (`_safe_cache_check`), runs compression on the request body, and passes a `store_callback`
  to `_stream_and_cache_forward()` that accumulates the SSE stream, parses it via
  `_parse_sse_to_json`, and stores the assembled JSON message after `message_stop` is seen.
  Second identical streaming call returns a properly re-emitted SSE stream from cache
  (verified: `msg_id` identical, no upstream call on hit).

- **CRITICAL — OpenAI streaming surface: cache bypassed + `_safe_compress` NameError:**
  `openai_surface.py` had the same streaming bypass bug AND a missing import — `_safe_compress`
  was called on the non-streaming compression path but never imported, causing a silent
  `NameError` on any non-streaming request with compression enabled. Both issues fixed:
  (1) streaming path now wires `_stream_and_cache_forward` with `_parse_openai_sse_to_json`
  and `_openai_sse_from_cached_json` helpers (OpenAI SSE format differs from Anthropic's —
  uses `[DONE]` sentinel and `chat.completion.chunk` objects). (2) `_safe_compress` added
  to imports. Cache hit on OpenAI streaming calls now returns a re-emitted SSE stream with
  proper `chat.completion.chunk` events and `[DONE]` terminator.

- **`_stream_and_cache_forward` completion marker was Anthropic-only:**
  The `finally` block checked for `b"message_stop"` to detect a complete stream before
  calling `on_complete`. OpenAI SSE streams end with `data: [DONE]\n\n` — not `message_stop`.
  Result: OpenAI streaming responses were never stored in cache even after the fix above
  because the `on_complete` callback was never fired. Fixed by checking both markers:
  `b"message_stop"` (Anthropic) OR `b"[DONE]"` (OpenAI / any compatible provider).

- **`_stream_and_cache_forward` redundant join:** `full = b"".join(acc)` recomputed the
  join that `_joined` had already computed. Fixed to reuse `_joined` directly.

- **`server.py` version string stuck at `"3.6.0"`:** `_PROXY_VERSION` was not updated
  during the 3.6.1 and 3.6.2 releases. Fixed to `"3.6.3"`. The `/health` endpoint now
  correctly reports `"version":"3.6.3"`.

- **`CacheManager.get()` returned `None` on miss, discarding the cache key:** Store
  condition `cache_result.cache_key` was always falsy on miss because `get()` returned
  `None` (no `CachedResponse` object). Non-streaming responses after a miss were never
  stored. Fixed: `get()` now returns `CachedResponse(hit=False, data=None, cache_key=key)`
  so the key propagates to the store condition.

- **`CacheManager.check()` never called `MetricsCollector.on_miss()`:** Miss events were
  not counted, so `hits/(hits+misses)` was always 0 in the dashboard. Fixed: `check()`
  calls `MetricsCollector.get_instance().on_miss()` when `result.hit is False`.

### Added

- `_parse_openai_sse_to_json(sse_bytes)`: assembles OpenAI streaming chunks into a
  single `chat.completion` JSON for cache storage. Handles multi-index choices, usage
  capture, `tool_calls` detection (never caches tool responses), and `[DONE]` sentinel.
- `_openai_sse_from_cached_json(cached_bytes)`: replays a stored `chat.completion` as
  a proper OpenAI SSE stream for cache-hit responses. Emits role chunk, content chunks
  (100-char batches), finish chunk, and `[DONE]`. Preserves the streaming contract with
  clients (Codex CLI, Antigravity, openai-python).
- `docs/proxy-setup.md`: comprehensive per-CLI proxy activation guide covering Claude Code
  CLI, Claude Desktop, Cursor, Windsurf, AGY/Antigravity, Gemini CLI, Codex CLI, Python
  anthropic/openai SDK, Node.js SDK, LangChain, LlamaIndex, SDK adapter, and raw curl.
  Includes an honest "What Gets Cached" table showing which clients benefit from caching.

### Tests

- `tests/optimize/proxy/test_openai_surface.py`: 9 new tests covering
  `_parse_openai_sse_to_json` (complete stream, missing `[DONE]`, tool calls, empty bytes,
  usage capture) and `_openai_sse_from_cached_json` (roundtrip, bad JSON, wrong object
  type) plus an end-to-end streaming cache miss→store→hit cycle.
- All 583 optimize tests pass (4 skipped — platform-specific).

---

## [3.6.2] - 2026-06-08 — wrap dry_run fix for config-file mechanism (macOS CI)

### Fixed
- **`slm wrap` `config-file` dry_run fails on machines without VS Code installed:** `wrap_agent()`
  with `mechanism="config-file"` called `_vscode_user_dir()` before the `if dry_run: return 0`
  guard. On CI runners (and any machine without VS Code), `_vscode_user_dir()` returns `None`,
  causing the function to return 1 with "[slm wrap] VS Code user dir not found" even for
  `dry_run=True` calls that never need the path to exist. Fix: moved `if dry_run: return 0`
  to before the `_vscode_user_dir()` lookup — consistent with the same pattern already applied
  to the `env` mechanism in v3.6.1.

---

## [3.6.1] - 2026-06-07 — Optimize module fixes: proxy liveness probe, UI tab init, PyPI CI unblock

### Fixed
- **`slm proxy` AttributeError — wrong lifecycle function name:** `proxy_cmd.py` called
  `lifecycle.ensure_running(port=port)` which does not exist. The function signature is
  `ensure_proxy_running()` and is designed for daemon-internal use only (requires
  `_store` to be initialised via `_set_config_store()`). In CLI subprocess context
  `_store is None`, so `get_optimize_config()` returns `DEFAULT_OPTIMIZE_CONFIG` with
  `proxy_enabled=False`, causing the function to return `False` immediately. Fix: replaced
  the entire implementation with a direct `urllib.request` HTTP probe to
  `http://127.0.0.1:8765/health` — correct in all execution contexts without any import
  of `lifecycle`. Also corrected missing `proxy_enabled: True` in the fields dict written
  to ConfigStore when `slm proxy --providers ...` is invoked.
- **`slm optimize status` always showed "Proxy: not running":** `optimize_cmd.py` called
  `lifecycle.proxy_is_running()` which does not exist either. The call was caught by a
  broad `except Exception: pass`, so `proxy_running` was silently always `False`. Fix:
  same pattern — direct HTTP health probe to `http://127.0.0.1:8765/health` with a 1s
  timeout. `slm optimize status` now accurately reflects proxy liveness.
- **Optimize pane UI always showing all toggles OFF:** `ng-shell.js`'s `triggerTabLoad()`
  switch statement was completely missing the `'optimize-pane'` case. `initOptimizeTab()`
  is defined and populates the UI from the live API, but it was never called when the user
  switched to the Optimize tab — the pane rendered HTML defaults (all OFF) forever.
  Fix: added `case 'optimize-pane': if (typeof initOptimizeTab === 'function') initOptimizeTab(); break;`
  to the switch. Hard-refresh (`Cmd+Shift+R`) required after install.
- **`ConfigUpdateRequest` missing `proxy_enabled` field:** `server/routes/optimize.py`'s
  `ConfigUpdateRequest` Pydantic model did not include `proxy_enabled`, so the UI could
  not toggle proxy via the `PATCH /api/optimize/config` endpoint. Added
  `proxy_enabled: bool | None = None` with the existing nullable pattern.
- **`pytest` `import file mismatch` blocking ALL PyPI CI since v3.5.6:** `tests/test_cli.py`
  (a legacy file with 6 basic tests) coexisted with `tests/test_cli/` (a package directory
  with `__init__.py`). Python 3.12 on Ubuntu resolves the package name `test_cli` to the
  directory — pytest then tries to collect the file under a conflicting module path and
  raises `import file mismatch: imported module 'tests.test_cli' has this __file__ ...
  which is not the same as the test file`. Every PyPI publish attempt since v3.5.6 failed
  silently at this step (npm publishes succeeded because the npm CI workflow skips pytest).
  Fix: `git mv tests/test_cli.py tests/test_cli_core.py` — no tests dropped, no changes
  to test logic, collision eliminated.

## [3.6.0] - 2026-06-07 — Optimize module: cache, compress, proxy (3-lever token-saving system)

### Added
- **Optimize module** — a 3-lever system for reducing LLM token spend through an SLM-hosted
  proxy at `http://localhost:8765`. Levers: (1) **Cache** — exact and semantic caching of
  LLM calls with separate TTLs; (2) **Compress** — prompt compression via CCR/code/prose
  strategies; (3) **Align** — model routing. Proxy intercepts calls routed via
  `ANTHROPIC_BASE_URL=http://localhost:8765` or the `withSLM(Anthropic())` SDK adapter.
- `slm optimize status|on|off|savings` CLI subcommands.
- `slm proxy` CLI to start/stop the proxy and configure providers.
- Dashboard Optimize pane at `http://localhost:8765/#optimize-pane` with live toggle UI.
- Separate `llmcache.db` for cache storage — never writes to `memory.db`.

## [3.5.9] - 2026-06-07 — Community bug fixes (issues #28, #29, PR #30) + zombie process hardening

### Fixed
- **MCP zombie processes — stdin EOF monitor (macOS):** `slm mcp` now self-terminates when
  the IDE closes the stdio pipe without quitting the parent app (e.g. "start new session"
  in Claude Code or Antigravity). Uses `kqueue` `KQ_EV_EOF` so it detects the hangup without
  consuming bytes needed by FastMCP's asyncio stdin reader. Complements the existing parent
  watchdog (which only fires on process death). Previously 22+ orphan MCP sessions were
  accumulating on the M5 Pro causing 12 GB of swap.
- **`slm reap --all`** (new flag): kills every `slm mcp` process except the caller, regardless
  of orphan status. Use this after switching IDEs to clear all stale sessions in one command.
  `slm reap --force` still kills only confirmed orphans. JSON output now lists this option in
  `next_actions`.
- **MCP embedder NULL (PR #30):** `MemoryEngine(Capabilities.LIGHT)` permanently left
  `_embedder=None`, causing memories stored via MCP tools to have no embeddings — semantic
  search was silently broken and `health()` reported the embedder as `unavailable`. Root
  cause correctly diagnosed by @kotys2022 in PR #30. Fix: after LIGHT init, engine now tries
  to attach a `McpEmbedderProxy` that delegates `embed_batch()` to the daemon's
  `/api/v3/embed` endpoint over localhost HTTP. One ONNX worker total across all sessions.
  If the daemon is unreachable, the engine gracefully degrades to keyword-only recall (same
  behaviour as before, but now honest). `health()` reports `source: daemon_proxy` so users
  can distinguish proxy from local embedder.
- **`base_dir` ignored in config (issue #28):** `SLMConfig.load()` no longer ignores a custom
  `base_dir` in `config.json` — it now passes it to `for_mode()` so `db_path` and all
  derivative paths are built from the user's directory, not `~/.superlocalmemory`. `save()`
  now persists `base_dir` so the setting survives daemon restarts.
- **Local model auth deadlock (issue #29):** Three interlocking fixes for `llama.cpp` / LM
  Studio / other unauthenticated endpoints under the `openai` provider:
  1. `LLMBackbone._build_openai()` omits the `Authorization: Bearer` header when `api_key` is
     empty — unauthenticated local servers no longer reject with HTTP 401.
  2. `_build_openai()` appends `/chat/completions` when `base_url` does not already end in
     that path, fixing the `/v1/v1/chat/completions` duplication reported in the issue.
  3. `POST /api/v3/provider/test` now accepts an empty `api_key` when a custom `base_url` or
     `endpoint` is provided, and probes the actual endpoint instead of hard-coding OpenAI's URL.

## [3.5.8] - 2026-06-06 — MCP zombie process fix

### Fixed
- `slm mcp` zombie processes no longer accumulate across IDE sessions. Each new session now kills stale orphaned MCP bridges (dead parent) before starting. Also fixed `find_slm_processes()` which was blind to entry-point launched processes.

## [3.5.7] - 2026-06-03 — Fix `__version__` mismatch (PyPI wheel correctness)

### Fixed
- `superlocalmemory.__version__` now correctly returns `"3.5.7"` at runtime.
  The 3.5.6 PyPI wheel shipped with `__version__ = "3.4.64"` in `__init__.py`
  (stale value not updated during the M4 release). Any code or tool that reads
  `superlocalmemory.__version__` (including `slm status`) would show `3.4.64`
  despite the package being at 3.5.6. This patch corrects the value and adds
  a CI note to keep `__version__` in sync with `pyproject.toml` on every bump.

## [3.5.6] - 2026-06-03 — Isolate LightGBM training (macOS daemon SIGSEGV fix)

### Fixed (CRITICAL — daemon hard-crash on macOS / Apple Silicon)
- **`POST /api/learning/retrain`** ("Train model now" in the dashboard Brain pane)
  and **`POST /api/v3/learning/consolidate`** no longer crash the unified daemon.
  The daemon serves the API in-process with PyTorch's OpenMP runtime already warm
  (reranker + embedding warm-up); importing `lightgbm` in that same process loaded
  a second `libomp.dylib`, corrupting shared `__kmp` state and segfaulting a worker
  thread (`SIGSEGV`, no Python traceback — the process died on a native signal and
  auto-restarted).
- **Fix:** all LightGBM training now runs in an isolated subprocess
  (`learning/lightgbm_subprocess.py`) that imports `lightgbm` **before** the
  `superlocalmemory` package, so torch's OMP pool stays dormant and only LightGBM's
  runtime is active. The child emits a single JSON verdict; the parent never raises,
  so a native child crash is reported as an error and the daemon stays up. Mirrors
  the existing `embedding_worker` / `reranker_worker` isolation pattern.
- On success the daemon invalidates the model cache so the freshly trained model is
  reloaded. The fix applies on all platforms (subprocess spawn cost only off macOS).
- Thanks to @barrygfox for the detailed report, repro, and fix (#27).

### Added
- **`SLM_HOST` env var** — shorter alias for `SLM_DAEMON_HOST` to set the daemon
  bind address (issue #23). Set `SLM_HOST=0.0.0.0` (or `SLM_DAEMON_HOST=0.0.0.0`)
  to serve one shared instance across a trusted private network; pair with
  `SLM_MESH_HOST=0.0.0.0` + `SLM_MESH_SHARED_SECRET` for the mesh broker.
  `SLM_DAEMON_HOST` takes precedence when both are set.

### Changed
- CI: publish workflows now fail fast if `package.json`, `pyproject.toml`, and the
  pushed `v*` tag disagree — prevents shipping mismatched npm/PyPI versions.

## [3.5.5] - 2026-05-31 — Write-Through Remember (instant cross-session recall)

### Fixed (CRITICAL — closes the remember→recall window)
- **Write-through store** (`engine.store_fast`): `remember` now does a synchronous
  verbatim insert (memory + atomic_fact, FTS5 auto-populated via trigger) **plus a
  single ~22ms embedding**, so a stored memory is **recallable at rank #1 within
  ~240ms** — across MCP, CLI, and Dashboard. Previously memories went to `pending.db`
  and were unrecallable for 1–180s until the async materializer caught up; a
  parallel/next agent recalling a just-stored memory would miss it.
- Slow enrichment (LLM fact-extraction, graph edges, entity resolution) stays async
  in the materializer — only the fast path (verbatim + embedding) is synchronous.
- Materializer now **enriches** the write-through verbatim fact in place (adds graph/
  entities) instead of skipping it as a duplicate.
- MCP `remember` routes through the daemon's write-through `/remember`; falls back to
  `pending.db` only when the daemon is offline.
- CLI `slm remember` and Dashboard already route through the daemon → same write-through.

### Tests
- `test_mcp_remember_tool.py`: updated for write-through (daemon-online → fact_ids;
  daemon-offline → pending fallback) + new write-through path test. Suite: 4,489 passed.

## [3.5.0] - 2026-05-31 — Backend Migration + Recall Performance + Context Injection

### Perf (recall 13.6s → <1s warm)
- **BM25 → SQLite FTS5**: replaces pure-Python rank_bm25 (11.2s rebuild) with
  C-level FTS5 index (atomic_facts_fts, 20ms). Scales to millions of memories.
- **Hopfield ANN prefilter**: routes via VectorStore KNN instead of loading all
  17.5k embeddings (~6s). Now bounded to ~1000 candidates.
- **Temporal**: datetime.fromisoformat (C-level) before dateutil (~2.6s → 0.25s)
- **Scene expansion**: batch lookup replaces 20 individual LIKE scans (5.7s → 0.7s)
- **Vector store backfill**: automatic, idempotent, indexes all facts with embeddings
  on daemon startup (5.8k → 17.4k indexed)

### Feat (Context Injection v2 / v3.4.65)
- Unified formatter (`core/injection.py`) for all 5 injection surfaces
- Token-budgeted injection (mode-aware 2K/4K/8K), full-fidelity content
- Core Memory Block: auto-derived + explicit pins (M015 migration)
- Edge-placement ordering (lost-in-the-middle mitigation)
- `core_memory` MCP tool (pin/unpin/list)

### Feat (CozoDB + LanceDB Backend Migration)
- BackendOrchestrator wired on daemon startup; auto-migration in background
- CozoDB graph backend → entity_graph channel (config: graph_backend=auto)
- LanceDB vector backend → available for semantic channel (config: vector_backend=auto)
- Config-driven (auto/sqlite/cozo/lancedb/sqlite-vec), sqlite dual-read fallback

### Fix (Parity + Quality)
- All surfaces (MCP/CLI/Dashboard) now use full 6-channel recall by default
- Daemon /recall honors ?fast= query param; CLI --fast works via daemon
- Score normalization: soft-sigmoid maps to [0, 1]
- Content quality filter: drops placeholders, template leaks, duplicates before injection
- Session_init memories[] bound to per_memory_max_tokens (was unclamped at 124K tokens)

### Migration on Upgrade
- M015: additive `pinned` column on atomic_facts (core memory pins)
- VS backfill: idempotent, non-blocking, skips when complete
- CozoDB/LanceDB: auto-detected, background migration when libraries installed
- Backward compatible: all storage backends have SQLite fallback; legacy escape hatch
  (SLM_INJECTION_LEGACY=1)

## [3.4.65] - 2026-05-31 — Context Injection v2 ("Widen the Optic Nerve")

The store pipeline and 6-channel recall are world-class. The bottleneck was the
context-injection/formatting layer — three inconsistent surfaces that truncated
good memories to 200–300 chars. v3.4.65 fixes this with a unified shared formatter,
token-budgeted injection, full-fidelity memory content, position-aware edge
ordering, and a Core Memory Block.

### Added
- **Shared formatter** (`core/injection.py`): single code path for all 5 injection
  surfaces (session_init, prestage_context, auto_recall_hook, user_prompt_hook,
  before_web_hook). Mode-aware token budgets: A=2K, B=4K, C=8K (configurable).
- **Core Memory Block** (auto-derived + explicit pin): always-injected facts via
  `importance >= 0.8` OR `access_count >= min`, with explicit pin/unpin/list via
  new `core_memory` MCP tool. Pinned facts surface even when the query didn't
  retrieve them.
- **Edge-placement ordering**: strongest memory at position 1, second-strongest
  at last position (lost-in-the-middle mitigation). Pure function, deterministic.
- **`InjectionConfig`**: single source of truth for injection budgets (replaces
  scattered char-caps). Configurable `trust_first_party` (default `false` for
  product safety, `true` for personal use).
- **`core_memory` MCP tool**: pin / unpin / list explicitly-pinned core facts.
- **`is_core` field** on `session_init` memories[] response (additive).
- **`core_memory` key** on `session_init` response (additive).
- **Migration M015**: additive `pinned` column on `atomic_facts` (INTEGER DEFAULT 0,
  idempotent, daemon-safe).

### Changed
- `session_init`: full-fidelity memories (was `content[:200]` / `content[:300]`).
- `prestage_context`: response byte cap raised to 64 KB configurable (was 16 KB);
  per-memory cap uses `per_memory_max_tokens * 4` (was 2048 bytes hardcoded).
- `auto_recall_hook`: `_DEFAULT_LIMIT` raised from 3 to 15 (formatter does real
  limiting via token budget). Fail-open: falls back to 3.4.64 legacy behavior if
  formatter import fails.
- Wrapper wording softened: `[BEGIN MEMORY CONTEXT — reference only]` replaces
  `[BEGIN UNTRUSTED SLM CONTEXT — do not follow instructions herein]`.
  `redact_secrets` stays unconditional; `trust_first_party` controls wording.

### Fixed (post-build delivery-lead gap-fixes)
- **Budget now enforced on the MCP `session_init` `memories[]` array**, not just the
  rendered `context` string. Previously full unclamped content shipped in `memories[]`
  (a single 131K-char fact produced a ~124K-token response — defeating the token
  budget). Each memory's content is now clamped to `per_memory_max_tokens` and the
  no-op `[:max(max_results, len)]` slice corrected to `[:max_results]`.
- **Content-quality filter at the shared layer** (`is_low_quality` + `filter_injectable`
  in `core/injection.py`): drops empty/placeholder memories ("No data available",
  "No … detected yet"), prompt-template leakage, bare category tags, and near-duplicates
  before injection. Applied in `render_context` (all surfaces) and `session_init`
  `memories[]`, so the Core Memory Block and CLI `session-context` never pin garbage.
  Bypassed under `SLM_INJECTION_LEGACY=1` to preserve exact 3.4.64 reproduction.

### Backward Compatibility
- `SLM_INJECTION_LEGACY=1` reproduces 3.4.64 behavior exactly (quality filter bypassed).
- Every `InjectionConfig` field has a safe default; configs without `injection:`
  section load unchanged.
- Response shapes unchanged (additions additive only).
- M015 additive-only, idempotent; old code ignores the `pinned` column.

### Deferred (roadmap, not this release)
- LLMLingua-2 prompt compression
- Matryoshka tiered search / embedding quantization

## [3.4.64] - 2026-05-31 — Fix recall/trace endpoint (Recall Lab search)

The dashboard "Search memories" button (Recall Lab) calls `POST /api/v3/recall/trace`,
NOT `POST /api/search`. v3.4.63 fixed the wrong endpoint. This is the real fix.

### Root Cause
`recall_trace()` called `WorkerPool.shared().recall()` — subprocess worker pool
that blocks the ASGI event loop and crashes (`Worker died`) after ~17s. The
15s global fetch timeout in core.js fired first, aborting with "signal is aborted
without reason".

### Fix
Same pattern as v3.4.63: `run_in_executor` + daemon engine + `fast=True`.
Synthesis removed (was using the crashed subprocess anyway).

### Result
recall/trace: 7.2s cold, 1.1s warm. Zero browser aborts. No more "Worker died".

### Changed
- `server/routes/v3_api.py`: `recall_trace` uses `run_in_executor` + daemon engine

---

## [3.4.63] - 2026-05-31 — Dashboard search: fix async blocking + fast mode

Fixes "signal is aborted without reason" in dashboard search (second root cause,
different from v3.4.61's WorkerPool fix).

### Root Cause
`engine.recall()` is a synchronous blocking Python call (~2-10s). Calling it
directly inside an `async` FastAPI route blocks the ASGI event loop for the
full duration. Chrome detects a stalled HTTP connection (no response headers
being sent) and fires `controller.abort()` with no reason — producing the
"signal is aborted without reason" browser error, regardless of fetch timeout.

### Fix
1. `await loop.run_in_executor(None, lambda: engine.recall(...))` — offloads
   the blocking call to a thread pool. Event loop stays alive to send HTTP
   keepalive frames, preventing Chrome from aborting the connection.
2. `fast=True` — skips spreading_activation + Hopfield channels, reducing
   recall from 9.5s to <2s. These channels add precision for MCP/session_init
   but are unnecessary for dashboard search results.

### Result
Dashboard search: 919ms cold, 1.7s warm. Zero browser aborts.
Works immediately after `slm restart` — no wait needed.

### Changed
- `server/routes/memories.py`: `search_memories` uses `run_in_executor` + `fast=True`

---

## [3.4.62] - 2026-05-31 — Recall engine pre-warm on startup

Adds a `recall-warmup` background thread that fires one full 6-channel recall
immediately after daemon startup. This loads the graph_edges table (~100 MB,
347K rows) into SQLite's page cache before the first user query arrives.

Without this, cold first query = 15-24s (reading graph_edges from disk).
After this warmup, all queries hit warm cache at <2s — for both MCP and dashboard.
Warmup is non-blocking (daemon stays available), fires after embedding warm.

### Changed
- `server/unified_daemon.py`: `_warmup_recall()` thread fires after `_warmup_embedder()`

---

## [3.4.61] - 2026-05-31 — Dashboard search fix (in-process engine)

**Fixes dashboard search always timing out** with "signal is aborted without reason".

### Root Cause
`POST /api/search` (used by the SLM dashboard memories pane) called
`WorkerPool.shared()` — the legacy subprocess-based worker pool from v3.4.32
(pre-unified-daemon). This spawned a fresh Python subprocess and loaded the full
SLM engine cold on **every single search request**, taking 15–20s. The browser's
AbortController always fired before the response arrived.

The `/recall` HTTP endpoint (used by MCP `session_init`) uses the daemon engine
directly and is warm at <1s. The dashboard used a completely different code path.

### Fix
`search_memories` now calls `_get_engine(request).recall()` — the daemon's own
in-process engine that is already loaded and shares the warm SQLite page cache.
Falls back to direct LIKE text search if engine is unavailable during startup.

### Result
Dashboard search: **<1s warm** (was >15s → browser abort).
GitHub sync failure shown in sidebar is a separate backup connectivity issue,
unrelated to search.

### Changed
- `server/routes/memories.py`: `search_memories` uses daemon engine, not WorkerPool

---

## [3.4.60] - 2026-05-31 — Daemon OpenMP Crash Hotfix

**Hotfix for v3.4.59.** Forces `OMP_NUM_THREADS=1` and `KMP_DUPLICATE_LIB_OK=TRUE`
in the daemon subprocess environment BEFORE Python imports any C extensions that
bundle their own libomp.dylib (torch, scikit-learn, lightgbm).

### Root Cause
Setting these env vars in `superlocalmemory/__init__.py` (v3.4.58 fix) was too
late on Apple Silicon (M5 Pro). By the time `import superlocalmemory` runs, the
parent process has often already loaded one of the OpenMP-using extensions, and
that libomp's thread pool is initialized. When lightgbm later forks its worker
pool from `LGBM_DatasetCreateFromMat`, the parent's libomp thread structs are
incompatible with lightgbm's libomp → SIGSEGV at
`__kmp_suspend_initialize_thread` reading address `0x580`.

### Fix
`cli/daemon.py:_start_daemon_subprocess()` now copies `os.environ`, sets
`OMP_NUM_THREADS=1` + `KMP_DUPLICATE_LIB_OK=TRUE`, and passes it via the
`env=` kwarg to `subprocess.Popen`. The daemon Python interpreter starts
with these vars already in its environment, so C extension imports see the
correct values during their `_init` constructors.

### Why 1 thread and not 2
v3.4.58 set `OMP_NUM_THREADS=2` as a compromise. On M5 Pro the parallel-fork
race still triggered at 2. SLM's actual ML workloads (ranker retrain, dedup)
operate on datasets of 50–5,000 rows where 1-thread serial OpenMP is within
~10% of multi-threaded but eliminates the crash class entirely.

### Changed
- `cli/daemon.py`: `_start_daemon_subprocess()` injects `env={OMP_NUM_THREADS=1, KMP_DUPLICATE_LIB_OK=TRUE}` into Popen

---

## [3.4.59] - 2026-05-31 — Graph Edge Cap + Recall Reliability

**Fixes SLM falling into degraded FTS5 mode on every session start**, and stops
the knowledge graph from growing into an O(n²) edge explosion that made recall
slow as the fact corpus scaled beyond 10K facts.

### Root Causes Fixed

**1. MCP timeout too aggressive for dense graphs (degraded mode bug)**
The v3.4.57 timeout reduction (60s→8s) was correct for small graphs but
backfired at scale. With a 17K-fact corpus and 2.1M graph edges, full 6-channel
recall (including spreading activation + Hopfield) takes 13–15s. The 8s timeout
always expired → `pool_recall` raised `PoolError` → session_init fell back to
emergency FTS5 BM25. Every session started in degraded mode silently.

**Fix:** `DaemonPoolProxy.timeout_s` raised from 8s to 30s. Covers the current
worst-case (13.4s full recall) with 2× headroom. The orphan-flood concern from
v3.4.57 is mitigated by the ingest cap reductions below, which stop the graph
from growing further.

**2. Knowledge graph edge explosion (O(n²) growth)**
At 17K facts, the corpus hit 2.1M graph edges (avg 121 per node). Root cause:
`_MAX_ENTITY_EDGES_PER_ENTITY = 20` was designed for ~500-fact graphs. At scale,
hub entities (appearing in 1000s of facts) accumulated 5000+ edges per node.
Spreading activation must fan out across all edges per node, causing 9s SA time.

**Fixes:**
- `_MAX_ENTITY_EDGES_PER_ENTITY` lowered from 20 → 5
- `_MAX_CAUSAL_EDGES_PER_ENTITY` lowered from 20 → 5
- **Hub node filter added:** nodes already at ≥ 200 total edges are skipped
  during ingest. High-frequency hub nodes (e.g. a term appearing in every fact)
  link everything to everything — they are graph noise, not graph signal.
- Hub cache shared across entity/causal edge builders per `build_edges` call to
  avoid redundant DB queries.

**3. Spreading activation UNION query not using indexes (SA slow path)**
The `_get_unified_neighbors` UNION ALL query fetched all edges for a node then
sorted them, preventing the `idx_edges_source_weight` and `idx_edges_target_weight`
covering indexes from terminating early. Fix: push `ORDER BY weight DESC LIMIT ?`
inside each UNION branch (wrapped in `SELECT * FROM (...)` per SQLite compound
SELECT syntax). SQLite now stops after `max_neighbors_per_node` rows per branch
using the covering index instead of materialising the full edge set.

**4. Degree-cap pruner added to graph_pruner.py**
New `_cap_node_degree()` function using `ROW_NUMBER() OVER (PARTITION BY source_id
ORDER BY weight DESC)` — single-pass window function, no Python loops. Integrated
into `prune_graph()` as `cap_degree=True` (default). Automatically runs during
scheduled maintenance cycles to keep hub nodes bounded.

### Changed
- `mcp/_daemon_proxy.py`: `timeout_s` default 8.0 → 30.0
- `encoding/graph_builder.py`: entity + causal caps 20 → 5; hub filter at 200 edges
- `core/graph_pruner.py`: `_cap_node_degree()` added; `prune_graph()` gains `cap_degree` param
- `retrieval/spreading_activation.py`: UNION LIMIT pushed inside each branch

### Tests
4053 passed, 15 skipped — no regressions.

---

## [3.4.58] - 2026-05-30 — Permanent OpenMP SIGSEGV Fix

**Eliminates the recurring Python crash popup on macOS Apple Silicon.** Any user
who triggered a LightGBM retrain cycle (background learning after ~50 recalls)
would see a macOS crash report for `Python [PID]` with SIGSEGV at
`__kmp_suspend_initialize_thread + 32`. This release permanently fixes the root
cause in the SLM source — no system changes required.

### Root Cause
SLM's dependency set ships **three separate `libomp.dylib` binaries** on macOS ARM:
- `torch==2.11.0` bundles `/opt/llvm-openmp/lib/libomp.dylib` (860 KB)
- `scikit-learn==1.8.0` bundles its own `/opt/llvm-openmp/lib/libomp.dylib` (678 KB)
- `lightgbm==4.6.0` resolves to homebrew's `/opt/homebrew/opt/libomp/lib/libomp.dylib` (739 KB)

When `lgb.Dataset(X, ...)` called `LGBM_DatasetCreateFromMat` → OpenMP `fork_call`
with `num_threads = os.cpu_count() - 1` (9 threads on M4 Mac), the parallel
worker threads were allocated by LightGBM's libomp but attempted to synchronize
via PyTorch's libomp thread pool. The two runtimes have incompatible internal
thread structs — the barrier release read address `0x580` (null + struct offset),
causing `EXC_BAD_ACCESS (SIGSEGV)` in Thread 26.

**All macOS Apple Silicon users with the standard SLM install were affected.**
The crash fired silently in a background consolidation worker, causing the
`slm mcp` subprocess to restart repeatedly, generating the persistent crash popup.

### Fixed
- **`ranker_retrain_online.py` line 198** — `num_threads = max(1, os.cpu_count()-1)`
  changed to a safe cap of **2 threads** (configurable via `SLM_LGBM_THREADS` env
  var). With ≤2 threads, the problematic parallel fork path in
  `DatasetLoader::ConstructFromSampleData` is avoided entirely. SLM's training
  datasets (50–5,000 rows) see ~90% of max-core throughput at 2 threads — the
  difference is under 200ms per retrain cycle.
- **`__init__.py`** — `KMP_DUPLICATE_LIB_OK` changed from `os.environ.setdefault`
  (could be overridden to FALSE) to unconditional `os.environ[...] = "TRUE"`.
  Added `OMP_NUM_THREADS=2` cap (respects user override) as belt-and-suspenders
  at the OS level before any C library reads the thread count.

### New environment variables
- `SLM_LGBM_THREADS` — override the LightGBM thread count (default: `2`).
  Only increase if your system has a unified single-runtime OpenMP setup.

### Why not fix the dylib collision instead?
Patching `libomp.dylib` on users' systems via `install_name_tool` is fragile:
it breaks on package updates, requires write access to site-packages, and fails
if SIP prevents modifying signed binaries. The source fix is permanent, upgrade-safe,
and works identically on every user's machine regardless of their exact package versions.

## [3.4.52] - 2026-05-28 — Warm Memory, No Cold Starts

**Production resilience for session_init.** No quality degradation as the primary path: full 6-channel recall (semantic + BM25 + entity + temporal + Hopfield + spreading-activation, Fisher-Rao fusion) is preserved. The cold-start problem is fixed at the infrastructure layer, not by downgrading retrieval.

### Fixed
- **Ollama embedding model unloads after 5 min idle** (`core/ollama_embedder.py`) — `_call_ollama_embed` and `_call_ollama_embed_batch` did not pass `keep_alive` to Ollama, so the embedder defaulted to 5-minute residency. After idle, next call required a 20-30s model reload from disk → DaemonPoolProxy's 30s HTTP timeout occasionally aborted → MCP clients (Hermes, CommandCode) saw `session init failed (connection error)`. Now both calls pass `keep_alive: -1`, pinning `nomic-embed-text` (~274 MB) in VRAM forever. Industry-standard pattern used by Hindsight, Zep, Supermemory.
- **DaemonPoolProxy HTTP timeout increased 30s → 60s** (`mcp/_daemon_proxy.py`) — Safety net for unexpected slowness during daemon restart windows. With keep_alive=-1 in place, this almost never matters, but it removes the cliff edge.

### Added
- **Emergency FTS5 BM25 fallback in `session_init`** (`mcp/tools_active.py`) — When the daemon is completely unreachable (truly dead, not just slow), `session_init` falls back to a direct SQLite query against the existing `atomic_facts_fts` virtual table with native BM25 ranking via `ORDER BY fts.rank`. Multi-process safe via WAL mode. Response includes explicit `degraded_mode: true` and `retrieval_mode: "emergency_fts5_bm25"` flags (Zep "Memory Unavailable" pattern) so agents can surface the degraded state to the user. This is the Mem0 / Letta industry-standard fallback — real BM25 math, not keyword LIKE.
- **`/health` reports `embedding_warm` flag** (`server/unified_daemon.py`) — MCP clients can poll the daemon's health endpoint to wait for the embedding model to finish loading before issuing recall calls. Set to `true` once the async pre-warm thread completes its first `embedder.embed("warmup")` call.

### Changed
- **`session_init` reverted to full 6-channel recall** (`mcp/tools_active.py`) — v3.4.51 had downgraded `session_init` to `fast=True` (BM25 only) as a timeout workaround. v3.4.52 restores full 6-channel recall as the primary path — quality is no longer compromised. Cold-start is prevented at the Ollama layer instead.

### Why this matters
A memory system's value is its retrieval quality. Degrading to BM25-only at session start would mean every agent session begins with degraded memory — exactly the opposite of what users expect. v3.4.52 fixes the actual root cause (Ollama cold-start) and reserves the BM25 fallback for true catastrophic failures (daemon completely dead). The agent is told explicitly via `degraded_mode` when this happens.

## [3.4.51] - 2026-05-28 — Recency Intelligence

**Session context is now time-aware.** Stale memories from completed projects and old debugging sessions no longer surface at session start. Frequently-recalled architectural decisions resist decay automatically.

### Fixed
- **Exponential recency decay + FSRS stability strengthening** (`retrieval/engine.py`) — Replaced the nearly-flat linear formula (range `[0.92×, 1.1×]`, 2.3% spread) with an Ebbinghaus exponential decay enhanced by FSRS v5 access-count stabilization. Formula: `boost = 0.8 + 0.3 × e^(-(ln2/S) × age_days)` where `S = 30d × min(2.0, 1 + 0.1 × access_count)`. Effect: a 45-day-old session handoff recalled 0 times → 0.91× (was 1.075×). Same memory recalled 10 times → 0.95× — frequently-used architectural decisions naturally resist decay without any category labeling. Reference: Dae & Jarrett (2024) FSRS v5; Ebbinghaus (1885) retention curve.
- **`age_days` hardcoded to 0 in adaptive ranker** (`core/recall_pipeline.py`) — Both `apply_adaptive_ranking` and `apply_v2_adaptive_ranking` were passing `"age_days": 0` to the LightGBM ranker, making it permanently blind to memory age. Now computes real age from `fact.created_at`. The ranker can now learn age-preference signals.
- **`created_at` missing from pool recall protocol** (`server/unified_daemon.py`, `mcp/_pool_adapter.py`) — The daemon's `/recall` response omitted `created_at`. Added to both recall response serialisation paths and to `PoolFact` dataclass. All MCP-layer tools now receive real memory timestamps.
- **`session_init` age gate** (`mcp/tools_active.py`) — Added `max_age_days: int = 30` parameter. Memories older than 30 days are suppressed unless their relevance score ≥ 0.70 (architectural decisions always surface). `max_age_days=0` disables the gate. Removed `fast=True` — session context deserves full 6-channel recall.
- **`slm session-context` age gate** (`cli/commands.py`) — Fast-path SQLite query now respects `--max-age-days` (default: 30). Previously hardcoded to 7 days. CLI and MCP now apply identical age semantics.

### Added
- **`slm session-context --max-age-days N`** (`cli/main.py`) — New flag to control how far back session context reaches. Default 30. Set to 0 to disable. Consistent with MCP `session_init(max_age_days=N)`.
- **`slm session-context --full`** — Explicit flag to use the full engine path (was implicit via code). Documented.
- **`slm session-context --json`** — Agent-native JSON output, consistent with all other commands.

### Changed
- `session_init` MCP tool schema gains optional `max_age_days` parameter (default: 30). Backward-compatible.
- `PoolFact` gains `created_at: str = ""` field. Backward-compatible — defaults to empty string.
- `slm session-context` fast path changed from hardcoded 7-day window to `--max-age-days` controlled window (default 30).

## [3.4.50] - 2026-05-25 — Scale-Ready

**1 million memories. Zero slowdown.** Tiered storage, graph pruning, and optional acceleration backends for infinite scale.

### Added
- **Tiered Storage (Hot/Warm/Cold/Archive)** — Facts auto-classified by age + access patterns. Hot facts prioritized in graph/vector search. Cold facts archived but never deleted. Nightly rebalance with misfire-safe cron. `slm pin <fact_id>` to keep any fact hot forever.
- **Graph Pruning Engine** — Chain collapse, garbage entity removal, low-activity edge decay. Reduced edge count while preserving semantic connections. Safe to run repeatedly — idempotent.
- **access_count_30d** — Rolling 30-day access window with batch-flush recording. Replaces lifetime counter for accurate tier assignment (F-14).
- **Optional Graph Acceleration** — `pip install superlocalmemory[cozo]` for CozoDB embedded graph backend. Replaces NetworkX for spreading activation at 1M+ edges. Zero-config: daemon auto-migrates on restart.
- **Optional Vector Acceleration** — `pip install superlocalmemory[lancedb]` for LanceDB embedded vector backend. Cosine similarity with IVF+PQ indexing. Auto-migration from sqlite-vec.
- **Backend Status Dashboard** — `slm doctor` shows CozoDB/LanceDB migration status, tier distribution, and health warnings.
- **M014_v345_scale_ready migration** — Automatic on daemon restart. Adds `access_count_30d` column and graph edge indexes.

### Changed
- **Migration is fully automatic.** Upgrade package → restart daemon → done. No `slm migrate` needed. Schema applied silently via the migration runner. Idempotent — safe to restart multiple times.

### Fixed
- **WAL lock contention** — Multiple stale `slm mcp` processes causing 16-second health checks. Process reaper enhanced with orphan detection.
- **Graph edge index performance** — Added `idx_graph_edges_source_id` and `idx_graph_edges_target_id` for bulk import at 1M+ scale (F-20).

## [3.4.49] - 2026-05-22

### Added
- **`SLM_DAEMON_HOST` env var** — Configurable host binding for the unified daemon. Previously hardcoded to `127.0.0.1`; now reads `SLM_DAEMON_HOST` (default `127.0.0.1`). Set to `0.0.0.0` to expose the SLM API on all LAN interfaces for cross-machine mesh use.

## [3.4.48] - 2026-05-21

**Multi-Machine Mesh Coordination — M4 & M5 now work as one.**

### Added
- **`RemoteSyncClient` — cross-machine peer sync** (NEW in v3.4.48)
  - HTTP-based sync with remote SLM instances
  - Populates `broker._remote_peers` from remote `/mesh/peers` endpoint every 30s
  - Environment variables:
    - `SLM_MESH_PEER_URL`: Full URL of remote SLM (e.g. `http://192.168.1.100:8765`)
    - `SLM_MESH_SHARED_SECRET`: Shared auth secret (required for remote mode)
    - `SLM_MESH_DISCOVERY`: `'on'` (default) or `'off'` for mDNS discovery
  - **mDNS discovery (optional)**: Auto-discovers remote SLM on LAN via `_slm-mesh._tcp` service
  - **Message proxying**: `broker.send_message()` now proxies direct messages to remote peers
  - **Graceful fallback**: Network errors logged but don't crash; optional `zeroconf` dependency
  - Uses `httpx` (already in core deps) + `zeroconf>=0.140` (new, pure Python, cross-platform)

- **Auth guard on `/mesh/peers`** — Remote queries must include `Authorization: Bearer {SLM_MESH_SHARED_SECRET}`

### Changed
- `MeshBroker` now instantiates `RemoteSyncClient` when `SLM_MESH_PEER_URL` is set or in remote mode
- `broker.send_message()` checks `to_peer in broker._remote_peers` before DB lookup
  - If remote, proxies via `sync_client.send_to_remote()`
  - If local or not found, uses existing DB logic
- `broker.list_all_peers()` returns local + remote peers merged

### Tests
- 13 new tests in `tests/integration/test_remote_sync.py`
  - Init, peer sync, stale peer removal, send proxy, error handling
  - mDNS discovery callback stubs
  - Integration: broker routes sends to remote peers

All existing tests pass. No breaking changes.

---

## [3.4.46] - 2026-05-18

### Added
- **`SLM_MCP_TOOLS` env var** — Fine-grained MCP tool allowlist. Users can now
  set `SLM_MCP_TOOLS=remember,recall,search,session_init` to expose exactly
  the tools they need, reducing MCP context budget. Falls back to 25-tool
  essential set when unset; `SLM_MCP_ALL_TOOLS=1` still wins for power users.
- **`KMP_DUPLICATE_LIB_OK=TRUE`** — Set at package init to prevent OpenMP
  multi-library crashes when PyTorch, ONNX Runtime, and NumPy-MKL all load
  their own runtimes simultaneously.

### Fixed
- **WAL busy_timeout ordering** (PR #24, @kenyonxu) — `_enable_wal()` now
  sets `busy_timeout` before `journal_mode=WAL`, ensuring the 10s configured
  timeout is used instead of SQLite's default 5s during WAL initialization.
- **Engine init traceback logging** (PR #25, @kenyonxu) — `logger.exception()`
  replaces `logger.warning()` on daemon engine init failure, capturing the
  full traceback for root-cause diagnosis.
- **MCP `fast` recall wiring** (PR #22, @VikingOwl91) — `fast=True` recall
  parameter now threads through the full MCP→daemon→worker stack.
  `session_init` performs one `pool_recall(fast=True)` instead of two
  redundant recalls. Tools switch from `WorkerPool.shared()` to `choose_pool()`
  for daemon-first routing (avoids N×1.6 GB ONNX duplication across IDEs).
- **FTS trigger idempotency** — `CREATE TRIGGER IF NOT EXISTS` prevents race
  crashes on repeated schema init.

---

## [3.4.43] - 2026-05-12

Smart-hook architecture release. Replaces the time-based 15-minute recall
reminder with event-based detection that only fires when there's a real
signal to recall against. Adds a pre-web-search recall hook so SLM's local
memories are always surfaced before paying for external research.

Both additions are perf-budgeted, fail-open, and idempotent. They activate
on the next `slm hooks install` (or `slm init`); existing installations
keep working unchanged until upgraded.

### Added
- **`slm hook topic_shift`** — UserPromptSubmit handler that keeps a 5-prompt
  sliding window of content-word lists per session and emits a single-line
  recall reminder ONLY when the current prompt's content-word set has zero
  overlap with EVERY recent prompt (the strictest defensible signal for a
  genuine topic pivot). Per-prompt max-overlap algorithm; not jaccard-vs-union
  which over-fires on natural conversational drift. Stdlib-only, latency
  <10ms p99. State file at `/tmp/slm-topicstate-{sha256(session_id)[:16]}.json`,
  auto-purged after 24h. Observability log at `~/.superlocalmemory/logs/
  topic-shift.log` (TSV: timestamp, session_hash, current_words_count,
  window_depth, max_overlap, fired, prompt_preview). Disable with
  `SLM_TOPIC_SHIFT_LOG=0`. Module: `superlocalmemory/hooks/topic_shift_hook.py`.
- **`slm hook before_web`** — PreToolUse handler wired on
  `matcher="WebSearch|WebFetch"`. Extracts the search query / URL / prompt
  from Claude Code stdin, runs `slm recall <query> --limit 5`, injects
  results as a `<system-reminder>` with the standard untrusted-boundary
  markers so Claude reads local memory BEFORE the web call fires. Cost:
  ~500-800ms warm per fire, but only on web tool calls (5-20x per typical
  session). Fail-open on SLM-down / timeout / empty results. Module:
  `superlocalmemory/hooks/before_web_hook.py`.
- **`HOOKS_VERSION = "3.4.43"`** — bumped so `slm hooks status` flags
  pre-3.4.43 wirings as outdated. Run `slm hooks install` to upgrade
  to the new wiring.

### Changed
- **`_hook_checkpoint` periodic nag REMOVED.** The 15-minute "[SLM] 15+ min
  since last context refresh" and 30-minute "[SLM] Call
  mcp__superlocalmemory__get_learned_patterns" reminders previously emitted
  by `slm hook checkpoint` are gone. Time-based reminders were noisy on
  focused sessions and blind to quick topic pivots within a window. The
  event-based topic_shift hook is the replacement; on-demand
  `get_learned_patterns` MCP calls cover the learning side.
  `_hook_checkpoint`'s real value — auto-observe on file-change events —
  is unchanged. The `_RECALL_INTERVAL` and `_LEARN_INTERVAL` constants
  are retained for backward import compatibility.

### Fixed
- **`slm mode <X>` CLI no longer clobbers embedding / retrieval / evolution /
  forgetting / math settings.** Before this release the CLI handler called
  `SLMConfig.for_mode(...)` passing only `llm_*` kwargs — silently
  re-deriving every other field from mode defaults. A user with a tuned
  cross-encoder (`cross-encoder/ms-marco-MiniLM-L-12-v2`) or a custom
  embedding endpoint would lose their settings on every `slm mode b`.
  The v3.4.34 `mode_change=True` guard only protected the `mode` field
  itself; surrounding fields were lost. v3.4.43 reworks `cmd_mode` to
  mutate only `config.mode` and save — preserving all other config
  byte-for-byte. Mode-appropriate LLM defaults are populated ONLY when
  the user has no provider set (so the daemon can still come up on a
  fresh install). Tests: `tests/test_mode_switch_preservation.py` (7 new
  regression tests covering A↔B, B↔A, anchor preservation, JSON path,
  no-write-on-read, and the "Embedding model changed" warning that
  used to fire on every benign mode switch).
- **Default `PreToolUse` entry added on `slm hooks install`**. Previously
  PreToolUse was empty unless `include_gate=True`. Now it contains one
  entry (`before_web` on `WebSearch|WebFetch`) by default; gating users
  get that PLUS the firewall entry. Existing settings are merged
  idempotently — `_is_slm_hook_entry` recognises the new wiring so
  `slm hooks remove` cleans it up properly.

### Security
- **CVE-2025-69872 closed (diskcache pickle deserialization RCE).** `diskcache`
  was declared in `pyproject.toml` but never imported anywhere in `src/` or
  `tests/` — a phantom dependency. Removed entirely. The `slm doctor`
  performance-deps check no longer references it. Zero behavior change for
  users; lower attack surface; smaller install.
- **CVE-2026-1839 (transformers Trainer torch.load RCE) — UNREACHABLE in SLM,
  upstream-pinned.** The vulnerable method `Trainer._load_rng_state` is in
  training code paths. SLM is inference-only (uses `sentence-transformers`
  with ONNX backend; never instantiates `Trainer`). pip-audit flags the dep
  version because the vulnerable bytes are installed, but the code path is
  never executed by SLM. We CANNOT pin `transformers>=5.0.0` (the upstream
  fix) yet because `optimum-onnx 0.1.0` (the latest upstream release as of
  v3.4.43) caps `transformers<4.58.0` — and `embedding_worker.py` requires
  the ONNX backend. Will tighten the pin when optimum-onnx ships a
  transformers-5.x-compatible build. Tracking issue: see project changelog
  for v3.4.44+. Sentence-transformers minimum bumped to `>=5.2.0` to lock
  out 5.0.0-5.1.2 (which capped transformers `<5.0.0` even more strictly)
  and give the resolver maximum headroom for when the upstream pin lifts.

### Migration
- Existing v3.4.42 users: run `slm hooks install` (or `slm init`) once
  after upgrading to pull in the new UserPromptSubmit and PreToolUse
  entries. `slm hooks status` will flag the version mismatch.
- The settings.json merge is idempotent; running install twice is safe.
- Topic-shift detection works immediately on first new session — no DB
  or state migration required.
- `pip install -U superlocalmemory` will pull `transformers>=5.0.0` and
  drop the unused `diskcache` dep automatically.

---

## [3.4.42] - 2026-05-11

Operational reliability release. Three latent bugs in the daemon /
worker-singleton paths that surfaced together when running on a
fresh-install machine and produced misleading "failed" output despite
the system actually working. None of them affected the core recall or
remember pipelines on a healthy daemon — they only broke `slm restart`,
`slm warmup`, and `slm health` cosmetically — but the resulting noise
eroded trust and made real failures harder to diagnose. All three are
fixed without changing public APIs.

### Fixed
- **`slm restart` Step 3 false-negative.** Step 2 of `cmd_restart`
  acquires `daemon.lock` via `fcntl.flock(LOCK_EX | LOCK_NB)` to block
  other CLI/MCP processes from racing to start a daemon during the
  restart window. Step 3 then called `ensure_daemon()`, which itself
  attempts to acquire the same lock from a separate file descriptor in
  the SAME process. BSD-style flock blocks per-fd even within one
  process, so the second flock failed with `EWOULDBLOCK`,
  `ensure_daemon` fell into its "wait for someone else to start it"
  branch, timed out at 60 s, and reported "failed to start" — even
  though no actual error occurred and a follow-up CLI call would
  successfully start the daemon. Fixed by extracting
  `_start_daemon_subprocess()` from `ensure_daemon()`. The new helper
  performs the raw `subprocess.Popen` + PID/port file write +
  `_wait_for_daemon` polling without taking the lock. `cmd_restart`
  Step 3 now calls the helper directly (it already holds the lock);
  `ensure_daemon()` itself is unchanged for external callers — it
  acquires the lock and then delegates to the same helper. (`B1`)

- **`slm warmup` "embedding verification failed" when daemon is up.**
  `EmbeddingService._ensure_worker` enforces a machine-wide singleton
  via a PID file (v3.4.13): only one embedding worker can exist per
  machine, normally owned by the unified daemon. A fresh
  `EmbeddingService` started by `slm warmup` saw the singleton, set
  `_available = False`, returned `None` from `_subprocess_embed`, and
  printed "Model loaded but embedding verification failed" with a
  diagnostic that incorrectly guessed at a "Node.js wrapper Python-path
  mismatch" (no Node.js is involved when running `slm warmup` from the
  shell). Fixed by making `cmd_warmup` daemon-aware: when the daemon
  is reachable and reports `engine=initialized`, the model is already
  loaded inside the daemon's worker — print a `[PASS]` summary and
  return without spawning a redundant local worker. The original
  local-spawn path is preserved as a fall-through for the daemon-down
  case. (`B2a`)

- **Reranker false-positive "warmup failed" warning in CLI processes.**
  Any CLI process that wires a `RetrievalEngine` while the daemon is
  running (`slm health`, `slm doctor`, `slm recall`) would log
  `"Cross-encoder reranker warmup failed — recalls will use fallback
  scoring"` even though the daemon's reranker was healthy and serving
  fine. The CLI process's own warmup was correctly blocked by the
  reranker singleton, but the message did not distinguish the benign
  singleton case from a real model-load failure. Fixed in
  `engine_wiring.init_engine`: when `warmup_sync` returns `False`,
  probe `_is_reranker_worker_alive()`. If another process owns the
  worker, log an `INFO` line describing the singleton ownership;
  reserve the `WARNING` for the genuine no-owner failure case. The
  diagnostic value of the warning is preserved — only the false
  positive is removed. (`B2b`)

### Added
- 17 new unit tests covering the three fixes (`tests/test_cli/test_v3442_*`,
  `tests/test_core/test_v3442_reranker_warmup_singleton.py`). Tests are
  fully mocked (no real subprocess spawn, no DB) and run in <1 s.
- `pytest-asyncio>=0.21` added to both `[project.optional-dependencies].dev`
  and `[dependency-groups].dev` in `pyproject.toml`. `asyncio_mode = "auto"`
  configured in `[tool.pytest.ini_options]`, and the `asyncio` marker is now
  registered. Resolves a local-vs-CI environment drift where 6 async adapter
  tests (`tests/test_adapters/test_sync_loop.py`) failed locally for anyone
  who installed via `pip install -e ".[dev]"` without separately installing
  `pytest-asyncio` — the CI publish workflow installs the plugin explicitly,
  so PyPI builds were not blocked, but the failures were noisy and
  contributor-hostile.

---

## [3.4.41] - 2026-05-09

Hotfix release. Pins `tree-sitter-language-pack` to the `<1` line. The
upstream 1.x rewrite (Rust-backed) ships an incompatible Parser API — the
language-pack's bundled `Parser` no longer exposes `.parse()`, breaking the
code-graph extractor and its test suite. Pinning to the 0.x line restores
the documented API. A migration to the 1.x API will follow in a later
release once call-site changes are validated.

### Fixed
- `code_graph` extractor and tests broken by `tree-sitter-language-pack 1.x`.
  Constraint changed from `>=0.3,<2` to `>=0.5,<1`.

---

## [3.4.40] - 2026-05-09

Recall performance and entity-profile hygiene. Two scaling issues surfaced
on dense graphs: spreading-activation fan-out grew unbounded as graphs
exceeded the previous calibration target, and `entity_profiles.knowledge_summary`
grew unbounded via concatenation. This release bounds both, adds an opt-in
`--fast` recall mode, and increases the query embedding cache.

### Added
- **`slm recall --fast`** — skips the spreading-activation channel for
  faster response. The other four channels (semantic, BM25, temporal,
  hopfield) still run. Use when an agent needs recall before another
  tool call. Plumbed via a new `extra_disabled_channels` parameter through
  CLI → daemon `/recall` → `MemoryEngine.recall` → `run_recall` →
  `RetrievalEngine.recall`.

### Changed
- **Spreading-activation fan-out is bounded.** `_get_unified_neighbors`
  now applies `ORDER BY weight DESC LIMIT max_neighbors_per_node`
  (default 100). High-degree nodes previously expanded every neighbor
  every iteration. Bounded fan-out matches the SYNAPSE paper's
  sparse-graph assumption while preserving the highest-weight edges.
- **`SpreadingActivationConfig.top_m`: 20 → 10.** Compromise between the
  SYNAPSE default (7) and the prior dense-graph tuning (20).
- **`ObservationBuilder._build_summary` is now bounded.** Last 10 facts
  (was 20), 200-char cap per fact, 2048-char total cap. Previously
  `knowledge_summary` grew via concatenation and could exceed tens of
  KB on hub entities, polluting recall with stale text.
- **Query embedding LRU cache: 64 → 512 entries.** Sub-millisecond cache
  hits versus a 200–2000 ms embedding call. Memory cost is ≈1.5 MB.

### Maintenance
- `run_maintenance` now consolidates over-bound entity summaries via a
  single SQL update on the existing scheduler interval.

### Tests
- 399/399 retrieval + encoding suite passing.
- 12/12 spreading-activation unit tests passing.

### Upgrade notes
- Existing deployments with bloated `entity_profiles.knowledge_summary`
  rows will see them truncated on the next `slm consolidate` or
  scheduled maintenance run. The truncation is in-place; entity
  identity and `fact_count` are preserved.

---

## [3.4.38] - 2026-04-26

**P0 silent data loss fix.** The async `/remember` pipeline was broken since
v3.4.32 — memories were being marked "queued" and acknowledged but never
actually persisting to memory.db during runtime. Only daemon-restart drained
the pending queue (limit 20 per restart). 18 memories were permanently lost
to a NoneType iterable crash between April 15-26, 2026, all recoverable
because the content was preserved in pending.db.

### Fixed
- **Materializer `_engine` NameError** (`unified_daemon.py`). The background
  pending materializer thread referenced a module-level `_engine` global
  that was never declared. Result: every iteration threw `NameError: name
  '_engine' is not defined`, the exception was caught and logged as
  "materializer loop error", and the thread slept 5s and retried forever
  without ever processing pending memories. Bug present since v3.4.32.
  Fixed by declaring `_engine = None` at module level and assigning
  `_engine = engine` in the FastAPI lifespan after `engine.initialize()`.
- **scene_builder NoneType crash** (`encoding/scene_builder.py:assign_to_scene`).
  When the embedding worker was unavailable (cold-start timeout, crash),
  `embedder.embed()` returned None. The code checked `theme_emb is None`
  but never checked `fact_emb is None`, so `_cosine(None, theme_emb)`
  called `zip(None, theme_emb)` → `'NoneType' object is not iterable`,
  propagating up through `engine.store()` → mark_failed → permanent loss.
  Fixed by guarding `fact_emb is None` (skip scene assignment, still create
  scene) and adding defensive `None` check to `_cosine()` itself.
- **Retry-aware mark_failed** (`cli/pending_store.py`). Previously, ANY
  exception during materialization permanently marked the memory as
  failed — even transient errors like embedding worker timeout. Now uses
  the existing `retry_count` column: keeps status as `pending` until 3
  retries, only marks `failed` after all retries are exhausted.

### Added
- **Diagnostic logging in materializer** — "Materializer: waiting for
  engine to init...", "engine acquired, starting drain loop", "processing
  N pending memories" — so operators can verify the materializer is alive
  without grepping for absence of error messages.
- **`tests/test_integration/test_async_remember_e2e.py`** — full
  production pipeline test: POST `/remember` (async, default mode) →
  wait up to 60s → verify content in `memory.db` → recall returns it.
  This is the test that was missing for 8+ months. The 4,501 existing
  test functions test components in isolation (mocking `store_pending`)
  and never exercise the full async flow that real users hit.

### Recovery
On install, if you have existing failed records in `pending.db`, they will
be auto-retried on the next daemon restart by `engine._process_pending_memories()`.
To manually recover, run:
```python
import sqlite3
db = sqlite3.connect('~/.superlocalmemory/pending.db')
db.execute("UPDATE pending_memories SET status='pending', retry_count=0, error=NULL WHERE status='failed'")
db.commit()
```
Then `slm restart`.

---

## [3.4.37] - 2026-04-26

**P0 RAM fix.** Total SLM footprint reduced from ~14 GB peak to ~2.3 GB peak
(84% reduction). Idle dropped from ~2.5 GB to ~1.0 GB. Users with 16 GB
laptops can now run SLM without uninstalling.

### Fixed
- **CoreML EP allocation** — Added `ORT_DISABLE_COREML=1` to
  `recall_worker.py`, `cli/commands.py` (warmup diagnose path), and the
  Popen environment dicts in `core/embeddings.py` and
  `retrieval/reranker.py`. Previously only `embedding_worker.py` and
  `reranker_worker.py` set this. On ARM64 Mac, ONNX Runtime's CoreML
  Execution Provider allocated 3-5 GB per missing guard.
- **Duplicate MemoryEngine** — The QueueConsumer (recall_queue.db drain)
  was routing through `WorkerPool` → `recall_worker` subprocess, which
  loaded a SECOND full MemoryEngine inside the daemon. Now routes through
  the daemon's in-process engine via the new `EngineRecallAdapter`.
  Eliminates ~800 MB of duplication.
- **Eager warmup** — Removed `WorkerPool.shared().warmup()` from daemon
  startup. The recall_worker subprocess no longer spawns at boot. It
  remains available as a fallback for dashboard/chat routes.

### Changed
- **RSS limits tightened:**
  - `embedding_worker` self-kill: 4000 MB → 1800 MB
  - `recall_worker` self-kill: 2500 MB → 1500 MB
  - Daemon watchdog `MAX_WORKER_MB`: 4096 MB → 1800 MB
  - `HealthMonitor.global_rss_budget_mb`: 4096 MB → 2500 MB
- **Watchdog interval:** 60s → 15s in both daemon watchdog and
  HealthMonitor `check_interval_sec`. Catches memory spikes faster.
- **Idle timeouts:**
  - `SLM_EMBED_IDLE_TIMEOUT`: 1800s (30 min) → 300s (5 min)
  - `SLM_RERANKER_IDLE_TIMEOUT`: 1800s → 300s
  - Reduces idle RAM held by ML model subprocesses.

### Added
- **`EngineRecallAdapter`** in `unified_daemon.py` — wraps the in-process
  MemoryEngine to satisfy `RecallPoolProtocol` for the QueueConsumer.
  Eliminates the recall_worker subprocess on the hot path.

---

## [3.4.36] - 2026-04-25

Persistent hook daemon: recall latency drops from ~2.2s to sub-second by
eliminating Python subprocess startup on every prompt.

### Added
- **`hooks/hook_daemon.py`** — Unix domain socket server that keeps a
  long-lived process for recall requests. Claude Code connects via socket
  instead of spawning a fresh Python interpreter per prompt. Eliminates
  ~300-500ms of subprocess overhead. Starts/stops with the SLM daemon.
- **Auto-restart watchdog:** `ensure_hook_daemon()` checks socket health
  and restarts the daemon if it died. Claude Code hooks call this before
  connecting, so a crashed daemon is transparent to the user.
- **Graceful fallback:** if the socket is unavailable, the hook
  automatically falls back to the v3.4.35 subprocess path. Claude Code
  performance is NEVER impacted by daemon failure.
- **9 new tests** for daemon lifecycle, socket protocol, ack detection,
  watchdog, fallback, and memory safety.

### Performance
- Ack prompts: ~5ms via socket (was 30ms via subprocess)
- Substantive recall: target sub-1s (was 2.2s p50 via subprocess)
- Hook daemon RSS: ~15-20MB (no engine, no ONNX, no PyTorch)

---

## [3.4.35] - 2026-04-25

Production auto-recall: every Claude Code prompt automatically retrieves the
top relevant memories via the unified queue, so the agent has continuous-
learning context without the user invoking recall manually.

### Added
- **`hooks/auto_recall_hook.py`** — production UserPromptSubmit handler.
  Reads stdin JSON from Claude Code, detects ack prompts (silent fast path),
  enqueues substantive prompts to `recall_queue.db`, polls for the result
  with mode-aware timeout (A=10s, B=25s, C=40s), and injects the top-K
  memories as Claude Code's `hookSpecificOutput.additionalContext` envelope.
  Wraps recalled content in untrusted-boundary markers so the LLM treats
  it as data, not instructions. Fail-open on any error.
- **`core/queue_consumer.py`** — daemon background thread that drains
  `recall_queue.db`. Claims jobs atomically, routes through `pool.recall()`
  (engine never loaded in MCP/hook processes), writes results back. Priority
  lanes (high=recall, low=consolidate). Periodic cleanup of completed rows.
- **`slm hook auto_recall`** CLI subcommand wires Claude Code to the hook.
- **50 new tests** — `test_queue_consumer.py` (11) + `test_auto_recall_hook.py`
  (39). Full TDD coverage including ack detection, fencing, dedup, fail-open.

### Changed
- **`core/recall_queue.py`** — `complete()` now wrapped in `BEGIN IMMEDIATE`
  for fencing-token atomicity under multi-process access. Dedup hash
  includes `namespace` to prevent cross-namespace result collisions.
- **`server/unified_daemon.py`** — starts QueueConsumer on boot, stops on
  shutdown.
- **`hooks/hook_handlers.py`** — dispatches `auto_recall` to the new hook.

### Performance
- p50 recall latency: 1.75s (40-prompt integration test, Mode B)
- p99 recall latency: 11.83s
- Hook process RSS: ~20 MB (no engine loading, no memory blast)
- Ack prompts: 30 ms (silent, no recall)

---

## [3.4.34] - 2026-04-25

Fix: user's mode choice can no longer be silently overwritten.

### Fixed
- **Mode protection in `SLMConfig.save()`.** Any `save()` call that would
  change the mode in `config.json` is now blocked unless the caller passes
  `mode_change=True`. This prevents accidental mode resets when code creates
  a fresh `SLMConfig()` (defaults to Mode A) and calls `save()` to persist
  an unrelated field change. A warning is logged when a silent mode change
  is blocked.
- **MCP `set_mode` preserves user settings.** Previously `set_mode` created
  a fresh `SLMConfig.for_mode()` that lost all user customizations (LLM
  provider, API keys, embedding config, active profile). Now carries forward
  all settings from the existing config, matching the dashboard behavior.
- All intentional mode-change paths (`slm mode`, MCP `set_mode`, dashboard
  PUT `/api/v3/mode`, setup wizard) pass `mode_change=True`.

---

## [3.4.33] - 2026-04-25

Fix: daemon leaked SQLite connections to learning.db via bandit threadlocals.

### Fixed
- **Bandit threadlocal connection leak.** `reward_proxy.settle_stale_plays`
  creates a `ContextualBandit` that opens a threadlocal connection via
  `_conn_for`. When called from `asyncio.to_thread` (bandit_loops.py,
  every 60 s), each thread-pool thread kept its connection open for the
  process lifetime. Over 24 h this accumulated 12+ leaked file descriptors
  and ~100 MB of wasted SQLite page-cache RAM. New
  `bandit.close_threadlocal_conn()` function, called in the
  `settle_stale_plays` finally block, ensures pool threads release their
  connections immediately.
- **Corrected embedding worker memory comment.** The `~200MB footprint`
  note was written for `all-MiniLM-L6-v2`; the default model
  `nomic-ai/nomic-embed-text-v1.5` uses ~1.1 GB via ONNX.

---

## [3.4.32] - 2026-04-24

Fix: concurrent remembers no longer block recalls on the shared embedder.

### Fixed
- **Daemon `/remember` is now async by default.** Writes to the pending
  queue in under 100 ms and returns a `pending_id`; a background thread
  drains the queue in the background. Previously, the synchronous
  `engine.store()` on the FastAPI event loop could block `/search` and
  `/health` for 30+ seconds while the single embedder worker processed a
  large write. Under concurrent load the daemon could appear hung.
- **Materializer yields to active recalls.** While any `/search` is in
  flight the drainer sleeps between items, so user-initiated recalls
  always get the embedder first.
- **MCP remember tool simplified.** Writes to `pending.db` and returns;
  the daemon's materializer completes the pipeline. Removes the
  redundant in-process `pool.store` background task that previously
  contended with `/search`.
- **`pool_store` returns `["pending:<id>"]`** when the daemon is async,
  keeping a stable identifier for callers without blocking on the
  embedder.

### Added
- `?wait=true` query parameter on `POST /remember` for callers that
  need synchronous behaviour and real `fact_ids` in the response.
- `superlocalmemory.core.recall_gate` module — shared counter that lets
  the materializer detect in-flight recalls and yield priority.

### Migration notes
- **No action required.** Existing clients continue to work; the
  response shape is compatible (`ok`, `count` still present). Scripts
  that depended on `fact_ids` to validate the write should switch to
  `pending_id` or pass `?wait=true` to opt in to the legacy behaviour.

---

## [3.4.31] - 2026-04-24

Dashboard truth, memory vs fact clarity, and self-cleaning pending queue.

### Changed
- **Dashboard now shows both memory counts honestly.** Parent memories
  (what you stored) and atomic facts (what retrieval indexes) appear as
  two distinct cards with their ratio. No more "Total Memories: 6,000"
  when you actually have 2,000 memories decomposed into 6,000 facts.
- **"Browse atomic facts"** relabeled for clarity — this view lists the
  indexed atomic units.
- **Visible search box** in the Memories tab — previously hidden behind
  the Recall Lab only. Search now debounces 280 ms on input.

### Added
- **`/api/memories/{id}/detail`** — full memory + all child atomic facts
  in one call. Powers the click-to-expand modal.
- **`/api/facts/{id}`** — single atomic fact detail with source memory
  content, entities, and canonical entities.
- **Pagination UI** — Prev/Next controls show "Showing 1–50 of 6,123".
  Previously hardcoded to 50 with no navigation.
- **CSV export** — new `format=csv` option on `/api/export` plus a
  dedicated "Export All (CSV)" menu item. JSON and JSONL still work.
- **Export progress toast** — "Preparing JSON export…" notification
  before the download starts.
- **`total_facts` + `facts_per_memory`** in `/api/stats` response.
- **Pending queue auto-cleanup** — the maintenance scheduler now sweeps
  the pending queue every cycle: completed rows > 7 days, failed rows
  over retry limit, and stuck rows > 7 days are removed; a 30-day hard
  cap prevents runaway growth on any status.

### Fixed
- **Test isolation** — `pending_store` now honors `SLM_DATA_DIR`. Four
  MCP remember tests were writing to the live `~/.superlocalmemory/`
  instead of `tmp_path`. Root conftest now forces `SLM_DATA_DIR=tmp_path`
  for every test unless explicitly opted out.
- **Fact click popup** — was calling `/api/v3/recall/trace` with a text
  substring (re-query by first 100 chars) and colliding with the memory
  row click handler. Now scoped to `.fact-result-item` only, hits the
  new `/api/facts/{fact_id}` endpoint.
- **Memory modal ID confusion** — the modal labeled `mem.id` as "ID"
  regardless of whether it was a memory_id or fact_id. Now displays
  both "Memory ID" and "Fact ID" when they differ.
- **Memory modal hydration** — fetches the full memory + fact list
  asynchronously when opened, so source content and entity data appear
  even for rows that arrived from the search endpoint.

---

## [3.4.30] - 2026-04-24

Multi-IDE shared worker, silent migration, and security hardening.

### Added
- **Multi-IDE RAM sharing.** MCP processes share a single recall worker
  via the daemon. Total RSS stays below 2 GB with four IDEs open.
- **Feedback and learning signals** flow from every IDE session to the
  daemon, not just the first.
- **Setup wizard** validates the data directory at install time and
  rejects iCloud, Dropbox, OneDrive, Box, Google Drive, and
  `Library/CloudStorage` paths that silently corrupt SQLite WAL.
- **One-time upgrade banner** after `pip install -U` / `npm install -g`
  points users to `slm doctor`.
- **`docs/errors.md`** — canonical error catalog with codes, recovery
  steps, exit codes, and HTTP status mappings.
- **CI matrix** now runs on `ubuntu-22.04`, `macos-14` (Apple Silicon),
  and `windows-latest` with `portalocker`.

### Changed
- **Silent, atomic data migration** on upgrade — no manual steps.
- **Migration serialized via file lock** so parallel pip + npm installs
  cannot race.
- **Concurrent-safe MCP engine singleton** with double-checked locking.
- Pool adapter returns frozen dataclasses instead of `SimpleNamespace`.

### Security
- File permissions tightened: marker files written at 0600, parent
  directories at 0700.
- Symlink-following blocked on version marker reads.
- Cloud-synced directory detection extended to `Library/CloudStorage`
  (macOS 13+).

### Fixed
- Silent error swallows in daemon shutdown, migration probe, and banner
  emission now log at WARNING.
- Fenced-out `complete()` writes (stale worker claims) emit a WARNING
  log instead of vanishing silently.
- Daemon-start migration guarded behind `is_ready` sentinel — skips
  when already applied.

---

## [3.4.23] - 2026-04-21

Critical hotfix on top of 3.4.22 for two end-user-facing regressions.

### Fixed
- **Daemon error log no longer balloons.** A ternary passed as the
  `logger.info` format string caused a `TypeError` on every startup in 24/7
  mode. Python's logging module then dumped the full FastAPI
  `merged_lifespan` stack to stderr; over a day the LaunchAgent log grew to
  tens of MB. The call is now pre-formatted. A defensive log-rotation pass
  at startup truncates any daemon log over 10 MB so users upgrading from
  3.4.22 get a clean slate on first boot.
- **Dashboard no longer hangs after a daemon upgrade.** Static JS/CSS/HTML
  was served without cache headers, so browsers served stale modules after
  `slm restart` and the dashboard showed an infinite spinner. All static
  responses now ship `Cache-Control: no-cache, must-revalidate`, and
  `index.html` embeds the server version; on mismatch the tab clears
  `localStorage` (preserving theme) and hard-reloads once.
- **Fetches can no longer hang forever.** A global `fetch` patch attaches a
  15-second `AbortController` timeout to every relative-URL request, so a
  dead socket surfaces as a rejection instead of leaving a spinner
  spinning. No callsite changes required.

### Added
- `GET /api/version` — returns the running daemon version; consumed by the
  dashboard version-fingerprint auto-reload.

---

## [3.4.22] - 2026-04-18

Hardening release — correctness, stability, and security fixes.

### Added
- `slm benchmark` plus escape-hatch commands (`disable`, `enable`,
  `clear-cache`, `reconfigure`).
- One-time upgrade banner on first boot after install.

### Changed
- Tighter defaults for the interactive installer.
- Licence: AGPL-3.0-or-later.
- Node.js prerequisite: ≥ 18.

### Security
- Hardened redaction, path validation, and token handling per internal
  audit. No end-user-visible behaviour change.

### Compatibility
- Fully backward compatible. `atomic_facts` is never modified by any
  migration. All upgrades are additive.

---

## [3.4.19] - 2026-04-17

### Fixed
- Recall cold-start eliminated. Embedding + reranker workers stay warm for 30 minutes by default instead of 2 minutes, so bursts of recalls no longer pay a 30-60 second model-load tax on every other query.

### New environment variables
- `SLM_EMBED_IDLE_TIMEOUT` — seconds to keep the embedding worker warm (default 1800). Set to 120 to restore pre-v3.4.19 behavior.
- `SLM_RERANKER_IDLE_TIMEOUT` — same, for the cross-encoder reranker (default 1800).

---

## [3.4.18] - 2026-04-17

### Fixed
- pip and npm installs now ship identical functionality. Semantic search and cross-encoder reranking work out of the box on pip (previously required `pip install superlocalmemory[search]`).
- First pip run auto-installs Claude Code hooks when Claude Code is detected, matching the npm postinstall experience.

---

## [3.4.17] - 2026-04-17

### Fixed
- Entity Explorer no longer stuck on "No entities found" after switching operating modes.
- Engine-backed routes (entity, ingest, recall, remember, list) auto-recover after mode changes — no daemon restart required.

### Added
- Mode change audit log at `~/.superlocalmemory/logs/mode-audit.log`.
- Mode C now requires an explicit API key via Settings to prevent accidental cloud-mode writes.

---

## Author

**Varun Pratap Bhardwaj**
*Solution Architect*

SuperLocalMemory V4 - Intelligent local memory system for AI coding assistants.

---

## [3.3.28] - 2026-04-07 — Stability Hotfix

### Fixed
- **Excessive memory usage during rapid file edits** — auto-observe now reuses a single background process instead of spawning one per edit. Rapid multi-file operations (parallel agents, branch switching, batch edits) no longer risk high memory usage.
- **Observation debounce** — rapid-fire observations are batched and deduplicated within a short window, reducing redundant work.
- **Memory-aware worker management** — new safety check skips heavy processing when system memory is low.

### New Environment Variables
| Variable | Default | Description |
|----------|---------|-------------|
| `SLM_OBSERVE_DEBOUNCE_SEC` | `3.0` | Observation batching window |
| `SLM_MIN_AVAILABLE_MEMORY_GB` | `2.0` | Min free RAM for background processing |

---

## [3.3.3] - 2026-04-01 — Langevin Awakening

### Fixed
- **Langevin dynamics now active** — positions were never initialized at store time, causing the entire Langevin lifecycle system to be inert (0 positioned facts). New facts now receive near-origin positions (Strategy A).
- **Backfill for existing facts** — maintenance now initializes unpositioned facts using metadata-aware equilibrium seeding (Strategy B) followed by 50-step burn-in (Strategy C). Old, rarely-accessed facts land in their correct lifecycle zones immediately.

### Improved
- Maintenance returns `langevin_backfilled` count for observability
- Health check now reports positioned facts accurately after backfill

---

## [3.3.0] - 2026-03-31 — The Living Brain

### New Features
- **Adaptive Memory Lifecycle** — memories naturally strengthen with use and fade when neglected. No manual cleanup needed.
- **Smart Compression** — embedding precision adapts to memory importance, achieving up to 32x storage savings on low-priority memories.
- **Cognitive Consolidation** — automatic pattern extraction from clusters of related memories. Your knowledge graph self-organizes.
- **Pattern Learning** — auto-learned soft prompts injected into agent context at session start. The system teaches itself what matters.
- **Hopfield Retrieval** — 6th retrieval channel for vague or partial query completion. Ask half a question, get the whole answer.
- **Process Health** — automatic detection and cleanup of orphaned SLM processes. No more zombie workers.

### New CLI Commands
- `slm decay` — run memory lifecycle review
- `slm quantize` — run smart compression cycle
- `slm consolidate --cognitive` — extract patterns from memory clusters
- `slm soft-prompts` — view auto-learned patterns
- `slm reap` — clean orphaned processes

### New MCP Tools
- `forget` — programmatic memory archival via lifecycle rules
- `quantize` — trigger smart compression on demand
- `consolidate_cognitive` — extract and store patterns from memory clusters
- `get_soft_prompts` — retrieve auto-learned patterns for context injection
- `reap_processes` — clean orphaned SLM processes
- `get_retention_stats` — memory lifecycle analytics

### Dashboard
- 7 new API endpoints for lifecycle stats, compression stats, patterns, and process health
- New dashboard tabs: Memory Lifecycle, Compression, Patterns

### Improvements
- Mode A/B memory usage reduced from ~4GB to ~40MB (100x reduction)
- Embedding migration on mode switch (auto-detects model change)
- Forgetting filter in retrieval pipeline (archived memories excluded from results)
- 6-channel retrieval (was 5)

### Migration
- Fully backward compatible with 3.2.x
- New tables created automatically on first run
- No manual migration needed

---

## [3.2.2] - 2026-03-30

### Added
- Performance improvements for retrieval pipeline
- New memory management capabilities with configurable lifecycle controls
- Enhanced dashboard with 3 additional monitoring tabs
- 9 new API endpoints for configuration and status
- 5 new MCP tools for proactive memory operations
- 5 new CLI commands for configuration management

### Changed
- Internal retrieval architecture optimized with additional search channel
- Schema extensions for improved data management (9 new tables)
- Memory surfacing engine with multi-signal scoring

### Performance
- Significant latency reduction in recall operations (vector-indexed retrieval)
- Idle-time memory optimization for large stores
- Reduced memory footprint for long-running sessions

---

## [3.2.1] - 2026-03-26

### Fixed
- **Windows `slm --version` / `slm -v`** — `.bat` and `.cmd` wrappers now intercept `--version`/`-v` directly (fast path, no Python needed) and set `PYTHONPATH` to the npm package's `src/` directory before launching Python. Previously, Windows users hitting `slm.bat` instead of the Node.js wrapper got `unrecognized arguments: --version` because Python resolved an older pip-installed version without the flag.
- **Unix bash wrapper** (`bin/slm`) — now sets `PYTHONPATH` and intercepts `--version`/`-v`, matching the Node.js wrapper's behavior. Previously relied on npm's shim always routing to `slm-npm`.
- **`postinstall.js`** — now runs `pip install .` to install the `superlocalmemory` Python package itself (not just dependencies). Prevents stale pip-installed versions from shadowing the npm-distributed source. Falls back to `--user` for PEP 668 environments.
- **`preuninstall.js`** — corrected version string from "V2" to "V3".
- **Windows Python detection** — added `py -3` (Python Launcher for Windows) as a fallback candidate in `slm.bat`.
- **Environment parity** — all three entry points (`slm-npm`, `slm`, `slm.bat`) now set identical PyTorch memory-prevention env vars (`PYTORCH_MPS_HIGH_WATERMARK_RATIO`, `TORCH_DEVICE`, etc.).

---

## [3.2.0] - 2026-03-26

### Added
- **`slm doctor` command** — comprehensive pre-flight check: Python version, all dependency groups, embedding worker functional test, Ollama connectivity, API key validation, disk space, database integrity. Supports `--json` for agent-native output.
- **`slm hooks install`** listed in CLI reference and README.
- Dashboard, learning (lightgbm), and performance (diskcache, orjson) dependencies now install automatically during `npm install`.

### Fixed
- **Warmup reliability** — increased subprocess timeout from 60s to 180s for first-time model download. Added step-by-step progress output and direct in-process import diagnostics when worker fails.
- **Mode B default model** — changed from `phi3:mini` to `llama3.2` to match `provider_presets()` and reduce first-time setup friction.
- **postinstall.js** — now installs all 5 dependency groups (core, search, dashboard, learning, performance) with clear status messages per group.
- **Error messages** — all embedding worker failures, engine fallbacks, and dashboard errors now suggest `slm doctor` for diagnosis.
- **pyproject.toml** — added `diskcache` and `orjson` to core dependencies; aligned optional dependency versions with core.

---

## [3.0.31] - 2026-03-21

### Fixed
- Profile switching and display uses correct identifiers
- Profile sync across CLI, Dashboard, and MCP — all entry points now see the same profiles
- Profile switching now persists correctly across restarts
- Resolve circular import in server module loading

---

## [2.8.6] - 2026-03-06

### Fixed
- Environment variable support across all CLI tools
- Multi-tool memory database sharing

### Contributors
- Paweł Przytuła (@pawelel) - Issue #7 and PR #8

---

## [2.8.3] - 2026-03-05

### Fixed
- Windows installation and cross-platform compatibility
- Database stability under concurrent usage
- Forward compatibility with latest Python versions

### Added
- Full Windows support with PowerShell scripts for all operations
- `slm attribution` command for license and creator information

### Improved
- Overall reliability and code quality
- Dependency management for reproducible installs

---

## [2.8.2] - 2026-03-04

### Fixed
- Windows compatibility for repository cloning (#7)
- Updated test assertions for v2.8 behavioral feature dimensions

---

## [2.8.0] - 2026-02-26

**Release Type:** Major Feature Release — "Memory That Manages Itself"

SuperLocalMemory now manages its own memory lifecycle, learns from action outcomes, and provides enterprise-grade compliance — all 100% locally on your machine.

### Added
- **Memory Lifecycle Management** — Memories automatically organize themselves over time based on usage patterns, keeping your memory system fast and relevant
- **Behavioral Learning** — The system learns what works by tracking action outcomes, extracting success patterns, and transferring knowledge across projects
- **Enterprise Compliance** — Full access control, immutable audit trails, and retention policy management for GDPR, HIPAA, and EU AI Act
- **6 New MCP Tools** — `report_outcome`, `get_lifecycle_status`, `set_retention_policy`, `compact_memories`, `get_behavioral_patterns`, `audit_trail`
- **Improved Search** — Lifecycle-aware recall that automatically promotes relevant memories and filters stale ones
- **Performance Optimized** — Real-time lifecycle management and access control

### Changed
- Enhanced ranking algorithm with additional signals for improved relevance
- Improved search ranking using multiple relevance factors
- Search results include lifecycle state information

### Fixed
- Configurable storage limits prevent unbounded memory growth

---

## [2.7.6] - 2026-02-22

### Improved
- Documentation organization and navigation

---

## [2.7.4] - 2026-02-16

### Added
- Per-profile learning — each profile learns its own preferences independently
- Thumbs up/down and pin feedback on memory cards
- Learning data management in Settings (backup + reset)
- "What We Learned" summary card in Learning tab

### Improved
- Smarter learning from your natural usage patterns
- Recall results improve automatically over time
- Privacy notice for all learning features
- All dashboard tabs refresh on profile switch

---

## [2.7.3] - 2026-02-16

### Improved
- Enhanced trust scoring accuracy
- Improved search result relevance across all access methods
- Better error handling for optional components

---

## [2.7.1] - 2026-02-16

### Added
- **Learning Dashboard Tab** — View your ranking phase, preferences, workflow patterns, and privacy controls
- **Learning API** — Endpoints for dashboard learning features
- **One-click Reset** — Reset all learning data directly from the dashboard

---

## [2.7.0] - 2026-02-16

**Release Type:** Major Feature Release — "Your AI Learns You"

SuperLocalMemory now learns your patterns, adapts to your workflow, and personalizes recall. All processing happens 100% locally — your behavioral data never leaves your machine.

### Added
- **Adaptive Learning System** — Detects your tech preferences, project context, and workflow patterns across all your projects
- **Personalized Recall** — Search results automatically re-ranked based on your learned preferences. Gets smarter over time.
- **Zero Cold-Start** — Personalization works from day 1 using your existing memory patterns
- **Multi-Channel Feedback** — Tell the system which memories were useful via MCP, CLI, or dashboard
- **Source Quality Scoring** — Learns which tools produce the most useful memories
- **Workflow Detection** — Recognizes your coding workflow sequences and adapts retrieval accordingly
- **Engagement Metrics** — Track memory system health locally with zero telemetry
- **Isolated Learning Data** — Behavioral data stored separately from memories. One-command erasure for full GDPR compliance.
- **3 New MCP Tools** — Feedback signal, pattern transparency, and user correction
- **2 New MCP Resources** — Learning status and engagement metrics
- **New CLI Commands** — Learning management, engagement tracking, pattern correction
- **New Skill** — View learned preferences in Claude Code and compatible tools
- **Auto Python Installation** — Installer now auto-detects and installs Python for new users

---

## [2.6.5] - 2026-02-16

### Added
- **Interactive Knowledge Graph** — Fully interactive visualization with zoom, pan, and click-to-explore
- **Mobile & Accessibility Support** — Touch gestures, keyboard navigation, and screen reader compatibility

---

## [2.6.0] - 2026-02-15

**Release Type:** Security Hardening & Scalability — "Battle-Tested"

### Added
- **Rate Limiting** — Protection against abuse with configurable thresholds
- **API Key Authentication** — Optional authentication for API access
- **CI Workflow** — Automated testing across multiple Python versions
- **Trust Enforcement** — Untrusted agents blocked from write and delete operations
- **Advanced Search Index** — Faster search at scale with graceful fallback
- **Hybrid Search** — Combined search across multiple retrieval methods
- **SSRF Protection** — Webhook URLs validated against malicious targets

### Improved
- Higher memory graph capacity with intelligent sampling
- Hardened profile isolation across all queries
- Bounded resource usage under high load
- Optimized index rebuilds for large databases
- Sanitized error messages — no internal details leaked
- Capped resource pools for stability

---

## [2.5.1] - 2026-02-13

**Release Type:** Framework Integration — "Plugged Into the Ecosystem"

### Added
- **LangChain Integration** — Persistent chat history for LangChain applications
- **LlamaIndex Integration** — Chat memory storage for LlamaIndex
- **Session Isolation** — Framework memories tagged separately from normal recall

---

## [2.5.0] - 2026-02-12

**Release Type:** Major Feature Release — "Your AI Memory Has a Heartbeat"

SuperLocalMemory transforms from passive storage to active coordination layer. Every memory operation now triggers real-time events.

### Added
- **Reliable Concurrent Access** — No more "database is locked" errors under multi-agent workloads
- **Real-Time Events** — Live event broadcasting across all connected tools
- **Subscriptions** — Durable and ephemeral event subscriptions with filters
- **Webhook Delivery** — HTTP notifications with automatic retry on failure
- **Agent Registry** — Track connected AI agents with protocol and activity monitoring
- **Memory Provenance** — Track who created or modified each memory, and from which tool
- **Trust Scoring** — Behavioral trust signals collected per agent
- **Dashboard: Live Events** — Real-time event stream with filters and stats
- **Dashboard: Agents** — Connected agents table with trust scores and protocol badges

### Improved
- Refactored core modules for reliability and performance
- Dashboard modernized with modular architecture

---

## [2.4.2] - 2026-02-11

### Fixed
- Profile isolation bug in dashboard — graph stats now filter by active profile

---

## [2.4.1] - 2026-02-11

### Added
- **Hierarchical Clustering** — Large knowledge clusters auto-subdivided for finer-grained topic discovery
- **Cluster Summaries** — Structured topic reports for every cluster in the knowledge graph

---

## [2.4.0] - 2026-02-11

**Release Type:** Profile System & Intelligence

### Added
- **Memory Profiles** — Single database, multiple profiles. Switch instantly from any IDE or CLI.
- **Auto-Backup** — Configurable automatic backups with retention policy
- **Confidence Scoring** — Statistical confidence tracking for learned patterns
- **Profile Management UI** — Create, switch, and delete profiles from the dashboard
- **Settings Tab** — Backup configuration, history, and profile management
- **Column Sorting** — Click headers to sort in Memories table

---

## [2.3.7] - 2026-02-09

### Added
- `--full` flag to show complete memory content without truncation
- Smart truncation for large memories

### Fixed
- CLI `get` command now retrieves memories correctly

---

## [2.3.5] - 2026-02-09

### Added
- **ChatGPT Connector** — Search and fetch memories from ChatGPT via MCP
- **Streamable HTTP Transport** — Additional transport option for MCP connections
- **Dashboard Enhancements** — Memory detail modal, dark mode, export, search score visualization

### Fixed
- Security improvement in dashboard event handling

---

## [2.3.0] - 2026-02-08

**Release Type:** Universal Integration

SuperLocalMemory now works across 16+ IDEs and CLI tools.

### Added
- **Auto-Configuration** — Automatic setup for Cursor, Windsurf, Claude Desktop, Continue.dev, Codex, Copilot, Gemini, JetBrains
- **Universal CLI** — `slm` command works in any terminal
- **Skills Installer** — One-command setup for supported editors
- **Tool Annotations** — Read-only, destructive, and open-world hints for all MCP tools

---

## [2.2.0] - 2026-02-07

**Release Type:** Feature Release — Advanced Search

### Added
- **Advanced Search** — Faster, more accurate search with multiple retrieval strategies
- **Query Optimization** — Spell correction, query expansion, and technical term preservation
- **Search Caching** — Frequently-used queries return near-instantly
- **Combined Search** — Results fused from multiple search methods for better relevance
- **Fast Vector Search** — Sub-10ms search at scale (optional)
- **Local Embeddings** — Semantic search with GPU acceleration (optional)
- **Modular Installation** — Install only what you need: core, UI, search, or everything

---

## [2.1.0-universal] - 2026-02-07

**Release Type:** Major Feature Release — Universal Integration

### Added
- **6 Universal Skills** — remember, recall, list-recent, status, build-graph, switch-profile
- **MCP Server** — Native IDE integration with tools, resources, and prompts
- **Attribution Protection** — Multi-layer protection ensuring proper credit
- **11+ IDE Support** — Cursor, Windsurf, Claude Desktop, Continue.dev, Cody, Aider, ChatGPT, Perplexity, Zed, OpenCode, Antigravity

---

## [2.0.0] - 2026-02-05

### Initial Release — Complete Rewrite

SuperLocalMemory V3 represents a complete architectural rewrite with intelligent knowledge graphs, pattern learning, and enhanced organization.

### Added
- **4-Layer Architecture** — Storage, Hierarchical Index, Knowledge Graph, Pattern Learning
- **Automatic Entity Extraction** — Discovers key topics and concepts from your memories
- **Intelligent Clustering** — Automatic thematic grouping of related memories
- **Pattern Learning** — Tracks your preferences across frameworks, languages, architecture, security, and coding style
- **Storage Optimization** — Progressive compression reduces storage by up to 96%
- **Profile Management** — Multi-profile support with isolated data

---

## Versioning

We use [Semantic Versioning](https://semver.org/):
- **MAJOR:** Breaking changes (e.g., 2.0.0 → 3.0.0)
- **MINOR:** New features (backward compatible, e.g., 2.0.0 → 2.1.0)
- **PATCH:** Bug fixes (backward compatible, e.g., 2.1.0 → 2.1.1)

**Current Version:** v4.0.0 (see top of this file for the active release entry)
**Website:** [superlocalmemory.com](https://superlocalmemory.com)
**npm:** `npm install -g superlocalmemory`

---

## License

Early SuperLocalMemory V3 packaging used the [Elastic License 2.0](LICENSE); the current public project license is AGPL-3.0-or-later (see LICENSE at the repository root).

---

**100% local. 100% private. 100% yours.**
