---
name: slm-profile
description: Memory profiles (separate namespaces inside one SuperLocalMemory store) and MCP tool sets (which tools your host sees). Use switch_profile or slm profile switch to change the active memory profile, the profile_id argument to read or write another profile for one call, and `slm tools set <name>` to choose the tool set every connected app sees. Required when working across multiple projects, clients, or tenants.
when_to_use: |
  - "Switch to my work profile"
  - "What profile am I currently in?"
  - "Create a profile for this client"
  - "Read the work profile once without leaving this one"
  - "I need mesh or code-graph tools" (a tool-set question, not a profile switch)
  - "Why can't I see tool X?"
  - Multi-project workflows needing memory isolation
  - Switching between personal and team workspaces
allowed-tools: switch_profile, get_status, Bash(slm:*)
---

# slm-profile — Memory Profiles and Tool Sets

Two different things are called "profile" in SuperLocalMemory. Keep them apart.

- A **memory profile** is a namespace inside one store. It has its own memories,
  knowledge graph, learned patterns, retention settings and audit trail. A fresh
  install has one, called `default`. This is what `switch_profile`,
  `slm profile` and the `profile_id` argument are about.
- An **MCP tool set** (`SLM_MCP_PROFILE`: `core`, `code`, `full`, `power`,
  `mesh`) decides which tools the server shows your host. `switch_profile` does
  not change it.

A memory profile organises memory. It is not a security boundary: any local
caller that can name a profile can read it, unless the user has turned on company
mode with roles. For memories that must be unreachable from another bot or user,
use a separate data directory (`SLM_DATA_DIR`) or company mode (`slm-governance`).

---

## Memory profiles

```bash
slm profile list [--json]
slm profile create <name> [--json]
slm profile switch <name> [--json]
slm status --json          # data.profile is the active profile
```

Creating a profile is a CLI action; there is no MCP tool for it. Over MCP:

```
switch_profile(
  profile_id: str,         # the name of an existing profile
  everyone: bool = False,  # true: move the whole installation instead
)
```

`switch_profile` moves **this app only** (`"scope": "connection"` in the
answer): every later call from this connection works in the new profile, and
other apps (another agent, a bot, Hermes) keep their own. It lasts until this
app's SuperLocalMemory connection restarts. To start in a profile every time,
the user sets `SLM_PROFILE_ID=<name>` in this app's MCP server entry.

`everyone=true` moves the installation's **active profile** instead: the CLI,
the dashboard and every app that has not chosen its own follow it. An unknown
name is refused (`Profile '<name>' does not exist`); nothing is created. In
company mode a switch is per signed-in user and needs a role on the target
profile. Only switch when the user asks to move; to peek at something, pass
`profile_id` on that one call.

### Reaching another profile for one call

Most tools take an optional `profile_id`: `remember`, `recall`, `search`,
`fetch`, `list_recent`, `update_memory`, `delete_memory`, `session_init`,
`close_session`, `report_outcome`, `report_feedback`, `get_status`,
`get_memory_summary`, the correction and memory-kind tools, and others. A
non-empty value serves that one call from that profile (which must already
exist) and **never moves the active profile**. An empty value means the active
profile. Prefer this to switching and switching back.

```
recall(query="rollout plan", profile_id="work", session_id="<sid>")
remember(content="...", tags="ops", profile_id="client-acme")
```

`forget` and the mesh tools take no `profile_id`; they act on the active profile.

### What a profile isolates

- `recall` returns only the profile's own memories, plus shared or global ones
  only when you opt in (see `slm-scope`).
- `remember` writes to the profile you name or the active one.
- The code graph is not partitioned by profile: it lives in `code_graph.db` in the data directory.
- The `slm_cache_*` key-value cache and `slm_compress` recovery store are keyed
  by the calling agent, not by profile, so switching profiles does not give you
  a clean cache (see `slm-cache`).

### Separate stores

To keep two bots or two clients completely apart, give each its own
`SLM_DATA_DIR` in its MCP config. You can run several SLM MCP servers at once,
named differently (for example `superlocalmemory-personal` and
`superlocalmemory-work`), each pointed at its own directory.

---

## MCP tool sets

| Profile | Tools | What it is |
|---------|-------|------------|
| `core` | 20 tools — remember, recall, search, fetch, expand, list_recent, update_memory, forget, session, optimize, corrections, summaries, switch_profile | Smallest set |
| `code` | 40 tools — core + portable Brain evidence, report_outcome/report_feedback, 6 code-graph tools, memory kinds, bounded loops | For coding agents that need the graph; no mesh, no `get_status` |
| `full` | 60 tools (5 more while images are on) — everyday memory, delete_memory, get_status, observe, saved views, learning tools, skills, optimize, kinds, loops, mesh | The default for every app |
| `power` | 72 tools — full + audit_trail, retention, compaction, consistency_check, behavioral and diagnostic tools | Governance and admin work |
| `mesh` | 9 tools — mesh coordination only | Lightweight cross-session signalling |

Every app gets the 60-tool `full` set unless the user chose another: no plugin
or extension SuperLocalMemory ships sets one. It fits hosts that cap the total
number of MCP tools at about 100. While pictures
and documents are on (`slm media status`), `full` lists 62 tools and `power` 74:
the five picture tools `remember_media`, `get_media`, `remember_document`,
`media_status` and `media_upload_link` are added to both, and never to `core`,
`code` or `mesh` (see `slm-media`). The server reads this when it starts. Two
more environment variables widen or narrow it: `SLM_MCP_ALL_TOOLS=1` registers
every tool (112), and `SLM_MCP_TOOLS=remember,recall,...` registers exactly the names
listed. `SLM_MCP_PROFILE=whole` is also every tool. The code-graph tools beyond
the six in `code` (such as `update_code_graph`, `list_graph_stats`) and tools
such as `core_memory` and `settle_session_outcomes` exist only with
`SLM_MCP_ALL_TOOLS=1`, `whole` or an explicit `SLM_MCP_TOOLS` list. Tools whose
function is to manage the SLM computer are never available to a remote caller.

The tool set is read when the MCP server starts. To change it for every app at
once, the user runs one command and then restarts their apps (or reconnects
them in Dashboard → Connected apps); asking the server at runtime does not work:

```bash
slm tools                 # the current set and how many tools each set has
slm tools set power       # core, code, full, power, mesh or whole
slm tools set default     # back to full
```

An app whose own MCP config sets `SLM_MCP_PROFILE` keeps that value: it wins
over the saved choice, for that app only (`slm connect <ide> --profile <name>`
writes it). Setting `SLM_MCP_PROFILE` to a name that does not exist stops
`slm mcp` with a message listing the valid names. Older count-suffixed names
such as `code20`, `full38` and `power50` still resolve, with a startup warning.
On an install that already has memories, do not set `SLM_DATA_DIR` in the MCP
config: it points the host at a different, empty store.

`switch_profile` is in `core`, `code`, `full` and `power`, and in the default
set. It is not in `mesh`.

---

## If a tool is missing

Check the tool set first: `slm tools` shows it (an app's own `SLM_MCP_PROFILE`,
if set, overrides it for that app). Tell the user which set has the tool and
the command, for example "run `slm tools set power` and restart this app", and
let them decide; widening the set adds tools to every connected app. Mesh tools need `full`, `power`, `mesh` or the
default. Picture and PDF tools need `full`, `power` or `whole` and the feature
turned on (`slm media enable`). Code-graph tools need `code` or `SLM_MCP_ALL_TOOLS=1`. Audit and
retention tools need `power`. `report_outcome` and `report_feedback` need
anything but `core` or `mesh`.

---

## Related skills

- `slm-scope` — opt-in fact sharing across profiles (personal/shared/global)
- `slm-graph` — code-graph tools and the tool set they need
- `slm-mesh` — mesh tools and the tool set they need
- `slm-status` — check the active profile name
- `slm-governance` — roles and company mode

<!-- slm:no-mcp-cli:start -->
## When SLM's MCP tools are not in your tool list

Some hosts block local MCP servers by policy, and many agents, bots and agent frameworks never had them. SuperLocalMemory works the same from any shell, so this skill still applies:

- Run `slm status --json` first. Never report "SLM unavailable" only because an MCP tool is missing.
- Every MCP tool this skill names runs as `slm tool <name> --json '{...}'`, with the same arguments, checks and results: a successful call prints exactly what the MCP tool returns, and a failed one prints `"success": false` with `error.code` and `error.message`. `slm tool describe <name>` shows one tool's arguments; `slm tool list` lists the tools available right now (pictures and documents appear once they are turned on, `slm media status`).
- Every other `slm` command answers in one JSON document on stdout: add `--json` after it, put `slm --json` before it, or set `SLM_JSON=1` in the environment. `slm mcp`, `slm session` and `slm session-context` ignore `SLM_JSON` so servers and hooks keep working; give them `--json` directly. Read `success` first; a failure carries `error.code` and `error.message`. Exit code 0 means success, 1 that the command ran and failed (`error.exit_code` keeps a more specific code), 2 that it could not run, 130 that it was interrupted. Under JSON a command never asks a question: one that needs a confirmation answers `confirmation_required` and names the flag. `slm gdpr export` streams its document over several lines.
- Shortcuts for everyday work: `slm recall "<question>" --json` and `slm remember "<text>" --json`. `slm help --json` lists every command with its options.

The slm-cli skill has the full command reference.
<!-- slm:no-mcp-cli:end -->

---

*SuperLocalMemory v4.2.39 · Qualixar · AGPL-3.0-or-later*
