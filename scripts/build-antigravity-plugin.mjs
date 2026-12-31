#!/usr/bin/env node
// Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
// Licensed under AGPL-3.0-or-later - see LICENSE file
//
// build-antigravity-plugin.mjs — generate antigravity-plugin/ from plugin-src/.
//
// USAGE
//   node scripts/build-antigravity-plugin.mjs           # write
//   node scripts/build-antigravity-plugin.mjs --check   # verify in sync (exit 2)
//
// WHY
//   There was no Antigravity tree at all, so on that host SLM had no skills, no
//   agents, no commands and no hooks — nothing. Every other surface is generated
//   from plugin-src/; this one was simply missing, which is the least visible way
//   for a distribution channel to be broken.
//
//   Derived from the SAME source as the other three so the four cannot drift.

import { readFileSync, writeFileSync, mkdirSync, existsSync, readdirSync } from 'node:fs';
import { join, dirname } from 'node:path';

const ROOT = join(dirname(new URL(import.meta.url).pathname), '..');
const OUT = join(ROOT, 'antigravity-plugin');
const SRC = join(ROOT, 'plugin-src');
const AGENT_ID = 'antigravity';

const manifest = JSON.parse(readFileSync(join(SRC, 'manifest.json'), 'utf8'));
const VERSION = manifest.version;
if (!VERSION) throw new Error('manifest.version missing');

const check = process.argv.includes('--check');
const files = new Map();

const nl = (s) => s.replace(/\n*$/, '\n');
/** Point the memory agent id at this host, as the other builders do. */
const retarget = (s) => s.replace(/SLM_AGENT_ID["']?\s*[:=]\s*["'][^"']+["']/g,
  `SLM_AGENT_ID="${AGENT_ID}"`);
/** Keep every stated version equal to the manifest's. */
function stamp(md) {
  let out = md.replace(/SuperLocalMemory v\d+\.\d+\.\d+/g, `SuperLocalMemory v${VERSION}`);
  const fm = out.match(/^(---\n)([\s\S]*?)(\n---\n)/);
  if (fm && /^version:/m.test(fm[2])) {
    out = out.replace(fm[0], fm[1] + fm[2].replace(/^version:.*$/m, `version: "${VERSION}"`) + fm[3]);
  }
  return out;
}

// skills/, agents/, commands/ — one source, retargeted.
for (const [sub, out] of [['skills', 'skills'], ['agents', 'agents'], ['commands', 'commands']]) {
  const dir = join(SRC, sub);
  if (!existsSync(dir)) continue;
  if (sub === 'skills') {
    for (const e of readdirSync(dir, { withFileTypes: true })) {
      if (!e.isDirectory()) continue;
      const f = join(dir, e.name, 'SKILL.md');
      if (!existsSync(f)) continue;
      files.set(`${out}/${e.name}/SKILL.md`, nl(stamp(retarget(readFileSync(f, 'utf8')))));
    }
  } else {
    for (const e of readdirSync(dir, { withFileTypes: true })) {
      if (!e.isFile() || !e.name.endsWith('.md')) continue;
      files.set(`${out}/${e.name}`, nl(stamp(retarget(readFileSync(join(dir, e.name), 'utf8')))));
    }
  }
}

// Keep the legacy hook tree for already-installed packs, but also emit the
// root-level `hooks.json` required by current Antigravity. Its events and tool
// names are host-native; a Codex-shaped `SessionStart` hook is not discoverable
// by Antigravity 2.x.
{
  const codexHooks = join(ROOT, 'codex-plugin', 'hooks', 'hooks.json');
  if (existsSync(codexHooks)) {
    // The Codex file names the plugin root with a Claude-style variable. Antigravity's own
    // hooks.json below runs `./scripts/...` from the plugin folder, so this copy does the same,
    // through `bash` (the build writes no file modes), and reaches slm by the plugin's launcher
    // instead of a bare `slm` that may not be on that host's PATH (F-12).
    const antigravityHooks = readFileSync(codexHooks, 'utf8')
      .replaceAll('\\"${CLAUDE_PLUGIN_ROOT}/scripts/slm-run\\" hook', 'bash ./scripts/slm-run hook');
    files.set('hooks/hooks.json', nl(antigravityHooks));
  }
  // The launcher the hooks call: the Codex edition (an installed slm first, then the data-folder venv).
  const slmRun = join(ROOT, 'codex-plugin', 'scripts', 'slm-run');
  if (existsSync(slmRun)) files.set('scripts/slm-run', readFileSync(slmRun, 'utf8'));
}

files.set('hooks.json', JSON.stringify({
  'slm-lifecycle': {
    PreInvocation: [
      { type: 'command', command: 'python3 ./scripts/antigravity_hook_adapter.py pre-invocation', timeout: 15 },
    ],
    PreToolUse: [{
      matcher: 'search_web|web_search|web_fetch|read_file|edit_file|write_file|run_command|view_file|write_to_file|replace_file_content|multi_replace_file_content|invoke_subagent|send_message|call_mcp_tool',
      hooks: [{ type: 'command', command: 'python3 ./scripts/antigravity_hook_adapter.py pre-tool', timeout: 5 }],
    }],
    PostToolUse: [{
      matcher: 'read_file|write_file|edit_file|run_command|search_web|invoke_subagent|view_file|write_to_file|replace_file_content|multi_replace_file_content|search_files|web_fetch|web_search|generate_image',
      hooks: [{ type: 'command', command: 'python3 ./scripts/antigravity_hook_adapter.py post-tool', timeout: 5 }],
    }],
    Stop: [{ type: 'command', command: 'python3 ./scripts/antigravity_hook_adapter.py stop', timeout: 10 }],
  },
}, null, 2) + '\n');

// Antigravity communicates with hooks through a JSON protocol. SLM's shared
// lifecycle hooks intentionally emit host-neutral text/JSON, so this stdlib
// adapter translates both Antigravity 2.x and legacy tool schemas into SLM's
// hook contract and converts output into Antigravity's documented response
// shapes. It invokes the installed `slm` executable through `./scripts/slm-run`
// instead of importing package code through an arbitrary Python interpreter.
files.set('scripts/antigravity_hook_adapter.py', `#!/usr/bin/env python3
"""Antigravity 2.x + legacy hook adapter for SuperLocalMemory (v${VERSION})."""
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

TOOL_NAME_MAP = {
    "read_file": "Read",
    "view_file": "Read",
    "write_file": "Write",
    "write_to_file": "Write",
    "edit_file": "Edit",
    "replace_file_content": "Edit",
    "multi_replace_file_content": "MultiEdit",
    "run_command": "Bash",
    "search_web": "WebSearch",
    "web_search": "WebSearch",
    "web_fetch": "WebFetch",
    "invoke_subagent": "Task",
    "search_files": "Grep",
}

WEB_TOOLS = frozenset({"WebSearch", "WebFetch"})
CUE_TOOLS = frozenset({"Read", "Edit", "Write", "MultiEdit", "Bash", "WebSearch", "WebFetch", "Task",
                       "send_message", "call_mcp_tool"})


def payload():
    try:
        value = json.load(sys.stdin)
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def command(action):
    # The plugin's launcher finds the slm the MCP server uses (an installed one, then the
    # data-folder venv) and never fails the host; a bare slm is only the last resort.
    launcher = os.path.join(os.path.dirname(os.path.abspath(__file__)), "slm-run")
    bash = shutil.which("bash")
    if bash and os.path.isfile(launcher):
        return [bash, launcher, "hook", action]
    return ["slm", "hook", action]


def resolve_cwd(data):
    cwd = data.get("cwd")
    if isinstance(cwd, str) and cwd:
        return cwd
    workspace_paths = data.get("workspacePaths")
    if isinstance(workspace_paths, list) and workspace_paths and isinstance(workspace_paths[0], str):
        return workspace_paths[0]
    return ""


def resolve_session_id(data):
    for key in ("conversationId", "session_id", "sessionId"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def normalize_args(raw_args):
    if not isinstance(raw_args, dict):
        return {}
    out = dict(raw_args)
    if "Path" in raw_args and "file_path" not in out:
        out["file_path"] = raw_args["Path"]
    if "TargetFile" in raw_args and "file_path" not in out:
        out["file_path"] = raw_args["TargetFile"]
    if "CommandLine" in raw_args and "command" not in out:
        out["command"] = raw_args["CommandLine"]
    if "Query" in raw_args and "query" not in out:
        out["query"] = raw_args["Query"]
    if "Url" in raw_args and "url" not in out:
        out["url"] = raw_args["Url"]
    return out


def extract_context(raw_output):
    """Extract displayable context from either plain text or hookSpecificOutput JSON."""
    text = (raw_output or "").strip()
    if not text:
        return ""
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                hso = obj.get("hookSpecificOutput")
                if isinstance(hso, dict):
                    ctx = hso.get("additionalContext") or ""
                    return ctx.strip() if isinstance(ctx, str) else ""
                if obj == {}:
                    return ""
        except Exception:
            pass
    return text


def second_look(raw_output):
    """The reason when a lesson returned this call, else an empty string."""
    try:
        hso = json.loads(raw_output or "{}").get("hookSpecificOutput") or {}
        return str(hso.get("permissionDecisionReason") or "") if hso.get("permissionDecision") == "deny" else ""
    except (ValueError, AttributeError):
        return ""


def extract_user_prompt(data):
    for key in ("lastUserInput", "prompt", "userPrompt", "userMessage", "message"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def slm_exec(action, data, timeout=8, deadline=None):
    cwd = resolve_cwd(data)
    env = dict(os.environ, SLM_CLIENT="antigravity")
    run_cwd = None
    if cwd:
        env["CLAUDE_PROJECT_DIR"] = cwd
        if os.path.isdir(cwd):
            run_cwd = cwd
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining < 0.4:
            return 124, ""
        timeout = min(timeout, remaining)
    try:
        result = subprocess.run(
            command(action), input=json.dumps(data), text=True,
            capture_output=True, timeout=timeout, env=env, cwd=run_cwd,
        )
        return result.returncode, result.stdout.strip()
    except Exception:
        return 1, ""


def slm(action, data, timeout=8, deadline=None):
    rc, out = slm_exec(action, data, timeout=timeout, deadline=deadline)
    return out if rc == 0 else ""


def claim_init_lock(marker):
    """Atomically claim one-time init so concurrent PreInvocation calls do not duplicate."""
    if marker is None:
        return None, True
    claim = marker.with_suffix(".claim")
    try:
        fd = os.open(str(claim), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        return claim, True
    except FileExistsError:
        # Age out abandoned claims older than 60s so a crashed init never blocks forever.
        try:
            if (time.time() - claim.stat().st_mtime) > 60:
                claim.unlink(missing_ok=True)
                fd = os.open(str(claim), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                os.close(fd)
                return claim, True
        except OSError:
            pass
        return claim, False
    except OSError:
        return None, True


def marker_dir():
    base = os.environ.get("SLM_DATA_DIR")
    if base:
        return pathlib.Path(base) / ".agy_session_markers"
    return pathlib.Path.home() / ".superlocalmemory" / ".agy_session_markers"


def lifecycle_marker(data):
    session_id = resolve_session_id(data)
    if not session_id:
        return None
    mdir = marker_dir()
    try:
        mdir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:20]
    return mdir / ("slm-init-" + digest)


def write_marker(marker, cwd, full, t=None):
    """Record this conversation's start: its folder, when, and whether it was a full start (B15)."""
    if marker is None:
        return
    try:
        marker.write_text(json.dumps({"cwd": cwd or "", "t": time.time() if t is None else t,
                                      "full": bool(full)}), encoding="utf-8")
    except OSError:
        pass


def recent_full_start(cwd, current_marker, window=600):
    """True when another conversation had a FULL start in the same folder in the last window
    seconds (a subagent, B15). No subagent flag is verified in the payload; this is the time rule."""
    if not cwd:
        return False
    mdir = marker_dir()
    now = time.time()
    try:
        names = [p for p in mdir.iterdir() if p.name.startswith("slm-init-") and p.suffix == ""]
    except OSError:
        return False
    for path in names:
        if current_marker is not None and path.name == current_marker.name:
            continue
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (isinstance(info, dict) and info.get("full") is True and info.get("cwd") == cwd
                and 0 <= now - float(info.get("t", 0)) < window):
            return True
    return False


def is_subagent(data, cwd, current_marker):
    """True when this payload belongs to a child subagent (B15).

    Live Antigravity SessionStart and PreInvocation payloads carry rootConversationId:
    root chats have rootConversationId == conversationId, while child subagents have
    rootConversationId != conversationId. Falls back to recent_full_start only when
    rootConversationId is absent (older hosts)."""
    root_id = data.get("rootConversationId")
    conv_id = resolve_session_id(data)
    if isinstance(root_id, str) and root_id.strip() and conv_id:
        return root_id.strip() != conv_id
    return recent_full_start(cwd, current_marker)


def starts_a_turn(data, marker, prompt):
    """True once per message from the person, not once per model step.

    Antigravity runs PreInvocation before EVERY model call and repeats the message
    (lastUserInput) each time; invocationNum is 0 only on the first call of a turn.
    Recalling on each one searched and injected again after every tool result. A host
    that sends no invocationNum is answered once per different message."""
    inv = data.get("invocationNum")
    if isinstance(inv, int) and not isinstance(inv, bool):
        return inv == 0
    if marker is None:
        return True
    seen = marker.with_name(marker.name + ".turn")
    digest = hashlib.sha256(prompt.encode("utf-8", "replace")).hexdigest()
    try:
        if seen.read_text(encoding="utf-8") == digest:
            return False
    except (OSError, UnicodeError):
        pass
    try:
        seen.write_text(digest, encoding="utf-8")
    except OSError:
        pass
    return True


def already_past_first_turn(data):
    """True when this conversation already has prior turns (prevents duplicate init)."""
    inv = data.get("invocationNum")
    if isinstance(inv, int) and inv > 1:
        return True
    tp = data.get("transcriptPath")
    if isinstance(tp, str) and tp and os.path.isfile(tp):
        try:
            with open(tp, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if '"PLANNER_RESPONSE"' in line:
                        return True
        except OSError:
            pass
    return False


# Antigravity ignores a systemMessage returned from PreToolUse but does accept
# injectSteps from PreInvocation. So the pre-tool reminder is parked in a file
# beside the conversation's marker and handed over at that conversation's next
# invocation, exactly once.
CUE_LIMIT = 4000


def cue_path(marker):
    return marker.with_name(marker.name + ".cue") if marker else None


def stash_cue(marker, text):
    """Park the reminder for the next invocation; with no marker or on any error, drop it."""
    path = cue_path(marker)
    if path is None or not text:
        return
    tmp = path.with_name(path.name + ".tmp" + str(os.getpid()))
    try:
        tmp.write_text(text[:CUE_LIMIT], encoding="utf-8")
        os.replace(str(tmp), str(path))
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def take_cue(marker):
    """Read and remove the parked reminder. Renaming first lets only one caller win it."""
    path = cue_path(marker)
    if path is None:
        return ""
    taken = path.with_name(path.name + ".read" + str(os.getpid()))
    try:
        os.replace(str(path), str(taken))
    except OSError:
        return ""
    try:
        return taken.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return ""
    finally:
        try:
            taken.unlink(missing_ok=True)
        except OSError:
            pass


def main():
    event = sys.argv[1] if len(sys.argv) == 2 else ""
    data = payload()
    session_id = resolve_session_id(data)
    cwd = resolve_cwd(data)

    if event in ("session-start", "pre-invocation"):
        marker = lifecycle_marker(data)
        enriched = dict(data)
        if session_id:
            enriched["session_id"] = session_id
        if cwd:
            enriched["cwd"] = cwd
        # B4: the current prompt reaches slm hook start on stdin (never argv).
        start_prompt = extract_user_prompt(data)
        if start_prompt:
            enriched["prompt"] = start_prompt

        if (marker and marker.exists()) or already_past_first_turn(data):
            parked = take_cue(marker)
            recalled = ""
            prompt = extract_user_prompt(data)
            if len(prompt) >= 8 and starts_a_turn(data, marker, prompt):
                recalled = extract_context(
                    slm("auto_recall", {"prompt": prompt, "session_id": session_id, "cwd": cwd}, timeout=4)
                )
            message = "\\n\\n".join(part for part in (parked, recalled) if part)
            print(json.dumps(
                {"injectSteps": [{"systemMessage": {"systemMessage": message}}]}
                if message else {"injectSteps": []}
            ))
            return

        claim, acquired = claim_init_lock(marker)
        if not acquired:
            print(json.dumps({"injectSteps": []}))
            return

        init_deadline = time.monotonic() + 12.0
        try:
            # Recheck marker under claim lock to close check-then-act contender races.
            if marker and marker.exists():
                print(json.dumps({"injectSteps": []}))
                return
            lite = is_subagent(data, cwd, marker)
            if lite:
                enriched["lite"] = True
            mandate_rc, mandate_raw = slm_exec("mandate", enriched, timeout=6, deadline=init_deadline)
            start_rc, start_raw = slm_exec("start", enriched, timeout=6, deadline=init_deadline)
            mandate_out = extract_context(mandate_raw) if mandate_rc == 0 else ""
            start_out = extract_context(start_raw) if start_rc == 0 else ""
            # The first message gets its own memories too, as in Claude Code (a subagent's does not).
            recalled = ""
            if len(start_prompt) >= 8 and not lite and start_rc == 0:
                recalled = extract_context(slm(
                    "auto_recall", {"prompt": start_prompt, "session_id": session_id, "cwd": cwd},
                    timeout=4, deadline=init_deadline))
            context = "\\n\\n".join(part for part in (mandate_out, start_out, recalled) if part)
            # Mark initialization complete ONLY when start exited 0 (handles both
            # silent success and failed-with-output accurately).
            if marker and start_rc == 0:
                write_marker(marker, cwd, full=not lite)
                starts_a_turn(data, marker, start_prompt)  # this message is answered
        finally:
            if claim is not None:
                try:
                    claim.unlink(missing_ok=True)
                except OSError:
                    pass
        print(json.dumps(
            {"injectSteps": [{"systemMessage": {"systemMessage": context}}]}
            if context else {"injectSteps": []}
        ))

    elif event == "pre-tool":
        tool_call = data.get("toolCall") if isinstance(data.get("toolCall"), dict) else {}
        raw_name = str(tool_call.get("name", ""))
        mapped_name = TOOL_NAME_MAP.get(raw_name, raw_name)
        tool_input = normalize_args(tool_call.get("args", {}))
        hook_payload = {
            "session_id": session_id,
            "tool_name": mapped_name,
            "raw_tool_name": raw_name,
            "tool_input": tool_input,
            "cwd": cwd,
        }
        # Shared 4.0s deadline across both subprocesses (stays under 5s hook timeout).
        deadline = time.monotonic() + 4.0
        parts = []
        if mapped_name in WEB_TOOLS:
            raw_web = slm("before_web", hook_payload, timeout=3.0, deadline=deadline)
            stop = second_look(raw_web)
            if stop:  # memory already covers this search; the same search then runs
                print(json.dumps({"decision": "deny", "reason": stop[:CUE_LIMIT]}))
                return
            web_ctx = extract_context(raw_web)
            if web_ctx:
                parts.append(web_ctx)
        if mapped_name in CUE_TOOLS:
            hook_payload["hook_event_name"] = "PreToolUse"
            raw_cue = slm("cue", hook_payload, timeout=2.0, deadline=deadline)
            again = second_look(raw_cue)
            if again:  # since 4.2.46 a lesson returns this call once; the same call then passes
                print(json.dumps({"decision": "deny", "reason": again}))
                return
            cue_ctx = extract_context(raw_cue)
            if cue_ctx:
                parts.append(cue_ctx)
        # PreToolUse cannot show text to the agent, so park it for the next PreInvocation.
        stash_cue(lifecycle_marker(data), "\\n\\n".join(parts))
        print(json.dumps({"decision": "allow"}))

    elif event == "post-tool":
        tool_call = data.get("toolCall") if isinstance(data.get("toolCall"), dict) else {}
        raw_name = str(tool_call.get("name", ""))
        mapped_name = TOOL_NAME_MAP.get(raw_name, raw_name)
        hook_payload = {
            "session_id": session_id,
            "tool_name": mapped_name,
            "raw_tool_name": raw_name,
            "tool_input": normalize_args(tool_call.get("args", {})),
            "tool_response": data.get("toolResponse", data.get("error", "")),
            "cwd": cwd,
            "workspacePaths": data.get("workspacePaths", []),
        }
        # Shared 4.0s deadline across post_tool_outcome + checkpoint (stays under 5s timeout).
        deadline = time.monotonic() + 4.0
        slm("post_tool_outcome", hook_payload, timeout=2.5, deadline=deadline)
        slm("checkpoint", hook_payload, timeout=2.0, deadline=deadline)
        print("{}")

    elif event == "stop":
        stop_payload = dict(data)
        if session_id:
            stop_payload["session_id"] = session_id
        if cwd:
            stop_payload["cwd"] = cwd
        deadline = time.monotonic() + 8.5
        slm("stop", stop_payload, timeout=4.5, deadline=deadline)
        slm("stop_outcome", stop_payload, timeout=4.5, deadline=deadline)
        # Never delete the persistent session marker on Stop: Antigravity fires
        # Stop at the end of every turn, not only when a conversation closes.
        print(json.dumps({"decision": "allow"}))

    else:
        print("{}")


if __name__ == "__main__":
    main()
`);

// mcp_config.json — how Antigravity starts the server.
files.set('mcp_config.json', JSON.stringify({
  mcpServers: {
    superlocalmemory: {
      command: 'slm',
      args: ['mcp'],
      // No SLM_MCP_PROFILE: the default tool set (full) fits Antigravity's
      // reported 100-tool ceiling, and `slm tools set <name>` changes it for
      // every host at once. Never SLM_MCP_ALL_TOOLS=1 here: every tool is
      // above that ceiling.
      env: {
        SLM_AGENT_ID: AGENT_ID,
      },
      // Antigravity names a tool mcp_<plugin>_<server>_<tool> and rejects any name over
      // 64 characters. observe_bounded_loop_evidence makes 67, so it was offered and
      // refused every time; turn it off here instead of renaming the tool or the server.
      disabledTools: ['observe_bounded_loop_evidence'],
    },
  },
}, null, 2) + '\n');

// plugin.json — the manifest Antigravity reads to list this plugin.
files.set('plugin.json', JSON.stringify({
  name: 'superlocalmemory',
  version: VERSION,
  description:
    'Local-first agent memory with auditable hybrid retrieval. Remember '
    + 'decisions and recall them by asking, entirely on your machine.',
  author: {
    name: 'Qualixar',
    email: 'varun.pratap.bhardwaj@gmail.com',
    url: 'https://github.com/qualixar',
  },
  homepage: 'https://qualixar.com',
  repository: 'https://github.com/qualixar/superlocalmemory',
  license: 'AGPL-3.0-or-later',
  keywords: ['memory', 'mcp', 'agents', 'local-first', 'context-compression'],
  skills: './skills/',
  agents: './agents/',
  commands: './commands/',
  hooks: './hooks/hooks.json',
  mcpServers: './mcp_config.json',
}, null, 2) + '\n');

files.set('_GENERATED.md',
  '# antigravity-plugin/ — GENERATED\n\n'
  + 'Built by `scripts/build-antigravity-plugin.mjs` from `plugin-src/`. '
  + `Version stamped from \`plugin-src/manifest.json\`.\n\nVersion: **${VERSION}**\n\n`
  + 'Do not edit by hand — regenerate instead.\n\n'
  + [...files.keys()].sort().map((p) => `- \`${p}\``).join('\n') + '\n');

let drift = 0;
for (const [rel, content] of files) {
  const path = join(OUT, rel);
  if (check) {
    if (!existsSync(path) || readFileSync(path, 'utf8') !== content) {
      console.error(`drift: ${rel}`);
      drift += 1;
    }
    continue;
  }
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, content);
}
if (check) {
  if (drift) { console.error(`antigravity-plugin: ${drift} file(s) out of sync.`); process.exit(2); }
  console.log('antigravity-plugin: in sync.');
} else {
  console.log(`antigravity-plugin built: ${files.size} files, v${VERSION}.`);
}
