# Lessons: agents that stop repeating a corrected mistake

You correct an agent. A week later, in another app or on another model, it does the same thing again. The correction was saved. Nobody looked at it at the moment that mattered.

A lesson ties your correction to the action it is about. When any of your agents is about to do that thing again, SLM returns the step once with your words. The agent can change course, or make the same call again and it goes through.

- **It is a reminder, not a block.** You see no approval. Each lesson speaks at most once per conversation, and at most three lessons speak in one conversation.
- **What you ask for now wins.** If you just said "use the big model for this", a lesson about the big model stays quiet for your next few messages.
- **It fails open.** If SLM is slow, stopped or broken, the step runs.

## How a lesson is made

1. **You correct the agent** in plain words. SLM notices likely corrections with fixed rules on your computer and tells the agent how to save one. It speaks straight away only if its quote is found in your own recent messages. Otherwise it waits for your yes.
2. **You teach one yourself:**

   ```bash
   slm lessons add "Edit src and run the build" --action edit_file --path "dist/**" --because "never edit dist by hand"
   ```

3. **From rules you already saved.** `slm lessons rules` lists the ones about actions. Ask your agent to turn the ones you still want into lessons. Each waits for your yes.

SLM never makes a lesson from usage statistics or from what an agent decided by itself.

## What a lesson can watch

| Action | Examples of conditions |
|---|---|
| `start_agent` | no model named, model has "large", three within 30 minutes |
| `run_command` | command has "rm -r" |
| `edit_file`, `read_file` | file `dist/**` |
| `web`, `send_message` | address or recipient has a word |
| `tool:<name>` | any other tool |

Conditions: `--missing FIELD`, `--has FIELD=WORD,WORD`, `--lacks FIELD=WORD,WORD`, `--path GLOB`, `--count N/MINUTES`. All must hold. `--unless WORD` names words that mean you asked for it. `--project FOLDER` keeps it to one folder.

## Seeing and choosing

```bash
slm lessons                 # each lesson, what it did, and which wait for you
slm lessons accept ID       # also: pause, delete
slm lessons on              # or: suggest (learn, never speak), off
```

The dashboard has the same under **Memories, Lessons**. For each lesson you see how often it reminded an agent, how often the agent changed course and how often it went ahead. If agents went ahead three times in a row, SLM asks whether you still want it. An agent that ignores a lesson cannot switch it off.

## Profiles, teams and privacy

Lessons belong to one profile, so work and personal never mix. They live in tables of their own: your memories, recall and ranking do not change. Everything stays on your computer, with no model call. The per-conversation file holds ids, times and hashes, never your text. A caller from outside your computer can propose a lesson but cannot make it speak.

## Where it works

| App | Second look |
|---|---|
| Claude Code, Codex, Muse, Antigravity, Hermes | Yes |
| Copilot | The correction note only: its hook file has no step before a tool |
| Cursor, VS Code, other MCP apps | Lessons can be saved and managed, but do not speak there |

## Limits

- Lessons are for actions. A correction about taste (tone, colour, pacing) shows no tool call to catch.
- Spotting corrections reads English. In any language you can still teach a lesson yourself, or ask your agent to.
- An agent can still go ahead after the reminder. The counts show you when that happens.

The idea that having a rule is not the same as following it, and that a check at the moment of action helps, is measured in *TellOnce* ([arXiv:2606.13174](https://arxiv.org/abs/2606.13174)). That an agent is a poor judge of its own lessons is shown in [arXiv:2610.18427](https://arxiv.org/abs/2610.18427).
