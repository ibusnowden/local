# Custom pi Extensions: Auto Mode, Loop, Tasks, Shell Monitor, Usage

Extensions that add autonomous operation, looped tasks, a persistent task list,
shell monitoring, and token-usage tracking to [pi](https://pi.dev). Drop these
files in `~/.pi/agent/extensions/` (already done) and they auto-load on the next
startup (or run `/reload` to load them in the current session).

| File | Provides |
|------|----------|
| `autonomous.ts` | `/auto` (auto mode) + `/loop` + `autonomous_status` tool + `Ctrl+Shift+A` |
| `tasks.ts` | `tasks` tool + `/tasks` — persistent task list that survives compaction |
| `shell-monitor.ts` | `/shell` + `/shells` + `shell_monitor` tool + live status widget |
| `usage.ts` | `/usage` + `usage` tool + persistent token-usage log + live context meter |
| `goal/` | `/goal` — evaluator-gated goal loop (see `goal/README.md`) |

## Long-horizon robustness (how the pieces fit)

All three autonomous drivers (`/goal`, `/auto`, `/loop`) treat a `length`-stopped
(output-token-truncated) turn as "not finished": they tell the agent to continue
where it left off (up to 8 consecutive times) instead of misreading a truncated
answer as a completed one. Turns that hit the CONTEXT wall are handled one layer
lower: the local "Case 4" patch in pi-ai's `overflow.js` makes pi detect a
length-stop at the wall as an overflow, auto-compact, and retry — the patch is
re-applied idempotently by `/project/inniang/inference/wire-pi-glm52.sh` (run it
after every pi upgrade, which overwrites the patched file). The drivers are
mutually exclusive: the `/goal` evaluator loop takes precedence and `/auto` and
`/loop` refuse to start (and stand down) while a goal is active, so two drivers
never inject competing "continue" messages at the same `agent_end`.

## 1. Auto mode (`/auto`) — autonomous continuation à la Claude Code

When auto mode is on, the agent is automatically prompted to **continue** after
every turn that used tools, so it works through long, multi-step tasks without you
pressing Enter. It stops on its own when a turn produces no tool calls (the agent
is done), when the turn cap is reached, when the agent aborts/errors, or when you
turn it off.

| Command | Action |
|---------|--------|
| `/auto` | Toggle auto mode on/off |
| `/auto on` | Enable auto mode |
| `/auto off` | Disable auto mode |
| `/auto <N>` | Enable with a max of N continuation turns (default 25) |
| `/auto goal <text>` | Enable and immediately start working toward `<text>` |
| `/auto status` | Show current state |
| `/auto help` | Show help |
| `Ctrl+Shift+A` | Toggle auto mode |

Auto mode and `/loop` are mutually exclusive. State persists across `/reload` and
session resume (always restored **paused** — never auto-starts).

**How it decides to continue:** after each `agent_end`, if the just-finished run
used any tools and the cap isn't reached, a follow-up "continue" message is queued.
If the run used no tools (pure text answer), auto mode considers the task done and
turns off. A `length`-truncated turn is continued in place without consuming an
iteration. The `autonomous_status` tool lets the agent recall the current state.

## 2. Loop command (`/loop`) — run a task repeatedly

Re-sends a task as a user message on each iteration and stops on a condition.

| Command | Action |
|---------|--------|
| `/loop <N> <task>` | Run `<task>` up to N times |
| `/loop <task>` | Run `<task>` repeatedly until `/loop stop` or Escape (safety cap 200) |
| `/loop until "<phrase>" <task>` | Run until the agent's response contains `<phrase>` |
| `/loop stop` / `/loop off` | Stop the active loop |
| `/loop status` | Show loop state |
| `/loop help` | Show help |

Examples:

```
/loop 3 run the test suite and fix any failures
/loop until "all tests pass" run npm test and fix failures
/loop reformat the codebase with prettier
```

## 3. Shell monitoring (`/shell`)

Tracks every shell command the agent runs (the `bash` tool) and every `!`/`!!`
command you run, with timing, exit status, and a short output snippet. Persists the
full log to `~/.pi/agent/shell-monitor.jsonl` (across sessions) and keeps the last
200 in memory. While a command is running, a status widget shows it above the editor.

| Command | Action |
|---------|--------|
| `/shell [N]` | Last N commands this session (default 15) |
| `/shell all [N]` | Last N commands from the persisted log (all sessions, default 20) |
| `/shell clear` | Clear in-memory session history |
| `/shell running` | Show currently-running commands |
| `/shell help` | Show help |
| `/shells` | Alias for `/shell` |

The `shell_monitor` tool lets the agent query recent commands (with `count` and
`source` parameters) before re-running them.

## 4. Token usage (`/usage`)

Records every assistant turn's token usage to `~/.pi/agent/usage.jsonl` and
aggregates by day, week, month, all-time, and per-model. The current session's
totals are computed live from the session entries.

| Command | Action |
|---------|--------|
| `/usage` | Today, this week, this month, all-time, and session totals |
| `/usage today` | Only today's totals |
| `/usage day` | Per-day breakdown (last 14 days) |
| `/usage week` | Per-week breakdown (last 8 weeks) |
| `/usage month` | Per-month breakdown (last 12 months) |
| `/usage all` | All-time totals |
| `/usage session` | Current session totals only |
| `/usage models` | Per-model all-time breakdown |
| `/usage help` | Show help |

The `usage` tool lets the agent report token usage (with a `scope` parameter:
`today`, `day`, `week`, `month`, `all`, `session`, `models`).

Output example:

```
Token usage
Today (Jul 7, 2026):    ↑22 ↓41 R1.3k W0  tokens 1.4k  $0.00  (2 turns)
This week:              ↑22 ↓41 R1.3k W0  tokens 1.4k  $0.00  (2 turns)
This month:             ↑22 ↓41 R1.3k W0  tokens 1.4k  $0.00  (2 turns)
All time:               ↑22 ↓41 R1.3k W0  tokens 1.4k  $0.00  (2 turns)
Session:                ↑22 ↓41 R1.3k W0  tokens 1.4k  $0.00  (2 turns)
```

`↑` = input tokens, `↓` = output tokens, `R` = cache read, `W` = cache write.

## Files & persistence

- `~/.pi/agent/usage.jsonl` — one JSON line per assistant turn
- `~/.pi/agent/shell-monitor.jsonl` — one JSON line per shell command
- Auto/loop state is stored in the session (via `appendEntry`) and restored paused on resume

## Disabling

Run `/reload` after removing a file, or disable specific extensions via `pi config`.
To load only specific extensions for a run: `pi --no-extensions -e <file> ...`.
