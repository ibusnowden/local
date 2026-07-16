# Grok CLI wired to self-hosted models

The open-source Grok CLI (`superagent-ai/grok-cli`, npm package **`grok-dev`**,
binary `grok`) pointed at our locally served models — the same GLM-5.2
(llama.cpp) and Qwen3.6-35B-A3B (vLLM) endpoints that pi and Kilo use.

## Why this looks different from the pi/Kilo wiring

pi and Kilo keep a **provider registry** — many providers, each with its own
`baseUrl` — so one config reaches every backend and you switch with `/model`.

`grok-dev` is **single-endpoint**. The API base URL is read only from
`--base-url` / `GROK_BASE_URL` (default `https://api.x.ai/v1`), the model from
`--model` / `GROK_MODEL` / `.grok/settings.json`, the key from `--api-key` /
`GROK_API_KEY`. There is no per-provider base-URL map. So instead of one
registry we generate **one launcher wrapper per backend**, each exporting
`GROK_BASE_URL` + `GROK_MODEL` before `exec`'ing `grok`. Unknown model IDs pass
through grok's `normalizeModelId` unchanged, so `glm-5.2` / `qwen3.6-35b-a3b`
work as-is against the OpenAI-compatible servers.

## Install + wire

```bash
# 1. Install the CLI (bun global, falls back to npm)
/project/inniang/inference/grok/install-grok-cli.sh

# 2. Generate a launcher for every live endpoint (scans both serving trees)
/project/inniang/inference/wire-grok-models.sh --set-default qwen3.6-35b-a3b
```

This writes into `~/.local/bin` (on PATH):

| launcher                 | backend                          |
| ------------------------ | -------------------------------- |
| `grok-glm-5.2`           | GLM-5.2 @ `itiger06:8006` (llama.cpp) |
| `grok-qwen3.6-35b-a3b`   | Qwen3.6-35B-A3B @ `itiger02:8008` (vLLM) |
| `grok-local`             | symlink to the `--set-default` backend |

## Use

```bash
grok-glm-5.2                      # interactive TUI on GLM-5.2
grok-qwen3.6-35b-a3b --prompt "…" # headless / one-shot on Qwen
grok-local                        # the default backend
```

Options still work through the wrapper (`grok-glm-5.2 -d /path/to/repo`,
`--prompt`, etc.) because the wrapper just `exec grok "$@"` with the endpoint
env already set. Set a real key with `GROK_API_KEY=… grok-glm-5.2` to override
the `local` placeholder.

## Bare `grok` + in-TUI model switching (`/mode`)

The per-model launchers above pin one backend each. To instead run a bare
`grok` and switch between GLM-5.2 and Qwen3.6 from inside the TUI with `/model`
(alias `/mode`):

```bash
# starts/uses the LiteLLM router on :4000 and wires bare grok to it
cd /project/inniang/inference/router && ./regen-config.sh && ./router.sh &   # if not already up
/project/inniang/inference/grok/enable-local-mode.sh --default glm-5.2
source ~/.bashrc
grok            # then: /model  ->  pick GLM-5.2 or Qwen3.6
```

Why this is needed: grok-dev is **single-endpoint** — a grok process has one
fixed base URL and the picker only lists grok's built-in catalog. So local mode:

1. routes both models under one base URL via the LiteLLM router (`router/`), the
   only way to switch models inside a single grok session;
2. patches grok's `MODELS` catalog (`dist/grok/models.js`) to our two models so
   the picker lists them — **re-run `enable-local-mode.sh` after every grok
   upgrade**, since a reinstall overwrites that file (idempotent; skips if
   already patched);
3. exports `GROK_BASE_URL`/`GROK_API_KEY` via a marked `~/.bashrc` block so bare
   `grok` uses the router.

**No overlap with pi/Kilo:** they wire providers straight to the compute-node
endpoints (`:8006`/`:8008`) and never touch the router; local mode only sets
`GROK_*` env and grok's own `~/.grok` + `node_modules`. The `:4000` router is
shared, additive infra (Claude Code / fabric already use it) and grok's
`glm-5.2` mapping there is byte-identical, so nothing else is disturbed. All
clients of `glm-5.2` (grok, pi, Kilo, Claude Code) do share the one llama.cpp
server, so a large in-flight prompt on it will queue everyone — that is backend
contention, not a config conflict.

Flags: `--default <id>` (startup model), `--router <url>`, `--no-bashrc` (print
the env line instead of editing `~/.bashrc`).

## Re-wiring

Re-run `wire-grok-models.sh` whenever a server moves node/port or a model comes
or goes. It reads host/port from the live `logs/current-*-{llamacpp,vllm}.env`
files, removes launchers from the previous run (tracked in
`~/.grok/local-launchers`), and rewrites the current set. Use `--all` to wire an
endpoint that is still loading and not yet answering `/models`.

## Flags

- `--set-default ALIAS` — make `grok-local` point at `ALIAS` and record its
  model as grok's `defaultModel` in `~/.grok/user-settings.json`.
- `--bin-dir DIR` (or `GROK_BIN_DIR`) — write launchers somewhere other than
  `~/.local/bin`.
- `--all` — also wire endpoints that fail the `/models` health probe.
