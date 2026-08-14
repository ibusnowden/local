# DeepSeek Harness (`dsh`) on our own inference

A spike: the whole DeepSeek Harness web UI running locally, driven by
**DeepSeek-V4-Flash on itiger02** through the LiteLLM router. No DeepSeek cloud
account, no API key, no outbound calls.

Everything lives under this directory — userspace Node, the pnpm store, the
harness checkout, and `DSH_HOME`.

```
harness/
  env.sh              PATH + cache/`DSH_HOME` redirects; source this first
  serve.sh            runs `dsh web` inside a private network namespace
  bridge.mjs          UNIX-socket <-> TCP relay used by serve.sh
  node/               node v24.19.0 (the host's v20.18.2 fails dsh's engines)
  deepseek-harness/   the checkout (built)
  dsh-home/           settings.yaml, .credentials.yaml, session storage,
                      profiles/web/cordis.patch.yml (our plugin patch layer)
  workspace/          scratch workspace the UI sessions run in
  shots/              screenshots from the headless UI runs
  ui-test.mjs         headless drive: add the custom provider + fetch models
  chat-test.mjs       headless drive: one agent turn
  chat-probe.mjs      headless drive: reasoning + sandbox probes
  verify-fixes.mjs    headless drive: the two local fixes below, end to end
```

## Run it

```sh
cd /project/inniang/inference/harness
./serve.sh                       # stays in the foreground
```

Then from your laptop:

```sh
ssh -L 3080:/project/inniang/inference/harness/dsh.sock inniang@<host>
# browse http://localhost:3080
```

## Why the network namespace

`dsh web` has **no authentication layer** — upstream is explicit that its `/api`
fence is a Host-header reachability policy, and that `--host 0.0.0.0` stays
unsupported until authentication exists. This login node is shared (`who` showed
two other accounts), and the harness ships bash and filesystem tools, so a plain
`127.0.0.1:3080` bind would be an unauthenticated agent that any local account
could drive as us.

`serve.sh` therefore runs the whole stack under `unshare -rn`, where the port is
visible only to our own processes, and crosses the boundary with two UNIX
sockets — filesystem objects, so `chmod 600` is real access control:

```
outside netns                     inside netns (private)
  LiteLLM :4000  <--- router.sock <--- :4000 (re-published)
  ssh -L ... ---> dsh.sock -------->  :3080  dsh web
```

## Provider configuration

Written by the UI (Settings → Models → Add a custom provider), then hand-tuned
in `dsh-home/settings.yaml`:

```yaml
llm-pi-ai:
  providers:
    itiger:
      displayName: itiger (llama.cpp via LiteLLM)
      apiKeyEnv: ITIGER_API_KEY          # = "local", the router's master_key
      api: openai-completions
      baseURL: http://127.0.0.1:4000/v1
      models:
        - id: deepseek-v4-flash
          name: V4-Flash on itiger
          contextWindow: 491520
          maxTokens: 32768
        - id: glm-5.2
          name: GLM-5.2 on itiger
          contextWindow: 491520
          maxTokens: 32768
          input: [text, image]        # served natively via the mmproj projector
```

Notes:

- **Capacities must be stated by hand.** The page's *Fetch available models*
  really does `GET /models` against the router, but that listing discloses ids
  only, so the context window would otherwise fall back to the adapter default
  of 262144.
- **The `deepseek-official` adapter is disabled here** (see *Local fixes*); the
  picker holds exactly the routes above. Keep the display names distinct from
  the model ids anyway — they say which machine answers.
- **No `compat.thinkingFormat` is needed.** pi-ai's openai-completions parser
  reads llama.cpp's `reasoning_content` as-is; the Think row renders. That
  setting governs how a thinking *level* is dispatched on the request, which a
  hand-declared model without `reasoningEfforts` never sends.
- **The router only lists models whose SLURM job is RUNNING.** That is the whole
  reason only ds4 was reachable at first — `regen-config.sh`'s allowlist already
  held `glm-5.2`, it just had no live job. Bringing a model back is
  `sbatch serve-llamacpp.sh <alias>`, then `./router/regen-config.sh`, then
  **restart LiteLLM** (it reads config only at startup), then
  `./wire-pi-models.sh`. The netns bridge needs no restart — it dials the router
  per connection. Same stale-client failure modes as pi and sun.

## Local fixes

Two papercuts, fixed 2026-08-14. `./serve.sh node ../verify-fixes.mjs` re-checks
both against the real UI (it drives a live turn, so it needs the model up).

**1. The colliding model entry — config, not code.**
`dsh-home/profiles/web/cordis.patch.yml` disables the `llm-deepseek` plugin. It
can only reach api.deepseek.com, which we have no key for, and it registered the
`deepseek-official` route whose two catalog models are displayed
`DeepSeek-V4-Flash` / `DeepSeek-V4-Pro` — the first colliding by name with our
own ds4 route, which is how startup auto-selection landed on an unreachable twin
and died `MISSING_CREDENTIAL`. Disabling the plugin drops the route, both
catalog entries, and the "add a DeepSeek API key" onboarding dialog. Deleting
those two lines brings the official adapter back.

**2. Dollar amounts garbling — a patch on the checkout.**
`packages/client/ui-primitives/src/markdown/dollarAmounts.ts` (new) wraps
`micromark-extension-math` so a `$` directly followed by a digit cannot open a
single-dollar text-math span, and `markdown/parse.ts` uses it in place of bare
`math()`. Without it, two amounts in one paragraph open and close a span over
the prose between them: `revenue was $9.4 billion, up from $7.1 billion` renders
`9.4 billion, up from` as math. Ranges (`$100-$200`) garbled the same way.
Lettered inline math (`$E = mc^2$`), `$$…$$`, and `\(…\)` are untouched; only
inline math that *starts* on a digit loses its single-dollar form. Covered by a
case in `packages/client/ui-primitives/tests/markdown.client.spec.tsx`. This one
is a local modification of the upstream checkout — `git diff` in
`deepseek-harness/` is the source of truth, and it must be re-applied (and
`pnpm run build` re-run, because the browser bundle is prebuilt) after a pull.

While verifying, `serve.sh` also stopped leaking its outer router bridge: it
`exec`'d into `unshare`, which discarded the EXIT trap, so every one-shot
`serve.sh <cmd>` run left one bridge process behind. The namespace now runs as a
background child under that trap.

## Verified 2026-08-13

- Build: `pnpm install` 30s, `pnpm run build` ~2min, no errors, npm registry only.
- UI *Fetch available models* against `:4000` returned `deepseek-v4-flash`.
- One turn with a bash tool call: correct answer, **74 tok/s**, TTFT 13s cold /
  0.5s warm, cache hit 98% on the second turn.
- Reasoning renders in the Think disclosure row.
- **Sandbox enforces.** This kernel has no Landlock (`CONFIG_SECURITY_LANDLOCK`
  unset), so `dsh-sandbox-local` fell through to **bwrap 0.4.1**, which passed
  its functional probe. A `touch` outside the workspace under `workspace-write`
  came back `Read-only file system` + `[sandbox: file access denied under
  workspace-write mode]`, and no file was created.
