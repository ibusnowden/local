#!/usr/bin/env bash
# Run `dsh web` inside a private network namespace on the shared login node.
#
#   ./serve.sh                 serve until Ctrl-C (for the SSH tunnel)
#   ./serve.sh <command...>    bring the stack up, then run <command> inside the
#                              namespace (used by the headless UI tests)
#
# Why the namespace: the harness web carrier has NO authentication layer — its
# /api fence is a Host-header reachability policy — and this box has other users
# logged in. `dsh web` on 127.0.0.1:3080 would be an unauthenticated agent with
# bash and filesystem tools, reachable by any local account. Inside `unshare -rn`
# the port exists only for our processes.
#
# Two UNIX sockets cross the boundary (UNIX sockets are filesystem objects, so
# 0600 is real access control, unlike a loopback port):
#
#   router.sock  outside -> the LiteLLM router on 127.0.0.1:4000, re-published
#                inside at the same address so settings.yaml needs no special case
#   dsh.sock     inside  -> the web UI, for `ssh -L 3080:<path>/dsh.sock`
set -euo pipefail

HARNESS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HARNESS_ROOT/env.sh"

ROUTER_SOCK="$HARNESS_ROOT/router.sock"
UI_SOCK="$HARNESS_ROOT/dsh.sock"
WEB_PORT="${WEB_PORT:-3080}"
ROUTER_PORT="${ROUTER_PORT:-4000}"

rm -f "$ROUTER_SOCK" "$UI_SOCK"

# Outside the namespace: publish the router as a UNIX socket. Bridge output goes
# to a log rather than our stdout: a background process holding the caller's
# stdout keeps a pipeline open long after the foreground command has finished.
node "$HARNESS_ROOT/bridge.mjs" unix-listen "$ROUTER_SOCK" 127.0.0.1 "$ROUTER_PORT" \
  >> "$HARNESS_ROOT/bridge.log" 2>&1 &
ROUTER_BRIDGE=$!
NAMESPACE=
trap 'kill $ROUTER_BRIDGE $NAMESPACE 2>/dev/null; rm -f "$ROUTER_SOCK" "$UI_SOCK"' EXIT INT TERM

# Wait for the socket to appear before the namespace tries to reach it.
for _ in $(seq 1 50); do [ -S "$ROUTER_SOCK" ] && break; sleep 0.1; done

INNER_CMD=("$@")
[ ${#INNER_CMD[@]} -eq 0 ] && INNER_CMD=(sleep infinity)

export HARNESS_ROOT ROUTER_SOCK UI_SOCK WEB_PORT ROUTER_PORT
export INNER_CMD_STR="${INNER_CMD[*]}"

# Backgrounded, not exec'd: `exec` would discard the EXIT trap above, and a
# one-shot run would leave the outer router bridge behind on every invocation.
# `unshare -rn` execs its command, so $NAMESPACE is the inner shell itself and
# killing it runs that shell's own trap over the stack inside.
unshare -rn bash -c '
set -euo pipefail
ip link set lo up

# Everything started in here dies with this shell. Without the trap a one-shot
# run (serve.sh <command>) orphans its dsh web and both bridges, which keep the
# namespace alive and pile up across runs.
CHILDREN=()
trap "kill \${CHILDREN[*]} 2>/dev/null || true" EXIT

# Re-publish the router at its usual address inside the namespace.
node "$HARNESS_ROOT/bridge.mjs" tcp-listen 127.0.0.1 "$ROUTER_PORT" "$ROUTER_SOCK" &
CHILDREN+=($!)

cd "$HARNESS_ROOT/deepseek-harness"
node --import tsx/esm apps/cli/src/bin.ts web --host 127.0.0.1 --port "$WEB_PORT" \
  > "$HARNESS_ROOT/web.log" 2>&1 &
WEB_PID=$!
CHILDREN+=($WEB_PID)

for _ in $(seq 1 120); do
  curl -sf -m 2 -o /dev/null "http://127.0.0.1:$WEB_PORT/" && break
  kill -0 $WEB_PID 2>/dev/null || { echo "dsh web died; see web.log"; tail -30 "$HARNESS_ROOT/web.log"; exit 1; }
  sleep 1
done
echo "[serve] dsh web up on 127.0.0.1:$WEB_PORT (inside netns)"

# Publish the UI for the SSH tunnel.
node "$HARNESS_ROOT/bridge.mjs" unix-listen "$UI_SOCK" 127.0.0.1 "$WEB_PORT" &
CHILDREN+=($!)

eval "$INNER_CMD_STR"
' &
NAMESPACE=$!
wait "$NAMESPACE"
