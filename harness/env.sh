#!/usr/bin/env bash
# Environment for the DeepSeek Harness (dsh) spike.
# Everything — node, pnpm store, harness home — lives under this directory.
#
#   source /project/inniang/inference/harness/env.sh
#
# The host node is v20.18.2, which fails dsh's engines (^22.19.0 || >=24), so a
# userspace Node 24 is unpacked here and put first on PATH.

HARNESS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HARNESS_ROOT

export PATH="$HARNESS_ROOT/node/bin:$PATH"

# Keep pnpm's content-addressable store and every cache off $HOME (200G quota,
# shared with HF/pip) and out of the repo.
export PNPM_HOME="$HARNESS_ROOT/pnpm-home"
export XDG_DATA_HOME="$HARNESS_ROOT/xdg-data"
export XDG_CACHE_HOME="$HARNESS_ROOT/xdg-cache"
export npm_config_store_dir="$HARNESS_ROOT/pnpm-store"
export npm_config_cache="$HARNESS_ROOT/npm-cache"
export COREPACK_ENABLE_DOWNLOAD_PROMPT=0

# Playwright derives its browser cache from XDG_CACHE_HOME, which we moved above;
# point it back at the already-downloaded browsers.
export PLAYWRIGHT_BROWSERS_PATH="$HOME/.cache/ms-playwright"

# dsh's own home: profiles, settings.yaml, .credentials.yaml, session logs.
export DSH_HOME="$HARNESS_ROOT/dsh-home"

mkdir -p "$PNPM_HOME" "$XDG_DATA_HOME" "$XDG_CACHE_HOME" "$npm_config_store_dir" \
         "$npm_config_cache" "$DSH_HOME"
