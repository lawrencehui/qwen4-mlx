#!/bin/sh
# qwen4-mlx installer: curl -fsSL https://raw.githubusercontent.com/lawrencehui/qwen4-mlx/main/install.sh | sh
#
# Installs uv (Astral's Python tool manager) if it is missing, then the qwen4-mlx command in its own environment
# with Python 3.12. Nothing is installed system-wide and no sudo is needed. Run it again to upgrade.
#
# Environment:
#   QWEN4_MLX_SOURCE   where to install from (default: git+https://github.com/lawrencehui/qwen4-mlx)
#                      e.g. git+ssh://git@github.com/lawrencehui/qwen4-mlx for a private checkout
#   QWEN4_MLX_REF      a branch, tag or commit (default: the default branch)
set -eu

SOURCE="${QWEN4_MLX_SOURCE:-git+https://github.com/lawrencehui/qwen4-mlx}"
REF="${QWEN4_MLX_REF:-}"
PYTHON_VERSION="3.12"

say() { printf '%s\n' "qwen4-mlx: $*"; }
die() { printf '%s\n' "qwen4-mlx: error: $*" >&2; exit 1; }

# The kernels are Metal; mlx runs on Apple silicon only.
[ "$(uname -s)" = "Darwin" ] || die "macOS only (this is $(uname -s))."
[ "$(uname -m)" = "arm64" ] || die "Apple silicon only (this Mac is $(uname -m))."

mem_gb=$(( $(sysctl -n hw.memsize) / 1073741824 ))
if [ "$mem_gb" -lt 48 ]; then
  say "warning: this Mac has ${mem_gb} GB of memory. The model needs about 30 GB for its weights and"
  say "         36 to 40 GB at long prompts; 48 GB is the minimum and 64 GB is recommended."
fi

if command -v uv >/dev/null 2>&1; then
  UV=$(command -v uv)
else
  say "installing uv (https://docs.astral.sh/uv/) ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  for d in "${UV_INSTALL_DIR:-}" "$HOME/.local/bin" "${CARGO_HOME:-$HOME/.cargo}/bin"; do
    if [ -n "$d" ] && [ -x "$d/uv" ]; then UV="$d/uv"; break; fi
  done
  [ -n "${UV:-}" ] || die "uv was installed but not found; open a new terminal and run this script again."
fi

spec="$SOURCE"
[ -n "$REF" ] && spec="$SOURCE@$REF"
say "installing qwen4-mlx from $spec (Python $PYTHON_VERSION) ..."
"$UV" tool install --force --reinstall-package qwen4-mlx --python "$PYTHON_VERSION" "qwen4-mlx @ $spec"

bin_dir=$("$UV" tool dir --bin)
if ! command -v qwen4-mlx >/dev/null 2>&1; then
  "$UV" tool update-shell >/dev/null 2>&1 || true
  say "added $bin_dir to your PATH; open a new terminal (or run: export PATH=\"$bin_dir:\$PATH\")."
fi

"$bin_dir/qwen4-mlx" --version >/dev/null || die "installed, but qwen4-mlx does not run; see the output above."
say "done. Next:"
say "  qwen4-mlx info        check this Mac (the model, about 28 GB, downloads on first use)"
say "  qwen4-mlx generate \"Write a haiku about Metal kernels.\""
say "  qwen4-mlx serve       OpenAI-compatible server on http://127.0.0.1:8080/v1"
say "  qwen4-mlx bench       measure this Mac"
