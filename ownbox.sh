#!/usr/bin/env bash
# Full lifecycle for ownbox: setup | update | remove. Run from the checkout.
# The checkout gets only a stdlib front-end venv. The whisper worker venv (faster-whisper plus
# CUDA 12 cuBLAS/cuDNN wheels, ~2.5 GB) and model weights (~2.5 GB) live under NEWS_CLIPS_HOME,
# off the nearly full root disk: /mnt/offload/news-clips when /mnt/offload is mounted, else
# ~/.local/share/news-clips. Idempotent and rollback-safe: setup/update never delete weights
# or clips; only remove asks.
set -euo pipefail
cd "$(dirname "$0")"

CONF_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/news-clips"
if [ -n "${NEWS_CLIPS_HOME:-}" ]; then H="$NEWS_CLIPS_HOME"
elif [ -s "$CONF_DIR/home" ]; then H="$(cat "$CONF_DIR/home")"
elif mountpoint -q /mnt/offload; then H=/mnt/offload/news-clips
else H="$HOME/.local/share/news-clips"; fi

export UV_CACHE_DIR="$H/uv-cache" HF_HOME="$H/hf" XDG_CACHE_HOME="$H/cache" TMPDIR="$H/tmp"
export UV_HTTP_TIMEOUT=600

say() { echo "news-clips: $*" >&2; }

home_dirs() {
  mkdir -p "$H"/{venvs,hf,cache,tmp,uv-cache} "$CONF_DIR"
  echo "$H" > "$CONF_DIR/home"
  local free; free=$(df -BG --output=avail "$H" | tail -1 | tr -dc 0-9)
  [ "$free" -ge 6 ] || say "WARNING: only ${free} GB free at $H; worker venv and weights need ~5 GB"
}

front() {
  [ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv
  uv pip install -q --python .venv/bin/python -e .
}

worker() {
  local V="$H/venvs/whisper"
  [ -x "$V/bin/python" ] || uv venv -q --python 3.12 "$V"
  # av<16: faster-whisper 1.2.1 passes metadata_errors= to av.open, which av 16 removed.
  # The nvidia wheels supply the cuBLAS 12 / cuDNN 9 that ctranslate2 4.x dlopens; no torch.
  uv pip install -q --python "$V/bin/python" faster-whisper==1.2.1 "av<16" \
    "nvidia-cublas-cu12==12.*" "nvidia-cudnn-cu12==9.*"
}

weights() {
  # download_model is a no-op for files already present, so update keeps the weights.
  "$H/venvs/whisper/bin/python" -I -c '
from faster_whisper.utils import download_model
for m in ("large-v3-turbo", "small", "small.en"):
    download_model(m)
' >/dev/null
}

tools() {
  if ! command -v yt-dlp >/dev/null && [ ! -x "$HOME/.local/bin/yt-dlp" ]; then
    say "yt-dlp missing; installing it as a uv tool"
    uv tool install -q yt-dlp
  fi
  command -v ffmpeg >/dev/null || say "WARNING: ffmpeg not found (system package; install it with your package manager)"
  command -v claude >/dev/null || say "note: claude CLI not found; the speaker judge falls back to text heuristics"
}

case "${1:-}" in
  setup|update)
    home_dirs; front; worker; weights; tools
    .venv/bin/news-clips doctor >/dev/null || say "doctor reports problems; run 'news-clips doctor'"
    ;;
  remove)
    rm -rf .venv
    if [ -t 0 ]; then
      read -r -p "Delete the whisper worker venv and model weights in $H (~5 GB)? [y/N] " ans
      if [ "$ans" = y ]; then
        rm -rf "$H"/{venvs,hf,cache,tmp,uv-cache}
        rmdir "$H" 2>/dev/null || true
        rm -f "$CONF_DIR/home"; say "deleted"
      fi
    else
      say "kept worker venv and weights in $H (non-interactive; rerun 'ownbox remove' in a terminal or delete by hand)"
    fi
    say "kept $CONF_DIR/channels.toml if you made one"
    ;;
  *) echo "usage: $0 setup|update|remove" >&2; exit 2 ;;
esac
