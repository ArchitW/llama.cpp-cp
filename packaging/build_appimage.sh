#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${LLAMA_CP_BUILD_IMAGE:-python:3.12-slim-bookworm}"
ARCH="x86_64"
DO_INSTALL=1
LOCAL=0

while [ $# -gt 0 ]; do
  case "$1" in
    --local) LOCAL=1 ;;
    --no-install) DO_INSTALL=0 ;;
    --install) DO_INSTALL=1 ;;
    --arch) ARCH="$2"; shift ;;
    -h|--help)
      echo "usage: $0 [--local] [--no-install] [--arch x86_64]"
      exit 0
      ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

VERSION="$(python3 - "$ROOT/pyproject.toml" <<'PY'
import sys, tomllib
with open(sys.argv[1], "rb") as handle:
    print(tomllib.load(handle)["project"]["version"])
PY
)"

OUTPUT="$ROOT/dist/llama-control-panel-${VERSION}-${ARCH}.AppImage"

if [ "$LOCAL" = "1" ]; then
  NO_APT=1 APP_VERSION="$VERSION" ARCH="$ARCH" \
    HOST_UID="$(id -u)" HOST_GID="$(id -g)" \
    bash "$ROOT/packaging/build_in_container.sh"
else
  docker run --rm \
    -e APP_VERSION="$VERSION" \
    -e ARCH="$ARCH" \
    -e HOST_UID="$(id -u)" \
    -e HOST_GID="$(id -g)" \
    -v "$ROOT":/src \
    -w /src \
    "$IMAGE" \
    bash packaging/build_in_container.sh
fi

if [ "$DO_INSTALL" = "1" ]; then
  DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
  BIN_HOME="${XDG_BIN_HOME:-$HOME/.local/bin}"
  mkdir -p "$DATA_HOME/applications" "$DATA_HOME/icons/hicolor/512x512/apps" \
    "$BIN_HOME"
  sed "s|^Exec=.*|Exec=${OUTPUT}|" \
    "$ROOT/packaging/llama-control-panel.desktop" \
    > "$DATA_HOME/applications/llama-control-panel.desktop"
  cp "$ROOT/packaging/llama-control-panel.png" \
    "$DATA_HOME/icons/hicolor/512x512/apps/llama-control-panel.png"
  ln -sfn "$OUTPUT" "$BIN_HOME/llama-control-panel"
  command -v update-desktop-database >/dev/null 2>&1 && \
    update-desktop-database "$DATA_HOME/applications" >/dev/null 2>&1 || true
  echo "installed desktop entry and icon under $DATA_HOME"
fi

echo "$OUTPUT"