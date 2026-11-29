#!/usr/bin/env bash
set -euo pipefail

APP_VERSION="${APP_VERSION:?APP_VERSION is required}"
HOST_UID="${HOST_UID:-$(id -u)}"
HOST_GID="${HOST_GID:-$(id -g)}"
ARCH="${ARCH:-x86_64}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="$ROOT/.build"
DIST_DIR="$ROOT/dist"
APPIMAGETOOL="$BUILD_DIR/appimagetool"
APPDIR="$BUILD_DIR/AppDir"
VENV="/tmp/llama-cp-build-venv"
OUTPUT="$DIST_DIR/llama-control-panel-${APP_VERSION}-${ARCH}.AppImage"

if [ "${NO_APT:-0}" != "1" ]; then
  apt-get update
  apt-get install -y --no-install-recommends \
    binutils file \
    libglib2.0-0 libxkbcommon0 libxkbcommon-x11-0 libfreetype6 \
    libfontconfig1 libdbus-1-3 libegl1 libgl1 libx11-6 libxext6 \
    libxrender1 libxi6 libxcb1 libxcb-cursor0 libxcb-xinerama0 \
    libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 \
    libxcb-render-util0 libxcb-shape0 libxcb-sync1 libxcb-xfixes0 \
    libxcb-xkb1
fi

mkdir -p "$BUILD_DIR" "$DIST_DIR"
rm -rf "$VENV" "$APPDIR"
python3 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install -e "$ROOT" pyinstaller

cd "$ROOT"
"$VENV/bin/pyinstaller" --noconfirm --clean \
  --distpath "$DIST_DIR" --workpath "$BUILD_DIR" \
  packaging/llama-control-panel.spec

if [ ! -x "$APPIMAGETOOL" ]; then
  python3 - "$APPIMAGETOOL" <<'PY'
import sys, urllib.request

url = "https://github.com/AppImage/AppImageKit/releases/download/continuous/appimagetool-x86_64.AppImage"
urllib.request.urlretrieve(url, sys.argv[1])
PY
  chmod +x "$APPIMAGETOOL"
fi

mkdir -p \
  "$APPDIR/usr/bin" \
  "$APPDIR/usr/share/applications" \
  "$APPDIR/usr/share/icons/hicolor/512x512/apps"
cp -a "$DIST_DIR/llama-control-panel/." "$APPDIR/usr/bin/"
cp packaging/AppRun "$APPDIR/AppRun"
cp packaging/llama-control-panel.desktop "$APPDIR/llama-control-panel.desktop"
cp packaging/llama-control-panel.desktop "$APPDIR/usr/share/applications/llama-control-panel.desktop"
chmod +x "$APPDIR/AppRun" "$APPDIR/usr/bin/llama-control-panel"

cp packaging/llama-control-panel.png \
  "$APPDIR/usr/share/icons/hicolor/512x512/apps/llama-control-panel.png"
cp packaging/llama-control-panel.png "$APPDIR/llama-control-panel.png"

ARCH="$ARCH" "$APPIMAGETOOL" --appimage-extract-and-run "$APPDIR" "$OUTPUT"
chmod +x "$OUTPUT"

if [ -n "${HOST_UID:-}" ] && [ -n "${HOST_GID:-}" ]; then
  chown -R "$HOST_UID:$HOST_GID" "$DIST_DIR" "$BUILD_DIR" 2>/dev/null || true
fi

echo "$OUTPUT"