#!/usr/bin/env bash
# Build a self-contained macOS MMVII Studio.app and .dmg with bundled MMVII + RTKLIB.
#
# Works on both Apple Silicon (arm64) and Intel macOS 11+ (x86_64, e.g. Big Sur):
#   1. Stages MMVII (+ resources + recursively relocated non-system .dylibs) and
#      optional RTKLIB (rnx2rtkp + convbin) into mmvii_studio/vendor/.
#   2. Verifies with otool -L that zero external /opt/local, /opt/homebrew, or
#      /usr/local dylib references remain inside the staged vendor bundle.
#   3. Automatically applies packaging/macos/constraints-macos11.txt when running
#      on macOS 11 (or when --macos11 is passed).
#   4. Builds MMVII Studio.app with Briefcase and signs/packages (.dmg) via
#      scripts/sign_and_notarize_macos.sh (Developer ID if configured, else ad-hoc).
#
# Usage:
#   scripts/build_macos_bundle.sh \
#     [--version 0.1.7] \
#     [--mmvii /path/to/MMVII] \
#     [--rtklib /path/to/rnx2rtkp] \
#     [--out dist/homebrew/MMVII-Studio-0.1.7-macos-x86_64.dmg] \
#     [--macos11] \
#     [--keep-vendor]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="$(command -v python3)"
fi

VERSION=""
MMVII_SRC=""
RTKLIB_SRC=""
OUT_DMG=""
USE_MACOS11="auto"
KEEP_VENDOR="false"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --mmvii) MMVII_SRC="$2"; shift 2 ;;
    --rtklib) RTKLIB_SRC="$2"; shift 2 ;;
    --out) OUT_DMG="$2"; shift 2 ;;
    --macos11) USE_MACOS11="true"; shift ;;
    --no-macos11) USE_MACOS11="false"; shift ;;
    --keep-vendor) KEEP_VENDOR="true"; shift ;;
    -h|--help)
      sed -n '2,25p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

cd "$REPO_ROOT"

if [ -z "$VERSION" ]; then
  VERSION="$("$PYTHON_BIN" -c 'import tomllib, pathlib; print(tomllib.loads(pathlib.Path("pyproject.toml").read_text())["project"]["version"])')"
fi
VERSION="${VERSION#v}"

ARCH="$(uname -m)"
if [ "$ARCH" = "arm64" ] || [ "$ARCH" = "aarch64" ]; then
  PLAT="macos-arm64"
else
  PLAT="macos-x86_64"
fi

if [ -z "$OUT_DMG" ]; then
  OUT_DMG="$REPO_ROOT/dist/homebrew/MMVII-Studio-${VERSION}-${PLAT}.dmg"
fi

if [ "$USE_MACOS11" = "auto" ] && command -v sw_vers >/dev/null 2>&1; then
  OS_MAJOR="$(sw_vers -productVersion | awk -F. '{print $1}')"
  if [ "${OS_MAJOR:-14}" -le 11 ]; then
    USE_MACOS11="true"
  else
    USE_MACOS11="false"
  fi
fi

echo "==> Building self-contained MMVII Studio ${VERSION} (${PLAT})"
echo "    Python: $PYTHON_BIN"
echo "    Output: $OUT_DMG"

# ── 1. Stage self-contained MMVII + RTKLIB vendor bundle ────────────────────
BUNDLE_ARGS=(--verify)
if [ -n "$MMVII_SRC" ]; then
  BUNDLE_ARGS=("$MMVII_SRC" "${BUNDLE_ARGS[@]}")
else
  BUNDLE_ARGS=(--auto "${BUNDLE_ARGS[@]}")
fi
if [ -n "$RTKLIB_SRC" ]; then
  BUNDLE_ARGS+=(--rtklib "$RTKLIB_SRC")
else
  BUNDLE_ARGS+=(--auto-rtklib)
fi

"$PYTHON_BIN" "$REPO_ROOT/scripts/bundle_mmvii.py" "${BUNDLE_ARGS[@]}"

cleanup_vendor() {
  if [ "$KEEP_VENDOR" != "true" ]; then
    rm -rf "$REPO_ROOT/mmvii_studio/vendor"
  fi
}
trap cleanup_vendor EXIT

# ── 2. Build MMVII Studio.app with Briefcase ────────────────────────────────
if [ "$USE_MACOS11" = "true" ]; then
  export PIP_CONSTRAINT="$REPO_ROOT/packaging/macos/constraints-macos11.txt"
  export PIP_PREFER_BINARY="1"
  echo "==> Applying macOS 11 wheel constraints: $PIP_CONSTRAINT"
fi

if ! "$PYTHON_BIN" -c "import briefcase" >/dev/null 2>&1; then
  "$PYTHON_BIN" -m pip install --upgrade briefcase
fi

rm -rf "$REPO_ROOT/build/mmvii-studio/macos"
"$PYTHON_BIN" -m briefcase create macOS --no-input
"$PYTHON_BIN" -m briefcase build macOS

APP_PATH="$REPO_ROOT/build/mmvii-studio/macos/app/MMVII Studio.app"
if [ ! -d "$APP_PATH" ]; then
  echo "ERROR: Briefcase did not produce $APP_PATH" >&2
  exit 1
fi

# ── 3. Sign, package (.dmg), and optionally notarize ────────────────────────
mkdir -p "$(dirname "$OUT_DMG")"
"$REPO_ROOT/scripts/sign_and_notarize_macos.sh" "$APP_PATH" "$OUT_DMG"

echo "==> Done: $OUT_DMG"
shasum -a 256 "$OUT_DMG"
