#!/usr/bin/env bash
# Build (or restore from cache) IGN MMVII + RTKLIB-EX on macOS and stage them into
# mmvii_studio/vendor/ with recursively relocated dylibs for a zero-dependency .app/.dmg.
#
# Intended for GitHub Actions `macos-latest` (arm64) release builds and local macOS builds.
# Relocated, portability-verified bundles are cached directly so cache hits need zero
# Homebrew installs and are immune to Homebrew library soversion drift.
#
# Usage:
#   scripts/build_bundled_deps_macos.sh \
#     [--cache-dir ~/.cache/mmvii-ci] \
#     [--mmvii-repo https://github.com/KevinGriffin-new/MMVII.git] \
#     [--mmvii-ref <sha>] \
#     [--rtklib-ver 2.5.1]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"

CACHE_DIR="${HOME}/.cache/mmvii-ci"
MMVII_REPO="https://github.com/KevinGriffin-new/MMVII.git"
MMVII_REF="$(tr -d '[:space:]' < "$REPO_ROOT/packaging/mmvii-ref.txt")"
RTKLIB_VER="2.5.1"
RTKLIB_SHA256="ad8e56f64dd2b71e2eb8098c27925a65b027b161eae366cf5afb71402348d2e1"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --mmvii-repo) MMVII_REPO="$2"; shift 2 ;;
    --mmvii-ref) MMVII_REF="$2"; shift 2 ;;
    --rtklib-ver) RTKLIB_VER="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [ -z "$MMVII_REF" ]; then
  echo "MMVII_REF is empty (check packaging/mmvii-ref.txt or --mmvii-ref)" >&2
  exit 2
fi

ARCH="$(uname -m)"
MMVII_CACHE="$CACHE_DIR/mmvii-${MMVII_REF:0:12}-${ARCH}-relocated"
RTKLIB_CACHE="$CACHE_DIR/rtklib-${RTKLIB_VER}-${ARCH}-relocated"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/mmvii-deps-build.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

# ── 1. Build or restore relocated IGN MMVII ─────────────────────────────────
if [ -x "$MMVII_CACHE/bin/MMVII" ] && [ -d "$MMVII_CACHE/MMVII-RessourceDir" ] && [ -d "$MMVII_CACHE/lib" ]; then
  echo "==> Using cached relocated MMVII: $MMVII_CACHE"
else
  echo "==> Building MMVII (${MMVII_REF:0:12}) for ${ARCH}"
  MMVII_SRC="$WORK_DIR/MMVII"
  git init -q "$MMVII_SRC"
  git -C "$MMVII_SRC" remote add origin "$MMVII_REPO"
  git -C "$MMVII_SRC" fetch --depth 1 --filter=blob:none origin "$MMVII_REF"
  git -C "$MMVII_SRC" checkout --detach FETCH_HEAD
  ACTUAL_REF="$(git -C "$MMVII_SRC" rev-parse HEAD)"
  if [[ "$MMVII_REF" =~ ^[0-9a-f]{40}$ ]] && [ "$ACTUAL_REF" != "$MMVII_REF" ]; then
    echo "Expected MMVII ref $MMVII_REF, checked out $ACTUAL_REF" >&2
    exit 1
  fi

  # Apply universal Apple Clang / libc++ compatibility fixes:
  # 1. std::vector<bool> const-iterator proxy in Vect2Str<bool> (libc++)
  # 2. cArray aggregate brace init in Measures.cpp (-Werror,-Wmissing-braces)
  "$PYTHON_BIN" - "$MMVII_SRC" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])

str_h = root / "include" / "MMVII_Stringifier.h"
if str_h.is_file():
    s = str_h.read_text(encoding="utf-8")
    old = "    for (const auto& aVal: aV) {\n        if (aSep != '\\0')\n            aRes += aSep;\n        aRes += ToStr(aVal);"
    new = "    for (const Type& aVal: aV) {\n        if (aSep != '\\0')\n            aRes += aSep;\n        aRes += ToStr(aVal);"
    if old in s:
        str_h.write_text(s.replace(old, new, 1), encoding="utf-8")

meas = root / "src" / "Sensors" / "Measures.cpp"
if meas.is_file():
    s = meas.read_text(encoding="utf-8")
    s = s.replace("mSigma2   {aS2,0,aS2},", "mSigma2   {{aS2,0,aS2}},", 1)
    s = s.replace("mOptSigma2 = {0.,0.,0.,0.,0.,0.};", "mOptSigma2.emplace(); mOptSigma2->fill(0.f);", 1)
    meas.write_text(s, encoding="utf-8")
PY

  BREW_PREFIX="$(brew --prefix)"
  LIBOMP_PREFIX="$(brew --prefix libomp)"
  NCPU="$(sysctl -n hw.ncpu)"

  CMAKE_EXTRA=()
  if command -v ccache >/dev/null 2>&1; then
    CMAKE_EXTRA+=(-DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_C_COMPILER_LAUNCHER=ccache)
  fi

  cmake -S "$MMVII_SRC" -B "$MMVII_SRC/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="${BREW_PREFIX}" \
    -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include" \
    -DOpenMP_CXX_LIB_NAMES="omp" \
    -DOpenMP_omp_LIBRARY="${LIBOMP_PREFIX}/lib/libomp.dylib" \
    -DvMMVII_BUILD=OFF \
    "${CMAKE_EXTRA[@]}"

  CMAKE_BUILD_PARALLEL_LEVEL="$NCPU" cmake --build "$MMVII_SRC/build" --target full

  RAW_MMVII="$WORK_DIR/raw-mmvii"
  mkdir -p "$RAW_MMVII/bin"
  cp -a "$MMVII_SRC/bin/MMVII" "$RAW_MMVII/bin/MMVII"
  cp -R "$MMVII_SRC/MMVII-RessourceDir" "$RAW_MMVII/"
  cp -R "$MMVII_SRC/MMVII-LocalParameters" "$RAW_MMVII/"

  rm -rf "$MMVII_CACHE"
  "$PYTHON_BIN" "$REPO_ROOT/scripts/bundle_mmvii.py" \
    "$RAW_MMVII" \
    --dest "$MMVII_CACHE" \
    --verify
fi

# ── 2. Build or restore relocated RTKLIB-EX (rnx2rtkp + convbin) ────────────
if [ -x "$RTKLIB_CACHE/bin/rnx2rtkp" ]; then
  echo "==> Using cached relocated RTKLIB: $RTKLIB_CACHE"
else
  echo "==> Building RTKLIB-EX v${RTKLIB_VER} for ${ARCH}"
  TARBALL="$WORK_DIR/rtklib-${RTKLIB_VER}.tar.gz"
  curl -fsSL "https://github.com/rtklibexplorer/RTKLIB/archive/refs/tags/v${RTKLIB_VER}.tar.gz" -o "$TARBALL"
  if [ "$RTKLIB_VER" = "2.5.1" ]; then
    echo "${RTKLIB_SHA256}  ${TARBALL}" | shasum -a 256 -c -
  fi
  tar -xzf "$TARBALL" -C "$WORK_DIR"
  RTK_SRC="$WORK_DIR/RTKLIB-${RTKLIB_VER}"
  BASE_OPTS="-DTRACE -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -D_DARWIN_C_SOURCE"
  make -C "$RTK_SRC/app/consapp/rnx2rtkp/gcc" CC=clang OPTS="$BASE_OPTS" LDLIBS="-lm"
  make -C "$RTK_SRC/app/consapp/convbin/gcc" CC=clang OPTIONS="$BASE_OPTS" LDLIBS="-lm"

  RAW_RTK="$WORK_DIR/raw-rtklib"
  mkdir -p "$RAW_RTK/bin"
  install -m 755 "$RTK_SRC/app/consapp/rnx2rtkp/gcc/rnx2rtkp" "$RAW_RTK/bin/rnx2rtkp"
  install -m 755 "$RTK_SRC/app/consapp/convbin/gcc/convbin" "$RAW_RTK/bin/convbin"

  rm -rf "$RTKLIB_CACHE"
  "$PYTHON_BIN" "$REPO_ROOT/scripts/bundle_mmvii.py" \
    --rtklib "$RAW_RTK/bin/rnx2rtkp" \
    --rtklib-dest "$RTKLIB_CACHE" \
    --verify
fi

# ── 3. Stage pre-relocated bundle into mmvii_studio/vendor/ and verify ──────
echo "==> Staging portable vendor bundle into mmvii_studio/vendor/"
"$PYTHON_BIN" "$REPO_ROOT/scripts/bundle_mmvii.py" \
  "$MMVII_CACHE" \
  --rtklib "$RTKLIB_CACHE/bin/rnx2rtkp" \
  --no-relocate \
  --verify
