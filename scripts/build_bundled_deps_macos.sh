#!/usr/bin/env bash
# Build (or restore from cache) IGN MMVII + RTKLIB-EX on macOS and stage them into
# mmvii_studio/vendor/ with recursively relocated dylibs for a zero-dependency .app/.dmg.
#
# Intended for GitHub Actions `macos-latest` (arm64) release builds and local macOS builds.
#
# Usage:
#   scripts/build_bundled_deps_macos.sh \
#     [--cache-dir ~/.cache/mmvii-ci] \
#     [--mmvii-repo https://github.com/KevinGriffin-new/MMVII.git] \
#     [--mmvii-ref a58374545d9379d4ce097060fa1cebbc224f606e] \
#     [--rtklib-ver 2.5.1]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"

CACHE_DIR="${HOME}/.cache/mmvii-ci"
MMVII_REPO="https://github.com/KevinGriffin-new/MMVII.git"
MMVII_REF="a58374545d9379d4ce097060fa1cebbc224f606e"
RTKLIB_VER="2.5.1"
RTKLIB_SHA256="ad8e56f64dd2b71e2eb8098c27925a65b027b161eae366cf5afb71402348d2e1"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --mmvii-repo) MMVII_REPO="$2"; shift 2 ;;
    --mmvii-ref) MMVII_REF="$2"; shift 2 ;;
    --rtklib-ver) RTKLIB_VER="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,14p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

ARCH="$(uname -m)"
MMVII_CACHE="$CACHE_DIR/mmvii-${MMVII_REF:0:12}-${ARCH}"
RTKLIB_CACHE="$CACHE_DIR/rtklib-${RTKLIB_VER}-${ARCH}"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/mmvii-deps-build.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

# ── 1. Build or restore IGN MMVII ───────────────────────────────────────────
if [ -x "$MMVII_CACHE/bin/MMVII" ] && [ -d "$MMVII_CACHE/MMVII-RessourceDir" ]; then
  echo "==> Using cached MMVII: $MMVII_CACHE"
else
  echo "==> Building MMVII (${MMVII_REF:0:12}) for ${ARCH}"
  MMVII_SRC="$WORK_DIR/MMVII"
  git clone --depth 1 "$MMVII_REPO" "$MMVII_SRC"
  if [ -n "$MMVII_REF" ]; then
    git -C "$MMVII_SRC" fetch --depth 1 origin "$MMVII_REF" || true
    git -C "$MMVII_SRC" checkout "$MMVII_REF" || true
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

  cmake -S "$MMVII_SRC" -B "$MMVII_SRC/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCMAKE_PREFIX_PATH="${BREW_PREFIX}" \
    -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include" \
    -DOpenMP_CXX_LIB_NAMES="omp" \
    -DOpenMP_omp_LIBRARY="${LIBOMP_PREFIX}/lib/libomp.dylib" \
    -DvMMVII_BUILD=OFF

  CMAKE_BUILD_PARALLEL_LEVEL="$NCPU" cmake --build "$MMVII_SRC/build" --target full

  rm -rf "$MMVII_CACHE"
  mkdir -p "$MMVII_CACHE/bin"
  cp -a "$MMVII_SRC/bin/MMVII" "$MMVII_CACHE/bin/MMVII"
  cp -R "$MMVII_SRC/MMVII-RessourceDir" "$MMVII_CACHE/"
  cp -R "$MMVII_SRC/MMVII-LocalParameters" "$MMVII_CACHE/"
fi

# ── 2. Build or restore RTKLIB-EX (rnx2rtkp + convbin) ──────────────────────
if [ -x "$RTKLIB_CACHE/bin/rnx2rtkp" ]; then
  echo "==> Using cached RTKLIB: $RTKLIB_CACHE"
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

  rm -rf "$RTKLIB_CACHE"
  mkdir -p "$RTKLIB_CACHE/bin"
  install -m 755 "$RTK_SRC/app/consapp/rnx2rtkp/gcc/rnx2rtkp" "$RTKLIB_CACHE/bin/rnx2rtkp"
  install -m 755 "$RTK_SRC/app/consapp/convbin/gcc/convbin" "$RTKLIB_CACHE/bin/convbin"
fi

# ── 3. Stage & relocate into mmvii_studio/vendor/ and verify portability ────
echo "==> Staging portable vendor bundle into mmvii_studio/vendor/"
"$PYTHON_BIN" "$REPO_ROOT/scripts/bundle_mmvii.py" \
  "$MMVII_CACHE" \
  --rtklib "$RTKLIB_CACHE/bin/rnx2rtkp" \
  --verify
