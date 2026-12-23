#!/usr/bin/env bash
# Build (or restore from cache) IGN MMVII on Windows (MSVC + conda-forge PROJ/GDAL) and
# stage it into mmvii_studio/vendor/mmvii/ with co-located DLLs for a self-sufficient MSI.
#
# Mirrors build_bundled_deps_macos.sh: same pinned fork revision, same reduced
# configuration (-DvMMVII_BUILD=OFF, MMV1 compatibility library left off by its
# CMake default) so no Qt and no private libelise token are needed. Differences
# imposed by the platform: no dylib relocation (DLLs next to MMVII.exe resolve
# from its own folder), a Bench run guards the cache, and RTKLIB stays unbuilt
# (optional; the macOS bundle carries it, a Windows follow-up can add it).
#
# Intended for GitHub Actions `windows-latest` release builds. Requires a
# conda-forge environment with proj and gdal (setup-miniconda + conda install)
# and runs under `bash -l` so $CONDA_PREFIX is set.
#
# Usage:
#   scripts/build_bundled_deps_windows.sh \
#     [--cache-dir ~/.cache/mmvii-ci] \
#     [--mmvii-repo https://github.com/KevinGriffin-new/MMVII.git] \
#     [--mmvii-ref a58374545d9379d4ce097060fa1cebbc224f606e]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"

CACHE_DIR="${HOME}/.cache/mmvii-ci"
MMVII_REPO="https://github.com/KevinGriffin-new/MMVII.git"
MMVII_REF="a58374545d9379d4ce097060fa1cebbc224f606e"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --mmvii-repo) MMVII_REPO="$2"; shift 2 ;;
    --mmvii-ref) MMVII_REF="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,17p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

MMVII_CACHE="$CACHE_DIR/mmvii-${MMVII_REF:0:12}-win64"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

CONDA_PREFIX="${CONDA_PREFIX:-}"
if [ -z "$CONDA_PREFIX" ]; then
  echo "build_bundled_deps_windows.sh needs a conda environment (run under: bash -l)" >&2
  exit 2
fi
CONDA_LIB="$(cygpath -m "$CONDA_PREFIX")/Library"

# ── 1. Build or restore IGN MMVII ───────────────────────────────────────────
if [ -f "$MMVII_CACHE/bin/MMVII.exe" ] && [ -d "$MMVII_CACHE/MMVII-RessourceDir" ]; then
  echo "==> Using cached MMVII: $MMVII_CACHE"
else
  echo "==> Building MMVII (${MMVII_REF:0:12}) for win64"
  MMVII_SRC="$WORK_DIR/MMVII"
  git clone --depth 1 "$MMVII_REPO" "$MMVII_SRC"
  if [ -n "$MMVII_REF" ]; then
    git -C "$MMVII_SRC" fetch --depth 1 origin "$MMVII_REF" || true
    git -C "$MMVII_SRC" checkout "$MMVII_REF" || true
  fi

  # Default generator on windows-latest is Visual Studio (multi-config); CMake
  # locates MSVC itself, so no cl on PATH is required.
  cmake -S "$MMVII_SRC" -B "$MMVII_SRC/build" \
    -DCMAKE_PREFIX_PATH="$CONDA_LIB" \
    -DvMMVII_BUILD=OFF

  NCPU="${NUMBER_OF_PROCESSORS:-4}"
  cmake --build "$MMVII_SRC/build" --config Release --target full --parallel "$NCPU"

  rm -rf "$MMVII_CACHE"
  mkdir -p "$MMVII_CACHE/bin"
  cp -a "$MMVII_SRC/bin/Release/MMVII.exe" "$MMVII_CACHE/bin/MMVII.exe" 2>/dev/null \
    || cp -a "$MMVII_SRC/bin/MMVII.exe" "$MMVII_CACHE/bin/MMVII.exe"
  cp -R "$MMVII_SRC/MMVII-RessourceDir" "$MMVII_CACHE/"
  cp -R "$MMVII_SRC/MMVII-LocalParameters" "$MMVII_CACHE/"
  cp -R "$MMVII_SRC/MMVII-TestDir" "$MMVII_CACHE/" 2>/dev/null || true

  # Runtime DLLs of the conda environment (PROJ, GDAL and their dependencies),
  # from the recipe the MMVII project's own Windows CI uses, minus its Qt5
  # entries (vMMVII is off) and plus the MSVC runtime pieces worth carrying.
  # Windows resolves DLLs from the executable's own folder first, so copying
  # them beside MMVII.exe makes the tree self-sufficient without relocation.
  for dll in archive blosc charset deflate freexl gdal geos geos_c iconv icu jpeg8 \
             brotlicommon brotlidec brotlienc hwy jxl jxl_cms jxl_threads muparser Lerc \
             libbz2 libcrypto-3-x64 libcurl libexpat liblzma libminizip libpng16 libsharpyuv \
             libssh2 libssl-3-x64 libwebp libxml2 lz4 pcre2-8 psl proj_9 snappy spatialite \
             sqlite3 tiff xerces-c zlib zstd \
             msvcp140 vcomp140 vcruntime140 vcruntime140_1; do
    for f in "$CONDA_LIB/bin/${dll}.dll" "$CONDA_LIB/bin/${dll}"*.dll; do
      [ -f "$f" ] && cp -a "$f" "$MMVII_CACHE/bin/"
    done
  done

  # A Bench run guards the cache: nothing unverified is ever staged or reused.
  PROJ_DATA="$CONDA_LIB/share/proj" "$MMVII_CACHE/bin/MMVII.exe" Bench 1
fi

# ── 2. Stage into mmvii_studio/vendor/ ──────────────────────────────────────
echo "==> Staging vendor bundle into mmvii_studio/vendor/"
"$PYTHON_BIN" "$REPO_ROOT/scripts/bundle_mmvii.py" "$MMVII_CACHE"

echo "==> Staged engine:"
"$PYTHON_BIN" - "$REPO_ROOT" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1])))
from mmvii_studio import env_discovery

exe = env_discovery.bundled_mmvii_path()
health = env_discovery.mmvii_install_health(exe)
print(f"  {exe}")
print(f"  resources: {'OK' if health.has_resources else 'MISSING'}")
print(f"  local parameters: {'OK' if health.has_local_params else 'MISSING'}")
for warning in health.warnings:
    print(f"  warning: {warning}")
PY
