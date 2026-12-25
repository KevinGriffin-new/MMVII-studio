#!/usr/bin/env bash
# Build (or restore from cache) IGN MMVII on Windows (MSVC + conda-forge PROJ/GDAL) and
# stage it into mmvii_studio/vendor/mmvii/ with co-located DLLs for a self-sufficient MSI.
#
# Mirrors build_bundled_deps_macos.sh: same pinned fork revision (packaging/mmvii-ref.txt),
# same reduced configuration (-DvMMVII_BUILD=OFF, MMV1 compatibility library left off by its
# CMake default) so no Qt and no private libelise token are needed. Differences
# imposed by the platform: no dylib relocation (DLLs next to MMVII.exe resolve
# from its own folder), a Bench run guards the cache, and RTKLIB stays unbuilt
# (optional; the macOS bundle carries it, a Windows follow-up can add it).
#
# Intended for GitHub Actions `windows-latest` release builds. A conda-forge
# environment with proj and gdal (setup-miniconda + conda install under `bash -l`)
# is required only on a cache miss; cache hits skip conda completely.
#
# Usage:
#   scripts/build_bundled_deps_windows.sh \
#     [--cache-dir ~/.cache/mmvii-ci] \
#     [--mmvii-repo https://github.com/KevinGriffin-new/MMVII.git] \
#     [--mmvii-ref <sha>]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"

CACHE_DIR="${HOME}/.cache/mmvii-ci"
MMVII_REPO="https://github.com/KevinGriffin-new/MMVII.git"
MMVII_REF="$(tr -d '[:space:]' < "$REPO_ROOT/packaging/mmvii-ref.txt")"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --mmvii-repo) MMVII_REPO="$2"; shift 2 ;;
    --mmvii-ref) MMVII_REF="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,20p' "$0"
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

MMVII_CACHE="$CACHE_DIR/mmvii-${MMVII_REF:0:12}-win64"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

# ── 1. Build or restore IGN MMVII ───────────────────────────────────────────
if [ -f "$MMVII_CACHE/bin/MMVII.exe" ] && [ -d "$MMVII_CACHE/MMVII-RessourceDir" ]; then
  echo "==> Using cached MMVII: $MMVII_CACHE"
else
  CONDA_PREFIX="${CONDA_PREFIX:-}"
  if [ -z "$CONDA_PREFIX" ]; then
    echo "build_bundled_deps_windows.sh needs a conda environment on cache miss (run under: bash -l)" >&2
    exit 2
  fi
  CONDA_LIB="$(cygpath -m "$CONDA_PREFIX")/Library"

  echo "==> Building MMVII (${MMVII_REF:0:12}) for win64"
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

  # Default generator on windows-latest is Visual Studio (multi-config); CMake
  # locates MSVC itself, so no cl on PATH is required. /MP enables parallel
  # cl.exe compilation across translation units inside each target.
  cmake -S "$MMVII_SRC" -B "$MMVII_SRC/build" \
    -DCMAKE_PREFIX_PATH="$CONDA_LIB" \
    -DCMAKE_CXX_FLAGS="/MP" \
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
    for f in "$CONDA_LIB/bin/${dll}"*.dll; do
      [ -f "$f" ] && cp -a "$f" "$MMVII_CACHE/bin/"
    done
  done

  # A Bench run guards the cache: nothing unverified is ever staged or reused.
  PROJ_DATA="$CONDA_LIB/share/proj" "$MMVII_CACHE/bin/MMVII.exe" Bench 1
  # MMVII-TestDir is only needed during Bench and is never staged into vendor/.
  rm -rf "$MMVII_CACHE/MMVII-TestDir"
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
