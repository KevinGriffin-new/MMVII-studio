#!/usr/bin/env python3
"""Build a self-contained offline wheelhouse tarball for Homebrew / release distribution.

Produces:
  - ``<out-dir>/mmvii-studio-<version>-<platform>.tar.gz`` containing:
      mmvii-studio-<version>/
        LICENSE.md
        README.md
        MANIFEST.json
        wheels/*.whl    (mmvii-studio + all runtime dependencies)
  - ``<out-dir>/mmvii-studio-<version>-<platform>.tar.gz.sha256``

The resulting tarball installs 100% offline inside Homebrew's sandbox via:
  ``pip3.12 install --python <venv>/bin/python --no-index --find-links wheels mmvii-studio==<version>``
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_PEP440_RE = re.compile(r"^\d+(\.\d+)*((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?$")


def read_pyproject_version(repo_root: Path = ROOT) -> str:
    data = tomllib.loads((Path(repo_root) / "pyproject.toml").read_text(encoding="utf-8"))
    ver = str(data["project"]["version"]).strip()
    if not ver:
        raise ValueError("pyproject.toml is missing [project].version")
    return ver


def normalize_version(raw: str) -> str:
    ver = raw.strip()
    if ver.startswith(("v", "V")):
        ver = ver[1:]
    if not _PEP440_RE.match(ver):
        raise ValueError(f"Invalid release version {raw!r} (expected PEP 440 version like '0.1.0' or 'v0.2.0rc1')")
    return ver


def detect_platform_tag() -> str:
    sys_name = platform.system().lower()
    arch = platform.machine().lower()
    if sys_name == "darwin":
        os_tag = "macos"
    elif sys_name == "linux":
        os_tag = "linux"
    elif sys_name == "windows":
        os_tag = "windows"
    else:
        os_tag = sys_name

    arch_map = {
        "arm64": "arm64",
        "aarch64": "arm64",
        "x86_64": "x86_64",
        "amd64": "x86_64",
    }
    return f"{os_tag}-{arch_map.get(arch, arch)}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _stage_source_copy(repo_root: Path, dest: Path, version: str) -> Path:
    """Copy minimal package sources into ``dest`` and stamp ``version`` without dirtying git."""
    dest.mkdir(parents=True, exist_ok=True)
    for fname in ("pyproject.toml", "LICENSE.md", "README.md"):
        src = repo_root / fname
        if src.is_file():
            shutil.copy2(src, dest / fname)

    shutil.copytree(
        repo_root / "mmvii_studio",
        dest / "mmvii_studio",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store", "vendor"),
    )

    # Stamp version in the staged copy so wheel metadata matches the release tag
    pyproj = dest / "pyproject.toml"
    txt = pyproj.read_text(encoding="utf-8")
    txt_new, n = re.subn(
        r'(?m)^version\s*=\s*"[^"]+"',
        f'version = "{version}"',
        txt,
        count=1,
    )
    if n == 0:
        raise ValueError("Could not locate version = \"...\" in pyproject.toml")
    pyproj.write_text(txt_new, encoding="utf-8")

    init_py = dest / "mmvii_studio" / "__init__.py"
    if init_py.is_file():
        itxt = init_py.read_text(encoding="utf-8")
        itxt_new = re.sub(
            r'(?m)^__version__\s*=\s*"[^"]+"',
            f'__version__ = "{version}"',
            itxt,
            count=1,
        )
        init_py.write_text(itxt_new, encoding="utf-8")
    return dest


def _resolve_pip_cmd(python_exe: str) -> list[str]:
    """Return a working pip command, falling back to pip3/pip on PATH for uv venvs."""
    probe = subprocess.run(
        [python_exe, "-m", "pip", "--version"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if probe.returncode == 0:
        return [python_exe, "-m", "pip"]
    for candidate in ("pip3", "pip"):
        found = shutil.which(candidate)
        if found:
            return [found]
    raise RuntimeError(
        f"pip is not available in {python_exe} and neither 'pip3' nor 'pip' was found on PATH."
    )


def package_wheelhouse(
    *,
    repo_root: Path = ROOT,
    out_dir: Path,
    version: str | None = None,
    platform_tag: str | None = None,
    extras: str = "",
    python_exe: str = sys.executable,
    no_deps: bool = False,
    no_build_isolation: bool = False,
    constraints: Path | None = None,
    prefer_binary: bool = False,
) -> tuple[Path, str]:
    """Build wheels for mmvii-studio (and runtime deps) and pack into a release tarball."""
    repo_root = Path(repo_root).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ver = normalize_version(version) if version else normalize_version(read_pyproject_version(repo_root))
    plat = platform_tag or detect_platform_tag()
    pip_cmd = _resolve_pip_cmd(python_exe)

    with tempfile.TemporaryDirectory(prefix="mmvii-wheelhouse-") as td:
        tmp = Path(td)
        staged_src = _stage_source_copy(repo_root, tmp / "src", ver)
        pkg_root = tmp / f"mmvii-studio-{ver}"
        wheels_dir = pkg_root / "wheels"
        wheels_dir.mkdir(parents=True, exist_ok=True)

        target = f"{staged_src}[{extras}]" if extras else str(staged_src)
        cmd = [*pip_cmd, "wheel", "--wheel-dir", str(wheels_dir)]
        if no_deps:
            cmd.append("--no-deps")
        if no_build_isolation:
            cmd.append("--no-build-isolation")
        if prefer_binary:
            cmd.append("--prefer-binary")
        if constraints is not None:
            cmd.extend(["-c", str(Path(constraints).resolve())])
        cmd.append(target)

        print("Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

        wheel_files = sorted(p.name for p in wheels_dir.glob("*.whl"))
        if not any(w.startswith(f"mmvii_studio-{ver}-") for w in wheel_files):
            raise RuntimeError(f"Expected mmvii_studio-{ver}-*.whl in {wheels_dir}, found: {wheel_files[:10]}")

        for fname in ("LICENSE.md", "THIRD_PARTY_LICENSES.txt", "README.md"):
            src = repo_root / fname
            if src.is_file():
                shutil.copy2(src, pkg_root / fname)

        manifest = {
            "name": "mmvii-studio",
            "version": ver,
            "platform": plat,
            "python_version": platform.python_version(),
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "wheel_count": len(wheel_files),
            "wheels": wheel_files,
        }
        (pkg_root / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        tar_name = f"mmvii-studio-{ver}-{plat}.tar.gz"
        tar_path = out_dir / tar_name
        with tarfile.open(tar_path, "w:gz") as tf:
            for item in sorted(pkg_root.rglob("*")):
                arcname = item.relative_to(tmp).as_posix()
                tf.add(item, arcname=arcname, recursive=False)

    digest = sha256_file(tar_path)
    (out_dir / f"{tar_name}.sha256").write_text(f"{digest}  {tar_name}\n", encoding="utf-8")
    print(f"Wrote {tar_path} ({tar_path.stat().st_size / (1024 * 1024):.1f} MB) sha256={digest}")
    return tar_path, digest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Package MMVII Studio offline wheelhouse tarball for Homebrew releases.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "dist" / "homebrew", help="Output directory")
    ap.add_argument("--version", default=None, help="Release version (e.g. 0.1.0 or v0.1.0; defaults to pyproject.toml)")
    ap.add_argument("--platform", default=None, help="Platform tag override (e.g. macos-arm64, macos-x86_64, linux-x86_64)")
    ap.add_argument("--extras", default="", help="Optional extras to include (e.g. raw)")
    ap.add_argument("--constraints", type=Path, default=None, help="Optional pip constraints file (e.g. packaging/macos/constraints-macos11.txt)")
    ap.add_argument("--prefer-binary", action="store_true", help="Prefer prebuilt wheels over source distributions")
    ap.add_argument("--no-deps", action="store_true", help="Build only mmvii-studio wheel (for offline unit tests)")
    args = ap.parse_args(argv)

    package_wheelhouse(
        out_dir=args.out_dir,
        version=args.version,
        platform_tag=args.platform,
        extras=args.extras,
        constraints=args.constraints,
        prefer_binary=args.prefer_binary,
        no_deps=args.no_deps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
