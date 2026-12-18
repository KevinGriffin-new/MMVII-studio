"""Environment discovery, MMVII bundle staging, and photogrammetry readiness checks.

Designed so photogrammetry users (not Python developers) can launch MMVII Studio
without manually setting environment variables, and so installers (Briefcase .dmg/.msi)
can bundle a self-contained MMVII binary together with its required resource folders.

MMVII itself resolves ``TopDirMMVII`` as the parent of ``bin/`` (``src/Appli/cMMVII_Appli.cpp``)
and expects ``MMVII-RessourceDir/`` and ``MMVII-LocalParameters/`` next to ``bin/``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import platform
import shutil
import sys

BUNDLED_DIR = Path(__file__).resolve().parent / "vendor" / "mmvii"
_EXE_NAME = "MMVII.exe" if os.name == "nt" else "MMVII"
_SHARED_LIB_SUFFIXES = (".dll", ".dylib", ".so")


def bundled_mmvii_path(bundle_dir: Path | None = None) -> Path:
    """Expected path of a bundled MMVII binary inside the Studio package."""
    return (bundle_dir or BUNDLED_DIR) / "bin" / _EXE_NAME


def _is_shared_lib(p: Path) -> bool:
    name = p.name.lower()
    return any(name.endswith(s) or f"{s}." in name for s in _SHARED_LIB_SUFFIXES)


def _valid_exe(path: Path) -> bool:
    return path.is_file() and (os.name != "nt" or path.suffix.lower() == ".exe") and os.access(path, os.X_OK)


@dataclass(frozen=True)
class MMVIIInstallHealth:
    exe: Path
    top_dir: Path
    in_bin_dir: bool
    has_resources: bool
    has_local_params: bool
    warnings: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return self.in_bin_dir and self.has_resources


def mmvii_install_health(exe: Path) -> MMVIIInstallHealth:
    """Check whether ``exe`` has MMVII's expected ``<top>/bin/MMVII`` + resource layout."""
    resolved = Path(exe).expanduser().resolve()
    in_bin = resolved.parent.name.lower() == "bin"
    top = resolved.parent.parent if in_bin else resolved.parent
    has_res = (top / "MMVII-RessourceDir").is_dir()
    has_loc = (top / "MMVII-LocalParameters").is_dir()
    warns: list[str] = []
    if not in_bin:
        warns.append("MMVII expects to live inside a 'bin/' folder (parent directory is used as TopDirMMVII).")
    if not has_res:
        warns.append(f"Missing MMVII-RessourceDir beside bin/ in {top} (camera DB & coded targets need it).")
    if not has_loc:
        warns.append(f"Missing MMVII-LocalParameters beside bin/ in {top}.")
    return MMVIIInstallHealth(resolved, top, in_bin, has_res, has_loc, tuple(warns))


def common_mmvii_candidates(
    *,
    repo_root: Path | None = None,
    home: Path | None = None,
    system: str | None = None,
) -> list[tuple[Path, str]]:
    """Standard local build & install locations for MMVII (excluding explicit/PATH/bundled)."""
    root = repo_root or Path(__file__).resolve().parents[1]
    h = home or Path.home()
    sys_name = system or platform.system()
    exe = "MMVII.exe" if sys_name == "Windows" else "MMVII"

    raw: list[tuple[Path, str]] = [
        (root.parent / "MMVII" / "bin" / exe, "sibling MMVII checkout"),
        (h / "code" / "MMVII" / "bin" / exe, "~/code/MMVII"),
        (h / "MMVII" / "bin" / exe, "~/MMVII"),
        (h / "src" / "MMVII" / "bin" / exe, "~/src/MMVII"),
        (h / "dev" / "MMVII" / "bin" / exe, "~/dev/MMVII"),
    ]
    if sys_name == "Darwin":
        raw += [
            (Path("/Applications/MMVII/bin/MMVII"), "/Applications/MMVII"),
            (Path("/Applications/MMVII.app/Contents/MacOS/MMVII"), "/Applications/MMVII.app"),
            (Path("/opt/homebrew/bin/MMVII"), "Homebrew"),
            (Path("/usr/local/bin/MMVII"), "/usr/local/bin"),
        ]
    elif sys_name == "Windows":
        local_app = Path(os.environ.get("LOCALAPPDATA", str(h / "AppData" / "Local")))
        raw += [
            (Path(r"C:\Program Files\MMVII\bin\MMVII.exe"), r"Program Files\MMVII"),
            (Path(r"C:\MMVII\bin\MMVII.exe"), r"C:\MMVII"),
            (local_app / "MMVII" / "bin" / "MMVII.exe", r"LocalAppData\MMVII"),
        ]
    else:
        raw += [
            (Path("/opt/MMVII/bin/MMVII"), "/opt/MMVII"),
            (Path("/usr/local/bin/MMVII"), "/usr/local/bin"),
        ]

    seen: set[Path] = set()
    out: list[tuple[Path, str]] = []
    for p, label in raw:
        key = p.expanduser()
        if key not in seen:
            seen.add(key)
            out.append((key, label))
    return out


def discover_all_mmvii(*, bundle_dir: Path | None = None) -> list[tuple[Path, str, MMVIIInstallHealth]]:
    """Return all usable MMVII executables discovered on this machine (deduplicated)."""
    from . import mmvii

    candidates: list[tuple[Path | str | None, str]] = [
        (os.environ.get("MMVII_BIN"), "MMVII_BIN"),
        (mmvii.configured_executable(), "saved preference"),
        (bundled_mmvii_path(bundle_dir), "bundled with Studio"),
        (shutil.which("MMVII"), "PATH"),
        (mmvii._REPO_BIN, "repository bin"),
        *common_mmvii_candidates(),
    ]
    found: list[tuple[Path, str, MMVIIInstallHealth]] = []
    seen: set[Path] = set()
    for cand, label in candidates:
        if not cand:
            continue
        p = Path(cand).expanduser()
        if not _valid_exe(p):
            continue
        resolved = p.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        found.append((resolved, label, mmvii_install_health(resolved)))
    return found


def resolve_mmvii_source_root(source: Path) -> tuple[Path, Path]:
    """Given an MMVII checkout root OR a direct ``bin/MMVII[.exe]`` path, return ``(top_dir, exe)``."""
    p = Path(source).expanduser().resolve()
    if p.is_file():
        if not _valid_exe(p):
            raise ValueError(f"Not a runnable MMVII executable: {p}")
        top = p.parent.parent if p.parent.name.lower() == "bin" else p.parent
        return top, p
    if p.is_dir():
        for cand in (p / "bin" / _EXE_NAME, p / _EXE_NAME):
            if _valid_exe(cand):
                top = cand.parent.parent if cand.parent.name.lower() == "bin" else cand.parent
                return top, cand
        raise FileNotFoundError(f"No {_EXE_NAME} binary found under {p} (checked bin/{_EXE_NAME} and {_EXE_NAME}).")
    raise FileNotFoundError(f"MMVII source path does not exist: {p}")


def stage_mmvii_bundle(source: Path, dest_dir: Path | None = None) -> tuple[Path, MMVIIInstallHealth]:
    """Copy an MMVII binary + shared libraries + resource directories into Studio's bundle slot.

    Returns ``(staged_exe_path, health)``.
    """
    top_dir, src_exe = resolve_mmvii_source_root(source)
    target_root = Path(dest_dir) if dest_dir is not None else BUNDLED_DIR
    target_bin = target_root / "bin"
    target_bin.mkdir(parents=True, exist_ok=True)

    dst_exe = target_bin / _EXE_NAME
    if src_exe.resolve() != dst_exe.resolve():
        shutil.copy2(src_exe, dst_exe)
        if os.name != "nt":
            dst_exe.chmod(dst_exe.stat().st_mode | 0o755)

    # Copy sibling shared libraries (.dll/.dylib/.so) in the same bin folder if present
    for sib in src_exe.parent.iterdir():
        if sib.is_file() and sib != src_exe and _is_shared_lib(sib):
            dst_lib = target_bin / sib.name
            if sib.resolve() != dst_lib.resolve():
                shutil.copy2(sib, dst_lib)

    # Copy required MMVII runtime directories alongside bin/
    for sub in ("MMVII-RessourceDir", "MMVII-LocalParameters"):
        src_sub = top_dir / sub
        dst_sub = target_root / sub
        if src_sub.is_dir() and src_sub.resolve() != dst_sub.resolve():
            if dst_sub.exists():
                shutil.rmtree(dst_sub)
            shutil.copytree(src_sub, dst_sub)

    health = mmvii_install_health(dst_exe)
    return dst_exe, health


@dataclass
class EnvironmentReport:
    python_version: str
    platform_str: str
    mmvii_exe: str | None = None
    mmvii_source: str = ""
    mmvii_health: MMVIIInstallHealth | None = None
    mmvii_error: str = ""
    discovered_mmvii: list[tuple[Path, str, MMVIIInstallHealth]] = field(default_factory=list)
    rtklib_exe: str | None = None
    metashape_exe: str | None = None
    proj_data_dir: str = ""

    def summary(self) -> str:
        lines = [
            f"MMVII Studio environment ({self.platform_str}, Python {self.python_version})",
            "",
        ]
        if self.mmvii_exe:
            status = "ready" if (self.mmvii_health and self.mmvii_health.complete) else "incomplete layout"
            lines.append(f"MMVII:     {self.mmvii_exe} ({self.mmvii_source}, {status})")
            if self.mmvii_health:
                for w in self.mmvii_health.warnings:
                    lines.append(f"  warning: {w}")
        else:
            lines.append(f"MMVII:     not found ({self.mmvii_error or 'choose Tools ▸ MMVII ▸ Executable…'})")
        if len(self.discovered_mmvii) > 1 or (not self.mmvii_exe and self.discovered_mmvii):
            lines.append("Detected MMVII installations:")
            for p, src, h in self.discovered_mmvii:
                tag = "complete" if h.complete else "missing resources"
                lines.append(f"  - {p} [{src}, {tag}]")
        lines.append(f"RTKLIB:    {self.rtklib_exe or 'not found (optional — PPK trajectory processing)'}")
        lines.append(f"Metashape: {self.metashape_exe or 'not found (optional — reference validation)'}")
        lines.append(f"PROJ data: {self.proj_data_dir or 'unknown'}")
        return "\n".join(lines)


def check_environment() -> EnvironmentReport:
    """Inspect local MMVII, RTKLIB, Metashape, and PROJ availability."""
    from . import metashape as ms
    from . import mmvii
    from . import rtklib

    rep = EnvironmentReport(
        python_version=platform.python_version(),
        platform_str=f"{platform.system()} {platform.machine()}",
        discovered_mmvii=discover_all_mmvii(),
        rtklib_exe=rtklib.find_rnx2rtkp(),
        metashape_exe=ms.find_metashape(),
    )
    try:
        exe, src = mmvii.resolve_executable()
        rep.mmvii_exe, rep.mmvii_source = exe, src
        rep.mmvii_health = mmvii_install_health(Path(exe))
    except FileNotFoundError as e:
        rep.mmvii_error = str(e)
    try:
        import pyproj
        rep.proj_data_dir = str(pyproj.datadir.get_data_dir())
    except Exception:
        rep.proj_data_dir = ""
    return rep
