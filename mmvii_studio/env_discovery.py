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
import stat
import subprocess
import sys
from typing import Sequence

BUNDLED_DIR = Path(__file__).resolve().parent / "vendor" / "mmvii"
BUNDLED_RTKLIB_DIR = Path(__file__).resolve().parent / "vendor" / "rtklib"
_EXE_NAME = "MMVII.exe" if os.name == "nt" else "MMVII"
_RTKLIB_EXE_NAME = "rnx2rtkp.exe" if os.name == "nt" else "rnx2rtkp"
_CONVBIN_EXE_NAME = "convbin.exe" if os.name == "nt" else "convbin"
_SHARED_LIB_SUFFIXES = (".dll", ".dylib", ".so")
_MACHO_MAGICS = (
    b"\xfe\xed\xfa\xce",  # MH_MAGIC
    b"\xce\xfa\xed\xfe",  # MH_CIGAM
    b"\xfe\xed\xfa\xcf",  # MH_MAGIC_64
    b"\xcf\xfa\xed\xfe",  # MH_CIGAM_64
    b"\xca\xfe\xba\xbe",  # FAT_MAGIC
    b"\xbe\xba\xfe\xca",  # FAT_CIGAM
)
_MACOS_SYSTEM_LIB_PREFIXES = ("/System/Library/", "/usr/lib/")


def bundled_mmvii_path(bundle_dir: Path | None = None) -> Path:
    """Expected path of a bundled MMVII binary inside the Studio package."""
    return (bundle_dir or BUNDLED_DIR) / "bin" / _EXE_NAME


def bundled_rtklib_path(bundle_dir: Path | None = None) -> Path:
    """Expected path of a bundled RTKLIB rnx2rtkp binary inside the Studio package."""
    return (bundle_dir or BUNDLED_RTKLIB_DIR) / "bin" / _RTKLIB_EXE_NAME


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


def _is_macho_file(path: Path) -> bool:
    """True when ``path`` is a regular file beginning with a Mach-O or universal FAT magic."""
    if not path.is_file() or path.is_symlink():
        return False
    try:
        with path.open("rb") as fh:
            head = fh.read(4)
        return head in _MACHO_MAGICS
    except OSError:
        return False


def _is_macos_system_dylib(dep: str) -> bool:
    return any(dep.startswith(prefix) for prefix in _MACOS_SYSTEM_LIB_PREFIXES)


def _run_otool(args: Sequence[str]) -> str:
    return subprocess.check_output(["otool", *args], text=True, stderr=subprocess.DEVNULL)


def _run_install_name_tool(args: Sequence[str], *, check: bool = True) -> int:
    proc = subprocess.run(
        ["install_name_tool", *args],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"install_name_tool {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.returncode


def _run_adhoc_codesign(path: Path) -> None:
    """Best-effort ad-hoc sign after install_name_tool so Apple Silicon can execute immediately."""
    if shutil.which("codesign"):
        subprocess.run(
            ["codesign", "--force", "--sign", "-", str(path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def _macos_otool_id(path: Path) -> str:
    """Return a dylib's LC_ID_DYLIB install name (empty string for executables)."""
    lines = [ln.strip() for ln in _run_otool(["-D", str(path)]).splitlines() if ln.strip()]
    return lines[1] if len(lines) >= 2 else ""


def _macos_otool_deps(path: Path) -> list[str]:
    """Return shared library load commands from ``otool -L``, excluding the dylib's own ID."""
    own_id = _macos_otool_id(path)
    out = _run_otool(["-L", str(path)])
    deps: list[str] = []
    for line in out.splitlines()[1:]:
        stripped = line.strip()
        if not stripped:
            continue
        dep = stripped.split(" (compatibility version", 1)[0].strip()
        if not dep or dep == own_id:
            continue
        deps.append(dep)
    return deps


def _macos_otool_rpaths(path: Path) -> list[str]:
    """Return ``LC_RPATH`` search paths embedded in a Mach-O file."""
    out = _run_otool(["-l", str(path)])
    rpaths: list[str] = []
    in_rpath = False
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("cmd LC_RPATH"):
            in_rpath = True
            continue
        if s.startswith("cmd "):
            in_rpath = False
            continue
        if in_rpath and s.startswith("path "):
            rp = s[len("path "):].split(" (offset", 1)[0].strip()
            if rp and rp not in rpaths:
                rpaths.append(rp)
            in_rpath = False
    return rpaths


def _resolve_macos_dylib(
    dep: str,
    *,
    owner_src: Path,
    orig_exe_dir: Path,
    rpaths: Sequence[str],
    extra_search_dirs: Sequence[Path],
) -> Path | None:
    """Resolve an ``otool -L`` install name to an existing dylib file on disk."""
    if dep.startswith("@loader_path/"):
        cand = (owner_src.parent / dep[len("@loader_path/"):])
        return cand if cand.exists() else None
    if dep.startswith("@executable_path/"):
        cand = (orig_exe_dir / dep[len("@executable_path/"):])
        return cand if cand.exists() else None
    if dep.startswith("@rpath/"):
        rel = dep[len("@rpath/"):]
        search_dirs: list[Path] = []
        for rp in rpaths:
            if rp.startswith("@loader_path"):
                tail = rp[len("@loader_path"):].lstrip("/")
                search_dirs.append(owner_src.parent / tail if tail else owner_src.parent)
            elif rp.startswith("@executable_path"):
                tail = rp[len("@executable_path"):].lstrip("/")
                search_dirs.append(orig_exe_dir / tail if tail else orig_exe_dir)
            else:
                search_dirs.append(Path(rp))
        search_dirs.extend(extra_search_dirs)
        search_dirs.extend([
            Path("/opt/local/lib"),
            Path("/opt/local/lib/proj9/lib"),
            Path("/opt/homebrew/lib"),
            Path("/usr/local/lib"),
        ])
        for d in search_dirs:
            cand = d / rel
            if cand.exists():
                return cand
        return None
    if dep.startswith("/"):
        cand = Path(dep)
        return cand if cand.exists() else None
    return None


def _ensure_user_writable(path: Path) -> None:
    mode = path.stat().st_mode
    if not (mode & stat.S_IWUSR):
        path.chmod(mode | stat.S_IWUSR)


def relocate_macos_dylibs(
    bundle_root: Path,
    staged_binaries: Sequence[tuple[Path, Path]],
    *,
    extra_search_dirs: Sequence[Path] = (),
) -> list[Path]:
    """Recursively copy non-system macOS dylibs into ``<bundle_root>/lib`` and rewrite load paths.

    Each entry in ``staged_binaries`` is ``(original_src_path, staged_path_in_bundle_bin)``.
    Rewrites executables in ``bin/`` to load ``@loader_path/../lib/<name>`` and vendored
    dylibs in ``lib/`` to use ``@loader_path/<name>`` so the resulting folder is relocatable
    across Macs without Homebrew or MacPorts installed.
    """
    lib_dir = Path(bundle_root) / "lib"
    copied_by_name: dict[str, Path] = {}
    real_to_name: dict[Path, str] = {}
    queue: list[tuple[Path, Path, bool, Path, list[str]]] = []

    for orig_src, staged_bin in staged_binaries:
        if not _is_macho_file(staged_bin):
            continue
        rpaths = _macos_otool_rpaths(orig_src)
        queue.append((orig_src, staged_bin, True, orig_src.parent, rpaths))

    processed: set[Path] = set()
    while queue:
        src_path, dst_path, is_exe, orig_exe_dir, inherited_rpaths = queue.pop(0)
        if dst_path in processed:
            continue
        processed.add(dst_path)

        own_rpaths = _macos_otool_rpaths(src_path)
        combined_rpaths = list(dict.fromkeys([*own_rpaths, *inherited_rpaths]))
        deps = _macos_otool_deps(src_path)
        rewrites: list[tuple[str, str]] = []

        for dep in deps:
            if _is_macos_system_dylib(dep):
                continue
            dep_name = Path(dep).name
            if dep.startswith("@loader_path/") and (lib_dir / dep_name).exists():
                continue
            resolved_src = _resolve_macos_dylib(
                dep,
                owner_src=src_path,
                orig_exe_dir=orig_exe_dir,
                rpaths=combined_rpaths,
                extra_search_dirs=extra_search_dirs,
            )
            if resolved_src is None:
                continue

            lib_dir.mkdir(parents=True, exist_ok=True)
            real_src = resolved_src.resolve()
            dst_lib = lib_dir / dep_name

            if dep_name not in copied_by_name:
                if real_src in real_to_name:
                    target_name = real_to_name[real_src]
                    if dst_lib.exists() or dst_lib.is_symlink():
                        dst_lib.unlink()
                    dst_lib.symlink_to(target_name)
                    copied_by_name[dep_name] = dst_lib
                else:
                    if dst_lib.is_symlink():
                        dst_lib.unlink()
                    shutil.copy2(real_src, dst_lib)
                    _ensure_user_writable(dst_lib)
                    copied_by_name[dep_name] = dst_lib
                    real_to_name[real_src] = dep_name
                    queue.append((resolved_src, dst_lib, False, orig_exe_dir, combined_rpaths))

            rel_prefix = "@loader_path/../lib" if is_exe else "@loader_path"
            new_ref = f"{rel_prefix}/{dep_name}"
            if new_ref != dep:
                rewrites.append((dep, new_ref))

        _ensure_user_writable(dst_path)
        modified = False
        if not is_exe:
            _run_install_name_tool(["-id", f"@loader_path/{dst_path.name}", str(dst_path)])
            modified = True
        for old_ref, new_ref in rewrites:
            _run_install_name_tool(["-change", old_ref, new_ref, str(dst_path)])
            modified = True
        for rp in own_rpaths:
            if rp.startswith("/"):
                _run_install_name_tool(["-delete_rpath", rp, str(dst_path)], check=False)
                modified = True
        if modified:
            _run_adhoc_codesign(dst_path)

    return sorted(p for p in copied_by_name.values() if not p.is_symlink())


def verify_macos_bundle_portable(bundle_root: Path) -> list[str]:
    """Return any non-system, non-relative Mach-O dependencies remaining in ``bundle_root``."""
    root = Path(bundle_root)
    problems: list[str] = []
    for sub in ("bin", "lib"):
        d = root / sub
        if not d.is_dir():
            continue
        for item in sorted(d.iterdir()):
            if not _is_macho_file(item):
                continue
            for dep in _macos_otool_deps(item):
                if _is_macos_system_dylib(dep):
                    continue
                if dep.startswith(("@loader_path/", "@executable_path/")):
                    continue
                problems.append(f"{item.relative_to(root)}: {dep}")
    return problems


def stage_mmvii_bundle(
    source: Path,
    dest_dir: Path | None = None,
    *,
    relocate_dylibs: bool = True,
) -> tuple[Path, MMVIIInstallHealth]:
    """Copy an MMVII binary + shared libraries + resource directories into Studio's bundle slot.

    On macOS, when ``relocate_dylibs`` is True and ``MMVII`` is a Mach-O executable,
    non-system dynamic libraries (GDAL, PROJ, Xerces-C, libomp, etc.) are recursively copied
    into ``<dest_dir>/lib`` and rewritten to ``@loader_path/../lib/`` so the bundle is portable.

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

    if relocate_dylibs and platform.system() == "Darwin" and _is_macho_file(dst_exe):
        relocate_macos_dylibs(target_root, [(src_exe, dst_exe)])
    elif not relocate_dylibs:
        src_lib = top_dir / "lib"
        dst_lib_dir = target_root / "lib"
        if src_lib.is_dir() and src_lib.resolve() != dst_lib_dir.resolve():
            if dst_lib_dir.exists():
                shutil.rmtree(dst_lib_dir)
            shutil.copytree(src_lib, dst_lib_dir, symlinks=True)

    health = mmvii_install_health(dst_exe)
    return dst_exe, health


def resolve_rtklib_binary(source: Path) -> Path:
    """Given an RTKLIB folder or direct ``rnx2rtkp[.exe]`` path, return the executable path."""
    p = Path(source).expanduser().resolve()
    if p.is_file():
        if not _valid_exe(p):
            raise ValueError(f"Not a runnable RTKLIB executable: {p}")
        return p
    if p.is_dir():
        for cand in (p / "bin" / _RTKLIB_EXE_NAME, p / _RTKLIB_EXE_NAME):
            if _valid_exe(cand):
                return cand
        raise FileNotFoundError(
            f"No {_RTKLIB_EXE_NAME} binary found under {p} (checked bin/{_RTKLIB_EXE_NAME} and {_RTKLIB_EXE_NAME})."
        )
    raise FileNotFoundError(f"RTKLIB source path does not exist: {p}")


def stage_rtklib_bundle(
    source: Path,
    dest_dir: Path | None = None,
    *,
    relocate_dylibs: bool = True,
) -> tuple[Path, list[Path]]:
    """Copy ``rnx2rtkp`` (and sibling ``convbin`` if present) into Studio's vendor bundle slot.

    Returns ``(staged_rnx2rtkp_path, list_of_staged_executables)``.
    """
    src_rnx = resolve_rtklib_binary(source)
    src_top = src_rnx.parent.parent if src_rnx.parent.name.lower() == "bin" else src_rnx.parent
    target_root = Path(dest_dir) if dest_dir is not None else BUNDLED_RTKLIB_DIR
    target_bin = target_root / "bin"
    target_bin.mkdir(parents=True, exist_ok=True)

    staged_pairs: list[tuple[Path, Path]] = []
    for src_exe, dst_name in (
        (src_rnx, _RTKLIB_EXE_NAME),
        (src_rnx.parent / _CONVBIN_EXE_NAME, _CONVBIN_EXE_NAME),
    ):
        if not _valid_exe(src_exe):
            continue
        dst_exe = target_bin / dst_name
        if src_exe.resolve() != dst_exe.resolve():
            shutil.copy2(src_exe, dst_exe)
            if os.name != "nt":
                dst_exe.chmod(dst_exe.stat().st_mode | 0o755)
        staged_pairs.append((src_exe, dst_exe))

    if relocate_dylibs and platform.system() == "Darwin":
        relocate_macos_dylibs(target_root, staged_pairs)
    elif not relocate_dylibs:
        src_lib = src_top / "lib"
        dst_lib_dir = target_root / "lib"
        if src_lib.is_dir() and src_lib.resolve() != dst_lib_dir.resolve():
            if dst_lib_dir.exists():
                shutil.rmtree(dst_lib_dir)
            shutil.copytree(src_lib, dst_lib_dir, symlinks=True)

    return target_bin / _RTKLIB_EXE_NAME, [dst for _, dst in staged_pairs]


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
