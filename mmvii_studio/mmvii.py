"""Offline MMVII discovery, conservative diagnostics and cancellable local jobs.

The backend imports Qt only to read the existing user preference store. It does
not need a QApplication, network, Metashape or a licence. Call run_job from a
worker thread; cancellation is a threading.Event and callbacks run on that thread.
"""
from __future__ import annotations

import codecs
from collections import deque
import json
import os
import re
import shutil
import sys
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence
from uuid import uuid4

from . import env_discovery
from ._process_tree import ProcessTree

_REPO_BIN = Path(__file__).resolve().parents[2] / "bin" / "MMVII"
_BUNDLED_BIN = env_discovery.bundled_mmvii_path()
_common_candidates = env_discovery.common_mmvii_candidates
_SETTING = "executables/mmvii"
_OUTPUT_LIMIT = 2 * 1024 * 1024  # tail in memory; persistent log is complete


def _settings():
    from PySide6.QtCore import QSettings
    return QSettings("MMVII", "Studio")


def configured_executable(settings=None) -> str:
    return (settings if settings is not None else _settings()).value(_SETTING, "", type=str)


def _valid_executable(path: str) -> bool:
    p = Path(path).expanduser()
    # Windows batch files require a command interpreter; never accept them here.
    return p.is_file() and (os.name != "nt" or p.suffix.lower() == ".exe") and os.access(p, os.X_OK)


def set_executable(path: str, settings=None):
    """Persist an absolute user-selected executable, or clear it for auto discovery."""
    settings = settings if settings is not None else _settings()
    if path:
        if not _valid_executable(path):
            raise ValueError(f"Not an executable file: {path}")
        settings.setValue(_SETTING, str(Path(path).expanduser().resolve()))
    else:
        settings.remove(_SETTING)
    settings.sync()
    if settings.status().value != 0:
        raise OSError("Could not persist MMVII executable preference")


def resolve_executable(exe: str | None = None) -> tuple[str, str]:
    """Explicit > MMVII_BIN > saved preference > bundled > PATH > repo bin > common install paths.

    Invalid explicit choices fail closed, rather than silently running a different
    installation. Environment overrides retain precedence over GUI preferences.
    """
    candidates = (("explicit path", lambda: exe), ("MMVII_BIN", lambda: os.environ.get("MMVII_BIN")),
                  ("saved preference", configured_executable))
    for source, get_candidate in candidates:
        candidate = get_candidate()
        if candidate:
            if not _valid_executable(candidate):
                raise FileNotFoundError(f"Invalid MMVII {source}: {candidate}. "
                                        "Choose Tools ▸ MMVII ▸ Executable… or fix MMVII_BIN.")
            return str(Path(candidate).expanduser().resolve()), source
    auto = [
        ("bundled with Studio", str(_BUNDLED_BIN)),
        ("PATH", shutil.which("MMVII")),
        ("repository bin", str(_REPO_BIN)),
        *((f"auto-discovered ({label})", str(p)) for p, label in _common_candidates()),
    ]
    for source, candidate in auto:
        if candidate and _valid_executable(candidate):
            return str(Path(candidate).resolve()), source
    raise FileNotFoundError("MMVII binary not found. Choose Tools ▸ MMVII ▸ Executable…, "
                            "bundle MMVII with scripts/bundle_mmvii.py, or add MMVII to PATH.")


def find_mmvii() -> str | None:
    """Backward-compatible discovery entry point (None when absent/invalid)."""
    try:
        return resolve_executable()[0]
    except FileNotFoundError:
        return None


class MMVIIError(RuntimeError):
    def __init__(self, cmd: list[str], output: str, *, reason="command failed", returncode=None):
        message = f"MMVII {reason}: {subprocess.list2cmdline(cmd)}"
        if "OriPoseEstimRelAllPairs" in cmd:
            child = re.search(r"Syscall for \[.*?\b(OriPoseEstimRelPairsOf1Im [^\]\r\n]+)\]", output)
            if child:
                message += f"\nFailed subcommand: {child.group(1)}"
        super().__init__(message)
        self.cmd, self.output, self.returncode = cmd, output, returncode


class MMVIICancelled(MMVIIError):
    pass


class MMVIITimeout(MMVIIError, subprocess.TimeoutExpired):
    """Also catchable as the original subprocess.run timeout exception."""
    def __init__(self, cmd, output, timeout):
        subprocess.TimeoutExpired.__init__(self, cmd, timeout, output=output)
        self.returncode = None
        self.args = (f"MMVII timed out after {timeout:g} s: {subprocess.list2cmdline(cmd)}",)

    __str__ = RuntimeError.__str__


@dataclass(frozen=True)
class JobResult:
    cmd: list[str]
    output: str  # bounded tail; see log_path for the full output
    returncode: int
    elapsed_s: float
    log_path: Path | None
    manifest_path: Path | None
    outputs: tuple[Path, ...]
    output_truncated: bool


def new_job_dir(root: Path, stage: str) -> Path:
    """Allocate a name only; run_job creates it exclusively, never overwriting a run."""
    if not re.fullmatch(r"[a-z0-9-]+", stage):
        raise ValueError("Invalid job stage")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(root) / "Studio-MMVII" / "jobs" / f"{stamp}-{stage}-{uuid4().hex[:8]}"


def _signature(path: Path):
    try:
        s = path.stat()
        return s.st_mtime_ns, s.st_size, s.st_ino
    except FileNotFoundError:
        return None


def run_job(args: Sequence[str], cwd: Path, timeout: float | None = 600, *,
            exe: str | None = None, cancel: threading.Event | None = None,
            on_log: Callable[[str], None] | None = None, job_dir: Path | None = None,
            expected_outputs: Sequence[Path] = (),
            validate_outputs: Callable[[], Sequence[Path]] | None = None) -> JobResult:
    """Stream combined stdout/stderr chunks; raise on cancellation, timeout or failure.

    A regular file, not a pipe, prevents deadlocks with noisy/unterminated output
    and descendants inheriting stdout. Reads are incremental, UTF-8 with replacement.
    Expected outputs must be nonempty files, new or changed since job start.
    Optional domain validation runs before success is recorded. Logs/manifests are
    local only. Without job_dir the temporary log is removed after return.
    """
    if timeout is not None and timeout <= 0:
        raise ValueError("timeout must be positive or None")
    cwd = Path(cwd).resolve()
    cancel = cancel if cancel is not None else threading.Event()
    temp = tempfile.TemporaryDirectory(prefix="studio-mmvii-") if job_dir is None else None
    directory = Path(temp.name) if temp else Path(job_dir).resolve()
    if not temp:
        directory.mkdir(parents=True, exist_ok=False)
    log_path, manifest_path = directory / "output.log", directory / "manifest.json"
    cmd = [str(exe or "MMVII"), *map(str, args)]
    start = time.monotonic()
    manifest = {"schema_version": 1, "provider": "native MMVII", "cwd": str(cwd),
                "started_at": datetime.now(timezone.utc).isoformat(), "status": "running",
                "cmd": cmd, "log": log_path.name, "outputs": [], "returncode": None}
    tail: deque[str] = deque()
    tail_len, total = 0, 0
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    proc, tree = None, None
    outputs = ()

    def tail_text() -> str:
        return "".join(tail)

    def output_path(path):
        path = Path(path)
        return (path if path.is_absolute() else cwd / path).resolve()

    def record():
        manifest["elapsed_s"] = time.monotonic() - start
        if not temp:
            # Atomic replace avoids readers observing half-written JSON.
            pending = manifest_path.with_suffix(".tmp")
            pending.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            pending.replace(manifest_path)

    def consume(reader, *, final=False, notify=True):
        nonlocal tail_len, total
        # Bound work per iteration so output cannot starve cancellation/timeouts.
        data = reader.read(65536)
        text = decoder.decode(data, final=final and not data)
        if text:
            total += len(text)
            if len(text) >= _OUTPUT_LIMIT:
                tail.clear()
                tail.append(text[-_OUTPUT_LIMIT:])
                tail_len = _OUTPUT_LIMIT
            else:
                tail.append(text)
                tail_len += len(text)
                while tail_len > _OUTPUT_LIMIT:
                    excess = tail_len - _OUTPUT_LIMIT
                    head = tail[0]
                    if len(head) <= excess:
                        tail.popleft()
                        tail_len -= len(head)
                    else:
                        tail[0] = head[excess:]
                        tail_len -= excess
            if notify and on_log:
                on_log(text)
        return bool(data)

    def check_stop():
        if cancel.is_set():
            raise MMVIICancelled(cmd, tail_text(), reason="cancelled")
        if timeout is not None and time.monotonic() - start >= timeout:
            raise MMVIITimeout(cmd, tail_text(), timeout)

    try:
        record()
        if not cwd.is_dir():
            # CreateProcess reports a missing working directory as
            # NotADirectoryError on Windows and FileNotFoundError on POSIX;
            # normalize the type every caller sees.
            raise FileNotFoundError(f"Working directory does not exist: {cwd}")
        check_stop()
        outputs = tuple(output_path(p) for p in expected_outputs)
        before = {p: _signature(p) for p in outputs}
        manifest["expected_outputs"] = [str(p) for p in outputs]
        executable, source = resolve_executable(exe)
        cmd[0] = executable
        manifest["executable_source"] = source
        record()
        sub_env = {**os.environ, "PROJ_NETWORK": "OFF"}
        if "PROJ_DATA" not in sub_env or "PROJ_LIB" not in sub_env:
            try:
                import pyproj
                proj_dir = str(pyproj.datadir.get_data_dir())
                if proj_dir and Path(proj_dir).is_dir():
                    sub_env.setdefault("PROJ_DATA", proj_dir)
                    sub_env.setdefault("PROJ_LIB", proj_dir)
            except Exception:
                pass
        with log_path.open("wb", buffering=0) as writer, log_path.open("rb", buffering=0) as reader:
            tree = ProcessTree()
            try:
                proc = tree.start(cmd, cwd=cwd, stdin=subprocess.DEVNULL,
                                  stdout=writer, stderr=subprocess.STDOUT,
                                  env=sub_env)
                manifest["pid"] = proc.pid
                record()
                while True:
                    check_stop()
                    consume(reader)
                    tree.watch()
                    if proc.poll() is not None:
                        break
                    cancel.wait(0.02)
            finally:
                if proc is not None:
                    tree.close(proc)
                    manifest["returncode"] = proc.returncode
                # No more writers after tree cleanup. Retain failure output too,
                # without invoking a callback that may itself have raised.
                failed = sys.exc_info()[0] is not None
                if failed:
                    # On cancellation do not scan gigabytes of already-written
                    # output. The complete log remains available on disk.
                    reader.seek(max(reader.tell(), log_path.stat().st_size - _OUTPUT_LIMIT))
                    decoder.reset()
                while consume(reader, final=True, notify=not failed):
                    if not failed:
                        check_stop()
            check_stop()
            if proc.returncode != 0:
                raise MMVIIError(cmd, tail_text(), reason=f"exited with code {proc.returncode}",
                                 returncode=proc.returncode)
        for path in outputs:
            if not path.is_file() or not path.stat().st_size or _signature(path) == before[path]:
                raise MMVIIError(cmd, tail_text(), reason=f"output missing, empty or unchanged: {path}")
        if validate_outputs:
            validated = tuple(output_path(p) for p in validate_outputs())
            if any(not p.is_file() or not p.stat().st_size for p in validated):
                raise MMVIIError(cmd, tail_text(), reason="invalid validated output files")
            outputs += validated
        check_stop()
        manifest["outputs"] = [str(p) for p in outputs]
        manifest["status"] = "succeeded"
        return JobResult(cmd, tail_text(), proc.returncode, time.monotonic() - start,
                         log_path if not temp else None, manifest_path if not temp else None,
                         outputs, total > _OUTPUT_LIMIT)
    except BaseException as e:
        manifest["status"] = ("cancelled" if isinstance(e, MMVIICancelled) else
                              "timed_out" if isinstance(e, MMVIITimeout) else "failed")
        manifest["error"] = f"{type(e).__name__}: {e}"
        if isinstance(e, MMVIIError):
            e.output = tail_text()
        raise
    finally:
        try:
            record()
        finally:
            if temp:
                temp.cleanup()


def run(args: list[str], cwd: Path, timeout: float = 600, **kwargs) -> str:
    """Compatibility wrapper returning full combined text, as before.

    New workloads should use run_job's bounded tail plus persistent log instead.
    The legacy API necessarily loads the full output into memory.
    """
    def execute(directory):
        try:
            run_job(args, cwd, timeout, job_dir=directory, **kwargs)
        except MMVIIError as e:
            path = Path(directory) / "output.log"
            if path.is_file():
                e.output = path.read_text(encoding="utf-8", errors="replace")
            raise
        return (Path(directory) / "output.log").read_text(encoding="utf-8", errors="replace")

    directory = kwargs.pop("job_dir", None)
    if directory is not None:
        return execute(directory)
    with tempfile.TemporaryDirectory(prefix="studio-mmvii-run-") as temporary:
        return execute(Path(temporary) / "job")


@dataclass(frozen=True)
class CapabilityReport:
    executable: str
    commands: frozenset[str]
    inventory_recognized: bool
    diagnostic: str
    output: str
    # These are integrated Studio workflows, NOT inferred from command names.
    raw_photo_alignment: bool = False
    imported_match_orientation: bool = False
    depth_processing: bool = False
    provider: str = "native MMVII"

    def summary(self) -> str:
        return (f"{self.provider}: {self.executable}\n{self.diagnostic}\n"
                f"GCP import command listed: {'yes' if 'ImportGCP' in self.commands else 'unknown'}\n"
                "Studio raw-photo alignment: unsupported\n"
                "Studio orientation from imported tracks: not implemented\n"
                "Studio native depth/multi-view products: unsupported\n"
                "Legacy MicMac/external stereo matchers: not configured or probed")


def probe(*, exe: str | None = None, cancel=None, on_log=None, timeout: float = 10) -> CapabilityReport:
    """MMVII with no args lists commands (upstream src/main.cpp); never --version.

    Use a temporary cwd so diagnostics do not operate on the user's project.
    Inventory/help formatting that cannot be recognized remains unknown.
    Command presence is not evidence of a complete alignment/depth pipeline.
    """
    executable, _ = resolve_executable(exe)
    with tempfile.TemporaryDirectory(prefix="studio-mmvii-probe-") as directory:
        try:
            result = run_job([], Path(directory), timeout, exe=executable, cancel=cancel, on_log=on_log)
            text = result.output
            diagnostic = "Command inventory read; individual schemas/workloads are not verified."
            if result.output_truncated:
                diagnostic += " Output truncated; command inventory may be incomplete."
        except (MMVIICancelled, MMVIITimeout):
            raise
        except MMVIIError as e:
            return CapabilityReport(executable, frozenset(), False, str(e), e.output)
    clean = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    commands = frozenset(re.findall(r"^\s*([A-Za-z][A-Za-z0-9_-]*)\s*(?:=>|:)\s+[^\n]+", clean, re.M))
    if not commands:
        diagnostic = "Unrecognized command inventory; capabilities unknown. See raw log."
    return CapabilityReport(executable, commands, bool(commands), diagnostic, text)


# --- camera database and metadata rules -------------------------------------------
#
# MMVII needs a camera name, a focal length and a sensor geometry before it will build
# an internal calibration; without them OriCreateCalib stops with "Camera Name is not
# init". Images extracted from a Bayer mosaic carry no EXIF at all, so both have to be
# supplied explicitly: the geometry goes in a camera database, and a per-project rule
# attaches a model name and focal length to the files by filename pattern.
#
# Both are written to the LocalFolder database, which lives in the project's own
# MMVII-PhgrProj/MetaData/Std/ and is loaded last, so it overrides the global
# MMVII-RessourceDir/CameraDataBase.xml without modifying that shared file.

CAM_DB_LOCAL = "LocalFolder"

# eMTDIm values accepted by EditCalcMTDI. These are the *strings* MMVII parses, from the
# eMTDIm table in src/Serial/ElemStrToVal.cpp, not the C++ enum identifiers in
# include/MMVII_enums.h: all but one match once the leading "e" is dropped, but
# eNbPixel is spelled "NbPix" on the command line and in CalcMTD.xml.
MTD_MODES = ("Focalmm", "FocalEqui35", "FocalPix", "PPPix", "Aperture", "ModelCam",
             "NbPix", "AdditionalName")


def register_camera(
    project_dir: Path,
    name: str,
    pixel_size_micron: tuple[float, float],
    sensor_size_mm: tuple[float, float],
    image_size_px: tuple[int, int],
    *,
    db: str = CAM_DB_LOCAL,
    overwrite: bool = False,
) -> str:
    """Add a camera to an MMVII camera database. Returns MMVII's output.

    `overwrite` False adds only if the name is new (MMVII mode 1), True replaces an
    existing entry (mode 2).
    """
    params = [*pixel_size_micron, *sensor_size_mm, *image_size_px]
    param_arg = "Param=[" + ",".join(_fmt(v) for v in params) + "]"
    return run(
        ["EditCamDataBase", name, db, "2" if overwrite else "1", param_arg],
        cwd=project_dir,
    )


def set_metadata_rule(project_dir: Path, mode: str, value: str, pattern: str) -> str:
    """Attach `value` to every image matching `pattern`, for one metadata field.

    `mode` is one of :data:`MTD_MODES`; `pattern` is an MMVII regex matched against the
    image filename. The rule is appended to the project's CalcMTD.xml.
    """
    if mode not in MTD_MODES:
        raise ValueError(f"unknown metadata mode {mode!r}; expected one of {MTD_MODES}")
    return run(
        ["EditCalcMTDI", mode, f"Value={value}", f"PatternApply={pattern}", "Save=true"],
        cwd=project_dir,
    )


def register_plane_camera(project_dir: Path, cam, *, overwrite: bool = False) -> None:
    """Register a :class:`mmvii_studio.raw.PlaneCamera` and the rules that point at it.

    After this, ``MMVII OriCreateCalib "<pattern>" <Ori>`` succeeds on the plane images.
    """
    register_camera(
        project_dir,
        cam.name,
        cam.pixel_size_micron,
        cam.sensor_size_mm,
        cam.image_size_px,
        overwrite=overwrite,
    )
    set_metadata_rule(project_dir, "ModelCam", cam.name, cam.file_pattern)
    if cam.focal_mm is not None:
        set_metadata_rule(project_dir, "Focalmm", _fmt(cam.focal_mm), cam.file_pattern)


def _fmt(v) -> str:
    """Numbers for MMVII's command line: plain decimal, no exponent, no trailing noise."""
    if isinstance(v, int) or (isinstance(v, float) and v.is_integer()):
        return str(int(v))
    return f"{v:.6f}".rstrip("0").rstrip(".")
