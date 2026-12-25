import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

import pytest
from PySide6.QtCore import QSettings

from mmvii_studio import gcp, mmvii

FAKE = Path(__file__).with_name("fake_mmvii.py")


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(mmvii, "_settings", lambda: settings)
    monkeypatch.setattr(mmvii, "_BUNDLED_BIN", tmp_path / "no-bundled-mmvii")
    monkeypatch.setattr(mmvii, "_common_candidates", lambda **kw: [])
    monkeypatch.delenv("MMVII_BIN", raising=False)
    return settings


@pytest.fixture
def fake_exe(tmp_path):
    if os.name == "nt":
        pytest.skip("Python shebang executable fixture; runner tests use python.exe directly")
    path = tmp_path / "fake MMVII"
    path.write_text(f"#!{sys.executable}\n" + FAKE.read_text())
    path.chmod(0o755)
    return str(path)


def job(tmp_path, mode, *args, **kwargs):
    return mmvii.run_job([str(FAKE), mode, *map(str, args)], tmp_path,
                         exe=sys.executable, **kwargs)


def test_preference_precedence(isolated_settings, tmp_path, monkeypatch):
    monkeypatch.setattr(mmvii.shutil, "which", lambda _: sys.executable)
    assert mmvii.resolve_executable()[1] == "PATH"
    mmvii.set_executable(sys.executable)
    assert mmvii.resolve_executable()[1] == "saved preference"
    # Reopen the store: not just an in-memory preference.
    reopened = QSettings(isolated_settings.fileName(), QSettings.Format.IniFormat)
    assert mmvii.configured_executable(reopened) == str(Path(sys.executable).resolve())
    monkeypatch.setenv("MMVII_BIN", sys.executable)
    assert mmvii.resolve_executable()[1] == "MMVII_BIN"
    assert mmvii.resolve_executable(sys.executable)[1] == "explicit path"
    mmvii.set_executable("")
    assert mmvii.configured_executable() == ""
    assert mmvii.resolve_executable()[1] == "MMVII_BIN"


def test_discovery_repository_and_absence(tmp_path, monkeypatch):
    monkeypatch.setattr(mmvii.shutil, "which", lambda _: None)
    monkeypatch.setattr(mmvii, "_REPO_BIN", Path(sys.executable))
    assert mmvii.resolve_executable()[1] == "repository bin"
    monkeypatch.setattr(mmvii, "_REPO_BIN", tmp_path / "absent")
    assert mmvii.find_mmvii() is None
    with pytest.raises(FileNotFoundError, match="Executable"):
        mmvii.resolve_executable()


def test_invalid_explicit_choice_does_not_fallback(tmp_path, monkeypatch):
    mmvii.set_executable(sys.executable)
    monkeypatch.setenv("MMVII_BIN", str(tmp_path / "missing"))
    assert mmvii.find_mmvii() is None
    with pytest.raises(FileNotFoundError, match="MMVII_BIN"):
        mmvii.resolve_executable()
    with pytest.raises(FileNotFoundError, match="explicit path"):
        mmvii.resolve_executable(str(tmp_path))
    with pytest.raises(ValueError, match="Not an executable"):
        mmvii.set_executable(str(tmp_path))
    if os.name != "nt":
        file = tmp_path / "not executable"
        file.write_text("hello")
        with pytest.raises(ValueError):
            mmvii.set_executable(str(file))
    else:
        file = tmp_path / "unsafe.cmd"
        file.write_text("echo unsafe")
        with pytest.raises(ValueError):
            mmvii.set_executable(str(file))


def test_invalid_saved_preference(tmp_path, isolated_settings):
    isolated_settings.setValue(mmvii._SETTING, str(tmp_path / "gone"))
    with pytest.raises(FileNotFoundError, match="saved preference"):
        mmvii.resolve_executable()


def test_stream_stderr_argv_spaces_and_manifest(tmp_path):
    cwd = tmp_path / "working folder"
    cwd.mkdir()
    logs = []
    argument = 'photo space; $(touch not-created) & "quoted".jpg'
    result = job(cwd, "echo", argument, on_log=logs.append, job_dir=tmp_path / "job")
    assert "stdout" in result.output and "stderr" in result.output
    assert json.loads(result.output.splitlines()[-1]) == [argument]
    assert "".join(logs) == result.output
    assert not (cwd / "not-created").exists()
    manifest = json.loads(result.manifest_path.read_text())
    assert manifest["status"] == "succeeded" and manifest["returncode"] == 0
    assert manifest["elapsed_s"] > 0 and manifest["provider"] == "native MMVII"
    assert manifest["cmd"][-1] == argument and manifest["cwd"] == str(cwd)
    # The captured tail and the persistent log are the same bytes on every
    # platform; a text-mode read would translate CRLF and mask Windows output.
    assert result.log_path.read_bytes().decode("utf-8", "replace") == result.output
    # Reusing a run directory cannot overwrite its logs or manifest.
    with pytest.raises(FileExistsError):
        job(cwd, "echo", job_dir=tmp_path / "job")


def test_run_backward_compatible(tmp_path, fake_exe, monkeypatch):
    monkeypatch.setenv("MMVII_BIN", fake_exe)
    assert "stdout" in mmvii.run(["echo"], tmp_path, 10)
    with pytest.raises(mmvii.MMVIIError) as error:
        mmvii.run(["fail"], tmp_path)
    assert error.value.cmd == [str(Path(fake_exe).resolve()), "fail"]
    assert error.value.returncode == 7 and "diagnostic" in error.value.output


def test_failed_run_keeps_log(tmp_path):
    with pytest.raises(mmvii.MMVIIError, match="code 7") as error:
        job(tmp_path, "fail", job_dir=tmp_path / "job")
    assert "diagnostic" in error.value.output
    manifest = json.loads((tmp_path / "job/manifest.json").read_text())
    assert manifest["status"] == "failed" and manifest["returncode"] == 7
    assert "diagnostic" in (tmp_path / "job/output.log").read_text()


def test_launch_failure_manifest(tmp_path):
    with pytest.raises(FileNotFoundError):
        mmvii.run_job([], tmp_path, exe=str(tmp_path / "missing"), job_dir=tmp_path / "job")
    assert json.loads((tmp_path / "job/manifest.json").read_text())["status"] == "failed"


def test_noisy_output_no_pipe_deadlock_and_bounded_capture(tmp_path):
    result = job(tmp_path, "flood", timeout=5, job_dir=tmp_path / "job")
    assert result.output_truncated and len(result.output) == mmvii._OUTPUT_LIMIT
    assert result.output.endswith("stderr-end")
    assert result.log_path.stat().st_size > 3 * 1024 * 1024


def test_incremental_decoding_no_newline(tmp_path):
    logs = []
    result = job(tmp_path, "utf8", on_log=logs.append)
    assert result.output == "€\ufffd\rprogress" and "".join(logs) == result.output


def test_output_validation(tmp_path):
    result = job(tmp_path, "write", "output with spaces.xml", "valid", expected_outputs=[Path("output with spaces.xml")])
    assert result.outputs == (tmp_path / "output with spaces.xml",)
    for name in ("missing.xml", "output with spaces.xml"):
        with pytest.raises(mmvii.MMVIIError, match="missing, empty or unchanged"):
            job(tmp_path, "echo", expected_outputs=[Path(name)])
    with pytest.raises(mmvii.MMVIIError, match="empty"):
        job(tmp_path, "write", "empty.xml", "", expected_outputs=[Path("empty.xml")])
    def bad_schema():
        raise ValueError("schema invalid")
    with pytest.raises(ValueError, match="schema invalid"):
        job(tmp_path, "echo", validate_outputs=bad_schema, job_dir=tmp_path / "invalid")
    assert json.loads((tmp_path / "invalid/manifest.json").read_text())["status"] == "failed"


def test_pre_cancel_never_launches(tmp_path):
    event = threading.Event()
    event.set()
    with pytest.raises(mmvii.MMVIICancelled):
        job(tmp_path, "write", "must-not-exist", "data", cancel=event, job_dir=tmp_path / "job")
    assert not (tmp_path / "must-not-exist").exists()
    assert json.loads((tmp_path / "job/manifest.json").read_text())["status"] == "cancelled"


def _running(pid):
    if os.name == "nt":
        import ctypes as c
        from ctypes import wintypes as w
        k = c.WinDLL("kernel32", use_last_error=True)
        k.OpenProcess.argtypes, k.OpenProcess.restype = [w.DWORD, w.BOOL, w.DWORD], w.HANDLE
        k.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
        k.CloseHandle.argtypes = [w.HANDLE]
        h = k.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not h:
            return False
        try:
            return k.WaitForSingleObject(h, 0) == 258  # WAIT_TIMEOUT
        finally:
            k.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    if sys.platform.startswith("linux"):
        # A killed orphan may remain a zombie until the container's PID 1 reaps it.
        try:
            return Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1][0] != "Z"
        except (FileNotFoundError, ProcessLookupError):
            # /proc can disappear after open but before read while the kernel
            # finishes reaping an already-killed descendant.
            return False
    status = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout
    return bool(status.strip()) and not status.lstrip().startswith("Z")


@pytest.mark.parametrize("failure", ["cancel", "timeout", "callback", "parent-exits"])
def test_descendants_cleaned_up(tmp_path, failure):
    event = threading.Event()
    def log(text):
        if "ready" in text:
            if failure == "cancel":
                event.set()
            elif failure == "callback":
                raise RuntimeError("callback error")
    child, grand = tmp_path / "child.pid", tmp_path / "grandchild.pid"
    mode = "orphan" if failure == "parent-exits" else "descendants"
    start = time.monotonic()
    try:
        if failure == "parent-exits":
            job(tmp_path, mode, child, grand, timeout=5)
        else:
            error = {"cancel": mmvii.MMVIICancelled, "timeout": mmvii.MMVIITimeout, "callback": RuntimeError}[failure]
            with pytest.raises(error):
                job(tmp_path, mode, child, grand, cancel=event, on_log=log,
                    timeout=1 if failure == "timeout" else 5, job_dir=tmp_path / "job")
            manifest = json.loads((tmp_path / "job/manifest.json").read_text())
            assert manifest["status"] == {"cancel": "cancelled", "timeout": "timed_out", "callback": "failed"}[failure]
        assert time.monotonic() - start < 7
        pids = [int(p.read_text()) for p in (child, grand)]
        deadline = time.monotonic() + 3
        while any(_running(pid) for pid in pids) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not any(_running(pid) for pid in pids)
    finally:
        # Test failure must not leave sleepers behind.
        for path in (child, grand):
            if path.exists():
                pid = int(path.read_text())
                if _running(pid):
                    os.kill(pid, 9)


def test_cancel_after_process_exit_never_succeeds(tmp_path):
    event = threading.Event()
    def validate():
        event.set()
        return []
    with pytest.raises(mmvii.MMVIICancelled):
        job(tmp_path, "echo", cancel=event, validate_outputs=validate)


def test_probe_is_listing_only_and_never_claims_pipelines(fake_exe):
    report = mmvii.probe(exe=fake_exe)
    assert report.inventory_recognized
    assert {"ImportGCP", "OriBundleAdj", "DenseMatchEpipGen"} <= report.commands
    assert not report.raw_photo_alignment and not report.imported_match_orientation and not report.depth_processing
    assert "Legacy MicMac" in report.summary()


@pytest.mark.parametrize("output,recognizable", [
    ("ImportGCP => Import points\n", True),
    ("\x1b[31mOriBundleAdj\x1b[0m: Adjust\n", True),
    ("This prose mentions OriBundleAdj and ImportGCP", False),
    ("MMVII experimental help format", False),
])
def test_inventory_format_variations(tmp_path, monkeypatch, output, recognizable):
    result = mmvii.JobResult([], output, 0, 0.1, None, None, (), False)
    seen = []
    def fake_run(args, cwd, *a, **kw):
        seen.append(args)
        assert cwd != tmp_path and Path(cwd).is_dir()
        return result
    monkeypatch.setattr(mmvii, "run_job", fake_run)
    report = mmvii.probe(exe=sys.executable)
    assert seen == [[]]  # NOT --version, not workload commands
    assert report.inventory_recognized is recognizable
    assert not report.depth_processing


def test_nonzero_probe_is_unknown(monkeypatch):
    def fail(*a, **kw):
        raise mmvii.MMVIIError([], "ImportGCP => error message", returncode=1)
    monkeypatch.setattr(mmvii, "run_job", fail)
    report = mmvii.probe(exe=sys.executable)
    assert not report.inventory_recognized and not report.commands


def test_offline_operation(tmp_path, fake_exe, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Network is forbidden")
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    # Fake subprocess fixture itself only uses local files/stdout; production
    # runner/probe import no network/Metashape provider.
    assert "stdout" in job(tmp_path, "echo").output
    assert mmvii.probe(exe=fake_exe).inventory_recognized


def test_gcp_path_uses_runner_and_validates_xml(tmp_path, fake_exe, monkeypatch):
    root = tmp_path / "project with spaces"
    root.mkdir()
    logs = []
    points = [gcp.GCP("A", 1, 2, 3)]
    assert "Imported" in gcp.import_with_mmvii(root, "Ctrl", points, "", exe=fake_exe, on_log=logs.append)
    assert gcp.list_mmvii_sets(root)[0].points[0].name == "A"
    manifests = sorted((root / "Studio-MMVII/jobs").glob("*/manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text())
    assert manifest["status"] == "succeeded" and len(manifest["outputs"]) == 1
    monkeypatch.setenv("FAKE_MMVII_GCP_FAIL", "1")
    with pytest.raises(ValueError, match="no new or updated"):
        gcp.import_with_mmvii(root, "Ctrl", points, "", exe=fake_exe)
    statuses = [json.loads(p.read_text())["status"] for p in (root / "Studio-MMVII/jobs").glob("*/manifest.json")]
    assert sorted(statuses) == ["failed", "succeeded"]


def test_gcp_pre_cancel_leaves_no_input(tmp_path, fake_exe):
    event = threading.Event()
    event.set()
    with pytest.raises(mmvii.MMVIICancelled):
        gcp.import_with_mmvii(tmp_path, "Ctrl", [gcp.GCP("A", 1, 2, 3)], "", exe=fake_exe, cancel=event)
    assert not (tmp_path / "GCP-Ctrl.txt").exists()


@pytest.mark.parametrize("bad", ["name", "nan", "xml"])
def test_gcp_rejects_invalid_produced_xml(tmp_path, fake_exe, monkeypatch, bad):
    import xml.etree.ElementTree as ET
    monkeypatch.setenv("FAKE_MMVII_BAD", bad)
    with pytest.raises((ValueError, ET.ParseError)):
        gcp.import_with_mmvii(tmp_path, "Ctrl", [gcp.GCP("A", 1, 2, 3)], "", exe=fake_exe)
    manifest, = (tmp_path / "Studio-MMVII/jobs").glob("*/manifest.json")
    assert json.loads(manifest.read_text())["status"] == "failed"


def test_legacy_run_keeps_full_output(tmp_path):
    output = mmvii.run([str(FAKE), "flood"], tmp_path, exe=sys.executable)
    assert len(output) > 3 * 1024 * 1024 and output.endswith("stderr-end")


def test_proj_network_disabled_only_in_child(tmp_path, monkeypatch):
    monkeypatch.setenv("PROJ_NETWORK", "ON")
    assert job(tmp_path, "environment").output.strip() == "OFF"
    assert os.environ["PROJ_NETWORK"] == "ON"


def test_cancel_noisy_completed_process_during_drain(tmp_path):
    event = threading.Event()
    with pytest.raises(mmvii.MMVIICancelled):
        job(tmp_path, "flood", cancel=event, on_log=lambda _: event.set(), job_dir=tmp_path / "job")
    assert json.loads((tmp_path / "job/manifest.json").read_text())["status"] == "cancelled"


def test_missing_working_directory_is_a_recorded_failure(tmp_path):
    with pytest.raises(FileNotFoundError):
        job(tmp_path / "missing", "echo", job_dir=tmp_path / "job")
    assert json.loads((tmp_path / "job/manifest.json").read_text())["status"] == "failed"


def test_empty_gcp_import_does_not_write(tmp_path):
    with pytest.raises(ValueError, match="No ground control"):
        gcp.import_with_mmvii(tmp_path, "Ctrl", [], "")
    assert not (tmp_path / "GCP-Ctrl.txt").exists()


def test_bad_timeout_and_stage(tmp_path):
    with pytest.raises(ValueError, match="timeout"):
        job(tmp_path, "echo", timeout=0)
    with pytest.raises(ValueError, match="stage"):
        mmvii.new_job_dir(tmp_path, "../escape")



def test_domain_validation_relative_to_job_cwd(tmp_path):
    cwd = tmp_path / "project"
    cwd.mkdir()
    result = job(cwd, "write", "relative.xml", "valid",
                 validate_outputs=lambda: [Path("relative.xml")])
    assert result.outputs == (cwd / "relative.xml",)



def test_timeout_preserves_subprocess_exception_contract(tmp_path):
    with pytest.raises(subprocess.TimeoutExpired) as error:
        mmvii.run([str(FAKE), "sleep"], tmp_path, timeout=0.05, exe=sys.executable)
    assert isinstance(error.value, mmvii.MMVIITimeout)
    assert isinstance(error.value, mmvii.MMVIIError)
    assert error.value.timeout == 0.05 and error.value.cmd[0] == str(Path(sys.executable).resolve())
    assert isinstance(error.value.output, str) and error.value.stderr is None


def test_windows_job_adopt_descendants_tracks_adopted_and_links_grandchildren():
    import ctypes
    from mmvii_studio._process_tree import _WindowsJob

    class _FakeEntry:
        def __init__(self):
            self.size = 0
            self.pid = 0
            self.parent_pid = 0

    class _FakeKernel:
        def __init__(self):
            self.snapshots: list[list[tuple[int, int]]] = []
            self.opened: list[int] = []
            self.assigned: list[int] = []
            self.closed: list[int] = []
            self._cur: list[tuple[int, int]] = []
            self._idx = 0

        def CreateToolhelp32Snapshot(self, flags, pid):
            self._cur = self.snapshots.pop(0)
            self._idx = 0
            return 99

        def Process32FirstW(self, snap, ref):
            return self.Process32NextW(snap, ref)

        def Process32NextW(self, snap, ref):
            if self._idx >= len(self._cur):
                return False
            entry = ref[0]
            entry.pid, entry.parent_pid = self._cur[self._idx]
            self._idx += 1
            return True

        def OpenProcess(self, access, inherit, pid):
            self.opened.append(pid)
            return 1000 + pid

        def AssignProcessToJobObject(self, job_h, proc_h):
            self.assigned.append(proc_h - 1000)
            return True

        def WaitForSingleObject(self, h, ms):
            return 0

        def CloseHandle(self, h):
            self.closed.append(h)
            return True

    class _FakeC:
        @staticmethod
        def c_void_p(v):
            return ctypes.c_void_p(v)

        @staticmethod
        def sizeof(_):
            return 1

        @staticmethod
        def byref(obj):
            return [obj]

    job_obj = _WindowsJob.__new__(_WindowsJob)
    job_obj.c = _FakeC
    job_obj.ProcessEntry = _FakeEntry
    job_obj.k = _FakeKernel()
    job_obj.handle = 42
    job_obj._handles = []
    job_obj._adopted_pids = set()

    # Poll 1: root 10 -> child 20
    job_obj.k.snapshots.append([(10, 1), (20, 10), (999, 1)])
    assert job_obj.adopt_descendants(10) == 1
    assert job_obj.k.opened == [20]
    assert job_obj._adopted_pids == {20}

    # Poll 2: child 20 still live -> must not re-open/re-assign 20
    job_obj.k.snapshots.append([(10, 1), (20, 10)])
    assert job_obj.adopt_descendants(10) == 0
    assert job_obj.k.opened == [20]

    # Poll 3: intermediate 20 exited (still handle-pinned in _handles), grandchild 30 spawned by 20
    job_obj.k.snapshots.append([(10, 1), (30, 20)])
    assert job_obj.adopt_descendants(10) == 1
    assert job_obj.k.opened == [20, 30]
    assert job_obj._adopted_pids == {20, 30}

    # close_tree adopts final snapshot and releases handles + _adopted_pids
    job_obj.k.snapshots.append([(10, 1)])
    job_obj.close_tree(10, wait_s=0.1)
    assert job_obj._handles == []
    assert job_obj._adopted_pids == set()
    assert 42 in job_obj.k.closed and 1020 in job_obj.k.closed and 1030 in job_obj.k.closed

