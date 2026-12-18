"""Tests for automatic MMVII discovery, bundle staging, CLI --doctor, and start.sh."""
from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import subprocess
import sys

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox

from mmvii_studio import __main__ as cli
from mmvii_studio import env_discovery
from mmvii_studio import mmvii


def _make_fake_mmvii_tree(root: Path, *, with_resources: bool = True, with_lib: bool = True) -> Path:
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "MMVII.exe" if os.name == "nt" else "MMVII"
    exe = bin_dir / exe_name
    exe.write_text("#!/bin/sh\necho MMVII-fake\n", encoding="utf-8")
    if os.name != "nt":
        exe.chmod(0o755)
    if with_lib:
        (bin_dir / ("libmmvii.dll" if os.name == "nt" else "libmmvii.dylib")).write_bytes(b"lib")
    if with_resources:
        res = root / "MMVII-RessourceDir"
        res.mkdir(exist_ok=True)
        (res / "CameraDataBase.xml").write_text("<Root/>", encoding="utf-8")
        loc = root / "MMVII-LocalParameters"
        loc.mkdir(exist_ok=True)
        (loc / "params.xml").write_text("<Root/>", encoding="utf-8")
    return exe


def test_stage_mmvii_bundle_and_health(tmp_path):
    src_root = tmp_path / "upstream_mmvii"
    _make_fake_mmvii_tree(src_root, with_resources=True, with_lib=True)

    dest = tmp_path / "bundled"
    staged_exe, health = env_discovery.stage_mmvii_bundle(src_root, dest_dir=dest)
    assert staged_exe.is_file()
    assert health.complete
    assert health.has_resources and health.has_local_params and health.in_bin_dir
    assert (dest / "MMVII-RessourceDir" / "CameraDataBase.xml").is_file()
    assert (dest / "MMVII-LocalParameters" / "params.xml").is_file()
    lib_name = "libmmvii.dll" if os.name == "nt" else "libmmvii.dylib"
    assert (dest / "bin" / lib_name).is_file()


def test_health_warns_on_bare_binary(tmp_path):
    bare = tmp_path / ("MMVII.exe" if os.name == "nt" else "MMVII")
    bare.write_text("#!/bin/sh\n", encoding="utf-8")
    if os.name != "nt":
        bare.chmod(0o755)
    h = env_discovery.mmvii_install_health(bare)
    assert not h.complete
    assert any("bin/" in w for w in h.warnings)
    assert any("MMVII-RessourceDir" in w for w in h.warnings)


def test_resolve_bundled_and_auto_discovered(tmp_path, monkeypatch):
    store = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(mmvii, "_settings", lambda: store)
    monkeypatch.delenv("MMVII_BIN", raising=False)
    monkeypatch.setattr(mmvii.shutil, "which", lambda _: None)
    monkeypatch.setattr(mmvii, "_REPO_BIN", tmp_path / "absent")

    # 1. Auto-discovered common install path
    auto_root = tmp_path / "code" / "MMVII"
    auto_exe = _make_fake_mmvii_tree(auto_root)
    monkeypatch.setattr(mmvii, "_BUNDLED_BIN", tmp_path / "no-bundle")
    monkeypatch.setattr(mmvii, "_common_candidates", lambda **kw: [(auto_exe, "~/code/MMVII")])
    exe, src = mmvii.resolve_executable()
    assert Path(exe) == auto_exe.resolve()
    assert src == "auto-discovered (~/code/MMVII)"

    # 2. Bundled MMVII takes priority over PATH and common install paths
    bundle_root = tmp_path / "vendor" / "mmvii"
    staged_exe, _ = env_discovery.stage_mmvii_bundle(auto_root, dest_dir=bundle_root)
    monkeypatch.setattr(mmvii, "_BUNDLED_BIN", staged_exe)
    exe2, src2 = mmvii.resolve_executable()
    assert Path(exe2) == staged_exe.resolve()
    assert src2 == "bundled with Studio"


def test_cli_doctor_and_start_sh(tmp_path, capsys, monkeypatch):
    src_root = tmp_path / "my_mmvii"
    exe = _make_fake_mmvii_tree(src_root)
    monkeypatch.delenv("MMVII_BIN", raising=False)
    rc = cli.main(["--mmvii", str(src_root), "--doctor"])
    assert rc == 0
    out = capsys.readouterr().out
    assert str(exe.resolve()) in out
    assert "MMVII_BIN" in out
    assert "PROJ data:" in out

    # Test start.sh directly on POSIX (uses existing .venv without re-downloading)
    if os.name != "nt":
        repo_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [str(repo_root / "start.sh"), "--doctor"],
            cwd=repo_root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30,
        )
        assert proc.returncode == 0
        assert "MMVII Studio environment" in proc.stdout


def test_executable_dialog_and_env_check_gui(tmp_path, monkeypatch):
    from mmvii_studio.gui import main_window as gui
    from mmvii_studio.gui.mmvii_dialog import ExecutableDialog

    app = QApplication.instance() or QApplication([])
    store = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(mmvii, "_settings", lambda: store)
    monkeypatch.setattr(gui, "QSettings", lambda *a: store)
    monkeypatch.delenv("MMVII_BIN", raising=False)

    src_root = tmp_path / "mmvii_local"
    exe = _make_fake_mmvii_tree(src_root)
    monkeypatch.setattr(env_discovery, "common_mmvii_candidates", lambda **kw: [(exe, "local build")])
    monkeypatch.setattr(mmvii, "_common_candidates", lambda **kw: [(exe, "local build")])

    dlg = ExecutableDialog(store)
    assert dlg.detected.isEnabled()
    assert dlg.detected.count() >= 1
    dlg._use_detected()
    assert Path(dlg.path.text()) == exe.resolve()
    assert "Layout OK" in dlg.health_label.text()
    dlg.close()

    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda _p, title, text: shown.append((title, text)))
    win = gui.MainWindow()
    try:
        win.show_environment_check()
        assert shown and shown[0][0] == "Environment & Setup Check"
        assert str(exe.resolve()) in shown[0][1]
    finally:
        win.close()
        app.processEvents()
