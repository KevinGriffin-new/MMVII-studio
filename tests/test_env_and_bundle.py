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
    # CLI sets MMVII_BIN directly. Record even an absent key for teardown,
    # otherwise later native tests discover this temporary fake executable.
    monkeypatch.setenv("MMVII_BIN", "")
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


@pytest.mark.skipif(sys.platform == "win32",
                    reason="macOS dylib relocation fixture: Mach-O bytes, symlinks and "
                           "install_name_tool simulation; exercised on POSIX CI")
def test_relocate_macos_dylibs_and_portability(tmp_path, monkeypatch):
    """Verify recursive Mach-O dylib copying, @rpath resolution, install_name_tool calls, and portability check."""
    macho_bytes = b"\xcf\xfa\xed\xfe" + b"\x00" * 32  # MH_MAGIC_64

    # Simulated host libraries: /host/gdal/libgdal.35.dylib -> /host/proj/libproj.25.9.dylib (via @rpath)
    # and an alias symlink libproj.25.dylib -> libproj.25.9.dylib
    gdal_dir = tmp_path / "host_gdal"
    proj_dir = tmp_path / "host_proj"
    gdal_dir.mkdir()
    proj_dir.mkdir()

    libgdal = gdal_dir / "libgdal.35.dylib"
    libgdal.write_bytes(macho_bytes)
    libproj_real = proj_dir / "libproj.25.9.dylib"
    libproj_real.write_bytes(macho_bytes)
    libproj_real.chmod(0o444)  # verify read-only dylibs are made writable before install_name_tool
    libproj_link = proj_dir / "libproj.25.dylib"
    libproj_link.symlink_to(libproj_real.name)

    src_bin_dir = tmp_path / "src_mmvii" / "bin"
    src_bin_dir.mkdir(parents=True)
    src_exe = src_bin_dir / "MMVII"
    src_exe.write_bytes(macho_bytes)
    src_exe.chmod(0o755)

    bundle_root = tmp_path / "bundle"
    (bundle_root / "bin").mkdir(parents=True)
    dst_exe = bundle_root / "bin" / "MMVII"
    dst_exe.write_bytes(macho_bytes)
    dst_exe.chmod(0o755)

    # Track live fake Mach-O metadata so verify_macos_bundle_portable reflects rewrites
    deps_by_path: dict[str, list[str]] = {
        str(src_exe): [
            str(libgdal),
            str(libproj_real),
            "/usr/lib/libSystem.B.dylib",
        ],
        str(dst_exe): [
            str(libgdal),
            str(libproj_real),
            "/usr/lib/libSystem.B.dylib",
        ],
        str(libgdal): [
            "@rpath/libproj.25.dylib",
            "/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation",
        ],
        str(libproj_real): [
            "/usr/lib/libsqlite3.dylib",
        ],
    }
    ids_by_path: dict[str, str] = {
        str(libgdal): str(libgdal),
        str(libproj_real): str(libproj_real),
    }
    rpaths_by_path: dict[str, list[str]] = {
        str(src_exe): [str(proj_dir), str(gdal_dir)],
        str(dst_exe): [str(proj_dir), str(gdal_dir)],
    }

    def fake_otool(args):
        flag, target = args[0], args[1]
        p = Path(target)
        # Resolve bundled copies back to their source metadata if not yet rewritten
        if flag == "-D":
            lib_id = ids_by_path.get(target, "")
            return f"{target}:\n{lib_id}\n" if lib_id else f"{target}:\n"
        if flag == "-L":
            lib_id = ids_by_path.get(target, "")
            lines = [f"{target}:"]
            if lib_id:
                lines.append(f"\t{lib_id} (compatibility version 1.0.0, current version 1.0.0)")
            for d in deps_by_path.get(target, deps_by_path.get(str(p.resolve()), [])):
                lines.append(f"\t{d} (compatibility version 1.0.0, current version 1.0.0)")
            return "\n".join(lines) + "\n"
        if flag == "-l":
            lines = []
            for rp in rpaths_by_path.get(target, []):
                lines.extend(["Load command 99", "          cmd LC_RPATH", f"         path {rp} (offset 12)"])
            return "\n".join(lines) + "\n"
        raise AssertionError(f"Unexpected otool args: {args}")

    int_calls: list[list[str]] = []
    signed: list[str] = []

    def fake_int(args, *, check=True):
        int_calls.append(list(args))
        target = args[-1]
        if target not in deps_by_path:
            # Seed bundled dylib's dependency list from original library
            name = Path(target).name
            if name == "libgdal.35.dylib":
                deps_by_path[target] = list(deps_by_path[str(libgdal)])
            elif name.startswith("libproj"):
                deps_by_path[target] = list(deps_by_path[str(libproj_real)])
        if args[0] == "-id":
            ids_by_path[target] = args[1]
        elif args[0] == "-change":
            old_ref, new_ref = args[1], args[2]
            deps_by_path[target] = [new_ref if d == old_ref else d for d in deps_by_path.get(target, [])]
        elif args[0] == "-delete_rpath":
            rp = args[1]
            rpaths_by_path[target] = [r for r in rpaths_by_path.get(target, []) if r != rp]
        return 0

    monkeypatch.setattr(env_discovery, "_run_otool", fake_otool)
    monkeypatch.setattr(env_discovery, "_run_install_name_tool", fake_int)
    monkeypatch.setattr(env_discovery, "_run_adhoc_codesign", lambda p: signed.append(str(p)))

    copied = env_discovery.relocate_macos_dylibs(bundle_root, [(src_exe, dst_exe)])
    copied_names = {p.name for p in copied}
    assert "libgdal.35.dylib" in copied_names
    assert "libproj.25.9.dylib" in copied_names
    # libproj.25.dylib points to the same resolved file as libproj.25.9.dylib -> symlinked, not duplicated
    alias = bundle_root / "lib" / "libproj.25.dylib"
    assert alias.is_symlink()
    assert os.readlink(alias) == "libproj.25.9.dylib"

    # Verify executable and dylib load paths were rewritten cleanly
    assert any(c[:3] == ["-change", str(libgdal), "@loader_path/../lib/libgdal.35.dylib"] for c in int_calls)
    assert any(c[:3] == ["-change", "@rpath/libproj.25.dylib", "@loader_path/libproj.25.dylib"] for c in int_calls)
    assert any(c[:2] == ["-id", "@loader_path/libgdal.35.dylib"] for c in int_calls)
    assert any(c[:2] == ["-delete_rpath", str(proj_dir)] for c in int_calls)
    assert str(dst_exe) in signed

    # Portability verification must report zero external non-system references
    assert env_discovery.verify_macos_bundle_portable(bundle_root) == []


def test_stage_rtklib_bundle_and_discovery(tmp_path, monkeypatch):
    from mmvii_studio import rtklib

    src_dir = tmp_path / "rtklib_src"
    src_dir.mkdir()
    rnx_name = "rnx2rtkp.exe" if os.name == "nt" else "rnx2rtkp"
    conv_name = "convbin.exe" if os.name == "nt" else "convbin"
    src_rnx = src_dir / rnx_name
    src_conv = src_dir / conv_name
    for p in (src_rnx, src_conv):
        p.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
        if os.name != "nt":
            p.chmod(0o755)

    bundle_dir = tmp_path / "vendor_rtklib"
    staged_rnx, staged_bins = env_discovery.stage_rtklib_bundle(src_rnx, dest_dir=bundle_dir, relocate_dylibs=False)
    assert staged_rnx == bundle_dir / "bin" / rnx_name
    assert staged_rnx.is_file()
    assert (bundle_dir / "bin" / conv_name).is_file()
    assert len(staged_bins) == 2

    monkeypatch.delenv("RNX2RTKP", raising=False)
    monkeypatch.setattr(rtklib.shutil, "which", lambda _: None)
    monkeypatch.setattr(env_discovery, "BUNDLED_RTKLIB_DIR", bundle_dir)
    assert rtklib.find_rnx2rtkp() == str(staged_rnx)


def test_mmvii_run_job_propagates_proj_data(tmp_path, monkeypatch):
    """MMVII subprocess inherits pyproj PROJ_DATA/PROJ_LIB when not already set in os.environ."""
    if os.name == "nt":
        pytest.skip("POSIX shell probe script")

    fake_mmvii = tmp_path / "bin" / "MMVII"
    fake_mmvii.parent.mkdir(parents=True)
    fake_mmvii.write_text("#!/bin/sh\necho PROJ_DATA=$PROJ_DATA\necho PROJ_LIB=$PROJ_LIB\necho PROJ_NETWORK=$PROJ_NETWORK\n", encoding="utf-8")
    fake_mmvii.chmod(0o755)

    monkeypatch.delenv("PROJ_DATA", raising=False)
    monkeypatch.delenv("PROJ_LIB", raising=False)

    res = mmvii.run_job([], tmp_path, timeout=10, exe=str(fake_mmvii))
    assert "PROJ_NETWORK=OFF" in res.output
    assert "PROJ_DATA=/" in res.output
    assert "PROJ_LIB=/" in res.output


def test_stage_mmvii_bundle_preserves_prerelocated_lib_when_no_relocate(tmp_path):
    src_root = tmp_path / "cached_relocated"
    _make_fake_mmvii_tree(src_root, with_resources=True, with_lib=False)
    lib_dir = src_root / "lib"
    lib_dir.mkdir()
    real_lib = lib_dir / "libproj.25.9.dylib"
    real_lib.write_bytes(b"fake-relocated-dylib")
    if os.name != "nt":
        (lib_dir / "libproj.25.dylib").symlink_to(real_lib.name)

    dest = tmp_path / "vendor_mmvii"
    staged_exe, health = env_discovery.stage_mmvii_bundle(src_root, dest_dir=dest, relocate_dylibs=False)
    assert staged_exe.is_file() and health.complete
    assert (dest / "lib" / "libproj.25.9.dylib").read_bytes() == b"fake-relocated-dylib"
    if os.name != "nt":
        link = dest / "lib" / "libproj.25.dylib"
        assert link.is_symlink() and os.readlink(link) == real_lib.name


