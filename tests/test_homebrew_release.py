"""Tests for Homebrew release wheelhouse packaging, formula generation, and CLI --version."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from mmvii_studio import __main__ as studio_main

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import build_homebrew_formula as hb  # noqa: E402
import package_wheelhouse as pw  # noqa: E402


def test_cli_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        studio_main.main(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "mmvii-studio" in out
    assert pw.read_pyproject_version(ROOT) in out


def test_version_normalization():
    assert pw.normalize_version("v0.1.0") == "0.1.0"
    assert pw.normalize_version("V1.2.3rc1") == "1.2.3rc1"
    assert pw.normalize_version("0.2.0.post1") == "0.2.0.post1"
    for bad in ("", "v", "not-a-version", "0.1.0; rm -rf /"):
        with pytest.raises(ValueError):
            pw.normalize_version(bad)


def test_package_wheelhouse_no_deps_and_formula_generation(tmp_path):
    dist = tmp_path / "dist"
    orig_pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")

    # Package a stamped version without dirtying the repo
    tar_path, digest = pw.package_wheelhouse(
        repo_root=ROOT,
        out_dir=dist,
        version="v0.2.0rc1",
        platform_tag="macos-arm64",
        no_deps=True,
    )
    assert (ROOT / "pyproject.toml").read_text(encoding="utf-8") == orig_pyproject
    assert tar_path.name == "mmvii-studio-0.2.0rc1-macos-arm64.tar.gz"
    assert (dist / f"{tar_path.name}.sha256").read_text(encoding="utf-8").startswith(digest)

    with tarfile.open(tar_path, "r:gz") as tf:
        names = tf.getnames()
        assert "mmvii-studio-0.2.0rc1/MANIFEST.json" in names
        assert "mmvii-studio-0.2.0rc1/LICENSE.md" in names
        assert any(
            n.startswith("mmvii-studio-0.2.0rc1/wheels/mmvii_studio-0.2.0rc1-") and n.endswith(".whl")
            for n in names
        )
        manifest = json.loads(tf.extractfile("mmvii-studio-0.2.0rc1/MANIFEST.json").read().decode("utf-8"))
        assert manifest["version"] == "0.2.0rc1"
        assert manifest["platform"] == "macos-arm64"

    # Drop a synthetic linux-x86_64 tarball and macOS DMG to test Formula + Cask together
    lin_tar = dist / "mmvii-studio-0.2.0rc1-linux-x86_64.tar.gz"
    shutil.copy2(tar_path, lin_tar)
    dmg_path = dist / "MMVII-Studio-0.2.0rc1-macos-arm64.dmg"
    dmg_path.write_bytes(b"synthetic-dmg-payload-for-sha256-test")
    dmg_digest = hb.sha256_file(dmg_path)

    rb_release = tmp_path / "release" / "mmvii-studio.rb"
    cask_release = tmp_path / "release" / "mmvii-studio-cask.rb"
    sums_path = tmp_path / "release" / "SHA256SUMS.txt"
    rc = hb.main([
        "--version", "v0.2.0rc1",
        "--repo", "KevinGriffin-new/MMVII-studio",
        "--from-dist-dir", str(dist),
        "--url-mode", "release",
        "--out", str(rb_release),
        "--cask-out", str(cask_release),
        "--sha256sums-out", str(sums_path),
    ])
    assert rc == 0
    rb_text = rb_release.read_text(encoding="utf-8")
    assert "class MmviiStudio < Formula" in rb_text
    assert 'version "0.2.0rc1"' in rb_text
    assert 'license "CECILL-B"' in rb_text
    assert "on_macos do" in rb_text and "on_arm do" in rb_text
    assert "on_linux do" in rb_text and "on_intel do" in rb_text
    assert "https://github.com/KevinGriffin-new/MMVII-studio/releases/download/v0.2.0rc1/mmvii-studio-0.2.0rc1-macos-arm64.tar.gz" in rb_text
    assert "https://github.com/KevinGriffin-new/MMVII-studio/releases/download/v0.2.0rc1/mmvii-studio-0.2.0rc1-linux-x86_64.tar.gz" in rb_text
    assert digest in rb_text
    assert 'depends_on "python@3.12"' in rb_text
    assert 'system pip3, "--python", libexec/"bin/python",' in rb_text
    assert rb_text.index('"--python"') < rb_text.index('"install"')
    assert '"--no-index"' in rb_text
    assert 'mmvii-studio --doctor' in rb_text

    cask_text = cask_release.read_text(encoding="utf-8")
    assert 'cask "mmvii-studio" do' in cask_text
    assert 'app "MMVII Studio.app"' in cask_text
    assert dmg_digest in cask_text
    assert "MMVII-Studio-0.2.0rc1-macos-arm64.dmg" in cask_text

    sums_lines = sums_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(sums_lines) == 3
    assert any(dmg_digest in ln and "MMVII-Studio-0.2.0rc1-macos-arm64.dmg" in ln for ln in sums_lines)

    # Local smoke-test mode uses file:// URIs
    rb_local = tmp_path / "smoke" / "mmvii-studio.rb"
    cask_local = tmp_path / "smoke" / "mmvii-studio-cask.rb"
    rc2 = hb.main([
        "--version", "0.2.0rc1",
        "--from-dist-dir", str(dist),
        "--url-mode", "local",
        "--out", str(rb_local),
        "--cask-out", str(cask_local),
    ])
    assert rc2 == 0
    assert "file://" in rb_local.read_text(encoding="utf-8")
    assert "file://" in cask_local.read_text(encoding="utf-8")

    # Validate Ruby syntax whenever ruby is installed on the host/CI runner
    if shutil.which("ruby"):
        for f in (rb_release, cask_release, rb_local, cask_local):
            proc = subprocess.run(["ruby", "-c", str(f)], capture_output=True, text=True)
            assert proc.returncode == 0, proc.stderr


def test_formula_validation_errors():
    with pytest.raises(ValueError):
        hb.render_formula(version="0.1.0", artifacts=[])
    with pytest.raises(ValueError):
        hb.render_formula(
            version="0.1.0",
            artifacts=[hb.PlatformArtifact("macos-arm64", "https://example.com/a.tar.gz", "bad-sha")],
        )
    with pytest.raises(ValueError):
        hb.render_formula(
            version="0.1.0",
            artifacts=[hb.PlatformArtifact("solaris-sparc", "https://example.com/a.tar.gz", "0" * 64)],
        )
    with pytest.raises(ValueError):
        hb.render_cask(version="0.1.0", dmg_url="https://example.com/a.dmg", dmg_sha256="short")


@pytest.mark.skipif(sys.platform == "win32",
                    reason="bash syntax check of macOS release scripts; POSIX CI runs it")
def test_macos_signing_assets_and_release_workflow():
    import plistlib

    ent_path = ROOT / "packaging" / "macos" / "entitlements.plist"
    assert ent_path.is_file()
    ent = plistlib.loads(ent_path.read_bytes())
    assert ent["com.apple.security.cs.allow-unsigned-executable-memory"] is True
    assert ent["com.apple.security.cs.disable-library-validation"] is True

    sign_sh = ROOT / "scripts" / "sign_and_notarize_macos.sh"
    assert sign_sh.is_file()
    sign_text = sign_sh.read_text(encoding="utf-8")
    assert "notarytool log" in sign_text
    assert "REQUIRE_SIGNING" in sign_text
    assert "-fs HFS+" in sign_text
    if shutil.which("bash"):
        proc = subprocess.run(["bash", "-n", str(sign_sh)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr

    wf = ROOT / ".github" / "workflows" / "release.yml"
    assert wf.is_file()
    text = wf.read_text(encoding="utf-8")
    for required in (
        "package_wheelhouse.py",
        "build_homebrew_formula.py",
        "sign_and_notarize_macos.sh",
        "MACOS_CERT_P12",
        "MACOS_CERT_PASSWORD",
        "APPLE_ID",
        "APPLE_APP_PASSWORD",
        "APPLE_TEAM_ID",
        "REQUIRE_SIGNING",
        "brew trust local/mmvii",
        "brew install --formula local/mmvii/mmvii-studio",
        "brew test local/mmvii/mmvii-studio",
        "mmvii-studio.rb",
        "mmvii-studio-cask.rb",
        "Casks/mmvii-studio.rb",
        "SHA256SUMS.txt",
        "macos-latest",
    ):
        assert required in text


def test_rtklib_formula_and_pyproject_license():
    import re
    import tomllib

    # Verify PEP 639 SPDX string license in pyproject.toml (no deprecated table)
    pyproj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproj["project"]["license"] == "CECILL-B"
    assert "LICENSE.md" in pyproj["project"]["license-files"]

    # Verify Formula/rtklib.rb
    rtk_rb = ROOT / "Formula" / "rtklib.rb"
    assert rtk_rb.is_file()
    txt = rtk_rb.read_text(encoding="utf-8")
    assert "class Rtklib < Formula" in txt
    assert "https://github.com/rtklibexplorer/RTKLIB/archive/refs/tags/v2.5.1.tar.gz" in txt
    assert re.search(r'sha256 "[0-9a-f]{64}"', txt)
    assert "-D_DARWIN_C_SOURCE" in txt
    assert 'bin.install "rnx2rtkp"' in txt
    assert 'bin.install "convbin"' in txt
    if shutil.which("ruby"):
        proc = subprocess.run(["ruby", "-c", str(rtk_rb)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr


@pytest.mark.skipif(sys.platform == "win32",
                    reason="bash syntax check of macOS bundle scripts; POSIX CI runs it")
def test_dual_arch_cask_and_macos_intel_assets(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    arm_dmg = dist / "MMVII-Studio-0.2.0-macos-arm64.dmg"
    x64_dmg = dist / "MMVII-Studio-0.2.0-macos-x86_64.dmg"
    arm_dmg.write_bytes(b"arm64-dmg-payload")
    x64_dmg.write_bytes(b"x86_64-dmg-payload")
    arm_sha = hb.sha256_file(arm_dmg)
    x64_sha = hb.sha256_file(x64_dmg)

    cask_out = tmp_path / "Casks" / "mmvii-studio.rb"
    sums_out = tmp_path / "SHA256SUMS.txt"
    rc = hb.main([
        "--version", "0.2.0",
        "--from-dist-dir", str(dist),
        "--url-mode", "release",
        "--cask-out", str(cask_out),
        "--sha256sums-out", str(sums_out),
    ])
    assert rc == 0
    cask_text = cask_out.read_text(encoding="utf-8")
    assert 'arch arm: "arm64", intel: "x86_64"' in cask_text
    assert f'sha256 arm:   "{arm_sha}",' in cask_text
    assert f'       intel: "{x64_sha}"' in cask_text
    assert 'MMVII-Studio-0.2.0-macos-#{arch}.dmg' in cask_text
    assert "depends_on arch:" not in cask_text
    if shutil.which("ruby"):
        proc = subprocess.run(["ruby", "-c", str(cask_out)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr

    sums_text = sums_out.read_text(encoding="utf-8")
    assert arm_sha in sums_text and x64_sha in sums_text

    # Verify macOS 11 constraints, bundle builder script, and Intel build guide exist and are valid
    constraints = ROOT / "packaging" / "macos" / "constraints-macos11.txt"
    assert constraints.is_file()
    ctext = constraints.read_text(encoding="utf-8")
    assert "PySide6-Essentials>=6.5,<6.8" in ctext
    assert "vtk<9.4" in ctext
    assert "pyproj>=3.6,<3.8" in ctext

    bundle_sh = ROOT / "scripts" / "build_macos_bundle.sh"
    assert bundle_sh.is_file()
    if shutil.which("bash"):
        proc = subprocess.run(["bash", "-n", str(bundle_sh)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr

    guide = ROOT / "docs" / "BUILD-macos-intel.md"
    assert guide.is_file()
    gtext = guide.read_text(encoding="utf-8")
    assert "constraints-macos11.txt" in gtext
    assert "GDAL_ENABLE_DRIVER_JPEG=ON" in gtext
    assert "build_macos_bundle.sh" in gtext


@pytest.mark.skipif(sys.platform == "win32",
                    reason="bash syntax check of macOS bundled-deps script; POSIX CI runs it")
def test_allinone_ci_bundling_and_notices():
    notices = ROOT / "THIRD_PARTY_LICENSES.txt"
    assert notices.is_file()
    ntext = notices.read_text(encoding="utf-8")
    for item in ("CeCILL-B", "RTKLIB-EX", "GDAL", "PROJ", "Xerces-C++", "libE57Format", "LGPL-3.0"):
        assert item in ntext

    deps_sh = ROOT / "scripts" / "build_bundled_deps_macos.sh"
    assert deps_sh.is_file()
    dtext = deps_sh.read_text(encoding="utf-8")
    assert "bundle_mmvii.py" in dtext
    assert "--verify" in dtext
    if shutil.which("bash"):
        proc = subprocess.run(["bash", "-n", str(deps_sh)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr

    wf_text = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "build_bundled_deps_macos.sh" in wf_text
    assert "bundled with Studio, ready" in wf_text
    assert "vendor/rtklib/bin/rnx2rtkp" in wf_text


def test_mmvii_pin_single_source_and_release_hardening():
    import re

    ref_file = ROOT / "packaging" / "mmvii-ref.txt"
    assert ref_file.is_file()
    pin = ref_file.read_text(encoding="utf-8").strip()
    assert re.fullmatch(r"[0-9a-f]{40}", pin)

    for script_name in ("build_bundled_deps_macos.sh", "build_bundled_deps_windows.sh"):
        script = ROOT / "scripts" / script_name
        assert script.is_file()
        txt = script.read_text(encoding="utf-8")
        assert "packaging/mmvii-ref.txt" in txt
        assert pin not in txt, f"{script_name} must read packaging/mmvii-ref.txt rather than hardcode the SHA"
        assert "|| true" not in txt.split("rev-parse HEAD")[0], f"{script_name} must fail closed on git fetch/checkout"
        if sys.platform != "win32" and shutil.which("bash"):
            proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            assert proc.returncode == 0, proc.stderr

    for wf_name in ("release.yml", "probe-windows-mmvii.yml"):
        wf_text = (ROOT / ".github" / "workflows" / wf_name).read_text(encoding="utf-8")
        assert "packaging/mmvii-ref.txt" in wf_text
        assert pin[:12] not in wf_text, f"{wf_name} cache keys should hash packaging/mmvii-ref.txt instead of hardcoding the SHA"
        assert "auto-update-conda: false" in wf_text


def test_package_wheelhouse_excludes_staged_vendor_binaries(tmp_path):
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    for fname in ("pyproject.toml", "LICENSE.md", "README.md"):
        shutil.copy2(ROOT / fname, fake_repo / fname)
    shutil.copytree(
        ROOT / "mmvii_studio",
        fake_repo / "mmvii_studio",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "vendor"),
    )
    # Simulate a staged Windows native engine inside mmvii_studio/vendor/
    vendor_exe = fake_repo / "mmvii_studio" / "vendor" / "mmvii" / "bin" / "MMVII.exe"
    vendor_exe.parent.mkdir(parents=True)
    vendor_exe.write_bytes(b"MZ-fake-native-binary")

    staged = pw._stage_source_copy(fake_repo, tmp_path / "staged", "0.2.1")
    assert not (staged / "mmvii_studio" / "vendor").exists()




