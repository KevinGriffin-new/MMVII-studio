#!/usr/bin/env python3
"""Generate a Homebrew Formula (`mmvii-studio.rb`) for MMVII Studio releases.

Supports both:
  1. Multi-platform GitHub Release formulas (`macos-arm64`, `macos-x86_64`,
     `linux-x86_64`, `linux-arm64`) using Homebrew's `on_macos` / `on_linux`
     + `on_arm` / `on_intel` blocks.
  2. Single-platform local `file://` formulas for live `brew install` CI smoke tests.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

KNOWN_PLATFORMS = ("macos-arm64", "macos-x86_64", "linux-x86_64", "linux-arm64")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


@dataclass(frozen=True)
class PlatformArtifact:
    platform: str  # macos-arm64 | macos-x86_64 | linux-x86_64 | linux-arm64
    url: str
    sha256: str
    filename: str = ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def release_download_url(repo: str, tag: str, filename: str) -> str:
    return f"https://github.com/{repo}/releases/download/{tag}/{filename}"


def _ruby_str(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def render_formula(
    *,
    version: str,
    artifacts: list[PlatformArtifact],
    repo: str = "KevinGriffin-new/MMVII-studio",
    python_formula: str = "python@3.12",
    python_bin: str = "python3.12",
    pip_bin: str = "pip3.12",
) -> str:
    """Render a valid, brew-audit-friendly Ruby Homebrew formula for MMVII Studio."""
    ver = version.lstrip("vV").strip()
    if not ver:
        raise ValueError("version must be non-empty")
    if not artifacts:
        raise ValueError("At least one platform artifact is required to render a Homebrew formula")

    by_plat: dict[str, PlatformArtifact] = {}
    for art in artifacts:
        if art.platform not in KNOWN_PLATFORMS:
            raise ValueError(f"Unsupported platform {art.platform!r}; expected one of {KNOWN_PLATFORMS}")
        if not _SHA256_RE.match(art.sha256):
            raise ValueError(f"Invalid SHA-256 digest for {art.platform}: {art.sha256!r}")
        by_plat[art.platform] = art

    lines: list[str] = [
        "class MmviiStudio < Formula",
        '  desc "Desktop photogrammetry front end for IGN MMVII"',
        f'  homepage "https://github.com/{_ruby_str(repo)}"',
        f'  version "{_ruby_str(ver)}"',
        '  license "CECILL-B"',
        "",
    ]

    if len(by_plat) == 1:
        only = next(iter(by_plat.values()))
        lines.append(f'  url "{_ruby_str(only.url)}"')
        lines.append(f'  sha256 "{only.sha256.lower()}"')
    else:
        mac_arm = by_plat.get("macos-arm64")
        mac_x64 = by_plat.get("macos-x86_64")
        if mac_arm or mac_x64:
            lines.append("  on_macos do")
            if mac_arm:
                lines.append("    on_arm do")
                lines.append(f'      url "{_ruby_str(mac_arm.url)}"')
                lines.append(f'      sha256 "{mac_arm.sha256.lower()}"')
                lines.append("    end")
            if mac_x64:
                lines.append("    on_intel do")
                lines.append(f'      url "{_ruby_str(mac_x64.url)}"')
                lines.append(f'      sha256 "{mac_x64.sha256.lower()}"')
                lines.append("    end")
            lines.append("  end")
            lines.append("")

        lin_x64 = by_plat.get("linux-x86_64")
        lin_arm = by_plat.get("linux-arm64")
        if lin_x64 or lin_arm:
            lines.append("  on_linux do")
            if lin_x64:
                lines.append("    on_intel do")
                lines.append(f'      url "{_ruby_str(lin_x64.url)}"')
                lines.append(f'      sha256 "{lin_x64.sha256.lower()}"')
                lines.append("    end")
            if lin_arm:
                lines.append("    on_arm do")
                lines.append(f'      url "{_ruby_str(lin_arm.url)}"')
                lines.append(f'      sha256 "{lin_arm.sha256.lower()}"')
                lines.append("    end")
            lines.append("  end")

    if lines[-1] != "":
        lines.append("")

    lines += [
        f'  depends_on "{_ruby_str(python_formula)}"',
        "",
        "  def install",
        f'    python3 = Formula["{_ruby_str(python_formula)}"].opt_bin/"{_ruby_str(python_bin)}"',
        f'    pip3 = Formula["{_ruby_str(python_formula)}"].opt_bin/"{_ruby_str(pip_bin)}"',
        "",
        '    system python3, "-m", "venv", "--without-pip", libexec',
        '    system pip3, "--python", libexec/"bin/python",',
        '           "install",',
        '           "--no-index",',
        '           "--no-build-isolation",',
        '           "--break-system-packages",',
        '           "--find-links", buildpath/"wheels",',
        '           "mmvii-studio==#{version}"',
        "",
        '    bin.install_symlink libexec/"bin/mmvii-studio"',
        '    bin.install_symlink libexec/"bin/mmvii-studio-mcp" if (libexec/"bin/mmvii-studio-mcp").exist?',
        "  end",
        "",
        "  def caveats",
        "    <<~EOS",
        "      Verify your MMVII, RTKLIB, Metashape, and PROJ setup with:",
        "        mmvii-studio --doctor",
        "",
        "      Launch MMVII Studio:",
        "        mmvii-studio [project-folder]",
        "",
        "      Point Studio at a local MMVII binary (or copy it into Studio's bundle):",
        "        mmvii-studio --mmvii /path/to/MMVII",
        "        mmvii-studio --bundle-mmvii /path/to/MMVII",
        "    EOS",
        "  end",
        "",
        "  test do",
        '    assert_match version.to_s, shell_output("#{bin}/mmvii-studio --version")',
        '    assert_match "MMVII", shell_output("#{bin}/mmvii-studio --doctor")',
        "  end",
        "end",
        "",
    ]
    return "\n".join(lines)


def render_cask(
    *,
    version: str,
    dmg_url: str,
    dmg_sha256: str,
    repo: str = "KevinGriffin-new/MMVII-studio",
    arch: str = "arm64",
) -> str:
    """Render a single-architecture Homebrew Cask (`Casks/mmvii-studio.rb`) for a macOS DMG."""
    ver = version.lstrip("vV").strip()
    if not ver:
        raise ValueError("version must be non-empty")
    if not _SHA256_RE.match(dmg_sha256):
        raise ValueError(f"Invalid SHA-256 digest for macOS DMG: {dmg_sha256!r}")
    arch_sym = ":arm64" if arch == "arm64" else ":intel"
    lines = [
        'cask "mmvii-studio" do',
        f'  version "{_ruby_str(ver)}"',
        f'  sha256 "{dmg_sha256.lower()}"',
        "",
        f'  url "{_ruby_str(dmg_url)}"',
        '  name "MMVII Studio"',
        '  desc "Desktop photogrammetry front end for IGN MMVII"',
        f'  homepage "https://github.com/{_ruby_str(repo)}"',
        "",
        f"  depends_on arch: {arch_sym}",
        "",
        '  app "MMVII Studio.app"',
        "",
        "  zap trash: [",
        '    "~/Library/Preferences/io.github.kevingriffin-new.mmvii-studio.plist",',
        '    "~/Library/Saved Application State/io.github.kevingriffin-new.mmvii-studio.savedState",',
        "  ]",
        "end",
        "",
    ]
    return "\n".join(lines)


def render_multiarch_cask(
    *,
    version: str,
    dmg_artifacts: list[PlatformArtifact],
    repo: str = "KevinGriffin-new/MMVII-studio",
) -> str:
    """Render a Homebrew Cask for one or both macOS architectures (arm64 and x86_64)."""
    by_plat = {a.platform: a for a in dmg_artifacts}
    arm = by_plat.get("macos-arm64")
    intel = by_plat.get("macos-x86_64")
    if not arm and not intel:
        raise ValueError("At least one macOS DMG artifact (macos-arm64 or macos-x86_64) is required")
    if arm and not intel:
        return render_cask(version=version, dmg_url=arm.url, dmg_sha256=arm.sha256, repo=repo, arch="arm64")
    if intel and not arm:
        return render_cask(version=version, dmg_url=intel.url, dmg_sha256=intel.sha256, repo=repo, arch="x86_64")

    assert arm is not None and intel is not None
    ver = version.lstrip("vV").strip()
    if not ver:
        raise ValueError("version must be non-empty")
    for art in (arm, intel):
        if not _SHA256_RE.match(art.sha256):
            raise ValueError(f"Invalid SHA-256 digest for {art.platform} DMG: {art.sha256!r}")

    if arm.url.endswith("-macos-arm64.dmg") and intel.url.endswith("-macos-x86_64.dmg"):
        arm_prefix = arm.url[: -len("-macos-arm64.dmg")]
        intel_prefix = intel.url[: -len("-macos-x86_64.dmg")]
        if arm_prefix == intel_prefix:
            url_template = f"{arm_prefix}-macos-#{{arch}}.dmg"
            lines = [
                'cask "mmvii-studio" do',
                '  arch arm: "arm64", intel: "x86_64"',
                "",
                f'  version "{_ruby_str(ver)}"',
                f'  sha256 arm:   "{arm.sha256.lower()}",',
                f'         intel: "{intel.sha256.lower()}"',
                "",
                f'  url "{_ruby_str(url_template)}"',
                '  name "MMVII Studio"',
                '  desc "Desktop photogrammetry front end for IGN MMVII"',
                f'  homepage "https://github.com/{_ruby_str(repo)}"',
                "",
                '  app "MMVII Studio.app"',
                "",
                "  zap trash: [",
                '    "~/Library/Preferences/io.github.kevingriffin-new.mmvii-studio.plist",',
                '    "~/Library/Saved Application State/io.github.kevingriffin-new.mmvii-studio.savedState",',
                "  ]",
                "end",
                "",
            ]
            return "\n".join(lines)

    # Distinct URL bases: use on_arm / on_intel blocks
    lines = [
        'cask "mmvii-studio" do',
        f'  version "{_ruby_str(ver)}"',
        "",
        "  on_arm do",
        f'    sha256 "{arm.sha256.lower()}"',
        f'    url "{_ruby_str(arm.url)}"',
        "  end",
        "  on_intel do",
        f'    sha256 "{intel.sha256.lower()}"',
        f'    url "{_ruby_str(intel.url)}"',
        "  end",
        "",
        '  name "MMVII Studio"',
        '  desc "Desktop photogrammetry front end for IGN MMVII"',
        f'  homepage "https://github.com/{_ruby_str(repo)}"',
        "",
        '  app "MMVII Studio.app"',
        "",
        "  zap trash: [",
        '    "~/Library/Preferences/io.github.kevingriffin-new.mmvii-studio.plist",',
        '    "~/Library/Saved Application State/io.github.kevingriffin-new.mmvii-studio.savedState",',
        "  ]",
        "end",
        "",
    ]
    return "\n".join(lines)


def discover_dist_artifacts(
    dist_dir: Path,
    *,
    version: str,
    repo: str,
    tag: str,
    url_mode: str = "release",
) -> list[PlatformArtifact]:
    """Scan ``dist_dir`` for ``mmvii-studio-<version>-<platform>.tar.gz`` tarballs."""
    ver = version.lstrip("vV").strip()
    dist_dir = Path(dist_dir).resolve()
    found: list[PlatformArtifact] = []
    for plat in KNOWN_PLATFORMS:
        fname = f"mmvii-studio-{ver}-{plat}.tar.gz"
        fpath = dist_dir / fname
        if not fpath.is_file():
            continue
        digest = sha256_file(fpath)
        if url_mode == "local":
            url = fpath.as_uri()
        elif url_mode == "release":
            url = release_download_url(repo, tag, fname)
        else:
            raise ValueError(f"Unknown url_mode {url_mode!r}; expected 'release' or 'local'")
        found.append(PlatformArtifact(platform=plat, url=url, sha256=digest, filename=fname))
    return found


def discover_dmg_artifacts(
    dist_dir: Path,
    *,
    version: str,
    repo: str,
    tag: str,
    url_mode: str = "release",
) -> list[PlatformArtifact]:
    """Look for ``MMVII-Studio-<version>-macos-{arm64,x86_64}.dmg`` in ``dist_dir``."""
    ver = version.lstrip("vV").strip()
    dist_dir = Path(dist_dir).resolve()
    found: list[PlatformArtifact] = []
    for plat in ("macos-arm64", "macos-x86_64"):
        fname = f"MMVII-Studio-{ver}-{plat}.dmg"
        fpath = dist_dir / fname
        if not fpath.is_file():
            continue
        digest = sha256_file(fpath)
        url = fpath.as_uri() if url_mode == "local" else release_download_url(repo, tag, fname)
        found.append(PlatformArtifact(platform=plat, url=url, sha256=digest, filename=fname))
    return found


def discover_dmg_artifact(
    dist_dir: Path,
    *,
    version: str,
    repo: str,
    tag: str,
    url_mode: str = "release",
) -> PlatformArtifact | None:
    """Backward-compatible single-DMG lookup (prefers macos-arm64)."""
    found = discover_dmg_artifacts(dist_dir, version=version, repo=repo, tag=tag, url_mode=url_mode)
    return found[0] if found else None


def write_sha256sums(artifacts: list[PlatformArtifact], out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{a.sha256.lower()}  {a.filename or Path(a.url).name}" for a in artifacts]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate Homebrew formula and optional cask for MMVII Studio.")
    ap.add_argument("--version", required=True, help="Release version (e.g. 0.1.0 or v0.1.0)")
    ap.add_argument("--repo", default="KevinGriffin-new/MMVII-studio", help="GitHub owner/repo")
    ap.add_argument("--tag", default=None, help="GitHub release tag (defaults to v<version>)")
    ap.add_argument("--from-dist-dir", type=Path, default=None,
                    help="Scan directory for mmvii-studio-<ver>-<platform>.tar.gz and macOS .dmg files")
    ap.add_argument("--url-mode", choices=("release", "local"), default="release",
                    help="'release' writes GitHub Release URLs; 'local' writes file:// URLs for CI smoke tests")
    ap.add_argument("--macos-arm64-sha256", default=None)
    ap.add_argument("--macos-arm64-url", default=None)
    ap.add_argument("--macos-x86_64-sha256", default=None)
    ap.add_argument("--macos-x86_64-url", default=None)
    ap.add_argument("--linux-x86_64-sha256", default=None)
    ap.add_argument("--linux-x86_64-url", default=None)
    ap.add_argument("--linux-arm64-sha256", default=None)
    ap.add_argument("--linux-arm64-url", default=None)
    ap.add_argument("--dmg-file", type=Path, default=None, help="Optional macOS arm64 .dmg file for Cask generation")
    ap.add_argument("--dmg-sha256", default=None, help="Optional macOS arm64 .dmg SHA-256 (overrides --dmg-file)")
    ap.add_argument("--dmg-url", default=None, help="Optional macOS arm64 .dmg URL")
    ap.add_argument("--dmg-x86-64-file", type=Path, default=None, help="Optional macOS x86_64 .dmg file for Cask generation")
    ap.add_argument("--dmg-x86-64-sha256", default=None, help="Optional macOS x86_64 .dmg SHA-256 (overrides --dmg-x86-64-file)")
    ap.add_argument("--dmg-x86-64-url", default=None, help="Optional macOS x86_64 .dmg URL")
    ap.add_argument("--out", type=Path, default=None, help="Output Formula .rb path (optional if only generating --cask-out)")
    ap.add_argument("--cask-out", type=Path, default=None, help="Optional Cask .rb output path")
    ap.add_argument("--sha256sums-out", type=Path, default=None, help="Optional SHA256SUMS.txt output path")
    args = ap.parse_args(argv)

    ver = args.version.lstrip("vV").strip()
    tag = args.tag or f"v{ver}"

    artifacts: list[PlatformArtifact] = []
    dmg_by_plat: dict[str, PlatformArtifact] = {}
    if args.from_dist_dir is not None:
        artifacts.extend(
            discover_dist_artifacts(args.from_dist_dir, version=ver, repo=args.repo, tag=tag, url_mode=args.url_mode)
        )
        for da in discover_dmg_artifacts(args.from_dist_dir, version=ver, repo=args.repo, tag=tag, url_mode=args.url_mode):
            dmg_by_plat[da.platform] = da

    manual_specs = (
        ("macos-arm64", args.macos_arm64_sha256, args.macos_arm64_url),
        ("macos-x86_64", args.macos_x86_64_sha256, args.macos_x86_64_url),
        ("linux-x86_64", args.linux_x86_64_sha256, args.linux_x86_64_url),
        ("linux-arm64", args.linux_arm64_sha256, args.linux_arm64_url),
    )
    for plat, sha, url in manual_specs:
        if sha:
            fname = f"mmvii-studio-{ver}-{plat}.tar.gz"
            artifacts.append(PlatformArtifact(
                platform=plat,
                url=url or release_download_url(args.repo, tag, fname),
                sha256=sha,
                filename=fname,
            ))

    dmg_manual_specs = (
        ("macos-arm64", args.dmg_sha256, args.dmg_file, args.dmg_url),
        ("macos-x86_64", args.dmg_x86_64_sha256, args.dmg_x86_64_file, args.dmg_x86_64_url),
    )
    for plat, sha, dfile, durl in dmg_manual_specs:
        if sha:
            fname = f"MMVII-Studio-{ver}-{plat}.dmg"
            dmg_by_plat[plat] = PlatformArtifact(
                platform=plat,
                url=durl or release_download_url(args.repo, tag, fname),
                sha256=sha,
                filename=fname,
            )
        elif dfile is not None and dfile.is_file():
            fpath = dfile.resolve()
            dmg_by_plat[plat] = PlatformArtifact(
                platform=plat,
                url=durl or (fpath.as_uri() if args.url_mode == "local"
                             else release_download_url(args.repo, tag, fpath.name)),
                sha256=sha256_file(fpath),
                filename=fpath.name,
            )

    dmg_arts = [dmg_by_plat[p] for p in ("macos-arm64", "macos-x86_64") if p in dmg_by_plat]

    if args.out is not None:
        if not artifacts:
            ap.error("No platform artifacts found. Pass --from-dist-dir or at least one --<platform>-sha256.")
        formula = render_formula(version=ver, artifacts=artifacts, repo=args.repo)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(formula, encoding="utf-8")
        print(f"Wrote Homebrew formula -> {args.out} ({len(artifacts)} platform(s))")
    elif args.cask_out is None:
        ap.error("Provide --out and/or --cask-out.")

    all_sums = list(artifacts) + dmg_arts
    if args.cask_out is not None and dmg_arts:
        cask = render_multiarch_cask(version=ver, dmg_artifacts=dmg_arts, repo=args.repo)
        args.cask_out.parent.mkdir(parents=True, exist_ok=True)
        args.cask_out.write_text(cask, encoding="utf-8")
        print(f"Wrote Homebrew cask -> {args.cask_out} ({len(dmg_arts)} arch(s))")

    if args.sha256sums_out is not None:
        write_sha256sums(all_sums, args.sha256sums_out)
        print(f"Wrote checksums -> {args.sha256sums_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
