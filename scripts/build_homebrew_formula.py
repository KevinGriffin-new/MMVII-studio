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
        '    system pip3, "install",',
        '           "--python", libexec/"bin/python",',
        '           "--no-index",',
        '           "--no-build-isolation",',
        '           "--break-system-packages",',
        '           "--find-links", buildpath/"wheels",',
        '           "mmvii-studio==#{version}"',
        "",
        '    bin.install_symlink libexec/"bin/mmvii-studio"',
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


def write_sha256sums(artifacts: list[PlatformArtifact], out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{a.sha256.lower()}  {a.filename or Path(a.url).name}" for a in artifacts]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate Homebrew formula (mmvii-studio.rb) for MMVII Studio.")
    ap.add_argument("--version", required=True, help="Release version (e.g. 0.1.0 or v0.1.0)")
    ap.add_argument("--repo", default="KevinGriffin-new/MMVII-studio", help="GitHub owner/repo")
    ap.add_argument("--tag", default=None, help="GitHub release tag (defaults to v<version>)")
    ap.add_argument("--from-dist-dir", type=Path, default=None,
                    help="Scan directory for mmvii-studio-<ver>-<platform>.tar.gz files")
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
    ap.add_argument("--out", type=Path, required=True, help="Output .rb formula path")
    ap.add_argument("--sha256sums-out", type=Path, default=None, help="Optional SHA256SUMS.txt output path")
    args = ap.parse_args(argv)

    ver = args.version.lstrip("vV").strip()
    tag = args.tag or f"v{ver}"

    artifacts: list[PlatformArtifact] = []
    if args.from_dist_dir is not None:
        artifacts.extend(
            discover_dist_artifacts(args.from_dist_dir, version=ver, repo=args.repo, tag=tag, url_mode=args.url_mode)
        )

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

    if not artifacts:
        ap.error("No platform artifacts found. Pass --from-dist-dir or at least one --<platform>-sha256.")

    formula = render_formula(version=ver, artifacts=artifacts, repo=args.repo)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(formula, encoding="utf-8")
    print(f"Wrote Homebrew formula -> {args.out} ({len(artifacts)} platform(s))")

    if args.sha256sums_out is not None:
        write_sha256sums(artifacts, args.sha256sums_out)
        print(f"Wrote checksums -> {args.sha256sums_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
