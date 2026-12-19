class MmviiStudio < Formula
  desc "Desktop photogrammetry front end for IGN MMVII"
  homepage "https://github.com/KevinGriffin-new/MMVII-studio"
  version "0.1.6"
  license "CECILL-B"

  on_macos do
    on_arm do
      url "https://github.com/KevinGriffin-new/MMVII-studio/releases/download/v0.1.6/mmvii-studio-0.1.6-macos-arm64.tar.gz"
      sha256 "c19ab7118a49a4b0d2b02127015d932c648699d55846704ce7c9b054154aa1fa"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/KevinGriffin-new/MMVII-studio/releases/download/v0.1.6/mmvii-studio-0.1.6-linux-x86_64.tar.gz"
      sha256 "e90375a31baf7474f9aab67a1aec0471a5f4327360fe71dd32b47458c3a9b3d3"
    end
  end

  depends_on "python@3.12"

  def install
    python3 = Formula["python@3.12"].opt_bin/"python3.12"
    pip3 = Formula["python@3.12"].opt_bin/"pip3.12"

    system python3, "-m", "venv", "--without-pip", libexec
    system pip3, "--python", libexec/"bin/python",
           "install",
           "--no-index",
           "--no-build-isolation",
           "--break-system-packages",
           "--find-links", buildpath/"wheels",
           "mmvii-studio==#{version}"

    bin.install_symlink libexec/"bin/mmvii-studio"
    bin.install_symlink libexec/"bin/mmvii-studio-mcp" if (libexec/"bin/mmvii-studio-mcp").exist?
  end

  def caveats
    <<~EOS
      Verify your MMVII, RTKLIB, Metashape, and PROJ setup with:
        mmvii-studio --doctor

      Launch MMVII Studio:
        mmvii-studio [project-folder]

      Point Studio at a local MMVII binary (or copy it into Studio's bundle):
        mmvii-studio --mmvii /path/to/MMVII
        mmvii-studio --bundle-mmvii /path/to/MMVII
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/mmvii-studio --version")
    assert_match "MMVII", shell_output("#{bin}/mmvii-studio --doctor")
  end
end
