class Rtklib < Formula
  desc "RTKLIB-EX (rtklibexplorer demo5) GNSS PPK/RTK CLI tools (rnx2rtkp, convbin)"
  homepage "https://github.com/rtklibexplorer/RTKLIB"
  url "https://github.com/rtklibexplorer/RTKLIB/archive/refs/tags/v2.5.1.tar.gz"
  sha256 "ad8e56f64dd2b71e2eb8098c27925a65b027b161eae366cf5afb71402348d2e1"
  license "BSD-2-Clause"

  def install
    base_opts = "-DTRACE -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3"
    base_opts = "#{base_opts} -D_DARWIN_C_SOURCE" if OS.mac?

    cd "app/consapp/rnx2rtkp/gcc" do
      system "make", "CC=#{ENV.cc}", "OPTS=#{base_opts}", "LDLIBS=-lm"
      bin.install "rnx2rtkp"
    end

    cd "app/consapp/convbin/gcc" do
      system "make", "CC=#{ENV.cc}", "OPTIONS=#{base_opts}", "LDLIBS=-lm"
      bin.install "convbin"
    end
  end

  def caveats
    <<~EOS
      Installed rtklibexplorer RTKLIB-EX (demo5) CLI tools:
        rnx2rtkp  — RINEX post-processed kinematic (PPK) solver used by MMVII Studio
        convbin   — Raw GNSS receiver log to RINEX converter

      Verify MMVII Studio detects rnx2rtkp:
        mmvii-studio --doctor
    EOS
  end

  test do
    assert_match "usage: rnx2rtkp", shell_output("#{bin}/rnx2rtkp -? 2>&1", 1)
    assert_match "convbin", shell_output("#{bin}/convbin -h 2>&1")
  end
end
