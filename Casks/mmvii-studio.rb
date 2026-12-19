cask "mmvii-studio" do
  version "0.1.6"
  sha256 "6e0f9f04862005f228f42b91565bae35f97ccc0bc6ef08fba9e4f992f1725537"

  url "https://github.com/KevinGriffin-new/MMVII-studio/releases/download/v0.1.6/MMVII-Studio-0.1.6-macos-arm64.dmg"
  name "MMVII Studio"
  desc "Desktop photogrammetry front end for IGN MMVII"
  homepage "https://github.com/KevinGriffin-new/MMVII-studio"

  depends_on arch: :arm64

  app "MMVII Studio.app"

  zap trash: [
    "~/Library/Preferences/io.github.kevingriffin-new.mmvii-studio.plist",
    "~/Library/Saved Application State/io.github.kevingriffin-new.mmvii-studio.savedState",
  ]
end
