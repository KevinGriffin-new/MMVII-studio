cask "mmvii-studio" do
  version "0.2.0"
  sha256 "c8eb97d5578319693108d37061473c7ec32f97acd4c6fa374cced4823616ff9c"

  url "https://github.com/KevinGriffin-new/MMVII-studio/releases/download/v0.2.0/MMVII-Studio-0.2.0-macos-arm64.dmg"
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
