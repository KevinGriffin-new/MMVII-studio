cask "mmvii-studio" do
  version "0.1.5"
  sha256 "94cc090c26add71b9152b3578cf6939c64713870e63800049d1c4c69cd66f53a"

  url "https://github.com/KevinGriffin-new/MMVII-studio/releases/download/v0.1.5/MMVII-Studio-0.1.5-macos-arm64.dmg"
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
