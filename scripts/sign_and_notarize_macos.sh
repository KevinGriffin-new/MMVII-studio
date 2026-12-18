#!/usr/bin/env bash
# Sign, package (.dmg), notarize, and staple MMVII Studio.app on macOS.
#
# Modes:
#   - Full Developer ID signing (when APPLE_CERT_P12_BASE64 and APPLE_CERT_PASSWORD are set):
#       1. Creates an isolated temporary keychain and imports the .p12 certificate.
#       2. Signs all nested binaries, .so/.dylib files, and frameworks inside-out with
#          Hardened Runtime (--options runtime --timestamp) and entitlements.plist.
#       3. Builds a compressed DMG with an /Applications drop link and signs the DMG.
#       4. If notarization credentials are set, submits to Apple notarytool (--wait),
#          staples the ticket, and verifies Gatekeeper (spctl) + codesign.
#       5. Always removes the temporary keychain and key files on exit (trap).
#   - Ad-hoc fallback (when APPLE_CERT_P12_BASE64 is unset, e.g. dry-run builds):
#       Signs with '-' (ad-hoc) and builds an unsigned-for-distribution DMG cleanly.
#
# Notarization credential options (either works):
#   Option A (Recommended — App Store Connect API Key):
#     APPLE_API_KEY_P8_BASE64, APPLE_API_KEY_ID, APPLE_API_ISSUER_ID
#   Option B (Apple ID + App-Specific Password):
#     APPLE_ID, APPLE_TEAM_ID, APPLE_APP_SPECIFIC_PASSWORD
#
# Usage:
#   scripts/sign_and_notarize_macos.sh <path/to/MMVII Studio.app> <out.dmg> [entitlements.plist]
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <path/to/App.app> <output.dmg> [entitlements.plist]" >&2
  exit 2
fi

APP_PATH="$1"
OUT_DMG="$2"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTITLEMENTS="${3:-$SCRIPT_DIR/../packaging/macos/entitlements.plist}"

if [ ! -d "$APP_PATH" ]; then
  echo "ERROR: App bundle not found: $APP_PATH" >&2
  exit 1
fi
if [ ! -f "$ENTITLEMENTS" ]; then
  echo "ERROR: Entitlements file not found: $ENTITLEMENTS" >&2
  exit 1
fi

TMP_WORK="$(mktemp -d "${TMPDIR:-/tmp}/mmvii-sign.XXXXXX")"
KEYCHAIN_PATH=""
KEYCHAIN_PASS=""

cleanup() {
  if [ -n "$KEYCHAIN_PATH" ] && [ -f "$KEYCHAIN_PATH" ]; then
    security delete-keychain "$KEYCHAIN_PATH" >/dev/null 2>&1 || true
  fi
  rm -rf "$TMP_WORK"
}
trap cleanup EXIT

SIGN_MODE="adhoc"
IDENTITY="-"
CODESIGN_EXTRA=()

if [ -n "${APPLE_CERT_P12_BASE64:-}" ]; then
  if [ -z "${APPLE_CERT_PASSWORD:-}" ]; then
    echo "ERROR: APPLE_CERT_P12_BASE64 is set but APPLE_CERT_PASSWORD is empty." >&2
    exit 1
  fi

  SIGN_MODE="developer-id"
  KEYCHAIN_PATH="$TMP_WORK/build.keychain-db"
  KEYCHAIN_PASS="$(openssl rand -hex 24)"
  CERT_P12="$TMP_WORK/dev_id.p12"

  echo "$APPLE_CERT_P12_BASE64" | base64 --decode > "$CERT_P12"

  security create-keychain -p "$KEYCHAIN_PASS" "$KEYCHAIN_PATH"
  security set-keychain-settings -lut 21600 "$KEYCHAIN_PATH"
  security unlock-keychain -p "$KEYCHAIN_PASS" "$KEYCHAIN_PATH"
  security import "$CERT_P12" \
    -P "$APPLE_CERT_PASSWORD" \
    -A -t cert -f pkcs12 \
    -k "$KEYCHAIN_PATH"
  security set-key-partition-list \
    -S apple-tool:,apple:,codesign: \
    -s -k "$KEYCHAIN_PASS" "$KEYCHAIN_PATH" >/dev/null
  # Prepend our temporary keychain to the search list while keeping system roots
  EXISTING_KEYCHAINS=()
  while IFS= read -r kc; do
    kc="${kc//\"/}"
    kc="${kc#"${kc%%[![:space:]]*}"}"
    [ -n "$kc" ] && EXISTING_KEYCHAINS+=("$kc")
  done < <(security list-keychains -d user)
  security list-keychains -d user -s "$KEYCHAIN_PATH" "${EXISTING_KEYCHAINS[@]}"

  if [ -n "${APPLE_SIGNING_IDENTITY:-}" ]; then
    IDENTITY="$APPLE_SIGNING_IDENTITY"
  else
    IDENTITY="$(security find-identity -v -p codesigning "$KEYCHAIN_PATH" \
      | awk -F'"' '/Developer ID Application:/ { print $2; exit }')"
    if [ -z "$IDENTITY" ]; then
      echo "ERROR: No 'Developer ID Application' identity found in imported .p12." >&2
      security find-identity -v -p codesigning "$KEYCHAIN_PATH" >&2 || true
      exit 1
    fi
  fi

  echo "Using signing identity: $IDENTITY"
  CODESIGN_EXTRA=(--options runtime --timestamp --keychain "$KEYCHAIN_PATH")
else
  echo "APPLE_CERT_P12_BASE64 not set — using ad-hoc signing (dry-run mode)."
fi

sign_item() {
  local target="$1"
  local use_entitlements="${2:-no}"
  if [ "$use_entitlements" = "yes" ]; then
    codesign --force --sign "$IDENTITY" --entitlements "$ENTITLEMENTS" \
      "${CODESIGN_EXTRA[@]}" "$target"
  else
    codesign --force --sign "$IDENTITY" "${CODESIGN_EXTRA[@]}" "$target"
  fi
}

echo "Signing nested Mach-O libraries and binaries inside $APP_PATH..."
# 1. Sign all Mach-O .so / .dylib / executables inside Contents (deepest paths first)
while IFS= read -r f; do
  if file -b "$f" | grep -q "Mach-O"; then
    sign_item "$f" "yes"
  fi
done < <(find "$APP_PATH/Contents" -type f \( -name "*.dylib" -o -name "*.so" -o -perm -111 \) | awk '{ print length($0), $0 }' | sort -rn | cut -d' ' -f2-)

# 2. Sign nested frameworks and nested .app bundles (deepest first)
while IFS= read -r bundle; do
  sign_item "$bundle" "yes"
done < <(find "$APP_PATH/Contents" -type d \( -name "*.framework" -o -name "*.app" \) | awk '{ print length($0), $0 }' | sort -rn | cut -d' ' -f2-)

# 3. Sign the top-level .app bundle itself
echo "Signing top-level app bundle: $APP_PATH"
sign_item "$APP_PATH" "yes"

echo "Verifying app bundle signature..."
codesign --verify --deep --strict --verbose=2 "$APP_PATH"

# 4. Create compressed DMG with /Applications drop link
mkdir -p "$(dirname "$OUT_DMG")"
rm -f "$OUT_DMG"
DMG_STAGE="$TMP_WORK/dmg_stage"
mkdir -p "$DMG_STAGE"
cp -R "$APP_PATH" "$DMG_STAGE/"
ln -s /Applications "$DMG_STAGE/Applications"

VOL_NAME="$(basename "$APP_PATH" .app)"
echo "Creating DMG: $OUT_DMG (volume: $VOL_NAME)..."
hdiutil create \
  -volname "$VOL_NAME" \
  -srcfolder "$DMG_STAGE" \
  -ov -format UDZO \
  "$OUT_DMG"

# 5. Sign the DMG
if [ "$SIGN_MODE" = "developer-id" ]; then
  echo "Signing DMG with Developer ID..."
  codesign --force --sign "$IDENTITY" --timestamp --keychain "$KEYCHAIN_PATH" "$OUT_DMG"
  codesign --verify --verbose=2 "$OUT_DMG"
fi

# 6. Notarize & staple when Developer ID + notarization credentials are configured
NOTARIZED="false"
if [ "$SIGN_MODE" = "developer-id" ]; then
  if [ -n "${APPLE_API_KEY_P8_BASE64:-}" ] && [ -n "${APPLE_API_KEY_ID:-}" ] && [ -n "${APPLE_API_ISSUER_ID:-}" ]; then
    API_KEY_FILE="$TMP_WORK/AuthKey_${APPLE_API_KEY_ID}.p8"
    echo "$APPLE_API_KEY_P8_BASE64" | base64 --decode > "$API_KEY_FILE"
    echo "Submitting DMG for Apple notarization (App Store Connect API Key)..."
    xcrun notarytool submit "$OUT_DMG" \
      --key "$API_KEY_FILE" \
      --key-id "$APPLE_API_KEY_ID" \
      --issuer "$APPLE_API_ISSUER_ID" \
      --wait
    NOTARIZED="true"
  elif [ -n "${APPLE_ID:-}" ] && [ -n "${APPLE_TEAM_ID:-}" ] && [ -n "${APPLE_APP_SPECIFIC_PASSWORD:-}" ]; then
    echo "Submitting DMG for Apple notarization (Apple ID)..."
    xcrun notarytool submit "$OUT_DMG" \
      --apple-id "$APPLE_ID" \
      --team-id "$APPLE_TEAM_ID" \
      --password "$APPLE_APP_SPECIFIC_PASSWORD" \
      --wait
    NOTARIZED="true"
  else
    echo "Signed with Developer ID (skipping notarization: no APPLE_API_KEY_* or APPLE_ID secrets set)."
  fi
fi

if [ "$NOTARIZED" = "true" ]; then
  echo "Stapling notarization ticket to DMG..."
  xcrun stapler staple "$OUT_DMG"
  xcrun stapler validate "$OUT_DMG"
  spctl --assess --type open --context context:primary-signature -vv "$OUT_DMG"
  echo "DMG signed, notarized, stapled, and Gatekeeper-verified."
fi

echo "Done: $OUT_DMG (mode=$SIGN_MODE, notarized=$NOTARIZED)"
