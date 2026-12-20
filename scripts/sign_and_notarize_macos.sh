#!/usr/bin/env bash
# Sign, package (.dmg), notarize, and staple MMVII Studio.app on macOS.
#
# Signing & notarization flow adapted from KevinGriffin-new/music-chop:
#   - Uses the exact same GitHub Actions secret names:
#       MACOS_CERT_P12       base64-encoded Developer ID Application .p12
#       MACOS_CERT_PASSWORD  password for that .p12
#       APPLE_ID             Apple Developer account email
#       APPLE_APP_PASSWORD   app-specific password for notarytool
#       APPLE_TEAM_ID        Apple Developer Team ID
#   - Also supports local macOS runs with DEVELOPER_ID + NOTARY_PROFILE (no .p12 needed),
#     and optional App Store Connect API Key (APPLE_API_KEY_P8_BASE64 / _ID / _ISSUER_ID).
#   - Matches ALL Mach-O binaries under Contents/ by file type (not extension) so
#     extensionless executables and Qt plugins are never missed by notarization.
#   - Captures the notarytool submission ID, waits up to NOTARY_TIMEOUT (default 45m),
#     and ALWAYS prints the full Apple notary log so any rejection pinpoints the exact file.
#   - Set REQUIRE_SIGNING=true (used on v* tag releases) to fail fast instead of
#     silently falling back to ad-hoc signing.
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

# Support both music-chop secret names (primary) and legacy aliases
CERT_P12_B64="${MACOS_CERT_P12:-${APPLE_CERT_P12_BASE64:-}}"
CERT_PASS="${MACOS_CERT_PASSWORD:-${APPLE_CERT_PASSWORD:-}}"
APP_PASS="${APPLE_APP_PASSWORD:-${APPLE_APP_SPECIFIC_PASSWORD:-}}"
REQUIRE_SIGNING="${REQUIRE_SIGNING:-false}"

TMP_WORK="$(mktemp -d "${TMPDIR:-/tmp}/mmvii-sign.XXXXXX")"
KEYCHAIN_PATH=""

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

decode_b64_env_to_file() {
  local env_name="$1"
  local out_file="$2"
  python3 - "$env_name" "$out_file" <<'PY'
import base64, os, re, sys
name, out_path = sys.argv[1], sys.argv[2]
raw = os.environ.get(name, "")
# Strip whitespace/newlines and accidental surrounding quotes from pasted secrets
cleaned = re.sub(r"\s+", "", raw).strip("\"'")
if not cleaned:
    sys.stderr.write(f"::error::{name} is empty after stripping whitespace.\n")
    sys.exit(1)
# Normalize missing '=' padding
pad = (-len(cleaned)) % 4
if pad:
    cleaned += "=" * pad
try:
    data = base64.b64decode(cleaned, validate=True)
except Exception as exc:
    bad = sorted({ch for ch in cleaned if ch not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/="})
    sys.stderr.write(
        f"::error::{name} is not valid base64 ({exc}; length={len(cleaned)}, "
        f"unexpected_char_count={len(bad)}). Re-encode with: base64 -i cert.p12 | tr -d '\\n' | pbcopy\n"
    )
    sys.exit(1)
with open(out_path, "wb") as fp:
    fp.write(data)
PY
}

# ── 1. Resolve Developer ID signing identity ────────────────────────────────
if [ -n "${DEVELOPER_ID:-}" ] && [ -z "$CERT_P12_B64" ]; then
  # Local macOS developer run using an already-installed login keychain identity
  SIGN_MODE="developer-id"
  IDENTITY="$DEVELOPER_ID"
  CODESIGN_EXTRA=(--options runtime --timestamp)
  echo "==> Using local Developer ID identity: $IDENTITY"
elif [ -n "$CERT_P12_B64" ]; then
  if [ -z "$CERT_PASS" ]; then
    echo "::error::MACOS_CERT_P12 is set but MACOS_CERT_PASSWORD is empty." >&2
    exit 1
  fi

  SIGN_MODE="developer-id"
  KEYCHAIN_PATH="$TMP_WORK/build.keychain-db"
  KEYCHAIN_PASS="$(uuidgen 2>/dev/null || openssl rand -hex 24)"
  CERT_P12="$TMP_WORK/cert.p12"

  CERT_P12_B64="$CERT_P12_B64" decode_b64_env_to_file CERT_P12_B64 "$CERT_P12"

  security create-keychain -p "$KEYCHAIN_PASS" "$KEYCHAIN_PATH"
  security set-keychain-settings -lut 21600 "$KEYCHAIN_PATH"
  security unlock-keychain -p "$KEYCHAIN_PASS" "$KEYCHAIN_PATH"
  security import "$CERT_P12" \
    -k "$KEYCHAIN_PATH" \
    -P "$CERT_PASS" \
    -T /usr/bin/codesign
  rm -f "$CERT_P12"
  # Allow codesign to use the key non-interactively
  security set-key-partition-list \
    -S apple-tool:,apple:,codesign: \
    -s -k "$KEYCHAIN_PASS" "$KEYCHAIN_PATH" >/dev/null

  # Prepend our throwaway keychain to the user search list
  EXISTING_KEYCHAINS=()
  while IFS= read -r kc; do
    kc="${kc//\"/}"
    kc="${kc#"${kc%%[![:space:]]*}"}"
    [ -n "$kc" ] && EXISTING_KEYCHAINS+=("$kc")
  done < <(security list-keychains -d user)
  security list-keychains -d user -s "$KEYCHAIN_PATH" "${EXISTING_KEYCHAINS[@]}"

  if [ -n "${DEVELOPER_ID:-${APPLE_SIGNING_IDENTITY:-}}" ]; then
    IDENTITY="${DEVELOPER_ID:-$APPLE_SIGNING_IDENTITY}"
  else
    IDENTITY="$(security find-identity -v -p codesigning "$KEYCHAIN_PATH" \
      | awk -F'"' '/Developer ID Application:/ { print $2; exit }')"
    if [ -z "$IDENTITY" ]; then
      echo "::error::No 'Developer ID Application' identity found after importing MACOS_CERT_P12." >&2
      security find-identity -v -p codesigning "$KEYCHAIN_PATH" >&2 || true
      exit 1
    fi
  fi

  echo "==> Signing as: $IDENTITY"
  CODESIGN_EXTRA=(--options runtime --timestamp --keychain "$KEYCHAIN_PATH")
else
  if [ "$REQUIRE_SIGNING" = "true" ]; then
    echo "::error::REQUIRE_SIGNING=true but MACOS_CERT_P12 (or local DEVELOPER_ID) is not set — refusing to ship an unsigned release." >&2
    exit 1
  fi
  echo "==> MACOS_CERT_P12 not set — using ad-hoc signing (dry-run / local use only)."
fi

# ── 2. Codesign inside-out (all Mach-O files by type, frameworks, then .app) ─
if [ "$SIGN_MODE" = "developer-id" ]; then
  echo "==> codesign (Developer ID, hardened runtime)"
  # Match Mach-O binaries by *type*, not extension, deepest paths first, so
  # extensionless executables (e.g. bundled MMVII/Qt helpers) are never missed.
  while IFS= read -r f; do
    if file -b "$f" | grep -q "Mach-O"; then
      codesign --force --sign "$IDENTITY" "${CODESIGN_EXTRA[@]}" "$f"
    fi
  done < <(find "$APP_PATH/Contents" -type f | awk '{ print length($0), $0 }' | sort -rn | cut -d' ' -f2-)

  # Sign nested .framework and .app bundles deepest first
  while IFS= read -r bundle; do
    codesign --force --sign "$IDENTITY" "${CODESIGN_EXTRA[@]}" "$bundle"
  done < <(find "$APP_PATH/Contents" -type d \( -name "*.framework" -o -name "*.app" \) \
           | awk '{ print length($0), $0 }' | sort -rn | cut -d' ' -f2-)

  # Sign top-level .app bundle with hardened-runtime Python/Qt entitlements
  codesign --force --sign "$IDENTITY" --entitlements "$ENTITLEMENTS" \
    "${CODESIGN_EXTRA[@]}" "$APP_PATH"
  codesign --verify --deep --strict --verbose=2 "$APP_PATH"
else
  echo "==> codesign (ad-hoc)"
  codesign --force --deep --sign - "$APP_PATH"
fi

# ── 3. Build compressed DMG (drag-to-Applications) & sign container ─────────
mkdir -p "$(dirname "$OUT_DMG")"
rm -f "$OUT_DMG"
DMG_STAGE="$TMP_WORK/dmg_stage"
mkdir -p "$DMG_STAGE"
cp -R "$APP_PATH" "$DMG_STAGE/"
ln -s /Applications "$DMG_STAGE/Applications"

VOL_NAME="$(basename "$APP_PATH" .app)"
echo "==> dmg: $OUT_DMG (volume: $VOL_NAME)"
hdiutil create \
  -volname "$VOL_NAME" \
  -srcfolder "$DMG_STAGE" \
  -fs HFS+ \
  -ov -format UDZO \
  "$OUT_DMG" >/dev/null

# Sign the DMG container itself BEFORE notarization so `spctl -t open` blesses it
if [ "$SIGN_MODE" = "developer-id" ]; then
  echo "==> codesign dmg (container)"
  DMG_SIGN_ARGS=(--force --sign "$IDENTITY" --timestamp)
  if [ -n "$KEYCHAIN_PATH" ]; then
    DMG_SIGN_ARGS+=(--keychain "$KEYCHAIN_PATH")
  fi
  codesign "${DMG_SIGN_ARGS[@]}" "$OUT_DMG"
  codesign --verify --verbose=2 "$OUT_DMG"
fi

# ── 4. Notarize + print full notary log + staple both DMG and .app ──────────
TEAM_ID="${APPLE_TEAM_ID:-}"
if [ -z "$TEAM_ID" ] && [[ "$IDENTITY" =~ \(([A-Z0-9]{10})\)$ ]]; then
  TEAM_ID="${BASH_REMATCH[1]}"
  echo "==> Auto-detected Apple Team ID from signing identity: $TEAM_ID"
fi

NOTARY_ARGS=()
if [ "$SIGN_MODE" = "developer-id" ]; then
  if [ -n "${NOTARY_PROFILE:-}" ]; then
    NOTARY_ARGS=(--keychain-profile "$NOTARY_PROFILE")
  elif [ -n "${APPLE_ID:-}" ] && [ -n "$APP_PASS" ] && [ -n "$TEAM_ID" ]; then
    NOTARY_ARGS=(--apple-id "$APPLE_ID" --password "$APP_PASS" --team-id "$TEAM_ID")
  elif [ -n "${APPLE_API_KEY_P8_BASE64:-}" ] && [ -n "${APPLE_API_KEY_ID:-}" ] && [ -n "${APPLE_API_ISSUER_ID:-}" ]; then
    API_KEY_FILE="$TMP_WORK/AuthKey_${APPLE_API_KEY_ID}.p8"
    decode_b64_env_to_file APPLE_API_KEY_P8_BASE64 "$API_KEY_FILE"
    NOTARY_ARGS=(--key "$API_KEY_FILE" --key-id "$APPLE_API_KEY_ID" --issuer "$APPLE_API_ISSUER_ID")
  elif [ "$REQUIRE_SIGNING" = "true" ]; then
    echo "::error::REQUIRE_SIGNING=true but notarization credentials (APPLE_ID + APPLE_APP_PASSWORD + APPLE_TEAM_ID, or APPLE_API_KEY_*) are missing." >&2
    exit 1
  fi
fi

NOTARIZED="false"
if [ "${#NOTARY_ARGS[@]}" -gt 0 ]; then
  echo "==> notarize: submitting $OUT_DMG"
  SUB_JSON="$(xcrun notarytool submit "$OUT_DMG" "${NOTARY_ARGS[@]}" --output-format json)"
  SUB_ID="$(printf '%s' "$SUB_JSON" | plutil -extract id raw -o - -)"
  echo "    submission id: $SUB_ID"

  echo "==> waiting for verdict (timeout ${NOTARY_TIMEOUT:-45m})"
  xcrun notarytool wait "$SUB_ID" "${NOTARY_ARGS[@]}" --timeout "${NOTARY_TIMEOUT:-45m}" || true

  SUB_STATUS="$(xcrun notarytool info "$SUB_ID" "${NOTARY_ARGS[@]}" --output-format json \
    | plutil -extract status raw -o - -)"
  echo "    status: $SUB_STATUS"

  echo "==> notary log ($SUB_ID)"
  xcrun notarytool log "$SUB_ID" "${NOTARY_ARGS[@]}" \
    || echo "    (log not available yet — submission still In Progress)"

  if [ "$SUB_STATUS" = "Accepted" ]; then
    xcrun stapler staple "$OUT_DMG"
    xcrun stapler staple "$APP_PATH"
    xcrun stapler validate "$OUT_DMG"
    spctl -a -vvv "$APP_PATH" || true
    spctl --assess --type open --context context:primary-signature -vv "$OUT_DMG" || true
    NOTARIZED="true"
    echo "==> notarized + stapled"
  else
    {
      echo "::error::notarization status='$SUB_STATUS' (not Accepted). See the notary log above."
      echo "If status is 'In Progress', pick the verdict up later with:"
      echo "  xcrun notarytool wait $SUB_ID ..."
    } >&2
    exit 1
  fi
else
  echo "==> skip notarize (set APPLE_ID + APPLE_APP_PASSWORD + APPLE_TEAM_ID to enable)"
fi

echo "==> done: $OUT_DMG (mode=$SIGN_MODE, notarized=$NOTARIZED)"
