#!/bin/bash
# Developer ID release: build, sign, notarise, staple, package a .dmg and verify it.
#
# Needs: SILICA_SIGN_IDENTITY  e.g. "Developer ID Application: Name (TEAMID)" (certificate in the login keychain)
#        SILICA_NOTARY_PROFILE name made once with `xcrun notarytool store-credentials`
# Optional: SILICA_GATEWAY_BINARY (see bundle.sh), output directory (default app/build/release).
# Usage: release.sh [--check] [--no-engine] [output-dir]
#   --check      only checks the variables, the tools and the certificate.
#   --no-engine  the small app without the Python runtime (see bundle.sh).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fail() { echo "release.sh: $*" >&2; exit 1; }
CHECK=0
WITH_ENGINE=1
OUT_ARG=""
for arg in "$@"; do
    case "$arg" in
    --check) CHECK=1 ;;
    --no-engine) WITH_ENGINE=0 ;;
    -*) fail "unknown option: $arg" ;;
    *) [ -z "$OUT_ARG" ] || fail "more than one output directory given"; OUT_ARG="$arg" ;;
    esac
done
OUT="${OUT_ARG:-$ROOT/build/release}"

[ -n "${SILICA_SIGN_IDENTITY:-}" ] || fail "SILICA_SIGN_IDENTITY is not set (e.g. \"Developer ID Application: Name (TEAMID)\")"
[ -n "${SILICA_NOTARY_PROFILE:-}" ] || fail "SILICA_NOTARY_PROFILE is not set (create it once: xcrun notarytool store-credentials NAME ...)"
for tool in swift codesign hdiutil ditto spctl security lipo; do
    command -v "$tool" >/dev/null || fail "required tool not found: $tool"
done
if [ "$WITH_ENGINE" = 1 ]; then
    for tool in uv rsync install_name_tool; do
        command -v "$tool" >/dev/null || fail "required tool not found (needed to build the engine runtime): $tool"
    done
fi
for sub in notarytool stapler; do
    xcrun --find "$sub" >/dev/null 2>&1 || fail "xcrun $sub not found (install Xcode or the command line tools)"
done
security find-identity -v -p codesigning | grep -qF "$SILICA_SIGN_IDENTITY" \
    || fail "no valid code-signing identity matches \"$SILICA_SIGN_IDENTITY\" in the keychain search list"
if [ "$CHECK" = 1 ]; then echo "release.sh: environment OK"; exit 0; fi

# shellcheck disable=SC1091
source "$ROOT/Packaging/version.env"
APP="$OUT/Silica.app"
ZIP="$OUT/Silica-$SILICA_VERSION-notarize.zip"
DMG="$OUT/Silica-$SILICA_VERSION.dmg"
mkdir -p "$OUT"
rm -f "$ZIP" "$DMG"

BUNDLE_ARGS=()
[ "$WITH_ENGINE" = 1 ] || BUNDLE_ARGS+=(--no-engine)
"$ROOT/scripts/bundle.sh" ${BUNDLE_ARGS[@]+"${BUNDLE_ARGS[@]}"} "$OUT"
# A release must not carry a development build of the gateway.
BUNDLED_GATEWAY="$APP/Contents/Resources/silica"
if [ -x "$BUNDLED_GATEWAY" ]; then
    GATEWAY_VERSION="$("$BUNDLED_GATEWAY" version)"
    [ "$GATEWAY_VERSION" = "$SILICA_VERSION" ] \
        || fail "the gateway in the app reports version \"$GATEWAY_VERSION\", not $SILICA_VERSION (build it with: make -C gateway build VERSION=$SILICA_VERSION)"
fi

echo "Notarising the app..."
ditto -c -k --keepParent "$APP" "$ZIP"
xcrun notarytool submit "$ZIP" --keychain-profile "$SILICA_NOTARY_PROFILE" --wait
xcrun stapler staple "$APP"
rm -f "$ZIP"

echo "Building the disk image..."
STAGE="$(mktemp -d "$OUT/dmg.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
ditto "$APP" "$STAGE/Silica.app"
ln -s /Applications "$STAGE/Applications"
# ULMO (lzma, macOS 10.15 and later; the app needs 14) makes a 0.9 GB app 404 MB, against 506 MB for UDZO and 446 MB for ULFO.
hdiutil create -volname "Silica $SILICA_VERSION" -srcfolder "$STAGE" -ov -format ULMO "$DMG" >/dev/null
codesign --force --timestamp --sign "$SILICA_SIGN_IDENTITY" "$DMG"

echo "Notarising the disk image..."
xcrun notarytool submit "$DMG" --keychain-profile "$SILICA_NOTARY_PROFILE" --wait
xcrun stapler staple "$DMG"

echo "Verifying..."
codesign --verify --deep --strict --verbose=2 "$APP"
spctl -a -vv -t exec "$APP"
spctl -a -vv -t open --context context:primary-signature "$DMG"
xcrun stapler validate "$APP"
xcrun stapler validate "$DMG"
echo "Release ready: $DMG"
