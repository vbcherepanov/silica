#!/bin/bash
# Builds the arm64 release binary and assembles Silica.app in app/build/ (or the directory given as $1).
#
# Without SILICA_SIGN_IDENTITY: ad-hoc signature with the hardened runtime and the entitlements file, no timestamp
# (works offline; a copy that was downloaded or transferred may need a Gatekeeper confirmation).
# With SILICA_SIGN_IDENTITY ("Developer ID Application: ..."): Developer ID signature, secure timestamp, hardened
# runtime, nested code first. Notarisation is done by scripts/release.sh.
# SILICA_GATEWAY_BINARY: path of a built `silica` gateway that is copied into Contents/Resources and signed. Without
# it a build with the engine uses ../gateway/bin/silica; with --no-engine the gateway is left out.
#
# Usage: bundle.sh [--no-engine] [output-dir]
#   Default: the app carries the Python engine runtime in Contents/Resources/engine (scripts/engine-runtime.sh builds it
#   from engine/uv.lock; about 0.8 GB). --no-engine builds the small app that needs a Python set in Settings > Server.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WITH_ENGINE=1
OUT_ARG=""
fail() { echo "bundle.sh: $*" >&2; exit 1; }
for arg in "$@"; do
    case "$arg" in
    --no-engine) WITH_ENGINE=0 ;;
    -*) fail "unknown option: $arg" ;;
    *) [ -z "$OUT_ARG" ] || fail "more than one output directory given"; OUT_ARG="$arg" ;;
    esac
done
OUT="${OUT_ARG:-$ROOT/build}"
APP="$OUT/Silica.app"
ENTITLEMENTS="$ROOT/Packaging/Silica.entitlements"
ENGINE_DIR="$APP/Contents/Resources/engine"
STARTED_AT=$SECONDS

# shellcheck disable=SC1091
source "$ROOT/Packaging/version.env"
[ -n "${SILICA_VERSION:-}" ] && [ -n "${SILICA_BUILD:-}" ] || fail "Packaging/version.env must define SILICA_VERSION and SILICA_BUILD"

if [ -n "${SILICA_SIGN_IDENTITY:-}" ]; then
    SIGN=(codesign --force --timestamp --options runtime --sign "$SILICA_SIGN_IDENTITY")
    MODE="Developer ID ($SILICA_SIGN_IDENTITY)"
else
    SIGN=(codesign --force --timestamp=none --options runtime --sign -)
    MODE="ad-hoc"
fi
GATEWAY="${SILICA_GATEWAY_BINARY:-}"
if [ -z "$GATEWAY" ] && [ "$WITH_ENGINE" = 1 ]; then
    GATEWAY="$ROOT/../gateway/bin/silica"
    [ -x "$GATEWAY" ] || fail "no gateway binary: build gateway/bin/silica or set SILICA_GATEWAY_BINARY (or use --no-engine)"
fi
if [ -n "$GATEWAY" ]; then
    SILICA_GATEWAY_BINARY="$GATEWAY"
    [ -x "$SILICA_GATEWAY_BINARY" ] || fail "SILICA_GATEWAY_BINARY is not an executable file: $SILICA_GATEWAY_BINARY"
    lipo -archs "$SILICA_GATEWAY_BINARY" | grep -qw arm64 || fail "the gateway binary has no arm64 slice"
fi

# Signs every Mach-O file of the engine runtime (about 40 to 400, in parallel; each is independent of the others), then
# proves that every one carries a valid signature with the hardened runtime flag, and in a Developer ID build also a
# Developer ID authority and a secure timestamp. Any failure stops the build.
sign_engine_runtime() {
    local list jobs file
    list="$(mktemp "$OUT/macho.XXXXXX")"
    PYTHONDONTWRITEBYTECODE=1 "$ENGINE_DIR/python/bin/python3.13" -I "$ROOT/scripts/engine_runtime/tool.py" macho "$ENGINE_DIR/python" > "$list"
    [ -s "$list" ] || fail "no Mach-O files found in the engine runtime"
    jobs="$(sysctl -n hw.ncpu)"
    echo "Signing $(tr -cd '\0' < "$list" | wc -c | tr -d ' ') Mach-O files of the engine runtime..."
    xargs -0 -n 8 -P "$jobs" "${SIGN[@]}" < "$list" || fail "signing the engine runtime failed"
    if [ -z "${SILICA_SIGN_IDENTITY:-}" ]; then
        # Ad-hoc signatures have no team, so library validation would refuse every library of the interpreter.
        "${SIGN[@]}" --entitlements "$ROOT/Packaging/EngineRuntime.adhoc.entitlements" "$ENGINE_DIR/python/bin/python3.13" \
            || fail "signing the interpreter failed"
    fi
    xargs -0 -n 1 -P "$jobs" codesign --verify --strict < "$list" || fail "a Mach-O file of the engine runtime does not verify"
    while IFS= read -r -d '' file; do
        details="$(codesign -d --verbose=4 "$file" 2>&1)" || fail "cannot read the signature of $file"
        case "$details" in *"flags="*"runtime"*) ;; *) fail "no hardened runtime flag on $file" ;; esac
        if [ -n "${SILICA_SIGN_IDENTITY:-}" ]; then
            case "$details" in *"Authority=Developer ID Application"*) ;; *) fail "not signed by a Developer ID on $file" ;; esac
            case "$details" in *"Timestamp="*) ;; *) fail "no secure timestamp on $file" ;; esac
        fi
    done < "$list"
    rm -f "$list"
}

# Runs the signed runtime from inside the bundle the way the app does (no bytecode written) and checks that the bundle
# still verifies and that nothing was created in it.
smoke_test_engine_runtime() {
    local py="$ENGINE_DIR/python/bin/python3.13" before after
    before="$(mktemp "$OUT/listing.XXXXXX")"
    after="$(mktemp "$OUT/listing.XXXXXX")"
    (cd "$APP" && find . -print | LC_ALL=C sort) > "$before"
    PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 "$py" -I -c \
        "import silica_engine, mlx.core, mlx_lm, mlx_vlm, mlx_audio, pywhispercpp, faster_whisper; print('engine runtime OK, mlx', mlx.core.__name__)" \
        || fail "the engine runtime does not start from inside the signed bundle"
    (cd "$APP" && find . -print | LC_ALL=C sort) > "$after"
    diff "$before" "$after" > /dev/null || fail "running the engine runtime created files inside the bundle"
    rm -f "$before" "$after"
    codesign --verify --deep --strict "$APP" || fail "the bundle seal broke after running the engine runtime"
}

cd "$ROOT"
if [ "$WITH_ENGINE" = 1 ]; then
    # Built first: a failure here must not leave a half-assembled app behind.
    ENGINE_BUILD="$OUT/engine-build"
    "$ROOT/scripts/engine-runtime.sh" "$ENGINE_BUILD"
fi
# MLX runs on Apple silicon only, so the app is arm64-only; a universal build would ship an x86_64 half that cannot work.
swift build -c release --arch arm64 --product SilicaApp
BIN_DIR="$(swift build -c release --arch arm64 --product SilicaApp --show-bin-path)"
BIN="$BIN_DIR/SilicaApp"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN" "$APP/Contents/MacOS/SilicaApp"
# Resource bundle of SilicaKit (string catalog compiled to one .strings and .stringsdict per language).
KIT_BUNDLE="$BIN_DIR/Silica_SilicaKit.bundle"
LANGUAGES="en ru de es fr ja pt-BR zh-Hans"
test -d "$KIT_BUNDLE" || fail "missing $KIT_BUNDLE"
cp -R "$KIT_BUNDLE" "$APP/Contents/Resources/"
# SwiftUI looks literals up in the main bundle, so the same localisations are placed there too.
for lproj in "$KIT_BUNDLE"/Contents/Resources/*.lproj; do
    cp -R "$lproj" "$APP/Contents/Resources/"
done
for lang in $LANGUAGES; do
    test -d "$APP/Contents/Resources/$lang.lproj" || fail "the string catalog was not compiled for $lang"
    cp "$ROOT/Packaging/$lang.lproj/InfoPlist.strings" "$APP/Contents/Resources/$lang.lproj/InfoPlist.strings"
done
test -f "$ROOT/Packaging/AppIcon.icns" || fail "missing Packaging/AppIcon.icns (regenerate with: swift scripts/make-icon.swift)"
cp "$ROOT/Packaging/AppIcon.icns" "$APP/Contents/Resources/AppIcon.icns"
cp "$ROOT/Packaging/Info.plist" "$APP/Contents/Info.plist"
/usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString $SILICA_VERSION" "$APP/Contents/Info.plist"
/usr/libexec/PlistBuddy -c "Set :CFBundleVersion $SILICA_BUILD" "$APP/Contents/Info.plist"
printf 'APPL????' > "$APP/Contents/PkgInfo"
plutil -lint "$APP/Contents/Info.plist" >/dev/null
for lang in $LANGUAGES; do plutil -lint "$APP/Contents/Resources/$lang.lproj/InfoPlist.strings" >/dev/null; done

if [ -n "${SILICA_GATEWAY_BINARY:-}" ]; then
    cp "$SILICA_GATEWAY_BINARY" "$APP/Contents/Resources/silica"
    # The child keeps its own identity; it needs the hardened runtime and a timestamp to be notarised.
    "${SIGN[@]}" "$APP/Contents/Resources/silica"
fi

if [ "$WITH_ENGINE" = 1 ]; then
    # Contents/Resources, not Frameworks or Helpers: see RELEASE.md. Everything below is data except the Mach-O files,
    # which are signed one by one here; the app seal then covers every file of the tree by hash.
    ditto "$ENGINE_BUILD/python" "$ENGINE_DIR/python"
    rm -rf "$ENGINE_BUILD"
    sign_engine_runtime
fi
# Inside out: nested bundle, then the app with its entitlements.
"${SIGN[@]}" "$APP/Contents/Resources/Silica_SilicaKit.bundle"
"${SIGN[@]}" --entitlements "$ENTITLEMENTS" "$APP"
codesign --verify --deep --strict --verbose=1 "$APP"
if [ "$WITH_ENGINE" = 1 ]; then smoke_test_engine_runtime; fi

SIZE="$(du -sh "$APP" | cut -f1)"
echo "Built $APP $SILICA_VERSION ($SILICA_BUILD), arm64, $SIZE, $([ "$WITH_ENGINE" = 1 ] && echo "with engine runtime" || echo "without engine runtime"), signed: $MODE, $((SECONDS - STARTED_AT)) s"
