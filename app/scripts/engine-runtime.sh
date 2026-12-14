#!/bin/bash
# Builds the relocatable Python runtime that ships inside Silica.app: python-build-standalone CPython with the engine
# and the dependencies pinned by engine/uv.lock for chat, embeddings, rerank, vision, speech to text and text to
# speech (no image generation), trimmed, scrubbed of build paths and precompiled to hash-based bytecode.
#
# Usage: engine-runtime.sh <output-dir>      result: <output-dir>/python (bin/python3.13, lib/, runtime.json)
#
# Nothing is signed here (scripts/bundle.sh signs the result in place). Every step fails the script on error.
# Run again with the same <output-dir>: the previous <output-dir>/python and <output-dir>/work are replaced.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$ROOT/.." && pwd)"
ENGINE="$REPO/engine"
TOOL="$ROOT/scripts/engine_runtime/tool.py"
PRUNE_LIST="$ROOT/Packaging/engine-prune.txt"

fail() { echo "engine-runtime.sh: $*" >&2; exit 1; }
step() { echo "engine-runtime: $*"; }

OUT="${1:?usage: engine-runtime.sh <output-dir>}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/Packaging/engine-runtime.env"
[ -n "${ENGINE_PYTHON_VERSION:-}" ] && [ -n "${ENGINE_EXTRAS:-}" ] || fail "Packaging/engine-runtime.env is incomplete"
for tool in uv ditto rsync shasum; do command -v "$tool" >/dev/null || fail "required tool not found: $tool"; done
[ -f "$ENGINE/pyproject.toml" ] && [ -f "$ENGINE/uv.lock" ] || fail "no engine project at $ENGINE"
[ "$(uname -m)" = arm64 ] || fail "the runtime is built on Apple silicon only"

# Nothing the script runs may leave bytecode behind: it would carry build paths and a timestamp the seal cannot hold.
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
RUNTIME="$OUT/python"
WORK="$OUT/work"
rm -rf "$RUNTIME" "$WORK"
mkdir -p "$WORK"

step "fetching CPython $ENGINE_PYTHON_VERSION"
uv python install "$ENGINE_PYTHON_VERSION" >/dev/null
BASE_BIN="$(uv python find --managed-python "$ENGINE_PYTHON_VERSION")"
BASE="$(cd "$(dirname "$BASE_BIN")/.." && pwd -P)"
[ -x "$BASE/bin/python3.13" ] || fail "unexpected layout of the managed Python: $BASE"
ditto "$BASE" "$RUNTIME"
PY="$RUNTIME/bin/python3.13"
# The copy is ours to modify; uv marks its own installs as externally managed.
find "$RUNTIME/lib/python3.13" -maxdepth 1 -name EXTERNALLY-MANAGED -delete

step "exporting the locked requirements (extras: $ENGINE_EXTRAS)"
EXPORT_ARGS=(--frozen --no-dev --no-emit-project --format requirements-txt --no-header)
for extra in $ENGINE_EXTRAS; do EXPORT_ARGS+=(--extra "$extra"); done
# `dist NAME` lines of the prune list: those distributions are never downloaded, built or installed.
if [ -f "$PRUNE_LIST" ]; then
    while read -r kind name _; do
        [ "$kind" = dist ] && EXPORT_ARGS+=(--no-emit-package "$name")
    done < <(sed 's/#.*//' "$PRUNE_LIST")
fi
(cd "$ENGINE" && uv export "${EXPORT_ARGS[@]}") > "$WORK/requirements.txt"
LOCK_SHA="$(shasum -a 256 "$ENGINE/uv.lock" | cut -d' ' -f1)"

step "installing the pinned dependencies"
PIP=(uv pip install --python "$PY" --no-config --link-mode=copy --quiet)
"${PIP[@]}" --require-hashes --no-deps -r "$WORK/requirements.txt"

step "installing the engine (non-editable, from a copy of engine/)"
mkdir -p "$WORK/engine"
rsync -a --exclude __pycache__ --exclude '*.pyc' "$ENGINE/pyproject.toml" "$ENGINE/src" "$WORK/engine/"
[ ! -f "$ENGINE/README.md" ] || cp "$ENGINE/README.md" "$WORK/engine/"
"${PIP[@]}" --no-deps "$WORK/engine"

step "removing what the engine does not use at run time"
LIB="$RUNTIME/lib/python3.13"
SP="$LIB/site-packages"
PLACEHOLDER_LIB="/silica/engine-runtime/lib/python3.13"
drop() { for p in "$@"; do [ ! -e "$p" ] || find "$p" -depth -delete; done; }
# Console scripts have absolute shebangs; the gateway runs `python -m silica_engine`.
find "$RUNTIME/bin" -mindepth 1 ! -name python3.13 ! -name python3 ! -name python -delete
drop "$RUNTIME/include" "$RUNTIME/share" "$RUNTIME/lib/pkgconfig"
find "$RUNTIME" -name '*.a' -delete
for d in itcl4.2.4 tcl8 tcl8.6 thread2.8.9 tk8.6; do drop "$RUNTIME/lib/$d"; done
for d in test idlelib tkinter turtledemo ensurepip lib2to3 config-3.13-darwin; do drop "$LIB/$d"; done
find "$LIB" -maxdepth 1 -name 'turtle.py' -delete
find "$LIB/lib-dynload" -name '_tkinter*' -delete
for d in pip setuptools pkg_resources _distutils_hack wheel; do drop "$SP/$d"; done
find "$SP" -maxdepth 1 \( -name 'pip-*.dist-info' -o -name 'setuptools-*.dist-info' -o -name 'wheel-*.dist-info' \
    -o -name 'distutils-precedence.pth' \) -exec find {} -depth -delete \;
find "$SP" -depth -type d -name tests -prune -exec find {} -depth -delete \;
find "$SP" -path '*/numpy/_core/include' -prune -exec find {} -depth -delete \;
# The shared library names itself by an absolute path of the machine it was fetched on.
install_name_tool -id "@executable_path/../lib/libpython3.13.dylib" "$RUNTIME/lib/libpython3.13.dylib"
find "$RUNTIME" -name '*.pyc' -delete
find "$RUNTIME" -depth -type d -name __pycache__ -empty -delete

if [ -s "$PRUNE_LIST" ]; then
    step "dropping the packages listed in Packaging/engine-prune.txt"
    "$PY" -I "$TOOL" prune "$RUNTIME" "$PRUNE_LIST"
fi
find "$RUNTIME" -depth -type d -empty -delete

step "removing build-host paths"
"$PY" -I "$TOOL" scrub "$RUNTIME" "$BASE"
step "writing runtime.json"
"$PY" -I "$TOOL" manifest "$RUNTIME" "$LOCK_SHA" "$ENGINE_EXTRAS"

step "precompiling to hash-based bytecode"
# co_filename of every code object is rewritten to a placeholder prefix: the real location is not known here.
"$PY" -I -W ignore -m compileall -q -f -j 0 --invalidation-mode unchecked-hash -s "$LIB" -p "$PLACEHOLDER_LIB" "$LIB"
# SILICA_AUDIT_EXTRA_PATHS: optional, space-separated extra paths (for example a volume that holds your
# sources or caches) that must not appear in the runtime. Unquoted on purpose: it is split into words.
# shellcheck disable=SC2086
if "$PY" -I "$TOOL" audit "$RUNTIME" "$BASE" "$REPO" "$WORK" "$HOME" ${SILICA_AUDIT_EXTRA_PATHS:-} >"$WORK/path-audit.txt"; then
    :
else
    echo "engine-runtime.sh: build paths are still present in:" >&2
    cat "$WORK/path-audit.txt" >&2
    exit 1
fi

"$PY" -I "$TOOL" leftovers "$RUNTIME" || fail "the runtime still holds files that must not ship (listed above)"

step "checking that the runtime starts and imports the engine"
"$PY" -I -c "import silica_engine, mlx.core, mlx_lm, mlx_vlm, mlx_audio, pywhispercpp, faster_whisper"
if "$PY" -I "$TOOL" leftovers "$RUNTIME" >/dev/null; then :; else fail "importing changed the runtime"; fi
rm -rf "$WORK"
step "done: $RUNTIME ($(du -sh "$RUNTIME" | cut -f1))"
