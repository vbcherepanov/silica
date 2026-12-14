#!/bin/bash
# Live check of a built Silica.app: runs the gateway and the Python runtime from inside the bundle, one model at a
# time, sends one short request per model kind and stops each gateway by its PID. Afterwards the code seal must still
# verify and no file may have appeared inside the bundle.
#
# Usage: verify-bundle.sh <Silica.app> <state-dir> <models-dir> <speech.wav> <image.png> [port] [kinds]
#   kinds: space-separated subset of "chat vision tts stt embedding rerank" (default: all)
# The environment is passed to the gateway and the engines unchanged; set PYTHONDONTWRITEBYTECODE=1 like the app does,
# or leave it unset to prove that the precompiled bytecode alone keeps the bundle untouched.
# SILICA_VERIFY_VOICE is the voice of the speech request ("-": none). Model folder names are the ones of the Silica benchmark set (override with SILICA_VERIFY_* variables).
set -uo pipefail

APP="${1:?Silica.app}"; STATE="${2:?state dir}"; MODELS="${3:?models dir}"; WAV="${4:?speech wav}"; IMG="${5:?png image}"
PORT="${6:-18600}"; KINDS="${7:-chat vision tts stt embedding rerank}"
CHAT_MODEL="${SILICA_VERIFY_CHAT:-Qwen3-0.6B-4bit}"
VISION_MODEL="${SILICA_VERIFY_VISION:-Qwen3-VL-4B-Instruct-4bit}"
TTS_MODEL="${SILICA_VERIFY_TTS:-Kokoro-82M-bf16}"
STT_MODEL="${SILICA_VERIFY_STT:-parakeet-tdt-0.6b-v3}"
EMBED_MODEL="${SILICA_VERIFY_EMBED:-Qwen3-Embedding-0.6B-4bit-DWQ}"
RERANK_MODEL="${SILICA_VERIFY_RERANK:-Qwen3-Reranker-0.6B-MLX-4bit}"
# Voice of the speech request; "-" sends none (the model's default).
VOICE="${SILICA_VERIFY_VOICE:-af_heart}"
GW="$APP/Contents/Resources/silica"
PY="$APP/Contents/Resources/engine/python/bin/python3.13"
KEY=sk-verify
READY_SECONDS=120
REQUEST_SECONDS=240

for path in "$GW" "$PY" "$WAV" "$IMG"; do [ -e "$path" ] || { echo "verify-bundle.sh: missing $path" >&2; exit 2; }; done
mkdir -p "$STATE"
STATE="$(cd "$STATE" && pwd)"
BEFORE="$STATE/bundle-before.txt"
AFTER="$STATE/bundle-after.txt"
(cd "$APP" && find . -print | LC_ALL=C sort) > "$BEFORE"

failures=0
GPID=""

stop_gateway() {
    [ -n "$GPID" ] || return 0
    kill "$GPID" 2>/dev/null
    for _ in $(seq 1 40); do kill -0 "$GPID" 2>/dev/null || break; sleep 0.5; done
    if kill -0 "$GPID" 2>/dev/null; then echo "  gateway $GPID ignored SIGTERM"; failures=$((failures+1)); fi
    if pgrep -f "$PY -m silica_engine" >/dev/null; then echo "  an engine of this run is still alive"; failures=$((failures+1)); fi
    GPID=""
}
trap stop_gateway EXIT

start_gateway() { # <model folder> <served name>
    local dir="$STATE/$2"
    mkdir -p "$dir/cache"
    "$GW" serve "$MODELS/$1" --served-model-name "$2" --port "$PORT" --api-key "$KEY" \
        --admin-socket "$dir/admin.sock" --cache-dir "$dir/cache" --engine-python "$PY" > "$dir/gateway.log" 2>&1 &
    GPID=$!
    local code=000
    for _ in $(seq 1 "$READY_SECONDS"); do
        kill -0 "$GPID" 2>/dev/null || { echo "  gateway exited early (see $dir/gateway.log)"; return 1; }
        code=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $KEY" "http://127.0.0.1:$PORT/v1/models")
        [ "$code" = 200 ] && return 0
        sleep 1
    done
    echo "  /v1/models answered $code"; return 1
}

post_json() { # <path> <json> <output file> -> prints the HTTP status
    curl -s --max-time "$REQUEST_SECONDS" -o "$3" -w '%{http_code}' -H "Authorization: Bearer $KEY" \
        -H 'Content-Type: application/json' "http://127.0.0.1:$PORT$1" -d "$2"
}

run_kind() { # <kind> <model folder> <served name>
    local kind="$1" folder="$2" name="$3" out="$STATE/$3/reply" status ok=0 note=""
    echo "== $kind: $folder"
    if ! start_gateway "$folder" "$name"; then failures=$((failures+1)); stop_gateway; return; fi
    case "$kind" in
    chat)
        status=$(post_json /v1/chat/completions "{\"model\":\"$name\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello in five words.\"}],\"max_tokens\":32}" "$out")
        note=$("$PY" -I -c "import json,sys; m=json.load(open(sys.argv[1]))['choices'][0]['message']; print((m.get('content') or m.get('reasoning_content') or '')[:100])" "$out" 2>&1)
        [ "$status" = 200 ] && [ -n "$note" ] && ok=1 ;;
    vision)
        local b64; b64=$(base64 < "$IMG" | tr -d '\n')
        status=$(post_json /v1/chat/completions "{\"model\":\"$name\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Describe this image in one short sentence.\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,$b64\"}}]}],\"max_tokens\":40}" "$out")
        note=$("$PY" -I -c "import json,sys; m=json.load(open(sys.argv[1]))['choices'][0]['message']; print((m.get('content') or m.get('reasoning_content') or '')[:100])" "$out" 2>&1)
        [ "$status" = 200 ] && [ -n "$note" ] && ok=1 ;;
    tts)
        local voice_field=""
        [ "$VOICE" = "-" ] || voice_field=",\"voice\":\"$VOICE\""
        status=$(post_json /v1/audio/speech "{\"model\":\"$name\",\"input\":\"The quick brown fox jumps over the lazy dog.\"$voice_field}" "$out.wav")
        note="$(wc -c < "$out.wav" | tr -d ' ') bytes, $(file -b "$out.wav" | cut -c1-70)"
        [ "$status" = 200 ] && [ "$(wc -c < "$out.wav")" -gt 20000 ] && file -b "$out.wav" | grep -q WAVE && ok=1 ;;
    stt)
        status=$(curl -s --max-time "$REQUEST_SECONDS" -o "$out" -w '%{http_code}' -H "Authorization: Bearer $KEY" \
            -F "file=@$WAV" -F "model=$name" "http://127.0.0.1:$PORT/v1/audio/transcriptions")
        note=$("$PY" -I -c "import json,sys; print(json.load(open(sys.argv[1]))['text'][:100])" "$out" 2>&1)
        [ "$status" = 200 ] && echo "$note" | grep -qi fox && ok=1 ;;
    embedding)
        status=$(post_json /v1/embeddings "{\"model\":\"$name\",\"input\":[\"hello world\",\"good morning\"]}" "$out")
        note=$("$PY" -I -c "import json,sys; d=json.load(open(sys.argv[1]))['data']; print(len(d),'vectors of',len(d[0]['embedding']))" "$out" 2>&1)
        [ "$status" = 200 ] && echo "$note" | grep -q vectors && ok=1 ;;
    rerank)
        status=$(post_json /v1/rerank "{\"model\":\"$name\",\"query\":\"capital of France\",\"documents\":[\"Paris is the capital of France.\",\"Bananas are yellow.\"]}" "$out")
        note=$("$PY" -I -c "import json,sys; r=json.load(open(sys.argv[1]))['results']; print([(x['index'],round(x['relevance_score'],3)) for x in r])" "$out" 2>&1)
        [ "$status" = 200 ] && echo "$note" | grep -q "^\[(0," && ok=1 ;;
    esac
    if [ "$ok" = 1 ]; then echo "  PASS http $status: $note"; else echo "  FAIL http $status: $note"; failures=$((failures+1)); fi
    stop_gateway
}

for kind in $KINDS; do
    case "$kind" in
    chat) run_kind chat "$CHAT_MODEL" m-chat ;;
    vision) run_kind vision "$VISION_MODEL" m-vision ;;
    tts) run_kind tts "$TTS_MODEL" m-tts ;;
    stt) run_kind stt "$STT_MODEL" m-stt ;;
    embedding) run_kind embedding "$EMBED_MODEL" m-embed ;;
    rerank) run_kind rerank "$RERANK_MODEL" m-rerank ;;
    *) echo "unknown kind: $kind" >&2; failures=$((failures+1)) ;;
    esac
done

echo "== icon"
ICON_KEY="$(/usr/libexec/PlistBuddy -c "Print :CFBundleIconFile" "$APP/Contents/Info.plist" 2>/dev/null || true)"
ICON_FILE="$APP/Contents/Resources/${ICON_KEY%.icns}.icns"
if [ -n "$ICON_KEY" ] && [ -s "$ICON_FILE" ] && file -b "$ICON_FILE" | grep -q "Mac OS X icon"; then
    echo "  PASS CFBundleIconFile=$ICON_KEY -> $(basename "$ICON_FILE")"
else
    echo "  FAIL CFBundleIconFile '$ICON_KEY' does not point to a valid .icns in Contents/Resources"; failures=$((failures+1))
fi
echo "== seal"
if codesign --verify --deep --strict "$APP" 2>"$STATE/codesign.err"; then echo "  PASS codesign --verify --deep --strict"; else echo "  FAIL: $(head -3 "$STATE/codesign.err")"; failures=$((failures+1)); fi
(cd "$APP" && find . -print | LC_ALL=C sort) > "$AFTER"
if diff "$BEFORE" "$AFTER" > "$STATE/bundle-diff.txt"; then echo "  PASS no file was created or removed inside the bundle ($(wc -l < "$AFTER" | tr -d ' ') entries)"; else echo "  FAIL bundle changed:"; head -10 "$STATE/bundle-diff.txt"; failures=$((failures+1)); fi
[ "$failures" = 0 ] && echo "verify-bundle: all checks passed" || echo "verify-bundle: $failures check(s) failed"
exit $((failures > 0))
