#!/bin/bash
# usage: modal_night.sh [scenario ...]     scenarios: embed rerank vision tts stt image switch (default: all)
# Non-chat comparison: silica, then each competitor, then silica again; one model-holding process at a time.
# Results: results/modal/<scenario>_<engine>[.<round>].txt
set -u
B=${BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}   # this folder
S=${SILICA_ROOT:-$(cd "$B/.." && pwd)}                                   # repository root: gateway/bin/silica, engine/.venv
M=${MODELS_ROOT:?set MODELS_ROOT to the folder that holds the model folders}
QUIET_IGNORE=${QUIET_IGNORE:-WindowServer|Virtualization|com.docker|mds_stores|mdworker}   # processes allowed to be large; extend with |name
E=$B/env
JPY=$S/engine/.venv/bin/python
PY=$E/venv/bin/python
R=$B/results/modal; mkdir -p "$R"
export BENCH_DATA=$B/data

quiet() {
  for _ in $(seq 1 60); do
    [ -z "$(ps -Ao pid,rss,args | awk 'NR>1 && $2>1500000' | grep -Ev "$QUIET_IGNORE")" ] && return 0
    sleep 2
  done
  echo "machine did not become quiet"; return 1
}

# silica NAME PORT MODEL_DIR ID  -> starts silica serving one model
silica() {
  "$B/srv.sh" start "$1" "$2" -- "$S/gateway/bin/silica" serve "$3" --served-model-name "$4" --port "$2" --api-key sk-local \
    --admin-socket "$B/run/srv/$1/a.sock" --cache-dir "$B/run/srv/$1/cache" --engine-python "$JPY"
}

# probe NAME TAG -- client command...   (server NAME is up; always stops it afterwards)
probe() {
  local name=$1 tag=$2; shift 3
  "$@" 2>&1 | tail -14 | tee "$R/$tag.txt"
  "$B/srv.sh" foot "$name" >> "$R/$tag.txt"
  "$B/srv.sh" stop "$name"
}

embed() {
  local sil="silica silica-embed 18101 $M/Qwen3-Embedding-0.6B-4bit-DWQ embed"
  quiet && echo "=== embed silica.1" && $sil && probe silica-embed embed_silica.1 -- python3 "$B/h/embed.py" http://localhost:18101/v1/embeddings embed
  quiet && echo "=== embed llamacpp" && "$B/srv.sh" start llama-embed 18102 -- llama-server -m "$M/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf" \
    --embedding --pooling last -ngl 99 --port 18102 -c 16384 -b 8192 -ub 8192 --parallel 8 \
    && probe llama-embed embed_llamacpp -- python3 "$B/h/embed.py" http://localhost:18102/v1/embeddings embed
  quiet && echo "=== embed silica.2" && $sil && probe silica-embed embed_silica.2 -- python3 "$B/h/embed.py" http://localhost:18101/v1/embeddings embed
}

rerank() {
  local sil="silica silica-rerank 18103 $M/Qwen3-Reranker-0.6B-MLX-4bit rerank"
  quiet && echo "=== rerank silica.1" && $sil && probe silica-rerank rerank_silica.1 -- python3 "$B/h/rerank.py" http://localhost:18103/v1/rerank rerank
  quiet && echo "=== rerank llamacpp" && "$B/srv.sh" start llama-rerank 18104 -- llama-server -m "$M/Qwen3-Reranker-0.6B-GGUF/Qwen3-Reranker-0.6B.Q8_0.gguf" \
    --reranking -ngl 99 --port 18104 -c 16384 -b 8192 -ub 8192 --parallel 8 \
    && probe llama-rerank rerank_llamacpp -- python3 "$B/h/rerank.py" http://localhost:18104/v1/rerank rerank
  quiet && echo "=== rerank silica.2" && $sil && probe silica-rerank rerank_silica.2 -- python3 "$B/h/rerank.py" http://localhost:18103/v1/rerank rerank
}

vision() {
  local V=$M/Qwen3-VL-4B-Instruct-4bit G=$M/Qwen3-VL-4B-Instruct-GGUF
  local sil="silica silica-vl 18105 $V vl"
  export EXTRAS='{}'
  quiet && echo "=== vision silica.1" && $sil && probe silica-vl vision_silica.1 -- "$PY" "$B/h/vision.py" http://localhost:18105/v1/chat/completions vl
  quiet && echo "=== vision mlx-vlm" && "$B/srv.sh" start mlxvlm 18106 -- "$JPY" -m silica_engine.jail --limit 16GiB -- "$E/venv/bin/mlx_vlm.server" --model "$V" --port 18106 --max-num-seqs 4 \
    && probe mlxvlm vision_mlx-vlm -- "$PY" "$B/h/vision.py" http://localhost:18106/v1/chat/completions "$V"
  quiet && echo "=== vision llamacpp" && "$B/srv.sh" start llama-vl 18107 -- llama-server -m "$G/Qwen3VL-4B-Instruct-Q4_K_M.gguf" --mmproj "$G/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf" \
    -ngl 99 --port 18107 -c 32768 --parallel 4 \
    && probe llama-vl vision_llamacpp -- "$PY" "$B/h/vision.py" http://localhost:18107/v1/chat/completions vl
  quiet && echo "=== vision silica.2" && $sil && probe silica-vl vision_silica.2 -- "$PY" "$B/h/vision.py" http://localhost:18105/v1/chat/completions vl
}

tts() {
  local K=$M/Kokoro-82M-bf16 V=${KOKORO_VOICE:-af_heart}
  local sil="silica silica-tts 18108 $K kokoro"
  quiet && echo "=== tts silica.1" && $sil && probe silica-tts tts_silica.1 -- python3 "$B/h/tts.py" http://localhost:18108/v1/audio/speech kokoro "$V"
  quiet && echo "=== tts mlx-audio" && "$B/srv.sh" start mlxaudio 18109 -- "$JPY" -m silica_engine.jail --limit 12GiB -- "$E/venv/bin/mlx_audio.server" --port 18109 --log-dir "$B/run/srv/mlxaudio/logs" \
    && probe mlxaudio tts_mlx-audio -- python3 "$B/h/tts.py" http://localhost:18109/v1/audio/speech "$K" "$V"
  quiet && echo "=== tts silica.2" && $sil && probe silica-tts tts_silica.2 -- python3 "$B/h/tts.py" http://localhost:18108/v1/audio/speech kokoro "$V"
}

stt() {
  local G=$M/whisper-large-v3-turbo-ggml W=$M/whisper-large-v3-turbo-mlx P=$M/parakeet-tdt-0.6b-v3
  quiet && echo "=== stt silica whisper-ggml" && silica silica-stt 18111 "$G" stt && probe silica-stt stt_silica-whisper-ggml -- "$PY" "$B/h/stt.py" http://localhost:18111/v1/audio/transcriptions stt
  quiet && echo "=== stt whisper.cpp" && READY=/ "$B/srv.sh" start whispercpp 18112 -- whisper-server -m "$G/ggml-large-v3-turbo.bin" --port 18112 --inference-path /v1/audio/transcriptions \
    && probe whispercpp stt_whispercpp -- "$PY" "$B/h/stt.py" http://localhost:18112/v1/audio/transcriptions stt
  quiet && echo "=== stt silica whisper-mlx" && silica silica-stt 18111 "$W" stt && probe silica-stt stt_silica-whisper-mlx -- "$PY" "$B/h/stt.py" http://localhost:18111/v1/audio/transcriptions stt
  quiet && echo "=== stt mlx-audio whisper-mlx" && "$B/srv.sh" start mlxaudio 18109 -- "$JPY" -m silica_engine.jail --limit 12GiB -- "$E/venv/bin/mlx_audio.server" --port 18109 --log-dir "$B/run/srv/mlxaudio/logs" \
    && probe mlxaudio stt_mlx-audio-whisper -- "$PY" "$B/h/stt.py" http://localhost:18109/v1/audio/transcriptions "$W"
  quiet && echo "=== stt silica parakeet" && silica silica-stt 18111 "$P" stt && probe silica-stt stt_silica-parakeet -- "$PY" "$B/h/stt.py" http://localhost:18111/v1/audio/transcriptions stt
  quiet && echo "=== stt mlx-audio parakeet" && "$B/srv.sh" start mlxaudio 18109 -- "$JPY" -m silica_engine.jail --limit 12GiB -- "$E/venv/bin/mlx_audio.server" --port 18109 --log-dir "$B/run/srv/mlxaudio/logs" \
    && probe mlxaudio stt_mlx-audio-parakeet -- "$PY" "$B/h/stt.py" http://localhost:18109/v1/audio/transcriptions "$P"
}

image() {
  local F=$M/flux1-schnell-q4 O=$B/run/mflux; mkdir -p "$O"
  quiet && echo "=== image silica" && silica silica-flux 18113 "$F" flux && probe silica-flux image_silica -- python3 "$B/h/image.py" http://localhost:18113/v1/images/generations flux
  quiet && echo "=== image mflux (command line: every call loads the model)" && {
    for px in 512 1024; do
      for i in 1 2 3; do
        t0=$(python3 -c 'import time; print(time.time())')
        "$JPY" -m silica_engine.jail --limit 40GiB -- "$E/venv-mflux/bin/mflux-generate" --model "$F" --base-model schnell --steps 4 --height $px --width $px --seed $((100 + i)) \
          --prompt "a red fox sitting in a snowy forest, photo, take $i" --output "$O/fox_${px}_$i.png" > "$O/log_${px}_$i.txt" 2>&1
        echo "G.image mflux ${px}x${px} run $i: exit $? total $(python3 -c "import time; print(f'{time.time() - $t0:.2f}')")s incl. model load; $(grep -oE '[0-9.]+ ?s/it|[0-9.]+ ?it/s' "$O/log_${px}_$i.txt" | tail -1)"
      done
    done
  } 2>&1 | tee "$R/image_mflux.txt"
}

switch() {
  local D=$B/run/switch-models; mkdir -p "$D"
  for p in "small:Qwen3-0.6B-4bit" "qwen17:Qwen3-1.7B-4bit" "qwen8:Qwen3-8B-4bit-mlx" "vl:Qwen3-VL-4B-Instruct-4bit"; do ln -sfn "$M/${p#*:}" "$D/${p%%:*}"; done
  quiet && echo "=== switch silica (memory limit ${SWITCH_LIMIT:=9GiB}: the four models do not fit together)" \
    && "$B/srv.sh" start silica-switch 18114 -- "$S/gateway/bin/silica" serve --models-dir "$D" --port 18114 --api-key sk-local --memory-limit "$SWITCH_LIMIT" \
      --admin-socket "$B/run/srv/silica-switch/a.sock" --cache-dir "$B/run/srv/silica-switch/cache" --engine-python "$JPY" \
    && probe silica-switch switch_silica -- python3 "$B/h/switch.py" http://localhost:18114/v1/chat/completions small,qwen17,qwen8,vl
  quiet && echo "=== switch omlx (memory guard ${SWITCH_LIMIT%GiB} GB)" \
    && "$B/srv.sh" start omlx-switch 18115 -- "$JPY" -m silica_engine.jail --limit 24GiB -- omlx serve --model-dir "$D" --port 18115 --memory-guard safe --memory-guard-gb "${SWITCH_LIMIT%GiB}" \
    && probe omlx-switch switch_omlx -- python3 "$B/h/switch.py" http://localhost:18115/v1/chat/completions small,qwen17,qwen8,vl
}

for sc in "${@:-embed rerank vision tts stt image switch}"; do
  for one in $sc; do "$one"; done
done
quiet
echo "=== modal done $(date +%H:%M:%S)"
