#!/bin/bash
# usage: chat_night.sh 8b|35b [engine ...]
# Chat comparison on one model: every engine in turn (one model-holding process at a time), mixed request kinds,
# client ladder up to 128. silica runs first and again last so drift of the machine shows up as a difference
# between its two rounds. Results: results/chat/<set>/<engine>[.<round>].json + .txt
set -u
B=${BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}   # this folder
S=${SILICA_ROOT:-$(cd "$B/.." && pwd)}                                   # repository root: gateway/bin/silica, engine/.venv
M=${MODELS_ROOT:?set MODELS_ROOT to the folder that holds the model folders}
QUIET_IGNORE=${QUIET_IGNORE:-WindowServer|Virtualization|com.docker|mds_stores|mdworker}   # processes allowed to be large; extend with |name
E=$B/env
SET=$1; shift
JPY=$S/engine/.venv/bin/python
NOTHINK='{"chat_template_kwargs":{"enable_thinking":false}}'
MAXC=128

case $SET in
8b)  MLX=$M/Qwen3-8B-4bit-mlx; GGUF=$M/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf; JAIL=30GiB; SIL_MEM=30GiB; SIL_KV=12GiB
     LV_PLAIN=1,2,4,8,16,32,64,128; LV=1,8,32,128; SLOT_CTX=6144;;
35b) MLX=$M/Qwen3.6-35B-A3B-5bit; GGUF=$M/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q5_K_S.gguf; JAIL=44GiB; SIL_MEM=44GiB; SIL_KV=14GiB
     LV_PLAIN=1,2,4,8,16,32,64,128; LV=1,8,32,128; SLOT_CTX=6144;;
*) echo "unknown model set: $SET"; exit 2;;
esac
LV_LONG=1,8,32
LV_PLAIN=${TRIAL_LEVELS:-$LV_PLAIN}; LV=${TRIAL_LEVELS:-$LV}   # TRIAL_LEVELS shortens the ladder for a dry run
R=$B/results/${TRIAL_LEVELS:+trial-}chat/$SET; mkdir -p "$R"
ODIR=$B/run/omlx-models-$SET; mkdir -p "$ODIR"; ln -sfn "$MLX" "$ODIR/qwen"
jail() { echo "$JPY -m silica_engine.jail --limit $JAIL --"; }

# measure NAME PORT MODEL EXTRAS TAG [KINDS] [LEVELS_PLAIN] [LEVELS]   (the server is already up)
measure() {
  local name=$1 port=$2 model=$3 extras=$4 tag=$5
  EXTRAS="$extras" KINDS="${6:-plain,short,long_prompt,multi_turn,json_schema,tool_call}" LEVELS_PLAIN="${7:-$LV_PLAIN}" LEVELS="${8:-$LV}" LEVELS_LONG="${8:-${TRIAL_LEVELS:-$LV_LONG}}" \
    OUT="$R/$tag.json" python3 "$B/h/mix.py" "http://localhost:$port/v1/chat/completions" "$model" "$name" 2>&1 | tee "$R/$tag.txt"
  "$B/srv.sh" foot "$name" >> "$R/$tag.txt"
  echo "swap: $(sysctl -n vm.swapusage)" >> "$R/$tag.txt"
}

quiet() {  # wait until every model-holding process is gone
  for _ in $(seq 1 60); do
    [ -z "$(ps -Ao pid,rss,args | awk 'NR>1 && $2>1500000' | grep -Ev "$QUIET_IGNORE")" ] && return 0
    sleep 2
  done
  echo "machine did not become quiet"; ps -Ao pid,rss,args | awk 'NR>1 && $2>1500000' | cut -c1-110; return 1
}

run_engine() {
  local eng=$1 tag=${2:-$1}
  quiet || return 1
  echo "=== $SET $eng ($tag) $(date +%H:%M:%S)"
  case $eng in
  silica)
    "$B/srv.sh" start silica 18200 -- "$S/gateway/bin/silica" serve "$MLX" --served-model-name qwen --port 18200 --api-key sk-local \
      --admin-socket "$B/run/srv/silica/a.sock" --cache-dir "$B/run/srv/silica/cache" --engine-python "$JPY" \
      --memory-limit $SIL_MEM --swap-limit 4GiB --kv-budget $SIL_KV --max-num-seqs $MAXC && measure silica 18200 qwen "$NOTHINK" "$tag";;
  omlx)
    "$B/srv.sh" start omlx 18201 -- $(jail) omlx serve --model-dir "$ODIR" --port 18201 --max-concurrent-requests $MAXC --memory-guard off \
      && measure omlx 18201 qwen "$NOTHINK" "$tag";;
  mlx-lm)
    "$B/srv.sh" start mlx-lm 18202 -- $(jail) "$E/venv/bin/mlx_lm.server" --model "$MLX" --port 18202 --decode-concurrency $MAXC --prompt-concurrency 8 \
      --chat-template-args '{"enable_thinking":false}' && measure mlx-lm 18202 "$MLX" '{}' "$tag";;
  vllm-mlx)
    "$B/srv.sh" start vllm-mlx 18203 -- $(jail) "$E/v-vllm-mlx/bin/vllm-mlx" serve "$MLX" --served-model-name qwen --port 18203 --continuous-batching \
      --max-num-seqs $MAXC --completion-batch-size $MAXC --prefill-batch-size 16 && measure vllm-mlx 18203 qwen "$NOTHINK" "$tag";;
  vmlx)
    "$B/srv.sh" start vmlx 18204 -- $(jail) "$E/v-vmlx/bin/vmlx" serve "$MLX" --served-model-name m8 --port 18204 --continuous-batching \
      --max-num-seqs $MAXC --prefill-batch-size 16 --completion-batch-size $MAXC --chat-template-kwargs '{"enable_thinking":false}' \
      && measure vmlx 18204 m8 "$NOTHINK" "$tag";;
  mlx-openai-server)
    "$B/srv.sh" start mlx-openai-server 18205 -- $(jail) "$E/v-mlx-openai-server/bin/mlx-openai-server" launch --model-path "$MLX" --model-type lm \
      --served-model-name qwen --port 18205 --decode-concurrency $MAXC --prompt-concurrency 8 --queue-size 512 --queue-timeout 1800 --no-log-file \
      && measure mlx-openai-server 18205 qwen "$NOTHINK" "$tag";;
  mlx-serve)
    "$B/srv.sh" start mlx-serve 18206 -- $(jail) mlx-serve --model "$MLX" --port 18206 --max-concurrent $MAXC \
      && measure mlx-serve 18206 qwen "$NOTHINK" "$tag";;
  llamacpp|ollama)
    # These two size their context per slot at start, so the server is restarted for every client level.
    local first=1
    for n in $(echo "$LV_PLAIN" | tr ',' ' '); do
      local kinds=plain
      case ",$LV," in *",$n,"*) kinds=$kinds,short,json_schema,tool_call;; esac
      case ",$LV_LONG," in *",$n,"*) kinds=$kinds,long_prompt,multi_turn;; esac
      if [ "$eng" = llamacpp ]; then
        "$B/srv.sh" start llamacpp 18207 -- llama-server -m "$GGUF" -ngl 99 --port 18207 -c $((n * SLOT_CTX)) --parallel "$n" --reasoning-budget 0 \
          && measure llamacpp 18207 qwen '{}' "$tag.np$n" "$kinds" "$n" "$n"
        "$B/srv.sh" stop llamacpp
      else
        mkdir -p "$B/run/srv/ollama/home"
        OLLAMA_HOST=127.0.0.1:18208 OLLAMA_MODELS=$B/run/srv/ollama/models OLLAMA_NUM_PARALLEL=$n OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=30m \
          OLLAMA_CONTEXT_LENGTH=$SLOT_CTX READY=/api/version "$B/srv.sh" start ollama 18208 -- $(jail) ollama serve || { "$B/srv.sh" stop ollama; continue; }
        if [ $first = 1 ]; then
          printf 'FROM %s\n' "$GGUF" > "$B/run/srv/ollama/Modelfile"
          OLLAMA_HOST=127.0.0.1:18208 ollama create qwen -f "$B/run/srv/ollama/Modelfile" > "$R/$tag.create.txt" 2>&1; first=0
        fi
        measure ollama 18208 qwen '{"think":false,"reasoning_effort":"none"}' "$tag.np$n" "$kinds" "$n" "$n"
        "$B/srv.sh" stop ollama
      fi
      quiet || return 1
    done
    return 0;;
  *) echo "unknown engine: $eng"; return 2;;
  esac
  "$B/srv.sh" stop "$eng"
}

ENGINES=("$@")
if [ ${#ENGINES[@]} -eq 0 ]; then
  run_engine silica silica.1
  for e in omlx llamacpp mlx-lm vllm-mlx vmlx mlx-openai-server mlx-serve ollama; do run_engine "$e"; done
  run_engine silica silica.2
else
  for e in "${ENGINES[@]}"; do run_engine "$e"; done
fi
quiet
echo "=== $SET done $(date +%H:%M:%S)"
