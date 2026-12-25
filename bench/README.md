# Benchmarks

This folder holds the harness and the raw results of the comparison of silica against other local LLM servers on Apple Silicon, run on 2026-12-13 and 2026-12-14. The finished tables are in [results/REPORT.md](results/REPORT.md). The summary in the root [README](../README.md) is taken from it, nothing else.

Read the caveats below before you quote a number. This is one machine, one run per engine.

## Machine

| | |
|---|---|
| Machine | MacBook Pro (Mac14,6), Apple M2 Max, 64 GB unified memory |
| Power | Mains power: the battery read 100 %, charged, at the start (07:06) and the end (10:07) of the 2026-12-14 run (`pmset` line in the driver log) |
| macOS | 27.2.1 (build 26B131), read with `sw_vers` on 2026-12-14 |

## Software

Versions were read on 2026-12-14, after the runs. Python packages come from the pip metadata of the virtualenvs the servers ran from; Homebrew programs from their `--version`. Where nothing could be read, the entry says "not recorded".

| Engine | How it ran | Version |
|---|---|---|
| silica | gateway built from this repository, engine in `engine/.venv` | commit not recorded (the repository had no commit yet); engine pins mlx 0.32.5, mlx-lm 0.32.2, Python 3.13.5 (`engine/uv.lock`) |
| mlx-lm | `mlx_lm.server` from the `venv` environment | mlx-lm 0.32.2, mlx 0.32.5, Python 3.12.7 |
| vllm-mlx | `v-vllm-mlx` environment | vllm-mlx 0.6.0, mlx-lm 0.31.3, mlx 0.32.5 |
| vmlx | `v-vmlx` environment | vmlx 1.6.95, mlx-lm 0.31.3, mlx 0.32.5 |
| mlx-openai-server | `v-mlx-openai-server` environment | mlx-openai-server 1.8.1, mlx-lm 0.31.3, mlx 0.31.2 |
| mlx-serve | Homebrew binary | 26.12.2 |
| oMLX | Homebrew binary | 0.8.6rc1 |
| llama.cpp | `llama-server`, Metal, Homebrew | 1.1.1 (build 12977, commit 1579b0254) |
| Ollama | Homebrew | 0.40.21 |
| whisper.cpp | `whisper-server`, Homebrew | 1.9.6 |
| mlx-audio, mlx-vlm | `venv` environment | mlx-audio 0.6.10, mlx-vlm 0.8.4 |
| mflux (image generation baseline) | `venv-mflux` environment | 0.24.0, mlx 0.32.5 |

The Homebrew versions were read after the run. If one of them was upgraded between the run and 2026-12-14, this table does not show it.

## Models

The two chat model sets, each served in the format the engine takes:

| Set | MLX engines (silica, mlx-lm, mlx-serve, oMLX, vllm-mlx, vmlx, mlx-openai-server) | llama.cpp and Ollama |
|---|---|---|
| `8b` | Qwen3-8B, 4-bit MLX (`Qwen3-8B-4bit-mlx`) | Qwen3-8B GGUF, `Q4_K_M` |
| `35b` | Qwen3.6-35B-A3B, 5-bit MLX (`Qwen3.6-35B-A3B-5bit`) | Qwen3.6-35B-A3B GGUF, `UD-Q5_K_S` (Ollama imports the same file with a one-line Modelfile) |

The MLX and GGUF weights are different quantizations of the same model family, so llama.cpp and Ollama are not running bit-identical weights. Thinking is switched off for every engine (`enable_thinking: false`, `--reasoning-budget 0`, `think: false`).

Other scenarios: embeddings Qwen3-Embedding-0.6B (silica 4-bit DWQ against llama.cpp Q8_0), rerank Qwen3-Reranker-0.6B (4-bit MLX against Q8_0 GGUF), vision Qwen3-VL-4B-Instruct (4-bit MLX against Q4_K_M GGUF with `mmproj`), speech to text whisper-large-v3-turbo (ggml and MLX) and parakeet-tdt-0.6b-v3, text to speech Kokoro-82M, image generation FLUX.1 schnell (q4, 4 steps), model switching among Qwen3-0.6B, Qwen3-1.7B, Qwen3-8B and Qwen3-VL-4B.

## Launch flags

The flags are in `chat_night.sh` (chat) and `modal_night.sh` (the rest); that is the authoritative list. For chat, with `MAXC=128`:

| Engine | Command (abridged) | Memory limit |
|---|---|---|
| silica | `silica serve MODEL --served-model-name qwen --api-key sk-local --memory-limit LIMIT --swap-limit 4GiB --kv-budget KV --max-num-seqs 128` | 30 GiB (8b) or 44 GiB (35b); KV budget 12 GiB or 14 GiB |
| oMLX | `omlx serve --model-dir DIR --max-concurrent-requests 128 --memory-guard off` | jail, 30 / 44 GiB |
| mlx-lm | `mlx_lm.server --decode-concurrency 128 --prompt-concurrency 8 --chat-template-args '{"enable_thinking":false}'` | jail, 30 / 44 GiB |
| vllm-mlx | `vllm-mlx serve MODEL --continuous-batching --max-num-seqs 128 --completion-batch-size 128 --prefill-batch-size 16` | jail, 30 / 44 GiB |
| vmlx | `vmlx serve MODEL --continuous-batching --max-num-seqs 128 --prefill-batch-size 16 --completion-batch-size 128 --chat-template-kwargs '{"enable_thinking":false}'` | jail, 30 / 44 GiB |
| mlx-openai-server | `mlx-openai-server launch --model-type lm --decode-concurrency 128 --prompt-concurrency 8 --queue-size 512 --queue-timeout 1800` | jail, 30 / 44 GiB |
| mlx-serve | `mlx-serve --max-concurrent 128` | jail, 30 / 44 GiB |
| llama.cpp | `llama-server -m GGUF -ngl 99 -c (clients x 6144) --parallel (clients) --reasoning-budget 0` | **none** |
| Ollama | `ollama serve` with `OLLAMA_NUM_PARALLEL=(clients)`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_CONTEXT_LENGTH=6144` | jail, 30 / 44 GiB |

"Jail" is `python -m silica_engine.jail --limit N --`, the same hard memory limit wrapper silica uses for its own engines. It kills the process that grows past the limit. silica's own limit is set with `--memory-limit`.

## What is measured

`h/mix.py` sends streamed chat requests. For every request kind and every client count, N clients each send one request, all started together; one extra request before the timed window warms the server. Throughput is the sum of generated tokens over the wall time of the window, "all clients together". The first-token time is the median over the clients.

| Kind | Request | Client counts |
|---|---|---|
| `plain` | 256-token story, temperature 0.7 | 1, 2, 4, 8, 16, 32, 64, 128 |
| `short` | one-sentence arithmetic answer, 48 tokens | 1, 8, 32, 128 |
| `json_schema` | `response_format` with a three-field schema, 96 tokens | 1, 8, 32, 128 |
| `tool_call` | one tool offered, 96 tokens | 1, 8, 32, 128 |
| `long_prompt` | about 1,500 words of filler, then a question, 128 tokens | 1, 8, 32 |
| `multi_turn` | system message plus six earlier turns, then a summary, 128 tokens | 1, 8, 32 |

Every request in a level is distinct, so a prefix cache cannot answer one for free; the shared prefix inside `multi_turn` is what a prefix cache is meant to exploit.

An answer is **valid** when the request succeeded and, for `json_schema`, the text parses to an object with exactly the keys `name`, `age`, `city` and an integer `age`; for `tool_call`, the tool-call arguments parse as JSON and contain `city`. Failed requests (errors, timeouts, empty answers) and invalid answers are shown in the report in brackets, as `(failed / invalid)`. A level with only failures shows 0.000 tok/s. A kind stops at the first level where no request succeeds, which is why higher levels show a dash.

The other scenarios (embeddings, rerank, vision, speech, image generation, switching) are in `h/` and `modal_night.sh`.

## Caveats

- **Single machine, single run per engine, no confidence intervals.** Differences of a few percent are noise. The machine drifts by up to 20 % over hours (see `docs/performance-notes.md`).
- **silica is measured in two rounds**, the first with an empty cache and the second warm (the engine keeps its prefix cache on disk, so round 2 starts with what round 1 stored). Both numbers are shown in the report as `round 1 / round 2`; the percentages in the report average the two. Other engines are measured once.
- **8B rows are from two evenings.** silica on 8B was re-measured on 2026-12-14 on the final code. The other engines' 8B rows come from the evening of 2026-12-13 on the same machine. The 35B rows, all engines, are from 2026-12-14.
- **llama.cpp and Ollama are restarted for every client level**, because they size their context per slot at start. The other servers run once per model.
- **llama.cpp ran without a memory cap.** Every other server ran inside the jail, and silica ran with its own `--memory-limit`.
- **GGUF versus MLX quantizations differ** (see Models).
- **Best other** in the report is the fastest of the other servers at that level among those with no failed request and no invalid answer, so a server that dropped requests or returned invalid JSON cannot win (it still shows in its own column, with the counts in brackets). The first-token column compares silica with that same server.
- Results are for these flags. Other flags, especially for servers whose defaults are conservative, may change the picture.

### Where silica is slower

These are the measured weak spots as of 2026-12-14, none of them hidden in the tables:

- 8B, plain chat, one or two clients: -9 % and -1 % against mlx-serve on the average of two rounds; round 2 is slower (58.0 tok/s, first token 185 ms against 93 ms). Only the first block after a start with a warm 36 GB disk cache is slow.
- First token at one or two clients is slower than mlx-serve on both models (35B 105 / 203 ms against 95 / 142 ms; 8B 139 / 212 ms against 103 / 136 ms).
- Long prompts on a second round are not always served from the disk cache: on 35B they are not (25.0 / 30.0 / 30.7 tok/s), on 8B at 32 clients they are not (24.4 tok/s).
- 8B long prompts on the first round: vmlx shows 46.2 and 119 tok/s against 16.9 and 18.9 at 1 and 8 clients. This row is not like for like: the prompts are the same on every run, vmlx keeps a disk cache between runs (`~/.cache/vmlx-engine`) and it was already filled, while silica started with an empty cache. The very first vmlx run gave 3.4 and 5.6 tok/s.
- 35B long prompts at 8 and 32 clients: higher total throughput, but the first token comes later than with Ollama (27.5 s and 81 s against 17.0 s and 67 s).
- 35B tool calls at 128 clients, second round: 6 invalid answers out of 128.
- Smaller gaps: vision generation speed -7 % against mlx-vlm, text-to-speech on a paragraph -4 % against mlx-audio, Whisper MLX on 10 s of audio -3 %, switching to Qwen3-1.7B 1.91 s against 1.20 s with oMLX.

## Layout

```
bench/
  chat_night.sh      chat comparison on one model set: chat_night.sh 8b|35b [engine ...]
  modal_night.sh     non-chat scenarios: embed rerank vision tts stt image switch
  srv.sh             starts and stops one server, records its process tree, reads its memory footprint
  report.py          builds results/REPORT.md from the raw rows
  sweep.py           end-to-end sweep of every gateway route against every model folder
  h/                 request generators and probes (mix.py is the chat ladder)
  quality/           answer-quality battery (200 graded tasks); see quality/README.md
  run/night3.sh      the driver of the 2026-12-14 run, as an example
  results/           REPORT.md and the raw rows: chat/8b, chat/35b, modal
```

In `results/chat/<set>/<engine>.json` every row is one kind and client level (clients, ok, err, valid, wall time, tokens per second, first-token p50 and p95, prompt tokens, first error). The `.txt` next to it is the log of the run with the server's memory footprint and swap at the end. `silica.1` and `silica.2` are the two rounds; `llamacpp.np<N>` and `ollama.np<N>` are the per-level restarts. Personal paths in the raw files were replaced with `/path/to/models`; no number was touched.

## Reproduce

You need an Apple Silicon Mac with enough memory for the model set (64 GB for the 35B set), the servers installed, and the model folders.

1. Build silica: `make -C gateway build` and `cd engine && uv sync` (from the repository root).
2. Create the virtualenvs the scripts expect under `bench/env/`: `venv` (mlx-lm, mlx-audio, mlx-vlm, mlx-whisper), `v-vllm-mlx`, `v-vmlx`, `v-mlx-openai-server`, `venv-mflux`, with the versions in the table. Install `llama.cpp`, `ollama`, `whisper-cpp`, `mlx-serve` and `omlx` so they are on `PATH`.
3. Put the models in one folder, with the folder names used in the scripts, and set the variables:

   ```sh
   export MODELS_ROOT=/path/to/models        # required
   export BENCH_ROOT=$PWD/bench              # optional, default: the folder of the script
   export SILICA_ROOT=$PWD                   # optional, default: the repository root
   export BENCH_DATA=$PWD/bench/data         # audio and images for the speech and vision scenarios
   export QUIET_IGNORE='WindowServer|Virtualization|com.docker|mds_stores|mdworker'   # large processes the scripts may ignore
   ```

4. Run `bench/chat_night.sh 8b` and `bench/chat_night.sh 35b`, `bench/modal_night.sh`, then `python3 bench/report.py`. `bench/run/night3.sh` shows the exact sequence of the final run. The scripts refuse to start a server while another process holds more than 1.5 GB, so close other large applications first.

`BENCH_DATA` is not included: the speech and vision scenarios need the audio files (`10s.wav`, `60s.wav`, `10min.wav` with reference texts, `fox.wav`) and the generated test images (`img_<px>_<n>.png`), which are not part of this repository yet. The chat, embedding, rerank and switching scenarios do not need them.

`TRIAL_LEVELS=1,8 bench/chat_night.sh 8b silica` runs a short dry run into `results/trial-chat/`.
