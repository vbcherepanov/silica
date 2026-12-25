<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/logo-horizontal-dark.svg">
  <img alt="silica" src="brand/logo-horizontal.svg" width="320">
</picture>

**A local LLM server for Apple Silicon: continuous batching, an OpenAI-compatible API, and a hard memory limit that keeps your Mac alive.**

[Website](https://runsilica.com) · [Releases](https://github.com/vbcherepanov/silica/releases) · [Docs](docs/gateway-spec.md) · [Changelog](CHANGELOG.md) · [Donate](#support-the-project)

[![CI](https://github.com/vbcherepanov/silica/actions/workflows/ci.yml/badge.svg)](https://github.com/vbcherepanov/silica/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Donate with PayPal](https://img.shields.io/badge/donate-PayPal-0070ba.svg)](https://www.paypal.com/paypalme/vbcherepanov)
[![GitHub Sponsors](https://img.shields.io/badge/sponsor-GitHub-ea4aaa.svg)](https://github.com/sponsors/vbcherepanov)

</div>

silica is an open-source **local LLM inference server for Apple Silicon**. It serves chat, vision, embeddings, rerank, speech-to-text, text-to-speech and image generation through one **OpenAI-compatible** API, runs on [MLX](https://github.com/ml-explore/mlx), and is built like a production server: **continuous batching**, a two-tier prefix cache, Prometheus metrics, tokens and limits, and a native macOS menu-bar app with the runtime built in.

If you are looking for a **vLLM alternative for Mac** or an **Ollama alternative** that holds up under concurrent load, this is it.

## The pain it solves

- **Fast for one user, or fair for many, never both.** Most Mac servers are quick with a single client and fall over with several. silica batches requests continuously, so throughput grows with the number of clients instead of collapsing.
- **Memory blowups freeze the Mac.** A big model plus a long prompt can push a machine into swap and lock the UI. silica's memory governor admits a model only if it fits, caps the KV cache, watches swap growth, and enforces a hard per-process memory limit, so one runaway request is stopped instead of taking the whole Mac with it.
- **One tool per modality.** Chat in one server, embeddings in another, Whisper in a third, TTS in a fourth. silica serves all of them from one endpoint, loads and unloads models on demand, and switches between them automatically.
- **No production-style server for Apple Silicon.** vLLM does not run on a Mac GPU. silica brings the pieces you expect (OpenAI API, `/metrics`, API tokens, rate and parallel limits, TLS, routing rules) to MLX.

## Features

- **OpenAI-compatible API**: `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/rerank`, `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/audio/speech`, `/v1/images/generations`, `/v1/models`, streaming, tool calls, `response_format`, plus vLLM extras (`top_k`, `min_p`, `chat_template_kwargs`, `/tokenize`).
- **Continuous batching** with length lanes for requests of different sizes.
- **Prefix cache with disk spill**: shared prompt prefixes are reused from RAM and then from disk, also across restarts.
- **Memory governor**: fraction-of-RAM or absolute limit for all engines together, load admission by really available memory, swap-growth guard, per-model hard limit enforced by a jail process.
- **Custom Metal kernels** for hot decode paths such as fused mixture-of-experts (see [performance notes](docs/performance-notes.md)).
- **Grammar-guided output**: JSON schema, `json_object`, regex, GBNF and Lark grammars, and forced tool calls that are valid by construction.
- **Prompt-lookup drafting** (speculative decoding without a draft model).
- **Qwen4-35B-A3B**, text and images, with its own next-token head (MTP) when one is installed: 101 tok/s on JSON, 79 on code and 72 on English prose for one client on an M2 Max, against 57 to 58 without the head. See [Qwen4](https://runsilica.com/docs/vision/#qwen4).
- **Model lifecycle**: lazy load, idle unload, standby engines, automatic switching, aliases, routing rules (send short chats to a small model, long ones to a big one).
- **Model hub**: `silica search` and `silica pull` for Hugging Face, with pause, resume and a fit check.
- **Observability**: Prometheus metrics with vLLM-compatible names (`vllm:*`) plus `silica:*`.
- **Security**: API tokens with scopes, loopback by default, TLS and a built-in local CA for network access, allow-lists, lockout.
- **Native macOS app**: menu-bar control, model library and catalog, downloads, limits, routing rules, a Try window for testing models. Signed and notarized, with the Python runtime inside; no Python install needed. From 0.2.1 it finds new versions itself and installs them when you press Update. Interface in English, Russian, German, Spanish, French, Japanese, Brazilian Portuguese and Simplified Chinese.

## Benchmarks

Measured on one machine, a **MacBook Pro M2 Max, 64 GB**, on **2026-12-14**, with silica against Ollama, llama.cpp, mlx-lm, mlx-openai-server, mlx-serve, oMLX, vllm-mlx and vmlx. Two models: **Qwen3.6-35B-A3B 5-bit** (a mixture-of-experts model) and **Qwen3-8B 4-bit MLX**. The table is plain chat generation throughput in tokens per second, all clients together. silica is run twice in a row; the numbers are round 1 (empty cache) / round 2. Servers that returned errors at a load level are not counted as "best other".

| model | clients | silica, tok/s | best other, tok/s | silica vs best other |
|---|---|---|---|---|
| 35B | 1 | 86.2 / 95.0 | 89.1 (mlx-serve) | +2 % |
| 35B | 8 | 222 / 264 | 190 (mlx-lm) | +28 % |
| 35B | 32 | 294 / 339 | 256 (vmlx) | +24 % |
| 35B | 128 | 301 / 295 | 280 (ollama) | +7 % |
| 8B | 1 | 69.9 / 58.0 | 70.2 (mlx-serve) | -9 % |
| 8B | 8 | 324 / 247 | 259 (mlx-lm) | +10 % |
| 8B | 32 | 444 / 357 | 287 (ollama) | +39 % |
| 8B | 128 | 398 / 341 | 224 (vmlx) | +65 % |

Structured work is where the gap is widest. At 8 clients silica leads the best other server by +83 % on the 35B model and +93 % on the 8B model for JSON-schema output, and by +82 % and +272 % for tool calls, where several competitors return invalid answers. Multi-turn chat is +45 to +174 % (35B) and +112 to +310 % (8B), because the prefix cache serves the shared history. At 128 clients silica had zero failed requests; mlx-lm, vllm-mlx, vmlx and llama.cpp had failures at high concurrency on one or both models.

Other modalities against the nearest alternative: embeddings +11 to +354 % over llama.cpp, rerank +5 %, image input +22 to +53 % over llama.cpp, speech-to-text +5 to +22 % over whisper.cpp, model switching with a median of 1.38 s against 2.14 s for oMLX.

### Where it is not faster yet

- **8B, one or two clients:** -9 % and -1 % against mlx-serve on the second round (first token 139 ms against 103 ms). The slowdown is limited to the first minutes after a start with a warm 36 GB disk cache.
- **First token at one or two clients** is slower than mlx-serve on both models (35B: 105 ms against 95 ms).
- **Long prompts on the first round, 8B:** vmlx shows 46 and 119 tok/s at 1 and 8 clients against 17 and 19. The row is not like for like: vmlx keeps a disk cache between runs (`~/.cache/vmlx-engine`) that was already filled by earlier runs of the same prompts, while silica started with an empty cache. On its very first run vmlx gave 3.4 and 5.6 tok/s.
- **Long prompts at 8 and 32 clients, 35B:** total throughput is higher, but the first token arrives later than with Ollama (27.5 s and 81 s against 17.0 s and 67 s).
- **Small gaps:** vision generation speed is 7 % below mlx-vlm, text-to-speech on a paragraph 4 % below mlx-audio, switching to Qwen3-1.7B is slower than oMLX (1.91 s against 1.20 s).
- One invalid tool-call answer cluster remains on the 35B model at 128 clients (6 of 128 on the second round).

These are single-machine numbers, not a general claim. The harness, launch flags, versions, caveats and raw rows are in [bench/](bench/README.md); the full tables for every request kind and client count are in [bench/results/REPORT.md](bench/results/REPORT.md). Details and the weak-spot list are in [Roadmap](#roadmap).

## Quick start

### Download the app

1. Download the latest `Silica-<version>.dmg` from [GitHub Releases](https://github.com/vbcherepanov/silica/releases).
2. Drag Silica to Applications and open it. A menu-bar icon appears.
3. Open the model catalog, pick a model and download it; the app starts the server and loads the model. The server address is shown in the app.

The app is also a Homebrew cask:

```sh
brew install --cask vbcherepanov/tap/silica
```

Homebrew 7 and later refuses a cask from a third-party tap until you trust it. If the install stops with that message, run `brew trust --cask vbcherepanov/tap/silica` and repeat it.

From 0.2.1 the app checks runsilica.com for a new version at launch and once a day, and installs it when you press Update. The check sends nothing about you and can be turned off under Settings, About. An update is installed only if it is signed by the same developer and notarized by Apple.

The app is arm64-only and carries its own Python runtime, so nothing else needs to be installed. GGUF chat models run through `llama-server` (`brew install llama.cpp`), and image generation needs the engine's `image` extra in a Python of your own; see [app/RELEASE.md](app/RELEASE.md) for exactly what is inside.

### Build from source

You need an Apple Silicon Mac, Go 1.26 or later, and [uv](https://docs.astral.sh/uv/) (it fetches Python 3.13 for the engine).

```sh
git clone https://github.com/vbcherepanov/silica.git
cd silica

# gateway: builds gateway/bin/silica
make -C gateway build

# engine: chat, embeddings and rerank (the base install)
cd engine && uv sync --no-dev && cd ..

# serve one MLX model folder
./gateway/bin/silica serve /path/to/Qwen3-8B-4bit-mlx \
  --port 8000 --api-key sk-local \
  --engine-python engine/.venv/bin/python
```

Other modalities are optional extras of the engine, for example `uv sync --no-dev --extra vision --extra audio --extra whispercpp`; `uv sync --no-dev --extra media` installs every stack, and `uv sync` also adds the dev tools. See [engine/README.md](engine/README.md).

To serve a whole folder of models and let silica load them on demand, use `--models-dir /path/to/models`. To download from Hugging Face, use `silica search QUERY` and `silica pull REPO` against a running gateway.

Build the app yourself with `app/scripts/bundle.sh --no-engine` (small app, needs a Python chosen in Settings) or `app/scripts/bundle.sh` (with the engine runtime, about 0.8 GB, needs a built `gateway/bin/silica`). Output goes to `app/build/Silica.app`. Release signing and notarization are described in [app/RELEASE.md](app/RELEASE.md).

## Using the API

silica speaks the OpenAI wire format, so existing clients work by changing the base URL.

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer sk-local" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3-8B-4bit-mlx",
    "messages": [{"role": "user", "content": "Write a haiku about silicon."}],
    "stream": true
  }'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sk-local")

reply = client.chat.completions.create(
    model="Qwen3-8B-4bit-mlx",
    messages=[{"role": "user", "content": "Return a JSON object with a city and a country."}],
    response_format={"type": "json_object"},
)
print(reply.choices[0].message.content)
```

The model id is the folder name (or an alias from the config). `GET /v1/models` lists what is available.

## Architecture

```mermaid
flowchart LR
    C["Clients<br/>OpenAI SDKs, curl, IDEs"] -->|"HTTP /v1/*"| G
    A["Silica.app<br/>menu bar"] -->|"admin API, Unix socket"| G
    P["Prometheus"] -->|"/metrics"| G
    subgraph G["Gateway (Go)"]
      direction TB
      R["API, tokens, limits, routing"]
      M["Model lifecycle, memory admission"]
    end
    G -->|"wire protocol, Unix socket"| E1["Engine (Python + MLX)<br/>one process per model"]
    G -->|"wire protocol, Unix socket"| E2["Engine<br/>another model"]
    E1 --> K["Continuous batching<br/>prefix cache (RAM + disk)<br/>Metal kernels, grammar, drafting"]
```

- The **gateway** is one Go binary, `silica`. It terminates HTTP, owns the model registry and the engine processes, switches models, enforces limits and exposes metrics. It never touches MLX.
- Each **engine** is one Python process per model. It does the batching, caching and decoding, and talks to the gateway over a framed JSON protocol on a Unix socket.
- The **app** is a native Swift menu-bar client of the gateway's admin API.

## Modalities and model formats

| Kind | Endpoint | Backends |
|---|---|---|
| Chat and completions | `/v1/chat/completions`, `/v1/completions` | MLX (mlx-lm), GGUF through `llama-server` |
| Vision (image input) | `/v1/chat/completions` with `image_url` | mlx-vlm |
| Embeddings | `/v1/embeddings` | MLX, GGUF |
| Rerank | `/v1/rerank` | MLX |
| Speech to text | `/v1/audio/transcriptions`, `/v1/audio/translations` | mlx-audio (Parakeet, Nemotron, MLX Whisper), whisper.cpp (ggml), faster-whisper (CTranslate2) |
| Text to speech | `/v1/audio/speech`, `/v1/audio/voices` | mlx-audio (Kokoro, Qwen3-TTS, Chatterbox, KugelAudio) |
| Image generation | `/v1/images/generations` | mflux (FLUX), optional extra |

Model folders are read from disk: MLX safetensors folders (with `config.json`), ggml Whisper folders, CTranslate2 Whisper folders, and GGUF files. The kind of each folder is probed at startup and shown in `/v1/models`.

## Requirements

- An Apple Silicon Mac (M1 or later). Intel Macs are not supported: MLX runs on Apple silicon only.
- macOS 14 (Sonoma) or later (the minimum of the app).
- Memory depends on the model; silica's limit defaults to 70 % of physical RAM for all engines together.
- To build from source: Go 1.26+, uv, Xcode command line tools; the app needs Swift 6.

## Configuration

Flags override a YAML config file. The full list is in [docs/gateway-spec.md](docs/gateway-spec.md) (sections "CLI" and "Config file"). The ones you will reach for first:

| What | Flag | Default |
|---|---|---|
| Address and port | `--host`, `--port` | `127.0.0.1`, `8000` |
| API key | `--api-key` | none (open, loopback only) |
| Memory for all engines | `--gpu-memory-utilization` or `--memory-limit` | 70 % of RAM |
| Byte amounts: derived or fixed | `--sizing` | `auto` (from the machine, the model and measurements; `fixed` keeps the fixed allowances) |
| Swap growth guard | `--swap-limit` | `auto` (1/64 of RAM) |
| Free disk kept by downloads | `hub.min_free` (config) | `auto` (1 % of the models volume) |
| Concurrency per model | `--max-num-seqs` | `32` |
| KV memory per model | `--kv-budget` | derived per model, at most `25 % of the limit` |
| Prefix cache location and disk size | `--cache-dir`, `--cache-disk` | `~/.cache/silica`, `auto` (from free disk; `auto` can also be set explicitly) |
| Unload idle models | `--idle-ttl` | never |
| Draft mode | `--draft` | `lookup` |
| N-gram scales in memory | `--ngram-resident-scales` | `auto` (by memory) |
| Experts of a mixture-of-experts model on disk | `--offload`, `--offload-cache` | `auto` (only for a model that does not fit the memory limit; cache sized from the room left) |
| Vision prompt step and checkpoint spacing | `--vision-prefill-tokens`, `--vision-checkpoint-tokens` | `auto` (2048; the step is lowered to what the working memory holds) |

Binding to anything but loopback requires HTTPS and keys; see "Network access" and "Tokens" in the spec.

## Documentation

- [Gateway specification](docs/gateway-spec.md): CLI, config, API, limits, routing, security, metrics.
- [Wire protocol](docs/wire-protocol.md): how the gateway and an engine talk.
- [Performance notes](docs/performance-notes.md): measurements and the reasoning behind the kernels.
- [Benchmarks](bench/README.md): the comparison harness, methodology and raw results.
- [Engine README](engine/README.md): environments and checks.
- [Releasing the app](app/RELEASE.md): runtime, signing, notarization.
- [Brand kit](brand/README.md): logos and colors.

## Roadmap

Known weak spots, in the order they will be worked on:

1. Long-prompt prefix cache after a restart: some entries of about 3,400 tokens are not found on the second round.
2. The slow first minutes after a start with a large warm disk cache (8B, one client).
3. Saving a shared prefix checkpoint during the first request, not after it.
4. First-token latency at one or two clients.
5. Fairer ordering of long prompts at 8 and 32 clients.
6. Invalid tool calls at 128 clients on the 35B model.
7. Smaller gaps: vision generation speed, switching to a very small model.

Not planned yet: a separate draft model for speculative decoding (prompt-lookup is the default; Qwen4 can use its own MTP head from a `mtp` folder next to the weights), and image generation inside the bundled app (it needs a separate Python because of torch).

## Support the project

silica is free and open source, with no ads and no subscription. If it is useful to you, support its development with any amount:

- [PayPal](https://www.paypal.com/paypalme/vbcherepanov): a one-time donation.
- [GitHub Sponsors](https://github.com/sponsors/vbcherepanov): monthly or one-time, needs a GitHub account.

A star on GitHub, a bug report or a benchmark from another Mac helps too.

## Contributing

Bug reports, benchmarks on other Macs and pull requests are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md) for the build, test and lint commands of each component, and read the [Code of Conduct](CODE_OF_CONDUCT.md). Report security issues privately, as described in [SECURITY.md](SECURITY.md).

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright 2026 Vitalii Cherepanov.

---

*Keywords: local LLM server, Apple Silicon, MLX, OpenAI-compatible API, vLLM alternative for Mac, Ollama alternative, continuous batching, prefix cache, Metal kernels, on-device inference, speech-to-text, text-to-speech, embeddings, rerank.*
