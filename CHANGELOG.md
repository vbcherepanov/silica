# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-14

First public release.

### Added

- Go gateway with an OpenAI-compatible API (chat, completions, embeddings, rerank, speech to text, text to speech, image generation, tokenize), Prometheus metrics with vLLM-compatible names, API tokens, limits, routing rules, TLS and a model hub client (`silica search`, `silica pull`).
- Python MLX engine with continuous batching, length lanes, a two-tier prefix cache with disk spill, a memory governor with a hard per-process limit, custom Metal kernels, grammar-guided JSON and tool calls, and prompt-lookup drafting.
- Modalities: chat, vision, embeddings, rerank, speech to text (Parakeet, Nemotron, MLX Whisper, whisper.cpp, faster-whisper), text to speech (Kokoro, Qwen3-TTS, Chatterbox, KugelAudio), image generation (FLUX through mflux, optional extra).
- Native macOS menu-bar app (macOS 14 or later, Apple Silicon) with the Python runtime built in. Interface in English, Russian, German, Spanish, French, Japanese, Brazilian Portuguese and Simplified Chinese; it starts in English and the language is chosen in Settings.
- Benchmark harness and the raw results of the 2026-12-14 comparison against other local servers (`bench/`).
- Documentation: gateway specification, wire protocol, performance notes, release guide.

### Known limitations

- Image generation and Japanese and Chinese Kokoro voices are not part of the app's bundled runtime.
- The German, Spanish, French, Japanese, Portuguese and Chinese interface texts are machine translations that no native speaker has reviewed yet; corrections are welcome.
- GGUF chat models need `llama-server` from llama.cpp (`brew install llama.cpp`).
- See the roadmap in the README for performance gaps measured on 2026-12-14.

[0.1.0]: https://github.com/vbcherepanov/silica/releases/tag/v0.1.0
