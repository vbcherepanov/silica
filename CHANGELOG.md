# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.1] - 2026-12-17

### Added

- The app updates itself: it looks for a new version at launch and once a day, shows what is new, and downloads and installs it when you press Update. The server is stopped only after the new version has been downloaded and verified, and it starts again afterwards. An update must be signed by the same developer and notarized by Apple. The automatic check can be turned off under Settings, About.
- Settings, About: version, updates, links and ways to support the project.

### Fixed

- A `<think>` in a message no longer turns the whole answer into reasoning. Models whose template leaves thinking to the model, such as Qwen3-8B, returned an empty answer to a question that mentioned the tag.

### Security

- Control tokens such as `<|im_end|>` in the text of `user` and `tool` messages reach the model as ordinary text, so such text cannot close its turn and open a system one. This covers chat models on MLX, Qwen4 and other vision models included when the request has no image. Requests with images and GGUF models are not covered yet.

## [0.2.0] - 2026-12-16

### Added

- Qwen4-35B-A3B (`qwen4_moe`), text and image input, through the vision kind and mlx-vlm. Up to four requests decode together, and a conversation reuses the cache of its earlier turns, replies included. Use a conversion made with mlx-vlm, such as `lmstudio-community/Qwen4-35B-A3B-MLX-4bit`; the mlx-lm layout is refused with the reason. The model's n-gram table (11.5 GB of the 4-bit build) is read from the checkpoint files on demand instead of being held in memory: 20.6 GB of weights instead of 32.1 GB, with identical output.
- Qwen4 decodes with its own next-token head (MTP) when the head lies in a `mtp` folder next to the weights, as mlx-vlm's `split_qwen4_exp_mtp` writes it. It works for a lone request without output constraints, penalties or a seed; the engine measures whether guessing pays and stops when it does not. 35B 4-bit on an M2 Max, 300-token greedy answers: JSON 101 tok/s (58 without the head), code 79 (58), English 72 (57), Russian 62 (57).

### Changed

- Qwen4: passes over several tokens or requests use MLX's own matmul kernels instead of mlx-vlm's; a two-token pass takes 20 ms instead of 27.

### Fixed

- Qwen4: rows of different length that decode together keep the model's sparse attention; mlx-vlm drops it for a row longer than 2048 tokens.
- The first token after a pause no longer waits for macOS to bring the weights back to the GPU. The engine keeps them resident for three minutes after the last request. Qwen4-35B-A3B on an M2 Max after 5 to 15 idle seconds: 0.2 s to the first token, 0.6 to 0.8 s before; Qwen3.6-35B-A3B: 0.13 to 0.15 s, 0.5 s before.
- WeMM-Embedding-Omni reserves 1.1 GiB more working memory. A full batch of long texts could pass the old reserve (5.38 GB used, 5.07 GB granted), and the system stops a process that does.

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

[0.2.1]: https://github.com/vbcherepanov/silica/releases/tag/v0.2.1
[0.2.0]: https://github.com/vbcherepanov/silica/releases/tag/v0.2.0
[0.1.0]: https://github.com/vbcherepanov/silica/releases/tag/v0.1.0
