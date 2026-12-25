# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.3] - 2026-12-25

### Changed

- A model stopped for swap loads the next time with its experts on disk, in the memory that was really free: its footprint at the stop less the swap growth counted against it, for that one load. It applies to a mixture-of-experts model with `--offload auto` and `--sizing auto`; a second stop in a row lowers the size, and a model stopped at its offload minimum is refused with `insufficient_memory`. The limits view marks such a model with `offload.for_swap_stop` and `offload.swap_ceiling_bytes`.
- A mixture-of-experts model that the Mac cannot hold whole because other applications use its memory now loads with its experts on disk instead of failing with `insufficient_memory`. The cache is sized to the memory available at that moment, only after idle models were evicted, and only with `--offload auto` and `--sizing auto`. The size lasts for that one load: the next load is planned afresh and takes all the memory if it is free. The limits view marks such a model with `offload.for_available_memory`.
- `insufficient_memory` for other applications carries `offload_minimum_bytes` in its details, and its message says when the model would not fit with its experts on disk either.

### Fixed

- Swap that other programs cause no longer stops a model. The swap growth counted against the engines is at most the growth of the memory they hold since the same baseline, so a program that starts next to a generating model does not end it. `swap_growth_bytes` in the limits view, the overview and the metrics is the counted figure, and `swap_system_growth_bytes` (and the gauge `silica:swap_system_growth_bytes`) is the system's. The log line of a swap stop names both and the growth of the engines' memory.
- An idle non-text engine no longer refuses every request with `overloaded` ("the engine is at its memory ceiling") after other programs on the Mac grew the system swap past the swap limit. Swap now counts against an engine the same way everywhere (admission, shedding, the expert cache, the fatal swap watch): only growth above a baseline that follows the swap while the engine is idle with an unchanged footprint. An idle engine admits the next request at once and no longer drops its expert cache because of other programs' swap. The `swapped_bytes` of a non-text engine's stats is now this figure (0 while idle), as it already was for text engines.
- A running engine is no longer held back, stripped of its caches or ended by the swap watch for swap that other programs caused. Swap that counts against an engine is now capped by how much its own footprint grew since the same baseline (the last idle reading, or the first reading when the engine starts under work), so another program starting next to a generating model no longer ends it. The `swap_limit_exceeded` log and failure message name the swap that counted and the system swap separately.

## [0.2.2] - 2026-12-25

### Added

- Qwen4-35B-A3B conversions made with mlx-lm (for example `mlx-community/Qwen4-35B-A3B-4bit`) load. Silica recognises the layout by the tensor names and converts the weights to the layout of mlx-vlm while loading; the n-gram table, which mlx-lm splits by hash head, is read from the files on demand like the other layout's. Only a table that has neither layout is refused, with a message that names both.
- `reasoning_effort` (or `reasoning: {"effort": "..."}`) reaches chat templates that read it; it used to be dropped. Values are `none`, `minimal`, `low`, `medium`, `high` and `xhigh`, and `off` is an alias of `none`. The engine translates the word per template, so Qwen4's template gets its own `xhigh`, `high`, `low` and `off`; a template that reads only `enable_thinking` gets `false` for `none` and `true` otherwise. An explicit `chat_template_kwargs` key always wins. Any other value is a 400 that names the allowed ones.
- `thinking_budget` (or `reasoning: {"max_tokens": N}`) caps the tokens a chat or vision model may spend on reasoning. A number sets the cap, `0` allows no reasoning, `"off"` lifts the limit, and `"auto"`, the default, is half of what the request may generate, so the answer keeps at least half of the output. At the cap the engine closes the thinking block and the answer follows. The server default is set with `--thinking-budget`, `engine.defaults.thinking_budget` or `models[].thinking_budget`, and the request value wins. `usage.completion_tokens_details` reports `reasoning_tokens`, and `thinking_budget`, `thinking_budget_auto` and `thinking_truncated` when they apply.
- Automatic sizing, `--sizing auto|fixed` (default `auto`, `memory.sizing` in the config). The engine memory figures, the KV budget, the working memory of non-chat models and the standby limits are derived from the machine, the model and what earlier loads measured, instead of fixed allowances. Measurements are kept per model variant in `calibration.json` in the state directory. `--sizing fixed` keeps the allowances of 0.2.1, and a model whose engine cannot be sized automatically falls back to them with a `sizing_fallback` warning.
- `--swap-limit`, `--cache-disk` and `hub.min_free` take `auto`, which is now their default. The swap limit is 1/64 of physical memory, the disk tier of the prefix cache is sized from the free space of its volume at every engine start, and the free space the model hub keeps back is 1 % of the models volume.
- Expert offload, `--offload auto|on|off` and `--offload-cache SIZE`. A mixture-of-experts model larger than the memory limit, such as Qwen4-35B-A3B or Qwen3.6-35B-A3B, keeps its experts in the weight files and reads the routed ones on demand through a cache in memory. `auto`, the default, pages only a model that does not fit; `on` needs `--sizing auto`. The admin API reports the expected speed of such a model.
- Qwen4 speed options, each with a switch and on by default: `--fast-path` (fused fast path of chat and vision models), `--ngram-readahead` (the n-gram rows of the next prompt chunk are read while the GPU runs the current one), `--ngram-resident-scales` (the scales and biases of the n-gram table stay in memory; unset, silica decides by whether the model fits), `--vision-prefill-plain`, `--qsa-prealloc-index`, `--mtp-wide-verify` (a guessed block at long context is checked in one pass) and `--mtp-head-prefill` (the head reads the end of the prompt before its first guess).
- MTP drafts when the temperature is above 0, not only for greedy answers. `--mtp-sampling speculative` (default) keeps the model's distribution; `match` is the other mode. Requests with a seed keep MTP drafting; `--mtp-seeded=false` restores plain decoding for them. `--mtp-draft-vocab full|short` picks the output matrix the head multiplies for a greedy guess.
- A checkpoint that carries the MTP head, for example in `mtp.safetensors`, is read as it is: the head is loaded into memory without splitting the checkpoint and nothing is written to the model folder. `--draft off` keeps the head unloaded.
- `--vision-prefill-tokens`, `--vision-checkpoint-tokens` and `--vision-prefill-rows` set the prompt step, the spacing of prefix-cache checkpoints and the number of prompts prefilled together for vision models. The first two take `auto`, which is the default.
- The gateway uses the Python runtime shipped next to its binary when no interpreter is configured, so it finds the app's built-in runtime when started from a console. The startup log names the interpreter and where it came from.
- App: a Thinking control in the model card (Model default, Off, Low, High, Maximum), saved per model and applied when the server starts. The limits view shows how each model was sized, warns when the system stopped an engine, and has Reset measured sizing, which forgets the calibration.
- `--allowed-hosts NAME` (repeatable) adds a `Host` name the gateway accepts, for example `host.docker.internal` for a container that reaches the gateway on the Mac. The values are added to `server.allowed_hosts` of the config file; a value with a scheme, port, path or wildcard stops the start. The admin API lists the names in force as `listen.allowed_hosts`.

### Changed

- The default KV budget is 25 % of the memory limit; 0.2.1 capped it at 8 GiB. With automatic sizing it is lowered to what the engine can grant under its hard limit.
- The app leaves the swap limit to the gateway unless you set it. A value of 1 GiB saved by 0.2.1, which was only the default, is read as automatic.

### Fixed

- The draft policy of the MTP head forgets a cost estimate for deeper guesses that it no longer measures (`--mtp-cost-recovery`, on by default). Before, one slow pass could hold the draft depth at one guess until the engine restarted. `--mtp-cost-recovery=false` keeps the 0.2.1 behaviour.
- The first pause of MTP drafting is 16 tokens instead of 64, and doubles while the text keeps failing. The decision to pause rests on about ten passes, so a short dip in acceptance used to cost 64 plain steps of an answer whose guesses were paying. The engine logs `mtp_paused` with the figures the decision was made on.
- Kernel kills of an engine are counted like failed loads and held off with the same backoff. After a kill at the memory limit the next plan keeps a larger working reserve.
- With `--sizing auto` a reranker or embedding engine is no longer killed by the kernel at the memory limit the gateway gave it. The limit stays above the footprint the engine had while loading and above its largest forward pass, which it measures at load and holds its passes to. A run that touched little memory no longer lowers the working memory below the probe's figure, and a kill while loading or serving only ever raises the next limit.
- Qwen4 checkpoints that carry the MTP head keep the experts of the model itself on disk. Before, the head's own experts made the engine give up on offload for the whole model.

### Security

- A request whose `Host` is not `localhost`, `127.0.0.1` or `[::1]` needs a token even when no token exists. Before, a gateway without tokens answered every client of the loopback listener, so a container that arrived as `host.docker.internal` was open. Such a request without a token gets 401 with a hint to run `silica token create --label NAME`, and that missing token does not count towards the lockout of the local client.
- Failed token checks are counted per client address and `Host` name. Before, they were counted per address, so a container that repeated a wrong token under `host.docker.internal` locked out the local CLI and the apps on `localhost`, which reach the gateway from the same address. A client that sends another client's `Host` name is not separated. A `Host` with square brackets around anything but an IP address, such as `[localhost]`, is refused with 403. `GET /admin/api/network` adds `tokens.hosts_required`.

Measured on an M2 Max with 64 GB and Qwen4-35B-A3B 4-bit (nace-ai weights), single runs: prompt reading 818 to 928 tok/s, against about 450 for 0.2.1 on the same weights; writing 53 to 68 tok/s, and 62 tok/s with MTP drafts against 46.5 tok/s without, +30 %.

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

[0.2.3]: https://github.com/vbcherepanov/silica/releases/tag/v0.2.3
[0.2.2]: https://github.com/vbcherepanov/silica/releases/tag/v0.2.2
[0.2.1]: https://github.com/vbcherepanov/silica/releases/tag/v0.2.1
[0.2.0]: https://github.com/vbcherepanov/silica/releases/tag/v0.2.0
[0.1.0]: https://github.com/vbcherepanov/silica/releases/tag/v0.1.0
