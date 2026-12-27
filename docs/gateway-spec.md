# Gateway specification (Go)

The gateway is the single user-facing binary, `silica`. It terminates HTTP, owns the model
registry and the engine processes, switches models automatically, exposes metrics and the admin API (a
local Unix socket, used by the native macOS app and `silica admin`). It never touches MLX: all inference goes through `docs/wire-protocol.md`.

## CLI

```
silica serve [MODEL_PATH] [flags]      start the server
silica models [--config FILE]          list configured and discovered models
silica search|pull|downloads|hub ...   model hub, see "Model hub"
silica version
```

`serve` flags (vLLM-compatible names where vLLM has one):

| flag | default | meaning |
|---|---|---|
| `--config FILE` | – | YAML config (below); flags override it |
| `--host` | `127.0.0.1` | loopback = plain HTTP; any other address = HTTPS only, see "Network access" |
| `--port` | `8000` | |
| `--api-key KEY` (repeatable) | – | config tokens for `/v1/*` (see "Tokens"); none and no managed tokens = open, loopback only |
| `--tls-cert FILE`, `--tls-key FILE` | – | operator-supplied certificate and key (PEM); reloaded when the files change |
| `--allowed-hosts NAME` (repeatable) | – | extra `Host` name to accept, such as `host.docker.internal`; added to `server.allowed_hosts`. A request under such a name always needs a token |
| `--allow-cidr CIDR` (repeatable) | – | accept only these client networks (loopback is always allowed) |
| `--admin-socket PATH` | `~/Library/Application Support/silica/admin.sock` | Unix socket of the admin API; empty disables it |
| `--hub-url URL` | `https://huggingface.co` (env `SILICA_HUB_URL`) | model hub base URL; HTTPS unless loopback, see "Model hub" |
| `--served-model-name NAME` (repeatable) | dir name | ids/aliases of positional `MODEL_PATH` |
| `--models-dir DIR` (repeatable) | – | every sub-directory with `config.json` or `*.safetensors` becomes a model, id = directory name |
| `--gpu-memory-utilization F` | `0.70` | fraction of physical RAM all engines together may use |
| `--memory-limit SIZE` | – | absolute alternative, e.g. `40GiB` |
| `--swap-limit SIZE` | `auto` | max growth of system swap usage while requests are running, measured from the last idle sample (see "Swap limit"); `auto` is 1/64 of physical memory (`1GiB` with `--sizing fixed`); `0` disables the check |
| `--sizing auto\|fixed` | `auto` | where byte amounts come from: the machine, the model and measurements, or the fixed allowances (see "Automatic sizing") |
| `--offload auto\|on\|off` | `auto` | experts of mixture-of-experts models on disk behind a cache in memory; `auto`: only for a model that does not fit the memory limit (see "Expert offload") |
| `--offload-cache SIZE` | derived | size of that expert cache; default: all the room the limit leaves next to the KV budget |
| `--require-available-memory` | `true` | refuse to load a model larger than the memory available right now (`=false` switches it off) |
| `--max-model-len N` | model default | |
| `--max-num-seqs N` | `32` | |
| `--kv-budget SIZE` | `25% of limit` | KV memory per engine; when unset, derived per model (see "Default KV budget") |
| `--compute-dtype MODE` | engine default (`auto`) | text models: activation dtype `native`, `float16` or `auto`; not passed to the engine while unset |
| `--vision-dtype MODE` | engine default (`auto`) | vision models: `auto`, `float16` or `native` (config: `modalities.engine.vision_dtype`) |
| `--moe-active-experts N` | trained number | experimental, mixture-of-experts text models: experts per token; `0` = unset |
| `--moe-rescale MODE` | engine default (`none`) | experimental, MoE text models: `none` or `token-alpha` |
| `--draft MODE` | engine default (`lookup`) | text models: prompt-lookup drafting `off` or `lookup`; vision models: `off` keeps the MTP head unloaded; not passed while unset |
| `--thinking-budget auto\|off\|N` | `auto` | chat and vision models: default reasoning token budget. `auto` is half of what the request may generate, `off` no limit, N >= 0 a number of tokens (0 allows no reasoning); not passed while unset, and the engine then uses `auto` |
| `--draft-seeded[=false]` | engine default (`false`) | text models: also draft requests with a seed and temperature above 0; not passed unless the flag is given |
| `--fast-path[=false]` | engine default (`true`) | chat and vision models: fused fast path; not passed unless the flag is given (see "Vision, MTP and fast-path options") |
| `--mtp-sampling MODE`, `--mtp-draft-vocab MODE`, `--mtp-depth-cost MODE` | engine default (`speculative`, `full`, `per_width`) | vision models with an MTP head; not passed while unset |
| `--mtp-wide-verify[=false]`, `--qsa-prealloc-index[=false]`, `--mtp-head-prefill[=false]`, `--mtp-cost-recovery[=false]`, `--mtp-warmup[=false]`, `--ngram-host-ids[=false]`, `--mtp-seeded[=false]` | engine default (`true`) | vision models (Qwen4 / MTP head); not passed unless the flag is given |
| `--vision-prefill-plain[=false]`, `--ngram-readahead[=false]` | engine default (`true`) | vision models (Qwen4); not passed unless the flag is given |
| `--fast-path-decode[=false]` | engine default (`true`) | vision models (Qwen4), needs `--fast-path`: the decode step and the MTP verify pass on the merged weights of the fast path; not passed unless the flag is given |
| `--fast-path-hyper[=false]` | engine default (`true`) | vision models (Qwen4), needs `--fast-path`, independent of `--fast-path-decode`: the hyper-connections of the decode step and the MTP verify pass as two Metal kernels, each of the 80 connections checked against mlx-vlm's ops on real text at engine start (all stay stock, with a warning that names the connection, if one differs); not passed unless the flag is given |
| `--decode-eval-stride auto\|N` | `auto` (1) | vision models (Qwen4): layers between hand-offs of queued work to the GPU in a decode or verify pass; `auto` is 1, as in mlx-vlm, until a measurement picks a better value; passed only as a number |
| `--ngram-resident-scales[=false]` | `auto` | vision models (Qwen4) whose probe reports `ngram_scales_bytes`; unset, the gateway decides and always passes an explicit value (see "N-gram scales") |
| `--vision-prefill-tokens auto\|N`, `--vision-checkpoint-tokens auto\|N` | `auto` | vision models; `auto` leaves the value to the engine (2048, the prefill step lowered to what the working memory holds), a number is used as given; N ranges in "Vision, MTP and fast-path options"; passed only as a number (`--vision-checkpoint-tokens 0` is a value) |
| `--vision-prefill-rows N` | engine default (`2`) | vision models; not passed while unset |
| `--max-queue N` | `512` | requests waiting in the gateway (all models) before 503 |
| `--request-timeout D` | `10m` | whole-request deadline |
| `--idle-ttl D` | `0` (never) | unload a model idle this long |
| `--cache-dir DIR` | `~/.cache/silica` | prefix cache root, one sub-directory per model |
| `--cache-disk SIZE\|auto` | `auto` | per-model disk tier limit; `0` disables the disk tier; `auto` (also the default) sizes it from free disk; unset, sized from the free space of the cache volume at every engine start (see "Prefix-cache disk budget") |
| `--response-cache` | off | answer an exact repeat of a request from disk without loading the model (see "Response cache") |
| `--response-cache-dir DIR` | `<state dir>/response-cache` | directory of the stored answers |
| `--response-cache-max-bytes SIZE\|auto` | `auto` | size cap; `auto` is the prefix-cache disk budget formula (10% of the volume stays free) |
| `--response-cache-ttl D` | `168h` | how long a stored answer is served |
| `--response-cache-max-entry-bytes SIZE` | `64MiB` | largest single answer; `0` means only the cache cap applies |
| `--response-cache-scope shared\|token` | `shared` | one cache for every token, or one per token |
| `--response-cache-allow-sampled` | off | also cache text requests that are not deterministic |
| `--response-cache-kinds LIST` | all | comma-separated kinds the cache stores (`chat,completions,embeddings,rerank,transcriptions,speech,images,separations`) |
| `--engine-python PATH` | env `SILICA_ENGINE_PYTHON` | interpreter that has `silica_engine` installed; when none of flag, YAML `engine.python` and env is set, the runtime shipped next to the binary is used (see below) |
| `--log-level` | `info` | |

## Config file

```yaml
server:
  host: 127.0.0.1
  port: 8000
  api_keys: ["sk-local"]      # or labelled: [{key: sk-ide, label: ide}, "sk-plain"]
  # admin_socket: ~/Library/Application Support/silica/admin.sock   # empty disables
  max_queue: 512
  request_timeout: 10m
  write_timeout: 30s          # deadline of every single response write/flush; 0 disables
  # tls: {cert_file: /etc/silica/server.crt, key_file: /etc/silica/server.key, min_version: "1.3"}
  # allow_cidrs: []           # global allow-list of client networks; empty = everybody; loopback always allowed
  # allowed_hosts: []         # extra Host names accepted; a request under one of them always needs a token
  # auth: {max_failures: 10, window: 1m, lockout: 1m, max_lockout: 1h}
  # max_connections: 1024
memory:
  utilization: 0.70          # or: limit: 40GiB
  sizing: auto               # or fixed: the fixed allowances; see "Automatic sizing"
  swap_limit: auto           # 1/64 of physical memory (1GiB with sizing: fixed); a size sets it; 0 disables;
                             # this is NOT the model-swapping `swap:` section below
  require_available: true    # load admission by really available memory
engine:
  python: /path/to/engine/.venv/bin/python
  cache_dir: ~/.cache/silica
  # cache_disk: 48GiB   # a size, 0 (disk tier off) or auto (default, free-space based); anything else is a config error
  load_timeout: 5m
  standby: 1            # engines kept started per interpreter and tier (imports done), 0 = every load starts cold
  standby_tiers: 3      # at most this many kernel-limit classes per interpreter
  standby_idle: 10m     # a tier nobody loaded a model from for this long loses its standbys
  probe_timeout: 20s         # one `--probe` of a model folder
  probe_concurrency: 4
  defaults: {max_num_seqs: 32, kv_budget: 6GiB, max_lanes: 2}
  # Optional engine defaults, not passed while unset: compute_dtype (native|float16|auto), moe_active_experts (N),
  # moe_rescale (none|token-alpha), draft (off|lookup), draft_seeded (bool), thinking_budget (auto|off|N >= 0), fast_path (bool); a model's own keys of the same names win. See "Dtype and MoE options".
  # The vision and MTP options (mtp_sampling, ..., vision_prefill_rows, incl. mtp_seeded and ngram_resident_scales: true|false, unset = auto) are set under modalities.engine and per model; see "Vision, MTP and fast-path options".
models_dir: [/path/to/models]
models:
  - id: qwen3-1.7b
    path: /path/to/models/Qwen3-1.7B-4bit
    aliases: [gpt-4o-mini]
    pinned: false
    idle_ttl: 15m
    max_num_seqs: 32
    max_model_len: 32768
    kv_budget: 6GiB
    chat_template_kwargs: {enable_thinking: false}
    compute_dtype: float16   # also vision_dtype, moe_active_experts, moe_rescale, draft, draft_seeded
    offload: auto            # or on / off; offload_cache: 8GiB sets the expert cache; also in engine.defaults
default_model: qwen3-1.7b
hub:                         # optional; see "Model hub" for every key
  url: https://huggingface.co
  max_downloads: 2
  min_free: auto             # 1% of the models volume; a size sets it
routing:                     # optional; see "Routing rules"
  enabled: true
  min_dwell: 1m
  # state_file: ~/Library/Application Support/silica/routing.json
  rules:
    - name: short chat to the small model
      when: {requested_model: [auto], prompt_chars: {max: 4000}, has_tools: false}
      use: [qwen3-1.7b]
response_cache:             # optional; off by default; see "Response cache"
  enabled: false
  # dir: ~/Library/Application Support/silica/response-cache
  max_bytes: auto            # or a size such as 20GiB
  ttl: 168h
  max_entry_bytes: 64MiB
  scope: shared              # or token
  allow_sampled: false
  kinds: {chat: true, completions: true, embeddings: true, rerank: true, transcriptions: true, speech: true, images: true, separations: true}
swap:
  min_resident: 30s          # a model that still has traffic is not drained before this
  fallback_to_default: false # unknown model name → default model instead of 404
```

### Dtype and MoE options

Seven engine load options can be set per model and as a default. A model's own value wins over the default;
a value that is not set is not passed, so the engine keeps its own default and behaviour is unchanged.

| Option | Values | Default scope | Engine flag |
|---|---|---|---|
| `compute_dtype` | `native`, `float16`, `auto` | `engine.defaults.compute_dtype`, `--compute-dtype` | `--compute-dtype` (text models) |
| `vision_dtype` | `auto`, `float16`, `native` | `modalities.engine.vision_dtype`, `--vision-dtype` | `--vision-dtype` (vision models) |
| `moe_active_experts` | integer >= 1 (`0` = unset); the engine checks it against the model's expert count | `engine.defaults.moe_active_experts`, `--moe-active-experts` | `--moe-active-experts` (experimental) |
| `moe_rescale` | `none`, `token-alpha` | `engine.defaults.moe_rescale`, `--moe-rescale` | `--moe-rescale` (experimental, needs the engine fast path) |
| `draft` | `off`, `lookup` | `engine.defaults.draft`, `--draft` | `--draft` (text and vision models) |
| `draft_seeded` | `true`, `false` | `engine.defaults.draft_seeded`, `--draft-seeded` | `--draft-seeded` / `--no-draft-seeded` |
| `thinking_budget` | `auto`, `off` or integer >= 0 (`0` is a value; unset is not passed and the engine uses `auto`) | `engine.defaults.thinking_budget`, models[].`thinking_budget`, `--thinking-budget` | `--thinking-budget` (text and vision models) |

They travel as command-line flags, or as the same keys of the `load` frame when a standby engine takes the
model. Which ones a model's engine gets depends on its kind: a chat model gets `compute_dtype`, the MoE and the
draft options, a vision model `vision_dtype` and `draft` (`off` keeps its MTP head unloaded), other kinds none; a model of unknown kind (not yet probed or
loaded) gets whatever is set. Config validation (exit 2, naming the field) rejects an unknown mode, a negative
`moe_active_experts` or `thinking_budget`, MoE options or `draft_seeded` on a model whose configured `kind` is not `auto` or `chat`, and `draft` or a `thinking_budget` on a model whose `kind` is not `auto`, `chat` or `vision`.
`GET /admin/api/models` shows the effective values per model as `engine_options`
(`compute_dtype`, `vision_dtype`, `moe_active_experts` (null = trained number), `moe_rescale`, `offload` (`on` or `off` as resolved for the next load), `offload_auto`, `offload_available` (false: the model has no experts that can stay on disk), `offload_cache_bytes`, `draft`, `draft_seeded`, `thinking_budget` (a number, "auto" or "off"; null = unset, the engine uses auto), and `set`, the
flags actually passed). The same object also carries the effective `fast_path` and the vision options of the next
section (engine default when unset); their flags appear in `set` too.

### Vision, MTP and fast-path options

Fourteen more engine load options follow the same rules as above: a model's own value wins over the default, unset is
not passed (the engine default applies), booleans are rendered `--name` / `--no-name` (JSON booleans in the `load`
frame), and they are set under `modalities.engine` (default of all vision models) and `models[]` (one model), except
`fast_path`, which is `engine.defaults.fast_path` and `models[].fast_path`. A chat model gets only `fast_path` of them,
a vision model gets all of them, other kinds none; a model of unknown kind gets what is set. Config validation
(exit 2, naming the field) rejects an unknown mode and an out-of-range number; it does not reject them by kind.
"Changes outputs" says what the option does to the answer.

| Option / flag | Values, default | Changes outputs |
|---|---|---|
| `mtp_sampling` / `--mtp-sampling` | `speculative` (default), `match`: how a sampled answer treats the MTP head's guesses | `speculative` no (keeps the model's distribution); `match`: sampling stream |
| `mtp_draft_vocab` / `--mtp-draft-vocab` | `full` (default), `short`: output matrix the head multiplies for a greedy guess | no (only the acceptance of guesses) |
| `mtp_depth_cost` / `--mtp-depth-cost` | `per_width` (default), `legacy`: how the MTP draft policy prices a pass; `per_width` measures each width of 1 to 4 guesses, drops samples taken under foreign load and keeps the price of a plain step fresh | no (only the guesses) |
| `mtp_warmup` / `--[no-]mtp-warmup` | bool, default `true`: when the engine is ready, a verify pass of every width and the MTP head run once on a dummy prompt, so the first pass of a width does not compile its kernel | no |
| `ngram_host_ids` / `--[no-]ngram-host-ids` | bool, default `true`: Qwen4 with an MTP head computes the n-gram rows of a decode step on the host from the token history; compared with the model's ids on the first calls after load (all calls with `SILICA_NGRAM_HOST_IDS_CHECK=1`) and dropped with a warning at the first difference | no |
| `mtp_wide_verify` / `--[no-]mtp-wide-verify` | bool, default `true`: check a guessed block at long context in one pass | rounding only |
| `qsa_prealloc_index` / `--[no-]qsa-prealloc-index` | bool, default `true`: Qwen4 indexer keys in an in-place buffer | no |
| `mtp_head_prefill` / `--[no-]mtp-head-prefill` | bool, default `true`: the head reads the end of the prompt first | no (only the guesses) |
| `vision_prefill_plain` / `--[no-]vision-prefill-plain` | bool, default `true`: gate projections of a long chunk multiplied whole | rounding only (the engine checks it at load) |
| `ngram_readahead` / `--[no-]ngram-readahead` | bool, default `true`: read the next chunk's n-gram rows early | no |
| `mtp_cost_recovery` / `--[no-]mtp-cost-recovery` | bool, default `true`: the MTP draft policy forgets a cost estimate for deeper guesses that it no longer measures, so one slow pass cannot hold the draft depth at one guess until the engine restarts; `false` keeps the estimate as measured (the behaviour of 0.2.1) | no (only the guesses) |
| `mtp_seeded` / `--[no-]mtp-seeded` | bool, default `true`: requests with a seed keep MTP drafting; `false` restores the old behaviour | no |
| `ngram_resident_scales` / `--[no-]ngram-resident-scales` | `auto` (default, unset), `true`, `false`: n-gram scales and biases kept in memory (2.56 GB on the 35B model); see "N-gram scales" | no |
| `fast_path` / `--[no-]fast-path` | bool, default `true`: fused fast path of chat and vision models | rounding only |
| `vision_prefill_tokens` / `--vision-prefill-tokens` | `auto` (default, also unset) or 64..32768: prompt tokens per prefill step. `auto` is 2048 lowered by the engine to what its working memory holds; a number, 2048 included, is used as given. `auto` in `models[]` overrides a number of `modalities.engine` | no |
| `vision_checkpoint_tokens` / `--vision-checkpoint-tokens` | `auto` (default, also unset: 2048), `0` or 8..1048576; `0` is passed (only the checkpoint at the end of a prompt) | no |
| `fast_path_decode` / `--[no-]fast-path-decode` | bool, default `true`, needs `fast_path`: Qwen4 decode step and MTP verify pass on the merged weights of the fast path (compared with mlx-vlm's forward at load, left off with a warning above 2e-2) | rounding only |
| `fast_path_hyper` / `--[no-]fast-path-hyper` | bool, default `true`, needs `fast_path`: the hyper-connections of the Qwen4 decode step and MTP verify pass as Metal kernels (every connection compared with mlx-vlm's ops on real text at load; left off with a warning when one differs by more than 1e-2 or less than half of its outputs are bit-equal) | rounding only |
| `decode_eval_stride` / `--decode-eval-stride` | `auto` (default, also unset) or an integer >= 1: layers between hand-offs of queued work to the GPU in a decode or verify pass. `auto` is 1 (mlx-vlm's own) until a measurement on the real model picks a better value; `auto` in `models[]` overrides a number of `modalities.engine` | no |
| `vision_prefill_rows` / `--vision-prefill-rows` | integer >= 1 (`0` = unset), default `2`: prompts prefilled together | no |

Sizes accept `KiB/MiB/GiB` and `KB/MB/GB`. Durations use Go syntax. Invalid config = exit 2 with
a message naming the field.

## Model lifecycle and automatic switching

States: `unloaded → loading → ready → draining → stopping → unloaded`, plus `failed`
(load error or crash; the error text is kept; the next request retries the load).

What follows in this section and in "Limits" is the arithmetic of `memory.sizing: fixed`. With the default
`memory.sizing: auto` the same quantities exist but are derived instead of fixed: see "Automatic sizing" for
what replaces each of them.

Footprint of a model = `sum(*.safetensors in path) × 1.05 + kv_budget + 512MiB scratch + 1GiB
process overhead` (the weights exclude the n-gram scales while those are not resident, see "N-gram scales"). The engine is started with `--hard-limit-bytes = footprint` (the kernel kills
the process when its whole footprint — resident + compressed + swapped, CPU and GPU — exceeds it),
`--memory-limit-bytes = footprint − 1GiB` (MLX memory: weights + KV + scratch) and
`--swap-limit-bytes = memory.swap_limit`. The swap flag is always passed, also as `0`: the engine
has its own non-zero default, and `0` means "not checked".

The footprint is a **ceiling** (the hard limit), not what a model is charged. Admission reserves what the
model really needs, and `memory.limit` bounds the sum of those reservations:

- a chat or vision model reserves `weights × 1.05 + 512MiB + 1GiB + 256MiB headroom + the KV its running
  requests were admitted with`, raised to the engine's measured footprint (`stats.footprint_bytes` + 256MiB
  headroom) when that is larger, and never above its hard limit. A request is admitted with
  `(prompt_tokens_estimate + max_tokens (1024 when absent)) × sequences × kv_bytes_per_token + state_bytes_per_seq`,
  capped by the model's KV budget; while the engine has not reported `kv_bytes_per_token` (hybrid models before
  their first ready) it reserves `min(kv budget, 1GiB)`;
- a model without a KV cache (embedding, rerank, asr, tts, image) reserves its whole footprint;
- loading a model reserves the same figure (with the KV need of the request that triggered the load), so six
  small models whose hard limits sum to 55 GB all stay loaded under a 45 GB limit;
- a model is evicted only when a real request cannot be admitted otherwise: a load whose reservation does not fit,
  or a request on a ready model whose KV need does not fit. Victims go cheapest first: idle before busy, then
  by idle time divided by reload time (the measured `load_ms`, else about 2 s per GiB of weights), so a model
  that is slow to bring back outlives one that is cheap;
- with `memory.require_available: true` a load does not wait for a victim to finish stopping when the Mac
  already reports enough available memory.

Invariant: the sum of reservations of all models that are not `unloaded`/`failed` never exceeds the global memory
limit (engines being stopped are left out when `require_available` is on). Real memory use is bounded by the
per-process hard limits and the swap watch; the reservation is what the gateway promises, the hard limit is the
safety net. `admin` shows both (`footprint_bytes` = ceiling, `reserved_bytes` = current reservation).

### Standby engines

Starting a Python engine costs 1-2.5 s of process start and imports before any weights load. With
`engine.standby: N` (default 1) the gateway keeps N engines per interpreter and tier started in standby mode
(`python -m silica_engine --standby`, see wire-protocol.md "Standby"): imports done, socket connected, no model.
A load takes one, sends the `load` op with the settings the command line would carry, and only after the load
finishes starts the replacement (its imports would compete with the weights for CPU and disk).

**Tiers.** macOS fixes a process's kernel footprint limit when it is spawned and an unprivileged process cannot
lower it afterwards (`memorystatus_control` answers EPERM for the process itself and for its parent; verified), so
a standby carries the limit of its tier for life. A standby may serve a model only when its ceiling `C` covers
the model's own hard limit `L` within the bound `L <= C <= min(max(1.25 x L, L + 1 GiB), L + 2 GiB)` (L in whole
MiB; with `sizing: auto` the two byte amounts are 1/64 and 1/32 of physical memory and the 256 MiB grid below is
1/64 of the largest power of two not above `L`, see "Automatic sizing"); otherwise the model starts cold with its exact limit. A standby that still declines the load (`refused` frame:
its own check of the ceiling) goes back to the pool and the model starts cold; the reason is logged. The gateway clusters the hard limits of the known models of an interpreter into at most
`engine.standby_tiers` (default 3) tiers: as few clusters as possible, each ceiling the largest limit of its cluster
rounded up to 256 MiB (in whole MiB, as the kernel takes it), every member within the bound; when more tiers are
needed the ones serving the most models are kept and the other models start cold. Tiers are recomputed at start
and before every load.

**Which tiers are warm.** At start the tiers of the default model of every kind (chat, vision, embedding, rerank, asr, tts, image) are warmed,
except the largest tier of an interpreter, which is never pre-warmed. Every load keeps its own tier filled; a tier no model was loaded from for
`engine.standby_idle` (default 10 min) loses its standbys and is not refilled. The first load of a tier that is
not warm is cold. Each live standby holds about 512 MiB, counted in `memory.reserved_bytes` (with `sizing: auto`:
the `footprint_bytes` of its `standby` frame, at least the measured runtime).

**What bounds a model.** Inside the tier's kernel limit, the memory limit the engine enforces itself
(`memory_limit_bytes`, the model's own footprint minus the process overhead) bounds the model. A standby that
fails to start (an engine without standby support) is retried after 30 s, its absence only means cold starts.
The engine reports two limits in `ready.limits`: `hard_limit_bytes` (what it polices for the model) and `kernel_ceiling_bytes` (the kernel limit in force; equal on a cold engine). The gateway takes the ceiling for the kernel limit and falls back to `hard_limit_bytes` when the engine does not send it. Standbys are started with `--preimport` naming the stacks of kinds loaded within `standby_idle` (vision -> `vision`, tts -> `tts`, asr -> `speech`); chat, embedding, rerank and image need none. `cache_dir` is always passed (a per-model directory under `engine.cache_dir`, when that is set); `cache_disk_bytes` stays 0 with the disk tier off, so the engine keeps its warm tokenizer/probe cache there without enabling the prefix disk tier.

`GET /admin/api/models` shows, for a running model, `kernel_limit_bytes` (= `hard_limit_bytes`: the kernel limit in force,
the tier's ceiling for an engine that was a standby), `own_hard_limit_bytes` (what its size calls for) and `soft_limit_bytes`;
`GET /admin/api/limits` shows `models[].kernel_limit_bytes` and `global.standby_tiers` (interpreter setting,
`ceiling_bytes`, `ready`, `held`, `warm`, `last_used_at`, the models it serves). The log line `engine launched`
gives per load whether a standby served it, `took_ms`, the engine's own `engine_load_ms` and the steps on the gateway side (`media_ms`, `take_ms`, `send_load_ms`, `engine_wait_ms` = load frame written to ready read, `start_ms` and `handshake_ms` on the cold path); `standby engine ready`
gives `imports_ms`; the engine's log lines carry the real model id after the load.

### Swap limit

macOS has no per-process swap cap, and the per-process "compressed" counter is unreliable for MLX
memory (it stays high after the kernel has decompressed the pages). The swap limit is therefore
measured on the whole system and enforced by stopping engines.

The gateway samples `sysctl vm.swapusage` (field `used`) once per second (from `Manager.Run`).
The baseline is the swap used when the gateway starts; the system growth is `max(0, used − baseline)`.
The baseline also records the memory the engines hold: the `stats.footprint_bytes` of each engine that
holds memory, and for one that has not reported yet (an engine reports nothing before it is ready, so
one that is loading) the hard limit its load was planned with, the most it may take. The growth counted
against the engines is `min(system growth, max(0, memory the engines hold now − memory they held at the
baseline))`: an engine cannot push out more memory than it took, so swap that another program caused
while the engines' memory stayed flat counts as 0. The limit below is checked on the counted growth.
The limit applies only while work is running: at every sample where no engine has work (no request in
flight or waiting and no load in progress) the check is skipped and the baseline is moved to the current
system swap, so swap that other apps push up while silica is idle never stops a model; growth is
measured from the last idle sample once a request starts. `GET /admin/api/limits` `global` carries
`swap_enforcing` (true while work is running and the limit is above 0) and `swap_limit_note`, the text
for apps to show verbatim: "the swap limit applies only while requests are running; it does not trigger
when idle". When
`growth > memory.swap_limit` (limit above 0) and at least one engine is serving (`ready` or
`draining`), the gateway stops one victim through the normal stop path:

1. unpinned engines with no in-flight requests;
2. otherwise unpinned engines with in-flight requests;
3. only when every engine is pinned: pinned idle engines, then pinned busy ones.

Inside a group the engine with the largest actual footprint (`stats.footprint_bytes`) goes first.
In-flight requests of a busy victim fail like on an engine crash (503 `engine_crashed`, the error
text names the swap limit). The eviction is logged (model id, footprint, growth, limit) and counted
in `silica:memory_evictions_total{reason="swap"}`. No further eviction happens until the victim has
stopped; once it has, the baseline is set to the current swap used and the memory the engines hold
then (swap already written does not come back at once, without this the gateway would evict every
engine and then refuse forever). The log line names the counted growth (`swap_growth_bytes`), the
system growth (`swap_system_growth_bytes`) and the growth of the engines' memory
(`own_memory_growth_bytes`). The failed request is a retryable 503 with `Retry-After: 5`.
The victim returns to `unloaded` and is loaded again on the next request. If the swap usage cannot
be read, the limit is not enforced (one warning is logged). The engines' own `swapped_bytes` are
not summed any more. The overview field `memory.engine_swapped_bytes` carries the counted growth;
`silica:swap_growth_bytes` is the same value as a gauge, and `silica:swap_system_growth_bytes` the system
growth. `GET /admin/api/limits` `global.swap_growth_bytes` is the counted growth and
`global.swap_system_growth_bytes` the system growth.

A model that can keep its experts on disk (`offload: auto`, `--sizing auto`) and was stopped for swap
remembers a one-load ceiling: its actual footprint at the stop less the swap growth counted at the stop,
never below its offload minimum. Its next load is planned under the lower of that, the memory limit
and the user's cap, as in "Expert offload"; the load after it is planned afresh. A second stop under
the ceiling lowers it from the latest figures. A model stopped for swap while it ran at its offload
minimum has no smaller plan: its next load is refused with the usual `insufficient_memory` that names
the offload minimum, and that ends the ceiling. A model that cannot offload is not affected.

### Load admission by available memory

With `memory.require_available: true` (default), before memory is reserved for a load the gateway
reads the memory the Mac can give right now: `(vm.page_free_count + vm.page_purgeable_count + vm.page_pageable_external_count) × hw.pagesize`. If the model's footprint
is larger, the normal eviction rules apply as if memory were short (unloading idle unpinned models
of this gateway frees real memory). If that cannot help, the load fails with
`insufficient_memory` (HTTP 503): `… needs N bytes, the Mac has M bytes available right now`. The
check happens once, at load time, not continuously. If the counters cannot be read, the check is
skipped.

A mixture-of-experts model that can keep its experts on disk (see "Expert offload") is refused only after one more
step. When the Mac is short because other applications hold the memory, nothing evictable covers the gap and the
reclaim grace after an engine exit has passed, the load is planned again under a ceiling of what the Mac can give
it, the available memory plus what is being torn down or can still be evicted, never above the memory limit or
the model's `memory_cap_bytes`. The model then loads with its experts on disk and the cache sized to that
ceiling, by the same plan as any offload. The rule applies to `offload: auto` under `--sizing auto`; with `off`,
with `--sizing fixed`, for any other model and with `require_available: false` the load is refused as before.
Idle models are evicted first: a model that fits whole once they are gone loads whole. The ceiling is not a
margin-adjusted figure: the admission check already loads a model whose need is at most the available memory, and
the hard limit it is planned under carries the sizing margins. The ceiling belongs to that one load. It is not a
`memory_cap_bytes`, is never stored in the limits or the calibration, and is dropped when the engine unloads, exits
or fails, or when the request that wanted the load leaves; the next load is planned afresh. It is logged once as
`load planned with the experts on disk for lack of available memory`. If even the smallest cache does not fit,
the load is refused as above and the error adds `with its experts on disk it needs at least X, which is not
available either`.

### Kernel kills

When an engine process dies from SIGKILL that the gateway did not send, the model becomes `failed`
and its error text says the kernel killed it at its memory limit and includes the hard limit in
bytes, e.g. `engine exited: engine killed by the kernel at its memory limit (hard limit
8068792320 bytes): signal: killed`. The same text is used when this happens during load.

Kernel kills in a row are counted like failed loads: from `load_fail_threshold` on the model is held off with the
same backoff, and a successful stop, an operator's load or a rescan clears the count. What a kill changes in the
next plan is in "Automatic sizing".

`Acquire(ctx, modelID)` (called per request):

1. `ready` → `inflight++`, return the engine client.
2. `loading`/`draining`/`stopping` → wait for the state to change (ctx deadline applies).
3. `unloaded`/`failed` → reserve memory, then load:
   - if the footprint is larger than the global limit → error `model_too_large` (HTTP 400);
   - if its reservation fits now → load;
   - otherwise pick victims among `ready`, not pinned models (cheapest to bring back first, see above) until
     enough memory would be free. Victims with `inflight == 0` are stopped at once. Victims with
     traffic are switched to `draining` (no new requests are admitted to them) once they have
     been resident for `swap.min_resident`; they stop when `inflight` reaches 0;
   - if pinned models alone make it impossible → error `insufficient_memory` (HTTP 503).

Requests waiting in `Acquire` count against `max_queue` and the request deadline; on deadline
they get 503 with `Retry-After`. Only one load runs at a time (weights loading is disk and
memory heavy). `idle_ttl` unloads idle unpinned models. Engine crash: every in-flight request
for it fails with 503 (`engine_crashed`), state becomes `failed`; no automatic restart loop — the
next request (or the admin API) triggers a new load.

Load circuit breaker: a model whose loads keep failing must not hold the single load slot of every
other model. After 2 consecutive failed loads (`DefaultLoadFailThreshold`) the model's circuit opens:
requests that would load it are refused at once, without starting an engine, with 503
`model_load_backoff` and `Retry-After` set to the remaining hold-off (rounded up to whole seconds).
The hold-off starts at 10 s (`DefaultLoadBackoffBase`), doubles with every further failed load and is
capped at 5 min (`DefaultLoadBackoffMax`). It is reset by a successful load, by an admin load or
activate of the model, and by any change of its limits override or of the global limits. The error
matches both "load failed" and "load backoff", so routing rules skip the candidate like any other failed load.

Stopping an engine: send `shutdown`, wait up to 20 s for `bye`/exit, then SIGTERM, then SIGKILL
after 5 s more. Gateway shutdown (SIGINT/SIGTERM): stop accepting, wait up to 30 s for in-flight
requests, then stop every engine as above.

### Automatic sizing

`memory.sizing: auto` (the default; flag `--sizing`) derives every byte amount from the machine, the model or a
measurement. `memory.sizing: fixed` keeps the fixed allowances described elsewhere in this document, byte for
byte. Fixed is also what a model gets, with a `sizing_fallback` warning naming the reason, when physical memory
cannot be read, when its engine does not list the `sizing` feature in its probe, or when the runtime of its
interpreter cannot be measured.

**One function.** The gateway and the engine compute the KV budget an engine grants under a hard limit with the
same integer arithmetic (`GrantedKV`, defined in docs/wire-protocol.md "Automatic sizing"; both are tested against
docs/sizing-vectors.json). Its inputs are the hard limit, the weights, the idle footprint of the loaded model
(baseline), the footprint of the bare runtime, the number of KV layers and a floor for the working reserve. The
gateway plans a load with the inverse: `PlanHard(kv)` is the smallest hard limit in whole MiB under which
`GrantedKV >= kv`.

The number of KV layers is the count of layers whose cache grows with the prompt. Before the first load it is
read from config.json: `num_hidden_layers`, less the `linear_attention` entries when `layer_types` lists every
layer (a hybrid model keeps KV only in its attention layers: 10 of the 40 of Qwen4). The count the engine
reports in `ready.memory.kv_layers` then replaces it; it is a fact of the model, so the latest report stands and
a report without a count leaves the recorded one.

| Quantity | `fixed` | `auto` |
|---|---|---|
| hard limit of a model | `weights x 1.05 + kv + 512 MiB + 1 GiB` | `PlanHard(kv)` |
| idle need of a loaded model | `weights x 1.05 + 512 MiB + 1 GiB` | measured baseline; before the first load `weights x 1.05 + runtime` |
| headroom on top of a need | 256 MiB | 2% of the model's hard limit; once loaded, the engine's `pass_reserve_bytes` |
| smallest KV budget | 256 MiB | state of one sequence with 1024 tokens of context (0 while the per-token cost is unknown) |
| derived KV budget | the formula in "Derived KV budget" | 25% of the memory limit, lowered to `GrantedKV(limit)` when that is less |
| one request of unknown KV cost | 256 MiB | 1/8 of the KV budget |
| MLX memory limit sent to the engine | hard limit - 1 GiB | not sent: the engine derives it |
| scratch of a non-chat model | probe `scratch_bytes`, else 1 GiB | 1.25 x the engine's measured largest pass (`pass_bytes`) when it reports one; else 1.25 x the working peak, never below the probe value; with neither, 1 GiB with a warning |
| least hard limit of a non-chat or vision model | none | the highest footprint seen before `ready` (`load_peak_bytes`) with the footprint margin of 3 % of the limit above it; after a kill while loading, 1.5 x the limit it died at |
| standby ceiling above a model's limit | at least 1 GiB, at most 2 GiB | at least 1/64, at most 1/32 of physical memory |
| standby ceiling grid | 256 MiB | 1/64 of the largest power of two not above the limit, whole MiB |
| a live standby reserves | 512 MiB | the footprint of its `standby` frame, at least the runtime |
| `memory.swap_limit: auto` | 1 GiB | 1/64 of physical memory |
| `hub.min_free: auto` | 1 GiB | 1% of the models volume (in both modes; 1 GiB when the volume cannot be read) |

On a 64 GiB Mac the standby rule equals the fixed one for hard limits from 16 GiB up to 32 GiB. The values that
stay constants are ratios and counts (`max_num_seqs` 32, 25% of the limit, the percentages above).

**Runtime.** At start, and after a rescan that adds an interpreter, the gateway starts one short-lived standby
engine per interpreter that has a sizing-capable model, without a kernel limit, reads `footprint_bytes` and
`engine_version` from its `standby` frame and stops it (log `engine runtime measured`). Loads of that
interpreter wait for it. The runtime used in a plan is the largest of this measurement and the runtimes engines
of the same interpreter, engine version and pre-import stack reported in `ready.memory`.

**What an engine is told.** An engine whose probe lists `features: ["sizing"]` is started with `sizing`
(`auto` or `fixed`) and, after a kill at the limit, `working_reserve_bytes`; in `auto` it gets no
`memory_limit_bytes`. An engine without the feature gets neither option (an unknown option is fatal to it) and
is planned with the fixed allowances. Standbys of a sizing-capable interpreter are started with `--sizing`.

**The engine's answer.** `ready.limits.kv_budget_bytes` is what the engine granted. When it is less than what
the gateway planned, the granted value is what requests can lease (`active_kv_budget_bytes`); the plan of the
next load is unchanged. `ready.memory` and the lifetime peaks of `stats` go to the calibration, and the loaded
model's idle need and headroom become the measured baseline and pass reserve. A measurement never sets
`reload_required`: that flag compares the next plan with the plan the engine was started from.

**Calibration.** `calibration.json` in the state directory (version 1, mode 0600, written atomically) keeps, per
interpreter runtime and per model variant, the largest values seen. A variant is keyed by the model files
(SHA-256 over `config.json` and the name, size and modification time of every `*.safetensors` and `*.gguf`), the
engine version, the MLX version and the options that change memory (kind, compute dtype, vision dtype, fast
path, resident n-gram scales, MoE active experts, draft mode); a change of any of them is a miss, and the model
is planned from the prior again. Before the first `ready` of a run the MLX version is not known, so the lookup
takes the newest record of any MLX version. A file that cannot be decoded strictly is moved to
`calibration.json.corrupt-<UTC>` and ignored; a file written on a machine with a different amount of physical
memory is dropped. `DELETE /admin/api/limits/calibration` (admin socket) forgets everything and returns the
limits view; models that hold no memory are planned anew at once.

The baseline, the working peak, the load peak and the measured pass guard against a kernel kill and are kept as maxima. For an engine that is not
on MLX (llama.cpp, chat and embedding) the baseline in `ready.memory` already holds the context it allocates at
load, reported as `kv_planned_bytes`; the calibration keeps the baseline without it, because the plan adds the KV
budget to the idle footprint, and uses the working peak as reported (what the engine rose above that baseline).

**Working memory per prompt token.** `activation_bytes_per_token` of `ready.memory` and `stats` only shortens the
prompt steps of an engine, so it is not kept as a maximum: a variant keeps its last 3 readings
(`activation_samples`) and the next load is given the highest of them as `activation_bytes_per_token`
(`--activation-bytes-per-token`), only when the probe lists the feature `"activation"` and the model is sized
automatically. An engine that is given a value starts from it and reports it back unless it measures more, so a
report at or below what was sent is not a reading, and every 4th load of a variant is sent without the value: the
engine then starts from its own estimate and its report is one. A single high reading therefore leaves after
three newer ones. A record written before the readings were kept counts its one figure as the first reading.

**Token steps of vision models.** `vision_prefill_tokens` and `vision_checkpoint_tokens` are passed only when a
number is set. Unset and `auto` pass nothing: an engine with `"activation"` derives the value, an older engine
keeps its fixed 2048, as before.

#### Expert offload

A mixture-of-experts model that does not fit the memory limit can still run: its experts stay in the weight
files and the engine keeps a cache of them in memory. Nothing is repacked and no swap is involved. It needs an
engine whose probe lists the `offload` feature and describes the experts (`offload` object: `experts_bytes`,
`expert_bytes`, `layers`, `experts`, `experts_per_token`), a model of kind `chat` or `vision`, and automatic
sizing.

Option `offload` (`engine.defaults.offload`, models[].`offload`, `--offload`): `auto` (the default), `on` or
`off`. `offload_cache` (same places, `--offload-cache`) sets the size of the cache; unset, it is derived.
Validation rejects an unknown mode, and `offload: on` or an `offload_cache` on a model whose `kind` is not
`auto`, `chat` or `vision`.

The plan of a model, in the order it is made:

1. The model is planned with all its weights in memory, as always (KV budget, n-gram scales).
2. Offload is on when the option is `on`, or when it is `auto` and the model does not fit under its ceiling (the
   memory limit, or the model's `memory_cap_bytes` when lower) with the smallest KV budget. `off` never pages; a
   model that does not fit is then refused as before.
3. With offload on, the weights that count are `weights_bytes − experts_bytes` plus the cache. A derived KV
   budget is its usual size, at most 1/4 of the room those resident weights leave and never below the smallest
   budget; a budget set in the configuration or by an override is used as given. The cache takes all the
   remaining room (`ExpertCacheBytes`, the same integer arithmetic as the engine: docs/wire-protocol.md "Expert
   offload", vectors in `docs/sizing-vectors.json`), at most all experts; when every expert fits, what the cache
   cannot use goes back to the derived KV budget. An explicit `offload_cache` lowers the cache, never below the
   floor and never above what fits.
4. The floor of the cache is one step of one sequence in every layer plus one whole layer of experts
   (`(layers × experts_per_token + experts) × expert_bytes`). A derived KV budget, and any budget under a memory
   cap, gives way down to the smallest budget before the floor is given up. If the floor still does not fit, the
   load is refused with `model_too_large`, naming the offload minimum.
5. `max_num_seqs` is lowered to the sequences one step holds with that cache (each needs `experts_per_token`
   experts in every layer), at least 1.

The engine always gets the resolved mode (`offload: on` with `offload_cache_bytes`, or `offload: off`), never
`auto`. Its kernel hard limit, the reservation against the memory limit, `--require-available-memory` admission
and the memory cap bounds all use the offload footprint: resident weights, cache and KV, not the whole weights.
A memory cap may therefore be below what the whole model needs.

A load can also be planned with offload because the Mac has too little available memory for the whole model
(see "Load admission by available memory"). The plan is the same with the ceiling lowered to the available
figure, for that load only. The limits view of such a model has `offload.for_available_memory: true`,
`offload.available_ceiling_bytes` (the ceiling used) and `offload.whole_bytes` (the smallest hard limit with all
experts in memory); the three are absent otherwise. After a stop for swap the plan is the same with the
ceiling set by that stop (see "Swap limit"), for that load only; the view then has `offload.for_swap_stop: true`
and `offload.swap_ceiling_bytes`, absent otherwise. `memory_cap_bytes` and its source keep showing only what the
user set.

**Calibration.** A variant with its experts on disk is kept apart from the one without (the options hash
includes the mode). Its `baseline_bytes` is stored without the expert cache (`ready.memory.baseline_bytes` less
`offload.cache_bytes`, never below `offload.resident_bytes` plus the runtime), because the cache follows the
memory limit. For the speed estimate it keeps the read rate of the weight files, the seconds of a token besides
reads and syncs, the seconds one paged layer takes to bring its routing to the CPU (latest readings) and the
cache hit rates of the last 3 engines.

**Expected speed.** With `R` the read rate, `h` the hit rate, `P` the paged layers, `t_ram` and `t_sync` as
above:

```
cold bound    = R / (P × experts_per_token × expert_bytes)                      every expert read for every token
tokens per s  = 1 / (t_ram + P × t_sync + (1 − h) × P × experts_per_token × expert_bytes / R)
```

Before the first load nothing is known (`speed_basis: "none"`); once an engine reported its read rate the cold
bound is shown (`"cold"`); after requests the estimate comes from the running engine (`"live"`) or, with no
engine running, from the calibration (`"calibrated"`).

**Load peak and the largest pass.** The baseline is the footprint of the idle engine after the load; reading the
weights and building the half-precision body take more while it is not yet up, and that is not what an idle engine
holds. The engine reports the highest footprint it had before `ready` (`ready.memory.load_peak_bytes`), the
calibration keeps the highest over the loads, and the hard limit of the next load is never below it with the
footprint margin (3 % of the limit) above it. An embedding or rerank engine also measures a forward pass of an
eighth of its token budget at load (in samples of growing width, the first of 16 tokens per row), scales it to the
whole budget (16384 tokens) from the fixed part of the last sample plus the slope between the last two, and reports
it as `ready.memory.pass_bytes`; when the memory left below its kernel ceiling does not hold the whole sample the
engine stops short, reports `0` and only holds its passes to the memory (a cut-short measurement never raises what
the model asks for). The calibration keeps a pass only with `pass_fit`: a `pass_bytes` written by 0.2.2 or 0.2.3,
which charged the fixed part to every token, is ignored and replaced by the next load; its requests are served one pass at a time however many are waiting, so this is the
working memory of the model whatever the concurrency, and the plan holds 1.25 x it. The engine holds its passes to
the working memory the plan granted (`kv_budget_bytes`): on a first load planned from the probe alone, or under a
memory cap, a pass takes as many tokens as that memory holds and the request is answered in more passes, where it
used to be killed by the kernel. A measured pass is the one measurement that may lower the scratch below the probe
value: a working peak only tells how far the requests so far went, so it never does.

**Kernel kills.** A kill is put down to the limit when the last `stats.footprint_bytes` was at least 90% of the
kernel limit in force, and to memory pressure on the Mac otherwise (`limit_kills`, `pressure_kills`). A model
without a KV cache that dies with a request in flight counts as a kill at the limit whatever the last report said:
one pass raises its footprint by hundreds of MiB inside a stats interval. A kill never lowers a plan: the figures it
records are only raised.

- At the limit: the working reserve the next load must keep becomes 1.5 x the largest of the previous floor, the
  engine's reported `reserve_bytes` and the computed reserve. The next plan has a higher hard limit for the same
  KV budget; a derived budget that no longer fits is lowered instead, a configured one is not, and the load is
  refused with a message that names the kills when the limit cannot hold it. For a model without a KV cache the
  working peak is also raised to what the limit left above the idle footprint (the footprint reached the limit), so
  the next scratch is 1.25 x that and the hard limit is strictly higher.
- During load (before `ready`): the idle footprint the next load expects becomes 1.05 x the expected one; a model
  without a KV cache also gets a least hard limit of 1.5 x the limit it died at, until a load reports its own peak.
- Under pressure: the plan is unchanged.

Nothing narrows these floors but a calibration miss or a reset.

**Logs.** `sizing plan` at every load (mode, basis `fixed`, `prior` or `calibrated`, hard limit, KV budget, idle
need, runtime, working floor, KV layers, kill counts); `sizing measured` with `at`: `ready` (planned against
measured baseline and runtime, planned against granted KV), `unload`, `kill` or `load_kill` (peaks, kill
classification); `sizing_fallback` with the reason.

## Limits

Memory and swap limits can be read and changed at run time on the admin socket, globally and per
model. The configuration and the flags stay the base layer; changes made here are an **override
layer** stored in `limits.json` (see "Persistence") and always win over the base. Removing an override
brings the base value back.

Constants: `MinKVBudget` = 256 MiB. `minimum_bytes` of a model = `weights x 1.05 + 512 MiB scratch +
1 GiB process overhead + MinKVBudget`, the smallest memory cap it can run with.

### `GET /admin/api/limits`

```json
{"global":{
   "memory_limit_bytes":48103633715,"source":"utilization","utilization":0.7,
   "physical_memory_bytes":68719476736,"minimum_memory_limit_bytes":8068792320,
   "swap_limit_bytes":1073741824,"swap_limit_source":"default","swap_growth_bytes":0,
   "swap_enforcing":false,"swap_limit_note":"the swap limit applies only while requests are running; it does not trigger when idle",
   "require_available":true,"require_available_source":"default",
   "available_memory_bytes":21474836480},
 "models":[{
   "id":"qwen3-1.7b","state":"ready","loaded":true,"weights_bytes":1021313024,
   "kv_budget_bytes":6442450944,"kv_budget_source":"config","kv_budget_basis":"","kv_limited_by_cap":false,"kv_shrunk_to_fit":false,
   "max_num_seqs":32,"max_num_seqs_source":"config","max_model_len":32768,"max_model_len_source":"config",
   "memory_cap_bytes":null,"memory_cap_source":"default",
   "hard_limit_bytes":8068792320,"minimum_bytes":2156723200,"footprint_actual_bytes":5300000000,
   "reload_required":false,"active_kv_budget_bytes":6442450944,"active_hard_limit_bytes":8068792320}]}
```

- `memory_limit_bytes` is the effective global limit. `source`: `utilization` (`memory.utilization`
  of physical memory), `absolute` (`memory.limit` or `--memory-limit`) or `override`. `utilization`
  is always the effective limit divided by `physical_memory_bytes`.
  `minimum_memory_limit_bytes` is the lowest limit that keeps every pinned or loaded model valid (0
  when none); lower values need `force`.
- `swap_limit_source` and `require_available_source`: `override`; `config` when the base value differs
  from the built-in default (set in the file or by a flag); otherwise `default`.
  `available_memory_bytes` is read now and is `null` when the system cannot be read.
- Per model, the main fields are what the **next load** will use; for an unloaded model that is also
  what is current. `*_source` is `override`, `config` (model entry, `engine.defaults`, flag) or
  `default`. `max_num_seqs` / `max_model_len` of `0` mean "engine default".
- `sizing` is `auto` or `fixed` for this model and `sizing_basis` what the plan rests on: `fixed`, `prior`
  (weights and runtime) or `calibrated` (an earlier load). `minimum_kv_budget_bytes` is the smallest KV budget
  the model can run with, `limit_kills` and `pressure_kills` the kernel kills recorded for this variant (see
  "Automatic sizing").
- `offload` is `null` for a model without experts that can stay on disk (and for one whose engine lacks the
  `offload` feature); otherwise an object (see "Expert offload"): `setting` (`auto`, `on`, `off`), `mode` (`on` or
  `off` for the next load), `auto` (the gateway chose it), `reason` (why the experts stay in memory although the
  setting is `on`; else empty), `cache_bytes`, `minimum_cache_bytes`, `resident_bytes`, `experts_bytes`,
  `minimum_bytes` (smallest hard limit with the experts on disk), `max_num_seqs` (sequences one step holds),
  `slots_per_layer` of `experts_per_layer`, `full_layers`, `paged_layers` (the running engine's when `active`,
  else the plan's), `active`, `active_cache_bytes`, `hit_rate` and `bytes_read_per_token` of the running engine
  (`null` until it served a request), `read_bytes_per_s`, `tokens_per_second_cold`, `tokens_per_second` (each
  `null` while not measured) and `speed_basis` (`none`, `cold`, `calibrated`, `live`). With the mode on,
  `minimum_bytes` of the model is the offload minimum and `kv_shrunk_to_fit` / `kv_limited_by_cap` tell that the
  KV budget gave way to the cache.
- `memory_cap_bytes` is an optional explicit cap, `null` when unset (`memory_cap_source`: `override` or
  `default`). `hard_limit_bytes` is the effective kernel hard limit the engine gets, which is the
  model's footprint (`weights x 1.05 + kv_budget_bytes + 512 MiB + 1 GiB`). The cap is a ceiling: when the
  footprint derived from the KV budget is above the cap, the KV budget is reduced to what fits
  (`kv_limited_by_cap: true`, never below `MinKVBudget`), so `hard_limit_bytes <= memory_cap_bytes`.
  A cap above the derived footprint changes nothing.
- `loaded` is true while the model holds memory (loading, ready, draining, stopping). For such a
  model `active_*` show what the running engine uses and `reload_required` is true when the next load
  would differ. For an unloaded model `active_*` are `0` and `reload_required` is `false`.

### Changing limits

`PUT /admin/api/limits/global`, body (every field optional, strict decoding, unknown field = 400):

| field | meaning |
|---|---|
| `memory_limit_bytes` | absolute global limit, `> 0` and not above physical memory |
| `utilization` | share of physical memory, `0 < x <= 1`; setting one of the two clears the other; both in one request is an error |
| `swap_limit_bytes` | `>= 0`, `0` disables the swap limit |
| `require_available` | boolean |
| `force` | boolean, allows a memory limit below `minimum_memory_limit_bytes` |

An absent field keeps the current override, `null` removes that override (back to config/default).
A memory limit below the largest pinned or loaded model (or below all pinned loaded models together)
is refused with a field error unless `force` is true. Answer 200:

```json
{"limits":{ …the "global" object of GET… },"applies":"immediate",
 "pending_until_idle":false,"evicting":["other-model"]}
```

`PUT /admin/api/limits/models/{id}`, body (strict, every field optional, same absent/`null` rules):

| field | validation |
|---|---|
| `kv_budget_bytes` | `>= MinKVBudget`; with a cap it must fit under it |
| `max_num_seqs` | `1..1024` |
| `max_model_len` | `1..4194304` |
| `memory_cap_bytes` | `>= minimum_bytes` of the model and not above the global memory limit; `null` removes the cap |

When a cap is set and no explicit KV override is given, the KV budget is whatever fits under the cap
(see above) and the response shows the resulting value. Answer 200:

```json
{"limits":{ …the model object of GET… },"applies":"next_load","reload_required":true}
```

`DELETE /admin/api/limits/calibration` forgets the measurements of automatic sizing (see there).

`DELETE /admin/api/limits/global` and `DELETE /admin/api/limits/models/{id}` remove all overrides of
that scope and answer like the PUT (200, the resulting state). `GET`, `PUT` and `DELETE` of an unknown
model id answer 404 `not_found`.

Validation errors are HTTP 400 `invalid_limits` with `fields` (`{"path":"memory_cap_bytes","message":"…"}`;
paths are the body keys). Nothing is applied when any field is invalid.

### When a change takes effect

- Global memory limit, swap limit and `require_available` apply **immediately** (`applies:
  "immediate"`). Lowering the memory limit under the current reservation stops idle unpinned models
  (least recently used first) until it fits; they return on the next request like any evicted model.
  A busy model or a pinned model is never killed: the rest of the excess is reported as
  `pending_until_idle: true` and the gateway keeps retrying once a second, so the model is stopped as
  soon as it is idle. Until then the reservation can be above the limit and no new load is admitted
  that does not fit. Lowering the swap limit under the current swap growth evicts an engine at once
  by the rules of "Swap limit".
  Engines that are already running keep the `--swap-limit-bytes` they were started with (the
  engine-side policing); the gateway's own enforcement uses the new value at once.
- Per-model values apply at the **next load** of that model (`applies: "next_load"`). A running engine
  is never patched; `reload_required: true` says the loaded model differs from what the next load
  will use (unload it, or let it idle out). A model that holds no memory takes the new footprint
  immediately, so admission and `/admin/api/models` use it from then on.
- A KV budget with source `default` is derived from the model (see "Default KV budget" below) and is passed
  to the engine as an explicit launch argument, so the engine's own default formula is never used. The
  per-token and per-sequence figures come from the last `ready` of that model (kept across unloads); before
  the first load they are estimated from `config.json` (dense: 2 x layers x kv_heads x head_dim x 2 bytes,
  `text_config` is read too); when neither gives anything the constant `25% of the limit`
  stays. `kv_budget_basis` names which one produced the number: `ready`, `config_estimate` or `constant`;
  it is `""` when the budget is configured or overridden. An explicit per-model budget or cap always wins.
  Changing the global memory limit moves the derived budget of models whose source is `default`.

#### Default KV budget

The gateway passes the KV budget to the engine on every launch. When none is configured (not per model, not
`engine.defaults.kv_budget`, no override) it is the engine's own formula, evaluated by the gateway:

```
ctx    = min(max_model_len, 8192)                  (8192 when unknown)
budget = clamp(seqs x (ctx x kv_bytes_per_token + state_bytes_per_seq), 256 MiB, 25% of the memory limit)
```

`seqs` is `max_num_seqs` (the gateway's default is 32). With nothing known about the model's per-token cost the
budget is the constant `25% of the limit`. There is no absolute cap: the budget grows with the memory limit, so a
model with a large per-token cost or a long context gets a quarter of the limit; one with a short context or a
small cost gets less. With `sizing: auto` the derived budget is 25% of the limit whatever the context and the
number of sequences, since only what requests lease is reserved. The same function sizes the
running engine, `GET /admin/api/limits`, `GET /admin/api/models` and the hub `fit` (a repository's `config.json`
is read from the hub for chat and vision models), so the numbers cannot diverge. The hub estimate of a hybrid or
sliding-window model uses the dense formula over its `config.json`, which over-counts; the local figure is exact
after the first load. A repository without a readable `config.json` keeps the constant.

**Fit instead of refuse.** When the KV budget is the derived default (not configured, not overridden) and the
footprint does not fit under the global memory limit, the gateway lowers the KV budget until it fits, down to
`MinKVBudget` (256 MiB; with `sizing: auto` `minimum_kv_budget_bytes`) - the same shrink a `memory_cap` override performs. The model is refused only when it does
not fit even at that floor. `GET /admin/api/limits` marks the lowered budget with `kv_shrunk_to_fit: true`, and the
load logs one line (`kv budget shrunk to fit the memory limit`). A configured or overridden KV budget is never
lowered.

#### N-gram scales

A vision model whose probe reports `ngram_scales_bytes` (a part of `weights_bytes`) has the option
`ngram_resident_scales`. Unset it is `auto`: the gateway resolves it and always passes an explicit `true` or
`false` to the engine. `true` when the model fits with the scales at its full, unshrunk KV budget under the memory limit and, when a
per-model `memory_cap` override is set, under that cap (ceiling = the smaller of the two), otherwise `false`. With `false` the scales are subtracted from the weights of the footprint before "Fit instead of
refuse" runs, so on a small Mac a model first drops the scales and only then shrinks its KV budget. An explicit
`true` or `false` (flag, `modalities.engine`, `models[]`) is always honoured; explicit `true` on a Mac too small
for it is then fitted or refused by the rules above. A probe without the field (older engine) leaves the option
alone: nothing is passed. `engine_options` of `GET /admin/api/models` shows `ngram_resident_scales` (the resolved
value), `ngram_resident_scales_auto` and `ngram_scales_bytes`. It shows `vision_prefill_tokens` and
`vision_checkpoint_tokens` with `vision_prefill_tokens_auto` / `vision_checkpoint_tokens_auto`: `true` means the
number is where `auto` starts from, `false` that it was set and is passed as is.

#### Prefix-cache disk budget

With `engine.cache_dir` set and `cache_disk` unset, the gateway sizes the disk tier of each model when its
engine starts:

```
reserve = 10% of the cache volume's total bytes
budget  = max(0, (free + bytes this model's cache dir already uses - reserve) / 2)
```

The model's cache directory is measured once per load (bounded to 2 s, a missing directory counts 0) and the
volume is read with `statfs`; a directory that does not exist yet is measured by its nearest existing parent.
`0` is passed as is and means the disk tier is off. If the volume cannot be read the tier is off for that load
and a warning is logged. An explicit `cache_disk` (including `0`) is passed unchanged. The resolved budget is
logged at load (`cache disk budget`).

**Footprint breakdown.** `footprint_bytes = weights_bytes + kv_budget_bytes + overhead_bytes`, where
`overhead_bytes` is the 5% loading overhead on the weights plus 512 MiB scratch plus 1 GiB process overhead
(with `sizing: auto`: the hard limit minus weights and KV budget).
`kv_sequences` is the number of parallel sequences the KV budget is sized for (`max_num_seqs`, 32 by default;
1 for a model without a KV cache, whose `kv_budget_bytes` is its scratch memory). These four fields appear in
`GET /admin/api/models` (each model, next to `weights_bytes`, `footprint_bytes` and `kv_budget_bytes`) and in
every hub `fit` object (search, detail, variants, featured); in `fit` they are `null` when `footprint_bytes` is.

### Persistence

Overrides are kept in `limits.json` in the state directory (next to the admin socket): atomic write,
mode 0600, directory 0700. Layout: `{"version":1,"global":{"memory_limit_bytes":…,"utilization":…,
"swap_limit_bytes":…,"require_available":…},"models":{"<id>":{"kv_budget_bytes":…,"max_num_seqs":…,
"max_model_len":…,"memory_cap_bytes":…}}}`. It is read once at start, before the manager is built.
A file that cannot be decoded strictly is moved to `limits.json.corrupt-<UTC>` and ignored (one error
is logged), like `routing.json`. An override that is invalid at start (unknown model, cap below the
new minimum, limit above the physical memory) is skipped with a warning and kept in the file. A write
failure fails the request and changes nothing.

### Audit

Every change is logged at info level as `limits changed` with `scope` (`global` or `model`), `model`,
`old` and `new` (the full effective values) and `applies`. Metrics are unchanged except one gauge:
`silica:model_hard_limit_bytes{model_name}`, the hard limit of the model (the running engine's, or the one
the next load will get when it holds no memory).

## OpenAI-compatible API

All `/v1/*` routes require `Authorization: Bearer <key>` when api keys are configured.
The default listen host is `127.0.0.1`. Reaching the gateway from the network has strict rules,
see [Security](#security).
Errors use the OpenAI shape `{"error":{"message","type","param","code"}}`.

| route | notes |
|---|---|
| `GET /health`, `GET /ping` | 200 `{"status":"ok"}` when the gateway is up (does not require a loaded model); the only route without a key, no model names, versions or numbers |
| `GET /version` | `{"version":"…"}`; needs an API key when keys are configured |
| `GET /v1/models` | every configured model and alias; extra field `silica: {state, loaded, kind, capabilities}` (`kind` is `unknown` until known, `capabilities` is `null` until the model was loaded once) |
| `POST /v1/chat/completions` | streaming and non-streaming |
| `POST /v1/completions` | `prompt`: string, `[string]`, `[int]`, `[[int]]` |
| `POST /v1/embeddings`, `POST /v1/rerank`, `POST /v1/audio/transcriptions`, `POST /v1/audio/translations`, `POST /v1/audio/speech`, `/v1/audio/voices`, `POST /v1/audio/separations`, `POST /v1/images/generations` | other modalities, see [Modalities](#modalities) |
| `POST /tokenize`, `POST /detokenize` | vLLM shapes: `{model, prompt}` or `{model, messages}` → `{count, max_model_len, tokens}`; `{model, tokens}` → `{prompt}` |
| `GET /metrics` | Prometheus text; on the admin socket only (not mounted on TCP, 404) |

Request fields honoured: `model`, `messages`, `prompt`, `stream`, `stream_options.include_usage`,
`max_tokens`, `max_completion_tokens`, `temperature`, `top_p`, `n` (1..16), `stop` (string or
array, ≤ 8), `seed`, `logprobs`, `top_logprobs` (chat: bool + 0..20; completions: int),
`presence_penalty`, `frequency_penalty`, `logit_bias`, `tools`, `tool_choice` (`auto`, `none`, `required`, a named function), `response_format`, `grammar`,
`user`, `echo`; vLLM extras `top_k`, `min_p`, `repetition_penalty`, `chat_template_kwargs`,
`add_generation_prompt`, `continue_final_message`, `priority`.

`reasoning_effort` (chat and `/tokenize` with `messages`): top-level string, or the object form
`reasoning: {"effort": "…"}`. Values, case-insensitive: `none`, `minimal`, `low`, `medium`, `high`,
`xhigh`; `off` is an alias of `none`. Anything else is 400 naming the allowed values; both forms
present with different values is 400 (`param: reasoning_effort`). The gateway forwards the normalised
lower-case value to the engine as the optional string `reasoning_effort` of the `generate` and
`tokenize` ops (absent when the request had none), and the engine translates it per chat template.
The gateway never rewrites `chat_template_kwargs`: an explicit `chat_template_kwargs` key always wins
over `reasoning_effort`.

`thinking_budget` (chat only): top-level integer number of reasoning tokens >= 0 or the string `"auto"` or
`"off"`, or the object form `reasoning: {"max_tokens": N}` (same values). `0` is a valid budget (no reasoning).
`"auto"` (the default of a model with no setting) is half of what the request may generate: half of
`max_tokens`, or of the room left after the prompt when `max_tokens` is absent, so the answer always keeps at
least half of the output; `"off"` lifts the limit. A negative, non-integer or any other non-numeric value is 400
(`param: thinking_budget` or `reasoning.max_tokens`); both forms present with different values is 400
(`param: thinking_budget`). The gateway forwards it to the engine as the optional `thinking_budget` of the
`generate` op, a JSON integer or the string `"auto"` or `"off"` (absent when unset, never on `tokenize`). When reasoning reaches the
budget the engine closes the thinking block and the answer follows. The request value overrides the server
default, which is `engine.defaults.thinking_budget` / `models[].thinking_budget` / `--thinking-budget`
(passed to the engine as the option `thinking_budget` / `--thinking-budget`, not passed while unset; the engine's
own default is `auto`). Precedence: the request, then the model's setting, then `engine.defaults`, then `auto`.

`usage.completion_tokens_details` of chat and completion responses (non-streaming, and the final usage chunk of
a stream): `reasoning_tokens`, the completion tokens produced inside the reasoning block, summed over `n`
choices; and silica's own fields, present only when they apply: `thinking_budget` (the limit in force, tokens),
`thinking_budget_auto: true` (the engine derived it from the request's length) and `thinking_truncated: true`
(the limit ended the reasoning for the model in at least one choice, and the answer followed).

Sampling order, as in vLLM and transformers: logits processors (bias, penalties), temperature,
`top_k`, `top_p`, `min_p`, then the draw. `top_p` and `min_p` are measured on the distribution
after temperature. `temperature: 0` is greedy and ignores the other three.

Rejected with 400 and a precise message (not silently ignored): `n > 16`, `best_of`, audio content
parts. Image parts (`image_url`) are accepted in user messages, see [Modalities](#modalities).

#### Structured output

`response_format` is `{"type":"text"}` (default), `{"type":"json_object"}` or
`{"type":"json_schema","json_schema":{"name","description","schema","strict"}}` (chat and completions).
`grammar` is a gateway extension, `{"syntax":"gbnf"|"lark"|"regex","source":"..."}`; llama.cpp models take
`gbnf` only. `tool_choice` may be `required` or `{"type":"function","function":{"name":"f"}}` (the function
must be in `tools`; `required` needs tools). The engine constrains decoding itself, so the output conforms by
construction; `strict` is accepted and ignored (the constraint is always enforced). All of this is forwarded to
the engine as the `response_format`, `grammar` and `tool_choice` fields of `generate` (see wire-protocol.md),
only when the engine announced the feature in `capabilities.structured_output`
(`json_object`, `json_schema`, `grammar`); otherwise the gateway answers 400 `unsupported_feature` before
admission when the capabilities are known, else right after the lease. With routing the same check
runs per candidate: a rule never picks a model that cannot serve the request, and when no candidate does,
the requested model's 400 is returned before anything is loaded. A forced `tool_choice` the engine
cannot write (a tool-call format it does not know) is refused by the engine with `unsupported_feature`.

The gateway answers 400 `invalid_request_error` without touching the engine for: an unknown `response_format.type`;
`json_schema` without `json_schema.schema` or with a schema that is not an object, is larger than 64 KiB or nested
deeper than 64 levels; a `grammar` of unknown syntax, empty, or larger than 64 KiB; `grammar` together with
`response_format`; a forced `tool_choice` together with `response_format` or `grammar`. A schema or grammar
the engine cannot compile is refused by the engine with `invalid_request` 400 and its message, which names the
keyword (`unsupported json_schema: Unimplemented keys: [...]`); the gateway passes it through unchanged.
`finish_reason: "length"` on a constrained request means a valid prefix of a conforming document, not a complete
one; clients must not treat it as valid JSON.

Responses follow the OpenAI schema. Reasoning text is returned as `reasoning_content` (and
duplicated as `reasoning`) on the message / delta. Usage includes
`prompt_tokens_details.cached_tokens`. Streaming: `data: {chunk}\n\n` … `data: [DONE]\n\n`; the
first chunk carries `delta.role`; with `include_usage` a final chunk with empty `choices` carries
usage. A failure after headers are sent is delivered as `data: {"error":{…}}` followed by
`[DONE]`. Tool calls in streaming are sent as one delta per call (complete `arguments`), then
`finish_reason: "tool_calls"`.

The model name `auto` is accepted on every `/v1` route and means "routing rules decide"; see
[Routing rules](#routing-rules). The `model` field of a response (and of every streaming chunk) is the real model id whenever the
gateway substituted one (`auto`, `fallback_to_default`, a routing rule); a request by alias keeps
the alias the client sent. `X-Silica-Model` always carries the canonical id. Generation responses carry `X-Silica-Model` and, when a rule
chose the model, `X-Silica-Rule`.

Client disconnect or deadline → `cancel` is sent to the engine for every sequence of the request.

## Modalities

Besides chat the gateway serves embeddings, reranking, image input, speech-to-text, text-to-speech and speech separation.
The engine contract is `wire-protocol.md` ("Modalities"). Every route below goes through the same
token check, scopes, rate and parallel limits, lockout, body limit and write deadline as chat; a
scope is checked against the model before anything is loaded or written.

### Model kinds

Kinds: `chat`, `vision`, `embedding`, `rerank`, `asr`, `tts`, `image`, `separation`. The kind comes from the engine's `ready`
frame (absent means `chat`) and is remembered across unloads. It can also be fixed in the config
(`models[].kind`, `auto` by default), which is passed to the engine as `--kind` and lets the gateway
refuse a wrong request before loading. A model whose kind is not known yet (`unknown`) passes the
pre-check, is loaded, and the request is refused with the same 400 if the real kind does not fit.

- `/v1/models`: `silica.kind` (`unknown` until known) and, once loaded, `silica.capabilities`
  (the engine's capabilities object verbatim, including `backend` (`mlx`, `whisper.cpp`, `ctranslate2`) and
  `device` (`gpu`, `cpu`); fields the gateway does not know pass through untouched, also in the admin model view). The admin model view has `kind` and `modality`.
- A request to a model of the wrong kind is `400 unsupported_modality` ("model X is a embedding model,
  but this endpoint needs a chat or vision model"). Nothing is loaded when the kind is known. A kind only
  learned on load is checked on the lease (also by `/tokenize` and `/detokenize`); a routing rule then
  releases it and tries its next candidate, and only when none is left does the request fail.
- Defaults are per kind. The chat/vision default is `default_model`, else the first usable chat or vision
  model (kind not yet known counts as a candidate; a model of a known other kind never does). The default
  of each other kind (`embedding`, `rerank`, `asr`, `tts`, `image`, `separation`) is `default_models.<kind>` in the
  config (`default_models: {tts: kokoro}`), else the first usable model of that kind in registration order;
  `POST /admin/api/models/{id}/default` sets the default of that model's kind. An `unavailable` model is
  never a default. A request without `model` (or `auto`) on any route picks the default of the route's kind.
  Admin models carry `default_for`, the kinds the model is the default for (`[]` for none), and
  `is_default` is true when that list is not empty; `default_model` of the overview stays the chat default.
- `model` omitted or `auto` on a modality route picks the allowed model of the needed kind (ready
  first, then the first configured); a known-wrong default is never chosen, an unknown-kind model
  only when nothing known fits. No model of the kind: 404 `model_not_found`. Chat and completions
  only ever pick `chat`/`vision`; a request with images picks a `vision` model. Routing rules skip
  candidates of the wrong kind (reason `wrong_kind` in the decision).

### Probing, availability and memory per kind

With an engine interpreter configured the gateway asks `python -m silica_engine --probe PATH [--kind K]`
once per model folder at startup and at every rescan (bounded by `engine.probe_concurrency` (4) and
`engine.probe_timeout` (20 s); answers are cached until the folder or its `config.json` changes). The
answer gives `kind`, `capabilities`, `weights_bytes`, `scratch_bytes`, `supported`, `reason`, so the
kind and capabilities are known before any load and `models[].kind` is only an override (`--kind`). A
folder is accepted by discovery when it has a `config.json` or `*.safetensors`; other weight formats
are the engine's call. A folder the probe calls unsupported, that fails or times out, or has no
weights is listed with state `unavailable` and the reason as its error (`/v1/models`, admin models);
the probed `kind` and `capabilities` stay visible on it, and the reason is in `error` and, explicitly,
in `unavailable_reason` of the admin model object (`null` for usable models); it is never loaded (400 `model_unavailable`), never chosen by `auto` or a rule, never stops the
gateway, and is probed again at the next rescan. The `kind` in `ready` must equal the probed one:
a mismatch stops the engine and fails the load (`ErrKindMismatch`).

Footprint: `weights x 1.05 + 512 MiB + process overhead + budget`; for chat and vision the budget is the
KV budget, for embedding, rerank, asr, tts, image and separation it is `scratch_bytes` from the probe (1 GiB when the probe
gives none; with `sizing: auto` see "Automatic sizing"). `GET /admin/api/limits` marks it with `kind` and `kv_budget_is_scratch: true`.

### Routes

`POST /v1/embeddings`: `model`, `input` (string or non-empty array of non-empty strings; token arrays
are rejected), `dimensions` (between the model's minimum and native; for a model that lists
`embedding.matryoshka_dimensions` only one of those values, e.g. 64, 128, 256, 512 or 1024 for
WeMM-Embedding-Omni; the vector is cut to its first N components and normalised to unit length again; any
other value is 400), `encoding_format`
(`float` default, `base64` = little-endian float32), `user`; extensions `instruction`
(only when the model supports it, else 400 `unsupported_feature`) and `truncate`. Response: OpenAI
list of `{object:"embedding", index, embedding}` and `usage{prompt_tokens,total_tokens}`.

Multimodal embeddings (models whose capabilities have `embedding.inputs` with `"image"`, `"audio"` or `"video"`:
a GGUF WeMM-Embedding-Omni folder takes text and images, the native MLX one also audio and video; everything
lands in one vector space). Two forms, never together
(400 otherwise):

- `input` as an array whose items are strings or objects `{"text": "..."}`, `{"image": "<url>"}`,
  `{"audio": "<url>"}`, `{"video": "<url>"}`, and any of those with a `"text"` caption (strings and objects may
  be mixed); each item gives one vector, order preserved. An object holds at most one of image, audio, video.
  A string `input` and an array of strings keep their meaning.
- `messages` (vLLM chat-embedding form): one conversation gives one vector, `data` has one entry. Roles
  `system` (first, at most one, text only) and `user`; `content` is a string or an array of parts
  `{"type":"text","text":...}`, `{"type":"image_url","image_url":{"url":...}}` (or a bare URL string),
  `{"type":"input_audio","input_audio":{"data":"<base64>","format":"wav"}}` (OpenAI form; the container is found
  from the bytes, `format` is not trusted), `{"type":"audio_url","audio_url":{"url":...}}` and
  `{"type":"video_url","video_url":{"url":...}}`;
  several user messages are joined in order. `assistant`, `tool` and other roles are 400. `messages` is a
  request-level field, so it cannot be mixed with `input`.

An image URL is a `data:` URL, or `http(s)` when `modalities.remote_images.enabled`; it is loaded, sniffed
and limited exactly as an image of a vision chat request (same errors: `invalid_image_url`,
`remote_images_disabled`, `image_url_not_allowed`, 415 `unsupported_media`, 413 `image_too_large`; at most
`MaxRemoteImages` (8) remote images per request). The model's `embedding.image` limits (`max_images` per item,
`max_image_bytes`, `max_image_pixels`, `formats`) are checked before anything is written. An audio or video
URL is a `data:` URL, or `http(s)` under the same switch and bound as remote images (errors: `invalid_media_url`
for any other string, 415 `unsupported_media` when the bytes are not a known container, 413 `audio_too_large`,
413 `audio_too_long` (known from the header of wav and flac; an embedding input that is too long is a 413, a
voice or reference sample that is too long is a 400, see "Voices"), 413 `video_too_large`, which are the model's
`embedding.audio` and `embedding.video` limits; a video of tens of megabytes needs `server.body_limits.embeddings`
raised above its 16 MiB default). An input holds images, or one audio, or one video, not a mix (400
`unsupported_feature`, as are `file` parts). A medium sent to a model that does not list its kind in
`embedding.inputs` is 400 `unsupported_feature` ("this model embeds text only", or "takes no audio inputs"). `usage.prompt_tokens` counts the image tokens. Items
of a request are split by `max_batch` as below; a `messages` request is one item. An input list above
the model's `max_batch` is split by the gateway into engine-sized requests, run in parallel up to the model's
`capabilities.max_concurrency` (one after another when it is 1 or absent), and merged: order and `index` follow
the input, `usage` is the sum, any failed part fails the whole request. Only a list above the gateway limit
`modalities.max_items` (default 2048) is 400 `too_many_items`, before the engine is touched.

`POST /v1/rerank`: `model`, `query`, `documents` (strings or `{text}` objects), `top_n`,
`return_documents` (default false), `instruction`, `truncate`. Response (Cohere/Jina style):
`{id, object:"rerank", model, results:[{index, relevance_score, document?}], usage}` sorted by score
descending, ties in request order, cut to `top_n`. Documents above the model's `max_documents` are split,
scored in parallel up to `max_concurrency`, put back in document order and only then sorted and cut, so the
result equals that of one request; more than `modalities.max_items` documents is 400 `too_many_items`. Scores outside 0..1 or a missing score is a 502.

`POST /v1/audio/transcriptions` and `POST /v1/audio/translations` (multipart; the second is the same with
`task` = `translate`): `file` (exactly one), `model`, `language`, `prompt` (up to 1000 characters),
`task` (`transcribe` or `translate`; the translations route fixes it), `timestamp_granularities[]`
(`segment`, `word`; `word` sends `word_timestamps`), `response_format`: `json`, `text`, `verbose_json`,
`srt`, `vtt`. `verbose_json` adds `task, language, duration, segments` and, for word granularity,
top-level `words[{word,start,end}]`; `srt` and `vtt` are made from the segments (so they turn timestamps
on; content types `application/x-subrip` and `text/vtt`). An option the model's
capabilities do not offer is 400 `unsupported_feature` before the engine is touched: `task=translate`
without `asr.tasks` containing it, `prompt` without `asr.prompt`, word granularity without
`asr.word_timestamps`, segment granularity without `asr.timestamps`. Subtitles on a model without
timestamps are refused the same way. The upload filename is never used. `json` returns
`{text, usage:{type:"duration", seconds}}`.

`POST /v1/audio/separations` (multipart; speech separation, kind `separation`; SepFormer `whamr16k`: 2 speakers,
16 kHz): `file` (exactly one; the same containers, sniffed from the content, and the same errors as a
transcription: 415 `unsupported_media`, 413 `audio_too_large`; a missing or empty file is 400), `model` (omitted
or `auto` picks the allowed model of kind `separation`), `speakers` (optional whole number; it must equal
`separation.speakers` of the model, else 400 `unsupported_feature` that names the supported number, before the
engine is touched; omitted means the model's number) and `response_format` (`json` only; any other value is 400
`unsupported_format`). Other form fields are ignored, as for transcriptions. The body limit is
`server.body_limits.separations` (128 MiB); the audio length and size limits are the model's
(`separation.max_audio_seconds`, `max_audio_bytes`, set with `modalities.engine.max_audio_*`), and the working
memory of one model pass is `modalities.engine.separation_window_bytes` (0 passes nothing; the engine derives it).
Response, 200 `application/json` with an exact `Content-Length`:

```json
{"id":"separation-1f3a...","object":"audio.separation","model":"sepformer","sample_rate":16000,"duration":5.687,"gain":0.0872,
 "overlap":{"detected":true,"basis":"stream_correlation","segments":[{"start":0.0,"end":5.5}],
            "overlap_seconds":5.5,"both_active_seconds":5.5,"median_correlation":0.011},
 "sources":[{"speaker":0,"format":"wav","audio":"<base64 of a WAV file>","samples":90986,"rms":0.0975,"active_seconds":5.5},
            {"speaker":1,"format":"wav","audio":"<base64 of a WAV file>","samples":90986,"rms":0.0981,"active_seconds":5.5}],
 "usage":{"audio_seconds":5.687}}
```

Each `audio` is a complete mono PCM16 WAV file of `sample_rate` Hz and `duration` seconds. `overlap.detected` is
`true` when two voices spoke at once, `false` when the speakers took turns or one spoke alone (the streams then
both hold the same voices: do not treat them as "speaker 1" and "speaker 2"), and `null` when there was nothing to
judge (audio shorter than 0.5 s, or silence; `median_correlation` is then `null` too). `segments` is `[]` when
there are none. The order of the sources is the model's, consistent over the whole file. The JSON is written while the
files are encoded, so the base64 of a long recording is never held in memory; the engine's output files are
deleted after the response is built and on every error path (a stream outside the media directory, of another
size than announced or in another number than `separation.speakers` is a 502 `engine_protocol_error`). The engine's
own refusals pass through (`audio_too_long` 400, `invalid_media`, `unsupported_media`). Journal and metrics as for
transcriptions: route `separation`, `items` 1, `audio_in_seconds` = `duration`, `audio_out_seconds` = `duration` times
the speakers; the request counter and duration histogram carry `route="separation"`, `kind="separation"`.
Response cache (kind `separations`, switch `response_cache.kinds.separations`): the key is the model fingerprint,
the content hash of the audio and `speakers` as sent; the answer is stored as the two WAV files plus the response
without audio, subject to `max_entry_bytes` (an answer above it is simply not stored), and a hit replays the stored
body byte for byte, `id` included, with `X-Silica-Cache: hit`.

`POST /v1/audio/speech`: JSON, or multipart when the sample is sent as a file. Fields: `model`, `input`,
`voice` (default: the model's), `response_format` (`wav` default, `pcm`; others 400 `unsupported_format`),
`speed` (model's range), `language`, `instructions` (up to 500 characters, only when
`tts.instructions`, else 400 `unsupported_feature`; sent as `instruct`), `stream_format` is `audio` (default) or `sse`, else 400. `language` (a code from `tts.languages`, case and region ignored: `EN-us` is `en`) not
listed by the model is 400 `unsupported_language` naming the languages the model speaks, before the engine
is touched, and is passed to the engine as `language`. With `tts.voices_by_language`: a `language` without a
`voice` uses the first voice of that language; a `voice` that belongs only to other languages is 400
`unsupported_language`.

Streaming speech (no extra parameter). When the engine streams (`tts.streaming`), the body is written as the
engine's `audio_chunk` frames arrive and flushed after each, so the first audio reaches any HTTP client early:
`response_format: "wav"` is a 44-byte header with unknown (0xFFFFFFFF) lengths then PCM16, `"pcm"` is raw
PCM16 (`audio/pcm`); there is no `Content-Length`. Every speech response carries `X-Audio-Sample-Rate`,
`X-Audio-Channels` (always 1) and `X-Audio-Sample-Format` (`pcm_s16le`). An engine that does not stream gets
one complete `Content-Length` response; so does any format that cannot be produced chunk by chunk (only `wav`
and `pcm` exist; compressed formats are 400 `unsupported_format` and, if added, would stay buffered). A failure
after the first byte aborts the connection (a truncated body, never a clean end).

`stream_format: "sse"` (OpenAI style; `response_format` is ignored, the audio is always PCM16 mono): a
`text/event-stream` of `data: {"type":"speech.audio.delta","audio":"<base64 PCM16>"}` events, one per engine
chunk (one event with all the audio for an engine that does not stream), then
`data: {"type":"speech.audio.done","sample_rate":24000,"channels":1,"sample_format":"pcm_s16le","usage":{"input_characters":N,"audio_seconds":S,"audio_bytes":B}}`
and the stream ends (no `[DONE]`). A failure after the stream began is an `{"error":{...}}` event, not a cut
connection. The same `X-Audio-*` headers are sent. Disconnecting the client cancels the engine request. The
write timeout is per write and the request timeout restarts at every audio chunk, so a long synthesis that keeps
producing audio is never cut; only a stalled one is. The journal's `ttft_ms` is the time to first audio and
`silica:modality_time_to_first_output_seconds{route,kind}` is its histogram.

Voice cloning (needs `tts.voice_cloning`, else 400 `unsupported_feature`). The reference sample comes
from exactly one of: inline JSON `reference_audio: {data: <base64>, format: "wav"}`; a multipart file part
named `reference_audio`; or a stored voice named in `voice` (below). `reference_text` is its transcript,
handled per `voice_cloning.reference_text` (`required` and missing: 400; `ignored`: dropped). The container
is sniffed (the declared `format` must agree) and the size, duration (when the header states it, between
`min_seconds` and `max_seconds`) and format are checked against the model before the engine is touched:
415 `unsupported_media`, 413 `audio_too_large`, 400 `audio_too_long` / `invalid_media`. The sample is copied
into the engine media directory (0600, random name) and removed when the request ends; the engine gets
`reference_audio` (a path) and `reference_text`; a stored voice is sent as its sample and no `voice`.
Sending a built-in `voice` together with a sample is 400 unless the model has `voice_cloning.reference_required`
(a cloning-only model such as chatterbox): then every request must carry a sample (inline, uploaded or a stored
voice), and a request without one is 400 `invalid_request` before the engine. **Cloning a voice is the caller's responsibility: the caller must have the consent of
the person whose voice it is.** The gateway does not verify it; it logs every voice creation with the
token label.

`/v1/audio/voices` (public, token scoped): `POST` (multipart: `name`, `file`, optional `reference_text`)
stores a sample and returns `{id: "voice_...", object: "voice", name, created_at, format, bytes,
duration_seconds?, reference_text?, shared}`; `GET` lists, `GET /{id}` and `DELETE /{id}` (204) address one.
A token sees, uses and deletes only the voices it created (a stranger's voice is 404, never 403); voices
created through the admin socket are shared: every token can use them, none can delete them. A name is
up to 64 characters of letters, digits, `.`, `_`, `-`, starting with a letter or digit; it is unique per owner (409 `voice_exists`); a
token's own voice wins over a shared one of the same name, and a stored voice wins over a built-in voice
of that name. Quotas per token, `modalities.voices`: `max_per_token` (20), `max_bytes_per_token` (64 MiB),
`max_sample_bytes` (20 MiB), `max_sample_seconds` (120); exceeding the count or total is 403
`voice_quota_exceeded`, a bigger sample 413 `audio_too_large`, longer 400 `audio_too_long`, not audio
415 `unsupported_media`. Samples live in `<state dir>/voices` (0700) as `v-<random>.<ext>` (0600) with an
`index.json`; no response shows a path or the owner. Without a state directory the routes answer 503
`voices_unavailable`. Admin socket: `GET/POST /admin/api/voices`, `GET/DELETE /admin/api/voices/{id}` (every `{id}` of GET/DELETE, also on `/v1/audio/voices/{id}`, takes the id or the name; an id wins, then the caller's own voice, then a shared one by name; a token deletes only its own); the
admin view lists every voice with `owner` (token id) and `owner_label`, and creates shared ones.

`POST /v1/images/generations` (kind `image`): `model`, `prompt` (up to 4000 characters), `n` (1..16 and the
model's `max_images`, else 400 `too_many_items`), `size` `"WxH"` (default: the model's), `response_format`
(`b64_json` default; `url` is 400 `unsupported_format`, the gateway hosts nothing); extensions `steps`
(up to `max_steps`), `seed`, `guidance` (needs `image.guidance`), `negative_prompt` (needs
`image.negative_prompt`), `stream`. Both sides must lie in `min_side..max_side`, be a multiple of
`side_multiple` and `width*height <= max_pixels`, else 400. Everything is checked before the engine is
asked. Response: `{created, data:[{b64_json, seed}]}`, PNG; image i uses `seed + i`. With `stream: true` the
answer is SSE: one `{"type":"image_generation.progress", image, step, steps}` per step (progress may be
dropped under backpressure, never the result), then `{"type":"image_generation.completed", created, data}`
and `[DONE]`; a failure after the stream began is an `error` object in an event. The picture files are
read from the media directory and deleted after the response, also on error and cancel. `model` omitted
or `auto` picks an `image` model on this route only.

`POST /v1/chat/completions` image parts: `{"type":"image_url","image_url":{"url"|string}}` in
`user` messages. Allowed URLs: `data:` URLs; `http(s)` only when `modalities.remote_images.enabled`
(off by default; a remote URL while off is 400 `remote_images_disabled`). `file:`, paths and every other
scheme are 400 `invalid_image_url`.

### Live transcription (`GET /v1/audio/transcriptions/realtime`)

Speech to text while the speaker is still talking, over a WebSocket, on top of the live sessions of the engine
(`docs/wire-protocol.md`, "Live transcription"). The protocol is the one of the Cicada macOS client; OpenAI-style
clients that send `input_audio_buffer.append` work too. The response cache does not apply: a live socket has no
repeatable request. Implementation: `internal/live` (session, gate, registry), `internal/api/live.go` (the thin
handler and the admission checks).

**Handshake.** A `GET` with `Upgrade: websocket` (HTTP/1.1, also over TLS). Everything that can fail does so
**before** the `101`, as an ordinary HTTP error in the gateway's JSON error format: a plain `GET` without the
upgrade headers is 426 `upgrade_required`; a browser page of a foreign origin 403 `origin_not_allowed`;
the token checks of every route (401, 403 `model_not_allowed`, 429); a bad query 400; an unknown model 404; a model
that is no `asr` model 400 `unsupported_modality`, an `asr` model without `asr.live` and the four live ops 400
`model_not_live` (answered **before any lease or load** when the capabilities are known, from the probe at start or from an earlier load; a model whose capabilities are not known yet is loaded first and refused with the same error once they are); the model that cannot be leased the errors of every modality route (`insufficient_memory`,
`queue_timeout`, ...); the session limits 429. The first lease (and so the model load) happens before the `101`.

- **Auth.** `Authorization: Bearer <token>` like every route; a gateway with no keys and no tokens configured lets the request through, as on every route.
  There is **no key in the query string** (a key in a URL ends up in logs and history); a browser, which cannot set
  headers on a WebSocket, therefore cannot use a gateway that needs a token. The token's model scope applies as on
  every route (also to the model the gateway picks).
- **Origin.** The WebSocket library's Origin check stays on, and the gateway applies the same rule before it
  touches a model. No `Origin` header (every non-browser client) passes; an `Origin` equal to the request's `Host`
  (same origin) passes; any other must be a host listed in `server.allowed_hosts` (with any port). The `Host`
  header itself is checked by the perimeter as for every route. A web page can therefore not open a socket to a
  token-less loopback gateway.
- **Query** (all optional): `model`, `language` (`auto`, a code or a BCP-47 tag whose region is ignored; checked
  against the model's `asr.languages`, else 400 `unsupported_language`), `delay_ms` (one of the model's `delays_ms`;
  400 `unsupported_feature` for any other value and for a model with no selectable delay). Without `model` the
  gateway picks an `asr` model that advertises `asr.live`: a ready streaming model first, then a ready one that
  re-transcribes, then the ones that still have to load in the same order, then models whose capabilities are not
  known yet; the configured default model gets no preference (`models.Manager.Select` with
  `Need.Live`). A named model must itself advertise live support.
- The connection and every message are limited to what a session can hold: the read limit of the socket is
  `max_pending_seconds x sample_rate x 2` as base64 plus 1 KiB (at least 64 KiB); a larger message closes the
  socket with 1009 and the error `message_too_big`.

**Client to server** (text frames are JSON, `type` selects the event; one typed struct per event):

| message | fields | effect |
|---|---|---|
| `session.update` | `session.sample_rate`, `session.language` (`auto` or a code), `session.model`, `session.delay_ms` | Optional; honoured only before `session.created` is sent, i.e. before any other message and within 300 ms of the connect. A later one is ignored and counted. `sample_rate` other than the model's `asr.live.sample_rate` is the fatal `unsupported_sample_rate`; `model` that is not the connected model is the fatal `model_mismatch` (the model is chosen by the query: the lease and the choice happen before the `101`); `language` and `delay_ms` are checked like the query ones and override them. |
| binary frame | raw PCM16 little-endian mono at the session rate, any length | Audio. An odd byte count is the fatal `invalid_audio`. |
| `input_audio_buffer.append` | `audio`: base64 PCM16 | Same as a binary frame; bad base64 is `invalid_audio`. |
| `input_audio_buffer.commit` | | Ends the turn: the gateway answers `input_audio_buffer.committed` at once and the turn's `completed` when the engine has its text. A commit with nothing forwarded is an empty turn. |
| `input_audio_buffer.clear` | | **Not supported, ignored.** The engine protocol cannot take back audio it was given (there is no such op), and dropping only what the gateway still holds would make the result depend on timing. Counted in `silica:live_ignored_events_total{kind="input_audio_buffer.clear"}`; no error event. |
| `session.finish` | | Extension. Completes every committed turn, sends their `completed` events, then closes with 1000. See "Closing". |
| anything else | | Ignored, never answered with an error event, counted as `kind="unknown"`. (An unparseable text frame is the fatal `invalid_message`.) |

**Server to client** (JSON text frames; the `error` event is the only one the Cicada client treats as the end of the
stream, so it is sent for fatal conditions only):

| event | fields |
|---|---|
| `session.created` | `session`: `id`, `model`, `sample_rate`, `language` (`auto` or the code), `delay_ms` (the delay in force: requested, else the model's default), `incremental`. Sent once, before every other event. |
| `input_audio_buffer.committed` | `item_id` (`turn_<n>`, n counts the commits of the connection from 0). Sent when a commit is accepted. |
| `conversation.item.input_audio_transcription.delta` | `item_id`, `content_index` (0), `delta`. Append-only text of a turn; the deltas of a turn, concatenated verbatim, are its text so far. A delta of a turn can arrive before its commit. |
| `conversation.item.input_audio_transcription.completed` | `item_id`, `content_index` (0), `transcript` (the full final text of the turn, authoritative: it replaces what the client accumulated from the deltas, which differs only for an engine that re-transcribes and revised itself), `language` (code or `null`), `duration` (seconds of audio of the turn). Exactly one per commit, empty text and `duration` 0 for a turn without audio. |
| `error` | `message` and `code` on top level and the same in `error: {message, code, type}` (`type`: `invalid_request_error`, `server_error`, `rate_limit_error`). Always followed by the close frame. |

**Ordering.** `session.created` first. For each turn: `committed` is sent when the commit is read (before any
`completed`), its deltas come before its `completed`, and `completed` events leave in commit order: an empty turn
that follows a turn still being decoded waits for it. Turns are numbered by commit, so `item_id` order is the
order of the `completed` events.

**Silence gate** (`live.Gate`, `live.EnergyGate`). The client streams silence too; frames whose RMS stays below
`0.01` (on a scale of -1 to 1; the threshold and the 30 ms / 480-sample frame of the Cicada client's own VAD) are
not forwarded. The gate opens on the first speech frame and sends the 300 ms before it (pre-roll, so a soft onset is
not clipped); after the last speech frame it keeps sending for a hangover of 800 ms (pauses inside a sentence, and the
right context a streaming model needs to finish the last word), then closes. A commit flushes the audio the gate
holds if it is open and closes it, so the silence behind a commit never becomes a turn of its own. A turn with
nothing forwarded does not touch the engine and completes with an empty transcript. The interface is a
`Push`/`Flush` pair, so a model VAD can replace the energy gate. Metrics count the audio received and forwarded.

**Leasing.** The model is leased per **active period**, not per connection. The first lease is taken before the
upgrade; the session gives it back when nothing is in flight (no committed turn waiting for the engine, nothing
queued, and an open turn only after it was suspended, below) for a quiet period of 5 s, and takes the model again at the next forwarded audio, opening a
new engine session (`transcribe_open`) inside the lease (the lease and the engine session start and end together; the
turn numbers and `seq` of the engine restart with the session, the `item_id`s of the client do not). While the model
loads again the socket stays open and audio is held, up to the `max_pending_seconds` of the model (default 60 s);
more is the fatal `live_backlog_exceeded` (close 1013). What ends a lease:

| event | idle session | turn in flight |
|---|---|---|
| quiet period over | lease released, engine session closed with `transcribe_close` | open turn without commit: closed as a part and suspended (above); committed turn: lease kept until it is answered |
| idle unload | cannot happen while a lease is held | - |
| the model is drained to make room for another | released at once, taken again at the next speech | committed turn: finishes, then released at once; open turn: suspended after `DrainQuiet` (see "Drain") |
| swap policing or a crash stops the engine | dropped silently, taken again at the next speech | fatal `engine_unavailable` (1011) |
| engine error (`internal_error`, `live_backlog_exceeded`, `overloaded`, ...) | dropped silently | fatal, with the engine's code |
| gateway shutdown | fatal `shutting_down` (1001), engine session cancelled, lease released | same |

**An open turn that goes quiet is suspended.** When no audio has been forwarded for the quiet period (the client keeps
streaming silence, so the gate is closed, or sends nothing) while a turn has audio in the engine and was not
committed, the gateway flushes the gate (the partial frame it holds belongs to the turn), commits that audio in the
engine as a *part* (`transcribe_commit`: the engine finalises it exactly), keeps the part's text, duration and billed
seconds, closes the engine session and releases the lease. The client sees nothing but a turn that stays open: no
event is sent for the suspension, and the deltas already sent stand. When speech resumes in the same turn the model is
leased again (it may have been unloaded in between), a new engine session opens and the audio goes on as the next part
of the same `item_id`; the first delta of a later part gets a space in front when text was already sent, so the
deltas stay append-only. The `completed` text of the turn is its parts joined with one space (parts without text are
left out; one part is used as is), `duration` is the sum, `language` the last one the engine reported. A commit that
arrives while the turn is suspended completes it at once with the stored text, without leasing the model; a commit
that arrives while a part is still being closed completes with that part when the engine answers. An engine that
re-transcribes (`incremental: false`) therefore decodes a part at a time: the words of a part are not revised
against the speech that follows the pause.

**Drain.** A model that must make room for another one (`Lease.Draining()`) is given back at once by an idle session
and after the turn in flight by a session with committed turns. A session whose open turn is *not* committed is
suspended after `DrainQuiet` (1 s) without forwarded audio instead of the full quiet period. Worst case: a client
that speaks without a pause of 1 s keeps the model until it pauses or commits (nothing cuts speech in the middle);
the drain of such a model is as long as the speech, bounded by the unload/swap policies of the manager, not by this
session.

Appends to the engine are coalesced from the client's frames: 40 ms are collected before one is sent, one append
carries at most 500 ms, `seq` increases strictly per engine session. A tail shorter than 40 ms waits for the next
audio, the commit or at most `TailFlush` (120 ms, three units), whichever comes first, so the last syllable of a
speaker who stopped is never held back.

**Limits.** No limit on the duration of a connection. Open sockets per model: `asr.live.max_sessions` of the model's
capabilities, counted over connections (a connection is counted from the upgrade to its end, also between leases);
over it is 429 `overloaded` before the upgrade. **Token slot:** the socket does **not** hold the token's
`max_parallel` slot for its life, which would starve the same token's other calls during a meeting. The slot is
held through the handshake only; live sockets are counted separately under the same number: a token may hold
`max_parallel` live sockets in addition to `max_parallel` other requests (429 `too_many_parallel_requests` for the next
socket; a token without `max_parallel` has no limit). The token's `rate_per_min` counts the connection once.

**Keepalive.** The server pings every 20 s; a client that has not answered within 10 s is dead: the session ends,
the engine session is cancelled and the lease released (metric `silica:live_errors_total{code="peer_timeout"}`).
A write to the client has a 10 s deadline; the per-write deadline middleware of the HTTP exchange no longer applies
after the upgrade, and the deadlines it left on the connection are cleared. Every timer runs on an injected clock.

**Closing.** The WebSocket library answers a received close frame at once and ends the connection, so a close frame
cannot ask the server to finish first: the engine session is cancelled, committed turns still being decoded are lost
(logged), the lease is released and the journal entry is `done`. A client that wants every committed turn sends
`session.finish` and waits for the close (1000) that follows the last `completed` (bounded by 2 minutes, then the
fatal `finish_timeout`). A TCP drop is a cancelled request. Close codes: 1000 normal; 1001 `shutting_down`; 1007
`invalid_audio` / `invalid_message`; 1008 `unsupported_sample_rate`, `model_mismatch`, `unsupported_language`,
`unsupported_feature`; 1009 `message_too_big`; 1011 `engine_unavailable`, `internal_error`, `live_protocol_error`, `slow_consumer`, `finish_timeout`;
1013 `live_backlog_exceeded`, `overloaded`. The close reason is the error message.

**Journal and metrics.** One journal entry per connection, route `transcription_live` (`stream: true`), finished at
the end with `items` = completed turns and `audio_in_seconds` = the audio the engine billed; `state` is `done` after a
clean end or a client close, `error` for a fatal error, `cancelled` for a dropped connection. The admin model view
has `live_sessions` (open sockets of the model; `inflight` counts leases, which an idle socket does not hold) and
the model's `modality.asr.live` capabilities. Series: `silica:live_sessions{model_name}` (gauge),
`silica:live_turns_total{model_name}`, `silica:live_audio_seconds_total{model_name,direction="received"|"forwarded"}`,
`silica:live_commit_latency_seconds{model_name}` (histogram: commit to `completed`), `silica:live_errors_total{code}`,
`silica:live_ignored_events_total{kind}`, and the route's `silica:modality_*` series. Logs are structured (`session`,
`model`, `code`) and carry no audio or text.

### Validation and limits

Order of checks: when the model's capabilities are already known (probe or an earlier load), the capability
limits are enforced before the model is admitted or loaded, so a request the model cannot serve is a 400 even
when the Mac has no room for the model; the media-dependent steps still run once the engine is leased.
The code `insufficient_memory` has three sources with different statuses: a model that cannot be loaded now is
503 on the OpenAI API and 409 on the admin API, and the engine's own 400 `insufficient_memory` (a sequence that
can never fit the KV budget, see `wire-protocol.md`) passes through unchanged.
`503 insufficient_memory` names its real cause, sizes in GiB with one decimal: `pinned models hold X of the Y
memory limit` or `the Mac has X available ...; other applications are using the rest`. The error object also has
`details: {cause: "pinned_models"|"other_applications", model, needed_bytes, available_bytes,
memory_limit_bytes, pinned_bytes, offload_minimum_bytes}`; `offload_minimum_bytes` is the smallest hard limit
the model runs under with its experts on disk, 0 when it cannot keep them there or the cause is `pinned_models`.

Everything the engine would refuse is refused first, before any file is written (limits from the
model's capabilities): `too_many_images` (400), `image_too_large` (413, bytes or pixels),
`audio_too_large` (413), `unsupported_media` (415, container or format not accepted), `invalid_media`
(400), `unsupported_language`, `unknown_voice`, `input_too_long`, `too_many_items`. Content type and
filename are never trusted: images are sniffed by header (png, jpeg, gif, bmp, webp), audio by magic
(wav, flac, ogg, mp3, aac, m4a, webm); dimensions come from the header, so a decompression bomb is
refused by pixel count without decoding. Engine errors pass through with their status and code.

### Engine interpreter per kind

Some kinds cannot share a Python environment (image generation needs a different stack). The interpreter of a
model is, in order: `models[].python`, `engine.python_by_kind.<kind>` (kind = the configured `models[].kind`,
or the kind the probe/ready reported), else `engine.python` (`--engine-python`). It is used for the probe and
for the engine process. At start and at every rescan a model whose interpreter is not an executable file is
`unavailable` with the reason "the engine interpreter ... is missing or not executable" (file name only, never
a path); the server still starts and models of other kinds are unaffected. Probing is two-step: step 1
always runs under `engine.python` (kind detection needs no optional packages and never imports MLX, so the
kind is right); if the interpreter resolved for that kind or model differs, the folder is probed again with
it and its verdict (`supported`, `reason`, capabilities, scratch) replaces the first, because the extras
are checked in that environment. Without a separate interpreter the first verdict stands (a missing extra
makes the model `unavailable` with the engine's reason). Both steps are cached per interpreter. Admin models
carry `interpreter_setting`: `models[].python`, `engine.python_by_kind.<kind>` or `engine.python` (the name of
the setting, never the path).

Bundled runtime. When `--engine-python`, `engine.python` and `SILICA_ENGINE_PYTHON` are all empty, the
gateway resolves its own executable through symlinks and looks for `engine/python/runtime.json` in the
same directory (inside the app: `Silica.app/Contents/Resources/`). The manifest's `interpreter` is a
path relative to `engine/python`; it must not be absolute or contain `..`, and the file must exist and
be executable. A missing manifest means "no bundled runtime"; a manifest or interpreter that is there
but unusable is logged as a warning and ignored. Processes started with the bundled interpreter (engine
and probe) get `PYTHONDONTWRITEBYTECODE=1` and `PYTHONNOUSERSITE=1`, because the signed bundle must not
be written to; a user-supplied or per-model interpreter never gets them. At startup the gateway logs
once `engine interpreter` with `python` and `source` (`flag`, `config`, `env` or `bundled`), or a
warning when there is none.

```yaml
engine:
  python: /opt/silica/venv/bin/python
  python_by_kind: {image: /opt/silica/venv-image/bin/python}
models: [{id: flux, path: ..., kind: image, python: /opt/other/bin/python}]   # python is optional
```

### Remote images

Disabled unless `modalities.remote_images.enabled: true`. When enabled: scheme http/https only, no
credentials in the URL, no proxy, at most 8 remote images per request, `max_bytes` (20 MiB) and
`timeout` (10 s) per image, at most `max_redirects` (3) redirects. Every address the name resolves
to is checked at connect time and loopback, private, link-local, multicast, unspecified, CGNAT and
IPv4-mapped forms of those are refused (400 `image_url_not_allowed`), for each redirect hop too.

### Media directory

`<state dir>/media` (0700); every engine instance gets its own `i-<random>` subdirectory (0700),
passed as `--media-dir`. Input files are written by the gateway with a random 32-hex name, an
extension taken from the sniffed format, mode 0600, `O_EXCL|O_NOFOLLOW`; they are deleted when the
request ends. Output files named by the engine are accepted only if they are absolute, regular files
directly inside the instance directory (symlinks resolved and refused), opened with `O_NOFOLLOW`, and
are deleted after reading. The directory is removed when the engine stops and stale instance
directories are swept at gateway start. `modalities.media_max_bytes` (512 MiB) caps the bytes in one
instance directory; beyond it a request gets 503 `media_storage_full` with `Retry-After`.

### Load failure reason

When an engine dies while loading a model, the model's `error` (admin `GET /admin/api/models`, state `failed`)
and the `message` of the public `model_load_failed` error carry the engine's own reason after the exit status,
for example `engine fatal: MissingExtra: No module named 'cv2'` or
`engine exited during load: exit status 1: ModuleNotFoundError: No module named 'cv2'`. The reason is the
`fatal` frame the engine sent, or, when it died without one, the last (up to 6) meaningful lines of its stderr
(JSON log lines shown as `event: error`, info and debug logs dropped), joined with ` | `. It is plain text
(control characters and terminal escapes removed), at most 512 bytes (the end of it is kept), and every absolute
path in it is shortened to `…/<last component>`. The app maps it by its text (`MissingExtra: …`); there is no
separate field.

### Queue wake-ups

A request that cannot proceed (its model is loading or draining, it waits its turn to load, or it waits for
memory) is parked in one queue ordered by arrival and is woken only when it could make progress: its model
settled, it is next in line to load (one request per model leads, the others follow it), or the memory that came
back covers what it asks for after the requests already woken for that memory. A request that is woken and
gives up (client gone, deadline) passes the queue on. The number of wake-ups therefore grows with the requests
served, not with the requests waiting (`silica:queue_wakeups_total`).

### Memory and admission

Non-chat models have no KV cache. Their footprint is weights x 1.05 + 512 MiB + process overhead
+ the scratch budget (see above), which is passed as `--kv-budget-bytes`; `--max-num-seqs`, lanes and the
cache directory are not passed. They are admitted, swapped and evicted by the same rules as chat.
Their concurrency is the engine's `max_concurrency`; a request waits in the engine queue.

### Config

```yaml
models: [{id: bge, path: ..., kind: embedding}]   # kind: auto | chat | vision | embedding | rerank | asr | tts | image | separation
server:
  body_timeout: 1m      # whole request body, ordinary requests
  upload_timeout: 10m   # Content-Length above 1 MiB
  body_limits: {default: 64MiB, chat: 64MiB, embeddings: 16MiB, rerank: 16MiB, transcriptions: 128MiB, speech: 16MiB, voices: 32MiB, images: 1MiB, separations: 128MiB}
modalities:
  media_max_bytes: 512MiB
  max_items: 2048       # inputs of one embeddings request / documents of one rerank request
  voices: {max_per_token: 20, max_bytes_per_token: 64MiB, max_sample_bytes: 20MiB, max_sample_seconds: 120}
  remote_images: {enabled: false, max_bytes: 20MiB, timeout: 10s, max_redirects: 3}
  engine: {max_batch: 0, max_input_tokens: 0, max_images: 0, max_image_pixels: 0, max_image_bytes: 0,
           vision_max_pixels: 0, max_audio_seconds: 0, max_audio_bytes: 0, max_video_bytes: 0, max_tts_chars: 0,
           separation_window_bytes: 0}  # 0 = engine default (separation: working memory of one model pass, passed as --separation-window-bytes)
```

Vision: `accepted` arrives when the first token is ready, so a chat request with images may wait before
anything is sent; no response header is written until `accepted` or a terminal error, and
`invalid_media`, `context_length_exceeded`, `template_error` then answer as plain HTTP errors even with
`stream: true`. `/tokenize` takes text and messages without image parts (image parts are 400).

### Observability

Metrics: `silica:modality_requests_total{route,kind,outcome}` (routes include `translation`, `voices`, `images`), `silica:modality_request_duration_seconds{route,kind}`,
`silica:modality_items_total`, `silica:modality_input_tokens_total`, `silica:modality_audio_seconds_total{direction}`,
`silica:modality_input_chars_total`, `silica:engine_modality_total{counter}`, gauge `silica:model_kind`.
Requests refused before they got a lease (queue full, insufficient memory, wrong kind, no model) are counted
too, as `silica:modality_requests_total{kind="unknown",outcome="error"}` of their route, chat routes included.
Logs carry route, model, kind and sizes, never payloads. The request journal has `modality` and
`items`, `audio_in_seconds`, `audio_out_seconds`, `chars`.

## Metrics (`/metrics`)

Names match vLLM so existing dashboards work; label `model_name` on all of them:

`vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`,
`vllm:prompt_tokens_total`, `vllm:generation_tokens_total`,
`vllm:request_success_total{finished_reason}`, `vllm:time_to_first_token_seconds`,
`vllm:inter_token_latency_seconds`, `vllm:e2e_request_latency_seconds`,
`vllm:request_queue_time_seconds`, `vllm:request_prefill_time_seconds`,
`vllm:request_decode_time_seconds`, `vllm:request_prompt_tokens`,
`vllm:request_generation_tokens`, `vllm:prefix_cache_queries_total`,
`vllm:prefix_cache_hits_total`, `vllm:num_preemptions_total`.

Silica-specific: `silica:model_state{model_name,state}`, `silica:model_loads_total`,
`silica:model_swaps_total`, `silica:model_load_seconds`, `silica:memory_limit_bytes`,
`silica:memory_reserved_bytes`, `silica:engine_active_memory_bytes`,
`silica:engine_footprint_bytes{model_name}`, `silica:engine_swapped_bytes{model_name}`,
`silica:swap_limit_bytes`, `silica:swap_growth_bytes`, `silica:model_hard_limit_bytes{model_name}`, `silica:memory_evictions_total{reason="swap"}`,
`silica:prefix_cache_bytes{tier="ram"|"disk"}`, `silica:prefix_cache_spills_total`,
`silica:offload_expert_hits_total`, `silica:offload_expert_misses_total`, `silica:offload_read_bytes_total` (expert cache of a model with its experts on disk),
`silica:http_requests_total{route,code}`, `silica:http_request_duration_seconds{route}`,
`silica:queue_rejected_total`, `silica:queue_wakeups_total` (waiting requests woken; see "Queue wake-ups"),
`silica:response_cache_requests_total{kind,result}` (`hit|miss|stored|bypass|inflight_shared`), `silica:response_cache_bytes`, `silica:response_cache_entries`, `silica:response_cache_evictions_total{reason}` (`size|ttl|space|cleared|corrupt`), `silica:response_cache_lookup_seconds` (see "Response cache"),
`silica:routing_matches_total{rule}`,
`silica:routing_fallthrough_total{reason}` (see "Routing rules"),
`silica:live_sessions`, `silica:live_turns_total`, `silica:live_audio_seconds_total{direction}`, `silica:live_commit_latency_seconds`, `silica:live_errors_total{code}`, `silica:live_ignored_events_total{kind}` (see "Live transcription"),
`silica:token_requests_total{token}` and `silica:token_rejections_total{reason}` (see "Tokens"),
`silica:hub_*` (see "Model hub").

## Response cache

An exact repeat of a request is answered from disk: the model is not acquired, not loaded and the
engine is not called. It is **off by default** (`response_cache.enabled`), because stored answers
are user content on disk. It covers chat, completions, embeddings, rerank, transcriptions, speech,
images and separations; every kind has its own switch (`response_cache.kinds`).

### Where it sits

After authentication, token scopes and rate limits, and after the model is resolved (routing rules
included), but before the lease on the model: a hit never queues, never loads and never counts
against the memory limit. The check costs one file read; the key is computed only when the
request is eligible.

### The key

SHA-256 over a canonical, length-prefixed encoding of:

- the key schema version, the endpoint kind, the canonical model id (the model that routing chose,
  not the name the client used), the **model fingerprint** and the effective per-model options that
  change output (compute/vision dtype, MoE experts and rescale, draft and MTP settings, thinking
  budget, fast path, chat template kwargs);
- the normalised request parameters of the kind: for chat the messages, tools, sampling, token
  limits, stop, logprobs, structured-output settings, template kwargs, reasoning effort; for
  completions the prompts and `echo`; for embeddings the inputs, instruction, dimensions,
  truncation and encoding; for rerank the query, documents, instruction, `top_n`,
  `return_documents`; for transcriptions the audio, language, task, prompt, granularities and
  response format; for separations the audio and `speakers`; for speech the text, voice, speed, language, instructions, formats; for images
  the prompt, negative prompt, size, steps, guidance, count and seed;
- the **content hash** of all media (image parts, audio, embedding media; remote media is hashed
  after the gateway fetched it, never by URL). A stored voice is identified by the hash of its
  sample and its text, never by its name;
- the token id when `scope: token`.

Never in the key: `user`, `priority`, `stream`, `stream_options`, request ids. The raw body is
never hashed, so key order and spacing in JSON do not matter and one answer serves a streaming and
a non-streaming request. Keys are taken from the request as the client sent it, not from values the
engine capabilities adjusted: the key is the same before and after the model was probed, and the
only effect is that two spellings that end in the same engine call are two entries.

**Model fingerprint**: SHA-256 over the content of `config.json`, the tokenizer files, the chat
template and `generation_config.json` (and the other small config files of the folder), the name,
size and mtime of every weight file (all formats, subfolders, symlinks followed), the gateway
version and the engine version. The engine version is known only while an engine runs, so the
gateway remembers the last one per interpreter in `engine-versions.json` next to the entries; a
cold gateway therefore still hits, and an engine upgrade makes old answers unreachable. A model
whose fingerprint cannot be computed bypasses the cache. The fingerprint is cached per model and
recomputed on a rescan, a registration change, a changed path or after one minute.

### What is cached

- Text (chat, completions) is cached when it is deterministic: an explicit `temperature: 0` or an
  explicit `seed`. Sampled text (any other request) is cached only when `allow_sampled` is on,
  globally or in a routing rule.
- Embeddings, rerank, transcriptions, separations and speech are deterministic.
- Images only with an explicit `seed`; without one they are never cached.
- Never stored: errors, cancelled or partial results, streams that did not end normally, a
  `length` finish that the server's own limit caused (it is stored only when the client set
  `max_tokens` and reached it), and any other finish reason that indicates a cut.
- Answers over `max_entry_bytes` are not stored (counted as bypass).

### Headers

| Request `X-Silica-Cache` | Effect |
|---|---|
| (absent) | lookup, and store on a miss |
| `no-store` | no lookup and no store |
| `refresh` | no lookup, the fresh answer replaces the stored one |
| anything else | `400 invalid_request_error`, `param: X-Silica-Cache`, the message names the allowed values; checked on every generation and modal route whether or not the cache is on |

Response `X-Silica-Cache`: `hit` for an answer from the cache; `stored` for a non-streaming answer
that was just stored; absent otherwise. A live **stream** never carries `stored`: its headers are
sent before the result is known. `X-Silica-Model` and the routing headers are the same as for a
live answer.

### Replay

The cache keeps a typed result plus usage, not HTTP bytes, and replays it through the same
writers as a live answer, with a fresh id and `created`. Streams replay as valid SSE: the role
chunk (chat only), reasoning, content and tool-call chunks, the finish chunk, the usage chunk when
asked for, and `[DONE]`; the chunking is not the original's. Speech replays as a WAV file, raw
PCM or SSE audio deltas plus the done event. Images replay the completed event (progress events
are not replayed).

**Usage on a hit** reports the original token counts, and `prompt_tokens_details.cached_tokens` is
set to `prompt_tokens`. That is the field OpenAI clients already read for prompt tokens that were
not computed, so a hit is visible without a field they do not know; `X-Silica-Cache: hit` is the
explicit marker.

### In-flight deduplication

Identical requests that arrive while the first one runs wait for it and are answered from its
result (`inflight_shared`). Cancelling a waiter does not cancel the leader. If the leader fails or
stores nothing, the waiters run normally.

### Storage

One file per answer under `<dir>/<2 hex>/<64 hex>.rce`: the payload, a JSON header (kind, model,
times, info) and a trailer with the header length, a CRC and a magic. Files are written to
`<dir>/tmp`, fsynced and renamed, so a crash leaves no partial entry. At start the directory is
scanned, the trailer of every file is validated, leftovers in `tmp` are removed, and corrupt files
are dropped and counted; there is no separate index to lose. The directory is 0700, files 0600.
LRU recency is kept in the file mtime. Limits: `max_bytes` (`auto` uses the prefix-cache formula
and keeps 10% of the volume free; if the volume cannot be read nothing is stored), `ttl`,
`max_entry_bytes`. Eviction is least recently used; expired entries are removed on access and by a
sweep every minute.

### Privacy

File names are hashes only, and request text is not logged. The stored payloads are answers
(chat text, transcripts, audio, images) and are readable by anyone with the user's file access;
with `scope: shared` an answer is served to every token that sends the same request, with
`scope: token` only to the token that created it. With `scope: shared`, the `X-Silica-Cache: hit`
header and the short response time tell a token that another token (or the same one earlier) sent the
same request; use `scope: token` where that must not be known. Clear the cache with the admin API, or
delete the directory.

### Configuration

`response_cache` in the config file (see "Config file") and the `--response-cache*` flags. A
routing rule may carry `"response_cache": {"enabled": false, "allow_sampled": true, "ttl": "1h"}`
(all optional; chat and completions only, as rules only apply to them); it adjusts the global
values for requests the rule served: `enabled: false` switches the cache off for them, but `enabled:
true` never switches on a cache that is off globally or through the admin switch. Settings changed through the admin API are saved in
`response_cache.json` in the state directory and applied over the file at the next start.

### Admin API

- `GET /admin/api/response-cache` returns `{"enabled","entries","bytes","max_bytes",
  "oldest_age_seconds","corrupt_entries_dropped","kinds":{"chat":{"entries","hits","misses",
  "stores","evictions","bypasses","inflight_shared"},...},"settings":{...}}`. Counters are since the
  gateway started.
- `POST /admin/api/response-cache/clear` with `{"kind":"chat","model":"qwen3-1.7b"}` (both
  optional; neither clears everything) returns `{"removed_entries","removed_bytes"}`.
- `PUT /admin/api/response-cache/settings` takes any of `enabled`, `scope`, `allow_sampled`, `ttl`,
  `max_bytes` (number, size string or `"auto"`), `max_entry_bytes`, `kinds`; an empty or invalid
  patch is a 400 and changes nothing.

The request journal's view has `cache`: `hit`, `stored`, `bypass` or empty. A hit has state
`cached`, and is left out of the token totals and the throughput figures, so it does not distort
them.

## Admin transport

The admin API exists only on a local Unix socket; the gateway serves no HTML or JavaScript. The
macOS app and `silica admin` are built against this contract.

- **Socket.** `--admin-socket` / `server.admin_socket`, default
  `~/Library/Application Support/silica/admin.sock`. The parent directory is created with mode
  0700, the socket has mode 0600. A socket file left by a dead process is removed at start, but
  only when nothing answers on it; a live gateway on the same path makes the start fail; a path that
  is not a socket is never touched. The file is removed on shutdown. The path must fit the OS limit
  for socket paths (103 bytes on macOS).
- **Protocol.** Plain HTTP/1.1 over the socket (no `Host` check). Routes `/admin/api/*` and
  `GET /metrics`, same JSON as below. `GET /admin/api/events` is a `text/event-stream`. There is no
  `/v1/*`, no `/health` on the socket.
- **Authentication = peer credentials.** The gateway reads the effective uid of every connecting
  peer (`LOCAL_PEERCRED` on macOS, `SO_PEERCRED` on Linux) and closes connections whose uid differs
  from its own, with a warning in the log. No key is sent or checked on the socket.
- **TCP listener.** `/admin/*` and `/metrics` are not mounted on it at all (404). There is no
  remote admin and no admin key; to manage another Mac forward its socket over SSH (see Security).
- **Start-up output.** `silica serve` logs the admin socket path (`admin_socket`).
- **CLI.** `silica admin [--socket PATH] PATH` does one request on the socket and prints the body.
  `PATH` is a route (`/admin/api/models`, `/metrics`) or a short name under `/admin/api/`
  (`overview`, `models`, `requests`, `events`). `--method POST` and `--data JSON` send a body. The
  exit code is 1 for HTTP status 400 and above.

## Admin API

Served on the admin socket only. JSON only. Timestamps are RFC 3339; durations are milliseconds.

`GET /admin/api/overview`
```json
{"version":"0.1.0","started_at":"…","uptime_ms":123456,
 "host":{"chip":"Apple M2 Max","memory_total_bytes":68719476736},
 "memory":{"limit_bytes":48103633715,"reserved_bytes":9663676416,"engine_active_bytes":4200000000,
          "swap_limit_bytes":1073741824,"engine_footprint_bytes":5300000000,"engine_swapped_bytes":12000000},
 "totals":{"running":12,"waiting":3,"requests_total":9812,"errors_total":4,
           "prompt_tokens_total":1203345,"generation_tokens_total":412004,
           "tokens_per_second":1180.5,"requests_per_second":3.2},
 "default_model":"qwen3-1.7b","auth_required":true}
```

`GET /admin/api/models` → `{"models":[Model]}`
```json
{"id":"qwen3-1.7b","path":"/…/Qwen3-1.7B-4bit","aliases":["gpt-4o-mini"],"source":"config",
 "state":"ready","pinned":false,"is_default":true,"error":null,
 "weights_bytes":1021313024,"footprint_bytes":8068792320,"kv_budget_bytes":6442450944,"overhead_bytes":605028352,"kv_sequences":32,
 "footprint_actual_bytes":5300000000,"swapped_bytes":12000000,"hard_limit_bytes":8068792320,
 "max_model_len":32768,"max_num_seqs":32,"idle_ttl_ms":900000,
 "engine_options":{"compute_dtype":"auto","vision_dtype":"auto","moe_active_experts":null,"moe_rescale":"none","draft":"lookup","draft_seeded":false,"thinking_budget":null,"fast_path":true,"mtp_sampling":"speculative","mtp_draft_vocab":"full","mtp_wide_verify":true,"qsa_prealloc_index":true,"mtp_head_prefill":true,"mtp_cost_recovery":true,"mtp_warmup":true,"ngram_host_ids":true,"mtp_depth_cost":"per_width","mtp_seeded":true,"vision_prefill_plain":true,"ngram_readahead":true,"ngram_resident_scales":true,"ngram_scales_bytes":0,"ngram_resident_scales_auto":false,"vision_prefill_tokens":2048,"vision_prefill_tokens_auto":true,"vision_checkpoint_tokens":2048,"vision_checkpoint_tokens_auto":true,"vision_prefill_rows":2,"fast_path_decode":true,"fast_path_hyper":true,"decode_eval_stride":1,"decode_eval_stride_auto":true,"set":[]},
 "loaded_at":"…","last_used_at":"…","load_ms":1840,
 "inflight":12,"waiting":3,"tokens_per_second":1180.5,
 "capabilities":{"chat_template":true,"thinking":true,"tool_calling":true},
 "engine":{ …last `stats` event verbatim, or null… }}
```
`source` is `config`, `discovered` or `cli`.

`POST /admin/api/models/{id}/load` → 202 `{"state":"loading"}` (asynchronous; same memory rules
as a request-triggered load).
`POST /admin/api/models/{id}/unload` body `{"force":false}` → 202. Without `force` the model
drains first; with `force` in-flight requests are cancelled.
`POST /admin/api/models/{id}/pin` body `{"pinned":true}` → 200 `Model`; `pinned` is required, a body
without it is 400 (a missing field never unpins).
`POST /admin/api/models/{id}/default` → 200 `Model` (becomes `default_model`).
`POST /admin/api/models/{id}/activate` → 202: make it the default, load it, and unload every
other unpinned model once idle (the manual "switch").
`POST /admin/api/rescan` → 200 `{"added":["…"],"removed":["…"]}` re-reads `models_dir`.

`GET /admin/api/requests?limit=100` → `{"requests":[Request]}` in-flight first, then recent:
```json
{"id":"chatcmpl-…","model":"qwen3-1.7b","route":"chat","stream":true,"state":"running",
 "started_at":"…","queue_ms":3.1,"ttft_ms":44.0,"duration_ms":1980.0,
 "prompt_tokens":812,"cached_tokens":768,"completion_tokens":128,
 "tokens_per_second":64.6,"finish_reason":null,"error":null,
 "requested_model":"auto","rule":"cfg-short-chat-to-the-small-model"}
```
`model` is the model that served (or will serve) the request, `requested_model` is the name the
client sent, `rule` is the id of the routing rule that chose the model (`null` when none did).
`route` is `chat`, `completion`, `embeddings`, `rerank`, `transcription`, `translation`, `separation`, `speech`, `voices`,
`images`, `tokenize` or `detokenize`; the last two have `items` 1 and `prompt_tokens` set to the number of
tokens counted (tokenize) or given (detokenize). `state`: `queued`, `running`, `done`, `error`, `cancelled`. The gateway keeps the last 500
finished requests in memory (metadata only, never prompt or completion text).

`GET /admin/api/events` → `text/event-stream`. Every second: `event: snapshot` with
`data: {"overview":…,"models":[…]}`. On model state change: `event: model` with the `Model`. While model
downloads run: `event: downloads` (see "Model hub").

Limits: `GET /admin/api/limits`, `PUT|DELETE /admin/api/limits/global`,
`PUT|DELETE /admin/api/limits/models/{id}` and `DELETE /admin/api/limits/calibration` (see "Limits").

Errors: `{"error":{"code":"not_found|bad_request|conflict|unauthorized|insufficient_memory|invalid_rule|invalid_limits","message":"…","fields":[{"path":"when.prompt_chars.max","message":"…"}]}}`;
`fields` is present only for `invalid_rule` (routing rules), `invalid_token_spec` and `invalid_limits` (HTTP 400).
`insufficient_memory` is HTTP 409 here (the model cannot be loaded now), not the 503 of the OpenAI API.

## Model hub

The gateway can search the Hugging Face Hub and download models into its models directory, so the
Mac app can show a marketplace and the CLI can do the same. Everything here is **admin socket only**
(see "Admin transport"): no route exists on the model API, and nothing reaches the hub unless an
admin call asks for it. Search works without a models directory; downloads need one.

### Hub endpoints used

All requests are `GET` with `User-Agent: silica/<version>`; no user identifier is ever sent.
Documentation: <https://huggingface.co/docs/hub/api> and the OpenAPI document at
<https://huggingface.co/.well-known/openapi.json>.

| purpose | request |
|---|---|
| search | `/api/models?search=&filter=&author=&pipeline_tag=&sort=&direction=-1&limit=&expand=…` (page cursor from the `Link: <…>; rel="next"` header) |
| repository info and sizes | `/api/models/{repo}/revision/{rev}?blobs=true` (commit sha, `gated`, siblings with `size` and `lfs.sha256`) |
| complete file list | `/api/models/{repo}/tree/{commit}?recursive=true` (paged by `Link`; `oid` for plain files, `lfs.oid` = sha256 for LFS files) |
| file | `/{repo}/resolve/{commit}/{path}` with `Range`; answers 307/302 to a CDN |

The token, when there is one, goes only to the hub host as `Authorization: Bearer …`; it is dropped
when a redirect leads to another host, and a redirect to plain HTTP (except loopback) is refused.
A 429 is honoured through `Retry-After` or the `RateLimit: …;t=<seconds>` header.

### Configuration

```yaml
hub:
  url: https://huggingface.co   # --hub-url / env SILICA_HUB_URL; HTTPS required unless the host is loopback
  cache_ttl: 5m                 # search pages and repository info are reused this long
  cache_entries: 512
  request_timeout: 30s          # one catalog request
  enrich_concurrency: 4         # repositories of one search page looked up in parallel for their sizes
  max_downloads: 2              # running at once; the rest are queued
  max_retries: 6                # consecutive failed attempts per file (an attempt with progress resets it)
  retry_backoff: 1s             # exponential, doubled up to retry_max_backoff, with jitter
  retry_max_backoff: 30s
  retry_after_cap: 5m           # longest wait the hub may ask for through Retry-After
  stall_timeout: 1m             # no bytes this long: the attempt is abandoned and retried
  min_free: auto                # free space that must remain after all active downloads finish:
                                # 1% of the models volume, or a size
  auto_resume: false            # restart downloads that were running when the gateway stopped
```

Precedence for the URL: `--hub-url`, then `hub.url`, then `SILICA_HUB_URL`, then the public hub.
The hub token may come from `SILICA_HUB_TOKEN` (deliberately not `HF_TOKEN`, which other tools send
to mirrors); a token stored through the admin API wins over it.

### Where things live

```
<state dir>/downloads.json            download jobs (mode 0600), see below
<state dir>/hub-token.json            {"version":1,"token":"hf_…"} (mode 0600, never returned by any route)
<models dir>/.silica-hub/<job id>/    work area of one download, ignored by model discovery
    partial/                          files being received (`<path>` is resumed with Range)
    content/                          verified files; renamed to <models dir>/<name> when complete
<models dir>/<name>/.silica-hub.json  marker written into every installed model:
                                      {"repo","revision","commit","variant","files":[…],"installed_at"}
```

The target is the first `models_dir`. A model is installed by renaming `content/` to
`<models dir>/<name>` (same filesystem, atomic) after every file is verified, and then the model
registry is rescanned, so the model appears in `GET /admin/api/models` without a restart; saved limits
of a model that returns are restored as for any rescan. `name` defaults to the repository name and
must be one visible path component (letters, digits, `.`, `_`, `-`, not starting with a dot).

`downloads.json`: `{"version":1,"jobs":[{"id","repo","revision","commit","name","variant","files":
[{"path","size","sha256","git_oid","done"}],"state","error":{"code","message"},"interrupted",
"created_at","updated_at","started_at","finished_at"}]}`. Byte progress is not stored; it is
recomputed from the partial files at start. The last 100 finished jobs are kept. A corrupt file is
renamed `downloads.json.corrupt-<time>` and the gateway starts with an empty list.

Redirects and addresses: every connection the hub client opens (a redirect to a CDN included) is made after
the gateway resolved the name itself, and an address inside the machine or its network (loopback, private,
link-local, unspecified, multicast) is refused whether it was written as a literal or came out of a hostname.
Exempt: the configured hub host itself (a mirror may be on a private network), and, for a hub that is a plain-HTTP
loopback URL, loopback addresses. Redirects to plain HTTP are refused too. With an HTTP proxy configured in the
environment the proxy resolves the name and this check cannot see it.

Safety rules the manager enforces: repository ids must be `owner/name` of `[A-Za-z0-9._-]`;
file names from the hub are rejected when absolute, containing `..`, `.`, `\`, control characters or
empty parts, or when they collide (by case, or file vs directory); every directory is created
without following symlinks; nothing is written outside `<models dir>/.silica-hub/<job id>`.
The revision is resolved to a commit sha once and the whole download is pinned to it. Files with
an LFS oid are verified by sha256, plain files by their git blob sha1; a mismatch fails the job
(`checksum_mismatch`) and the file is fetched again from scratch on resume.

### Download states

```
queued -> running -> completed
   |         |  \-> failed     (resume: back to queued, partial files are kept)
   |         \----> paused     (pause; also after a gateway restart, with "interrupted": true)
   \--------------> cancelled  (cancel from queued, running, paused or failed; files are deleted)
paused -> queued (resume)
```

`phase` (only while `running`): `preparing`, `downloading`, `verifying`, `waiting` (before a retry,
`retry_at` is set), `installing`. A download that was running when the gateway stopped comes back
`paused` with `interrupted: true` (or queued again when `hub.auto_resume` is true).
`pause`, `resume`, `cancel` answer 409 `conflict` when the state does not allow them: pause needs
`queued` or `running`, resume needs `paused` or `failed`, remove needs a finished download.

### Fit verdict

`fit` reuses the gateway's own memory rule (`models.Footprint`): the estimated footprint is
`weights × 1.05 + KV budget + 512 MiB + 1 GiB`; for non-chat kinds the KV part is the fixed 1 GiB
scratch instead. The KV budget is `engine.defaults.kv_budget` or, when unset, the budget derived from the
repository's `config.json` ("Default KV budget"), else the constant derived from the memory limit.
The estimate is compared the way a local model is (the same three answers):

| `verdict` | when |
|---|---|
| `fits` | `footprint_bytes <= free_bytes`: it can be loaded now, without unloading anything |
| `fits_after_unloading` | `free_bytes < footprint_bytes <= limit_bytes`: it is within the memory limit, but loading it evicts other models |
| `exceeds_limit` | `footprint_bytes > limit_bytes`: load admission refuses it |
| `unknown` | sizes not known, or a GGUF repository with several variants where the variant decides (the detail route gives a verdict per variant); `footprint_bytes` is `null` |

`free_bytes` is the memory that can be reserved right now: `limit_bytes` less what the loaded models reserve
(never below 0), and no more than the Mac has available when `memory.require_available` is on. It is present in
every `fit`, also when the verdict is `unknown`, and is read when the answer is built (the catalog cache holds
hub data only), so it follows loads and unloads. An older client that knew only `fits` / `exceeds_limit` must
treat `fits_after_unloading` as "fits the limit". The weights
are `*.safetensors`, `*.gguf` and `*.bin` files.

`kind` comes from the hub's `pipeline_tag` (`text-generation` is chat, `image-text-to-text`,
`image-to-text` and `visual-question-answering` vision, `feature-extraction` and `sentence-similarity`
embedding, `text-ranking` rerank, `automatic-speech-recognition` asr, `text-to-speech` and `text-to-audio` tts,
`text-to-image` image, `audio-to-audio` separation: the hub files speech enhancement under the same task and its
metadata does not say which models are separators, so an MLX repository of that task is offered and only the engine's probe (`model_type` `sepformer`) decides). A repository without a `pipeline_tag` takes the first of its tags that names such a task.
A `reranker` tag, or a name containing `rerank`, makes it rerank; a name containing `embed` makes a
`text-generation` or `feature-extraction` repository embedding. Anything else is `unknown`.

The `kind` search filter uses only the hub's documented model-list filters: `pipeline_tag` (one task per query)
and `filter` (a tag every result carries; ANDed with the `format` filter `mlx` / `gguf`, which is a library
tag). The hub's `filter` matches any tag, so a repository tagged `mlx` may hold GGUF files too; the gateway
classifies every result itself and lists only those whose `format` equals the requested one and whose `kind`
equals the requested one (a page may then hold fewer than `limit` results). Because the hub takes one task per query and has no OR, a kind is searched with one query per task:

| `kind` | hub queries |
|---|---|
| `chat` | `pipeline_tag=text-generation` |
| `vision` | `pipeline_tag=image-text-to-text`, `pipeline_tag=image-to-text` |
| `embedding` | `pipeline_tag=feature-extraction`, `pipeline_tag=sentence-similarity` |
| `rerank` | `pipeline_tag=text-ranking`, `filter=reranker` |
| `asr` | `pipeline_tag=automatic-speech-recognition` |
| `tts` | `pipeline_tag=text-to-speech`, `pipeline_tag=text-to-audio` |
| `image` | `pipeline_tag=text-to-image` |
| `separation` | `pipeline_tag=audio-to-audio` (MLX only) |

The results of the queries are merged in the order of `sort` (ties by id), duplicates dropped, and a result is
kept only when the gateway's own classification (`kind` above) agrees, so a chat search does not list a model
named like an embedding or reranker model. A page therefore may hold fewer than `limit` results while
`next_cursor` is not null: keep following it. For a kind with several queries `next_cursor` is an opaque
cursor of this gateway (it names where each query stands) and is valid only for the same search parameters;
another one is 400 `bad_request` (`fields`: `cursor`). A repository whose card carries none of these tags still cannot be found by `kind`; a
search without `kind` lists it, with the `kind` the gateway derives.

### Routes

All bodies and answers are JSON. Errors use the common envelope (see "Admin API") and, where it
helps, `error.details`:
`{"error":{"code":"…","message":"…","details":{"need_bytes":1,"free_bytes":1,"retry_after_ms":1,"variants":["…"],"job_id":"dl_…"}}}`;
only the fields that apply are present.

**`GET /admin/api/hub`**

```json
{"base_url":"https://huggingface.co","downloads_enabled":true,"models_dir":"/Users/me/models",
 "token":{"configured":false,"source":"none"},
 "free_bytes":157604900864,"min_free_bytes":1073741824,"reserved_bytes":0}
```

`downloads_enabled` is false and `models_dir`, `free_bytes`, `min_free_bytes` and `reserved_bytes` are null
when the gateway has no models directory. The three numbers are the disk rule the server enforces on a
download, for the volume of the models directory: `free_bytes` is the free space now, `min_free_bytes` is
`hub.min_free`, `reserved_bytes` is what queued and running downloads still have to write. A download of N
bytes is accepted when `free_bytes >= N + reserved_bytes + min_free_bytes`; otherwise it is refused with
`insufficient_disk`. A volume that cannot be read fails the request (500).

**`GET /admin/api/hub/search?q=&kind=&format=&author=&sort=&limit=&cursor=&sizes=&supported=`**

`supported`: `true` (default) lists only repositories the engine can load; `false` lists everything the hub
returns and marks each entry (see "Supported models"). `kind`: `chat|vision|embedding|rerank|asr|tts|image` (see "Fit verdict" for how it is searched). `format`: `mlx|gguf`. `sort`:
`downloads` (default), `likes`, `updated`, `created`, `trending`. `limit`: 1..50, default 20.
`cursor`: the `next_cursor` of the previous page. `sizes`: `true` (default) looks up the size of each
result; `false` skips those lookups (faster, sizes and fit then `null` / `unknown`; `free_bytes` stays). Answer:

```json
{"results":[{
   "id":"mlx-community/Qwen3-1.7B-4bit","author":"mlx-community","name":"Qwen3-1.7B-4bit",
   "kind":"chat","format":"mlx","quantization":"4-bit","pipeline_tag":"text-generation",
   "downloads":123456,"likes":12,"last_modified":"2026-03-01T10:00:00Z","license":"apache-2.0",
   "gated":false,"size_bytes":984000000,"weights_bytes":983000000,"variant_count":0,
   "fit":{"verdict":"fits","footprint_bytes":3000000000,"limit_bytes":25769803776,"free_bytes":16000000000,
          "weights_bytes":983000000,"kv_budget_bytes":1073741824,"overhead_bytes":943258176,"kv_sequences":32},
   "supported":true,"unsupported_reason":null,"installed":false,"installed_as":null}],
 "next_cursor":"eyJ…","sizes_complete":true}
```

**Supported models.** Every entry (search, detail, featured) has `supported` (boolean) and
`unsupported_reason` (a short sentence, `null` when supported). A repository is supported when the engine would
recognise it, decided from hub metadata by the engine's own detection rules (`kind` must be known):

| `format` | supported when |
|---|---|
| `mlx` | the kind is known (every kind runs on MLX) |
| `gguf` | the kind is chat, vision, embedding, rerank or asr |
| `other` | the kind is `asr` and the repository is a CTranslate2 model (tag or library `ctranslate2`, or `model.bin` + `vocabulary.json` at its root) or a whisper.cpp model (tag or library `ggml`, or a `ggml-*.bin` file at its root) |

Everything else (`clip-vit-base-patch32`, `t5-small`, `wav2vec2`, a diffusion pipeline without MLX weights, a
repository whose task is unknown) is unsupported, with `unsupported_reason` such as `not an MLX or GGUF model` or
`the kind of the model (chat, vision, embedding, ...) cannot be determined`. The curated list is always supported.
By default (`supported=true`) the search sends one hub query per runtime of the kind (the hub's `filter` tag
`mlx`, `gguf`, `ctranslate2`, `ggml`; one task per query, see "Fit verdict") and merges them in sort order, so
pages are filled from the supported runtimes and the cursor stays valid across them; the gateway then drops what
it classifies as unsupported, so a page may still hold fewer than `limit` results while `next_cursor` is set.
With `supported=false` and no `format` a single unfiltered query runs, as before. `format=other` is not a valid
filter value; `ctranslate2` and whisper.cpp models are found with `kind=asr`.

`format` is `mlx`, `gguf` or `other`; `quantization`, `pipeline_tag`, `license`, `last_modified`,
`size_bytes`, `weights_bytes`, `installed_as` and `next_cursor` are null when unknown / not applicable.
`size_bytes` is what a download with no selection fetches; for a GGUF repository with several
variants it is null and `variant_count` says how many. `gated` models can be searched but need a hub
token to download. `installed` is true when a model directory carries a marker of this repository or a
registered model has the repository's name; `installed_as` is its model id. `sizes_complete` is false
when some size lookup failed (rate limit, hub down); the page is still returned.

**`GET /admin/api/hub/models/{owner}/{name}?revision=`**

The search entry above plus the commit, the file list and the GGUF variants:

```json
{"id":"Qwen/Qwen3-8B-GGUF", "…":"all fields of a search result", "revision":"main",
 "commit":"0123456789abcdef0123456789abcdef01234567",
 "files":[{"path":"Qwen3-8B-Q4_K_M.gguf","size_bytes":5027783488,"sha256":"…","lfs":true},
          {"path":"README.md","size_bytes":1234,"sha256":null,"lfs":false}],
 "variants":[{"id":"Q4_K_M","quantization":"Q4_K_M","files":["Qwen3-8B-Q4_K_M.gguf"],
              "size_bytes":5027784722,"weights_bytes":5027783488,
              "fit":{"verdict":"fits","footprint_bytes":6000000000,"limit_bytes":25769803776,"free_bytes":16000000000}}]}
```

`variants` is empty for non-GGUF repositories. Variants group sharded files (`-00001-of-00002`);
`mmproj-*` projector files are never a variant. `size_bytes` of a variant includes the
repository's non-GGUF files (README, config). Revision may be a branch, tag or commit; default `main`.

**`GET /admin/api/hub/featured`**

The "verified with silica" list embedded in the binary (`internal/hub/featured.json`), enriched like
search results and cached; each entry is a search entry plus:

```json
{"models":[{"id":"mlx-community/Qwen3-0.6B-4bit","…":"all fields of a search result",
            "note":"Smallest chat model, a quick first download",
            "variant":"","files":[],"live":true}],
 "offline":false}
```

`variant` / `files` are the selection a download of this entry must use (pass them to the start
route). When the hub cannot be reached, entries keep the static data (`id`, `kind`, `note`,
selection, `live: false`, `fit.verdict: "unknown"`) and `offline` is true; the route still answers 200.

**`POST /admin/api/hub/downloads`** → 202 with a download

Body: `{"repo":"owner/name","revision":"main","variant":"Q4_K_M","files":["*.json"],"name":"my-dir","allow_unsupported":false}`;
only `repo` is required. A repository the engine cannot load (`supported: false`, see "Supported models") is
refused with 422 `unsupported_model` unless `allow_unsupported` is `true`; curated repositories always pass. `files` are exact paths or globs (`*` does not cross `/`) and select files
instead of the whole repository; with `variant`, they are added to the variant's files. Checks, in
order: body, repository id and `name`, models directory, resolve the commit, file list, selection,
gated access, duplicate job / existing target, free disk space. The answer is the download (detail
view, with `files`):

```json
{"id":"dl_0123456789abcdef","repo":"mlx-community/Qwen3-1.7B-4bit","revision":"main",
 "commit":"0123456789abcdef0123456789abcdef01234567","name":"Qwen3-1.7B-4bit","variant":null,
 "state":"running","phase":"downloading","error":null,"interrupted":false,
 "total_bytes":984000000,"done_bytes":10485760,"speed_bps":52428800,"eta_ms":18000,
 "files_total":6,"files_done":2,"attempt":0,"retry_at":null,
 "created_at":"2026-03-01T10:00:00Z","updated_at":"2026-03-01T10:00:05Z",
 "started_at":"2026-03-01T10:00:00Z","finished_at":null,"installed_as":null,
 "files":[{"path":"model.safetensors","size_bytes":983000000,"done_bytes":10485760,"state":"downloading"}]}
```

`state` of a file: `pending`, `downloading`, `done`. `error` is `{"code","message"}` when failed.
`eta_ms` and `speed_bps` are over the last 5 s (`0` / null before the first bytes). `attempt` is the
number of consecutive failed attempts of the current file. `installed_as` is set when completed.

**`GET /admin/api/hub/downloads`** → `{"downloads":[<download without "files">, …]}`; oldest first (creation order).

**`GET /admin/api/hub/downloads/{id}`** → one download with `files`.

**`POST /admin/api/hub/downloads/{id}/pause|resume|cancel`** (no body) → the download.
`resume` also retries a `failed` download. `cancel` deletes the partial files.

**`DELETE /admin/api/hub/downloads/{id}`** → `{"removed":1}`; forgets a finished download.
**`POST /admin/api/hub/downloads/clear`** → `{"removed":N}`; forgets all finished downloads.

**`GET /admin/api/hub/token`**, **`PUT /admin/api/hub/token`** `{"token":"hf_…"}`,
**`DELETE /admin/api/hub/token`** → `{"configured":true,"source":"file"}`; `source` is `file` (stored
through the API), `env` (`SILICA_HUB_TOKEN`) or `none`. The token itself is never returned or logged
and is masked (`hf_***`) in every error message. Setting or deleting it clears the catalog cache.

**Progress.** Poll `GET /admin/api/hub/downloads` (once a second is plenty), or read
`GET /admin/api/events`: while any download is active, and once after each state change, the stream
carries `event: downloads` with `data: {"downloads":[<download without "files">, …]}`.

### Error codes

| HTTP | `code` | when |
|---|---|---|
| 400 | `bad_request` | invalid body, query, repository id, name or file pattern (`fields` names the field); no file matches the selection |
| 400 | `variant_required` | several GGUF variants and none chosen; `details.variants` lists them |
| 400 | `unknown_variant` | `variant` is not in the repository; `details.variants` |
| 400 | `invalid_hub_token` | the token is empty, too long or has characters a token cannot have (the message never repeats it) |
| 401 | `hub_auth_required` | the hub answered 401 or 403 although a token is stored: the token is rejected or lacks the right |
| 403 | `gated_repo` | the hub marked the repository gated (`X-Error-Code: GatedRepo`, with or without a token) and the token is missing or has no access; accept the license on the hub site first |
| 422 | `unsupported_model` | the engine cannot load the repository (`message` says why); resend with `allow_unsupported: true` to download it anyway |
| 404 | `not_found` | repository, revision or file does not exist on the hub |
| 404 | `not_found_or_private` | no token is configured and the hub answered 401 without `X-Error-Code: GatedRepo`; the hub answers so for a repository that does not exist and for a private one, so the two cannot be told apart; set a token to see a private one |
| 404 | `download_not_found` | no such download id |
| 409 | `no_models_dir` | the gateway runs without a models directory |
| 409 | `insufficient_disk` | not enough free space; `details.need_bytes`, `details.free_bytes` (free space counts other active downloads and `hub.min_free`) |
| 409 | `download_in_progress` | the same repository and name is already downloading; `details.job_id` |
| 409 | `already_installed` | `<models dir>/<name>` exists |
| 409 | `conflict` | the action does not fit the download's state; the gateway is shutting down |
| 429 | `hub_rate_limited` | the hub throttles; `details.retry_after_ms` when it said how long |
| 502 | `hub_unavailable` | the hub is unreachable or answers 5xx |
| 502 | `hub_bad_response` | the hub's answer is malformed or unsafe (for example a path-traversing file name) |

In a failed download, `error.code` is one of `insufficient_disk`, `checksum_mismatch`, `gated_repo`,
`hub_auth_required`, `not_found`, `not_found_or_private`, `unsupported_model`, `hub_rate_limited`, `hub_unavailable`, `hub_bad_response`,
`target_exists`, `io_error`.

### CLI

```
silica search [--kind K] [--format mlx|gguf] [--author A] [--sort S] [--limit N] [--cursor C] [--json] QUERY
silica pull REPO [--revision REV] [--variant V] [--file PATTERN]... [--name DIR] [--detach]
silica downloads [list] [--json]
silica downloads pause|resume|cancel|remove ID
silica downloads clear
silica hub status
silica hub token set [--token-file FILE]    reads the token from FILE or a pipe, never from arguments
silica hub token delete
silica hub token status
```

All take `--socket PATH` (default: the default admin socket) and need a running gateway. `pull`
prints a progress line once a second (every 5 s when not on a terminal) and exits 0 when the model
is installed, 1 on failure, pause or cancel; Ctrl-C stops watching and leaves the download running.
`--detach` returns right after the download starts.

### Metrics

`silica:hub_requests_total{op,outcome}`, `silica:hub_request_duration_seconds{op}` (`op`: `search`,
`info`, `tree`, `file`), `silica:hub_downloads_total{outcome}` (`completed|failed|cancelled`),
`silica:hub_download_duration_seconds`, `silica:hub_downloaded_bytes_total`,
`silica:hub_download_retries_total{reason}`.

## Routing rules

Rules choose the model of a `/v1` generation request (chat and completions) automatically. They
sit in front of model resolution and use the ordinary lifecycle (load admission, LRU eviction,
pin, idle TTL) to actually serve the request. The macOS app edits them through the admin API.

### Rule

```json
{"id":"r-3f9c1a","name":"short chat to the small model","enabled":true,"priority":1,"source":"api",
 "when":{"requested_model":["auto","gpt-*"],"route":"chat","prompt_chars":{"max":4000},"has_tools":false},
 "use":["qwen3-1.7b","qwen3-8b"],"if_not_loaded":"load",
 "matches":128,"last_matched_at":"2026-12-11T10:12:03Z"}
```

- `id`: generated by the gateway (`r-` + 6 hex) for API rules; `cfg-<slug of name>` for config rules.
- `name`: 1-80 characters, required. `enabled`: default true.
- `priority`: read-only position in the ordered list, 1 = first. The order is the list order;
  the first matching rule that can serve the request wins. Change it with `PUT .../order`.
- `source`: `config` (seed from the `routing:` section, read-only) or `api`.
- `when`: every listed condition must hold; an absent condition does not restrict, an empty `when`
  matches every request. Note that a rule without `requested_model` also applies to requests
  that name a concrete model.
- `use`: 1-16 model ids (aliases are accepted), ordered. The first one that is configured and
  admissible serves. Ids that are not configured (yet) are skipped, not rejected, so a rule can
  mention a model that is discovered later.
- `if_not_loaded`: `load` (default: try `use` in order, loading and evicting by the normal rules),
  `prefer_loaded` (try the candidates that are already ready first, in `use` order, then the
  others in `use` order), `loaded_only` (only ready candidates; when none is ready the rule is
  skipped, nothing is loaded).
- `matches`, `last_matched_at`: counters since the gateway started (not persisted); a match is a
  request that the rule actually served.

### Conditions

Unknown fields anywhere in a rule are rejected (HTTP 400, `invalid_rule`, with the field path).
A range is `{"min":n,"max":n}`: both optional, at least one set, `min <= max`, bounds inclusive.

| condition | value | holds when |
|---|---|---|
| `requested_model` | list of names or globs | the `model` the client sent matches one entry. Glob: `*` any run of characters (also `/`), `?` one character, case-sensitive; no other syntax. `auto` is a normal name here |
| `route` | `chat` or `completion` | the endpoint |
| `client` | list of labels | the API key used has one of these labels. Keys without a label never match; with no API keys configured there is no client |
| `prompt_chars` | range | Unicode characters of all message texts (chat) or of all prompts (completions). Token-id prompts count as `tokens * 4` |
| `prompt_tokens` | range | exact count when the request carries token ids (completions with `[int]` prompts); otherwise the estimate `ceil(prompt_chars / 4)`. The explainer marks estimates |
| `max_tokens` | range | `max_completion_tokens`, else `max_tokens` of the request; a request without either never satisfies this condition |
| `has_tools` | bool | `tools` present, non-empty and `tool_choice` is not `none` |
| `has_images` | bool | some message has an `image_url`/`image` content part |
| `json_output` | bool | `response_format.type` is set and not `text` |
| `stream` | bool | `stream: true` |
| `text_matches` | RE2 pattern | matches (unanchored search) the first 8192 characters of the last `user` message (chat) or of the last prompt (completions). Pattern up to 512 bytes, compiled once when the rule is saved; embed flags as `(?i)` |
| `time` | `{weekdays, from, to, timezone}` | local time in `timezone` (IANA name, default the gateway host zone) is inside the window. `weekdays`: `mon`..`sun`, absent = every day. `from`/`to`: `HH:MM`, both or neither; `from` inclusive, `to` exclusive; `from > to` wraps midnight and then `weekdays` names the day the window starts on |
| `active_requests` | range | requests in flight in the gateway (queued and running) other than this one |
| `available_memory_bytes` | range | memory available to a new process right now, as used by load admission; when it cannot be read the condition does not hold |
| `loaded_model` | list of model ids | at least one of them is `ready` |

`json_output` is true for `json_object` and `json_schema` requests. `has_images` is true for requests with image parts.

### Evaluation

1. Only when routing is enabled (master switch) and at least one rule is enabled. Otherwise the
   request takes the normal path.
2. Rules are walked in order. For a rule whose `when` holds, its candidate list is built
   (`if_not_loaded`) and candidates are tried in order:
   - already `ready`: serve from it;
   - cannot be loaded now (`model_too_large`, `insufficient_memory`, load admission by available
     memory, load failure): skip to the next candidate (fallthrough reason `insufficient_memory`
     or `load_failed`);
   - would evict a protected model (anti-thrash, below): skip (reason `dwell`);
   - known not to serve the request (the probe or an earlier load reported a kind or structured-output
     capabilities the request cannot use): skip before loading (reasons `wrong_kind`, `unsupported_feature`);
   - otherwise load it the normal way (eviction rules unchanged) and wait for it.
   A model whose kind or capabilities were not known before the load is checked on its lease; when it
   cannot serve the request the lease is released and the next candidate is tried.
3. The first candidate that yields a lease serves the request and the rule is counted as matched.
   When a rule has no servable candidate, the next matching rule is tried.
4. When no rule served: the normal path (requested name or alias, `fallback_to_default`). The
   name `auto` is always accepted by the `/v1` routes: with no serving rule it resolves to the
   default model, whatever `fallback_to_default` says. `auto` is reserved: no model may use it
   as id or alias.
5. Errors that are not about this candidate (client cancelled, request deadline, queue full,
   gateway shutting down) end the request at once, they do not fall through.

Anti-thrash, `routing.min_dwell` (default 60s, `0` disables): a model is protected while it was
made ready less than `min_dwell` ago and has admitted at least one request since. A rule never
evicts a protected model: a candidate whose load would evict one is skipped (reason `dwell`). If
a loaded model is among the rule's candidates it is used (it is ready, so `load` and
`prefer_loaded` reach it as soon as the blocked ones are skipped); otherwise the rule falls
through to the next rule and finally to the normal path, which keeps the existing eviction rules.
Eviction victims are predicted with the same LRU choice the manager makes.

### Visibility

- Response headers on every successful `/v1` generation response: `X-Silica-Model` (the served
  model id) and `X-Silica-Rule` (rule id; absent when no rule served). The `model` field of the
  response is the model actually used when a rule chose it.
- Journal entries (`GET /admin/api/requests`) carry `requested_model`, `model`, `rule`.
- Metrics: `silica:routing_matches_total{rule}` and `silica:routing_fallthrough_total{reason}`,
  reasons `no_match` (routing active, no rule matched), `insufficient_memory`, `load_failed`,
  `dwell`, `wrong_kind`, `unsupported_feature`, `loaded_only` (no ready candidate), `exhausted` (rules matched but none served).

### Configuration and persistence

```yaml
routing:
  enabled: true              # master switch default
  min_dwell: 1m
  state_file: ""             # default: routing.json next to the admin socket (else in engine.cache_dir)
  rules: [ {name, enabled, when, use, if_not_loaded}, … ]   # read-only seeds, first in order
api_keys: [{key: "sk-…", label: ide}, "sk-plain"]            # label is optional; plain strings still work
```

- Labels: 1-64 printable characters, not necessarily unique; the key itself is never reported.
- Rules created through the API live in `routing.json` (mode 0600, directory 0700), written
  atomically (temp file in the same directory, fsync, rename). The file also stores the rule order
  (all ids, config rules included) and the master switch, which override the config values.
  Config rules are validated at start; an invalid one stops the gateway with the field path.
- A corrupt or invalid `routing.json` never prevents the start: it is renamed to
  `routing.json.corrupt-<UTC yyyymmddThhmmss>`, an error is logged, and the gateway starts with
  the config rules only (switch from the config). Ids in a stored order that no longer exist are
  dropped; rules missing from it are appended.
- The rule set is immutable and replaced atomically (copy-on-write); the request path reads it
  without locks and counters are atomic.

### Admin API

All under `/admin/api/routing`, same transport and auth as the rest of the admin API.

`GET /admin/api/routing` → `{"enabled":true,"min_dwell_ms":60000,"rules":[Rule]}` in priority order.

`POST /admin/api/routing/rules` body: `name`, `enabled`, `when`, `use`, `if_not_loaded` → 201 `Rule`
(appended last). `PUT /admin/api/routing/rules/{id}` same body, full replace → 200 `Rule`.
`DELETE /admin/api/routing/rules/{id}` → 204. Read-only echo fields (`priority`, `source`,
`matches`, `last_matched_at`) in a body are ignored; an `id` that differs from the path is an
error. Unknown rule: 404 `not_found`; changing or deleting a `config` rule: 409 `conflict`.
Invalid body: 400 `invalid_rule` with `fields[{path,message}]` (paths like `when.prompt_chars.max`,
`use[1]`, `when.text_matches`).

`PUT /admin/api/routing/order` body `{"order":["r-…","cfg-…"]}`: must list every existing id once
→ 200 `{"rules":[Rule]}`. `PUT /admin/api/routing/enabled` body `{"enabled":false}` → 200
`{"enabled":false}`.

`POST /admin/api/routing/test` is the dry run: nothing is loaded and no counter changes.
```json
{"route":"chat","client":"ide",
 "request":{"model":"auto","messages":[{"role":"user","content":"hi"}],"max_tokens":50},
 "overrides":{"time":"2026-12-11T23:30:00+01:00","active_requests":4,
              "available_memory_bytes":8589934592,"loaded_models":["qwen3-8b"]}}
```
`route` (default `chat`) says how `request` is read (a chat or a completions body, unknown fields
ignored, no support checks, so `has_images` and `json_output` can be tried). `client` is a label.
Every override is optional; `loaded_models` replaces the real ready set (then no eviction or
dwell prediction is made). Response:
```json
{"enabled":true,"matched_rule":"r-3f9c1a","model":"qwen3-1.7b","path":"rule",
 "facts":{"route":"chat","requested_model":"auto","prompt_chars":2,"prompt_tokens":1,"prompt_tokens_estimated":true,
          "max_tokens":50,"has_tools":false,"has_images":false,"json_output":false,"stream":false,
          "client":"ide","active_requests":4,"available_memory_bytes":8589934592,"loaded_models":["qwen3-8b"]},
 "rules":[{"id":"r-3f9c1a","name":"…","enabled":true,"matched":true,"failed_condition":null,"detail":null,
           "candidates":[{"model":"qwen3-1.7b","status":"selected","detail":null}]}]}
```
`path`: `rule`, `default` (name `auto` → default model), `requested` (normal path). `model` is
`null` when the normal path would fail (unknown model). For a rule that does not match,
`failed_condition` is the first failing condition in the order of the table above and `detail`
says why (`prompt_chars 5200 is outside <= 4000`); a disabled rule reports `failed_condition: "enabled"`;
with the master switch off every rule reports `"routing_enabled"`. Candidate `status`: `selected` (`detail`: `already loaded`, `would load` or `would load, evicting
a, b`), `skipped_unknown_model`, `skipped_insufficient_memory`, `skipped_dwell`,
`skipped_not_ready` (`loaded_only`), `not_reached` (an earlier candidate or rule already serves).
Candidates are listed in the order they would be tried (`prefer_loaded` and `loaded_only` reorder
`use`); with `loaded_only` the not-ready models of `use` follow as `skipped_not_ready`.

## Network access

The model API (`/v1/*`, `/tokenize`, `/detokenize`, `/version`, `/health`, `/ping`) can be reached
from other machines. Management never can: the admin API and `/metrics` exist only on the local
admin socket (see "Admin transport"); there is no remote admin, no web page and no CORS.

### State directory

Everything silica persists lives in one directory: the directory of `server.admin_socket`
(default `~/Library/Application Support/silica`), or `engine.cache_dir` when the socket is
disabled. It is created with mode 0700; files holding secrets have mode 0600.

```
<state dir>/admin.sock       admin socket
<state dir>/routing.json     routing rules created through the API
<state dir>/limits.json      memory and model limit overrides
<state dir>/tokens.json      managed tokens (hashes only)
<state dir>/downloads.json   model hub download jobs
<state dir>/hub-token.json   model hub token (0600)
<state dir>/tls/ca.crt       local CA certificate (public)
<state dir>/tls/ca.key       local CA key (0600)
<state dir>/tls/server.crt   server certificate issued by the local CA
<state dir>/tls/server.key   its key (0600)
<state dir>/tls/names.json   names and addresses given to `silica tls init`
```

`silica tls` and `silica token` take `--state-dir DIR` (default: the default directory above); pass
it when `server.admin_socket` was moved.

### Transport rules

| `server.host` | transport | what `serve` requires |
|---|---|---|
| `127.0.0.1`, `::1`, `localhost` | plain HTTP (HTTPS only when `server.tls.cert_file` is set) | nothing; tokens are optional |
| anything else (an interface address, a host name, `0.0.0.0`, `::`) | **HTTPS, always** | a certificate source and at least one usable token |

There is no plain-HTTP network mode and no flag to allow one (`--insecure-http` was removed). On a
network bind `silica serve` refuses to start, with a message that names the fix, when:

1. neither `server.tls.cert_file` + `key_file` nor an initialised local CA exists
   (message: run `silica tls init`, with the state directory it looked in);
2. only one of `cert_file` / `key_file` is set, or the pair cannot be loaded;
3. `server.tls.min_version` is not `"1.2"` or `"1.3"`;
4. no usable token exists: no non-expired, non-revoked managed token and no config token (message:
   run `silica token create --label NAME`);
5. a config token (`api_keys`) is shorter than 32 characters.

TLS settings: minimum version TLS 1.3 (TLS 1.2 only with `server.tls.min_version: "1.2"`), the Go
standard library's default cipher suites and curves, HTTP/1.1. Every response
carries `Strict-Transport-Security: max-age=31536000`. When the bind is loopback and no certificate
is configured nothing changes: plain HTTP, no HSTS. After `net.Listen` on a loopback host the
gateway verifies that the bound address really is loopback and fails otherwise.

### Certificates, way (a): operator-supplied

`server.tls.cert_file` / `key_file` (`--tls-cert`, `--tls-key`), PEM, the certificate file may
contain the chain. The pair is re-read when either file's modification time changes (checked at
most every 5 seconds, on the next TLS handshake); the new certificate is swapped in atomically and
a pair that fails to load is logged and ignored while the old one keeps serving. No restart is
needed after the operator renews the certificate. This way wins when it is configured.

### Certificates, way (b): the built-in local CA

For a home or office network without a public name. Nothing is created by `silica serve` except the
renewal of the server certificate (below).

- `silica tls init [--state-dir DIR] [--name NAME ...] [--ip IP ...]` creates `<state dir>/tls/`:
  an ECDSA P-256 CA valid 10 years (CA:TRUE, path length 0, key usage certSign/crlSign) and a server
  certificate signed by it. The server certificate is ECDSA P-256, valid 397 days (the longest an
  Apple client accepts), extended key usage serverAuth, with these subject alternative names: the
  given `--name` / `--ip` values, the machine's host name, its `.local` name, `localhost`,
  `127.0.0.1`, `::1` and the IP addresses of the current network interfaces. The given names and
  addresses are remembered in `names.json`. It prints, one item per line,
  `ca_certificate: <path>` and `ca_sha256: <fingerprint>` (upper-case hex pairs separated by
  colons), then `server_certificate`, `server_sha256`, `server_valid_until` (RFC 3339),
  `server_names` and `server_ips` (comma-separated). Running it again keeps the CA and re-issues the server certificate
  with the union of the remembered and new names.
- `silica tls ca [--state-dir DIR]` prints the CA certificate as PEM. This is the only thing a
  client machine has to trust; the private keys never leave the server.
- `silica tls status [--state-dir DIR]` prints the same `ca_*` and `server_*` lines (CA validity as
  `ca_valid_until`) and `warning:` lines for anything expiring within 30 days. It exits 1 with a
  message when there is no CA.
- Renewal: at every start and, while running, on the periodic certificate check (every 5 seconds at
  most, on a handshake) the server certificate is re-issued from the CA when it expires within 30
  days or when its SAN set no longer covers `server.host` or `server.allowed_hosts`. The log says
  `server certificate renewed` with the new expiry. A missing server certificate next to an
  existing CA is issued the same way. A missing or unreadable CA is never recreated implicitly.

Trusting the CA on a client: import `ca.crt` as a trusted root (macOS: Keychain Access, then
"Always Trust" for SSL; or `security add-trusted-cert -d -r trustRoot -k ~/Library/Keychains/login.keychain-db ca.crt`).
A client that pins instead can compare the `ca_sha256` fingerprint. Without the CA a client fails
the handshake, which is the intended behaviour.

### Host header, allow-list, limits

- The `Host` header must name this server: `127.0.0.1`, `localhost`, `[::1]`, every DNS name and
  IP address in the current server certificate, and `server.allowed_hosts`. Anything else gets
  `403`. (On a plain loopback bind only the loopback names and `server.allowed_hosts` are accepted.)
- `server.allowed_hosts` and `--allowed-hosts` take plain DNS names or IP addresses, without scheme,
  port, path, wildcard or spaces; the name is lower-cased and a trailing dot is dropped. A bad value
  refuses the start and the message names it. The flag adds to the file's list, it does not replace
  it. The header is matched without its port, case-insensitively and without a trailing dot. Square
  brackets are valid only around an IP address (`[::1]`); `[localhost]` names nothing and gets `403`,
  as do `127.0.0.2`, `0.0.0.0` and `::ffff:127.0.0.1`. When the request line carries an absolute URI,
  its host is the name, as for the Go HTTP server, and the perimeter and the token check use that one.
- A request whose `Host` is not `127.0.0.1`, `localhost` or `[::1]` needs a valid token even when no
  token exists. The gateway is open without a token only for the loopback names, so a container that
  reaches the loopback listener as `host.docker.internal` is answered `401` until a token is created
  with `silica token create --label NAME`. A missing token on such a request is not counted as a
  failed attempt (the container shares the peer address with the local user); a token that is sent
  and is wrong is, and it is counted for that address and that `Host` name only (see "Brute-force
  protection"). `GET /health` and `/ping` need no token under any name.
- `server.allow_cidrs` / `--allow-cidr`: a global allow-list of client networks; others get `403`
  before any other processing. Loopback is always allowed. Tokens can add their own list.
- The client address is the TCP peer. `X-Forwarded-For` and `Forwarded` are never read.
- Connection, header, body and deadline limits are the ones in "HTTP hardening" (Security).

### `GET /admin/api/network` (admin socket)

```json
{"listen":{"host":"192.168.1.20","port":8000,"loopback":false,"allowed_hosts":["host.docker.internal"]},
 "tls":{"mode":"local_ca","min_version":"1.3","hsts":true,
        "ca":{"fingerprint_sha256":"AB:CD:…","not_after":"2036-…","path":"/…/tls/ca.crt"},
        "certificate":{"fingerprint_sha256":"…","not_before":"…","not_after":"…",
                       "dns_names":["mac-studio.local","localhost"],"ip_addresses":["192.168.1.20","127.0.0.1"]}},
 "tokens":{"required":true,"hosts_required":true,"usable":3},
 "base_urls":["https://mac-studio.local:8000","https://192.168.1.20:8000"]}
```

`tls.mode` is `none` (loopback, plain HTTP), `operator` (way a) or `local_ca` (way b); `ca` is
present only for `local_ca`, `certificate` only when TLS is on. `base_urls` has one entry per DNS
name (`localhost` included) and non-loopback IP of the certificate (`http://127.0.0.1:PORT` when plain). `tokens.usable`
counts tokens that can authenticate now (config tokens included). `tokens.required` says that every
request needs a token (a network bind, or a token exists); `tokens.hosts_required` says that a request
under a name other than the loopback ones needs one, which is also true when no token exists yet but
`server.allowed_hosts` or a certificate names hosts. `listen.allowed_hosts` is the
normalised `server.allowed_hosts` in force (flags included), `[]` when empty.

## Tokens

A token is the credential of one client of the model API. Two kinds exist and both are checked the
same way on `/v1/*`, `/tokenize`, `/detokenize` and `/version`:

- **config tokens**: `server.api_keys` / `--api-key`, optionally labelled. Read-only, never expire,
  no scopes. Meant for loopback and simple setups. Their id is `cfg-` + the first 8 hex characters
  of the SHA-256 of the key. On a network bind each must be at least 32 characters.
- **managed tokens**: created and revoked at run time, stored hashed, with scopes and an expiry.

`GET /health` and `/ping` need no token and return `{"status":"ok"}` only. Without a valid token
no version and no model list is ever returned. With no token configured at all (loopback only) the
routes are open to requests whose `Host` is a loopback name; any other `Host` name needs a token.

### Format

`sk-silica-` + 43 base62 characters (the 32 random bytes of the secret, big-endian, zero-padded
with `0`; alphabet `0-9A-Za-z`) + 6 base62 characters (CRC-32 IEEE of everything before them,
zero-padded). Total length 59. A string that starts with `sk-silica-` but has the wrong length,
alphabet or CRC is rejected as `invalid_api_key` (reason `malformed`) without any lookup, so a typo
never reaches the token tables. Any other string can only match a config token. The secret is shown exactly once, when it is created or
rotated, and cannot be recovered.

### Storage

`<state dir>/tokens.json`, written atomically (temp file, rename) with mode 0600:

```json
{"version":1,"tokens":[{"id":"tk_3f9a1c07d2","label":"laptop","secret_sha256":"<hex>",
  "models":["qwen3-30b"],"rate_per_min":60,"max_parallel":2,"cidrs":["192.168.1.0/24"],
  "created_at":"…","expires_at":"…","last_used_at":"…","revoked":false,
  "previous_sha256":"<hex>","previous_until":"…"}]}
```

Only hashes are stored. Lookup is by SHA-256 of the presented secret with a constant-time
comparison. `last_used_at` is written to disk at most once a minute per process (and at shutdown).
A file that cannot be parsed or fails validation is moved aside to `tokens.json.corrupt-<UTC time>`,
an error is logged and the gateway continues with no managed tokens (the same policy as
`routing.json`); on a network bind that normally means it then refuses to start for lack of tokens.

### Enforcement

For every request, in this order (the first failing check answers):

| check | status | `error.code` | reason label |
|---|---|---|---|
| client locked out for bad tokens | 429 + `Retry-After` | `too_many_failed_attempts` | `locked_out` |
| malformed token / unknown secret / no token | 401 | `invalid_api_key` | `malformed`, `unknown`, `missing` |
| expired | 401 | `token_expired` | `expired` |
| revoked | 401 | `token_revoked` | `revoked` |
| client address outside the token's `cidrs` | 403 | `ip_not_allowed` | `cidr` |
| more than `rate_per_min` requests (token bucket: capacity N, refill N/60 per second; a request refused by `max_parallel` gets its token back) | 429 + `Retry-After` (seconds until the next request fits) | `rate_limit_exceeded` | `rate_limit` |
| already `max_parallel` requests in flight (held until the response, streaming included, ends) | 429 + `Retry-After: 1` | `too_many_parallel_requests` | `max_parallel` |
| the model named in the request is not in `models`, or no allowed model can serve it | 403 | `model_not_allowed` | `model_not_allowed` |

The error body is the OpenAI shape `{"error":{"message","type","code"}}`. Unknown, malformed and
missing tokens count towards the lockout (per client address and `Host` name, see Security); valid-secret
rejections (expired, revoked, cidr, limits, model) do not. `models` lists model ids or aliases;
empty or absent means all. The check happens **before any model is loaded**, on every route that
names a model or can start a load (`/v1/chat/completions`, `/v1/completions`, `/tokenize`,
`/detokenize`, and every later route that takes a model): the name is resolved to the canonical id
and a model named explicitly outside `models` is answered `403 model_not_allowed` without loading or
evicting anything. A request that does not name a model, or names `auto` (or, with
`swap.fallback_to_default`, an unknown name), is served by the best model the token may use, never by
one it may not: routing rules skip candidates outside `models` and go on to the next candidate or
rule; with no rule left the configured default is used if allowed, otherwise the first allowed model
that can serve the request (right kind, usable; a ready one before an unloaded one). Only when no
allowed model can serve it is the answer `403 model_not_allowed`; nothing outside the scope is ever
loaded. A final check against the model that was actually leased stays as a safety net. `GET /v1/models` lists only the
models the token may use. `rate_per_min` / `max_parallel` of 0 or absent mean unlimited. A live transcription socket holds the parallel slot only
during its handshake and is counted separately, up to `max_parallel` sockets (see "Live transcription").

### Visibility

The access log and the request journal record the token id and label, never the secret. The
journal view gets `token_id` and `client` (the label) next to the existing fields; both are `null`
when no token was needed. The routing
`client` condition matches the token label, for config and managed tokens alike. Metrics
(socket only): `silica:token_requests_total{token}` (token id; accepted requests) and
`silica:token_rejections_total{reason}` (the reason labels above).

### `silica token`

```
silica token create --label L [--models a,b] [--expires 90d] [--rate N/min] [--max-parallel N] [--cidr C ...]
silica token list
silica token revoke ID
silica token rotate ID [--overlap 10m]
```

Common flags: `--socket PATH` (default admin socket) and `--state-dir DIR`. The command talks to
the admin API on the socket; when no gateway answers on the socket it edits `tokens.json` directly
(the way to create the first token before the first network start). `--expires` takes a Go
duration or days (`90d`; default: never), `--rate` accepts `N/min` or `N`, `--overlap` defaults to
0 (the old secret stops working at once) and is at most 24h. `create` and `rotate` print the token
alone on the first line of stdout (`sk-silica-…`), then `id: …`; everything else goes to stderr, so
`TOKEN=$(silica token create --label x | head -1)` works. `list` prints a table. Exit 1 on errors.

### Admin API (socket)

- `GET /admin/api/tokens` -> `{"tokens":[Token…],"config_tokens":[{"id":"cfg-1a2b3c4d","label":"ide","source":"config"}]}`.
  `Token` is `{id,label,models,rate_per_min,max_parallel,cidrs,created_at,expires_at,last_used_at,revoked,
  state,previous_valid_until}`; `state` is `active`, `expired` or `revoked`; absent times are `null`;
  the secret and its hash are never returned.
- `POST /admin/api/tokens` body `{"label":"laptop","models":["qwen3-30b"],"expires_in":"90d",
  "rate_per_min":60,"max_parallel":2,"cidrs":["192.168.1.0/24"]}` (only `label` is required) ->
  `201 {"token":"sk-silica-…","info":Token}`. Strict decoding as for the routing API; `400`
  `invalid_token_spec` with `fields` (`[{path,message}]`) on bad input: empty or over-long label
  (64), unknown model id/alias, bad duration, negative limits, bad CIDR, more than 1000 tokens.
- `DELETE /admin/api/tokens/{id}` -> `200 Token` with `revoked: true` (idempotent). `404`
  `token_not_found`; `409` `token_read_only` for a config token.
- `POST /admin/api/tokens/{id}/rotate` body `{"overlap":"10m"}` (optional) -> `200 {"token":"sk-silica-…","info":Token}`.
  The new secret replaces the old one; the old one keeps working until `previous_valid_until`
  (never past the token's own expiry). A revoked token cannot be rotated (`409` `token_revoked`).
- `GET /admin/api/network`: see "Network access".

## Security

### Threat model

silica runs models that cost real memory and can be told to write anything. It is built for one
owner and the people and machines that owner trusts, and the model is deliberately small:

- **Management** (load and unload models, routing rules, tokens, the request journal, `/metrics`)
  is reachable only through the local admin socket: a file with mode 0600 in a 0700 directory, and
  the gateway also checks the uid of every connecting process and drops any that is not its own.
  There is no password to steal and nothing to expose to a network.
- **The model API** is plain HTTP on loopback by default, so only processes on this machine reach
  it. On any other address it is HTTPS only (TLS 1.3, HSTS) and every request needs a token.
  Passive eavesdropping and tampering on the network are covered by TLS; stolen or leaked tokens
  are covered by expiry, revocation, rotation, per-token scopes and limits; guessing is covered by
  the token entropy (256 bits), the checksum and the lockout.
- **Browsers.** The `Host` check stops DNS rebinding, and no CORS headers are ever sent (a
  preflight `OPTIONS` gets `405`), so web pages cannot call the gateway.
- **Not protected against** someone who already has a shell as the same user (they can use the
  admin socket, the CA key and `tokens.json`); against a token holder using everything the token
  allows (there is no per-token quota beyond rate and parallelism). The request journal keeps
  metadata only, never prompt text. The one place where user content is kept on disk is the
  response cache, which is off by default; once enabled it stores answers in a 0700 directory that
  anyone with a shell as the same user can read (see "Response cache", Privacy).

### What is deliberately not provided, and why

No plain-HTTP network mode, no remote admin, no web UI, no CORS, no `metrics_key`, no
reverse-proxy support (`X-Forwarded-For` is never read). Settings and flags that used to exist
(`server.admin_remote`, `admin_key`, `admin_allow_cidrs`, `metrics_key`, `cors_origins`,
`trusted_proxies`, `insecure_http`, `tls.self_signed`; `--tls-self-signed`, `--admin-remote`,
`--admin-key`, `--insecure-http`) are rejected at start with a `removed: ...` message that names the
replacement. To manage another Mac, forward its admin socket over SSH; ssh can forward Unix sockets:

```
ssh -N -L 8000:127.0.0.1:8000 user@mac-studio.local        # the API port, for a loopback-bound server
ssh -N -L /tmp/silica-remote.sock:"Library/Application Support/silica/admin.sock" user@mac-studio.local
silica admin --socket /tmp/silica-remote.sock overview
```

The remote socket path is relative to the remote home directory or absolute. On the remote Mac the
connection is made by `sshd` as the SSH user, so the peer-uid check passes only when that user runs
the gateway. Use a short local socket path (103 bytes at most on macOS) and delete it afterwards.

### What every route needs

| route | where | credential | notes |
|---|---|---|---|
| `GET /health`, `/ping` | TCP | none | status only |
| `GET /version`, `/v1/*`, `/tokenize`, `/detokenize` | TCP | token | open only when no token exists, the bind is loopback and the `Host` is a loopback name |
| `/admin/api/*`, `GET /metrics` | admin socket | peer uid = gateway uid | not mounted on TCP |

### Brute-force protection

Unknown, malformed and missing tokens are counted per client address (IPv6 per /64) and `Host` name.
A client that repeats a wrong token under `host.docker.internal` is locked out under that name only;
the local CLI and apps on `localhost` from the same address are not. This separates names. It does
not protect against a client that deliberately sends another client's `Host` name. The names are
bounded because the perimeter refuses every `Host` that is not loopback or allowed before any token
check. After
`server.auth.max_failures` (10) within `window` (1m) the client gets `429` with `Retry-After` on
every token-protected route for `lockout` (1m); each further lockout doubles up to `max_lockout`
(1h); a valid token does not clear the failures (they age out with the window, so interleaving valid
requests cannot defeat the lockout); unused records expire. At most 10000 clients are tracked; when the table is full, expired records go first, then the least recently active unlocked one, and when every client is locked out, the lockout that ends first.
Failures are logged as warnings with the remote address and route, never the presented token, and
counted in `silica:auth_failures_total{route}` and `silica:auth_lockouts_total`.

### HTTP hardening

- Headers on every TCP response: `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`, and
  `Strict-Transport-Security` when TLS is on. No CORS, CSP or framing headers are ever sent.
- Limits: request header read 10 s, idle connections 2 min, headers 64 KiB, bodies per route
  (`server.body_limits`: chat, `/tokenize` 64 MiB, embeddings and rerank 16 MiB, transcriptions 128 MiB,
  speech 16 MiB, voices 32 MiB, images 1 MiB, separations 128 MiB) or 64 KiB (admin API), a client has `server.body_timeout` (60 s) to deliver a body, or `server.upload_timeout` (10 min) when
  the declared `Content-Length` exceeds 1 MiB (audio, images; a chunked body always gets the short one),
  and a body that misses the deadline ends the request (400 or a closed connection) and frees the
  parallel slot (the deadline
  is lifted once the body is complete so streaming answers are never cut), at most
  `server.max_connections` (1024) open connections.
- Every single response write and flush has a deadline of `server.write_timeout` (30 s, 0 disables;
  re-armed per write, so a stream that keeps up is never cut). A client that stops reading is
  dropped when a write misses it: the engine request is cancelled, the lease and the token's
  parallel slot are released.
- Access logs contain the path without the query string, never tokens.

### Local files

Engine sockets live in a per-engine directory created with mode 0700 under the system temp
directory. The cache directory (`engine.cache_dir`) is created 0700, and tightened with a warning
if it was open to other users. The state directory is 0700; `tokens.json`, `tls/*.key` and
`tls/ca.key` are 0600.

## Code structure and rules

```
gateway/
  cmd/silica/main.go            flag parsing, wiring, signal handling only
  internal/config               YAML + flags → validated Config (typed, no map[string]any)
  internal/wire                 frame codec + typed op/event structs (mirror of wire-protocol.md)
  internal/engine               process supervisor + Client (demultiplexes events per sequence id)
  internal/models               registry, discovery, lifecycle state machine, memory accounting
  internal/openai               typed request/response DTOs, validation, SSE writer
  internal/api                  HTTP handlers (thin), router, middleware
  internal/live                 live transcription sockets: session, silence gate, session registry
  internal/admin                admin API handlers + SSE hub + request journal
  internal/metrics              Prometheus collectors
  internal/routing              routing rules: types, validation, matching, store, selection
  internal/limits               runtime limit overrides: store (limits.json), validation, service
  internal/tokens               token format, store, per-token enforcement
  internal/hub                  model hub: Hugging Face client, catalog, featured list, download manager, token store
  internal/security             TLS and local CA, allow-list, Host check, lockout, admin socket listener, peer credentials
```

- Go 1.25+ language level, standard `net/http` router (`http.ServeMux` patterns), `log/slog`
  JSON handler, `prometheus/client_golang`, `gopkg.in/yaml.v3`. No web framework.
- Handlers ≤ 15 lines: decode → call service → encode. Logging, metrics, auth, panic recovery,
  request id and body size limit are middleware.
- Constructor injection everywhere; no package-level mutable state; no `init()` side effects.
- Domain errors are typed (`models.ErrInsufficientMemory`, …), wrapped with context, mapped to
  HTTP in one place.
- Every goroutine has an owner and a shutdown path; `go test -race` must pass.
- The engine client must never block the reader goroutine on a slow HTTP client: per-sequence
  bounded buffers; a stalled consumer leads to cancellation of that sequence, not of the reader.
- Tests use a **fake engine** written in Go that speaks the wire protocol over a real Unix
  socket (scripted deltas, delays, crashes). No test needs Python or a model.
