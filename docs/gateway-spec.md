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
| `--allow-cidr CIDR` (repeatable) | – | accept only these client networks (loopback is always allowed) |
| `--admin-socket PATH` | `~/Library/Application Support/silica/admin.sock` | Unix socket of the admin API; empty disables it |
| `--hub-url URL` | `https://huggingface.co` (env `SILICA_HUB_URL`) | model hub base URL; HTTPS unless loopback, see "Model hub" |
| `--served-model-name NAME` (repeatable) | dir name | ids/aliases of positional `MODEL_PATH` |
| `--models-dir DIR` (repeatable) | – | every sub-directory with `config.json` or `*.safetensors` becomes a model, id = directory name |
| `--gpu-memory-utilization F` | `0.70` | fraction of physical RAM all engines together may use |
| `--memory-limit SIZE` | – | absolute alternative, e.g. `40GiB` |
| `--swap-limit SIZE` | `1GiB` | max growth of system swap usage while requests are running, measured from the last idle sample (see "Swap limit"); `0` disables the check |
| `--require-available-memory` | `true` | refuse to load a model larger than the memory available right now (`=false` switches it off) |
| `--max-model-len N` | model default | |
| `--max-num-seqs N` | `32` | |
| `--kv-budget SIZE` | `min(8GiB, 25% of limit)` | KV memory per engine; when unset, derived per model (see "Default KV budget") |
| `--compute-dtype MODE` | engine default (`auto`) | text models: activation dtype `native`, `float16` or `auto`; not passed to the engine while unset |
| `--vision-dtype MODE` | engine default (`auto`) | vision models: `auto`, `float16` or `native` (config: `modalities.engine.vision_dtype`) |
| `--moe-active-experts N` | trained number | experimental, mixture-of-experts text models: experts per token; `0` = unset |
| `--moe-rescale MODE` | engine default (`none`) | experimental, MoE text models: `none` or `token-alpha` |
| `--draft MODE` | engine default (`lookup`) | text models: prompt-lookup drafting `off` or `lookup`; not passed while unset |
| `--draft-seeded[=false]` | engine default (`false`) | text models: also draft requests with a seed and temperature above 0; not passed unless the flag is given |
| `--max-queue N` | `512` | requests waiting in the gateway (all models) before 503 |
| `--request-timeout D` | `10m` | whole-request deadline |
| `--idle-ttl D` | `0` (never) | unload a model idle this long |
| `--cache-dir DIR` | `~/.cache/silica` | prefix cache root, one sub-directory per model |
| `--cache-disk SIZE` | `48GiB` | per-model disk tier limit; `0` disables the disk tier |
| `--engine-python PATH` | env `SILICA_ENGINE_PYTHON` | interpreter that has `silica_engine` installed |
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
  # allowed_hosts: []         # extra Host names accepted on a network bind
  # auth: {max_failures: 10, window: 1m, lockout: 1m, max_lockout: 1h}
  # max_connections: 1024
memory:
  utilization: 0.70          # or: limit: 40GiB
  swap_limit: 1GiB           # 0 disables; this is NOT the model-swapping `swap:` section below
  require_available: true    # load admission by really available memory
engine:
  python: /path/to/engine/.venv/bin/python
  cache_dir: ~/.cache/silica
  cache_disk: 48GiB
  load_timeout: 5m
  standby: 1            # engines kept started per interpreter and tier (imports done), 0 = every load starts cold
  standby_tiers: 3      # at most this many kernel-limit classes per interpreter
  standby_idle: 10m     # a tier nobody loaded a model from for this long loses its standbys
  probe_timeout: 20s         # one `--probe` of a model folder
  probe_concurrency: 4
  defaults: {max_num_seqs: 32, kv_budget: 8GiB, max_lanes: 2}
  # Optional engine defaults, not passed while unset: compute_dtype (native|float16|auto), moe_active_experts (N),
  # moe_rescale (none|token-alpha), draft (off|lookup), draft_seeded (bool); a model's own keys of the same names win. See "Dtype and MoE options".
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
default_model: qwen3-1.7b
hub:                         # optional; see "Model hub" for every key
  url: https://huggingface.co
  max_downloads: 2
  min_free: 1GiB
routing:                     # optional; see "Routing rules"
  enabled: true
  min_dwell: 1m
  # state_file: ~/Library/Application Support/silica/routing.json
  rules:
    - name: short chat to the small model
      when: {requested_model: [auto], prompt_chars: {max: 4000}, has_tools: false}
      use: [qwen3-1.7b]
swap:
  min_resident: 30s          # a model that still has traffic is not drained before this
  fallback_to_default: false # unknown model name → default model instead of 404
```

### Dtype and MoE options

Six engine load options can be set per model and as a default. A model's own value wins over the default;
a value that is not set is not passed, so the engine keeps its own default and behaviour is unchanged.

| Option | Values | Default scope | Engine flag |
|---|---|---|---|
| `compute_dtype` | `native`, `float16`, `auto` | `engine.defaults.compute_dtype`, `--compute-dtype` | `--compute-dtype` (text models) |
| `vision_dtype` | `auto`, `float16`, `native` | `modalities.engine.vision_dtype`, `--vision-dtype` | `--vision-dtype` (vision models) |
| `moe_active_experts` | integer >= 1 (`0` = unset); the engine checks it against the model's expert count | `engine.defaults.moe_active_experts`, `--moe-active-experts` | `--moe-active-experts` (experimental) |
| `moe_rescale` | `none`, `token-alpha` | `engine.defaults.moe_rescale`, `--moe-rescale` | `--moe-rescale` (experimental, needs the engine fast path) |
| `draft` | `off`, `lookup` | `engine.defaults.draft`, `--draft` | `--draft` (text models) |
| `draft_seeded` | `true`, `false` | `engine.defaults.draft_seeded`, `--draft-seeded` | `--draft-seeded` / `--no-draft-seeded` |

They travel as command-line flags, or as the same keys of the `load` frame when a standby engine takes the
model. Which ones a model's engine gets depends on its kind: a chat model gets `compute_dtype`, the MoE and the
draft options, a vision model only `vision_dtype`, other kinds none; a model of unknown kind (not yet probed or
loaded) gets whatever is set. Config validation (exit 2, naming the field) rejects an unknown mode, a negative
`moe_active_experts`, and MoE or draft options on a model whose configured `kind` is not `auto` or `chat`.
`GET /admin/api/models` shows the effective values per model as `engine_options`
(`compute_dtype`, `vision_dtype`, `moe_active_experts` (null = trained number), `moe_rescale`, `draft`, `draft_seeded`, and `set`, the
flags actually passed).

Sizes accept `KiB/MiB/GiB` and `KB/MB/GB`. Durations use Go syntax. Invalid config = exit 2 with
a message naming the field.

## Model lifecycle and automatic switching

States: `unloaded → loading → ready → draining → stopping → unloaded`, plus `failed`
(load error or crash; the error text is kept; the next request retries the load).

Footprint of a model = `sum(*.safetensors in path) × 1.05 + kv_budget + 512MiB scratch + 1GiB
process overhead`. The engine is started with `--hard-limit-bytes = footprint` (the kernel kills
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
MiB); otherwise the model starts cold with its exact limit. A standby that still declines the load (`refused` frame:
its own check of the ceiling) goes back to the pool and the model starts cold; the reason is logged. The gateway clusters the hard limits of the known models of an interpreter into at most
`engine.standby_tiers` (default 3) tiers: as few clusters as possible, each ceiling the largest limit of its cluster
rounded up to 256 MiB (in whole MiB, as the kernel takes it), every member within the bound; when more tiers are
needed the ones serving the most models are kept and the other models start cold. Tiers are recomputed at start
and before every load.

**Which tiers are warm.** At start the tiers of the default model of every kind (chat, vision, embedding, rerank, asr, tts, image) are warmed,
except the largest tier of an interpreter, which is never pre-warmed. Every load keeps its own tier filled; a tier no model was loaded from for
`engine.standby_idle` (default 10 min) loses its standbys and is not refilled. The first load of a tier that is
not warm is cold. Each live standby holds about 512 MiB, counted in `memory.reserved_bytes`.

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
The baseline is the swap used when the gateway starts; `growth = max(0, used − baseline)`.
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
stopped; once it has, the baseline is set to the current swap used (swap already written does not
come back at once, without this the gateway would evict every engine and then refuse forever).
The victim returns to `unloaded` and is loaded again on the next request. If the swap usage cannot
be read, the limit is not enforced (one warning is logged). The engines' own `swapped_bytes` are
not summed any more. The overview field `memory.engine_swapped_bytes` carries the system swap
growth; `silica:swap_growth_bytes` is the same value as a gauge.

### Load admission by available memory

With `memory.require_available: true` (default), before memory is reserved for a load the gateway
reads the memory the Mac can give right now: `(vm.page_free_count + vm.page_purgeable_count + vm.page_pageable_external_count) × hw.pagesize`. If the model's footprint
is larger, the normal eviction rules apply as if memory were short (unloading idle unpinned models
of this gateway frees real memory). If that cannot help, the load fails with
`insufficient_memory` (HTTP 503): `… needs N bytes, the Mac has M bytes available right now`. The
check happens once, at load time, not continuously. If the counters cannot be read, the check is
skipped.

### Kernel kills

When an engine process dies from SIGKILL that the gateway did not send, the model becomes `failed`
and its error text says the kernel killed it at its memory limit and includes the hard limit in
bytes, e.g. `engine exited: engine killed by the kernel at its memory limit (hard limit
8068792320 bytes): signal: killed`. The same text is used when this happens during load.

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
   "kv_budget_bytes":6442450944,"kv_budget_source":"config","kv_budget_basis":"","kv_limited_by_cap":false,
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
  `text_config` is read too); when neither gives anything the old constant `min(8 GiB, 25% of the limit)`
  stays. `kv_budget_basis` names which one produced the number: `ready`, `config_estimate` or `constant`;
  it is `""` when the budget is configured or overridden. An explicit per-model budget or cap always wins.
  Changing the global memory limit moves the derived budget of models whose source is `default`.

#### Default KV budget

The gateway passes the KV budget to the engine on every launch. When none is configured (not per model, not
`engine.defaults.kv_budget`, no override) it is the engine's own formula, evaluated by the gateway:

```
ctx    = min(max_model_len, 8192)                  (8192 when unknown)
budget = clamp(seqs x (ctx x kv_bytes_per_token + state_bytes_per_seq), 256 MiB, min(8 GiB, 25% of the memory limit))
```

`seqs` is `max_num_seqs` (the gateway's default is 32). With nothing known about the model's per-token cost the
budget is the constant `min(8 GiB, 25% of the limit)`. A model with a large per-token cost or a long context
therefore gets the 8 GiB cap; one with a short context or a small cost gets less. The same function sizes the
running engine, `GET /admin/api/limits`, `GET /admin/api/models` and the hub `fit` (a repository's `config.json`
is read from the hub for chat and vision models), so the numbers cannot diverge. The hub estimate of a hybrid or
sliding-window model uses the dense formula over its `config.json`, which over-counts; the local figure is exact
after the first load. A repository without a readable `config.json` keeps the constant.

**Footprint breakdown.** `footprint_bytes = weights_bytes + kv_budget_bytes + overhead_bytes`, where
`overhead_bytes` is the 5% loading overhead on the weights plus 512 MiB scratch plus 1 GiB process overhead.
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
| `POST /v1/embeddings`, `POST /v1/rerank`, `POST /v1/audio/transcriptions`, `POST /v1/audio/translations`, `POST /v1/audio/speech`, `/v1/audio/voices`, `POST /v1/images/generations` | other modalities, see [Modalities](#modalities) |
| `POST /tokenize`, `POST /detokenize` | vLLM shapes: `{model, prompt}` or `{model, messages}` → `{count, max_model_len, tokens}`; `{model, tokens}` → `{prompt}` |
| `GET /metrics` | Prometheus text; on the admin socket only (not mounted on TCP, 404) |

Request fields honoured: `model`, `messages`, `prompt`, `stream`, `stream_options.include_usage`,
`max_tokens`, `max_completion_tokens`, `temperature`, `top_p`, `n` (1..16), `stop` (string or
array, ≤ 8), `seed`, `logprobs`, `top_logprobs` (chat: bool + 0..20; completions: int),
`presence_penalty`, `frequency_penalty`, `logit_bias`, `tools`, `tool_choice` (`auto`, `none`, `required`, a named function), `response_format`, `grammar`,
`user`, `echo`; vLLM extras `top_k`, `min_p`, `repetition_penalty`, `chat_template_kwargs`,
`add_generation_prompt`, `continue_final_message`, `priority`.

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

Besides chat the gateway serves embeddings, reranking, image input, speech-to-text and text-to-speech.
The engine contract is `wire-protocol.md` ("Modalities"). Every route below goes through the same
token check, scopes, rate and parallel limits, lockout, body limit and write deadline as chat; a
scope is checked against the model before anything is loaded or written.

### Model kinds

Kinds: `chat`, `vision`, `embedding`, `rerank`, `asr`, `tts`, `image`. The kind comes from the engine's `ready`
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
  of each other kind (`embedding`, `rerank`, `asr`, `tts`, `image`) is `default_models.<kind>` in the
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
KV budget, for embedding, rerank, asr and tts it is `scratch_bytes` from the probe (1 GiB when the probe
gives none). `GET /admin/api/limits` marks it with `kind` and `kv_budget_is_scratch: true`.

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
memory_limit_bytes, pinned_bytes}`.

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
models: [{id: bge, path: ..., kind: embedding}]   # kind: auto | chat | vision | embedding | rerank | asr | tts | image
server:
  body_timeout: 1m      # whole request body, ordinary requests
  upload_timeout: 10m   # Content-Length above 1 MiB
  body_limits: {default: 64MiB, chat: 64MiB, embeddings: 16MiB, rerank: 16MiB, transcriptions: 128MiB, speech: 16MiB, voices: 32MiB, images: 1MiB}
modalities:
  media_max_bytes: 512MiB
  max_items: 2048       # inputs of one embeddings request / documents of one rerank request
  voices: {max_per_token: 20, max_bytes_per_token: 64MiB, max_sample_bytes: 20MiB, max_sample_seconds: 120}
  remote_images: {enabled: false, max_bytes: 20MiB, timeout: 10s, max_redirects: 3}
  engine: {max_batch: 0, max_input_tokens: 0, max_images: 0, max_image_pixels: 0, max_image_bytes: 0,
           vision_max_pixels: 0, max_audio_seconds: 0, max_audio_bytes: 0, max_video_bytes: 0, max_tts_chars: 0}  # 0 = engine default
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
`silica:http_requests_total{route,code}`, `silica:http_request_duration_seconds{route}`,
`silica:queue_rejected_total`, `silica:queue_wakeups_total` (waiting requests woken; see "Queue wake-ups"),
`silica:routing_matches_total{rule}`,
`silica:routing_fallthrough_total{reason}` (see "Routing rules"),
`silica:token_requests_total{token}` and `silica:token_rejections_total{reason}` (see "Tokens"),
`silica:hub_*` (see "Model hub").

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
 "engine_options":{"compute_dtype":"auto","vision_dtype":"auto","moe_active_experts":null,"moe_rescale":"none","draft":"lookup","draft_seeded":false,"set":[]},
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
`route` is `chat`, `completion`, `embeddings`, `rerank`, `transcription`, `translation`, `speech`, `voices`,
`images`, `tokenize` or `detokenize`; the last two have `items` 1 and `prompt_tokens` set to the number of
tokens counted (tokenize) or given (detokenize). `state`: `queued`, `running`, `done`, `error`, `cancelled`. The gateway keeps the last 500
finished requests in memory (metadata only, never prompt or completion text).

`GET /admin/api/events` → `text/event-stream`. Every second: `event: snapshot` with
`data: {"overview":…,"models":[…]}`. On model state change: `event: model` with the `Model`. While model
downloads run: `event: downloads` (see "Model hub").

Limits: `GET /admin/api/limits`, `PUT|DELETE /admin/api/limits/global` and
`PUT|DELETE /admin/api/limits/models/{id}` (see "Limits").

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
  min_free: 1GiB                # free space that must remain after all active downloads finish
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
`text-to-image` image). A repository without a `pipeline_tag` takes the first of its tags that names such a task.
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
  `403`. (On a plain loopback bind only the loopback names are accepted.)
- `server.allow_cidrs` / `--allow-cidr`: a global allow-list of client networks; others get `403`
  before any other processing. Loopback is always allowed. Tokens can add their own list.
- The client address is the TCP peer. `X-Forwarded-For` and `Forwarded` are never read.
- Connection, header, body and deadline limits are the ones in "HTTP hardening" (Security).

### `GET /admin/api/network` (admin socket)

```json
{"listen":{"host":"192.168.1.20","port":8000,"loopback":false},
 "tls":{"mode":"local_ca","min_version":"1.3","hsts":true,
        "ca":{"fingerprint_sha256":"AB:CD:…","not_after":"2036-…","path":"/…/tls/ca.crt"},
        "certificate":{"fingerprint_sha256":"…","not_before":"…","not_after":"…",
                       "dns_names":["mac-studio.local","localhost"],"ip_addresses":["192.168.1.20","127.0.0.1"]}},
 "tokens":{"required":true,"usable":3},
 "base_urls":["https://mac-studio.local:8000","https://192.168.1.20:8000"]}
```

`tls.mode` is `none` (loopback, plain HTTP), `operator` (way a) or `local_ca` (way b); `ca` is
present only for `local_ca`, `certificate` only when TLS is on. `base_urls` has one entry per DNS
name (`localhost` included) and non-loopback IP of the certificate (`http://127.0.0.1:PORT` when plain). `tokens.usable`
counts tokens that can authenticate now (config tokens included).

## Tokens

A token is the credential of one client of the model API. Two kinds exist and both are checked the
same way on `/v1/*`, `/tokenize`, `/detokenize` and `/version`:

- **config tokens**: `server.api_keys` / `--api-key`, optionally labelled. Read-only, never expire,
  no scopes. Meant for loopback and simple setups. Their id is `cfg-` + the first 8 hex characters
  of the SHA-256 of the key. On a network bind each must be at least 32 characters.
- **managed tokens**: created and revoked at run time, stored hashed, with scopes and an expiry.

`GET /health` and `/ping` need no token and return `{"status":"ok"}` only. Without a valid token
no version and no model list is ever returned. With no token configured at all (loopback only) the
routes are open.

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
missing tokens count towards the lockout (per client address, see Security); valid-secret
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
models the token may use. `rate_per_min` / `max_parallel` of 0 or absent mean unlimited.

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
  allows (there is no per-token quota beyond rate and parallelism); and the request journal keeps
  metadata only, never prompt text.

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
| `GET /version`, `/v1/*`, `/tokenize`, `/detokenize` | TCP | token | open only when no token exists and the bind is loopback |
| `/admin/api/*`, `GET /metrics` | admin socket | peer uid = gateway uid | not mounted on TCP |

### Brute-force protection

Unknown, malformed and missing tokens are counted per client address (IPv6 per /64). After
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
  speech 16 MiB, voices 32 MiB, images 1 MiB) or 64 KiB (admin API), a client has `server.body_timeout` (60 s) to deliver a body, or `server.upload_timeout` (10 min) when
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
