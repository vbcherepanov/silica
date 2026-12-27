# Wire protocol: gateway ⇄ engine (version 1)

One engine process serves exactly one model. The gateway starts it, connects to its Unix
socket and multiplexes every HTTP request for that model over this single connection.

## Transport

- Unix domain stream socket. The **engine binds and listens** on the path given by `--socket`;
  the gateway dials it (retry until the file exists or the load timeout expires).
- The engine accepts exactly one connection. When that connection closes, the engine cancels all
  work, persists its prefix cache and exits with code 0. The engine also exits when the process
  given by `--parent-pid` disappears.
- Frame = 4-byte big-endian unsigned length `N`, then `N` bytes of UTF-8 JSON (one object).
  Maximum frame size: 64 MiB. A larger or malformed frame is a protocol error: the reader closes
  the connection.
- Every message is a JSON object. Gateway → engine messages carry `"op"`, engine → gateway
  messages carry `"ev"`. Unknown fields must be ignored by both sides. Optional fields may be
  absent or `null`; both mean "not set".

## Engine process

```
python -m silica_engine --model PATH --socket PATH --parent-pid PID
    [--memory-limit-bytes N]      total MLX memory this process may use (weights + KV + scratch)
    [--hard-limit-bytes N]        kernel-enforced cap on the whole process footprint (resident +
                                  compressed + swapped, CPU and GPU); the engine installs it on itself
    [--swap-limit-bytes N]        max growth of system swap usage since this engine started; the
                                  engine polices it itself; 0 = not checked. Always passed, also as 0
    [--sizing auto|fixed]         auto (default): byte amounts come from the machine, the model and
                                  measurements; fixed: the amounts of earlier versions (see
                                  "Automatic sizing")
    [--offload auto|on|off]       experts of a mixture-of-experts model on disk behind a cache in
                                  memory: auto (default) only for a model that does not fit under
                                  its limit with the smallest KV budget, on always, off never (see
                                  "Expert offload")
    [--offload-cache-bytes N]     size of that cache; default: all the room the hard limit leaves
                                  next to the KV budget
    [--working-reserve-bytes N]   working memory measured on earlier runs of this model; kept free of
                                  weights and KV when above the engine's own reserve (auto only)
    [--activation-bytes-per-token N] working memory one prompt token cost on earlier runs of this
                                  model (`stats.activation_bytes_per_token`); the engine plans with
                                  it when it is above its own estimate (auto only; sent only to an
                                  engine whose probe lists the feature "activation")
    [--kv-budget-bytes N]         cap for KV memory (lanes + in-RAM prefix cache); default: derived
    [--max-num-seqs 32]           sequences decoded concurrently
    [--max-model-len N]           context limit in tokens; default: from model config
    [--max-lanes 2]               number of length lanes (independent batches)
    [--prefill-batch-size 8]
    [--max-decode-stall-ms 200]   prefill chunk is sized so running streams stall at most this long
    [--cache-dir DIR]             on-disk prefix cache root; omitted = disk tier off
    [--cache-disk-bytes N]        disk tier size limit
    [--cache-ram-bytes N]         in-RAM prefix cache cap (still bounded by the KV budget)
    [--chat-template-kwargs JSON] default chat template arguments
    [--kind auto] [--media-dir DIR] ...  non-chat kinds, see "Modalities"
    [--log-level info]
```

A second form, `python -m silica_engine --probe MODEL_PATH [--kind K]`, describes a folder without
starting an engine (see "Probe" under Modalities).

### Standby: a warm engine without a model

```
python -m silica_engine --standby --socket PATH [--parent-pid PID] [--hard-limit-bytes N]
    [--no-torch] [--preimport STACKS] [--log-level L]
```

A cold engine spends about 1.8 s in imports (mlx, mlx-lm, tokenizers, llguidance, the modality
code) before it can even look at the weights. A standby does that work first and then waits for the
model, so the gateway keeps one or two running and a model switch costs only the weights and the
engine's own warm-up. Imports of kinds that need extra packages (`mlx_vlm`, `mlx_audio`, ...) stay
lazy inside `load`, one standby serves every kind.

1. The standby imports, binds `--socket`, accepts **one** connection, closes the listener and
   removes the socket file. Without a connection, or when `--parent-pid` disappears, it exits `0`.
2. First frame to the gateway, instead of `ready`:
   `{"ev":"standby","protocol":1,"engine_version":"0.1.0","imports_ms":1775.2}`
   (`imports_ms`: from the start of the Python process, after the ceiling re-exec, to listening).
   `footprint_bytes` (additive, `0` when absent or unreadable) is the footprint once the imports
   are done; stacks imported in the background add to it later, so it is a lower bound.
   `--sizing auto|fixed` on the standby command line selects how far its ceiling may sit above a
   model's hard limit: `fixed` is `min(max(1.25 x limit, limit + 1 GiB), limit + 2 GiB)`, `auto`
   replaces the two byte amounts with 1/64 and 1/32 of physical memory.
3. The gateway answers with exactly one frame, `load`:
   `{"op":"load","model":"/models/Qwen3-8B-4bit","max_num_seqs":8,"kv_budget_bytes":...}`.
   The keys are the command-line options above without `--` and with `-` written `_`
   (`memory_limit_bytes`, `hard_limit_bytes`, `swap_limit_bytes`, `kv_budget_bytes`,
   `max_num_seqs`, `max_model_len`, `max_lanes`, `prefill_batch_size`, `max_decode_stall_ms`,
   `cache_dir`, `cache_disk_bytes`, `cache_ram_bytes`, `kind`, `media_dir`, the modality `max_*`
   limits, `fast_path`, `draft`, `load_strategy`, ...). `model` is required. Booleans are JSON
   booleans (`"fast_path": false` is `--no-fast-path`), `chat_template_kwargs` is an object, `null`
   means "not set". `socket`, `parent_pid` and `log_level` belong to the standby command line and
   are refused in `load`. An unknown key, a bad value or an unusable model folder is answered with
   `{"ev":"fatal","message":"unknown key no_such_option"}` and exit code `2`.
4. After `load` the process is an ordinary engine (same kind detection, same llama.cpp branch for
   GGUF folders) that already holds its connection: the next frame is `ready`, with `load_ms`
   counted from the receipt of `load`. A failed load is a `fatal` frame (with the reason) and
   exit code `1`, as before, except that the gateway is already connected. A standby engine's
   first frame after the connection is `standby`; every later frame has the shape of a cold engine's.
5. `{"op":"shutdown"}` to a standby is answered with `bye` and exit `0`; any other op is `fatal`.
   Closing the socket ends a standby with exit `0`. A loaded engine serves exactly one model
   and ends with its connection, as always.

The memory ceiling cannot be tightened after spawn: macOS installs the jetsam footprint limit
when a process is created and refuses a change from inside or from the parent
(`memorystatus_control` returns `EPERM` for an unprivileged caller, tested for the process itself
and for a child), and a forked child does not inherit it (a fork of a 1 GiB-limited process
allocated 2 GiB). A standby is therefore spawned with `--hard-limit-bytes CEILING` (the engine
re-execs itself under it, as today) or through the jail launcher, and keeps that ceiling for life.
The kernel takes whole MiB: the ceiling in force is `CEILING` rounded **down** to a MiB.

A standby serves a model only when `ceiling_in_force <= min(max(1.25 x H, H + 1 GiB), H + 2 GiB)`
(with `--sizing auto`: 1/64 and 1/32 of physical memory in place of 1 GiB and 2 GiB; the gateway
clusters its standby tiers with the same bound) and
`H <= ceiling_in_force`, where `H` is the model's hard limit rounded down to a MiB (`hard_limit_bytes`
of `load`; else `memory_limit_bytes` + 1 GiB; with neither, `H` is the ceiling itself). A `load`
outside that range is answered with a **non-fatal** frame and the standby keeps waiting, so the
gateway can send another model or fall back to a cold engine:
`{"ev":"refused","reason":"the model needs a hard limit of ..., above the ceiling ..."}`.

After a successful `load` the engine polices `H` itself (the same shedding and preemption at the
same fraction of `H` as an engine started cold with that limit; the kernel ceiling above it is a
backstop that is not meant to be reached). `ready.limits.hard_limit_bytes` is `H` (what the
engine holds itself to) and the new `ready.limits.kernel_ceiling_bytes` is the ceiling the kernel
enforces (`0` when none; equal to `hard_limit_bytes` for a cold engine).

**PyTorch.** transformers imports torch whenever it is installed (0.4-0.9 s and about 170 MB of
resident memory per process; transformers 5 has no switch, it asks whether `torch` can be found).
`--no-torch` hides it from the standby; a cold engine does the same by itself for `chat` models.
Keep torch (no flag) for standbys that will load image generation or vision models.

**Load strategy.** `load_strategy` in `load` (and `--load-strategy`) is `auto` by default: weights
at most 25% of the memory limit, or at most 40% of the machine's physical memory, are read through
the page cache and left there, so a reload of a
recently used model reads at memory speed (8B: weights 0.28 s warm against 1.4 s from the SSD,
which delivers 3.4 GB/s at any thread count); bigger models are read around the cache (`evict`),
which would otherwise hold a second copy of most of the memory limit. The gateway counts cached file
pages as available memory, so a cached model never blocks an admission. `evict`, `nocache` and
`stock` force a mode.

**Pre-imports.** `--preimport vision,tts,speech` (any of those) makes the standby import the stacks
those kinds need on a background thread while it waits, so the first `load` of such a kind does
not pay for them: `vision` = `mlx_vlm` (1.8 s, +313 MB RSS measured with mlx and transformers
already imported), `tts` = `misaki.en`, the Kokoro text front end with spacy (1.0 s, +208 MB), and it also builds the English text-to-phoneme stage itself (about 1 s more, once; the Kokoro engine adopts it),
`speech` = `mlx_audio` stt/tts utils (about 0.02 s, nothing to gain). The memory counts against the
standby's ceiling, which is why the gateway should name only the stacks of recently used kinds. A
missing package is logged and skipped; an unknown name is exit code 2.

**Load time.** `ready.load_ms` is the engine's own work from the receipt of `load` to `ready`
(weights, tokenizer wait, cache restore, probe, memory plan, scheduler), without the time spent
waiting for the gateway to connect; `ready.load_breakdown_ms` has the stages: `config`, `weights`,
`tokenizer` (built in parallel with the weights; only `tokenizer_wait` is on the path), `fastpath`,
`device`, `probe`, `memory_plan`, `governor_cache`, `samplers`, `scheduler`, `reader`. The same
stages are in the `ready` log line as `stages_ms`. The modality kinds report `imports` (library imports done at load; 0 when a standby already did them), `weights`, and for Kokoro `g2p_background` (the text front end built on a thread while the weights are read); the llama.cpp backend reports `llama_server`. A modality engine sends `ready` before its warm-up (a tiny synthesis, transcription or forward pass, discarded; logged as `warm_up_done` with its `ms`); the warm-up is skipped when a request is already queued, and a request that arrives during it waits for the rest of it.

**Warm cache.** When `cache_dir` is given, the engine keeps what is deterministic for a model
folder under `cache_dir/.warm/<fingerprint>/`: the pickled tokenizers and the startup probe
(KV bytes per token, state bytes, prefill speed, logits width), keyed by the folder's content
fingerprint (config, weights sizes and mtimes, tokenizer files), the engine version, the Python,
mlx, mlx-lm and transformers versions and the GPU architecture. The first load of a model
measures and writes them (about 1 s extra for a 0.6B model, 1.4 s for an 8B model, spent in
the probe); later loads skip the probe and do no warm-up: the first request compiles the kernels
it needs (about 0.1 s). A
damaged or stale entry is rebuilt. The reader thread's tokenizer copy is made in the background after `ready` (the first request
waits for it, 0.2 s). The structured-output tokenizer (llguidance, 0.5 s, holds the interpreter
while it is built, so it stalls every running sequence once) is built when the first constrained
request arrives, never in the background. Measured from `load` to `ready`, warm cache, quiet machine: Qwen3-0.6B 0.43 s
(0.9-1.1 s without cache), Qwen3-8B 1.46 s (2.7-3.0 s without cache); `ready.load_ms` is the
weights and the tokenizer, the rest is the engine's own setup (a few ms).

Logs go to **stderr** as JSON lines (`ts`, `level`, `event`, fields). stdout is unused.
Exit codes: `0` clean shutdown, `1` fatal error (a `fatal` event is sent first when possible),
`2` bad arguments.

## Gateway → engine

### `generate`

```json
{
  "op": "generate",
  "id": "c9f1…",                 // unique per sequence, chosen by the gateway
  "kind": "chat",                // "chat" | "completion"
  "messages": [ … ],             // kind=chat: OpenAI messages, passed to the chat template
  "tools": [ … ],                // optional OpenAI tool definitions
  "tool_choice": "auto",         // optional: "auto" | "none" | "required" | {"type":"function","function":{"name":"f"}}
  "response_format": {"type": "json_schema",            // optional: "text" | "json_object" | "json_schema"
                      "json_schema": {"name": "x", "schema": {…}, "strict": true}},
  "grammar": {"syntax": "gbnf", "source": "root ::= …"}, // optional: "gbnf" | "lark" | "regex"
  "prompt": "text",              // kind=completion: string or array of token ids
  "max_tokens": 512,             // optional; default = context left after the prompt, clamped to what the KV budget holds
  "sampling": {                  // every field optional; engine applies model defaults
    "temperature": 0.7, "top_p": 0.9, "top_k": 40, "min_p": 0.05,
    "repetition_penalty": 1.1, "presence_penalty": 0.0, "frequency_penalty": 0.0,
    "logit_bias": {"1234": -100}, "seed": 42
  },
  "stop": ["\n\n"],              // optional stop strings, matched on decoded text
  "logprobs": false,
  "top_logprobs": 0,             // 0..20
  "chat_template_kwargs": {"enable_thinking": false},
  "reasoning_effort": "high",    // optional: "none" | "minimal" | "low" | "medium" | "high" | "xhigh"
  "thinking_budget": 2048,       // optional: integer >= 0, "auto" or "off"; most tokens the reply may reason
  "add_generation_prompt": true, // chat only, default true
  "continue_final_message": false,
  "echo": false,                 // completion only: prepend the prompt text to the output
  "priority": 0                  // lower runs first; ties are FIFO
}
```

`response_format`, `grammar` and `tool_choice` are the structured-output fields; see "Structured
output" below. They are additive: an engine that predates them ignores them, so the gateway sends
them only when `ready.model.capabilities.structured_output` lists the feature.

`reasoning_effort` (on `generate` and `tokenize`, already normalised by the gateway to one of
`none`, `minimal`, `low`, `medium`, `high`, `xhigh`; any other value is a protocol error) says how
much the model should think. The engine turns it into chat template arguments from the model's
own template source (for GGUF, the template in the file's metadata), in one place for every
prompt path:

- `chat_template_kwargs` (the server's defaults overlaid by the request's) always win: with
  `reasoning_effort` among them the effort is not used; with `enable_thinking` among them it is
  not overridden, and `enable_thinking: false` adds nothing.
- A template that reads `reasoning_effort`: the engine finds the effort words it names (the quoted
  words `off`, `none`, `minimal`, `low`, `medium`, `high`, `xhigh`) and passes the nearest one on
  the scale `minimal < low < medium < high < xhigh`, a tie going to the stronger. `none` becomes
  the template's `off` or `none` if it has one, else `enable_thinking: false` if the template
  reads that, else the weakest level it names.
- A template that reads only `enable_thinking`: `none` is `false`, any other value `true`.
- A template with neither switch is rendered as if the field were absent.

`thinking_budget` (integer >= 0, tokens, or the word `"auto"` or `"off"`; a negative or non-integer
number and any other string is a protocol error) limits how long the reply may reason. Stop strings do not apply inside reasoning, so without it a model
can reason for tens of thousands of tokens. The engine counts the tokens generated while the
reply is inside its reasoning block. When the count reaches the budget and the block is still open,
it forces the model's end-of-thinking marker (the tokens of `</think>` for the tokenizer, followed
by the newlines the chat template writes after the marker, when its text shows them) as the next
tokens: they are fed to the model as if it had produced them, so the KV cache stays consistent, and
generation goes on into the answer. The forced tokens count toward `completion_tokens` and stream
as the normal state change: the client sees `reasoning` end and `content` begin. A budget of `0`
with thinking on closes the block at once, so the reply starts with the marker. A request without
the field uses the engine's `--thinking-budget auto|off|N` (default: `auto`); the request's value wins.
`auto` is half of what the request may generate: half of its `max_tokens`, or without one half of the
room left after the prompt (the context, on the MLX text path also the KV budget; on the vision path
the default length of a reply). The answer therefore always keeps at least half of the output. `off`
lifts the limit. The final `usage` reports `reasoning_tokens` (completion tokens produced inside the
block, the closing marker included), `thinking_budget` (the limit in force, `null` for none),
`thinking_budget_auto` (the engine derived it) and `thinking_cut` (the limit ended the block for the
model); the per-request log lines `chat_request_stats`, `vision_request_stats` and
`gguf_request_stats` carry the same four values.
The field has no effect when the template closed the block (thinking off) or the model has no
reasoning markers. A request with a grammar gets the marker without the trailing newlines, because
the grammar decides what comes first. For GGUF models the field is passed to llama-server as its own
`thinking_budget_tokens`, which ends the block itself; that path was checked against the installed
binary's strings only (llama-server 1.1.1), not against a running model. There an automatic budget is
sent only when the chat template has a reasoning switch and the request's template arguments leave it
on; `reasoning_tokens` counts the pieces streamed as reasoning, and `thinking_cut` is inferred from
that count reaching the budget, because llama-server does not report it. On the MLX text path a request
with a budget keeps lookup drafting: a verify pass applies the budget at every drafted position, so a
draft that runs past the limit is cut there and the marker follows, and the output is the same as
without drafts; on the vision path the MTP head keeps guessing and a
guessed run that crosses the limit is cut where the marker goes.

For `n > 1` the gateway sends `n` independent `generate` ops (distinct ids; when a seed is set,
sequence `i` uses `seed + i`).

Replies: exactly one `accepted` **or** one `error` for the id; after `accepted`, zero or more
deltas inside `step` events, the last of which has `fin` set.

#### Structured output

The engine constrains decoding itself: a token whose text cannot continue a valid output is
masked out of the logits before sampling, so the output conforms by construction, not by retry.
The capability is announced as `ready.model.capabilities.structured_output`, a list of
`"json_object"`, `"json_schema"`, `"grammar"`. Forced and strict tool calls work on MLX models
whose tool-call format the engine can write (Qwen3 JSON, Qwen3-Coder XML); for any other format
`tool_choice:"required"` / a named function is `unsupported_feature`. A request that uses a
feature the engine does not list is answered with `unsupported_feature` (400) before `accepted`.

| field | meaning |
|---|---|
| `response_format` | `{"type":"text"}` (or absent): no constraint. `{"type":"json_object"}`: any JSON object. `{"type":"json_schema","json_schema":{"name":…,"schema":{…},"strict":…}}`: the schema (OpenAI form; `name`, `description` and `strict` are accepted; `strict` is ignored because the constraint is always enforced). Any other `type`, or `json_schema` without `json_schema`: `invalid_request` |
| `grammar` | `syntax` `"gbnf"` (llama.cpp), `"lark"` (llguidance) or `"regex"`, and the grammar text in `source`. The whole output must match. llama.cpp-served models accept `"gbnf"` only |
| `tool_choice` | `"auto"` (default), `"none"`, `"required"` or a named function. `required` / a named function force at least one call (calls only, no text); the named function's calls are the only ones offered. `auto` with at least one `tools[].function.strict: true` lets the model write text or calls, and every call it writes (of any tool of the request) follows that tool's `parameters` schema. `auto` without a strict tool, and `none`, are not constrained |

Combinations: `grammar` excludes `response_format` and a forced `tool_choice`; `response_format`
with `tools` and `auto` offers the model a JSON answer **or** tool calls; `response_format` with a
forced `tool_choice` is refused. All refusals are `invalid_request` (400).

Schema support is llguidance's (JSON Schema draft 2020-12: `anyOf`, `oneOf` when provably
disjoint, `allOf`, `$ref` inside the document, `const`, `enum`, `type` lists, `properties`,
`required`, `additionalProperties`, `patternProperties`, `items`, `prefixItems`, `minItems`,
`maxItems`, `minLength`, `maxLength`, `pattern` without lookaround, `format` of `date-time`,
`time`, `date`, `duration`, `email`, `hostname`, `ipv4`, `ipv6`, `uuid`, `uri`, number bounds and
`multipleOf`). A schema that uses something else is refused with `invalid_request` and the
engine's message names it, for example `unsupported json_schema: Unimplemented keys:
["unevaluatedProperties"]` or `Unknown format: weird`. The same holds for a malformed grammar and
for a strict tool's `parameters`; a tool that is not strict is constrained leniently (keywords the
engine cannot enforce are ignored, the rest is enforced). Properties are written in the order of
`properties`. Whitespace between JSON tokens is limited to 24 spaces and newlines, so a model that
loops on blanks ends at that limit instead of at `max_tokens`. Schemas and grammars are compiled
once and cached (32 entries, least recently used out); a new one costs about a millisecond for
ordinary schemas. Compilation runs on the reader thread before `accepted`. The gateway should bound
`schema`/`source` size and nesting depth before sending (the engine's own limits are llguidance's:
50 000 lexer states and 500 000 grammar symbols, beyond which the request is `invalid_request`).

Reasoning: the constraint covers the answer, not the thinking. While the model is inside its
reasoning block (`reasoning` channel) every token is allowed; the grammar starts with the first
token after the closing marker. A template that opens the block (`<think>` last in the prompt)
puts the model inside it, one that closes it (`enable_thinking:false`) starts the grammar at the
first token, and for a template that does neither the model's first token may be the opening marker
or the grammar's first token. If the model never leaves its reasoning (`max_tokens` first) the
output is unconstrained, which is `finish_reason:"length"` anyway.

Endings: a complete document is followed by the end-of-sequence token (`fin:"stop"`, or
`"tool_calls"` when calls were made). A document cut by `max_tokens` ends with `fin:"length"`
and is a valid prefix of a conforming document, never a wrong turn; the gateway must not call it
complete. `finish_reason` is otherwise unchanged. Logprobs of a constrained sequence are computed
over the allowed tokens only (the mask is applied before normalisation), and a `top` list can be
shorter than requested. Constrained sequences are not drafted (`draft` mode skips them) and share
the batch with unconstrained ones; an unconstrained sequence's tokens are bit-identical with or
without constrained neighbours.

Tool calls: the grammar writes the model's own format (for Qwen3 `<tool_call>{"name": …,
"arguments": …}</tool_call>`, for Qwen3-Coder `<tool_call><function=…><parameter=…>…`). In the XML
format string parameters are free text, enum parameters are enforced, integers, numbers, booleans,
arrays and objects follow their type; string keywords other than `enum` are not enforced there.
Several calls may follow one another. The calls arrive in the closing delta's `tool_calls` as
before.

### `cancel`

`{"op":"cancel","id":"c9f1…"}` — idempotent. If the sequence is still known, the engine answers
with a final delta `fin:"cancelled"` (with usage). An id the engine does not hold is remembered for
30 s (at most 1024 ids, the oldest dropped first): if a request with that id arrives in that time
the engine answers it as cancelled without running it, because `cancel` and its request can reach
the engine in either order. An id that never arrives is forgotten without any frame.

### `tokenize` / `detokenize`

```json
{"op":"tokenize","id":"t1","text":"hello","add_special_tokens":true}
{"op":"tokenize","id":"t2","messages":[…],"tools":[…],"add_generation_prompt":true,"chat_template_kwargs":{},"reasoning_effort":"low"}
{"op":"detokenize","id":"t3","tokens":[1,2,3]}
```

Reply: `{"ev":"result","id":"t1","tokens":[…],"count":3,"max_model_len":32768}` or
`{"ev":"result","id":"t3","text":"…"}`, or an `error` event.

### `shutdown`

`{"op":"shutdown"}` — the engine cancels running sequences (each gets `fin:"cancelled"`),
persists the prefix cache, sends `{"ev":"bye"}` and exits 0.

## Engine → gateway

### `ready` (always the first frame)

```json
{
  "ev": "ready", "protocol": 1,
  "engine_version": "0.1.0", "mlx_version": "0.32.5", "mlx_lm_version": "0.32.2",
  "model": {
    "path": "/models/Qwen3-1.7B-4bit", "max_model_len": 32768, "model_bytes": 1021313024,
    "kv_bytes_per_token": 114688, "state_bytes_per_seq": 0, "vocab_size": 151936,
    "has_chat_template": true, "has_thinking": true, "has_tool_calling": true,
    "kind": "chat", "capabilities": {"operations": ["generate", "tokenize", "detokenize"],
      "backend": "mlx", "device": "gpu",
      "structured_output": ["json_object", "json_schema", "grammar"]}
  },
  "limits": {"memory_limit_bytes": 12884901888, "hard_limit_bytes": 13958643712,
             "kernel_ceiling_bytes": 13958643712, "swap_limit_bytes": 1073741824, "kv_budget_bytes": 8589934592,
             "max_num_seqs": 32, "max_lanes": 2},
  "load_ms": 1840
}
```

`model.kv_bytes_per_token` is what one more token of context costs in the KV cache of one sequence
(key/value layers only; for a hybrid model such as Qwen3.6-35B-A3B about 20 KiB, not the whole cache
divided by the probe length). `model.state_bytes_per_seq` is what a sequence costs regardless of
its length: recurrent (GatedDeltaNet) state and conv window, and the full window of a
sliding-window layer. The engine budgets `seqs x state_bytes_per_seq + tokens x kv_bytes_per_token`
against `limits.kv_budget_bytes`. The field is additive: absent in older engines and for non-chat
kinds, it reads as `0`.

Without `--kv-budget-bytes` the budget is, with `--sizing fixed`,
`clamp(max_num_seqs x (min(max_model_len, 8192) x kv_bytes_per_token + state_bytes_per_seq),
256 MiB, min(8 GiB, 25% of the memory limit))`, and with `--sizing auto`
`max(25% of the memory limit, state_bytes_per_seq + 1024 x kv_bytes_per_token)`: the number of
sequences is then bounded by admission against the budget, not by the formula. An explicit value
always wins. Either way the budget is cut to what the limits leave.

#### Automatic sizing

With `--sizing auto` the engine and the gateway compute the KV budget an engine grants under a
hard limit `H` with the same integer arithmetic (floor division, each share floored on its own;
vectors in `docs/sizing-vectors.json`, reference `silica_engine/sizing.py`):

```
M        = H - 2 x runtime                               MLX limit; replaces H - 1 GiB
reserve  = max(3% of H + 4% of H + 5% of M, working_reserve_bytes)
k1       = (H - baseline - reserve) x L / (L + 2)        L = KV layers; no division when L = 0
k2       = M - weights - 10% of M
granted  = max(0, min(k1, k2))
```

`runtime` is the footprint after the imports and before the weights are read, `baseline` the
footprint of the loaded, idle engine. `--memory-limit-bytes` is optional in this mode: given, it
is used as `M`; absent, `M` is derived as above (and from `H - 1 GiB` when the footprint cannot
be read, logged as `sizing_fallback`). With neither limit given `H` is half of physical memory.
Also derived in this mode: the swap limit when `--swap-limit-bytes` is absent (1/64 of physical
memory), the scratch share and the MLX buffer cache (10% and 5% of `M`, no byte floor), the idle
footprint slack of the swap check (`H`/256), the weight prefetch (the weights, at most 1/16 of
physical memory), the outbox bound (half the runtime footprint) and, on GGUF weights, the
llama-server ceiling (`H` less twice the wrapper's footprint) with no 8 GiB cap on its KV budget.

`ready.memory` reports what was measured and planned (additive; absent in older engines):

```json
{"sizing":"auto","runtime_bytes":520000000,"baseline_bytes":5360000000,"kv_layers":36,
 "activation_bytes_per_token":310000,"kv_requested_bytes":0,"kv_planned_bytes":4500000000,
 "reserve_bytes":1700000000,"pass_reserve_bytes":250000000}
```

`kv_requested_bytes` is the budget asked for (`0`: derived), `kv_planned_bytes` what the MLX limit
leaves of it; the granted budget is `limits.kv_budget_bytes`. `reserve_bytes` stays free of
weights and KV under the hard limit; `pass_reserve_bytes` is the part one prompt pass may always
use. `kv_layers` counts the layers of the prompt cache that hold keys and values, counted on the
cache the model builds: the recurrent layers of a hybrid model keep one small state each and are
left out (Qwen4-35B-A3B: 10 of its 40 layers). The engine logs the same numbers as `sizing_plan`
at load, one `sizing_request` line per finished request (`id`, `sizing`, `kv_reserved`, `kv_peak`,
`footprint_peak`, `working_peak`, `reserve`, `headroom_min`) and `sizing_summary` at exit.

Gateway side: requests lease KV from the granted `limits.kv_budget_bytes` when it is below what the
gateway planned; `baseline_bytes`, `runtime_bytes`, `kv_layers` and the peaks of `stats` are kept
in its calibration and plan the next load; `pass_reserve_bytes` is the headroom it reserves for
the loaded model. `working_reserve_bytes` in `load` is the floor of `reserve_bytes` the gateway
asks for after a kernel kill at the limit (see docs/gateway-spec.md "Automatic sizing").

#### Expert offload

A mixture-of-experts model whose experts are stored stacked per layer can run with them on disk:
the engine keeps the other weights (`resident_bytes`) in memory and a cache of experts next to
them, read from the original weight files on a miss. Options `offload` (`auto`, `on`, `off`) and
`offload_cache_bytes` (flags `--offload`, `--offload-cache-bytes`; the same keys in `load`); an
engine that understands them lists `"offload"` in its probe features and describes the experts
there (see "Probe"). `on` is refused for kinds other than `chat` and `vision` and with
`--sizing fixed`.

The gateway always sends `on` or `off` (and the cache size with `on`) to an engine with the
feature. Left on `auto`, an engine decides itself: on only when a layout exists and the model
does not fit under `H` with the smallest KV budget.

Shared integer arithmetic (reference `silica_engine/sizing.py`, vectors `offload_vectors` and
`offload_fractions` in `docs/sizing-vectors.json`), with `E` the bytes of one expert of one
layer, `L` layers of `N` experts, `k` experts per token, `resident` the weights that stay in
memory and `baseline` the idle footprint without the cache:

```
floor(rows)  = (L × min(N, k × rows) + N) × E          one step of every layer and one whole layer
cache(H, kv) = max(0, min(H − baseline − reserve − ceil(kv × (kv_layers + 2) / kv_layers),
                          limit − resident − scratch − kv,
                          L × N × E))                   limit, reserve, scratch as in GrantedKV
kv           = max(kv_floor, min(kv_derived, room / 4)) room = GrantedKV with resident weights only
rows         = wanted when the cache holds every expert, else
               min(wanted, ((cache / E − N) / L) / k)   0: the cache is below floor(1)
slots        = min(N, cache / (L × E))
```

`cache` is the largest expert cache that still lets the engine grant `kv`: an engine whose
weights are `resident + cache` and whose baseline is `baseline + cache` grants at least `kv` by
`GrantedKV`. A derived KV budget takes at most a quarter of the room the resident weights leave
(all it wants when every expert fits anyway); a budget that was set is used as given. The cache
must reach `floor(1)`; `max_num_seqs` is lowered to `rows`.

`ready.memory.offload` (absent or `null` for a model without experts):

| field | meaning |
|---|---|
| `mode` | `"on"` or `"off"`, as resolved |
| `auto` | `true` when the engine decided, `false` when the mode was passed |
| `cache_bytes` | the expert cache; allocated whole at load, so part of `baseline_bytes` |
| `slots_per_layer` | experts a paged layer holds |
| `resident_bytes` | weights in memory besides the cache |
| `read_bytes_per_s` | read rate of the weight files, measured at load |
| `self_check` | `true` when cached experts matched the files at load |
| `full_layers`, `paged_layers` | optional: layers that hold all their experts and never read, and layers that read on a miss |

`stats.offload` (absent or `null` while all experts are in memory), totals since the engine
started: `hits`, `misses` (expert lookups), `evictions`, `bytes_read`, `read_s` (what the misses
read and how long it took), `sync_s` (time spent bringing routing choices to the CPU), `tokens`
(token rows routed), `step_s` (wall time of the steps that routed them, reads and syncs
included), `prefetch_reads`, `prefetch_used`, `cache_bytes`, `slots_per_layer`.

The non-chat kinds on MLX (vision, embedding, rerank, speech, image) report `ready.memory` too,
with `kv_layers` and `activation_bytes_per_token` set by the vision kind only (`0` for the others),
and log `sizing_plan` and `sizing_summary` with their `kind`, and the same `sizing_request` line per
served request in both sizing modes: its peaks are those read while the request was in flight (the
monitor's readings and one more when it ends), and `kv_reserved` is the KV its prompt and answer
are charged at their full length (`0` for a kind without a KV cache). With `--sizing auto` they:

- plan with the same shares of `M` (scratch 10%, MLX buffer cache 5% in place of the fixed
  256 MiB of `--sizing fixed`) and measure `baseline_bytes` after the load (`0` with `fixed`);
- vision: fit the KV budget under the hard limit as the chat engine does, with the `kv_layers`
  it reports, so `limits.kv_budget_bytes` may be below `kv_planned_bytes`, and a model the hard limit
  leaves no KV for ends with `fatal` at load in place of a kernel kill;
- vision: let the memory budget of the prefix cache alone bound its whole-cache snapshots (as
  many entries as the budget holds 256-token snapshots; 32 entries with `fixed`);
- vision, every model: shorten the prefill step so that half of what `M` leaves besides the
  weights and the KV budget holds the activations of one step, never below 64 tokens and never
  above 2048. A `vision_prefill_tokens` the user set (any number, 2048 included) is used as given.
  The cost of a prompt token starts as an estimate from the model's shape:
  `num_hidden_layers x hidden_size x 5 x 2 B` (the chat probe measured 1.52 MB on 36 layers of
  4096), or `hc_count x hidden_size x 48 x 2 B` for a model with hyper-connections. The engine
  then measures its own prefill steps (how far a step raised MLX's memory, less the KV it
  appended, per prompt token; the first step and steps under 256 tokens are not counted), keeps
  the highest value and re-derives the step from it, also for the rows being read at that moment.
  The value in use is `activation_bytes_per_token` in `ready.memory` and in every `stats`;
- vision: `kv_used_bytes` counts the KV of the decoding rows as allocated (the byte size of their
  cache arrays); rows still reading their prompt are counted as estimated.

`activation_bytes_per_token` in `load` (`--activation-bytes-per-token`) carries the highest value
the gateway saw in `stats` on earlier runs: the vision engine starts from it in place of its
estimate, the chat engine plans with the larger of it and its own load-time probe. The engines
that hold no prompt cache accept and ignore it. It is a feature of its own: the gateway sends it,
and the `auto` spelling of the two vision options, only to an engine whose probe lists
`"activation"`.

A model without a KV cache has no budget to fit: its `limits.kv_budget_bytes` is what the limit
leaves, as before. An embedding or rerank engine with `--sizing auto` holds its forward passes to it: after
measuring a pass (`ready.memory.pass_bytes`, `0` when the memory below its ceiling stopped the measurement short) it lowers the tokens one pass may hold from 16384 to what
`kv_budget_bytes` holds at the measured bytes per token, and answers a larger request in several passes.

The GGUF kinds (chat and embedding on llama.cpp) report `ready.memory` as well:
`runtime_bytes` is the wrapper's footprint before llama-server starts, `baseline_bytes` the
wrapper and the loaded, idle server together (`0` when either reading failed). llama-server
allocates its whole context at start, so `kv_planned_bytes` equals the granted
`limits.kv_budget_bytes` and the baseline already holds it; `reserve_bytes` is what the server's
ceiling leaves of the hard limit for the wrapper; `kv_layers`, `activation_bytes_per_token` and
`pass_reserve_bytes` are `0`. Their `stats` carry the lifetime maxima: `footprint_peak_bytes`
(the wrapper plus the highest footprint the kernel recorded for the server, so a spike between two
readings counts), `working_peak_bytes` (that peak less the baseline; `0` without a baseline) and
`kv_peak_bytes` (the highest `kv_used_bytes`). They log `sizing_plan` at load and
`sizing_summary` at exit, with both `sizing` values.

### `accepted`

`{"ev":"accepted","id":"c9f1…","prompt_tokens":812}` — tokenized, validated and queued.

### `error` (request-level, terminal for that id)

`{"ev":"error","id":"c9f1…","code":"context_length_exceeded","status":400,"message":"…"}`

| code | status | meaning |
|---|---|---|
| `invalid_request` | 400 | malformed fields, empty prompt, unknown op |
| `template_error` | 400 | chat template failed to render |
| `context_length_exceeded` | 400 | prompt (+ max_tokens) does not fit `max_model_len` |
| `insufficient_memory` | 400 | this sequence can never fit the KV budget, even alone: the prompt, or the prompt plus an explicit `max_tokens` (an absent `max_tokens` is clamped to what fits instead) |
| `overloaded` | 503 | engine waiting queue is full |
| `shutting_down` | 503 | the engine is stopping and takes no new requests |
| `internal` | 500 | unexpected failure for this request |

### `step`

One frame per engine iteration carrying every sequence that produced something:

```json
{"ev":"step","d":[
  {"id":"c9f1…","c":"content","t":"Hel","n":1},
  {"id":"77ab…","c":"reasoning","t":"","n":1},
  {"id":"0c3d…","c":"content","t":"done.","n":1,"fin":"stop",
   "usage":{"prompt_tokens":812,"completion_tokens":128,"cached_tokens":768},
   "timing":{"queue_ms":3.1,"prefill_ms":41.0,"decode_ms":1930.2},
   "tool_calls":[{"name":"get_weather","arguments":"{\"city\":\"Riga\"}"}]}
]}
```

Delta fields:

| field | type | notes |
|---|---|---|
| `id` | string | sequence id |
| `c` | string | channel of `t`: `content` or `reasoning` |
| `t` | string | decoded text; may be empty (text held back while a stop string or marker may still match) |
| `n` | int | tokens generated for this sequence in this step |
| `lp` | array | only when logprobs were requested: `[{"t":"tok","id":1,"l":-0.12,"top":[{"t":"…","id":2,"l":-1.3}]}]`, one item per generated token |
| `fin` | string | absent while running; `stop`, `length`, `tool_calls`, `cancelled`, `error` |
| `usage` | object | present with `fin` |
| `timing` | object | present with `fin`; milliseconds |
| `tool_calls` | array | present with `fin` when the model called tools; `arguments` is a JSON string |
| `err` | object | present with `fin:"error"`: `{"code":"internal","message":"…"}` |

Tool-call text is never sent as content. A sequence that was preempted and later resumed keeps
streaming under the same id; preemption is invisible on the wire.

### `stats` (every second, also while idle)

```json
{"ev":"stats",
 "running":12,"waiting":3,"lanes":2,
 "kv_used_bytes":2147483648,"kv_budget_bytes":8589934592,
 "active_memory_bytes":4200000000,"peak_memory_bytes":5100000000,"mlx_cache_bytes":120000000,
 "footprint_bytes":5300000000,"swapped_bytes":12000000,
 "prefix_ram_bytes":900000000,"prefix_ram_entries":14,
 "prefix_disk_bytes":7300000000,"prefix_disk_entries":96,
 "prefix_queries_total":480,"prefix_hits_total":391,"prefix_cached_tokens_total":812345,
 "spills_total":40,"disk_loads_total":22,
 "prefix_dropped_total":3,"prefix_deferred_total":9,"prefix_disk_full_total":0,"preemptions_total":1,
 "prompt_tokens_total":1203345,"generation_tokens_total":412004,
 "steps_total":88012,"last_step_ms":24.8,
 "draft_tokens_total":5400,"draft_accepted_total":3900,"draft_passes_total":1100}
```

All `*_total` values are monotonically increasing counters since engine start.

`prefix_dropped_total` counts prefix-cache entries discarded without being kept on disk (no room in
RAM and the disk queue could not take them, or memory pressure); `prefix_deferred_total` counts
entries that waited in RAM for room in the disk write queue instead of being dropped;
`prefix_disk_full_total` counts writes skipped because the cache volume had less free space than
its reserve (10 % of the volume).

`draft_*` count draft decoding (`--draft lookup`, the default; `--draft off` turns it off): tokens
proposed, tokens the model accepted, and verify passes. They stay `0` when it is off or nothing
repeats. Draft decoding is numerically equivalent
to plain decoding, not bit-identical: it is token-identical in float32, and in bf16 the output may
differ at near-ties of the logits (the same class of difference as batched versus single decoding).
Requests with a `seed` and temperature above 0 are not drafted unless `--draft-seeded` is given,
because drafting draws different random numbers.

`footprint_bytes` is the footprint of the whole process (resident + compressed + swapped out, CPU
and GPU). `swapped_bytes` is the swap that counts against this engine. macOS has no per-process swap cap, and
the per-process "compressed" counter is unreliable for MLX memory, so the engine starts from the
system figure (`sysctl vm.swapusage`, field `used`) and charges itself the growth above a baseline,
but never more than its own footprint grew since that baseline: an engine cannot push out more
memory than it took. The baseline follows the readings while the engine is idle and its footprint
has not grown, so swap that other programs cause is `0` here. The engine compares the figure with
its own `--swap-limit-bytes` for admission, shedding and the fatal swap watch alike. The gateway
does not sum these values: it measures system swap growth itself, charges its engines by the same
rule (growth of the memory they hold since the baseline; the baseline moves while nothing runs and
after every swap eviction) and stops an engine when `memory.swap_limit` is exceeded. `ready.limits.hard_limit_bytes` is `0`
when the kernel cap could not be installed.
The four new fields (`hard_limit_bytes`, `swap_limit_bytes`, `footprint_bytes`, `swapped_bytes`)
are absent in older engines and read as `0`. So are the lifetime maxima `footprint_peak_bytes`,
`working_peak_bytes` (footprint less the loaded engine's baseline and the KV it holds: activations,
copies in flight, buffers) and `kv_peak_bytes`, which every engine reports for the
gateway's calibration, and `activation_bytes_per_token` (working memory per prompt token the
engine plans with: measured by the chat and vision engines, `0` elsewhere). A non-chat engine reports `working_peak_bytes` only with `--sizing auto`
(it needs the baseline); the vision engine takes its KV out of it and reports that KV as
`kv_used_bytes` (rows in flight, padded to the longest of their batch) and `prefix_ram_bytes`
(finished prompts), while the other kinds hold no KV and report `0` for both. An engine the kernel kills at `--hard-limit-bytes`
dies from SIGKILL without a `fatal` event; the gateway recognises it as a kernel kill because it
did not send the signal.

### `bye` / `fatal`

`{"ev":"bye"}` — last frame of a clean shutdown.
`{"ev":"fatal","message":"…"}` — the engine cannot continue (model failed to load, Metal error);
it exits with code 1 right after. The gateway must fail every in-flight request for that engine
with 503 and may restart the process.

## Chat on GGUF weights (llama.cpp backend)

A folder with no `config.json` and a `.gguf` model file (a split model: the `-00001-of-N` file) is a
`chat` model served by **llama.cpp**: the engine starts `llama-server` as a child process, speaks
HTTP to it on a private Unix socket and translates, so the gateway sees the same `chat` frames as
for MLX models. `ready.model.capabilities` is
`{"operations":["generate","tokenize","detokenize"],"backend":"llama.cpp","device":"gpu","backend_version":"1.1.1 (build 12977)","structured_output":["json_object","json_schema","grammar"]}`
(MLX chat models announce `operations`, `backend:"mlx"`, `device:"gpu"` and `structured_output`); `mlx_version` and `mlx_lm_version` are empty strings.

| aspect | behaviour |
|---|---|
| concurrency | `limits.max_num_seqs` = llama-server slots (`min(--max-num-seqs, 16)`), real continuous batching: sequences decode in one batch. Requests beyond the slots queue inside llama-server; `overloaded` after `slots + --max-waiting` requests |
| context and KV | `--kv-budget-bytes` (or the contract default) sizes one unified KV context shared by all slots: `(budget - slots x state_bytes_per_seq) / kv_bytes_per_token` tokens, rounded down to 256. `max_model_len` = `min(--max-model-len, trained context, that context)`. `kv_bytes_per_token` and `state_bytes_per_seq` come from the GGUF header (f16 KV; hybrid models count only their attention layers) |
| `generate` | all fields are honoured except `priority` (ignored; llama-server queues FIFO), `add_generation_prompt:false` (`unsupported_feature`) and `grammar` in any syntax but `gbnf` (`unsupported_feature`). `response_format`, `grammar` and `tool_choice` are passed to llama-server, which enforces them with its own grammar engine (no `tool_calls` entry in `structured_output`: llama-server decides how a forced call is written). `sampling.logit_bias`, `seed`, `stop`, `logprobs` (with token ids), tools, `chat_template_kwargs`, `continue_final_message`, `echo` work as for MLX; reasoning arrives on the `reasoning` channel, tool calls in the closing delta |
| `usage.cached_tokens` | tokens llama-server reused from the slot's cache (per-slot prompt reuse; the engine's own prefix-cache tiers do not apply) |
| `cancel`, `shutdown` | closing the stream frees the slot; answered with `fin:"cancelled"` as for MLX |
| `stats` | `running`, `waiting`, `lanes` (1), `kv_budget_bytes`, `kv_used_bytes` (one sequence's share of the context while a request runs), `footprint_bytes` (engine process plus llama-server), `footprint_peak_bytes`, `working_peak_bytes`, `kv_peak_bytes` (see "Automatic sizing"), `prompt_tokens_total`, `generation_tokens_total`; the other fields stay `0` |
| memory | llama-server runs under the same jail with `hard_limit_bytes - 256 MiB`; the kernel kills it at that ceiling and the engine then sends `fatal`. If the engine dies, a guard process ends the server within about a second |
| binary | `--llama-server PATH`, else `$SILICA_LLAMA_SERVER`, else `PATH`, then `/opt/homebrew/bin`, `/usr/local/bin`. Missing: probe `supported:false`, reason `needs optional dependencies: llama-server (GGUF chat models); install it with brew install llama.cpp ...` |
| probe | `capabilities` as above; `scratch_bytes` = llama.cpp compute buffers (calibrated live, see formulas) on top of weights and the KV budget |

## Modalities

One engine serves one model, and the model has a **kind**. The kind decides which ops the engine
accepts; an op the kind does not support is answered with `unsupported_modality`. Everything in
the sections above is the `chat` kind and stays valid; this section adds the others.

| kind | model | ops | reply |
|---|---|---|---|
| `chat` | text LLM | `generate`, `tokenize`, `detokenize` | `accepted`, `step`, `result` |
| `vision` | VLM | as `chat` (tools, structured output, completions included); `generate` messages may contain image parts | as `chat` |
| `embedding` | embedding model | `embed` | `embeddings` |
| `rerank` | cross-encoder style reranker | `rerank` | `scores` |
| `asr` | speech to text | `transcribe`; live: `transcribe_open`, `transcribe_append`, `transcribe_commit`, `transcribe_close` | `transcript`; live: `transcript_ready`, `transcript_delta`, `transcript_turn`, `transcript_end` |
| `tts` | text to speech | `speak` | `audio_start`, `audio_chunk`, `audio_end` |
| `separation` | speech separation (one stream per speaker) | `separate` | `separated` |
| `image` | text to image | `generate_image` | `image_progress`, `images` |

### Kind and capabilities (in `ready`)

`ready.model` gains two fields. Engines that predate them omit both; read that as
`kind:"chat"` and no capabilities.

```json
"model": {
  "path": "/models/Qwen3-Embedding-0.6B-4bit-DWQ", "kind": "embedding",
  "max_model_len": 8192, "model_bytes": 335296756, "kv_bytes_per_token": 0, "vocab_size": 151669,
  "has_chat_template": false, "has_thinking": false, "has_tool_calling": false,
  "capabilities": {
    "operations": ["embed"],
    "max_concurrency": 1,
    "embedding": {"dimensions": 1024, "min_dimensions": 1, "max_batch": 128,
                  "max_input_tokens": 8192, "normalized": true, "instruction": true}
  }
}
```

For non-chat kinds `max_model_len` is the longest single input in tokens (`0` for asr/tts/separation),
`kv_bytes_per_token` is `0`, and `vocab_size` is the tokenizer size or `0`. `ready.limits` keeps
its meaning (`memory_limit_bytes`, `hard_limit_bytes`, `swap_limit_bytes`); `kv_budget_bytes` is the
scratch budget left after the weights, `max_lanes` is `1`, and `max_num_seqs` is
`capabilities.max_concurrency`. `capabilities.max_concurrency` is how many requests run on the GPU
at once: `1` for every kind except vision, which decodes several requests in one batch (see
Vision); extra requests queue, up to `--max-waiting`, then `overloaded`.
`capabilities.operations` lists the accepted ops. Every capabilities object also carries
`backend` (what runs the model: `"mlx"`, `"whisper.cpp"`, `"ctranslate2"`) and `device` (`"gpu"`
or `"cpu"`) so the app can show them; the probe reports the same two fields. Exactly one of these
objects is present, matching the kind:

| key | fields |
|---|---|
| `vision` (kind `vision`) | `max_images` (per request), `max_image_pixels` (width x height of one source image), `max_image_bytes`, `formats` (e.g. `["png","jpeg","webp","gif","bmp"]`), `processor_max_pixels` (pixels one image is downscaled to before encoding) |
| `embedding` | `dimensions` (native vector size), `min_dimensions` (smallest accepted `dimensions`), `max_batch`, `max_input_tokens`, `normalized` (vectors are unit length), `instruction` (the model takes an instruction prefix); optional: `matryoshka_dimensions` (int[]: when present, `dimensions` must be one of these, else any value in `min_dimensions..dimensions`), `inputs` (string[] of `"text"`, `"image"`, `"audio"`, `"video"`; absent reads as `["text"]`), `image` (present when `inputs` has `"image"`: `max_images` per item, `max_image_pixels`, `max_image_bytes`, `formats`, same meaning as under `vision`), `audio` (present when `inputs` has `"audio"`: `max_audio_seconds`, `max_audio_bytes`, `formats`, same meaning as under `asr`), `video` (present when `inputs` has `"video"`: `max_video_bytes`, `max_frames` (frames the model looks at in one clip), `formats`: `mp4`, `webm`, `avi`). An engine lists a modality only when it can decode it, so `inputs` follows the installed optional stacks |
| `rerank` | `max_documents`, `max_input_tokens` (query + document + template per pair) |
| `asr` | `sample_rate` (what the model consumes), `max_audio_seconds`, `max_audio_bytes`, `formats` (container formats the engine can decode, e.g. `["wav","flac","mp3","ogg"]`), `languages` (ISO 639-1 codes, empty = not restricted), `language_detection` (bool), `timestamps` (bool: segment timestamps), `word_timestamps` (bool), `tasks` (`["transcribe"]` or `["transcribe","translate"]`), `prompt` (bool: accepts an initial prompt), `live` (object, present when the engine serves live transcription, see "Live transcription": `incremental`, `sample_rate`, `delays_ms`, `default_delay_ms`, `max_sessions`, `max_pending_seconds`; `capabilities.operations` then also lists `transcribe_open`, `transcribe_append`, `transcribe_commit`, `transcribe_close`) |
| `separation` | `sample_rate` (what the model consumes and writes), `speakers` (number of output streams), `max_audio_seconds`, `max_audio_bytes`, `formats` (input containers the engine can decode, as for `asr`), `output_format` (`"wav"`: mono PCM16 at `sample_rate`), `window_seconds` (longest audio one model pass takes; longer audio is processed in overlapping windows of this length and stitched, so it only matters for speed and memory), `overlap_gate` (object describing the overlap verdict, see `separate`: `basis`, `frame_seconds`, `active_db`, `max_correlation`, `min_run_seconds`) |
| `tts` | `sample_rate`, `voices` (names), `voices_by_language` (object: language code to the voices of that language; may be empty when voices are not tied to a language), `default_voice`, `languages`, `max_input_chars`, `streaming` (bool), `formats` (`["wav","pcm16"]`), `speed_range` (`[min, max]`; `[1,1]` = no speed control), `instructions` (bool: accepts `instruct`), `voice_cloning` (`null`, or `{"min_seconds":N,"max_seconds":N,"max_bytes":N,"formats":[...],"reference_text":"optional"|"required"|"ignored","reference_required":bool}`) |
| `image` | `max_images` (per request, `n`), `min_side`, `max_side`, `side_multiple`, `max_pixels`, `default_width`, `default_height`, `default_steps`, `max_steps`, `guidance` (bool: `guidance` field honoured), `negative_prompt` (bool), `formats` (`["png"]`) |

The kind comes from the model folder (`config.json`, files present) or the explicit flag
`--kind auto|chat|vision|embedding|rerank|asr|tts|image|separation` (default `auto`; an explicit value wins).

### Limits the gateway enforces before touching the engine

Every limit is in `ready.model.capabilities` (and in the probe output below), so the gateway can
reject an oversize request with the HTTP status shown before it writes a file or sends a frame.
The engine checks the same limits again and answers with the error code shown.

| capability field | limit on | HTTP status | engine error code |
|---|---|---|---|
| `embedding.max_batch` | texts per `embed` call | 400 | `too_many_items` |
| `rerank.max_documents` | query-document pairs (= documents) per `rerank` call | 400 | `too_many_items` |
| `embedding.max_input_tokens`, `rerank.max_input_tokens` | tokens per item (per text, per pair); needs the tokenizer, so only the engine can check it exactly (`input_too_long`, or the item is cut when `truncate` is true) | 400 | `input_too_long` |
| `vision.max_images` | image parts per request | 400 | `too_many_images` |
| `vision.max_image_pixels` | width x height of one source image (readable from the file header) | 413 | `image_too_large` |
| `vision.max_image_bytes` | bytes of one image | 413 | `image_too_large` |
| `embedding.video.max_video_bytes` | bytes of one video file | 413 | `video_too_large` |
| `embedding.audio.max_audio_bytes` | bytes of one audio file of an embedding item | 413 | `audio_too_large` |
| `embedding.audio.max_audio_seconds` | duration of one audio of an embedding item (read from the header for wav/flac; otherwise the engine decides) | 413 | `audio_too_long` |
| `asr.max_audio_bytes` | bytes of the audio file | 413 | `audio_too_large` |
| `asr.max_audio_seconds` | duration (known from the header of wav/flac; otherwise the engine decides) | 400 | `audio_too_long` |
| `separation.max_audio_bytes` | bytes of the audio file | 413 | `audio_too_large` |
| `separation.max_audio_seconds` | duration (known from the header of wav/flac; otherwise the engine decides) | 400 | `audio_too_long` |
| `tts.max_input_chars` | characters of `text` | 400 | `input_too_long` |

### Extra command line options

```
    [--kind auto]                 see above
    [--media-dir DIR]             directory the gateway created (mode 0700) for binary payloads;
                                  required for kinds vision, asr, tts, separation and for a GGUF embedding model
                                  with a projector (exit code 2 without it)
    [--max-waiting N]             (existing) queue length for every kind
    [--max-batch 128]             embedding / rerank: items per request
    [--max-input-tokens 8192]     embedding / rerank: tokens per item
    [--max-images 8]              vision: image parts per request
    [--max-image-pixels 33177600] vision: width x height of one source image (8K UHD)
    [--max-image-bytes 20971520]  vision: file size of one image
    [--max-video-bytes 536870912] embedding with video input: file size of one video
    [--vision-max-pixels 1048576] vision: pixels an image is downscaled to before encoding
    [--vision-max-concurrency N]  vision: requests decoded together (default 4 for models checked
                                  for batching, today qwen3_vl; 1 for the others; 1 = one at a time)
    [--vision-prefill-rows 2]     vision: prompts prefilled together (fewer: the first answer sooner)
    [--vision-prefill-plain true] vision, Qwen4: multiply the small gate projections of a long prompt
                                  chunk (more than 16 tokens, one row) as a whole instead of row by
                                  row; compared with mlx-vlm's multiplication at load, off on mismatch
    [--vision-prefill-tokens auto|N] vision: prompt tokens read per prefill step. auto (default;
                                  in `load`: absent, null or "auto"): at most 2048, fewer when the
                                  working memory holds fewer (see "Automatic sizing"). A number
                                  (64-32768) is the user's and is used as given, 2048 included. A
                                  step is capped at 256 while another request decodes
    [--vision-checkpoint-tokens auto|N] vision: spacing of prefix-cache checkpoints inside a prompt.
                                  auto (default; in `load`: absent, null or "auto"): 2048; the
                                  spacing costs no working memory, the cache's byte budget bounds
                                  what the checkpoints hold. A number: 0 = only the end, otherwise
                                  8-1048576, used as given
    [--ngram-readahead true]      vision, Qwen4: read the n-gram rows of the next prompt chunk from the
                                  checkpoint files while the GPU runs the current one (one request)
    [--ngram-resident-scales auto] vision, Qwen4: auto, true or false (a bare flag is true,
                                  `--no-ngram-resident-scales` is false; in a `load` frame a boolean or
                                  the string "auto"). true keeps the n-gram table's scales and biases in
                                  memory (2.56 GB on the 35B model), false reads them from the files.
                                  auto keeps them when weights (with the scales) + the KV budget the
                                  engine would plan + working space fit under the memory limit, else
                                  reads them from the files; the decision is logged once
                                  (`ngram_resident_scales`: setting, resident, reason, scales_bytes,
                                  memory_limit_bytes)
    [--vision-dtype auto]         vision: auto (a matmul of each, measured at load), float16 or native
    [--compute-dtype auto]        text: auto (a matmul of each, measured at load), float16 or native; float16 gets its own cache directory
    [--moe-active-experts N]      text, MoE only, experimental: experts per token (default: trained)
    [--moe-rescale none]          text, MoE only, experimental: none or token-alpha (needs the fast path)
    [--vision-prefix-cache-share 0.25]  vision: share of kv_budget_bytes kept for finished prompts
                                  (0 = off); the rest bounds the rows in flight
    [--vision-image-cache-bytes 134217728]  vision: memory for encoded images (0 = off)
    [--mtp-sampling speculative]  vision, MTP head, temperature > 0: speculative (guesses drawn from
                                  the head's distribution, kept with probability min(1, p/q); the
                                  answer keeps the model's distribution) or match (the guess is the
                                  head's best token and stays only if the model draws it)
    [--mtp-seeded true]           vision, MTP head: a request with a seed and temperature > 0 uses the
                                  head too. Its guesses and their checks draw from the request's own
                                  key chain, and its choice of guessing or not ignores the clock, so
                                  the same seed, prompt and options give the same tokens in every run
                                  (in both mtp-sampling modes); false decodes seeded requests without
                                  the head. `=false` is accepted; so is `--no-mtp-seeded`
    [--no-mtp-wide-verify]        vision, Qwen4 with an MTP head: off = a guessed block at long context
                                  (from ~2000 tokens) is checked in pairs of positions, as mlx-vlm
                                  does; on (default) = all positions in one pass of the indexed
                                  attention kernel, compared with the pairs on the loaded weights
                                  at start (left off, with a warning, above 2e-2)
    [--no-qsa-prealloc-index]     vision, Qwen4: off = the indexer keys of each attention layer are
                                  copied whole at every step (mlx-vlm); on (default) = written into
                                  a buffer that grows by a quarter; outputs are identical
    [--no-fast-path-decode]       vision, Qwen4 (needs the fast path): off = the single-token step and the
                                  verify pass run mlx-vlm's own forward (router, gates, gate and up as
                                  separate kernels); on (default) = they run on the merged weights and
                                  fused MoE kernels of the prompt fast path, compared with mlx-vlm's
                                  forward for 1 to 4 positions on the loaded weights at start (left
                                  off, with a warning, above 2e-2; also left off for experts paged
                                  from disk); rounding only
    [--no-fast-path-hyper]        vision, Qwen4 (needs the fast path; independent of --fast-path-decode):
                                  off = the hyper-connections of the single-token step and the verify
                                  pass are mlx-vlm's eight small ops each; on (default) = two Metal
                                  kernels each, every one of the connections compared with mlx-vlm's
                                  ops on real text at start (all left off, with a warning naming the
                                  connection, when one differs by more than 1e-2 or fewer than half of
                                  its outputs are bit-equal); rounding only
    [--decode-eval-stride auto]   vision, Qwen4: layers between hand-offs of queued work to the GPU in
                                  a decode or verify pass (mlx-vlm: 1). auto (default) is 1 until a
                                  measurement on the real model picks a better value; any number >= 1
                                  gives the same answers
    [--no-mtp-head-prefill]       vision, MTP head: off = the head starts every answer with an empty
                                  cache; on (default) = it first reads the last 256 prompt tokens
                                  (hidden states kept from the prompt's own forward pass, only the
                                  unread end of a prompt served from the prefix cache); only the
                                  guesses change, never the answer
    [--no-mtp-cost-recovery]      vision, MTP head: off = the draft policy keeps its cost estimate for
                                  deeper guesses as measured (the behaviour of 0.2.1); on (default) =
                                  it forgets an estimate it no longer measures, so one slow pass
                                  cannot hold the draft depth at one guess until the engine restarts;
                                  only the guesses change, never the answer
    [--mtp-depth-cost per_width]  vision, MTP head: per_width (default) = the draft policy prices a pass
                                  by the width measured for it (1..4 guesses), drops samples taken
                                  under foreign load and keeps the price of a plain step fresh from
                                  the passes; legacy = one price for the first guess and one average
                                  for each further guess; only the guesses change, never the answer
    [--no-mtp-warmup]             vision, MTP head: off = the first pass of each width compiles its
                                  kernel in a request; on (default) = a verify pass of every width
                                  and the head run once on a dummy prompt when the engine is ready,
                                  with their own cache and no trace in counters or the policy
    [--no-ngram-host-ids]         vision, Qwen4 with an MTP head: off = the n-gram rows of a decode
                                  step are computed by mlx-vlm and read back from the GPU inside the
                                  first PLE layer; on (default) = they are computed on the host from
                                  the token history, compared with mlx-vlm's on the first 256 calls
                                  (every call with SILICA_NGRAM_HOST_IDS_CHECK=1) and dropped with a
                                  warning at the first difference; rounding and answers unchanged
    [--mtp-draft-vocab full]      vision, MTP head, temperature 0: full (default) = every guess
                                  multiplies the whole output matrix; short = only its first 65536
                                  token ids, the ids seen in the last 2048 context tokens and the
                                  stop tokens (the model still checks over the whole vocabulary:
                                  the answer is unchanged, the acceptance of guesses may drop)
    [--max-audio-seconds 3600]    asr, separation: duration of one request
    [--live-max-sessions N]       asr: live transcription sessions open at once (default 8 for a
                                  streaming model, 4 for the others)
    [--live-max-pending-seconds S] asr: audio of a live session the engine has not taken into the
                                  model yet before `live_backlog_exceeded` (default 60)
    [--max-audio-bytes 104857600] asr, separation: file size
    [--separation-window-bytes 1073741824]
                                  separation: working memory of one model pass; sets the window
                                  (about 14 s of audio per GiB); longer audio is separated in
                                  overlapping windows
    [--max-tts-chars 4096]        tts: characters per request
```

### Binary payloads: files, not frames

Images and audio never travel inside a JSON frame. The gateway creates a directory with mode
`0700` and passes it as `--media-dir`.

- **Input** (images, audio to transcribe or to separate): the gateway writes the bytes to a regular file in
  that directory (mode `0600`) and puts its absolute path in the request. The gateway owns the file
  and deletes it after the terminal event of the request. The engine refuses (`invalid_request`)
  any path that is not absolute or whose parent directory, **after resolving symlinks, is not
  exactly the media directory**; it opens the file with `O_NOFOLLOW` (a symlink as the last
  component fails), requires a regular, non-empty file, and never modifies or deletes it. The
  gateway is trusted; this only keeps a gateway bug from turning into an arbitrary file read.
- **Output** (speech, separated speakers): the engine creates files in the same directory with names it chooses, mode
  `0600`, and reports the paths. The gateway deletes a file after it has read it, **including
  a half-written one**: once a path has been announced (`audio_start`, or the final `audio_end`, or the `separated` frame),
  the engine never truncates, rewrites or deletes that file, whether the request ends in
  `audio_end`, `cancelled` or `error`. A file the engine created but never announced (a failure
  before `audio_start`, or while writing a non-streamed result) is removed by the engine. On
  engine exit the gateway removes the directory contents.
- Small results that must be parsed anyway (embedding vectors) are inline.

Why: the frame limit is 64 MiB and base64 inflates by a third, so a 25 MB audio upload would be
a 34 MB JSON string that has to be built, copied through the single socket, and parsed, while
`step` frames of other sequences wait behind it on the same connection (head-of-line blocking
on the one multiplexed socket). A path costs about 100 bytes, the gateway already holds the bytes
(it has to enforce the HTTP body limit and validate the format), and a local page-cache read is
free. The 0700 directory plus the engine's refusal of paths outside it keeps the engine from being
used to read arbitrary files. Embedding vectors are at most 128 x 4096 x 4 B = 2 MiB per
request, so they stay inline as base64 float32 (the gateway needs the raw floats for
`encoding_format: "base64"` anyway).

### Vision: image parts in `generate`

Vision is a `generate` (kind `chat`) whose messages contain content parts. The gateway converts
every OpenAI `image_url` part (data URL, or a URL it fetched under its own SSRF rules) into

```json
{"type": "image", "path": "/run/silica/media/9d3f.png"}
```

and sends text parts as `{"type":"text","text":"…"}` (a plain string `content` stays valid).
Image parts are legal only in `user` messages. `detail` and every other field are ignored.
The engine checks, in this order, and answers with `error` (before `accepted`):

1. the model kind is `vision` (`unsupported_modality`);
2. number of image parts in the whole request `<= max_images` (`too_many_images`);
3. file size `<= max_image_bytes` (`image_too_large`, 413);
4. the file is one of `capabilities.vision.formats` by its content, not its name
   (`unsupported_media`, 415), and decodes (`invalid_media`);
5. width x height `<= max_image_pixels`, checked from the header before decoding
   (`image_too_large`, 413).

Images are then downscaled to at most `processor_max_pixels` (aspect ratio kept) before
encoding. Everything else about `generate` is unchanged and streams as usual (`accepted`, `step`
deltas, `fin`), with these differences. Image decoding, templating and tokenizing happen when the
request leaves the queue, so errors found then (`invalid_media`, `context_length_exceeded`,
`template_error`) arrive as `error` after the request waited, and `accepted` is sent when the
first token is ready (it comes right before the first delta). `accepted.prompt_tokens` and
`usage.prompt_tokens` include the image tokens; `accepted.image_tokens` is reserved and absent.
`max_tokens` defaults to the context left, capped at 8192. The context check is an upper bound:
text tokens plus `processor_max_pixels / (patch x merge)^2` tokens per image. `tokenize` works on
text and on messages without image parts; `detokenize` works as for chat. The text side is the one of a chat model:

- `tools` are rendered by the model's chat template; assistant turns with `tool_calls` and `tool`
  turns work as for chat (arguments may be a JSON string); calls are parsed from the output and
  arrive in the closing delta (`fin:"tool_calls"`), reasoning on the `reasoning` channel.
  `ready.model.has_tool_calling` and `has_thinking` say what the model can do. Tools and images
  combine freely in one request.
- `response_format` (`json_object`, `json_schema`), `grammar` (`lark`, `regex`) and forced
  `tool_choice` (`required` or a function) are enforced by the same token-mask engine as for chat
  and are announced in `capabilities.structured_output`. Without llguidance (or a
  `tokenizer.json`) the list is absent and such a request gets `unsupported_feature`. A grammar
  that cannot be followed ends the request with `fin:"error"` and `err.code:"internal"`.
- `kind:"completion"` takes a text-only `prompt` (string or token ids) and no `tools`; `echo`
  works, `grammar` and `response_format` apply, no template and no marker parsing.

Not supported for the vision kind: `logprobs`/`top_logprobs`, `echo` and `continue_final_message`
on chat, image parts in a completion (each answered with `unsupported_feature`, 400); prefix
caching does not apply (`cached_tokens` is `0`).

Several requests decode together when `ready.capabilities.max_concurrency` is above `1`: each
joins the running batch as soon as there is room, with its own stop strings, tool-call parser,
grammar and cancellation. Requests with the same sampling settings share a batch; one with
another temperature/top_p/top_k/min_p, or a `seed` with `temperature` above 0, decodes in a batch
of its own, and the batches take turns. `ready.model.kv_bytes_per_token` is the cache one token of
a row costs, and a request waits in the queue (it is not refused) while the rows in flight, padded
to the longest, would exceed `ready.limits.kv_budget_bytes`; a request alone always runs. At
`max_concurrency` `1` (and for models not checked for batching) requests run one at a time in
arrival order (`priority` is honoured).

Repeated work is not redone. An image already encoded (same pixels) is not encoded again, and a
request that starts like an earlier one (same images, same leading text, including a finished
turn's prompt and reply) restores that part of the cache and prefills only the rest, so the next
turn of a conversation about one image answers in tens of milliseconds. The prefix cache takes
`--vision-prefix-cache-share` of `kv_budget_bytes`; admission uses the remainder. Using it
changes the arithmetic of the prefill, so a request that hits it can differ from the same request
run cold in a token or two after a near tie; `--vision-prefix-cache-share 0` makes every request
independent of what ran before. A request's output at temperature 0 equals what it gives
alone when it runs alone; next to other rows it can differ in a token or two after a near tie,
because the batch changes the shapes of the arithmetic. A failure inside a batch fails every row
in it with `internal`.

### `embed`

```json
{"op":"embed","id":"e1","input":["query text","another"],"dimensions":256,
 "instruction":"Given a web search query, retrieve relevant passages","truncate":false}
```

| field | type | notes |
|---|---|---|
| `input` | string[] | 1..`max_batch` non-empty strings (`invalid_request` for empty list/string, `too_many_items` above the batch). Exactly one of `input` and `items` is sent |
| `items` | object[] | multimodal request (only for models whose `embedding.inputs` has more than `"text"`; any other model answers `unsupported_feature`): 1..`max_batch` items, each `{"parts":[{"type":"text","text":"…"},{"type":"image","path":"/run/silica/media/9d3f.png"}],"system":"…"}`; `parts` is non-empty and ordered, `system` is optional text. A part is `text`, `image`, `audio` or `video` (the last three carry a `path`); an item holds text and at most one kind of medium: images (up to `image.max_images`), or one `audio`, or one `video` (`unsupported_feature` for a mix or for a second audio or video). One item gives one vector, order preserved. Paths follow the media rules below |
| `dimensions` | int | optional; truncate each vector to its first N components, then renormalise to unit length; `min_dimensions <= N <= dimensions` (and, with `matryoshka_dimensions`, a member of it) else `invalid_request` |
| `instruction` | string | optional; applied to **every** item of the request as `Instruct: {instruction}\nQuery:{text}` (the model's documented query format). Documents are embedded without it, so send queries and documents as separate requests. Error if the model does not take instructions (`unsupported_feature`) |
| `truncate` | bool | default `false`: an item longer than `max_input_tokens` is `input_too_long`; `true` cuts it to `max_input_tokens` (the end-of-text token is kept) |

Reply (one frame):

```json
{"ev":"embeddings","id":"e1","count":2,"dimensions":256,"encoding":"float32le_base64",
 "data":"<base64 of count x dimensions little-endian float32, row-major, input order>",
 "usage":{"prompt_tokens":23},"timing":{"queue_ms":0.4,"compute_ms":18.2}}
```

Vectors have unit L2 norm. `prompt_tokens` counts every token the model saw (instruction and
end-of-text token included, truncation applied, image tokens included).

#### Multimodal items (`items`)

Images travel as files exactly as for vision (see "Binary payloads"): the gateway has already sniffed
them and checked `embedding.image` limits. The engine checks again, in this order, per image:
file size `<= image.max_image_bytes` (`image_too_large`, 413), the content is one of `image.formats`
(`unsupported_media`, 415) and decodes (`invalid_media`), width x height `<= image.max_image_pixels`
(`image_too_large`, 413); more than `image.max_images` image parts in one item is `too_many_images`.
A model without `"image"` in `embedding.inputs` answers `unsupported_feature` to any `items` request
(and `instruction` is `unsupported_feature` when `embedding.instruction` is false). An `audio` or `video`
part for a model whose `inputs` lacks that kind is `unsupported_feature`. For audio the engine checks, per
file: size `<= audio.max_audio_bytes` (`audio_too_large`, 413), the container is one of `audio.formats`
(`unsupported_media`, 415) and decodes (`invalid_media`), duration `<= audio.max_audio_seconds`
(`audio_too_long`, 413; a longer file is refused, never cut). For video: size `<= video.max_video_bytes`
(`video_too_large`, 413), container in `video.formats` (`unsupported_media`, 415), decodes with at least one
frame (`invalid_media`). The gateway has sniffed the container and checked the sizes (and the duration of
wav/flac) before it wrote the file; it writes `audio` and `video` files like images, with the extension of the
sniffed container.

How an item becomes the model input is the engine's business and is fixed per model family (for
WeMM-Embedding-Omni below). A text-only item in `items` gives the same vector as the same string in
`input`. `truncate` cuts only a text-only item (an item with images is never cut: it is `input_too_long`
when it exceeds `max_input_tokens`). `dimensions` and `usage` behave as above.

### Embeddings on GGUF weights (llama.cpp backend)

A folder with no `config.json` and a `.gguf` model file whose header carries a pooling type
(`<architecture>.pooling_type` of 1 mean, 2 cls or 3 last) is an `embedding` model served by
**llama.cpp**, in the same way as GGUF chat (see "Chat on GGUF weights"): the engine runs
`llama-server --embedding` as a child on a private Unix socket and translates `embed` into HTTP
calls. A `mmproj*.gguf` next to the weights is passed as `--mmproj` and enables image inputs. The
kind is `embedding` by the usual detection (`--kind embedding`, the folder name, or the pooling
type in the header). Options in the table above apply: `--max-batch`, `--max-input-tokens` (the
context of one request; the slot count is `4`), `--max-image-pixels`, `--max-image-bytes`,
`--max-images`, `--llama-server`; `--media-dir` is required for a model with a projector. The
server is given one token more than `--max-input-tokens` per slot, because llama-server refuses a
prompt that fills its slot to the last token; `max_input_tokens` is therefore exact.

| aspect | behaviour |
|---|---|
| `ready` | `kind:"embedding"`, `capabilities.backend:"llama.cpp"`, `device:"gpu"`, `backend_version`, `max_concurrency` = slots (4); `embedding.dimensions` is the header's `embedding_length`; `instruction:false`; `inputs:["text"]` or `["text","image"]` (a projector is present); `image.formats` is `png`, `jpeg`, `webp`, `gif`, `bmp`; llama.cpp cannot read webp, so the engine re-encodes it as PNG with Pillow, which a model with a projector therefore requires (a missing Pillow is `supported:false` in the probe and exit code 2 at start) |
| pooling | `llama-server --embedding --pooling <last|mean|cls> --embd-normalize -1` returns the raw pooled hidden state; the engine then applies the family's pooling policy and Matryoshka truncation |
| families | one table (`silica_engine/llamacpp/embedding.py`) keyed by header values: `general.basename` starting with `WeMM-Embedding-Omni` (or the key `wemm.embedding_token_id`) is WeMM-Embedding-Omni: `matryoshka_dimensions` `[64,128,256,512,1024]`, image token budget `--image-min-tokens 64 --image-max-tokens 8192`, policy `bf16_full_then_fp32_mrl`. Any other pooled GGUF: `dimensions` = `embedding_length`, `min_dimensions` 1, policy `fp32_prefix`, no image inputs |
| policy `bf16_full_then_fp32_mrl` | the hidden state is rounded to bfloat16 and L2-normalised, then (for `dimensions`) cut to its prefix and L2-normalised again; `fp32_prefix`: cut the float32 state to its prefix, then normalise |
| prompt (WeMM) | the user turn of ChatML, `<|im_start|>user\n{content}<|im_end|>` (`<|im_start|>user` without the newline when the item has an image, as the reference tokenizer drops it before a medium); llama-server appends the `<embedding>` token (id from `wemm.embedding_token_id`) and pools it. `content`: a text-only item is its text parts joined by a newline, trimmed; an item with images writes each image as llama.cpp's media marker (which llama.cpp expands to `<|vision_start|>` + image tokens + `<|vision_end|>`) and its text parts trimmed, in order, with nothing between them. `system` becomes a leading `<|im_start|>system\n{system}<|im_end|>\n` |
| images | each image file is read from the media directory and sent with the prompt as `multimodal_data`; images are decoded by llama.cpp with the model's visual token budget (min 64, max 8192 tokens), so `prompt_tokens` includes them |
| errors | a request longer than `max_input_tokens` is `input_too_long`; llama-server failing or unreachable is a request error (`internal`) and a dead server ends the engine with `fatal`, as for chat |
| probe | `capabilities` as `ready`; `scratch_bytes` as in the formula table below |

### Embeddings on MLX: WeMM-Embedding-Omni (native)

A folder whose `config.json` lists the architecture `WeMMEmbeddingOmniModel` (safetensors weights of
`tencent/WeMM-Embedding-Omni-0.9B`) is an `embedding` model run by the engine itself, in MLX, with no
child process. It takes text, images (documents, scans), audio and video in one vector space. A GGUF
folder of the same model keeps using the llama.cpp backend above, which has no audio and video.

| aspect | behaviour |
|---|---|
| `ready` | `kind:"embedding"`, `capabilities.backend:"mlx"`, `device:"gpu"`, `max_concurrency` 1; `embedding.dimensions` 1024, `min_dimensions` 64, `matryoshka_dimensions` `[64,128,256,512,1024]`, `instruction:false`; `inputs` is `text` plus every medium whose decoder imports: `image` needs Pillow (extra `vision`), `audio` needs PyAV, `video` needs both (PyAV is installed by the `ctranslate2` extra); `audio.formats` `wav flac ogg mp3 m4a webm`, `video.formats` `mp4 webm avi`; `max_audio_seconds` is the smaller of `--max-audio-seconds` and 360 (12 windows of 30 s) |
| towers | text: the Qwen3.5 hybrid trunk (24 layers, GatedDeltaNet and full attention, mrope), run in float16 on a twin of the bfloat16 weights and through the fused fast path (`fastpath/`) whose equivalence self-check must pass; vision: 12-layer ViT, patch 16, merge 2; audio: a 12-layer Whisper encoder over 30 s windows (16 kHz, 80 mel bins) and a Q-Former that gives 150 tokens per window. The vision and audio towers run in float16 and fall back to float32 if a float16 pass is not finite |
| pooling | the last token (`<embedding>`), rounded to bfloat16, cut to `dimensions`, L2-normalised in float32 (the checkpoint's policy `bf16_prefix`; vectors are exactly unit length) |
| prompt | the user turn of ChatML, tokenized as one string like the reference processor does: `<|im_start|>user\n{content}<|im_end|>\n<embedding>`; the tokenizer's left-stripping of the special tokens drops every newline that precedes a special token, so the ids are `<|im_start|>user`, `\n`, content, `<|im_end|>`, `<embedding>`, and a content that starts with a medium has no `\n` after `user` either. Text-only: the text parts joined by a newline, trimmed. Media: parts in order with text trimmed and nothing between them. Image: `<|vision_start|>` + one `<|image_pad|>` per merged patch + `<|vision_end|>`; video: frames at 1 fps (at most `max_frames`, spread evenly when there are more), two frames per temporal step, each step `<t seconds>` + vision tokens; audio: `<|audio_start|>` + 25 tokens per 5 s group + `<|audio_end|>`, with `<t seconds>` marks when audio is the only medium. `system` becomes a leading `<|im_start|>system\n{system}<|im_end|>\n` |
| limits | `max_input_tokens` applies to the whole sequence, media included; only a text-only item can be cut by `truncate`. Images are resized to 64..8192 tokens; a video frame to 4..256 tokens. An input that smuggles a reserved placeholder token in its text is `invalid_request` |
| batching | the engine merges every queued `embed` request (`MergePolicy`), packs the items by length into batches of at most 16384 tokens and runs the vision and audio towers once per batch over all its media; text, image, audio and video items share a batch |
| not implemented | the joint video-and-soundtrack input (`video_audio` of the reference): a `video` part is embedded from its frames only |
| probe | `capabilities` as `ready`; `scratch_bytes` = `16384 x (4 x hidden + 2 x intermediate) x 2 B` + the larger of the vision pass (32768 patches) and the audio pass (8 windows) working set + 256 MiB |

### `rerank`

```json
{"op":"rerank","id":"r1","query":"capital of France","documents":["Paris is …","Berlin is …"],
 "instruction":"Given a web search query, retrieve relevant passages that answer the query"}
```

`query` non-empty; `documents` 1..`max_documents` non-empty strings; `instruction` optional (the
model's default task text when absent); `truncate` as for `embed`. Reply:

```json
{"ev":"scores","id":"r1","scores":[0.9987,0.0021],"usage":{"prompt_tokens":96},
 "timing":{"queue_ms":0.2,"compute_ms":31.0}}
```

`scores[i]` belongs to `documents[i]`, is a probability in `[0,1]` (softmax of the model's
"yes" and "no" logits, "yes" being relevant), and is *not* sorted. Sorting, `top_n` and
`return_documents` are the gateway's job.

### `transcribe`

```json
{"op":"transcribe","id":"a1","path":"/run/silica/media/77c1.wav","language":"sr","task":"transcribe",
 "prompt":"Beograd, Novi Sad","timestamps":true,"word_timestamps":false}
```

| field | type | notes |
|---|---|---|
| `path` | string | file in the media directory; any container in `capabilities.asr.formats` (else `unsupported_media`, 415); the engine downmixes to mono and resamples itself |
| `language` | string | optional ISO 639-1 hint. When `languages` is non-empty and the code is not in it: `unsupported_language`. Models with `language_detection` detect the language when it is omitted; Parakeet v3 detects always and uses the hint only for validation; its transcript then carries the declared language (the hint, else the model's only language, else `null`), never a detected one |
| `task` | string | `"transcribe"` (default) or `"translate"` (speech to English text); `translate` needs it in `capabilities.asr.tasks`, else `unsupported_feature` |
| `prompt` | string | optional initial prompt (vocabulary, names, style) fed to the decoder; needs `capabilities.asr.prompt`, else `unsupported_feature`; at most 1000 characters |
| `timestamps` | bool | default `false`; `true` adds `segments` (`unsupported_feature` when `capabilities.asr.timestamps` is false) |
| `word_timestamps` | bool | default `false`; `true` also fills `words` of every segment and implies `timestamps` (`unsupported_feature` when `capabilities.asr.word_timestamps` is false) |

Errors: `audio_too_large` (413, bytes), `audio_too_long` (400, seconds, from the decoded
length), `invalid_media` (undecodable or zero-length audio). Reply:

```json
{"ev":"transcript","id":"a1","text":"Hello world.","language":"en","duration_s":3.52,
 "segments":[{"start":0.0,"end":3.4,"text":"Hello world.",
              "words":[{"start":0.0,"end":0.6,"text":"Hello"},{"start":0.7,"end":1.3,"text":"world."}]}],
 "timing":{"queue_ms":1.0,"compute_ms":210.4}}
```

`language` is `null` when the model does not report it; `segments` is `[]` unless requested;
`words` is `null` unless `word_timestamps` was true. A word's `text` carries no leading space.
The transcript is not streamed (see "Live transcription" for audio that is still arriving). All ASR backends (MLX Parakeet and Whisper, whisper.cpp,
CTranslate2) answer with this one frame; options a backend cannot honour are rejected with
`unsupported_feature` before any work starts, never silently ignored. Cancellation point: between
30 s windows (whisper-class) or 60 s chunks (Parakeet).

### Live transcription (`transcribe_open`, `transcribe_append`, `transcribe_commit`, `transcribe_close`)

`transcribe` reads a finished file. A **live session** reads audio that is still being spoken: the
gateway opens a session, appends audio as it arrives, and gets text back while the speaker is
still talking. An `asr` engine announces the operation with `capabilities.asr.live` and the four
op names in `capabilities.operations` (see the table above); any other kind answers the ops with
`unsupported_modality`. The session `id` is the request id: it must differ from every other open
request and session of the engine, and all later frames of the session carry it.

```json
"asr": { "...": "...", "live": {
  "incremental": true, "sample_rate": 16000, "delays_ms": [80, 320, 560, 1120],
  "default_delay_ms": 1120, "max_sessions": 8, "max_pending_seconds": 60.0 } }
```

| `asr.live` field | meaning |
|---|---|
| `incremental` | `true`: the model takes audio as it comes (Nemotron streaming checkpoints) and its text is final as soon as it is sent. `false`: the engine re-reads the growing turn with the model's batch decoder every half second or more and sends the text two passes later still agree on (Parakeet, Whisper in every backend, a Nemotron checkpoint of the buffered layout). The wire is the same; only the delay, the cost and `revised` (below) differ |
| `sample_rate` | the only accepted `transcribe_open.sample_rate`; today 16000 for every model. Audio is mono PCM16 little-endian at that rate; the gateway does not resample and refuses another rate with `unsupported_sample_rate` |
| `delays_ms` | the values `transcribe_open.delay_ms` may take, empty when the delay is not selectable (`incremental:false`). A streaming checkpoint offers one delay per right context it was trained with: `(right_context + 1) x 80 ms` |
| `default_delay_ms` | the delay used when `delay_ms` is absent, and, when `delays_ms` is empty, the nominal delay (re-transcription: the text trails the audio by about 1.5 s and the first words come 2 to 5 s in) |
| `max_sessions` | sessions open at once (`--live-max-sessions`); derived from the model: 8 for a streaming model, 4 otherwise |
| `max_pending_seconds` | audio a session may hold that the engine has not taken into the model yet (`--live-max-pending-seconds`, default 60: twice the 30 s a client may replay in one burst). More is `live_backlog_exceeded` |

**Ops** (gateway to engine). `transcribe_open` is queued and admitted like any request; the other
three are handled as soon as the engine reads them, in order, and are never refused for memory.

```json
{"op":"transcribe_open","id":"s1","sample_rate":16000,"language":"en","delay_ms":1120}
{"op":"transcribe_append","id":"s1","seq":0,"audio":"<base64 PCM16le>"}
{"op":"transcribe_commit","id":"s1","turn":0}
{"op":"transcribe_close","id":"s1"}
```

| op | field | type | notes |
|---|---|---|---|
| `transcribe_open` | `sample_rate` | int, required | must equal `asr.live.sample_rate`, else `unsupported_sample_rate` (400), whose message names the supported rate |
| | `language` | string or null | optional ISO 639-1 code or BCP-47 tag (the region is ignored); absent, `null` and `"auto"` ask for detection where the model has it (`capabilities.asr.language_detection`; Parakeet detects always and uses the hint only for validation). A language outside `capabilities.asr.languages`: `unsupported_language` |
| | `delay_ms` | int or null | latency preference: one of `delays_ms`, else `unsupported_feature` (when `delays_ms` is empty any value is refused: the model has no delay to choose); absent: `default_delay_ms`. A longer delay is more accurate on real speech and cheaper, the first words come later (Nemotron 3.5 0.6B, measured: 320 ms costs 0.12 to 0.14 of the engine per second of audio and the first word comes about 0.5 s after the speaker starts, 560 ms 0.08 and 0.6 s, 1120 ms 0.05 and 1.2 s; the text of 320 ms differs from the 1120 ms text by a word error rate of 0.49 on LibriSpeech clips, that of 560 ms by 0.37) |
| `transcribe_append` | `seq` | uint | 0 for the first append of the session, then +1 for each. A gap or a repeat is a protocol error |
| | `audio` | string | base64 (RFC 4648, with padding) of mono PCM16 little-endian samples; a whole number of samples (an even number of bytes); may be empty (the `seq` is still used). The frame limit (64 MiB) is the only limit on its size; 20 ms to 1 s per frame is usual |
| `transcribe_commit` | `turn` | uint | 0 for the first commit, then +1 for each. Ends the current turn: all audio appended after the previous commit (or the open) and before this one belongs to it. A commit with no audio makes an empty turn |
| `transcribe_close` | | | no more input. Every committed turn is finished first, then the session ends with `transcript_end`. Audio appended after the last commit belongs to no turn: it is dropped and its length reported in `uncommitted_audio_seconds`, so a client commits before it closes |

`{"op":"cancel","id":"s1"}` ends the session at once (below).

**Events** (engine to gateway):

```json
{"ev":"transcript_ready","id":"s1","sample_rate":16000,"delay_ms":1120,"incremental":true,"max_pending_seconds":60.0}
{"ev":"transcript_delta","id":"s1","turn":0,"text":"The committee"}
{"ev":"transcript_delta","id":"s1","turn":0,"text":" postponed the budget"}
{"ev":"transcript_turn","id":"s1","turn":0,"text":"The committee postponed the budget meeting.","language":"en","duration_s":5.69,"usage":{"audio_seconds":5.69},"revised":false}
{"ev":"transcript_end","id":"s1","turns":1,"usage":{"audio_seconds":5.69},"timing":{"queue_ms":0.1,"compute_ms":412.7},"uncommitted_audio_seconds":0.0}
```

| event | field | notes |
|---|---|---|
| `transcript_ready` | `sample_rate`, `delay_ms`, `incremental`, `max_pending_seconds` | sent once, after the open was admitted and the model session exists; `delay_ms` is the delay in force (the requested one, else `default_delay_ms`). The gateway may append before it arrives |
| `transcript_delta` | `turn`, `text` | text added to the turn: append-only and never revised. The deltas of a turn, concatenated verbatim in arrival order (a delta usually starts with a space; do not trim or insert separators), are the text of the turn so far. Empty deltas are not sent. A delta carries no timing |
| `transcript_turn` | `turn`, `text`, `language`, `duration_s`, `usage.audio_seconds`, `revised` | exactly one per `transcribe_commit`, in commit order, also for an empty or silent turn (`text:""`, `duration_s:0.0` when nothing was appended). `text` is the full final text of the turn and is **authoritative**: a client replaces what it accumulated from the deltas with it. `revised:false` (always, for `incremental:true`): `text` equals the concatenated deltas exactly (the engine sends a last delta first when the final text extends them). `revised:true` (re-transcription only, rare): the last pass contradicted text already sent, `text` does not begin with it, and the client must replace it. `language` is the language given at open, else the one the model reports for the turn (ISO 639-1; a streaming Nemotron reports it in `auto` mode, Whisper detects it), else `null`. `duration_s` is the audio of the turn, `usage.audio_seconds` the same for billing |
| `transcript_end` | `turns`, `usage.audio_seconds`, `timing`, `uncommitted_audio_seconds` | terminal event of a session that was closed. `turns` is the number of `transcript_turn` events, `usage.audio_seconds` the sum of their audio, `timing.queue_ms` how long the open waited, `timing.compute_ms` the engine-thread time spent on the session |

A session ends with exactly one terminal frame: `transcript_end`, `error` or `cancelled`. The
frames of one session arrive in this order: `transcript_ready`; then, per turn, its `transcript_delta`
events and its `transcript_turn`, turns in commit order (a turn's deltas come after every event of
the previous turn and before its own `transcript_turn`); then the terminal frame. Frames of different
sessions interleave freely.

**Ordering rules and errors.** A violation, or any other error, ends the session: the engine
releases it and sends one `error` frame (terminal, after every event that preceded it). Frames
the client sent before it saw the error are ignored while the session is still being ended; after
that the id is unknown and each late frame is answered with `unknown_session`, which the gateway
should ignore for an id whose terminal frame it has already seen.

| code | status | when |
|---|---|---|
| `unsupported_sample_rate` | 400 | `transcribe_open.sample_rate` is not `asr.live.sample_rate` |
| `unsupported_feature` | 400 | `delay_ms` not in `delays_ms`; the engine was started without live support |
| `unsupported_language` | 400 | language outside `capabilities.asr.languages` |
| `invalid_request` | 400 | the id is already open; `audio` is not base64 or not whole PCM16 samples; a frame whose fields are missing or of the wrong type, or with a negative `seq` or `turn` (rejected by the frame decoder before the session sees it, see below) |
| `overloaded` | 503 | `max_sessions` are open, or the engine is at its memory ceiling (retry shortly) |
| `live_protocol_error` | 400 | `seq` is not the next number (gap or repeat), `turn` is not the next number, or an op arrives after `transcribe_close` |
| `live_backlog_exceeded` | 429 | `max_pending_seconds` of audio wait to be taken into the model. The engine never drops audio silently and never runs out of memory for it: the session fails |
| `unknown_session` | 404 | `append`, `commit` or `close` for an id that is not open (never opened, already ended, or cancelled) |
| `internal` | 500 | the model failed; only that session ends |

A frame the decoder rejects is answered with `invalid_request` carrying its `id` and is not applied; it does not end the session by itself, but the `seq` or `turn` it carried is never seen, so the next append or commit of that session fails with `live_protocol_error`.

**Cancellation.** `cancel` for a session that is queued or running answers `cancelled` (terminal;
no `transcript_end`); turns not yet answered are dropped and nothing is sent afterwards. A
running session stops at its next slice boundary (below), at most about 50 ms of engine time later;
a re-transcription pass in progress is interrupted at the backend's own checkpoint.

**Scheduling.** The engine thread alternates, per turn of its loop, between *one queued request*
and *one slice of one session*, and the sessions take their slices in round robin:

- a slice is the work one session may do before another session or a queued request gets the thread:
  it ends after about 50 ms of engine time, or when the session has nothing left to do. A streaming
  model's step is a few milliseconds and a re-transcription pass tens, so a slice is one to a
  handful of them;
- a queued batch `transcribe` therefore waits for at most one slice (plus the requests ahead of it in
  the queue), and a session waits for at most one batch request between two of its slices: neither
  can starve the other. A batch request that has started runs to its end (Parakeet reads 60 s of
  audio in 0.43 s, so a 10-minute file holds the sessions for about 4 s; Whisper is slower): keep
  long batch transcription off an engine whose live latency matters;
- `transcribe_append`, `transcribe_commit`, `transcribe_close` and `cancel` wake the engine thread
  at once; a session that waits for audio costs no CPU, and the thread sleeps while no session has
  work;
- turns are processed strictly in commit order; audio after a commit is held until the turn before
  it is finished (a client may burst up to 30 s of replay audio and keep sending: the engine keeps
  up to `max_pending_seconds` in front of the model, whose own input queue holds 30 s);
- re-transcription spaces the passes of a session by the measured time of the last pass divided by
  half of the engine's time shared among the open sessions (never closer than 0.5 s of audio), and
  reads at most the window a pass can cover in 0.25 s (10 to 30 s of audio; the head of a longer
  turn is dropped after its words were sent). Streaming and re-transcribing sessions are scheduled
  alike.

The memory of a session (pending audio, model state) is part of `scratch_bytes` in the probe:
`max_sessions x (max_pending_seconds x sample_rate x 2 B + 16 MiB)` for a streaming model; for
re-transcription the 16 MiB is replaced by two 30 s float32 windows. `stats.modality`
counts every `transcript_turn` in `items_total` and its audio in `audio_in_seconds_total`.

### `separate`

Splits a recording in which several people talk at once into one stream per speaker (kind
`separation`; the validated model is SepFormer `whamr16k`: 2 speakers, 16 kHz). The reply carries
the files **and** an answer to "did two voices really speak at the same time?", because this kind
of model leaves speech that is not overlapped as it is: on a recording where the speakers take
turns, both output streams hold both voices. Read `overlap.detected` before using the streams as
"speaker 1" and "speaker 2".

```json
{"op":"separate","id":"p1","path":"/run/silica/media/77c1.wav","speakers":2}
```

| field | type | notes |
|---|---|---|
| `path` | string | file in the media directory; any container in `capabilities.separation.formats` (else `unsupported_media`, 415); the engine downmixes to mono and resamples to `capabilities.separation.sample_rate` itself |
| `speakers` | int | optional; the number of speakers the caller expects. It must equal `capabilities.separation.speakers`, else `unsupported_feature` (400). Omitted: the model's number |

Errors: `audio_too_large` (413, bytes), `audio_too_long` (400, seconds, from the decoded length),
`invalid_media` (undecodable or zero-length audio), `unsupported_media`, `unsupported_feature`.
Reply, one terminal frame:

```json
{"ev":"separated","id":"p1",
 "sources":[
   {"speaker":0,"path":"/run/silica/media/5e0c1f.wav","samples":90986,"bytes":182016,"rms":0.0975,"active_seconds":5.5},
   {"speaker":1,"path":"/run/silica/media/b21d93.wav","samples":90986,"bytes":182016,"rms":0.0981,"active_seconds":5.5}],
 "sample_rate":16000,"format":"wav","duration_s":5.687,"gain":0.0872,
 "overlap":{"detected":true,"basis":"stream_correlation","segments":[{"start":0.0,"end":5.5}],
            "overlap_seconds":5.5,"both_active_seconds":5.5,"median_correlation":0.011},
 "usage":{"audio_seconds":5.687},
 "timing":{"queue_ms":1.0,"compute_ms":280.1}}
```

| field | type | notes |
|---|---|---|
| `sources` | array | one entry per speaker, `speaker` = `0..speakers-1`; the order is the model's, not a person's identity (it is consistent over the whole file: windows of a long recording are matched to each other) |
| `sources[].path` | string | WAV file in the media directory: mono, PCM16 little-endian, `sample_rate` Hz, exactly `duration_s` long; the gateway owns it from this frame on and deletes it after reading |
| `sources[].samples`, `.bytes` | int | samples in the file; file size in bytes |
| `sources[].rms` | float | RMS of the written stream, linear, full scale = 1.0 (as in the file, after `gain`) |
| `sources[].active_seconds` | float | seconds in which this stream carries speech: frames whose RMS is within `overlap_gate.active_db` of the louder stream's RMS over the whole file |
| `sample_rate` | int | Hz of the files, equals `capabilities.separation.sample_rate` |
| `format` | string | `"wav"` |
| `duration_s` | float | length of the decoded input and of each file |
| `gain` | float | the one linear gain applied to all streams. The model's output level is arbitrary (its training loss ignores scale; raw outputs are about 8 times louder than the input), so the engine scales both streams together until their sum is as loud (RMS) as the input, which keeps the speakers' levels relative to each other, and lowers it further if a peak would clip PCM16 (ceiling 0.99). No per-stream peak normalisation is applied |
| `overlap` | object | the overlap gate, below |
| `usage.audio_seconds` | float | seconds of audio processed (= `duration_s`), for billing |
| `timing` | object | `queue_ms`, `compute_ms`, as for the other ops |

**The overlap gate** (`overlap`). The engine measures the normalised correlation of the two
streams over 0.5 s frames (hop 0.25 s), counting only frames in which both streams are active; it
takes the median over the neighbouring frames (1 s either side); a stretch of at least
`min_run_seconds` (2.5 s) below `max_correlation` (0.15) is a segment of overlap. Two different
voices spoken together come out nearly uncorrelated; the same voice in both streams (speakers
taking turns, or one speaker alone) does not.

| field | type | notes |
|---|---|---|
| `detected` | bool or null | the verdict: `true` when at least one segment was found. `null` when there is nothing to judge (audio shorter than one 0.5 s frame, or silence). The gateway should treat `false` as "the streams are not two separate speakers" and `null` as "unknown" |
| `basis` | string | the measured quantity: `"stream_correlation"` |
| `segments` | array | `{start,end}` in seconds, the stretches of overlap, ascending and not overlapping; `[]` when none |
| `overlap_seconds` | float | total length of `segments` |
| `both_active_seconds` | float | seconds in which both streams were active (the denominator for judging how much of the speech was overlapped) |
| `median_correlation` | float or null | median of the absolute correlation over all frames in which both streams were active (`null` when there were none): the raw statistic, for callers that want their own threshold |

Calibration and limits of the verdict (measured on 36 clips of the benchmark set; thresholds are
named constants in `modalities/separation_gate.py`): the longest run below the threshold was 3.75 s
or more on each of 24 fully overlapped mixtures, 3.25 to 3.5 s on 4 partly overlapped ones, at most
2.0 s on 4 sequential (no overlap) controls and at most 1.0 s on 4 single voices; the median
correlation was 0.01 to 0.09 on the fully overlapped, 0.28 to 0.51 on the sequential and 0.06 to 0.45 on
the single voices. The set is small (read and synthetic speech, not conversational calls), so
treat the verdict as a strong hint, not proof: an overlap shorter than `min_run_seconds` (a
backchannel) is not reported, and on very long recordings of pure turn-taking an isolated run of
2.5 s or more may be reported by mistake. The raw numbers are always returned beside it.

Long audio is processed in overlapping windows of `window_seconds` (2 s overlap, speaker order
matched between windows by correlation, cross-faded); the result has the length of the input. The
reply is not streamed. Cancellation point: between windows; files are written after the last
window, so a cancelled request leaves nothing behind (a file written before a cancel that arrives
while writing is deleted by the engine).

### `speak`

```json
{"op":"speak","id":"s1","text":"Hello there.","voice":"af_heart","speed":1.0,
 "language":"en","stream":false,"format":"wav"}
```

| field | type | notes |
|---|---|---|
| `text` | string | non-empty after trimming, `<= max_input_chars` (`invalid_request` / `input_too_long`) |
| `voice` | string | optional, one of `capabilities.tts.voices` (else `unknown_voice`, 400); default `default_voice` |
| `speed` | float | optional, within `speed_range`, default `1.0` |
| `language` | string | optional; default derived from the voice; unsupported: `unsupported_language` |
| `stream` | bool | default `false` |
| `format` | string | `wav` (default) or `pcm16`; with `stream:true` only `pcm16` is allowed |
| `instruct` | string | optional style or voice description ("calm, low voice"); needs `capabilities.tts.instructions`, else `unsupported_feature`; at most 500 characters |
| `reference_audio` | string | optional voice-cloning sample: absolute path of a file in the media directory (same rules as `transcribe.path`: the gateway writes and deletes it, the engine never modifies it); needs `capabilities.tts.voice_cloning`, else `unsupported_feature`; duration and size within its limits (`audio_too_long`, `audio_too_large`), format in its `formats` (`unsupported_media`), undecodable or shorter than `min_seconds`: `invalid_media` |
| `reference_text` | string | optional transcript of the sample; used when `voice_cloning.reference_text` is `optional` or `required` (missing while required: `invalid_request`), ignored when `ignored` |

`reference_audio` replaces `voice`: a request carries one or the other (both: `invalid_request`),
unless `voice_cloning.reference_required` is true (then every request must carry `reference_audio`: `invalid_request` otherwise). Reusing a cloned voice: the **gateway keeps the
sample** and sends the same `reference_audio` again; the engine keeps the derived speaker
conditioning of the last 8 distinct samples (keyed by a hash of the file content) and skips the
analysis for a repeated sample, so a "stored voice" costs the gateway one file and the engine no
new op. An `error` carries no partial result. Models without cloning (Kokoro) simply have
`voice_cloning: null`.

Audio is mono, signed 16-bit little-endian PCM at `capabilities.tts.sample_rate`. Non-streaming
reply, one frame:

```json
{"ev":"audio_end","id":"s1","path":"/run/silica/media/f03a….wav","format":"wav","sample_rate":24000,
 "samples":57600,"bytes":115244,"duration_s":2.4,"chars":12,
 "timing":{"queue_ms":0.3,"compute_ms":410.0},"rtf":0.17}
```

`wav` is a complete RIFF/WAVE file with a correct header (44 bytes + data); `pcm16` is the
bare samples. `rtf` = compute time / audio duration. With `stream:true` the engine first sends

```json
{"ev":"audio_start","id":"s1","path":"/run/silica/media/f03a….pcm","sample_rate":24000,
 "channels":1,"sample_format":"pcm_s16le"}
```

and then one `audio_chunk` per synthesised piece, sent as soon as it is decoded. Text is cut into sentences (the first one at a clause mark within 90 characters when it is longer, so the first audio comes early; a sentence over 300 characters is cut at clause marks, then spaces). Qwen3-TTS additionally hands over each sentence in windows of 0.5 s of audio while the codec decodes it; Kokoro, Chatterbox and KugelAudio deliver one chunk per sentence. `audio_start` is sent before synthesis begins, and cancel is honoured between chunks. The non-streamed file is the concatenation of the same pieces

```json
{"ev":"audio_chunk","id":"s1","seq":0,"offset":0,"length":48000,"samples":24000}
```

meaning: bytes `[offset, offset+length)` of the file are final and may be read now (the file
is only ever appended to). The sequence ends with `audio_end` (`path` = same file, `format`
`pcm16`, totals). A gateway that wants a streamed WAV writes its own header with unknown
length. Any other format (mp3, opus, aac, flac) is not produced by the engine.

### `generate_image`

```json
{"op":"generate_image","id":"g1","prompt":"a red fox in the snow","width":768,"height":512,
 "steps":4,"seed":42,"n":2,"format":"png"}
```

| field | type | notes |
|---|---|---|
| `prompt` | string | non-empty |
| `negative_prompt` | string | optional; `unsupported_feature` unless `capabilities.image.negative_prompt` |
| `width`, `height` | int | default `default_width` / `default_height`; each within `min_side..max_side`, a multiple of `side_multiple`, `width x height <= max_pixels` (else `invalid_request`) |
| `steps` | int | default `default_steps`, at most `max_steps` |
| `guidance` | float | optional; `unsupported_feature` unless `capabilities.image.guidance` |
| `seed` | int | optional; default random, always reported back |
| `n` | int | images per request, default 1, at most `max_images` (`too_many_items`) |
| `format` | string | `png` |

The engine writes each image as a PNG file in the media directory (mode `0600`, same ownership
rules as speech files: the gateway deletes them). During generation it sends
`{"ev":"image_progress","id":"g1","image":0,"step":2,"steps":4}` after every denoising step (at
most one frame per step; the gateway may drop them). The terminal frame:

```json
{"ev":"images","id":"g1","images":[{"path":"/run/silica/media/9ab1….png","width":768,"height":512,
 "seed":42,"bytes":812345}],"timing":{"queue_ms":0.2,"compute_ms":5210.0}}
```

Image `i` of a batch uses `seed + i`. Cancellation point: between denoising steps; image files
already written stay and belong to the gateway (as for speech), and `cancelled` is sent. Stats:
`items_total` counts images, `steps_total` denoising steps.

### Cancellation and errors for the new ops

`{"op":"cancel","id":…}` works for every op, also when it arrives before its request or in the moment
a job leaves the queue (the same 30 s memory as above applies). A request still waiting is dropped, a running one
stops at its next checkpoint; a single forward pass is never interrupted, so the delay is at most
one checkpoint interval:

| op | cancellation checkpoint | what is left behind |
|---|---|---|
| `embed` | between forward batches (a batch is at most 16384 tokens, tens of ms) | nothing |
| `rerank` | between forward batches | nothing |
| `generate` (vision) | between decode steps; image encoding and prefill are not interrupted | nothing; `cancelled` carries the usage so far |
| `transcribe` | between audio windows (60 s Parakeet chunks, 30 s whisper windows) | nothing |
| `transcribe_open` (live session) | between slices of the session (about 50 ms of engine time) | nothing |
| `separate` | between model windows (`separation.window_seconds`, about 14 s) and between the output files | nothing: the files are written after the last window; a file written before a cancel that arrives during writing is removed by the engine |
| `speak` | between synthesised pieces (about one sentence) | streaming: the announced `.pcm` file with the pieces already written; non-streaming: nothing (the file is written only after synthesis) |
| `generate_image` | between denoising steps | image files of finished images of the request |

The engine answers `{"ev":"cancelled","id":"…"}` (terminal). **TTS files:** after `audio_start`
the file belongs to the gateway. The engine truncates nothing and deletes nothing it has
announced, so on `cancelled` or `error` the file holds exactly the bytes that `audio_chunk`
frames already declared final (plus, after an `error` in the middle of a piece, nothing more:
a piece is written only whole). The gateway deletes it after the terminal frame. Cancelling a
request that already finished or is unknown is ignored. Every new request gets exactly one terminal
frame: its result (`embeddings`, `scores`, `transcript`, `audio_end`, `separated`), `error` or `cancelled`.
`error` is terminal at any point, including after `audio_start`. `accepted` is only sent for
`generate`.

New `error` codes (all also usable by `generate`):

| code | status | meaning |
|---|---|---|
| `unsupported_modality` | 400 | op or content part not served by this model's kind |
| `unsupported_feature` | 400 | field not supported by this model (`instruction`, `timestamps`, `logprobs` on vision, …) |
| `too_many_items` | 400 | batch above `max_batch` / `max_documents` |
| `input_too_long` | 400 | item above `max_input_tokens` (`truncate:false`) or text above `max_input_chars` |
| `too_many_images` | 400 | image parts above `max_images` |
| `image_too_large` | 413 | file above `max_image_bytes` or pixels above `max_image_pixels` |
| `audio_too_large` | 413 | file above `max_audio_bytes` |
| `video_too_large` | 413 | file above `max_video_bytes` |
| `audio_too_long` | 400 | duration above `max_audio_seconds` |
| `unsupported_media` | 415 | content is not one of the accepted formats |
| `invalid_media` | 400 | file is corrupt, empty or cannot be decoded |
| `unsupported_language` | 400 | language code the model cannot serve |
| `unknown_voice` | 400 | voice not in the list |
| `unsupported_sample_rate` | 400 | live input at a rate other than `asr.live.sample_rate` |
| `live_protocol_error` | 400 | live session: sequence or turn number out of order, input after close |
| `live_backlog_exceeded` | 429 | live session: too much audio waiting for the engine |
| `unknown_session` | 404 | live input for a session that is not open |

`invalid_request`, `overloaded` and `internal` apply as before. Memory pressure: while the
process is at its memory ceiling (see `stats`), new requests are answered `overloaded` (503); a
swap limit broken for more than 10 s ends the engine with `fatal`, as for chat.

### Stats for the new kinds

`stats` is sent every second as before (memory fields valid, chat fields `0`, `lanes` `0`),
with one extra object `modality` (`null` for the chat kind). Every `*_total` is monotonic
since engine start; the gateway turns them into rates.

```json
"modality": {"kind":"embedding","busy":true,"queued":2,"requests_total":120,"errors_total":1,
  "cancelled_total":0,"items_total":3480,"input_tokens_total":180233,"compute_ms_total":9120.4,
  "images_total":0,"audio_in_seconds_total":0.0,"audio_out_seconds_total":0.0,"chars_total":0}
```

`items_total` counts texts (embedding), query-document pairs (rerank), images (vision), audio
files (asr, separation) and requests (tts). `audio_out_seconds_total` counts the speech of tts and
the seconds written by separation (`duration_s` times the number of speakers). `input_tokens_total` counts model input tokens (embedding, rerank,
vision prompt); `compute_ms_total` is wall time spent in model code; `chars_total` is TTS input
characters. The vision kind additionally keeps the chat counters (`prompt_tokens_total`,
`generation_tokens_total`, `steps_total`).

### Probe: describe a folder without loading it

```
python -m silica_engine --probe MODEL_PATH [--kind K] [--max-batch N ...]
```

Prints one JSON object on stdout and exits `0`. It reads `config.json`, the model card and file
sizes only: no weights, no MLX import, no GPU, no jail, about 0.15 s including interpreter start. The gateway
runs it once per folder at scan time and caches the result. Exit code `1` only when the path is
missing or `config.json` cannot be read; `2` for bad options. A folder the engine cannot serve is
a normal answer with `supported:false`.

```json
{"kind":"tts","kind_source":"detected","capabilities":{"operations":["speak"],"max_concurrency":1,"tts":{…}},
 "weights_bytes":355320432,"scratch_bytes":543162368,"supported":true,"reason":"",
 "features":["sizing","activation","offload"]}
```

| field | meaning |
|---|---|
| `kind` | what `ready.model.kind` will be; same detection code as the engine |
| `kind_source` | `"detected"` or `"override"` (`--kind` given) |
| `capabilities` | exactly the object `ready.model.capabilities` will carry, including `backend` and `device` (default limits, or the `--max-*` values passed to the probe); `null` for `chat` and for unsupported folders |
| `weights_bytes` | total size of `*.safetensors`, `*.gguf`, `*.bin` files in the folder tree; for a vision model, less the parts the engine reads from the files on demand (the n-gram table's weights) and counting the table's scales and biases as resident |
| `ngram_scales_bytes` | optional integer, absent when the model has no n-gram table (read as 0): the scales and biases of the table, already inside `weights_bytes`. When `ngram_resident_scales` resolves to false, subtract it from `weights_bytes` |
| `offload` | optional object, only for a `chat` or `vision` model whose experts are stored stacked per layer; read from the safetensors headers, no weights are loaded: `experts_bytes` (all experts, already inside `weights_bytes`), `expert_bytes` (one expert of one layer), `layers`, `experts` (per layer), `experts_per_token`. `weights_bytes − experts_bytes` is what stays in memory when the experts are on disk |
| `scratch_bytes` | working memory on top of the weights with a request at the capability limits (formulas below); `0` for chat |
| `supported` | `false` when no engine path serves the folder (GGUF weights, no `config.json`, an incomplete sharded checkpoint (an index naming shard files that are not there), a TTS, ASR or image family that is not wired in, a missing optional extra, an override that does not fit the folder) |
| `reason` | empty when supported, otherwise one sentence |
| `features` | what this engine understands beyond the first protocol; absent in older engines (read as empty). `"sizing"`: the engine of every kind accepts `sizing` and `working_reserve_bytes`. An unknown option is fatal to an engine, so the gateway sends these two only to an engine that lists the feature, and plans the others with `sizing: fixed`. `"activation"`: the engine of every kind accepts `activation_bytes_per_token`, reports it in `stats`, and reads `vision_prefill_tokens` / `vision_checkpoint_tokens` as `auto` (flag value `auto`; in `load` absent, null or `"auto"`) or a number that is used as given. To an engine without the feature the gateway sends neither the option nor the word `auto`. `"offload"`: the engine accepts `offload` and `offload_cache_bytes`, sends the `offload` object above for a model that has experts, and reports `ready.memory.offload` and `stats.offload` (see "Expert offload"); the gateway sends the two options only to an engine that lists the feature |

`scratch_bytes` formulas (bf16 activations, constants in `modalities/probe.py`):

| kind | formula |
|---|---|
| `embedding`, `rerank` | `16384 x (4 x hidden + 2 x intermediate) x 2 B + 256 MiB`: one packed batch of 16384 tokens |
| `vision` | `1.15 x ((max_images x tokens_per_image + 4096 + 8192) x kv_bytes_per_token + max_images x patches x vision_hidden x 16 x 2 B + 256 MiB)`; `tokens_per_image = processor_max_pixels / (patch x merge)^2 + 2`; the 8192 is the default generation cap |
| `asr` | plus, for live transcription, `max_sessions x (max_pending_seconds x sample_rate x 2 B + 16 MiB)` (streaming model) or `max_sessions x (max_pending_seconds x sample_rate x 2 B + 2 x 30 s x sample_rate x 4 B)` (re-transcription). Parakeet, Nemotron: `max_audio_seconds x sample_rate x 4 B + min(max_audio_seconds, 120) x 16 MiB + 256 MiB` (decoded float32 audio, plus the encoder working set of one 120 s chunk, calibrated on Parakeet-TDT 0.6B). Whisper: the same audio term plus a fixed working set and 256 MiB: MLX Whisper 2.25 GiB, CTranslate2 1.5 GiB, whisper.cpp 1 GiB |
| `tts` | base (Kokoro 1.5 GiB, Qwen3-TTS 5.75 GiB, Chatterbox 5.25 GiB, KugelAudio 10 GiB: the measured peak above the weights, with 15 percent headroom) `+ max_input_chars x 0.016 s x sample_rate x 4 B` (generated audio of a maximal request) `+ max_reference_seconds x sample_rate x 4 B` for the families that clone |
| `image` | `max_gen_pixels x 14336 B + 256 MiB` (measured on FLUX.1-schnell q4: 1 MP peaks 12 GiB above the weights) |
| `separation` | `max_audio_seconds x sample_rate x ((2 x speakers + 2) x 4 B + 12 B) + 2 x (window x 2 x (ffn_dim + 12 x channels) / stride x itemsize + 128 MiB)`: the decoded input, the stitched estimates and the copies made while one stream becomes PCM16, plus one model pass over a window (working memory 64 MB per second of audio in float32, measured on SepFormer whamr16k) and the buffer cache the engine holds to the same size; `window` is the longest audio whose pass fits `--separation-window-bytes` (1 GiB by default, 14.3 s). Measured peak with 600 s of audio: 2.41 GB footprint against 2.49 GB of `scratch_bytes` |
| `embedding` on MLX, WeMM-Omni | the `embedding` formula plus the larger of the vision pass (`32768 x 768 x 16 x 2 B`) and the audio pass (`8 x 1500 x 768 x 16 x 2 B`); the float16 twin of the trunk (up to 1 GiB, reported in `ready.model_bytes`, not in the probe) |
| `embedding` on GGUF | `768 MiB + 4 x max_input_tokens x (kv_bytes_per_token) + 4 x state_bytes + max_input_tokens x hidden x 64 B`, plus, with a projector, `4 slots x image_max_tokens x merge^2 x 16 KiB` (WeMM with the defaults: 3.7 GiB; the measured peak with four concurrent maximum-size images is 3.4 GiB above the weights, 1.1 GiB idle) |
| `chat` | `0`: chat memory is the KV budget the engine derives from `--kv-budget-bytes`, `--max-num-seqs` and `--max-model-len`, as before |

The constants are calibrated: `tests/test_modal_peaks.py` (live, `SILICA_TEST_MODAL=1`) loads
every supported folder on disk, sends a request at the capability limits (longest text, audio
at `max_audio_seconds`, `max_images` images, a full batch, a 1024 x 1024 image, every chat slot
filled) and asserts, from `ri_lifetime_max_phys_footprint` of the engine and its children, that
`1.15 x peak <= 1.05 x weights_bytes + 1.5 GiB + scratch_bytes` (the gateway's budget; for the
GGUF chat kind plus the KV budget the engine announces).

### Models, detection and optional dependencies

The base engine install does not pull the vision and audio stacks; they are optional groups of
`engine/pyproject.toml`, resolved against the same pinned `mlx` 0.32.5:

| group | install | needed by |
|---|---|---|
| (none) | `uv sync` | `chat`, `embedding`, `rerank` (mlx-lm) |
| `vision` | `uv sync --extra vision` | `vision` (mlx-vlm, Pillow) |
| `audio` | `uv sync --extra audio` | `separation` (decodes the upload; the network itself is plain MLX), `asr` (Parakeet, Nemotron, MLX Whisper), `tts` (Kokoro incl. Japanese and Chinese text processing, Qwen3-TTS, Chatterbox, KugelAudio): mlx-audio |
| `whispercpp` | `uv sync --extra whispercpp` | `asr` with `ggml-*.bin` folders (pywhispercpp, Metal build) |
| `ctranslate2` | `uv sync --extra ctranslate2` | `asr` with CTranslate2 folders (faster-whisper, CPU) |
| `image` | `uv sync --extra image` | `image` (mflux; pulls in torch, about 2 GB) |

`uv sync --extra media` installs all five stacks in one command, and a plain `uv sync` (the dev
group includes `media`) keeps them: running tests never uninstalls a stack. All stacks resolve
together in one environment (one interpreter for every kind, nothing for the launcher to choose);
the lock is restricted to macOS arm64. Details in `engine/README.md`. WeMM-Embedding-Omni on MLX has no group of its own: its text always works, and `image` needs `vision` (Pillow), `audio` needs `ctranslate2` (PyAV), `video` needs both; a missing one removes that medium from `embedding.inputs` and nothing else. A kind or family whose group is
missing makes the engine exit with code 1 and a log line naming the group, and the probe answers
`supported:false` with a `reason` that starts `needs optional dependencies:`, names the missing modules and the install command, so the
gateway can show the model as unavailable. The probe checks the environment it runs in, which is
the one the engine runs in.

Validated models (all of them loaded under the engine's memory limits and exercised live):

| kind | model folder | backend / device | notes |
|---|---|---|---|
| `embedding` | `Qwen3-Embedding-0.6B-4bit-DWQ` | mlx / gpu | last-token pooling, 1024 dimensions, Matryoshka truncation |
| `rerank` | `Qwen3-Reranker-0.6B-MLX-4bit` | mlx / gpu | yes/no scoring |
| `vision` | `Qwen3-VL-4B-Instruct-4bit` | mlx / gpu | one image or several per request |
| `asr` | `parakeet-tdt-0.6b-v3` | mlx / gpu | 25 European languages, detected; word timestamps; real-time factor 0.01 to 0.2 |
| `asr` | `nemotron-3.5-asr-streaming-0.6b-mlx` | mlx / gpu | language chosen by prompt key (`auto` when omitted); weak on Serbian |
| `asr` | `whisper-large-v3-turbo-mlx` | mlx / gpu | 99 languages, `translate`, `prompt`, word timestamps; RTF 0.05 (13 s Serbian clip) to 0.3 (3 s clip) |
| `asr` | `whisper-large-v3-sr-combined-mlx` | mlx / gpu | Serbian fine-tune of Whisper large-v3 converted to fp16 MLX: Cyrillic output with `language:"sr"`, RTF 0.08 |
| `asr` | `whisper-large-v3-turbo-ggml` | whisper.cpp / gpu | Metal; same options as MLX Whisper; RTF 0.03 to 0.28 |
| `asr` | `faster-whisper-large-v3-sr` | ctranslate2 / cpu | Serbian fine-tune, int8; correct but slow, RTF about 1.0 to 1.9 |
| `tts` | `Kokoro-82M-bf16` | mlx / gpu | English (US/UK), Spanish, French, Hindi, Italian, Portuguese, Japanese and Chinese (the last two when their packages are installed, see `voices_by_language`); speed 0.5 to 2.0 |
| `tts` | `Qwen3-TTS-12Hz-1.7B-CustomVoice-4bit` | mlx / gpu | nine named voices, ten languages, `instruct` style field, no speed control (`speed_range` `[1,1]`), RTF about 0.25 |
| `tts` | `chatterbox-multilingual-v3` | mlx / gpu | cloning only: every request carries `reference_audio` (`reference_required`), transcript ignored, 23 languages, no speed control, RTF about 0.55 |
| `tts` | `kugelaudio-0-open` | mlx / gpu | 7B autoregressive plus diffusion, one built-in voice, 23 European languages including Serbian, no cloning or speed control; RTF about 8.8, so far slower than real time |
| `separation` | `sepformer-whamr16k-mlx` | mlx / gpu | SpeechBrain SepFormer `whamr16k` (Apache-2.0) converted by `engine/tools/convert_sepformer.py`: 2 speakers, 16 kHz, 25.7 M parameters, float32 (103 MB); RTF 0.04 to 0.07 (5 to 100 s inputs), output matches the PyTorch model at 105 to 122 dB SI-SDR; recognises overlapped speech only (see the overlap gate) |
| `image` | `flux1-schnell-q4` | mlx / gpu | mflux; `generate_image`, PNG output, 4 steps by default, no guidance or negative prompt; 512 x 512 in about 19 s, 1024 x 1024 in about 72 s, footprint 12 to 20 GiB |

A `tts` folder that is none of Kokoro, Qwen3-TTS (CustomVoice or Base), Chatterbox multilingual or
KugelAudio is refused, and so is an `asr` folder that is none of Parakeet, Nemotron, a Whisper
(MLX or Hugging Face layout, whisper.cpp GGML, CTranslate2). Whisper folders in MLX or Hugging Face
layout need the Hugging Face tokenizer and preprocessor files next to the weights.

Cannot be served, and the probe says why: `nemotron-3.5-asr-streaming-0.6b-gguf` (a GGUF in the
transcribe.cpp format; no Python runtime reads it; the same model is served from
`nemotron-3.5-asr-streaming-0.6b-mlx`) and `Qwen3-*-GGUF` chat weights (MLX does not read GGUF).
A folder whose `config.json` has `"model_type": "sepformer"` is `separation` (checked first, so a model card
saying `text-to-speech` or `automatic-speech-recognition` cannot change it); its weights are one
`model.safetensors` in the layout `engine/tools/convert_sepformer.py` writes. Detection never turns a text LLM into
`vision`: a model is routed there only when its `model_type` ends in `_vl` (or is a known VLM type);
anything else needs `--kind vision`. In particular a multimodal checkpoint whose `model_type` is
not a `_vl` type (Qwen3.5/3.6 carry a `vision_config` but are text LLMs for this engine) stays
`chat` unless `--kind vision` is given; the probe reports `kind_source:"override"` then.
