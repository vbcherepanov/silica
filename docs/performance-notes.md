# Performance notes

Facts from measurements on one machine: M2 Max, 64 GB, mlx 0.32.5, mlx-lm 0.32.2, model
Qwen3.6-35B-A3B-5bit (qwen3_5_moe: 40 layers = 30 GatedDeltaNet + 10 full attention, 256 experts,
top 8 plus one shared expert, hidden 2048, expert inner size 512, affine 5-bit, group 64, bf16).
Numbers marked "approx." are read off runs on a machine that drifted by up to 20%; see the last section.

## Weights read per token

| Component | Bytes | Note |
|---|---|---|
| One expert (gate, up, down) | 2.16 MB | 3 x 2048 x 512 x 5/8 B packed, plus bf16 scales and biases |
| Experts of one layer, one token | 19.4 MB | 8 routed + 1 shared (the shared expert is stored as expert 257) |
| Experts, 40 layers, one token | approx. 780 MB | about 2.2 ms at the 360 GB/s stream peak |

Estimated bytes read per token for the whole model (Qwen3.6-35B-A3B, 5-bit, 40 layers), from
the tensor sizes of the parts a decode step touches:

| component | GB per token |
|---|---|
| selected experts (8 of 256 per layer) | 0.69 |
| shared expert | 0.09 |
| GatedDeltaNet projections (30 layers) | 0.63 |
| attention projections (10 layers) | 0.17 |
| output head | 0.32 |
| GatedDeltaNet state, read and write | 0.12 |
| routers | 0.03 |
| total | about 2.05 |

The floor for one token is therefore 5.7 ms at the measured peak of 360 GB/s and 8.9 ms at
230 GB/s; the served path runs at 10.0-10.8 ms.
Measured stream peak on this machine: 352-366 GB/s (`batch/bw.py`-style read microbenchmark).
Batched decoding touches distinct experts, not pairs: B=8/16/32/64 touch about 55/105/160/225 of 256,
that is 119/229/350/490 MB of expert weights per layer.

## Measured bandwidth by path (one MoE layer, gate_up + down, quiet machine)

| B | Distinct experts | Stock sorted `gather_qmm`, ms (GB/s) | Floor at 360 GB/s, ms |
|---|---|---|---|
| 8 | 55 | 0.51 (232) | 0.33 |
| 16 | 106 | 0.93 (246) | 0.64 |
| 32 | 164 | 1.75 (203) | 0.99 |
| 64 | 226 | 3.3 (148) | 1.36 |

At B=8/16 the stock path reads at 65-70% of the peak, so the remaining headroom there is at most 1.45x.
Above B=32 it is limited by dequantisation and 32-row matmul tiles, not by memory.
Unsorted gather matmul wins only up to B=8 (64 row-expert pairs); the existing sort threshold is right.
At B=1 one stock MoE layer (8 experts, 17 MB) reaches only 68 GB/s in isolation (0.256 ms): too little
work to fill the GPU.

## Single stream

Per token over 256 tokens: `generate_step` 10.7-12.5 ms, `BatchGenerator` B=1 12.2-12.4, engine direct
11.0-12.2, through the gateway 10.55-11.43.
The spread for one configuration (10.2-12.5) is larger than any difference between layers of the stack,
so no separable per-layer cost (for example 0.8 ms of scheduler overhead) could be shown.
Reference points from the comparison runs: silica 89 tok/s, oMLX 97 tok/s single stream.
Python bookkeeping in `BatchGenerator` is about 0% of the step at B=16/32/64; the step is GPU-bound
(in-process, calm: B=1 10.2 ms, B=8 32, B=16 55-57, B=32 about 100, B=64 190-195).

## Verify pass cost (draft decoding, 35B, S positions in one forward)

| S | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|
| Cost vs S=1 (12.5 ms) | 1.00 | 1.48 | 1.96 | 2.19 | 2.53 | 2.94 | 3.36 | 3.52 | 4.81 | 5.68 |

Each extra position costs about half a plain step, because positions route to mostly different experts.
Drafting pays only when the accepted tokens per pass exceed this cost.

## Tried and rejected

- **Own qmv-style kernels** (lane partition and add order of MLX `qmv_fast`): bit-identical to stock;
  the fused B<=7 and scalar grouped variants below are built from them and give no stable gain.
- **Fused MoE for B<=7** (gate_up+SwiGLU and down+combine in two launches, `fastpath/moe_fused.py`):
  paired 7-round run, quiet: B=1 +1.7%, B=2 +2.0%. Earlier valid single run: B=3 -0.8%, B=4 +0.6%,
  B=5 -2.4%, B=7 -1.8%, B=16 -1.2%. No stable gain; kept behind `--fast-path-fused-moe`, off by default.
- **Grouped experts, scalar** (one threadgroup per expert tile, each expert's weights read once, rows
  routed to it sorted by a GPU counting sort): bit-identical to stock, but 2.2x slower at B=16
  (2.05 vs 0.93 ms) and 2.4x at B=64. With the dequant arithmetic removed the same access pattern reads
  about 220 GB/s, so the loss is ALU work on 5-bit unpacking, not traffic. Holding the weights in
  registers across rows and varying rows per pass did not help (one row per pass was best).
- **Grouped experts, mma** (`simdgroup_matrix`, weights dequantised into 8x8 tiles, rows padded to 8):
  matches stock within 0.6% relative (bf16 rounding of the dequantised weights). B=16: 1.9 ms vs 0.93,
  B=32: 3.1 vs 1.75, B=64: 4.9 vs 3.3. Removing the dequant ALU saves about 0.8 of 2.2 ms; loads, mma and
  epilogue alone are still not faster than stock. More tiles per simdgroup made it slower.
- **Add+RMSNorm fusion**: bit-exact kernel, 0.71 ms vs 0.71 ms per 40 layer pairs at hidden 2048. Removed.
- **Merged sibling projections**: kept by default, with the self-check above. The generic tracer for
  models without a plugin stays opt-in (`--fast-path-generic`). No isolated gain figure is claimed here.
- **fp16 experts** (bf16 has no native matmul on M2): decode step 2.5 % faster, prefill 13 %
  faster, but logits differ from stock (top-1 agreement 96-98 %, KL 4e-3, largest logit
  difference 11). Rejected: output must match stock.
- **MTP head** (the model's multi-token-prediction head, weights from the original repository):
  acceptance 80 / 60 / 46 % at depth 1 / 2 / 3; the verify pass cost 12.3 / 17.6 / 22.0 / 24.4 ms
  for 1 / 2 / 3 / 4 positions, giving 10.3-10.6 ms per accepted token against 10.0 ms plain.
  No gain; not built into the engine. Ideal ceiling with a free verify pass: 17 %.
- **Sibling-projection merge on dense models** (Qwen3-0.6B, 1.7B): within 0.7 % either way;
  kept behind `--fast-path-generic`, off by default.
- **Own quantized-matmul kernels** (port of MLX `qmv_fast`): bit-identical, 0 to 20 % slower.
- **Prompt-lookup drafts**: at accept rates of 17-25% (prose, code) the ratio to plain decoding is
  0.99-1.02; with edits (accept about 84%) it is 1.21 at T=0 and T=0.7 (paired, quiet, 4 rounds).
  Greedy output is token-identical in float32; in bf16 multi-position logits differ from one-token logits
  by up to about 0.25, so token identity is not guaranteed.
- **Per-position GDN state** (kept): without it a rejected draft needed a replay pass, S=4 plus replay of
  2 tokens cost 51.8 ms against 27.3 ms. The fused GDN selector keeps state and conv input per position,
  so rollback costs no extra forward.
- **Removing logsumexp/sampler work**, extra tie guards in draft acceptance: rejected by design.

## Time to first token under load (35B, engine direct, 256-token replies, short prompts)

Prefill of short prompts is compute-bound: 1 x 35 tokens 115 ms, 8 x 35 400 ms, 16 x 35 690 ms,
64 x 35 2.35 s (about 800-960 tokens/s). A burst therefore cannot get its first tokens faster than
its prompts can be processed; the engine's job is not to add to that.

Where the time went before (timeline per request, `first_token` debug log: queue, prefill, ttft):

- `BatchGenerator.next()` decodes, then processes a prompt chunk, then returns. The first token of a
  finished prompt was produced one call after the prompt ended and delivered after the next group's
  chunk: each group waited for a whole prefill of the following group (about 0.4-0.7 s each).
- The first request of a burst started alone (others joined 105 ms later); groups held 8 prompts.
- A 35-token prompt was cut at 32 tokens by the chunk floor, so every group paid a second pass of
  2-3 tokens (a full read of the expert weights) and an extra decode step.

Changes: `PhasedBatchGenerator` (decode and prompt processing as two calls; a finished prompt starts
generating in the call that ends it; tokens are written out before the prompt chunk), a 3 ms
admission gather window on an idle engine (`--admission-gather-ms`), prefill groups of 16
(`--prefill-batch-size`), and a prompt tail of at most half a chunk is finished in that chunk.

Paired, alternating old/new engine launches, 5 rounds, medians (machine in its slow state, other
agents' builds and backups running; absolute numbers are about 1.4x worse than on a cool machine):

| Clients | p50 TTFT old / new, ms | max TTFT old / new, ms | tok/s old / new |
|---|---|---|---|
| 1 | 163 / 182 (40-sample rerun: 161 / 160) | same | 68 / 64 |
| 8 | 726 / 576 | 726 / 576 | 165 / 167 |
| 16 | 2102 / 1191 | 2392 / 1191 | 183 / 194 |
| 32 | 3268 / 1751 | 4872 / 2359 | 201 / 220 |
| 64 | 6021 / 2917 | 11697 / 4804 | 207 / 231 |

Throughput differences are inside the round spread (16 clients: old 173-193, new 178-239); no drop.
Cool machine, single unpaired runs: 16 clients p50 736 ms; 64 clients p50 2060 ms, max 3407 ms.
`--max-decode-stall-ms 1000` gave no TTFT gain in paired runs, so the default stays 200 ms.

## Embeddings, rerank and vision on the non-chat kinds (M2 Max 64 GB, 2026-12-12)

Same client scripts (`bench/h/embed.py`, `rerank.py`, `vision.py`), back to back on a quiet machine; a
competitor run on the GPU halves every number, so runs were repeated until quiet. "Before" for the first
two tables is the same code with the merge switched off (one request per forward pass). The long texts in
`embed.py` ("380 words", called 512-token) are 870-890 tokens with this tokenizer; the short ones are 17-24.

Embeddings, Qwen3-Embedding-0.6B MLX 4bit-DWQ, texts/s (llama.cpp Q8 in the last column):

| case | before | after | llama.cpp |
|---|---|---|---|
| short, batch 1 | 78-79 | 84 (69-91) | 85 |
| short, batch 32 | 281 | 369 | 89 |
| short, batch 256 | 273 | 389 | - |
| short, 8 clients x batch 1 | 83 | 231 | 85 |
| long, batch 1 | 6.3-7.0 | 9.4 | 8.4 |
| long, batch 32 | 5.2-6.0 | 10.4 | 6.6 |
| long, batch 256 | 3.5-5.8 | 10.4 | 6.4 |
| long, 8 clients x batch 1 | 4.8-6.6 | 10.1 | - |

Rerank, Qwen3-Reranker-0.6B MLX 4bit, 120-word documents, pairs/s: 16 docs 18.6 -> 25.2 (llama.cpp 22.2),
64 docs 19.2 -> 24.7 (18.9).

Vision, Qwen3-VL-4B-Instruct-4bit, one request, 256 tokens, tok/s (mlx_vlm.server 0.8.4 in brackets):
448 px 102.3 -> 111.1 (114.9); 1024 px 94.8 -> 102.1 (105.8). TTFT did not change.

What made the difference, in order of size:

- **A no-op repetition penalty.** `generation_config.json` of Qwen3-VL (and most Qwen models) ships
  `repetition_penalty: 1.0`; `make_logits_processors` still builds a processor for it, and mlx-vlm's batch
  generator then leaves its fused path and reads the tokens back to the host at every step. A penalty of 1
  now installs no processor: 102.0 -> 112.0 tok/s measured on the engine alone (no gateway; the gateway adds
  nothing), 104.6 -> 115.1 with the prefix and image caches off. This applies to every kind that builds
  processors through `SamplerFactory`.
- **float16 twin of the body.** Apple GPUs here have no bfloat16 arithmetic, and the checkpoints keep scales,
  biases and norms in bfloat16, so every matmul converted. `Bodies` copies only the bfloat16 arrays to
  float16 (35.6 MiB for the 0.6B models; the packed 4-bit weights are shared) and runs the forward pass
  on it: +33-38% tokens/s from one text to 32 texts (6.5 -> 8.7k tok/s at one 872-token text). States agree
  with the bfloat16 run at cosine 0.9998. A batch whose float16 states are not finite is run again on the
  original body and the twin is dropped. The copy counts in `model_bytes` and is refused when the engine's
  limit leaves less than weights + working space + 64 MiB.
- **Cross-client merge.** Waiting requests join the forward pass of the first one (at most `max_batch`
  items and 65536 tokens; `--merge-wait-ms`, default 0, waits for stragglers). Nothing is added to a lone
  request, because the merge takes only what is already queued. Tokenisation moved to the reader thread, so
  it overlaps the GPU. Batches are planned across requests, longest first, and above 64 tokens a text shorter
  than half the batch head starts a new batch (no padding more than 2x).
- `mx.clear_cache()` after a run costs 0.5 ms, 6% of one short embedding; it now runs only after runs of at
  least 4096 tokens (the cache is capped at 256 MiB anyway).

Tried and dropped:

- A dense bfloat16 copy of the linear layers: +19% over 4-bit at 8 x 512 tokens on a quiet GPU (468 vs 557
  ms), slower for one 16-token text (11.4 vs 6.4 ms), and 800 MiB that the gateway's per-engine limit (weights x
  1.05 + 512 MiB) does not leave. float16 activations give more and cost nothing.
- Re-quantising to 8 or 6 bit: no gain over 4 bit (548 / 648 vs 557 ms at 8 x 512).
- Dense float16 weights: no faster than bfloat16 on top of float16 activations.
- `mx.compile` of the body: 0.2-0.7 ms of 8.4 ms for one 24-token text, and every new (batch, length) shape
  recompiles; not worth the shape churn.
- Dropping the decode mask of a single-row vision batch: 25% slower (the unmasked attention takes another
  path); the 0.3 ms per token that `BatchKVCache` and its mask cost against mlx-vlm's single-request cache
  is left in (stream_generate 120 tok/s against 115 for the batch path, in process).

Remaining gaps:

- Short text, one client, one text per request: 84 against 85. The forward pass is 8.4 ms and launch-bound
  (28 layers); the rest is the gateway round trip. Not closed.
- Vision, 2.5-3% below mlx_vlm.server (111.1 against 114.9): the reply-harvest hook of the prefix cache
  (`install_reply_harvest`) costs 2.7% of decode (115.0 without it, 112.0 with, though the hook itself
  takes 1.7 us per token); with `--vision-prefix-cache-share 0` silica equals the competitor. Kept, because
  it is what lets a follow-up turn skip its prefill.
- TTS (Kokoro) cannot be merged: `KModel.__call__` builds one `[[0, *ids, 0]]` sequence and one alignment
  matrix per call, with data-dependent durations inside. STT: mlx-audio's Parakeet decodes mel batches
  internally, but `generate()` takes one audio; Whisper decodes one sequence with timestamp and fallback
  logic. Neither merges without rewriting the backend (see the speech section below for what was measured).

## Speech recognition (M2 Max 64 GB, 2026-12-12)

Measured in process (jail-limited scripts, interleaved runs, the audio of `bench/h/stt.py`), because the
bench guard refused to start servers while Spotlight held 1.7 GB.

| case | before | after |
|---|---|---|
| mlx whisper turbo, 60 s | 2.0-3.8 s, text differs run to run | 1.5-1.7 s, same text every run |
| parakeet 0.6B v3, 10 min | 4.56-4.79 s, WER 0.017 | 3.97-4.07 s, WER 0.017 |
| whisper.cpp turbo, 10 s, language auto | 0.41 s | 0.41 s (language given: 0.25 s) |

- MLX Whisper decoded each 30 s window with the previous window's text as context. The 60 s test audio
  repeats sentences; the context made one window loop (compression ratio 11.9, 196 tokens), and the
  temperature fallback then re-decoded that window up to six times at 0.2 ... 1.0, sampling at random.
  `condition_on_previous_text=False` (what whisper.cpp does with `no_context`, which this engine already
  set) removes the loop: 60 s WER stays 0.010. On 10 min it alone was 10% slower: the repeated test
  sentences compress to 2.4-2.5, just over the reference limit of 2.4, and each such window was decoded six
  times at rising temperatures with the same text. The limit is now 3.5 (loops reach 8 and more):
  10 min 15.6 -> 10.6 s in process, one distinct text over three runs, WER 0.017 (default settings: 13.5-18.4 s,
  three different texts, WER up to 0.059). Through the gateway, language en: 10 s 0.38 vs 0.33 mlx_audio.server,
  60 s 1.44 vs 4.77, 10 min 10.9 vs 14.1. mlx_audio.server runs the default and is exposed to the same
  lottery; the first window still gets the request's prompt.
- Parakeet chunks: 120 s with 15 s overlap cost 4.6-4.8 s for 10 min; 60 s with 2-5 s overlap 3.9-4.1 s;
  30 s with 2 s 4.0-4.2 s; 20 s with 2 s 4.4-4.5 s (attention grows with the square of the chunk, merging and
  per-chunk overhead with the count). 60 s / 3 s overlap chosen; WER 0.017 for every setting tried. A smaller
  chunk also lowers the peak memory; the gateway's estimate still assumes 120 s and is conservative.
- whisper.cpp, 0.27 s on 10 s audio: not process spawn, ffmpeg, temp files or a model re-init (the request
  spends 5 ms reading audio and 30 ms in the gateway). Without a `language` field whisper.cpp runs the
  encoder twice: once inside `whisper_lang_auto_detect`, once for the transcription. whisper-server
  defaults to `-l en` and skips the first pass; the bench client sends no language. A request that names its
  language takes 0.25 s here. No way to reuse the encoder output through the Python binding without
  writing the decode loop; an `audio_ctx` cut for short audio saves only 0.04 s per pass and changes the
  output window, so it was left out.
- Short-text embeddings, one client: the forward pass is 10-11 ms of the 11.9 ms per request in process
  (8 ms best case); the engine side adds under 1 ms (base64 answer, no JSON floats). Nothing to cut there.

## Live transcription (M2 Max 64 GB, 2026-12-27)

In process through `ModalityRuntime`, audio in 100 ms frames, language `en`; the text is compared with the same
model's batch transcription of the same clip (word error rate). The machine was shared with other work.

| model, delay | burst real-time factor | first word after the speaker starts (paced) | commit to `transcript_turn` | WER vs batch |
|---|---|---|---|---|
| Nemotron 3.5 0.6B, 80 ms | 0.35 | 0.46 s | 0.03-0.12 s | 0.017 |
| Nemotron, 320 ms | 0.12-0.14 | 0.47-0.64 s | 0.04 s | 0.0 |
| Nemotron, 560 ms | 0.08 | 0.56-0.67 s | 0.10 s | 0.0 |
| Nemotron, 1120 ms | 0.05 | 1.18-1.28 s | 0.10 s | 0.0 |
| Parakeet TDT 0.6B v3, re-transcription | 0.011-0.018 | 2-5 s (steady lag about 1.5 s) | 0.07 s | 0.0 |

- Clean synthetic speech (5.6 s clips): every delay gives the batch text. LibriSpeech clips of 6-8 s, four of them,
  WER vs batch with `language: "en"` at 320 / 560 / 1120 ms: 0.49 / 0.37 / 0.0; with detection (`auto`):
  0.66 / 0.48 / 0.17. A short delay gives the encoder too little right context on real read speech, so 1120 ms,
  the context the checkpoint is published with, is the default; 320 and 560 ms are for clients that want the
  first word 0.6 s sooner and accept those differences. With detection the language is `null` in the
  turn when the model has not reported one.
- Streaming state of one session is about 14 MiB mid-turn (16 MiB budgeted), so eight sessions plus 60 s of pending
  audio each are about 0.5 GiB. Eight sessions at 1120 ms take 0.4 of the engine.
- Re-transcription cost is governed, not fixed: a pass is spaced by the measured pass time over half of the
  engine's share per session (never under 0.5 s of audio), and reads at most the audio a pass covers in 0.25 s
  (10-30 s). Stable text is what three passes in a row agree on: with two, Parakeet's habit of dropping and
  restoring the first word between passes produced `revised: true` on a clean clip; with three it did not.
- Scheduling: one queued request, then one slice of one session, round robin. A queued batch job waits at most one
  slice (50 ms); a session waits one batch job. Batch Parakeet is 0.007 s per second of audio, so a 10-minute file
  holds the sessions for 4 s.

## Defaults

On by default: fast path (merged projections, MoE route/combine kernels, GatedDeltaNet decode front/back
kernels, shared expert as the 257th expert), sorted `gather_qmm` for B>=8, cache-free model load.
Opt-in: `--fast-path-fused-moe`, `--fast-path-generic`, `--draft-seeded`, `--fused-cache-bytes` (a disk copy of the rewritten weights as large as the model: 24 GB for the 35B, first start 26 s to write it, later starts 2.9-3.6 s against 3.7 s). On by default: `--draft lookup`.
Every replacement runs a self-check against the stock module at load (relative tolerance 2e-2) and is
dropped when it fails.

## Where a decode pass goes (`SILICA_STEP_TIMING=1`)

With the variable set, the `mtp_step_timing` line of each answer carries `components`: for plain steps
(`plain`) and for every number of guesses, the passes of the model and the mean milliseconds of its
components: `hyper` (hyper-connections), `moe_routing`, `moe_gather` (row preparation, restoring the order and
the combine of the merged path; 0 on the stock path, which gathers inside the expert kernels),
`moe_experts` (gather matmuls and the shared expert), `gdn`, `attention`, `ngram_wait` (the n-gram block of a
layer, lookup included), `final` (last mixer and head) and `other`. The passes wait for the GPU at the edges of
every component, so the sum is longer than an untimed pass: it shows the split, not the speed. The hyper-connection
weights cannot be merged into one matmul: the down projection is quantized (8 bit) and the injection gate is a
dense bf16 matrix in the checkpoints.

`--fast-path-decode` runs the decode step and the verify pass on the merged weights and fused MoE kernels, and
`--decode-eval-stride` sets how many layers are queued per hand-off to the GPU. Neither has a measurement on the
35B here yet; the stride default (`auto`, 1) is mlx-vlm's own until one picks better.

### Hyper-connections untimed, and the kernels (35B, M2 Max 64 GB, 2026-12-27, float16 as `auto` picks)

What they cost: replacing every hyper-connection of a pass by one cheap reduction (same shapes, nothing else
changed; interleaved, 15 rounds of 8 passes, one process) takes the plain step from 20.95 to 15.32 ms and the
verify pass of 2 guesses from 31.6 to 22.2 ms: 5.6 ms (27 %) and 9.4 ms (30 %) of an untimed pass, against 36-40 %
by the synced timer. A connection is eight tiny dependent kernels (group norm, 8-bit down, activation, 8-bit up,
mix, dense injection, its gate, and later the injection): 4 MB of weights, so bytes do not matter. The pass is
bound by the thread that encodes it (thread CPU time 18 ms of 21 for the plain step), so the 640 ops of the
connections cost their encoding, not their execution.

`hyper_kernels` runs a connection as two Metal kernels (norm, down projection, activation, injection projection
and its gate in one; up projection and stream mix in the other) plus mlx-vlm's injection, reading the stock weights
(no copy, no extra memory). Rows are independent, so a verify pass of any width gives each position what a
one-token step gives. Against the stock ops on the same input 99.6-100 % of the outputs are equal and the rest one
unit in the last place. Measured forced on, same method: plain step 20.95 (19.6-27.2) to 16.85 (15.7-22.5) ms,
verify of 2 guesses 31.6 (30.1-42.5) to 25.5 (25.1-33.0) ms: 19-20 % of a pass, 5.6 to 1.5 ms of hyper cost
for the plain step. The ranges are min to max of the round medians; the machine was shared (load 5-7).

Not bit-identical to the stock path, and neither is `--fast-path-decode`: a rounding-level difference can flip
a near tie between two tokens, so a greedy text diverges from the stock path after tens of tokens (first
difference at token 85 of 300 with the kernels, 12-95 over three prompts). Verified three tokens at a time on
the stock path's own answer, `--fast-path-decode` alone changes the most likely token at 3-4 of 297 positions,
the kernels alone 3-10, both 3-7. Any change that rounds differently does this; it is not an error of the kernels.

That is also why the kernels are not gated by the end-to-end check of `--fast-path-decode` (logits of passes of
1-4 tokens after 24 random tokens, 2e-2, no changed most likely token). In a text of random tokens a rounding
change moves a few of the 8-of-256 expert choices that are near ties, and the logits of that position then
differ by 0.2 (layer 8, position 1, found by comparing the hidden state after each layer), which says nothing
of the kernels. `--fast-path-hyper` (own switch, default on) checks each of the 80 connections against mlx-vlm's
ops on the input the stock forward gives it (passes of 1-4 tokens after three real texts, 111 tokens in all):
worst relative difference 9.7e-4 (layer 34 mlp), at least 90.0 % of the outputs bit-equal (layer 35 mlp); the
bounds are 1e-2 and 50 %. One connection outside keeps all of them stock, with a warning that names it.

Through the normal loader (gate passed, 20.99 GiB resident), same process, interleaved, plain greedy steps over a
300-token answer, 4 rounds each: 16.69 (15.75-18.13) ms per token with the kernels, 23.08 (19.66-24.49) without,
that is 59.9 against 43.3 tok/s. A single pass timed in 8 repeats, 9 rounds: plain 16.01 (15.44-16.91) against
19.87 (18.93-21.65) ms, 2 guesses 25.12 (24.52-26.27) against 27.40 (27.08-29.60) ms. The gain over the five
runs of this day is 8-28 % of a pass, 19-20 % where the machine was quietest and the pass bound by encoding;
load averages were 5-10 throughout. The inject launch (about 1 ms) is not fused into the next connection: it
would need a replacement of mlx-vlm's `_layer`.

## Measuring on a noisy machine

- One process at a time; check `top` and `vm.swapusage` first and wait for quiet.
- Same process, interleaved A/B, at least 5 rounds, first rounds discarded; report median and spread.
- Wrap many layers in one `mx.eval` and divide (launch and sync add 0.2-0.3 ms per call); flip cached
  toggles at the cached site.
- Run all model processes through the launcher: memory jail, pid file, parent-death exit, wall-clock limit.
- Repeat suspicious numbers. The same stock layer measured 0.93 ms quiet and 1.4 ms during other work.
- Say when a difference is inside the drift (10.2-12.5 ms for one configuration).
- A script that loads the model itself must set the dtype of the n-gram table after converting to float16
  (`loaders` does); without it the hidden stream is float32 and every pass is 1.8x slower, with no error.
- Compare thread CPU time (`time.thread_time`) with wall time: where they agree the pass is bound by encoding,
  and fewer ops, not faster kernels, is what pays.
