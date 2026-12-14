# Quality benchmark

Decides whether an engine setting that changes model output (compute dtype, number of active MoE experts, ...) makes answers
better, worse or the same. Stdlib-only Python 3; no network, no downloads. Speed is measured elsewhere (`../h`).

Battery: 200 self-contained tasks generated deterministically from `battery.BATTERY_SEED`, every one graded by an exact rule.
Run `python3 battery.py` for composition and hash.

| category | tasks | what is graded |
|---|---|---|
| arith | 40 | multi-step word problems, one integer after `Answer:` |
| logic | 40 | ordering, assignment and knights/knaves puzzles with a unique solution (brute-force checked) |
| code | 40 | Python function, hidden unit tests, run in a `sandbox-exec` sandbox (no network, writes only to a temp dir, timeout, rlimits, RSS watchdog); skipped with a message if `sandbox-exec` is missing |
| tools | 40 | reply must be tool call(s) with the right names and exactly the right arguments (parsed JSON compared) |
| struct | 40 | `json_schema` response_format: schema validation plus exact field values |

## Two commands

```
python3 run.py --url http://localhost:18300/v1/chat/completions --model qwen --label bf16 --seeds 1 --out ../results/quality/8b-bf16 \
  --extra '{"chat_template_kwargs":{"enable_thinking":false}}'
python3 compare.py ../results/quality/8b-bf16 ../results/quality/8b-fp16
```

`run.py` sends one non-streamed request per (task, seed) with the seed in the request body and fixed sampling (default temperature 0.7,
top_p 0.8, max_tokens 1536; recorded in `meta.json`). Useful flags: `--concurrency 4`, `--max-minutes M` (stop starting requests
after M minutes), `--cats arith,tools`, `--limit N`. Re-running the same command resumes: graded items are skipped, request errors
(status `error`, never counted as model failures) are retried. Output: `meta.json` and `items.jsonl` (pass/fail, detail, output tokens,
wall time, finish reason, raw answer, tool calls).

`compare.py` pairs identical (task, seed) items and prints Markdown: accuracy per category and overall with 95 % bootstrap intervals
(tasks are resampled, all seeds of a task together), exact McNemar test on discordant pairs, mean output tokens and wall time with paired
differences, and a verdict: `B better`, `B worse`, or `no difference detected (would need about N more pairs to detect a d-point effect)`
(Connor's McNemar sample-size formula, 80 % power, d set with `--effect`, default 2 points).

Caveats: wall time of paired items is only comparable if both runs used the same concurrency and an otherwise idle machine. With the same
seeds and a deterministic engine, an A/A pair can be nearly identical; that checks the pipeline, not sampling noise. The exact test treats
(task, seed) pairs as independent, which is optimistic when several seeds share a task.

## Tests

```
python3 -m unittest discover -s tests
```

Covers graders, the JSON-schema validator, the sandbox (network and out-of-directory writes are denied), statistics with known values,
every code reference solution passing in the sandbox, and run.py/compare.py against a fake server.

## Decision runs (results in ../results/quality/)

Each config is run for seeds 1 and 2 in turn (A1 B1 A2 B2), one server per seed run, own cache dir per config, under the GPU lock.
Server: `silica serve MODEL --served-model-name qwen --port 18300 --api-key sk-local --cache-dir CACHE --kv-budget 12GiB --memory-limit 30GiB --max-num-seqs 16 [FLAGS]`
(35b: `--kv-budget 14GiB --memory-limit 44GiB`). Per seed and config:

```
python3 run.py --url http://localhost:18300/v1/chat/completions --model qwen --label LABEL --seeds S --seed-from S --out OUTDIR \
  --concurrency 8 --extra '{"chat_template_kwargs":{"enable_thinking":false}}'
```

- A, dtype: FLAGS empty (native) vs `--compute-dtype float16`; models Qwen3-8B-4bit-mlx and Qwen3.6-35B-A3B-5bit.
- B, MoE (35b only): FLAGS empty (trained routing) vs `--moe-active-experts 16 --moe-rescale token-alpha`.
- Then `python3 compare.py OUT_A OUT_B`.
