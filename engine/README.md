# silica-engine

One Python process per model: MLX for chat, embedding, rerank, vision, speech and image models,
plus whisper.cpp and CTranslate2 for the Whisper folders that are not MLX. The wire contract is in
`docs/wire-protocol.md`. Apple Silicon only (the lock is resolved for macOS arm64).

## Environments

Everything the engine can serve lives in one environment, resolved against the pinned `mlx` 0.32.5
and `mlx-lm` 0.32.2:

| command | installs | use it for |
|---|---|---|
| `uv sync` | base + every optional stack (`media`) + dev tools | development, tests, and the environment the gateway launches. **The default** |
| `uv sync --no-dev` | base only (mlx-lm, msgspec, structlog) | a minimal chat/embedding/rerank install |
| `uv sync --no-dev --extra audio` | base + one stack | partial installs: extras `vision`, `audio`, `whispercpp`, `ctranslate2`, `image` |
| `uv sync --no-dev --extra media` | every stack, no dev tools | production-like install |

The dev group depends on `silica-engine[media]`, so a plain `uv run pytest`, `uv run ruff` or
`uv sync` never removes the optional stacks (`mlx_vlm`, `mlx_audio`, `PIL`, `pywhispercpp`,
`faster_whisper`, `mflux`). Only an explicit `--no-dev` does. `uv sync --all-extras` also works and
equals the default.

`mflux` (image generation) pulls in torch (about 2 GB); leave out `image` where torch is not
wanted: `uv sync --no-dev --extra vision --extra audio --extra whispercpp --extra ctranslate2`.

## Missing stacks

`python -m silica_engine --probe MODEL_DIR` answers `supported:false` with a reason that starts
`needs optional dependencies: <modules> (extra '<name>')` when a stack the folder needs is not
importable in the running interpreter (checked with `importlib.util.find_spec`; nothing heavy is
imported). The engine itself exits with code 1 and the same message.

## Checks

```
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run python -m silica_engine.jail --limit 8GiB -- uv run pytest -q
```

Live tests that load real models: `SILICA_TEST_MODAL=1 uv run python -m silica_engine.jail
--limit 14GiB -- uv run pytest tests/test_modal_live.py`.
