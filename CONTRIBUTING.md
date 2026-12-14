# Contributing to silica

Thanks for your interest. Bug reports, benchmark results from other Macs, documentation fixes and pull requests are all welcome. By contributing you agree that your work is licensed under the [Apache License 2.0](LICENSE) and that you follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Layout

| Directory | What | Language |
|---|---|---|
| `gateway/` | HTTP server, model lifecycle, limits, metrics (binary `silica`) | Go |
| `engine/` | Inference engine, one process per model (`silica_engine`) | Python 3.13, MLX |
| `app/` | macOS menu-bar app and `SilicaKit` library | Swift 6 |
| `bench/` | Comparison harness and raw results | Bash, Python |
| `docs/` | Gateway specification, wire protocol, performance notes | Markdown |
| `brand/` | Logos and icons | SVG, PNG |

You need an Apple Silicon Mac. The gateway and the app build and test on a Mac without any model; the engine needs a Mac with a GPU for anything that runs a model.

## Gateway (Go 1.26+)

```sh
cd gateway
gofmt -l .            # prints nothing when formatted
go vet ./...
make test             # go test -race ./...
make lint             # golangci-lint run (v2, config in .golangci.yml)
make build            # writes gateway/bin/silica
```

## Engine (Python 3.13, uv)

```sh
cd engine
uv sync               # base + every optional stack + dev tools
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run python -m silica_engine.jail --limit 8GiB -- uv run pytest -q
```

The test suite is large. Tests that need a real model read their location from environment variables and are skipped, with a reason that names the variable, when it is not set. Nothing machine-specific is assumed.

| Variable | Meaning |
|---|---|
| `SILICA_MODELS_ROOT` | Folder that holds model folders (for example `Qwen3-0.6B-4bit`, `Qwen3-8B-4bit-mlx`). |
| `SILICA_TEST_MODEL` | Path of the small chat model used by the end-to-end tests. Defaults to `$SILICA_MODELS_ROOT/Qwen3-0.6B-4bit` when the root is set. |
| `SILICA_BENCH_DATA` | Folder with the benchmark audio (`10s.wav`, `fox.wav`) for the omni embedding live test; see [bench/](bench/README.md). |
| `SILICA_TEST_MODAL` | Set to `1` to run the live tests marked `modal` (they load embedding, speech, vision and GGUF models). |

```sh
SILICA_MODELS_ROOT=/path/to/models uv run python -m silica_engine.jail --limit 8GiB -- uv run pytest -q -m "not modal"
```

Without any variable the whole suite still collects and runs; the model tests are skipped. Run model tests under the `jail` wrapper as above so a runaway test cannot exhaust your memory. If you cannot run them, say so in the pull request.

The `uv sync` default installs every stack, including image generation (about 2 GB with torch). For a lighter setup see [engine/README.md](engine/README.md).

## App (Swift 6, macOS 14+)

```sh
cd app
swift build
swift test            # no model or server needed; uses an in-process fake gateway
scripts/bundle.sh --no-engine   # assembles app/build/Silica.app
```

User-visible strings are localized in `Sources/SilicaKit/Resources/Localizable.xcstrings` (English and Russian). Add both when you add a string.

## Pull requests

1. Open an issue first for anything larger than a small fix, so we can agree on the approach.
2. Keep a change focused. Add or update tests; a bug fix should come with a test that fails without the fix.
3. Run the checks of every component you touched.
4. If you change the API, the config or the wire protocol, update the matching document in `docs/`.
5. Use [Conventional Commits](https://www.conventionalcommits.org/) for commit messages: `feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `perf:`, `chore:`, `ci:`; imperative mood, subject up to 72 characters.
6. Do not include benchmark numbers in a pull request without the machine, the model, the command and the raw output.

## Reporting bugs

Use the bug report template and include the version (`silica version`), your Mac model and RAM, macOS version, the model, and the relevant log lines. Report security problems privately, see [SECURITY.md](SECURITY.md).
