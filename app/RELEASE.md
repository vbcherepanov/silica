# Releasing Silica.app

## What ships and what it expects

- The app is arm64-only: MLX runs on Apple silicon only, so an x86_64 slice would never work.
- The `silica` gateway is copied to `Contents/Resources/silica` and signed with the app (the app looks there first, then in `PATH`). A build with the engine uses `gateway/bin/silica` unless `SILICA_GATEWAY_BINARY=/path/to/silica` says otherwise; `--no-engine` builds carry a gateway only when that variable is set.
- **The Python engine runtime is inside the app** (`Contents/Resources/engine/python`, see "Engine runtime" below). The app starts its server with it by default, so a downloaded app serves models without any Python on the Mac. `--no-engine` builds the small app (about 11 MB) that needs a Python set in Settings > Server, as before.
- Which Python the server uses, in this order: the Python chosen in Settings > Server (if set), then the built-in runtime (if the bundle has one), then the `SILICA_ENGINE_PYTHON` variable the app was started with. Settings > Server shows which one is in use ("Built-in", with its Python and engine versions, or the custom path) and has a "Use the built-in Python" button that clears a custom choice. Before every start the app runs the chosen interpreter once (`python -B -c "import silica_engine"`); a runtime that does not start gets its own banner, not a request to fix a path.
- Not sandboxed. The entitlements file has one key, `com.apple.security.device.audio-input` (microphone for Try, speech to text; `NSMicrophoneUsageDescription` is in Info.plist). Everything else needs nothing beyond the hardened runtime: HTTPS, the Unix socket, the keychain and spawning `/bin/sh`, the gateway and Python. The runtime needs **no** entitlements in a Developer ID build (no JIT, no unsigned memory, no library-validation exception): every Mach-O file in it is signed by the same identity.
- Version and build number: `Packaging/version.env` (the only place).

## Engine runtime

Built by `scripts/engine-runtime.sh` (called by `scripts/bundle.sh`), reproducibly from the repository:

1. CPython 3.13.5 from python-build-standalone, fetched with `uv python install` (version in `Packaging/engine-runtime.env`), copied; its shared library is renamed away from the machine's path (`install_name_tool`).
2. The dependencies exactly as pinned by `engine/uv.lock` (`uv export --frozen` into `uv pip install --require-hashes`) for the extras `vision`, `audio`, `whispercpp`, `ctranslate2` (chat, embeddings and rerank need none). Image generation (`image`: mflux and torch) is not installed.
3. The engine itself, non-editable, from a copy of `engine/` (the sources are never touched).
4. Trimming: console scripts (absolute shebangs), headers, tk, pip and setuptools, test suites, and what `Packaging/engine-prune.txt` lists (below).
5. Scrubbing: build paths are removed from `_sysconfigdata*.py`, `direct_url.json` is deleted, and an audit fails the build if the machine's home, repository or Python paths remain in any file.
6. Precompiling with `compileall --invalidation-mode unchecked-hash`, so nothing is compiled at run time and Python never rewrites a `.pyc` in the sealed bundle. `co_filename` of the bytecode is a placeholder (`/silica/engine-runtime/...`), not a build path. A check fails the build if any `.pyc` is timestamp-based.
7. `runtime.json` (Python and engine versions, lock hash, extras, interpreter path) is written next to `bin` and `lib`; the app reads it for the settings screen.

When the built-in runtime is the one in use, the app starts the gateway with `PYTHONDONTWRITEBYTECODE=1` and `PYTHONNOUSERSITE=1` (the engines inherit them), and the preflight check runs `python -B`. Caches live outside the bundle: the prefix cache in `~/.cache/silica` (the gateway's `-cache-dir`), state in `~/Library/Application Support/silica`, temporary media in `TMPDIR`.

### Where it sits in the bundle: `Contents/Resources/engine`

Apple's nested-code rules decide it. `Contents/Frameworks` and `Contents/Helpers` (also `PlugIns`, `XPCServices`, `MacOS`) are nested-code locations: `codesign --verify --deep --strict` requires everything in them to be signed code or a bundle. A Python tree is 24,000 files, about 340 of them Mach-O; the rest are `.py`, `.pyc`, `.json` and data tables. Tried with a small tree in all three places: in `Frameworks` and in `Helpers` the first data file fails with `code object is not signed at all`; in `Resources` the app verifies, and changing a data file afterwards fails with `a sealed resource is missing or invalid`. So the tree goes to `Resources`: data files are sealed by hash in the app's `CodeResources`, and the Mach-O files, which codesign does not recurse into there, are signed one by one by `bundle.sh` before the app ("inside out") and each is verified afterwards. This is also where the gateway already lives, and notarisation scans every Mach-O file wherever it is. One consequence: nothing may be written into the tree after signing, which is why the bytecode is precompiled and the run-time variables above are set.

### Signing

`bundle.sh` signs every Mach-O file of the runtime (about 340, in parallel; 20 s with secure timestamps), then checks each: valid signature, hardened-runtime flag, and in a Developer ID build the Developer ID authority and a secure timestamp. Any failure stops the build. After the app is signed it runs the runtime from inside the bundle (`import silica_engine, mlx, mlx_vlm, mlx_audio, ...`), then checks that the app still verifies and that no file appeared in it.

An ad-hoc build (no `SILICA_SIGN_IDENTITY`) gives the interpreter the entitlement `com.apple.security.cs.disable-library-validation` (`Packaging/EngineRuntime.adhoc.entitlements`): ad-hoc signatures have no team, so the hardened runtime would refuse to load libpython. Developer ID builds do not use it.

### What is inside, what is left out

Inside: chat (MLX LM, with grammar-guided output), embeddings, rerank, vision (mlx-vlm), speech to text (mlx-audio: Parakeet, Nemotron, MLX Whisper; whisper.cpp in-process through pywhispercpp for ggml folders; faster-whisper/CTranslate2 folders), text to speech (mlx-audio: Kokoro, Qwen3-TTS, Chatterbox, KugelAudio).

Left out (each group in `Packaging/engine-prune.txt` has its reason; every line must still match something, so a lock change that renames a package fails the build instead of silently shipping it):

| Left out | Size | Effect |
|---|---|---|
| Image generation (mflux, torch; extra `image`) | about 2 GB | FLUX models are listed as unavailable with the reason "Image generation needs the engine's image extra ... Install the engine with that extra into a Python of your own, choose it in the server settings, then rescan" (Russian too). The user sets such a Python in Settings > Server; "Use the built-in Python" returns. The extra conflicts with the others (huggingface-hub, transformers), so it cannot be added to the bundle. |
| Japanese Kokoro text processing: pyopenjtalk, mojimoji, fugashi, jaconv, unidic-lite | 260 MB | The engine lists no `j*` voices when pyopenjtalk is missing; a request for one gets "Japanese and Chinese voices need a language pack that the Python built into the app does not include ...". pyopenjtalk and mojimoji have no wheels (they would be compiled on the build machine and embed its paths). |
| Chinese Kokoro text processing: jieba, cn2an, pypinyin, pypinyin-dict, ordered-set | 160 MB | Same, for `z*` voices (the engine gates them on jieba). |
| pandas, pyarrow, datasets, dill, multiprocess, xxhash | 175 MB | Training and data-set code of mlx-vlm, mlx-lm, mlx-audio; never imported when serving. |
| OpenCV | 67 MB | Video loading (the engine takes still images) and detector/segmentation models (SAM, RF-DETR, Janus). Such a model fails to load with `No module named 'cv2'` (see "Known gaps"). |
| onnxruntime, flatbuffers | 87 MB | Silero VAD of faster-whisper, used only with `vad_filter=True`; the engine never sets it. |
| fastapi, starlette, uvicorn, python-multipart, websockets, cryptography, hf-xet | 25 MB | HTTP servers of mlx-vlm and mlx-audio, their distributed mode, the Hub download accelerator. |
| babel locale tables except `root` and `en*` | 32 MB | Imported by a phonemizer dependency, never asked for a locale. |

The evidence is a static import scan of site-packages (who imports what, at module level or lazily) and a run-time trace (`PYTHONPROFILEIMPORTTIME` plus an audit hook on `open` and `import`) of one request per kind; none of the dropped modules or data files was touched. After the diet, chat, vision, text to speech (Kokoro, Qwen3-TTS, KugelAudio), speech to text (Parakeet, Nemotron, Whisper MLX, whisper.cpp ggml, faster-whisper), embeddings and rerank were run again.

### Programs the runtime does not contain (Homebrew)

- **GGUF chat models** are run by a supervised `llama-server` (llama.cpp). The engine looks for it in `--llama-server`, `SILICA_LLAMA_SERVER`, `PATH`, `/opt/homebrew/bin`, `/usr/local/bin`. It is not bundled. On a Mac without it the GGUF folder is listed as unavailable ("needs optional dependencies: llama-server ... brew install llama.cpp") and a request answers 400 `model_unavailable`; the app shows "GGUF models run in llama.cpp (llama-server), which the app does not include. Install it with Homebrew (brew install llama.cpp), then rescan." (Russian too), with the install command copyable. Nothing crashes. Checked by pointing `SILICA_LLAMA_SERVER` at a missing file.
- **ggml Whisper folders** need no program: they run inside the engine through pywhispercpp (whisper.cpp with Metal), which is in the runtime. Checked with `whisper-large-v3-turbo-ggml`.
- ffmpeg is optional: without it uploads are limited to WAV, FLAC, OGG and MP3, and the engine reports exactly that.

## One-time setup

Create an app-specific password at appleid.apple.com, then store a notary profile (prints `Credentials saved to Keychain.`):

```
xcrun notarytool store-credentials silica-notary --apple-id "you@example.com" --team-id "TEAMID" --password "app-specific-password"
```

Check the certificate is visible (prints one line with `Developer ID Application: ...`):

```
security find-identity -v -p codesigning
```

Building the engine runtime needs `uv` (and network on the first build: Python and about 1 GB of wheels, cached by uv afterwards), `rsync`, `install_name_tool` (Xcode command line tools) and a built gateway (`gateway/bin/silica`).

## Each release

Edit `Packaging/version.env`, then check the environment (prints `release.sh: environment OK`):

```
SILICA_SIGN_IDENTITY="Developer ID Application: Name (TEAMID)" SILICA_NOTARY_PROFILE=silica-notary scripts/release.sh --check
```

Build, sign, notarise, staple, package (prints two `status: Accepted`, `The staple and validate action worked!` for the app and the disk image, `accepted source=Notarized Developer ID` from `spctl`, and finally `Release ready: .../build/release/Silica-<version>.dmg`; the build takes about 1.5 minutes, notarising and packaging a 0.9 GB app takes longer):

```
SILICA_SIGN_IDENTITY="Developer ID Application: Name (TEAMID)" SILICA_NOTARY_PROFILE=silica-notary SILICA_GATEWAY_BINARY=/path/to/silica scripts/release.sh   # gateway built with: make -C gateway build VERSION=<version>
```

`scripts/release.sh --no-engine` releases the small app. Without the two variables, `scripts/bundle.sh` still builds an ad-hoc signed (hardened) `build/Silica.app` for local use; `scripts/bundle.sh --no-engine` builds the small one.

Before notarising, run the live check on the built app (needs model folders; one model at a time, each gateway is stopped by its PID; prints `verify-bundle: all checks passed`):

```
PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 scripts/verify-bundle.sh build/release/Silica.app /path/to/state /path/to/models /path/to/speech.wav /path/to/image.png 18600
```

It starts the gateway and the Python from inside the bundle, sends one request each for chat, vision, text to speech, speech to text, embeddings and rerank, then requires that `codesign --verify --deep --strict` still passes and that no file appeared in the bundle. Run it once without the two variables to prove that the precompiled bytecode alone keeps the bundle untouched. The state directory path must be short (a Unix socket path is limited to 103 bytes).

Publish in this order, because installed copies (0.2.1 and later) act on the last step:

1. The GitHub release `v<version>` with the disk image. Check that the download address answers.
2. The Homebrew cask: `version` and `sha256`.
3. The site: `release` in `site.config.json` (`version`, `file`, `size` in bytes, `sizeMb`, `sha256`, `notes`), `downloadUrl`, then build and deploy. The build writes `https://runsilica.com/updates.json`, which the app reads at launch and once a day. Deployed before step 1, it would offer an update that cannot be downloaded.

`notes` needs at least `en`; the app shows the interface language when it is there and English otherwise.

If notarisation says `Invalid`, read the reasons with `xcrun notarytool log <submission-id> --keychain-profile silica-notary`.

## Sizes (Developer ID build with the engine; Python 3.13.5, engine 0.1.0)

| | Size |
|---|---|
| `Silica.app` on disk (`du`) | 883 MB (860 MB of file data, 24,437 files) |
| of which `engine/python` | 838 MB (821 MB; 336 Mach-O files) |
| `Silica.app` without the engine (`--no-engine`) | 11 MB |
| zip (`ditto -c -k --keepParent`) | 323 MB |
| DMG, UDZO (zlib, default level) | 506 MB |
| DMG, UDZO with `-imagekey zlib-level=9` | 480 MB (97 s to write) |
| DMG, ULFO (lzfse) | 446 MB (19 s) |
| DMG, ULMO (lzma) | **393 MB** (160 s to write) |

`release.sh` writes the DMG as ULMO: the smallest, and macOS 10.15 and later read it (the app needs 14). The zip is smaller still (323 MB) but a signed, notarised app is delivered in a disk image.

Build time on an M2 Max: engine runtime 20 s with a warm uv cache; whole app 45 s ad-hoc, 85 s Developer ID (336 secure timestamps included).

## Known gaps

- Notarisation of the app with the engine runtime has not been run. `bundle.sh` makes the checks the notary service applies (every Mach-O hardened, timestamped, signed by the Developer ID, no entitlements, no pre-10.9 SDK), but only a submission proves it.
- The reason a model fails to load (for example `MissingExtra: No module named 'cv2'`) appears in the engine's log lines, but the gateway's load error does not carry it (`engine exited before accepting connections: exit status 1`), so the app can only show "The engine stopped while loading the model" for such a model. The app's rule for `No module named` is ready for when the gateway passes the cause on.
