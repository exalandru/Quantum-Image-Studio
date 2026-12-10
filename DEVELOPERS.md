# Developing Quantum Image Studio

QIS is a SwiftUI app (`src/app`) that talks to a persistent MLX engine process (`src/engine`) over pipes. Product
documentation is in [README.md](README.md).

## Layout

```text
src/app/                 SwiftPM package "QIS" (macOS 14+)
  Sources/QISCore        catalogue, settings, store (SQLite), queue, engine host, installer, importer, rewriter
  Sources/QISUI          SwiftUI views and AppModel
  Sources/QIS            @main app (App.swift)
  Sources/QISVerify      qis-verify: renders views to PNG for screenshots/visual checks
  Tests/                 QISCoreTests + FakeQISEngine (a scripted engine for host/queue tests)
  Info.plist  Makefile   bundle metadata (version 3.0.0, build 300) and the .app assembly
src/engine/              SwiftPM package: MLX engine
  Sources/QISEngine      model families (Krea2, Qwen21, Flux3, Ideogram4, H3Image, Anima, Fibo2, Moss),
                         VAE, text encoders, upscaler, converter, latent previews
  Sources/QISEngineServer  `qis-engine --serve`, JSON lines on stdio (see PROTOCOL.md)
  Sources/QISRewrite     prompt rewriter (Gemma 4 E4B) + Resources/rewrite/*.txt prompts
  Sources/QISBench       qis-bench: convert / generate / measure CLI (dev only, not shipped)
  PROTOCOL.md MODEL-FORMAT.md FOOTPRINTS.md
tools/goldens/           Python scripts that capture reference tensors (see "Goldens")
tools/bench/             footprints and quantization tooling, rewriter evaluation
scripts/                 DMG scripts and the icon packer
assets/                  icons (icon.svg/icns/png), dmg background, screenshots
```

## Build and test

```sh
make build        # engine (release) + dist/Quantum Image Studio.app
make test         # engine suite, then app suite (several minutes each; they need the Metal GPU)
make lint         # ruff on tools/ and scripts/ (config: ruff.toml)
make install      # copy the app to /Applications (refuses while QIS runs)
make help         # all targets
```

`src/app/Makefile` is the app's own entry point (`make app` assembles `dist/Quantum Image Studio.app`: app binary, `qis-engine`,
`mlx.metallib` (MLX needs it next to the engine binary), `footprints.json`, `rewrite/` prompts, icon, ad-hoc signature).

Tests that need real weights, goldens or a built release engine **skip with a message** when those are absent. Paths come
from environment variables, e.g. `QIS_GOLDENS`, `QIS_KREA2_SNAPSHOT`, `QIS_QWEN21_SNAPSHOT`, `QIS_H3IMAGE_SNAPSHOT`,
`QIS_H3_TEXT_ENCODER` (optional dev text encoder for H3), `QIS_REWRITER_SOURCE_DIR`, `QIS_REPO_ROOT` (qis-verify).
Some defaults point at the author's machine under `$QUANTUM_DEV_DATA/...`; override them or let the tests skip.
`QIS_DATA_ROOT` redirects app data; `QIS_FAKE_RAM_GB` / `QIS_FAKE_FREE_GB` fake hardware for install-sheet checks.

README screenshots (`assets/screenshots/*.png`) are captured from a COPY of a real library, never the live one
(`sqlite3 qis.db ".backup <copy>/qis.db"` plus `images/`, `thumbnails/`, `settings.json` with `sidebarWidth` 280):
`QIS_DATA_ROOT=<copy> qis-verify --readme-shots "<project title prefix>" <out-dir>` writes `prompts.png`, `gallery.png`
and `light-table.png` at 1440x900 for the matching project with the most generations.

## Goldens (how parity is proven)

Every engine family is a Swift port of a reference implementation. Correctness is established by tensor parity against
goldens dumped from the reference, stage by stage (text encoder, transformer step, VAE, end to end), not by eye.

- `tools/goldens/setup-venv.sh` builds `build/goldens-venv` (mflux 0.19 on MLX core 0.32.4, the core mlx-swift embeds;
  a different core changes bf16 results) and `build/goldens-venv-mflux024` (FLUX 3).
- `tools/goldens/<family>_capture.py --out <goldens dir>/<family>` writes `.safetensors` goldens; the Swift parity
  tests load them through `Goldens` (`QIS_GOLDENS`).
- Families without an mflux implementation (Anima, Qwen-Image 2.1, Real-ESRGAN) use the frozen reference port of the retired
  QDS server in `tools/goldens/reference/qds/`. Run those capture scripts with `PYTHONPATH=tools/goldens/reference`.
- `fit_latent_rgb.py` fits the latent-to-RGB projection used for live previews from the goldens.

## Converter and model format

QIS converts official Hugging Face snapshots on-device to prequantized MLX affine directories (q8/q6/q4, group size 64)
and deletes the originals after verification. Layout, manifest (`qis-model.json`) and versions are in
`src/engine/MODEL-FORMAT.md`. The app side is `ModelInstaller` (download, convert via the engine, verify, delete
`<models>/.downloads/<id>`); the converter is `QISModelConverter` in the engine. `qis-bench convert <family> --bits 8 --out DIR
--snapshot DIR` runs it standalone.

Release rule: the shipped app reads nothing outside its own folders by default. `sourceCacheDirectory` and
`h3TextEncoderDirectory` in settings are optional, read-only developer sources and are `nil` by default.

## Adding a model family

1. Engine: a folder under `src/engine/Sources/QISEngine/<Family>/` (config, conditioner, transformer, scheduler,
   latent creator, pipeline), VAE and text-encoder reuse where possible, converter support in `QISModelConverter`.
2. Goldens: `tools/goldens/<family>_capture.py`, then parity tests in `src/engine/Tests/QISEngineTests/` (text encoder,
   transformer, VAE, end to end) that must pass before anything else.
3. Protocol: wire the family in `QISEngineServer` (`EngineRunner`) and add it to `ModelFamily` and `Catalogue.models`
   (repo, pinned revision, required files, precisions, capabilities, licence) in `QISCore`.
4. Footprints: measure peak memory per precision with `qis-bench`, add rows to `src/engine/FOOTPRINTS.md`, and regenerate
   `src/app/Sources/QISCore/Resources/footprints.json` with `tools/bench/generate_footprints.py`.
5. Latent preview: fit with `fit_latent_rgb.py` and add the matrix to `LatentPreview.swift`.
6. App tests (`Tests/QISCoreTests`) for catalogue, installer and request validation; update the README tables.

## Custom rewriter (developer setting)

The Enhance rewriter is the store Gemma 4 E4B by default. **Settings → Models → "Use custom rewriter"** points it
at any local MLX model folder (persisted in UserDefaults, keys `qis.rewriter.customEnabled` /
`qis.rewriter.customFolder`). The queue builds the rewrite job from the folder with the model id
`custom-rewriter`: `model/config.json`, every `*.safetensors`, the safetensors index and `stylus.json` under
`model/`, the tokenizer files under `tokenizer/`; bits and group size come from the folder `config.json`
(`quantization.bits` / `quantization.group_size`).

The engine detects the prompt format from the files, not from the model id: a `stylus.json` marker with
`promptFormat: 1` (the Stylus weights) selects the verbatim system prompt + `Target:` turn, the HF-USAGE token
budgets, greedy decoding and the anima repetition penalty; no marker keeps the detailed per-target Gemma prompts.
An unknown `promptFormat` is an error. `qis-rewrite --model <folder> --serve` detects it the same way.

## Release steps

1. Set the version in `src/app/Info.plist` (`CFBundleShortVersionString`, `CFBundleVersion`).
2. `make build`, `make test`, `make lint`. Verify one real network install on a clean account.
3. `make build-dmg` produces `dist/Quantum-Image-Studio-<version>.dmg` (reads the version from the built app). The
   background is committed (`assets/dmg/background*.png`); regenerate with `make dmg-background` and check it with
   `make dmg-preview` (writes `/tmp/qis-dmg-preview.png`). Finder dressing uses AppleScript and needs Automation permission;
   without it the DMG is still valid but plain.
4. Check the DMG: `hdiutil verify`, mount it, `codesign -v` the app, confirm `qis-engine`, `mlx.metallib`,
   `footprints.json` and `rewrite/` inside the bundle.
5. The app is ad-hoc signed, not notarized; say so in the release notes.

`make app-icon` renders the flat SVG tiers in `assets/icons/` (`icon.svg`, `icon-32.svg`, `icon-16.svg`) into
`assets/icons/png/` with headless Chrome, then repacks and round-trip-validates `assets/icons/icon.icns`.
