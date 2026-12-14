# Developing Quantum Image Studio

QIS is a SwiftUI app (`src/app`) that talks to a persistent MLX engine process (`src/engine`) over pipes. Product
documentation is in [README.md](README.md). Both packages depend on the suite's shared package **`../QuantumKit`**
(https://github.com/exalandru/Quantum-Kit), taken by relative path (`.package(path: "../../../QuantumKit")`): clone it as a sibling
directory of this repository before building anything. From the Kit, the app uses the products QuantumStore, QuantumModels,
QuantumRewriting, QuantumSafety, QuantumUI and QuantumUpdates (`src/app/Package.swift`); the engine uses QuantumRewriting and, from the
nested package `../QuantumKit/ContentFilter` (`.package(path: "../../../QuantumKit/ContentFilter")`), the product QuantumContentFilter
(`src/engine/Package.swift`). The Kit's `ContentFilter` directory must therefore be present too; it comes with the Kit checkout. No Kit
revision is pinned yet: build a release tag with the Kit at the commit it was released with.

## Layout

```text
src/app/                 SwiftPM package "QIS" (macOS 14+)
  Sources/QISCore        catalogue (image + video), settings, store (SQLite), queue, engine host, model source (leases on the
                         shared store), local conversion + pinned upstream downloads (Anima, H3-Image), importer, rewriter
  Sources/QISUI          SwiftUI views and AppModel
  Sources/QIS            @main app (App.swift)
  Sources/QISVerify      qis-verify: renders views to PNG for screenshots/visual checks
  Tests/                 QISCoreTests + FakeQISEngine (a scripted engine for host/queue tests)
  Info.plist  Makefile   bundle metadata (version 3.1.0; build = git commit count) and the .app assembly
src/engine/              SwiftPM package: MLX engine
  Sources/QISEngine      model families (Krea2 (+LoRA), Qwen21, Flux3, Ideogram46 (+IdeogramShared), H3Image, Anima,
                         Fibo2, Moss), LTX25 (video + audio), Wan22 (Wan 2.2 and SkyReels V3 R2V, video), VAE, text encoders, Rewrite (prompt rewriter session,
                         guarantees, prompts), converter, latent previews
  Sources/QISEngineServer  `qis-engine --serve`, JSON lines on stdio (see PROTOCOL.md)
  Sources/QISRewrite     `qis-rewrite`: dev CLI around the engine's Rewrite module; prompts live in Resources/rewrite/*.txt
  Sources/QISBench       qis-bench: convert / generate / measure CLI (dev only, not shipped)
  PROTOCOL.md MODEL-FORMAT.md FOOTPRINTS.md LTX25-FOOTPRINTS.md LTX25-PORT-NOTES.md LTX25-QUANT-TABLE.md
tools/goldens/           Python scripts that capture reference tensors (see "Goldens")
tools/bench/             footprints and quantization tooling, rewriter evaluation
scripts/                 DMG scripts, the icon packer and swift-test-guarded.sh (memory-guarded `swift test`)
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
`mlx.metallib` (MLX needs it next to the engine binary), `footprints.json`, `quantum-requirements.json`, `rewrite/` prompts, icon, ad-hoc signature).

Real-weight and golden tests: see "Real-weight tests" below. `QIS_REPO_ROOT` is read by qis-verify.
`QIS_DATA_ROOT` redirects app data; `QP_STORE_ROOT` redirects the model store (otherwise QuantumKit's `StoreLocation` decides: the per-user Library); `QIS_FAKE_RAM_GB` fakes the Mac's memory for
the precision recommendation (`Footprints.swift`).

README screenshots (`assets/screenshots/*.png`) are captured from a COPY of a real library, never the live one
(`sqlite3 qis.db ".backup <copy>/qis.db"` plus `images/`, `thumbnails/`, `settings.json` with `sidebarWidth` 280):
`QIS_DATA_ROOT=<copy> qis-verify --readme-shots "<project title prefix>" <out-dir>` writes `prompts.png`, `gallery.png`
and `light-table.png` at 1440x900 for the matching project with the most generations.

## Content filter (ADR 0008)

Where it runs: the ENGINE scores each output it writes (`QISEngine/ContentFilter`, request field `contentFilter`, `PROTOCOL.md`); the APP decides
(`QISCore/ContentFilter.swift`): with the filter on, the engine's `out` paths are in `Paths.quarantineDir` (a temp folder, not the library), a
passing output is moved into `images/` / `clips/`, a flagged or unchecked one stays in quarantine and in `Store.held` (memory, never the
database) until "Show anyway" (`Store.revealImage` / `revealClip`). On by default for every model; Settings turns it off except for the
models of `ContentFilterPolicy.requiredModelIDs` / `requiredFamilies` (Krea 2 + styles, FLUX.3 klein, Ideogram 4.6). Debug builds only:
`QUANTUM_CONTENT_FILTER=off` bypasses it. The classifier is the store model `content-filter-freepik` (required in `quantum-requirements.json`).
Tests: `ContentFilterTests` (app, FakeQISEngine verdicts via `FAKE_ENGINE_CF_FLAG_SEEDS` / `FAKE_ENGINE_CF_MODE`) and `ContentFilterRunnerTests`
(engine; the real-weights smoke needs `QUANTUM_CF_WEIGHTS` and `QUANTUM_CF_FIXTURES`, the folder of the fixture images). Older queue tests build their queue with
`GenerationQueue.unfiltered(...)`. Screenshots of the states: `QP_STORE_ROOT=<temp> QIS_QDS_PLAYGROUND_DIR=<empty dir> qis-verify --filter-shots <out-dir>`.

## Real-weight tests

One data root, `$QUANTUM_DEV_DATA/QIS` (`QUANTUM_DEV_DATA` is the folder that holds the developer data: set it, without it these tests skip); every default has one variable (`src/engine/Tests/QISTestSupport/RealWeights.swift` is the only place that knows the layout):

| What | Variable | Default |
|---|---|---|
| goldens, one folder per family (`ltx25`, `ideogram46`, ...) | `QIS_GOLDENS` | `$QUANTUM_DEV_DATA/QIS/goldens` |
| upstream checkpoints, one folder per family (`krea2`, `qwen21`, `fibo2/dev`, `fibo2/edit-turbo`, `ltx25/LTX-2.5`, ...) | `QIS_WEIGHTS`; a family's own folder: `QIS_<FAMILY>_SNAPSHOT`, `QIS_LTX25_REF`, `QIS_LTX25_TOKENIZER` | `$QUANTUM_DEV_DATA/QIS/weights` |
| converted models of published families (Krea 2, Qwen 2.1, LTX-2.5, the Stylus rewriter) | the shared model store: `QP_STORE_ROOT`, else `~/Library/Application Support/com.exalandru.common` (blobs where its `store.json` says) | read-only, installed by the Portal |
| converted model of an unpublished family (Ideogram 4.6) | `QIS_IDEOGRAM46_CONVERTED` | `$QUANTUM_DEV_DATA/QIS/converted/ideogram46-parity` |
| H3-Image text-encoder folder (the snapshot carries only the index) | `QIS_H3_TEXT_ENCODER` | none |
| Stylus quant (until `stylus-4b` is in the catalogue) | `QIS_STYLUS_DIR` | `$QUANTUM_DEV_DATA/QuantumStylus/quants/Stylus-4B-q8` |

A missing prerequisite never passes silently: the test skips with a message naming the family, the missing path and the variable that sets it. With `QIS_REQUIRE_WEIGHTS=1` (all families) or `QIS_REQUIRE_WEIGHTS=ltx25,krea2` the same condition **fails**. `make test-engine-real FAMILY=<name>` runs one family's real-weight classes in that strict mode through `scripts/swift-test-guarded.sh` (families: see `make help`). A green run proves nothing about a family unless it was run strict. Skips that are not data (the `qis-engine` binary not built, a repo fixture) stay plain skips.

## Goldens (how parity is proven)

Every engine family is a Swift port of a reference implementation. Correctness is established by tensor parity against
goldens dumped from the reference, stage by stage (text encoder, transformer step, VAE, end to end), not by eye.

- `tools/goldens/setup-venv.sh` builds `build/goldens-venv` (mflux 0.19 on MLX core 0.32.4, the core mlx-swift embeds;
  a different core changes bf16 results), `build/goldens-venv-mflux024` (FLUX 3) and `build/goldens-venv-ltx` (LTX-2.5,
  `setup-venv.sh:37`).
- `tools/goldens/<family>_capture.py --out <QIS_GOLDENS>/<family>` writes the goldens (`.safetensors`; LTX-2.5: `.npy`); the Swift parity
  tests read them from `QIS_GOLDENS`.
- Families without an mflux implementation (Anima, Qwen-Image 2.1) use the frozen reference port of the retired
  QDS server in `tools/goldens/reference/qds/`. Run those capture scripts with `PYTHONPATH=tools/goldens/reference`.
- `fit_latent_rgb.py` fits the latent-to-RGB projection used for live previews from the goldens.

## Converter and model format

QIS converts official Hugging Face snapshots on-device to prequantized MLX affine directories (q8/q6/q4, group size 64)
and deletes the originals after verification. Layout, manifest (`qis-model.json`) and versions are in
`src/engine/MODEL-FORMAT.md`. Only Anima and H3-Image are converted on the user's Mac: the app side is
`LocalConversionPipeline` (`LocalConversion.swift`: download the pinned upstream files from `UpstreamDownload.swift` into the
store's tmp, convert through the engine's `convert` op, verify, register as `local-conversion`, delete the originals);
every other model is published ready-made and installed by the shared Models sheet. The converter is `QISModelConverter`
in the engine. `qis-bench convert <family> --bits 8 --out DIR --snapshot DIR` runs it standalone (the publishing path).

Release rule: the shipped app reads no model bytes outside the shared store and its own folders. The old `modelsDirectory`,
`sourceCacheDirectory` and `h3TextEncoderDirectory` settings are retired (dropped on load, `Settings.swift`).

## Adding a model family

1. Engine: a folder under `src/engine/Sources/QISEngine/<Family>/` (config, conditioner, transformer, scheduler,
   latent creator, pipeline), VAE and text-encoder reuse where possible, converter support in `QISModelConverter`.
2. Goldens: `tools/goldens/<family>_capture.py`, then parity tests in `src/engine/Tests/QISEngineTests/` (text encoder,
   transformer, VAE, end to end) that must pass before anything else.
3. Protocol: wire the family in `QISEngineServer` (`EngineFamily` and the validation in `ProtocolIO.swift`, `EngineRunner`),
   then in `QISCore` add it to `ModelFamily` and `Catalogue.models` (label, status, capabilities: steps, size rules,
   references), to `ModelNeed.generation` (`ModelSource.swift`: the store model id(s) the job reads), to
   `Resources/quantum-requirements.json` (the Models sheet row) and to the job builders in `Queue.swift`. The repo, pinned
   revision, files and licence of a published model live in the shared catalogue (QuantumPublish), not in the app; a model the
   app converts itself needs a `LocalConversionSpec` and pinned `UpstreamSource` (`UpstreamDownload.swift`).
4. Footprints: measure peak memory per precision with `qis-bench`, add rows to `src/engine/FOOTPRINTS.md`, and regenerate
   `src/app/Sources/QISCore/Resources/footprints.json` with `tools/bench/generate_footprints.py`.
5. Latent preview: fit with `fit_latent_rgb.py` and add the matrix to `LatentPreview.swift`.
6. App tests (`Tests/QISCoreTests`) for catalogue, store jobs (`StoreJobTests`, golden job JSON) and request validation;
   update the README tables.

## Custom rewriter (developer setting)

The Enhance rewriter is the store Stylus 4B (`stylus-4b`) by default. **Settings → Models → "Use custom rewriter"** points it
at any local MLX model folder (persisted in UserDefaults, keys `qis.rewriter.customEnabled` /
`qis.rewriter.customFolder`). The queue builds the rewrite job from the folder with the model id
`custom-rewriter`: `model/config.json`, every `*.safetensors`, the safetensors index and `stylus.json` under
`model/`, the tokenizer files under `tokenizer/`; bits and group size come from the folder `config.json`
(`quantization.bits` / `quantization.group_size`).

The engine detects the prompt format from the files, not from the model id: a `stylus.json` marker with
`promptFormat: 1` (the Stylus weights) selects the verbatim system prompt + `Target:` turn, the HF-USAGE token
budgets, greedy decoding and the anima repetition penalty; no marker keeps the detailed per-target generic prompts.
An unknown `promptFormat` is an error. `qis-rewrite --model <folder> --serve` detects it the same way.

## Release steps

1. Set `CFBundleShortVersionString` in `src/app/Info.plist`. `CFBundleVersion` is not edited by hand: `make app` fills the
   `__BUILD__` placeholder with `git rev-list --count HEAD` (override with `BUILD=<n>`). The RC marker lives only in the
   tag `v<version>-rc.1` and the release name.
2. `make build`, `make test`, `make lint`. Verify one real network install on a clean account.
3. `make build-dmg` produces `dist/Quantum-Image-Studio-<version>.dmg` (reads the version from the built app). The
   background is committed (`assets/dmg/background*.png`); regenerate with `make dmg-background` and check it with
   `make dmg-preview` (writes `/tmp/qis-dmg-preview.png`). Finder dressing uses AppleScript and needs Automation permission;
   without it the DMG is still valid but plain.
4. Check the DMG: `hdiutil verify`, mount it, `codesign -v` the app, confirm `qis-engine`, `mlx.metallib`,
   `footprints.json`, `quantum-requirements.json` and `rewrite/` inside the bundle.
5. The app is ad-hoc signed, not notarized; say so in the release notes.

The local content filter (ADR 0008, section above) is implemented and forced on for the models whose licence requires it.

`make app-icon` renders the flat SVG tiers in `assets/icons/` (`icon.svg`, `icon-32.svg`, `icon-16.svg`) into
`assets/icons/png/` with headless Chrome, then repacks and round-trip-validates `assets/icons/icon.icns`.
