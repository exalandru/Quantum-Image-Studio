# Quantum Image Studio

![Prompts](assets/screenshots/prompts.png)

Quantum Image Studio (QIS) is a native macOS app that generates images and short video clips, with sound, entirely on
your Mac. No account, no per-clip or per-image cost, and no prompt or image ever leaves the machine. Models run on Apple
Silicon through MLX, inside a small engine process that ships in the app.

- **Prompts**: a prompt box, a model picker and a feed of everything you generated, with live progress and cancel.
- **Video**: LTX-2.5 clips with sound, from a prompt, a first frame, or a first and last frame; Wan 2.2 clips without sound (TI2V-5B from a prompt or a first frame, I2V-A14B with Lightning from a first frame); SkyReels V3 R2V clips without sound from one to four reference images (the subject to keep, not a first frame). Image | Video switch in
  the composer, projects that mix images and clips, a gallery filter, one queue. Quantum Film Maker was merged into QIS
  (one app, one engine); QFM is retired.
- **Gallery**: every picture of a project in justified rows that keep each image's own shape.
- **Light Table**: one image on a stage, the project as a filmstrip, prompt, settings and actions alongside.
- Reference images for editing and image-to-image on the models that support them, a local **Enhance** prompt rewriter (Stylus 4B by default, for images and video, behind an input guard that checks your request first; Settings can point it at another local rewriter folder; it does not rewrite a request that asks for nude or sexual depictions of minors, and says so),
  projects, a pausable generation queue.
- **Content filter**: every generated image and clip is checked on your Mac. A flagged one is held blurred and is saved
  to your library only if you choose **Show anyway**. Settings can turn the filter off, except for models whose licence
  requires it (Krea 2 and its styles, FLUX.3 klein, Ideogram 4.6).
- **Quantum Portal** (optional) installs and updates the Quantum apps and manages the shared model store; QIS works without it. **Upscale in Quantum Upscaler** hands an image or a clip to Quantum Upscaler,
  the suite's upscaling app (QIS no longer upscales by itself).

| Gallery | Light Table |
|---|---|
| ![Gallery](assets/screenshots/gallery.png) | ![Light Table](assets/screenshots/light-table.png) |

## Requirements

- Apple Silicon Mac (M1 or later), macOS 14 or newer.
- Memory decides which models and precisions fit. QIS measures this Mac and recommends a precision per model. The table
  gives the smallest Mac memory each model needs at its lowest and at its highest offered precision (peak generation memory
  at the default resolution plus 8 GB of headroom, from `footprints.json`). `~` marks values that are estimated, not measured.

| Model | Lowest precision fits in | q8 fits in | Disk, q4 → q8 |
|---|---|---|---|
| Anima | 16 GB~ (q4) | 16 GB | 4.2~ → 5.5 GB |
| FLUX 3 Image Klein | 16 GB | 24 GB | 6.1 → 10.5 GB |
| Krea 2 Turbo | 24 GB | 32 GB | 11.5 → 19.6 GB |
| Qwen-Image 2.1 | 24 GB | 32 GB | 10.5 → 17.6 GB |
| MOSS-Image | 24 GB~ | 24 GB~ | 9.1 → 15.1 GB~ |
| Fibo 2.0 | 24 GB~ | 24 GB~ | 12.5 → 22.6 GB~ |
| Ideogram 4.6 Dev | 48 GB~ | 48 GB~ | 10.6 → 18.7 GB |
| H3-Image | 32 GB | 48 GB~ | 36.7 → 67.2 GB~ |
| LTX-2.5 (video with sound) | 64 GB~ | 96 GB | 33.1~ → 44.2 GB |

Wan 2.2 is published at q8, q6 and q4. Measured peak generation memory on a 96 GB Mac (headroom not included): TI2V-5B 14.8 GB at
832x480 and 32.4 GB at 1280x704, 121 frames; I2V-A14B Lightning 19.7 GB at 832x464 and 34.5 GB at 1248x720, 81 frames.
Disk: TI2V-5B 15.4 / 13.0 / 10.6 GB, I2V-A14B 40.4 / 32.2 / 24.0 GB (q8 / q6 / q4). SkyReels V3 R2V is published at q8, q6 and q4 too: 22.9 / 18.2 / 13.5 GB on disk; measured peak generation memory 22.5 GB at 848x480, 49 frames, 8 steps (about 11 minutes on the test Mac). The content filter model is small and installs with the app's
required models.

Free disk space for the model plus its download (see below) is needed while installing.

## Models and licences

Each model keeps its own licence; QIS shows it in the Models sheet and asks you to accept click-through licences before it installs or converts a model. Check it before commercial use.

| Model | Maker | Licence |
|---|---|---|
| [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo) | Krea | Krea |
| [Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) | Qwen | Qwen Research |
| [FLUX 3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) | Black Forest Labs | FLUX Kommunity |
| [Ideogram 4.6 Dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | Ideogram | Ideogram (click-through) |
| [H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) | MiniMax | MiniMax Community |
| [LTX-2.5 distilled](https://huggingface.co/Lightricks/LTX-2.5) (video with sound) | Lightricks | LTX-2.x Community License: free below a revenue threshold, commercial agreement above it; the model is gated on Hugging Face |
| [Wan 2.2 TI2V-5B and I2V-A14B](https://huggingface.co/Wan-AI) (video, no sound; I2V uses the LightX2V Lightning LoRAs) | Alibaba (Wan-AI), LightX2V | Apache-2.0 |
| [SkyReels V3 R2V](https://huggingface.co/Skywork/SkyReels-V3-R2V-14B) (video from reference images, no sound; Skywork Inside) | Skywork | Skywork Community License (click-through; read it before commercial use) |
| [Anima](https://huggingface.co/circlestone-labs/Anima) | Circlestone Labs | Anima |
| [Fibo 2.0](https://huggingface.co/briaai/Fibo-2.0-dev) | Bria | CC BY-NC 4.0 (non-commercial) |
| [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | OpenMOSS | Apache-2.0 |
| Enhance rewriter: Stylus 4B (`stylus-4b` in the model store) | Exalandru (fine-tuned from Google's Gemma 4 E4B) | Apache-2.0 |
| Krea 2 styles (nine LoRAs, Style button next to the Krea 2 Turbo picker) | Krea | Krea 2 Community (a Derivative of Krea 2 Turbo: its content filter applies) |

The style thumbnails in the composer are preview images by Krea, from the Krea 2 LoRA collection; they are shown only to pick a style.

QIS itself is Apache-2.0 (see [LICENSE](LICENSE)).

## Install

1. Download `Quantum-Image-Studio-3.1.0.dmg`, open it and drag **QIS** onto **Applications**.
2. The app is ad-hoc signed, not notarized. If macOS refuses to open it, go to **System Settings › Privacy & Security** and click **Open Anyway** (shown after the first launch attempt), or clear the quarantine flag once with
   `xattr -dr com.apple.quarantine "/Applications/Quantum Image Studio.app"`.
3. Launch QIS.

## First run: installing a model

![The Models sheet: image models with their licences, precisions and sizes](assets/screenshots/models.png)

QIS ships no model weights. Open **Models…** in the toolbar: the sheet lists the models QIS uses, shows each one's licence and
size, and installs them into the shared Quantum model store (other Quantum apps use the same copy). Most models are published
ready to use (q8, q6 or q4) and are downloaded as they are.

**Anima** is converted on your Mac. Choose **Get**, accept its licence (CircleStone Labs Non-Commercial), and QIS then:

1. downloads the pinned original files from Hugging Face (about 9.8 GB; every file is checked against its pinned SHA-256),
2. converts them on your Mac to a quantized MLX format (q8, q6 or q4; q4 is mixed 4-bit): both the Aesthetic and the Turbo transformer, the text
   encoder, the VAE and the tokenizers become one model, and the composer's Aesthetic / Turbo switch picks between them,
3. registers the result in the model store and **deletes the originals** (also when you cancel or the conversion fails).

Afterwards only the converted model stays on disk. Cancel works during the download and during the conversion.
**H3-Image** is converted the same way. Choose **Get** on the H3-Image row, accept MiniMax's licence (Community License Agreement: it is limited to a territory that excludes the European Union, the United Kingdom, the Republic of Korea and the United States, see the licence), and QIS then:

1. installs the published Qwen3-VL-32B text encoder at the same precision (a separate model in the store),
2. downloads the pinned H3-Image transformer, VAE and tokenizer from Hugging Face (about 68.6 GB; every file is checked against its pinned SHA-256),
3. converts them on your Mac (q8, q6 or q4) and registers the result, then deletes the originals (also when you cancel or the conversion fails).

The converted H3-Image uses its own tokenizer; its text encoder is the installed published one.

## Where your data lives

Everything is under `~/Library/Application Support/com.exalandru.qis/`:

| Path | Content |
|---|---|
| `qis.db` | projects, prompts, generation history |
| `images/`, `thumbnails/` | generated images and their thumbnails |
| `clips/`, `posters/` | generated video clips (`.mp4`) and their poster frames |
| `settings.json` | preferences |
| `logs/engine.log` | engine log |

Set `QIS_DATA_ROOT` to use another root. Models live in the shared model store, not in this folder: the index is at `QP_STORE_ROOT` when set, otherwise in `~/Library/Application Support/com.exalandru.common`, and the model files are wherever the Portal's Move Store put them (one setting for every Quantum app). The only network traffic is model downloads from Hugging Face and, unless you switch it off, one release check a day against api.github.com (it asks for the latest release and installs nothing). Turn the check off in **Settings → Updates → Tell me when a new version is available**.

## Importing a Quantum Diffusion Server library

QIS replaces Quantum Diffusion Server (QDS). On first launch, if the QIS library is empty and
`~/Library/Application Support/com.exalandru.qds/playground/` exists, QIS imports your projects, prompts and images
automatically. Repeat it any time with **Settings → Import → Import from Quantum Diffusion Server…**. The import copies the
QDS database to a temporary folder and reads the copy: QDS data is never modified, and importing twice does not duplicate
anything.

## Building from source

See [DEVELOPERS.md](DEVELOPERS.md). The app and the engine take the suite's shared package from a sibling directory: check out [Quantum-Kit](https://github.com/exalandru/Quantum-Kit) as `../QuantumKit` (next to this repository), including its `ContentFilter` sub-package, before you build. Parity tests and golden captures need upstream checkpoints: set `QUANTUM_DEV_DATA` to the folder that holds them; without it those tests skip.
