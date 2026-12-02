# Quantum Image Studio

![Prompts](assets/screenshots/prompts.png)

Quantum Image Studio (QIS) is a native macOS app that generates images entirely on your Mac. No account, no per-image cost,
and no prompt or image ever leaves the machine. Models run on Apple Silicon through MLX, inside a small engine process
that ships in the app.

- **Prompts**: a prompt box, a model picker and a feed of everything you generated, with live progress and cancel.
- **Gallery**: every picture of a project in justified rows that keep each image's own shape.
- **Light Table**: one image on a stage, the project as a filmstrip, prompt, settings and actions alongside.
- Reference images for editing and image-to-image on the models that support them, a local **Enhance** prompt rewriter,
  **Upscale** ×2 / ×4, projects, a pausable generation queue.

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
| Anima | 16 GB (q6) | 16 GB | 4.4 → 5.5 GB (q6 → q8) |
| FLUX 3 Image Klein | 16 GB | 24 GB | 6.1 → 10.5 GB |
| Krea 2 Turbo | 24 GB | 32 GB | 11.5 → 19.6 GB |
| Qwen-Image 2.1 | 24 GB | 32 GB | 10.5 → 17.6 GB |
| MOSS-Image | 24 GB~ | 24 GB~ | 9.1 → 15.1 GB~ |
| Fibo 2.0 | 24 GB~ | 24 GB~ | 12.5 → 22.6 GB~ |
| Ideogram 4 | 48 GB | 48 GB | 15.9 → 28.6 GB |
| H3-Image | 32 GB | 48 GB~ | 36.7 → 67.2 GB~ |

Free disk space for the model plus its download (see below) is needed while installing.

## Models and licences

Each model keeps its own licence; QIS shows it on the install sheet. Check it before commercial use.

| Model | Maker | Licence |
|---|---|---|
| [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo) | Krea | Krea |
| [Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) | Qwen | Qwen Research |
| [FLUX 3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) | Black Forest Labs | FLUX Kommunity |
| [Ideogram 4](https://huggingface.co/ideogram-ai/ideogram-4-fp8) | Ideogram | Ideogram |
| [H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) | MiniMax | MiniMax Community |
| [Anima](https://huggingface.co/circlestone-labs/Anima) | Circlestone Labs | Anima |
| [Fibo 2.0](https://huggingface.co/briaai/Fibo-2.0-dev) | Bria | CC BY-NC 4.0 (non-commercial) |
| [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | OpenMOSS | Apache-2.0 |
| Enhance rewriter: [Gemma 4 E4B](https://huggingface.co/mlx-community/gemma-4-e4b-it-4bit) | Google / MLX Community | Apache-2.0 |
| Upscalers: Real-ESRGAN ×4 (photo, anime) | Real-ESRGAN / MLX Community | BSD-3 |

QIS itself is Apache-2.0 (see [LICENSE](LICENSE)).

## Install

1. Download `Quantum-Image-Studio-3.0.0.dmg`, open it and drag **QIS** onto **Applications**.
2. The app is ad-hoc signed, not notarized. If macOS refuses to open it, clear the quarantine flag once with
   `xattr -dr com.apple.quarantine "/Applications/Quantum Image Studio.app"`, or right-click the app and choose Open.
3. Launch QIS.

## First run: installing a model

QIS ships no model weights. Pick a model in the picker and choose **Install**. The install sheet recommends a precision
for your Mac. QIS then:

1. downloads the official weights from Hugging Face into `<models>/.downloads/`,
2. converts them on your Mac to a quantized MLX format (q8, q6 or q4),
3. verifies the result and **deletes the originals**.

Afterwards only the converted model stays on disk. The Enhance rewriter and the upscalers install the same way, from
Settings or the first time you use them.

## Where your data lives

Everything is under `~/Library/Application Support/com.exalandru.qis/`:

| Path | Content |
|---|---|
| `qis.db` | projects, prompts, generation history |
| `images/`, `thumbnails/` | generated images and their thumbnails |
| `models/` | converted models (location changeable in Settings) |
| `settings.json` | preferences |
| `logs/engine.log` | engine log |

Set `QIS_DATA_ROOT` to use another root. The only network traffic is model downloads from Hugging Face.

## Importing a Quantum Diffusion Server library

QIS replaces Quantum Diffusion Server (QDS). On first launch, if the QIS library is empty and
`~/Library/Application Support/com.exalandru.qds/playground/` exists, QIS imports your projects, prompts and images
automatically. Repeat it any time with **Settings → Import → Import from Quantum Diffusion Server…**. The import copies the
QDS database to a temporary folder and reads the copy: QDS data is never modified, and importing twice does not duplicate
anything.

## Building from source

See [DEVELOPERS.md](DEVELOPERS.md).
