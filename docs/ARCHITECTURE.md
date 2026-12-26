# Architecture & `job.json` v1 Specification

## Python-only v1 vs. Python + Rust Hybrid

**Decision for v1: Python-only core (zero third-party runtime dependencies).**

- **Instant install everywhere:** works out-of-the-box in Google Colab, Kaggle, Windows, macOS, Linux, and Android Termux without compiling Rust toolchains or maintaining multi-platform binary wheels.
- **Single language across CLI, notebooks, and Blender `bpy` scripts:** lowers contributor friction for indie creators.
- **Future Rust upgrade path (`cli-rs`):** the versioned [`schemas/job.v1.schema.json`](../schemas/job.v1.schema.json) contract decouples packing/tracking from execution, so a fast Rust packer/daemon can later slot in without changing notebooks or workers.

## High-Level Data Flow

```mermaid
flowchart LR
    A[".blend / Three.js / HyperFrames / Remotion / Manim / Motion Canvas"] --> B["cloudrenderkit pack"]
    B --> C["job.zip + job.json v1"]
    C --> D{"Target"}
    D -->|Local| E["cloudrenderkit render local"]
    D -->|"Kaggle T4x2 / P100"| F["kaggle_render.ipynb / submit"]
    D -->|"Colab T4 + Drive"| G["colab_render.ipynb"]
    E --> H["PNG frames / MP4 / Vite dist"]
    F --> H
    G --> H
    H --> I["cloudrenderkit stitch (FFmpeg -14 LUFS) or ffprobe"]
    I --> J["H.264/AAC MP4 + ffprobe JSON"]
```

## Supported Engine Matrix

| `kind` | `engine` enum | Entry Detection | Runtime Deps (Linux cloud) | Render Artifact & Mastering |
| --- | --- | --- | --- | --- |
| `blender` | `CYCLES`, `EEVEE_NEXT` | `*.blend` file | Blender 4.3+, X11/GL libs (`OPENIMAGEDENOISE` fallback on P100) | PNG sequence → FFmpeg `-14 LUFS` MP4 + `ffprobe` |
| `threejs` | `THREEJS` | `index.html` / `package.json` | Node 22, Vulkan/EGL, Playwright Chromium | PNG sequence → FFmpeg `-14 LUFS` MP4 + `ffprobe` |
| `threejs` | `HYPERFRAMES` | `hyperframes` / `data-composition` | Node 22, Vulkan/EGL, `hyperframes` CLI | Direct MP4 (`--browser-gpu --gpu` w/ NVENC fallback) + `ffprobe` |
| `remotion` | `REMOTION` | `remotion` / `@remotion/*` deps | Node 22, Vulkan/EGL, `npm ci`/`npm install` | `remotion_frames/*.png` (0-based `--frames` shift) → normalized seq → FFmpeg `-14 LUFS` MP4 + `ffprobe` |
| `manim` | `MANIM` | `*.py` importing `manim` | Python `manim`, Cairo/Pango dev libs | Direct MP4 under `videos/` → copied + `ffprobe` |
| `motion_canvas` | `MOTION_CANVAS` | `@motion-canvas/*` deps | Node 22, Vulkan/EGL, `npm ci`/`npm install` | Vite bundle under `motion_canvas_dist/` + JSON report |

## Key Design Decisions

1. **Deterministic Chunk Splitting (`chunking.chunks`):** Frames are partitioned into balanced, contiguous, non-overlapping slices. Kaggle `T4×2` launches GPU 0 and GPU 1 in parallel via `CUDA_VISIBLE_DEVICES`.
2. **Safe Auto-Resume:** Every PNG frame file is verified for magic bytes (`\x89PNG`), valid `IHDR` chunk length, and `IEND` trailer before being skipped. Half-written frames from disconnects are automatically deleted and re-rendered.
3. **Kaggle Auto-Unzip & Multi-Dataset Compatibility:** `resolve_job_bundle()` and `find_kaggle_job()` handle both raw `.zip` uploads and Kaggle's auto-unzipped `/kaggle/input/<dataset>/` folder layout transparently, while notebooks filter attached `pyproject.toml` files by `name = "cloudrenderkit"`.
4. **Delivery-Grade Mastering:** FFmpeg encodes `libx264 -crf 16 -preset slow -pix_fmt yuv420p -movflags +faststart` and normalizes optional audio to **-14 LUFS** (`-1.5 dBTP`, `LRA 11`) using two-pass EBU R128 `loudnorm` (rejecting non-finite silent-audio JSON stats and falling back to single-pass). Supports `--job`, `--frame-step` (concat demuxer preserving NTSC/stepped timing), and `--audio-start` (`-ss`).
5. **Security & ToS Compliance:** `safe_extract_zip()` blocks ZipSlip path traversal, `render_comp.mjs` confines its ephemeral HTTP server strictly to `127.0.0.1` and inside `compDir`, and `.github/workflows/ci.yml` runs lint, schema checks, and unit tests only.

## Repository Layout

```text
cloudrenderkit/
├── .github/workflows/ci.yml          # Lint + schema check + tests only (no rendering!)
├── pyproject.toml                    # Zero-dep core package + optional extras (kaggle/manim/dev)
├── README.md
├── LICENSE                           # MIT
├── schemas/job.v1.schema.json        # Canonical job.json v1 JSON Schema
├── skills/cloudrenderkit/SKILL.md    # AI coding agent skill instructions
├── src/cloudrenderkit/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py                        # argparse CLI entrypoint (12 subcommands; doctor checks all tools)
│   ├── schema.py                     # Manifest models, validation, chunk planner
│   ├── blend_inspect.py              # Pure-Python .blend header & external-ref scanner
│   ├── packer.py                     # 6-engine validator + deterministic zip bundler
│   ├── resume.py                     # PNG integrity checks & missing-range coalescer
│   ├── renderer.py                   # Local/cloud multi-GPU runner + HyperFrames fallback
│   ├── stitcher.py                   # FFmpeg muxer (-14 LUFS) + ffprobe validator
│   ├── kaggle_api.py                 # Official Kaggle CLI submit/status/fetch helpers
│   ├── notebooks_helper.py           # Kaggle auto-unzip & GPU/Drive helpers
│   ├── blender_scripts/
│   │   ├── pack_check.py             # bpy external-asset audit & --pack script
│   │   └── render_chunk.py           # bpy Cycles/EEVEE_NEXT chunk renderer
│   └── threejs_scripts/
│       └── render_comp.mjs           # Node 22 + Playwright Chromium Vulkan/EGL renderer
├── notebooks/
│   ├── kaggle_render.ipynb           # Non-interactive Save & Run All worker (T4x2 / P100)
│   └── colab_render.ipynb            # Drive queue worker (T4)
├── examples/
│   ├── sample_job.json
│   └── sample_threejs_comp/
├── docs/
│   ├── assets/banner.jpg
│   ├── site/                         # Static AMOLED setup guide & synced SKILL.md + SVGs
│   ├── ARCHITECTURE.md
│   ├── TROUBLESHOOTING.md
│   └── BENCHMARKS.md
└── tests/                            # unittest/pytest suite (zero GPU required)
```
