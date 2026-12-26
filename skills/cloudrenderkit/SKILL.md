---
name: cloudrenderkit
description: Pack, validate, submit, monitor, fetch, and stitch hybrid local + free cloud (Kaggle T4x2 / P100 and Google Colab T4) batch renders for Blender (.blend), Three.js, HyperFrames, Remotion, Manim, and Motion Canvas using CloudRenderKit.
---

# CloudRenderKit Agent Skill

Use this skill whenever the user wants to render, pack, split, resume, or stitch **Blender**, **Three.js**, **HyperFrames**, **Remotion**, **Manim**, or **Motion Canvas** videos using **free Kaggle (`T4×2` / `P100`)**, **Google Colab (`T4`)**, or local hardware.

> **Both Kaggle and Colab work directly from chat once connected:** Use the official `kaggle` CLI for Kaggle (`submit` → `kaggle-status` → `fetch`) and Google's official `googlecolab/colab-mcp` MCP server for Colab — after a one-time setup, drive the entire render workflow right from chat without manual notebook copy-pasting.

## Supported Engines (All 6 Built-In)
- **Blender** (`kind=blender`, `engine=CYCLES` | `EEVEE_NEXT`) — `.blend` files (or folder with 1 `.blend`)
- **Three.js** (`kind=threejs`, `engine=THREEJS`) — `comp/` directories with `index.html` or `package.json`
- **HyperFrames** (`kind=threejs`, `engine=HYPERFRAMES`) — compositions using `hyperframes` / `data-composition`
- **Remotion** (`kind=remotion`, `engine=REMOTION`) — React projects with `remotion` / `@remotion/*` in `package.json` (`--entry-symbol <CompositionId>`)
- **Manim** (`kind=manim`, `engine=MANIM`) — Python `.py` scenes importing `manim` (`--entry-symbol <SceneClass>`)
- **Motion Canvas** (`kind=motion_canvas`, `engine=MOTION_CANVAS`) — TypeScript projects with `@motion-canvas/*` in `package.json`

## Standard Workflow (Always Prefer CLI & `--dry-run` First)
1. **Check environment / GPU:** `python -m cloudrenderkit doctor` (checks `blender`, `ffmpeg`, `ffprobe`, `node`, `npm`, `npx`, `hyperframes`, `manim`, `kaggle`, `colab`, `nvidia-smi`, `git`) and `python -m cloudrenderkit gpu-check` when rendering locally on GPU.
2. **Validate scene:** `python -m cloudrenderkit validate <source>`
3. **Pack your full animation bundle** (for `.blend` files, omit `--frame-start`/`--frame-end`/`--fps`/`--width`/`--height`/`--samples` to auto-detect them from the scene whenever Blender is installed; or pass explicit flags to override — no duration limit):
   ```bash
   python -m cloudrenderkit pack <source> -o job.zip \
     --target kaggle --chunks 2 \
     [--fps 30] [--frame-start 1] [--frame-end 1800] \
     [--engine CYCLES] [--device AUTO] [--samples 64] [--width 1920 --height 1080] \
     [--frame-step 1] [--audio music.mp3 --target-lufs -14] [--entry-symbol MyScene] [--pack]
   ```
4. **Inspect & verify chunk split:**
   - `python -m cloudrenderkit inspect job.zip`
   - `python -m cloudrenderkit split job.zip --chunks 2`
   - Check partial PNG progress anytime: `python -m cloudrenderkit status frames --frame-start 1 --frame-end 1800`
5. **Render locally (preview first):**
   - `python -m cloudrenderkit render local job.zip -o frames --gpus 0,1 --dry-run`
   - `python -m cloudrenderkit render local job.zip -o frames --gpus 0,1`
6. **Submit to Kaggle (official CLI, zero browser clicking):**
   - Works natively on **Windows** (`C:\Users\<you>\.kaggle\kaggle.json`; use `py -m pip install -e ".[kaggle]"` if `python` hits the Store stub — CloudRenderKit auto-detects `Scripts\kaggle.exe` and `python -m kaggle`), **macOS/Linux** (`~/.kaggle/kaggle.json`, `chmod 600`), and **Android Termux**.
   - Get `kaggle.json` via **Kaggle → Settings → API → Legacy API Credentials → Create Legacy API Key** (shows as `LEGACY_API_KEY` in `kaggle>=2.2.6`).
   - Preview first: `python -m cloudrenderkit submit job.zip --target kaggle --kaggle-user <user> --dry-run`
   - Submit (accepts `.zip` or unzipped job folder with `job.json`): `python -m cloudrenderkit submit job.zip --target kaggle --kaggle-user <user>` (add `--extra-dataset <user>/cloudrenderkit-repo` before GitHub push if needed)
   - Poll: `python -m cloudrenderkit kaggle-status <user>/<kernel-slug>`
   - Download: `python -m cloudrenderkit fetch <user>/<kernel-slug> -o output`
7. **Stitch / verify manually if needed:**
   - `python -m cloudrenderkit stitch frames -o final.mp4 --fps 30 --audio music.mp3 --target-lufs -14 --probe`
   - Or pull settings from the bundle: `python -m cloudrenderkit stitch frames --job job.zip -o final.mp4 --probe` (also supports `--frame-step` and `--audio-start`).

## Engine Output Notes
- **Blender / Three.js:** PNG sequences (`frame_%04d.png`) stitched via FFmpeg two-pass `-14 LUFS` `loudnorm` + `ffprobe`.
- **HyperFrames CLI:** Outputs MP4 directly with `--browser-gpu --gpu --workers 4` (+ automatic NVENC fallback) and `ffprobe`.
- **Remotion:** Renders PNGs to `remotion_frames/`; notebooks normalize sequence naming before FFmpeg `-14 LUFS` stitching.
- **Manim:** Outputs MP4 directly under `frames_dir/videos/`; notebooks copy to output MP4 and run `ffprobe`.
- **Motion Canvas:** Exports a Vite bundle to `frames_dir/motion_canvas_dist/` with a JSON build summary (not a raw PNG sequence).

## Non-Negotiable Cloud GPU Guardrails
- **Blender headless Linux:** Never leave `BLENDER_EEVEE_NEXT` active without a display — `render_chunk.py` auto-switches to `CYCLES` GPU with `use_adaptive_sampling = True`, `use_denoising = True` (`OPENIMAGEDENOISE` fallback on P100), strict CUDA/OptiX device selection, and exit code 2 if zero GPUs enabled.
- **Three.js / HyperFrames Linux:** Install `vulkan-tools libvulkan1 mesa-vulkan-drivers libegl1 libgl1 libgbm1`, export `__GLX_VENDOR_LIBRARY_NAME=nvidia` and `__NV_PRIME_RENDER_OFFLOAD=1`, use real `--browser-gpu --gpu --workers 4` CLI flags (with automatic NVENC fallback), and never silently accept `SwiftShader` (exit code 3).
- **Kaggle auto-unzip & multi-dataset:** Datasets automatically unpack `.zip` files into read-only `/kaggle/input/`; `find_kaggle_job()` handles both raw `.zip` and unzipped `job.json` folders and copies to writable `/kaggle/working/`. Notebooks filter `pyproject.toml` by `name = "cloudrenderkit"`.
- **Colab:** Works via browser 1-click **Open in Colab** + Drive queue (`MyDrive/cloudrenderkit/queue/`) or via Google's official MCP server ([`googlecolab/colab-mcp`](https://github.com/googlecolab/colab-mcp) via `uvx`, recommended for AI agents — works natively on Windows, macOS, and Linux with no WSL2).
- **ToS Compliance:** Never run renders on GitHub Actions, never add keep-alive scripts, and never rotate accounts.
