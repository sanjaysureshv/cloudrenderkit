# Troubleshooting FAQ (Real Cloud GPU Bugs & Fixes)

Every item below came from real Kaggle `T4×2` and Google Colab `T4` test runs (plus multi-engine edge cases) and is enforced directly in CloudRenderKit.

## 1. Kaggle auto-unzipped my `.zip` upload (`Found 0 zip(s)` / `0 B` output)
Kaggle Datasets automatically extract `.zip` files into read-only `/kaggle/input/<dataset-name>/`.
**Built-in fix:** `find_kaggle_job()` checks for already-extracted `job.json` folders **first**, copies them into writable `/kaggle/working/cloudrenderkit_run/job_bundle`, and falls back to `*.zip` archives (or prints a diagnostic listing raw `index.html`, `scene.py`, or `*.blend` files found).

## 2. Multiple Kaggle datasets attached (`cloudrenderkit-repo` + `cloudrenderkit-job`)
If a job bundle also contains a Python `pyproject.toml`, naively grabbing the first `pyproject.toml` under `/kaggle/input` installs the wrong folder.
**Built-in fix:** `kaggle_render.ipynb` filters `pyproject.toml` matches for `name = "cloudrenderkit"`, installs via `pip` into writable `site-packages`, and avoids prepending read-only `/kaggle/input/.../src`. Avoid putting unrelated `.zip` archives inside your repo dataset.

## 3. HyperFrames / Headless Chrome silently falls back to CPU `SwiftShader` (`0% GPU` / ~4s per frame)
Passing a generic `CHROMIUM_FLAGS` env var is ignored by `hyperframes render`, causing Chrome on Linux containers to quietly fall back to software WebGL (`SwiftShader`).
**Built-in fix:**
- Notebooks install Linux Vulkan/EGL packages: `vulkan-tools libvulkan1 mesa-vulkan-drivers libegl1 libgl1 libgbm1`.
- `build_gpu_env()` exports `__GLX_VENDOR_LIBRARY_NAME=nvidia` and `__NV_PRIME_RENDER_OFFLOAD=1`.
- `run_hyperframes_with_nvenc_fallback()` passes **real CLI flags**: `hyperframes render --browser-gpu --gpu --workers 4` (plus optional `--resolution portrait-1440p` for native 2K DPR supersampling).
- If a container blocks NVENC hardware encoding, CloudRenderKit catches the error and retries with `--browser-gpu` alone (GPU WebGL capture + CPU x264 encode is still far faster than SwiftShader).
- `render_comp.mjs` inspects `UNMASKED_RENDERER_WEBGL` on startup and **aborts immediately (exit code 3)** if `SwiftShader` / `llvmpipe` is active unless `--allow-swiftshader` is explicitly passed.
- **Playwright ESM resolution:** When running `render_comp.mjs` from `site-packages`, Node resolves `import("playwright")` relative to `threejs_scripts/`. `render_comp.mjs` includes a `createRequire` fallback from CWD / `compDir`, and notebooks also install Playwright inside `threejs_scripts/` when writable.

## 4. Headless Blender `BLENDER_EEVEE_NEXT` triggers "Not Using GPU" on Colab
Running `EEVEE_NEXT` headless on Linux without a virtual display (`DISPLAY` / `WAYLAND_DISPLAY`) often fails to engage CUDA, leaving Colab's T4 idle.
**Built-in fix:**
- `blender_scripts/render_chunk.py` detects headless Linux + `EEVEE_NEXT` (and `BLENDER_EEVEE`) and **auto-switches to `CYCLES` GPU** with `use_adaptive_sampling = True`, `use_denoising = True` (falling back to `OPENIMAGEDENOISE` if OptiX denoiser is unavailable on Pascal P100), and strict `CUDA`/`OPTIX` device selection (preventing double-enabling the same physical GPU). Pass `--force-eevee` to override.
- It prints every enabled GPU name (`[cloudrenderkit] Using Cycles GPU backend=...; enabled devices: [...]`) and **exits with code 2** if GPU was requested and zero GPU devices were enabled (override with `--allow-cpu`).

## 5. Remotion, Manim & Motion Canvas runtime issues
- **Remotion:** Must pass `--entry-symbol <CompositionId>` if it differs from the job name. Notebooks locate `package.json` cleanly even when `scene.entry` points under `src/`, run `npm ci`/`npm install` there, ensure Chromium system libs, and normalize PNGs from `remotion_frames/` before FFmpeg `-14 LUFS` stitching.
- **Manim:** Notebooks install Cairo/Pango dev libs + `pip install manim`. Manim exports `.mp4` directly under `frames_dir/videos/` (not `frame_%04d.png`); the stitch cell copies the newest MP4 and runs `ffprobe`. Attach audio separately via FFmpeg if needed.
- **Motion Canvas:** Notebooks run `npm ci`/`npm install` and export a Vite production bundle to `frames_dir/motion_canvas_dist/` rather than invoking FFmpeg on missing PNGs.

## 6. GPU Sanity Gate & Live Progress Check
Run `cloudrenderkit gpu-check` (called automatically in both notebooks) before downloading Blender or starting a long render. It asserts `nvidia-smi` returns at least one GPU and aborts loudly otherwise.

To check **live GPU utilization, VRAM used, and finished frame count** from a terminal tab:

**Colab (`T4`):**
```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv && ls /content/drive/MyDrive/cloudrenderkit/work/<job>/frames/*.png 2>/dev/null | wc -l
```

**Kaggle (`T4×2` / `P100`):**
```bash
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv && ls /kaggle/working/frames/*.png 2>/dev/null | wc -l
```

Or check interrupted local PNG progress with:
```bash
cloudrenderkit status frames --frame-start 1 --frame-end 1800
```

## 7. OS-Specific CLI Issues (`kaggle.json`, Windows `PATH`, & `colab-mcp`)
- **Downloading `kaggle.json`:** Go to **Kaggle → Settings → API → Legacy API Credentials → Create Legacy API Key** (under `kaggle>=2.2.6` this shows as `auth_method: LEGACY_API_KEY` and works normally).
- **Windows (PowerShell):**
  - Save `kaggle.json` at `C:\Users\<you>\.kaggle\kaggle.json`.
  - If `python` opens the Microsoft Store stub, use `py -m pip install -e ".[kaggle]"` and `py -m cloudrenderkit ...`.
  - If `kaggle` or `cloudrenderkit` isn't recognized after install, add Python's `Scripts\` folder (printed in the pip warning) to your User `PATH`, then reopen PowerShell (or run `$env:Path += ";<path-to-Scripts>"`). CloudRenderKit also auto-detects `Scripts\kaggle.exe` and `sys.executable -m kaggle`.
  - Note: unsaved **draft** Kaggle notebooks return `404` on `kaggle kernels status` until saved/pushed as a batch version, and Kaggle limits accounts to **1 interactive GPU session** at a time.
- **macOS / Linux:** put `kaggle.json` at `~/.kaggle/kaggle.json` and run `chmod 600 ~/.kaggle/kaggle.json`.
- **Colab MCP (`googlecolab/colab-mcp`):** runs via `uvx` natively on Windows, macOS, and Linux.
- Always preview Kaggle submissions with `cloudrenderkit submit ... --dry-run` before uploading.

## 8. Missing external textures, HDRIs, or fonts in Blender
```bash
cloudrenderkit validate scene.blend
cloudrenderkit pack scene.blend --pack -o scene_kaggle.zip --target kaggle
```
Or inside Blender: **File → External Data → Pack Resources** and save.  
Note: Blender 3.0+ compresses `.blend` files with **zstd** by default; the pure-Python offline scanner detects the zstd header (and decompresses it automatically on Python 3.14+ via `compression.zstd`), while full texture checking runs whenever Blender is available on `PATH`.

## 9. Out-of-VRAM (OOM) crashes on 15 GB T4 GPUs
- Lower `Cycles` texture sizes or enable **Simplify → Texture Limit** before packing.
- On Kaggle `T4×2`, each GPU runs in its own isolated `CUDA_VISIBLE_DEVICES` process, so each process has ~15 GB VRAM (not 30 GB pooled).

## 10. Colab disconnected mid-render
Re-run the notebook cells with `RESUME = True`. Because `colab_render.ipynb` writes PNGs straight to `MyDrive/cloudrenderkit/work/<job_id>/frames/`, valid existing frames are automatically skipped and rendering resumes from the exact missing frame.

## 11. Terms of Service (ToS) Compliance
- **GitHub Actions:** `ci.yml` runs lint, schema validation, and unit tests **only** — never run Blender/Three.js renders on GitHub Actions.
- **Google Colab / Kaggle:** Use interactive/batch notebooks within published free-tier quotas. Never deploy keep-alive hacks, multi-account farms, or automated abuse scripts.
