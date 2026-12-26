# Render Speed & Cost Benchmarks

> **Note:** Only real measured values are recorded here. Unmeasured targets remain marked *(Pending)* until completed on real hardware.

## Verified Test Scene
- **Scene:** `blender-4.0-splash.blend` (*"The Watercolor Bicycle Cafe"*, 32.28 MB, zstd-compressed)
- **Blender Version:** `4.3.0` (headless Linux)
- **Settings:** `CYCLES` · `1280×720` · `32 samples` · `adaptive_sampling=True` · `denoising=True` · `24 fps`
- **Test Slice:** `240 frames` (`10.0 s` MP4, `PNG 8-bit RGBA` → `libx264 -crf 16 -pix_fmt yuv420p +faststart`)

| Environment | Hardware | Backend | VRAM Used | GPU Util | Measured Speed | Projected 240f (10 s) | Est. Cost | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Google Colab (Free) | `1× Tesla T4` (15 GB) | CUDA | `1,051 MiB` | `100%` | ~10 frames in ~5 min *(incl. frame 1 kernel compile)* | ~80–100 min | \$0 | Early snapshot *(in progress)* |
| Kaggle Notebooks (Free) | `2× Tesla T4` (2×15 GB) | CUDA (2 chunks) | *(Pending)* | *(Pending)* | *(Pending)* | *(Pending)* | \$0 | Queued (`Version #1`) |
| Kaggle Notebooks (Free) | `1× P100` (16 GB) | CUDA | *(Pending)* | *(Pending)* | *(Pending)* | *(Pending)* | \$0 | Pending |
| Local CPU | *(Pending)* | CPU | — | — | *(Pending)* | *(Pending)* | \$0 (electricity) | Pending |
| Local GPU | *(Pending)* | OptiX / CUDA / HIP | *(Pending)* | *(Pending)* | *(Pending)* | *(Pending)* | \$0 (electricity) | Pending |
| SheepIt Render Farm | Community | Shared | — | — | *(Pending)* | *(Pending)* | Points / \$0 | Pending |

## Verified Smoke-Test Runs (`quick_smoke.blend`)
- **Scene:** `examples/make_detailed_test_blend.py` (`90 frames @ 30 fps = 3.0 s`, `1280×720`, `24 samples`, Cycles, glass + procedural metals + 3-point lighting + DOF + 48 kHz stereo audio)
- **Blender Version:** `4.3.0` (headless Linux)

| Environment | Hardware | Backend | Denoiser | Peak VRAM | Total Render | Effective Speed | Resume Check | Output MP4 | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Google Colab (Free) | `1× Tesla T4` (15 GB) | `CUDA` *(pre-fix)* | OIDN *(CPU default)* | `803 MiB` | `1818.6s` (~30m 19s) | `20.21s/frame` | `0.18s` (90/90 skipped) | `4,061,791` B (`delivery_ok: true`) | Verified baseline *(pre-GPU-denoise fix)* |
| Google Colab (Free) | `1× Tesla T4` (15 GB) | `AUTO` (`OPTIX`) | `OPTIX` *(GPU)* | *(Pending)* | *(Pending)* | *(Pending)* | *(Pending)* | *(Pending)* | Re-test pending |
| Kaggle Notebooks (Free) | `2× Tesla T4` (2×15 GB) | `AUTO` (`OPTIX`, 2 chunks) | `OPTIX` *(GPU)* | *(Pending)* | *(Pending)* | *(Pending)* | *(Pending)* | *(Pending)* | Pending |

## Notes From Real Cloud Runs
- **CPU OpenImageDenoise Bottleneck Found & Fixed:** In the initial Colab `T4` run (`CUDA`, without `denoising_use_gpu=True`), `nvidia-smi` polled `0%` GPU on 7 of 8 samples while `blender` stayed at `150%` CPU on Colab's 2-vCPU Xeon — causing `20.21s/frame`. `render_chunk.py` now sets `scene.cycles.denoising_use_gpu = True`, enables `scene.render.use_persistent_data = True`, and prefers `OPTIX` on RT-capable GPUs (`T4`/`L4`/`RTX`/`A100`) when `--device AUTO` is used (while skipping `OPTIX` on `P100`/`V100`/non-RT cards).
- **Subprocess Log Visibility in Colab:** Bare `subprocess.run(...)` hides stdout inside Colab cells. `docs/QUICK_TEST.md` now streams all command output live via `subprocess.Popen` + `flush=True`, and `stitch` logs measured input/target LUFS directly.
- **VRAM vs. Utilization (`blender-4.0-splash.blend`):** Used only `~1.05 GB / 15.0 GB` VRAM at `1280×720` while keeping the T4 pinned at **`100%` utilization** — plenty of headroom for `1920×1080` or higher samples.
- **Colab Disconnect Safety:** Completed PNGs persist directly to `MyDrive/cloudrenderkit/work/<job>/frames/`, allowing instant zero-loss resume.
