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

## Notes From Real Cloud Runs
- **VRAM vs. Utilization:** `blender-4.0-splash.blend` used only `~1.05 GB / 15.0 GB` VRAM at `1280×720` while keeping the T4 pinned at **`100%` utilization** — plenty of headroom for `1920×1080` or higher samples.
- **Colab Disconnect Safety:** Completed PNGs persist directly to `MyDrive/cloudrenderkit/work/<job>/frames/`, allowing instant zero-loss resume.
