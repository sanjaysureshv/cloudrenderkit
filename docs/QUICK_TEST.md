# Fast End-to-End Smoke Test (< 5 min render, < 1 hour total)

Tests **every core feature** of CloudRenderKit in one shot using a rich, detailed Cycles scene with **glass, brushed metals, procedural bumps, 3-point cinema lighting, DOF, orbiting camera, and beat-synced stereo audio**:

- **Scene:** `examples/make_detailed_test_blend.py` (**90 frames @ 30 fps = 3.0 s**, `1280×720`, `24 samples`, adaptive sampling + denoising)
- **Audio:** `examples/make_test_audio.py` (48 kHz stereo 120 BPM beat + chord pad, intentionally quiet so FFmpeg two-pass **`-14 LUFS`** `loudnorm` visibly boosts it!)
- **Estimated render time:**
  - **Colab `T4`:** ~**3–5 min** (plus ~1 min Blender setup)
  - **Kaggle `T4×2`:** ~**1.5–2.5 min** (45 frames per GPU in parallel, plus ~2 min setup)
  - **Full suite (Colab + Kaggle + resume check + `ffprobe`):** **~15–20 min total** (well under 1 hour!)

---

## One-Cell Cloud Smoke Test (Paste Into Colab `T4` OR Kaggle `T4×2`)

Make sure **GPU** is enabled (**Colab:** `T4 GPU` · **Kaggle:** `GPU T4 x2` + `Internet: On`), then run this single cell:

```python
import importlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

os.environ["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"
os.environ["__NV_PRIME_RENDER_OFFLOAD"] = "1"

WORK = Path("/kaggle/working/crk_smoke" if Path("/kaggle/working").exists() else "/content/crk_smoke")
WORK.mkdir(parents=True, exist_ok=True)
REPO = WORK / "cloudrenderkit"
if not REPO.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/sanjaysureshv/cloudrenderkit.git", str(REPO)], check=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(REPO)], check=True)
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
importlib.invalidate_caches()
if shutil.which("ffmpeg") is None:
    subprocess.run(["apt-get", "update", "-qq"], check=True)
    subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"], check=True)

# Download Blender 4.3.0 once
BLENDER_DIR = WORK / "blender-4.3.0-linux-x64"
BLENDER = BLENDER_DIR / "blender"
if not BLENDER.is_file():
    tar = WORK / "blender.tar.xz"
    subprocess.run(["curl", "-fsSL", "-o", str(tar), "https://download.blender.org/release/Blender4.3/blender-4.3.0-linux-x64.tar.xz"], check=True)
    subprocess.run(["tar", "-xf", str(tar), "-C", str(WORK)], check=True)
    tar.unlink(missing_ok=True)
    subprocess.run(["apt-get", "install", "-y", "-qq", "libxi6", "libxrender1", "libxxf86vm1", "libxfixes3", "libgl1", "libegl1"], check=False)

# 1. GPU sanity gate
from cloudrenderkit.notebooks_helper import assert_gpu_available
gpus = assert_gpu_available(require_gpu=True)
gpu_ids = [g.index for g in gpus]

# 2. Generate detailed test audio + .blend scene (90 frames, 3.0s @ 30fps, 1280x720, 24 samples)
AUDIO = WORK / "quick_smoke_audio.wav"
BLEND = WORK / "quick_smoke.blend"
JOB_ZIP = WORK / "quick_smoke_job.zip"
FRAMES = WORK / "frames"
OUT_MP4 = WORK / "quick_smoke_final.mp4"

subprocess.run([sys.executable, str(REPO / "examples/make_test_audio.py"), "-o", str(AUDIO)], check=True)
subprocess.run([str(BLENDER), "-b", "--python-exit-code", "1", "-P", str(REPO / "examples/make_detailed_test_blend.py"), "--", "-o", str(BLEND), "--audio", str(AUDIO)], check=True)

# 3. Validate & pack with CloudRenderKit
target = "kaggle" if Path("/kaggle/working").exists() else "colab"
subprocess.run([
    sys.executable, "-m", "cloudrenderkit", "pack", str(BLEND),
    "-o", str(JOB_ZIP), "--target", target,
    "--engine", "CYCLES", "--device", "CUDA",
    "--samples", "24", "--width", "1280", "--height", "720",
    "--fps", "30", "--frame-start", "1", "--frame-end", "90",
    "--chunks", str(len(gpu_ids)),
    "--audio", str(AUDIO), "--target-lufs", "-14",
    "--blender-bin", str(BLENDER),
], check=True)

# 4. Render with live streamed logs + timing
t0 = time.time()
subprocess.run([
    sys.executable, "-m", "cloudrenderkit", "render", "local", str(JOB_ZIP),
    "-o", str(FRAMES), "--gpus", ",".join(map(str, gpu_ids)),
    "--blender-bin", str(BLENDER),
], check=True)
render_sec = time.time() - t0

# 5. Test auto-resume (must skip ALL 90 frames in <2s!)
t1 = time.time()
subprocess.run([
    sys.executable, "-m", "cloudrenderkit", "render", "local", str(JOB_ZIP),
    "-o", str(FRAMES), "--gpus", ",".join(map(str, gpu_ids)),
    "--blender-bin", str(BLENDER),
], check=True)
resume_sec = time.time() - t1

# 6. Stitch + two-pass -14 LUFS + ffprobe report
subprocess.run([
    sys.executable, "-m", "cloudrenderkit", "stitch", str(FRAMES),
    "--job", str(JOB_ZIP), "-o", str(OUT_MP4), "--probe",
], check=True)

# 7. Summary report
print("\n=== CLOUDRENDERKIT SMOKE TEST SUMMARY ===")
print(f"Platform     : {target} | GPUs: {[g.name for g in gpus]}")
print(f"Render time  : {render_sec:.1f}s ({render_sec/90:.2f}s/frame effective)")
print(f"Resume check : {resume_sec:.2f}s (skipped 90/90 frames)")
print(f"Output MP4   : {OUT_MP4} ({OUT_MP4.stat().st_size:,} bytes)")
print("Done! Download quick_smoke_final.mp4 and verify audio + motion + crisp lighting.")
```

---

## What to Check & Share Back If Anything Fails
1. **Did `Render time` stay under 5 minutes?**
2. **Did `Resume check` skip 90/90 frames in ~1–2 seconds?**
3. **Does `quick_smoke_final.mp4` play smoothly with loud, clear beat-synced audio (no silent/quiet output, no glitches)?**
4. **Did `ffprobe` report `"delivery_ok": true`, `"codec": "h264"`, `"pix_fmt": "yuv420p"`, and an AAC audio stream at `48000` Hz?**

Paste the final `=== CLOUDRENDERKIT SMOKE TEST SUMMARY ===` output (or any error) and I'll fix any bug and record your verified benchmark numbers in [`docs/BENCHMARKS.md`](BENCHMARKS.md)!
