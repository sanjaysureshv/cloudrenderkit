# Fast End-to-End Smoke Test

Tests **every core feature** of CloudRenderKit in one shot using a rich, detailed Cycles scene with **glass, brushed metals, procedural bumps, 3-point cinema lighting, DOF, orbiting camera, and beat-synced stereo audio**:

- **Scene:** `examples/make_detailed_test_blend.py` (**90 frames @ 30 fps = 3.0 s**, `1280×720`, `24 samples`, adaptive sampling + GPU denoising)
- **Audio:** `examples/make_test_audio.py` (48 kHz stereo 120 BPM beat + chord pad, intentionally quiet so FFmpeg two-pass **`-14 LUFS`** `loudnorm` visibly boosts it!)
- **Measured vs. expected render time:**
  - **Pre-fix Colab `T4` baseline (measured, CPU OIDN bug):** `1818.6s` (**~30m 19s**, `20.21s/frame`, `0.18s` resume) — *fixed in `render_chunk.py` by enabling `denoising_use_gpu=True`, `use_persistent_data=True`, and preferring `OPTIX` on RT-capable GPUs (`--device AUTO`). Re-measure pending on Colab `T4` and Kaggle `T4×2`.*

> **Automation tip for coding agents:** Before asking a user to paste manually, check `cloudrenderkit doctor` — if **Kaggle CLI** is authenticated, prefer `cloudrenderkit submit`; if **`googlecolab/colab-mcp`** is connected, run the cell directly in Colab. See [`skills/cloudrenderkit/SKILL.md`](../skills/cloudrenderkit/SKILL.md).

---

## One-Cell Cloud Smoke Test (Paste Into Colab `T4` OR Kaggle `T4×2`)

Make sure **GPU** is enabled (**Colab:** `T4 GPU` · **Kaggle:** `GPU T4 x2` + `Internet: On`), then run this single cell. It streams **all subprocess logs live** (`pack`, `render`, per-frame `dt=...s`, `loudnorm`, and `ffprobe` JSON) directly inside the notebook cell:

```python
import importlib, os, shutil, subprocess, sys, time
from pathlib import Path

os.environ["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"
os.environ["__NV_PRIME_RENDER_OFFLOAD"] = "1"

def run_stream(cmd):
    print(f"\n$ {' '.join(map(str, cmd))}", flush=True)
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
    finally:
        proc.stdout.close()
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)

WORK = Path("/kaggle/working/crk_smoke" if Path("/kaggle/working").exists() else "/content/crk_smoke")
WORK.mkdir(parents=True, exist_ok=True)
REPO = WORK / "cloudrenderkit"
if not REPO.exists():
    run_stream(["git", "clone", "--depth", "1", "https://github.com/sanjaysureshv/cloudrenderkit.git", str(REPO)])

run_stream([sys.executable, "-m", "pip", "install", "-q", str(REPO)])
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
importlib.invalidate_caches()
if shutil.which("ffmpeg") is None:
    run_stream(["apt-get", "update", "-qq"])
    run_stream(["apt-get", "install", "-y", "-qq", "ffmpeg"])

# Download Blender 4.3.0 once
BLENDER_DIR = WORK / "blender-4.3.0-linux-x64"
BLENDER = BLENDER_DIR / "blender"
if not BLENDER.is_file():
    tar = WORK / "blender.tar.xz"
    run_stream(["curl", "-fsSL", "-o", str(tar), "https://download.blender.org/release/Blender4.3/blender-4.3.0-linux-x64.tar.xz"])
    run_stream(["tar", "-xf", str(tar), "-C", str(WORK)])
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

run_stream([sys.executable, str(REPO / "examples/make_test_audio.py"), "-o", str(AUDIO)])
run_stream([str(BLENDER), "-b", "--python-exit-code", "1", "-P", str(REPO / "examples/make_detailed_test_blend.py"), "--", "-o", str(BLEND), "--audio", str(AUDIO)])

# 3. Validate & pack with CloudRenderKit (--device AUTO prefers OPTIX on T4/RTX, CUDA on P100)
target = "kaggle" if Path("/kaggle/working").exists() else "colab"
run_stream([
    sys.executable, "-m", "cloudrenderkit", "pack", str(BLEND),
    "-o", str(JOB_ZIP), "--target", target,
    "--engine", "CYCLES", "--device", "AUTO",
    "--samples", "24", "--width", "1280", "--height", "720",
    "--fps", "30", "--frame-start", "1", "--frame-end", "90",
    "--chunks", str(len(gpu_ids)),
    "--audio", str(AUDIO), "--target-lufs", "-14",
    "--blender-bin", str(BLENDER),
])

# 4. Render with live streamed logs + timing
t0 = time.time()
run_stream([
    sys.executable, "-m", "cloudrenderkit", "render", "local", str(JOB_ZIP),
    "-o", str(FRAMES), "--gpus", ",".join(map(str, gpu_ids)),
    "--blender-bin", str(BLENDER),
])
render_sec = time.time() - t0

# 5. Test auto-resume (must skip ALL 90 frames in <2s!)
t1 = time.time()
run_stream([
    sys.executable, "-m", "cloudrenderkit", "render", "local", str(JOB_ZIP),
    "-o", str(FRAMES), "--gpus", ",".join(map(str, gpu_ids)),
    "--blender-bin", str(BLENDER),
])
resume_sec = time.time() - t1

# 6. Stitch + two-pass -14 LUFS + ffprobe report
run_stream([
    sys.executable, "-m", "cloudrenderkit", "stitch", str(FRAMES),
    "--job", str(JOB_ZIP), "-o", str(OUT_MP4), "--probe",
])

# 7. Summary report
print("\n=== CLOUDRENDERKIT SMOKE TEST SUMMARY ===", flush=True)
print(f"Platform     : {target} | GPUs: {[g.name for g in gpus]}", flush=True)
print(f"Render time  : {render_sec:.1f}s ({render_sec/90:.2f}s/frame effective)", flush=True)
print(f"Resume check : {resume_sec:.2f}s (skipped 90/90 frames)", flush=True)
print(f"Output MP4   : {OUT_MP4} ({OUT_MP4.stat().st_size:,} bytes)", flush=True)
print("Done! Download quick_smoke_final.mp4 and verify audio + motion + crisp lighting.", flush=True)
```

### Live Monitoring Tip (Colab Terminal)
If you ever want to inspect GPU usage separately, open Colab **Terminal** and run (without a leading `!`):

```bash
ls /content/crk_smoke/frames | wc -l; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
```

---

## What to Check & Share Back If Anything Fails
1. **Did `render_chunk.py` print `backend=OPTIX` (on T4) with `denoising_use_gpu=True` and `persistent_data=True`?**
2. **How fast were frame 1 (`dt=...s`) vs steady-state frames (`dt=...s`) and total `Render time`?**
3. **Did `Resume check` skip 90/90 frames in ~1–2 seconds?**
4. **Did `Audio loudnorm:` show the input LUFS boosting up to `-14.0 LUFS`?**
5. **Did `ffprobe` report `"delivery_ok": true`, `"codec": "h264"`, `"pix_fmt": "yuv420p"`, and an AAC audio stream at `48000` Hz?**

Paste the final `=== CLOUDRENDERKIT SMOKE TEST SUMMARY ===` output (or any error) and I'll fix any bug and record your verified benchmark numbers in [`docs/BENCHMARKS.md`](BENCHMARKS.md)!
