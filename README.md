<p align="center">
  <img src="docs/assets/banner.jpg" alt="CloudRenderKit — Free hybrid local and cloud batch rendering toolkit" width="100%" />
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/sanjaysureshv/cloudrenderkit/blob/main/notebooks/colab_render.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" />
  </a>
  <a href="https://github.com/sanjaysureshv/cloudrenderkit/blob/main/notebooks/kaggle_render.ipynb">
    <img src="https://img.shields.io/badge/Kaggle-Notebook-20BEFF?style=flat&logo=kaggle&logoColor=white" alt="Kaggle Notebook" />
  </a>
  <a href="https://sanjaysureshv.github.io/cloudrenderkit/site/">
    <img src="https://img.shields.io/badge/Setup_Guide-Open_Site-000000?style=flat&logo=readme&logoColor=white" alt="Setup Guide — Open Site" />
  </a>
  <a href="docs/site/index.html">
    <img src="https://img.shields.io/badge/Local_Docs-docs%2Fsite-ea7600?style=flat" alt="Local Docs" />
  </a>
</p>

# CloudRenderKit

**Free hybrid local + cloud batch rendering toolkit for Blender, Three.js, HyperFrames, Remotion, Manim, and Motion Canvas.**

Pack your full animation once into a portable validated `.zip` with a `job.json` v1 manifest, split long renders (e.g., 1,800 frames / 60 s @ 30 fps) across **free Kaggle `T4×2` / `P100`**, **Google Colab `T4`**, or **local hardware**, auto-resume cleanly after disconnects, and master delivery-ready H.264/AAC MP4s with **-14 LUFS** audio normalization.

> **Control both Kaggle and Colab from chat:** Once connected one time, **both** platforms can be driven directly inside your coding agent chat — **Kaggle** via the official `kaggle` CLI (`submit` → `kaggle-status` → `fetch`), and **Google Colab** via Google's official [`googlecolab/colab-mcp`](https://github.com/googlecolab/colab-mcp) MCP server (no browser copy-pasting needed after setup; manual notebooks are always available too).

---

## Supported Engines (All 6 Built-In)

| Engine | `--kind` / `--engine` | Auto-detection | Notes |
| --- | --- | --- | --- |
| **Blender 4.3+** | `blender` / `CYCLES`, `EEVEE_NEXT` | `*.blend` file (or dir with 1 `.blend`) | Cycles CUDA/OptiX with adaptive sampling + denoising; auto-switches headless Linux `EEVEE_NEXT` to `CYCLES` GPU |
| **Three.js** | `threejs` / `THREEJS` | `index.html` or `package.json` | Node 22 + Playwright Chromium + Vulkan/EGL; aborts on silent `SwiftShader` |
| **HyperFrames** | `threejs` / `HYPERFRAMES` | `hyperframes` / `data-composition` | Real `--browser-gpu --gpu --workers 4` CLI flags with NVENC fallback |
| **Remotion** | `remotion` / `REMOTION` | `remotion` / `@remotion/*` in `package.json` | Pass `--entry-symbol <CompId>`; chunked PNG output stitched with `-14 LUFS` audio |
| **Manim** | `manim` / `MANIM` | `*.py` importing `manim` | Auto-detects `*Scene` subclass (or pass `--entry-symbol <SceneClass>`); outputs MP4 + `ffprobe` |
| **Motion Canvas** | `motion_canvas` / `MOTION_CANVAS` | `@motion-canvas/*` in `package.json` | Runs Node 22 + Vite production build into `motion_canvas_dist/` |

---

## Why CloudRenderKit?

| Pain point | How CloudRenderKit solves it |
| --- | --- |
| Missing textures/fonts after uploading `.blend` | `cloudrenderkit pack --pack` audits external assets (`bpy` + pure-Python fallback) |
| Kaggle auto-unzips `.zip` datasets | Notebooks & CLI read **both** `.zip` bundles and unzipped `/kaggle/input/` folders |
| Long full-length animations time out | Contiguous frame splitting (`GPU 0: 1–900`, `GPU 1: 901–1800` on `T4×2`) |
| Disconnects waste hours of rendering | PNG integrity verification (`IHDR` + `IEND`) skips valid frames & re-renders corrupt tails |
| Raw PNG sequences aren't ready to publish | FFmpeg two-pass **-14 LUFS** `loudnorm` + `libx264 -crf 16 -pix_fmt yuv420p +faststart` + `ffprobe` report |
| Silent `0% GPU` CPU fallbacks | `gpu-check`, Cycles CUDA/OptiX check, and WebGL `UNMASKED_RENDERER_WEBGL` abort gate |

---

## Quickstart

### 1. Install

Requires **Python 3.10+** (zero third-party runtime dependencies for the core CLI).

```bash
git clone https://github.com/sanjaysureshv/cloudrenderkit.git
cd cloudrenderkit
pip install -e .
cloudrenderkit doctor
```

*(Optional extras: `pip install -e ".[kaggle]"` for Kaggle CLI automation, `pip install -e ".[manim]"` for local Manim renders, `pip install -e ".[dev]"` for `pytest`, `ruff`, and `jsonschema`.)*

### 2. Pack a scene

**Blender (`.blend`, any length — replace `1`–`1800` with your scene's actual frame range):**
```bash
cloudrenderkit validate scene.blend
cloudrenderkit pack scene.blend -o scene_kaggle.zip \
  --target kaggle --engine CYCLES --device AUTO --samples 64 \
  --width 1920 --height 1080 --fps 30 \
  --frame-start 1 --frame-end 1800 --chunks 2 \
  --audio soundtrack.wav --target-lufs -14 --pack
```
*(There is **no duration limit** — pass whatever `--frame-start` and `--frame-end` your scene has, or **omit** `--frame-start`/`--frame-end`/`--fps`/`--width`/`--height`/`--samples` and CloudRenderKit auto-reads them from your `.blend` whenever Blender is installed.)*

**Three.js / HyperFrames (`comp/`):**
```bash
cloudrenderkit pack examples/sample_threejs_comp -o demo_kaggle.zip \
  --target kaggle --width 1280 --height 720 --fps 30 \
  --frame-start 1 --frame-end 90 --chunks 2
```

**Remotion / Manim / Motion Canvas:**
```bash
cloudrenderkit pack my_remotion_app -o remotion.zip --target kaggle --entry-symbol MainComp --frame-start 1 --frame-end 900 --chunks 2
cloudrenderkit pack scenes/explainer.py -o manim.zip --target colab --entry-symbol DemoScene --fps 30 --chunks 1
cloudrenderkit pack my_motion_canvas -o mc.zip --target kaggle --chunks 1
```

### 3. Inspect, preview splits & check resume progress

```bash
cloudrenderkit inspect demo_kaggle.zip
cloudrenderkit split demo_kaggle.zip --chunks 2
cloudrenderkit status frames --frame-start 1 --frame-end 1800
```

### 4. Render locally OR on free cloud GPUs

**Local (multi-GPU + auto-resume):**
```bash
cloudrenderkit gpu-check
cloudrenderkit render local scene_kaggle.zip -o frames --gpus 0,1
# Preview exact commands without running Blender/Node/Manim:
cloudrenderkit render local scene_kaggle.zip -o frames --gpus 0,1 --dry-run
```

**Kaggle (`T4×2` / `P100`) — 1-Command CLI Automation (recommended):**
Works natively on **Windows, macOS, and Linux**:
- Download `kaggle.json` from **Kaggle → Settings → API → Legacy API Credentials → Create Legacy API Key** (shows as `auth_method: LEGACY_API_KEY` under `kaggle>=2.2.6`, works normally).
- **Windows (PowerShell):** save `kaggle.json` to `C:\Users\<you>\.kaggle\kaggle.json` *(if `python` opens the Microsoft Store, use `py -m pip install -e ".[kaggle]"` and add Python's `Scripts\` folder to User `PATH`, then reopen PowerShell — CloudRenderKit also auto-detects `Scripts\kaggle.exe` / `-m kaggle`)*
- **macOS / Linux:** save `kaggle.json` to `~/.kaggle/kaggle.json` and run `chmod 600 ~/.kaggle/kaggle.json`

```bash
pip install -e ".[kaggle]"
cloudrenderkit submit scene_kaggle.zip --target kaggle --kaggle-user <your-kaggle-user> --dry-run
cloudrenderkit submit scene_kaggle.zip --target kaggle --kaggle-user <your-kaggle-user>
cloudrenderkit kaggle-status <your-kaggle-user>/crk-run-scene-kaggle
cloudrenderkit fetch <your-kaggle-user>/crk-run-scene-kaggle -o output
```
*(Pre-push tip: pass `--extra-dataset <your-kaggle-user>/cloudrenderkit-repo` if the repo is not yet pushed to GitHub. Manual web UI option: upload `scene_kaggle.zip` as a private Dataset, import [`notebooks/kaggle_render.ipynb`](notebooks/kaggle_render.ipynb) with GPU accelerator + Internet enabled, and click **Save & Run All** — handles all 6 engines, auto-unzip, and exports `/kaggle/working/render_final.mp4` + `ffprobe_report.json`.)*

**Google Colab (`T4` + Drive Queue):**
1. Drop `scene_colab.zip` into `MyDrive/cloudrenderkit/queue/`.
2. **Browser (1-click):** open [`notebooks/colab_render.ipynb`](notebooks/colab_render.ipynb) with T4 GPU runtime (or use the **Open in Colab** badge above) and click **Run all**.
3. **AI Agent automation (recommended — works on Windows, macOS, and Linux, no WSL2):** connect Google's official [`googlecolab/colab-mcp`](https://github.com/googlecolab/colab-mcp) server via `uvx`:
   ```json
   {
     "mcpServers": {
       "colab-proxy-mcp": {
         "command": "uvx",
         "args": ["git+https://github.com/googlecolab/colab-mcp"],
         "timeout": 30000
       }
     }
   }
   ```
   Blender 4.3+ is cached in Drive, PNG frames persist across disconnects, and the final MP4 + probe JSON save to `MyDrive/cloudrenderkit/output/`.

**Phone (Android / iPhone) — No Termux Required:**
- **Colab (browser):** upload `job.zip` to `MyDrive/cloudrenderkit/queue/` via the Drive app, open [`colab_render.ipynb`](https://colab.research.google.com/github/sanjaysureshv/cloudrenderkit/blob/main/notebooks/colab_render.ipynb) (Desktop site), select **T4 GPU → Run all**, and download the MP4 from `output/`.
- **Kaggle (browser — safe to lock phone):** upload `job.zip` as a private Dataset on `kaggle.com`, import [`notebooks/kaggle_render.ipynb`](notebooks/kaggle_render.ipynb), enable **GPU T4 x2 + Internet**, and tap **Save Version → Save & Run All**.
- **Optional Android CLI (Termux from F-Droid):** install Python + Git, place `~/.kaggle/kaggle.json`, and run `cloudrenderkit pack`, `submit`, `kaggle-status`, and `fetch` straight from Termux.

### 5. Stitch & master manually (optional)

```bash
cloudrenderkit stitch frames -o final.mp4 --fps 30 --audio soundtrack.wav --target-lufs -14 --probe
# Or read fps, pattern, frame_step, start_number, and audio directly from a packed job:
cloudrenderkit stitch frames --job scene_kaggle.zip -o final.mp4 --probe
```
*(Optional flags: `--frame-step`, `--audio-start`, `--crf`, `--single-pass`, `--dry-run`. `cloudrenderkit submit` also accepts an unzipped job folder containing `job.json`, and `cloudrenderkit validate` dispatches all 6 engines.)*

---

## Supported Agents

Works with **any CLI coding agent** — if it reads `SKILL.md` or runs terminal commands, it works with CloudRenderKit.  
Drop [`skills/cloudrenderkit/SKILL.md`](skills/cloudrenderkit/SKILL.md) ([direct download](https://sanjaysureshv.github.io/cloudrenderkit/site/assets/SKILL.md)) into your agent's skills directory so it automatically follows all engine flags, `--dry-run` safety, and cloud GPU guardrails.

<p>
  <a href="https://docs.anthropic.com/en/docs/claude-code"><img src="https://img.shields.io/badge/Claude%20Code-0d1117?style=flat&logo=claude&logoColor=white" alt="Claude Code" /></a>
  <a href="https://github.com/openai/codex"><img src="https://img.shields.io/badge/OpenAI%20Codex-0d1117?style=flat&logo=openai&logoColor=white" alt="OpenAI Codex" /></a>
  <a href="https://cursor.com"><img src="https://img.shields.io/badge/Cursor-0d1117?style=flat&logo=cursor&logoColor=white" alt="Cursor" /></a>
  <a href="https://github.com/features/copilot"><img src="https://img.shields.io/badge/GitHub%20Copilot-0d1117?style=flat&logo=githubcopilot&logoColor=white" alt="GitHub Copilot" /></a>
  <a href="https://kilo.ai"><img src="https://img.shields.io/badge/Kilo%20Code-0d1117?style=flat&logo=visualstudiocode&logoColor=white" alt="Kilo Code" /></a>
  <a href="https://github.com/badlogic/pi-mono"><img src="https://img.shields.io/badge/pi-0d1117?style=flat&logo=gnubash&logoColor=white" alt="pi" /></a>
  <a href="https://cline.bot"><img src="https://img.shields.io/badge/Cline-0d1117?style=flat&logo=cline&logoColor=white" alt="Cline" /></a>
  <a href="https://windsurf.com"><img src="https://img.shields.io/badge/Windsurf-0d1117?style=flat&logo=windsurf&logoColor=white" alt="Windsurf" /></a>
  <a href="https://devin.ai"><img src="https://img.shields.io/badge/Devin-0d1117?style=flat&logo=codeium&logoColor=white" alt="Devin" /></a>
  <a href="https://antigravity.google"><img src="https://img.shields.io/badge/Antigravity%20CLI%20%2F%20IDE-0d1117?style=flat&logo=google&logoColor=white" alt="Antigravity CLI / IDE" /></a>
  <a href="https://github.com/All-Hands-AI/OpenHands"><img src="https://img.shields.io/badge/OpenHands-0d1117?style=flat&logo=github&logoColor=white" alt="OpenHands" /></a>
  <a href="https://opencode.ai"><img src="https://img.shields.io/badge/OpenCode-0d1117?style=flat&logo=opencode&logoColor=white" alt="OpenCode" /></a>
  <a href="https://github.com/NousResearch/hermes-agent"><img src="https://img.shields.io/badge/Hermes%20Agent-0d1117?style=flat&logo=github&logoColor=white" alt="Hermes Agent" /></a>
  <a href="https://roocode.com"><img src="https://img.shields.io/badge/Roo%20Code-0d1117?style=flat&logo=github&logoColor=white" alt="Roo Code" /></a>
  <a href="https://aider.chat"><img src="https://img.shields.io/badge/Aider-0d1117?style=flat&logo=python&logoColor=white" alt="Aider" /></a>
  <a href="https://jules.google"><img src="https://img.shields.io/badge/Google%20Jules-0d1117?style=flat&logo=google&logoColor=white" alt="Google Jules" /></a>
  <a href="https://zed.dev"><img src="https://img.shields.io/badge/Zed-0d1117?style=flat&logo=zedindustries&logoColor=white" alt="Zed" /></a>
  <a href="https://github.com/block/goose"><img src="https://img.shields.io/badge/Goose-0d1117?style=flat&logo=github&logoColor=white" alt="Goose" /></a>
  <a href="https://ampcode.com"><img src="https://img.shields.io/badge/Amp-0d1117?style=flat&logo=sourcegraph&logoColor=white" alt="Amp" /></a>
  <a href="https://replit.com/ai"><img src="https://img.shields.io/badge/Replit%20Agent-0d1117?style=flat&logo=replit&logoColor=white" alt="Replit Agent" /></a>
  <a href="https://github.com/google-gemini/gemini-cli"><img src="https://img.shields.io/badge/Gemini%20CLI-0d1117?style=flat&logo=googlegemini&logoColor=white" alt="Gemini CLI" /></a>
  <a href="https://github.com/usestrix/strix"><img src="https://img.shields.io/badge/Strix-0d1117?style=flat&logo=github&logoColor=white" alt="Strix" /></a>
  <a href="https://github.com/openclaw/openclaw"><img src="https://img.shields.io/badge/OpenClaw-0d1117?style=flat&logo=github&logoColor=white" alt="OpenClaw" /></a>
  <a href="https://www.jetbrains.com/junie/"><img src="https://img.shields.io/badge/JetBrains%20Junie-0d1117?style=flat&logo=jetbrains&logoColor=white" alt="JetBrains Junie" /></a>
  <a href="https://kiro.dev"><img src="https://img.shields.io/badge/AWS%20Kiro-0d1117?style=flat&logo=amazonwebservices&logoColor=white" alt="AWS Kiro" /></a>
  <a href="https://www.augmentcode.com"><img src="https://img.shields.io/badge/Augment%20Code-0d1117?style=flat&logo=augmentcode&logoColor=white" alt="Augment Code" /></a>
  <a href="https://github.com/Factory-AI/factory"><img src="https://img.shields.io/badge/Factory%20AI%20Droid-0d1117?style=flat&logo=github&logoColor=white" alt="Factory AI Droid" /></a>
  <a href="https://zencoder.ai"><img src="https://img.shields.io/badge/Zencoder-0d1117?style=flat&logo=visualstudiocode&logoColor=white" alt="Zencoder" /></a>
  <a href="https://www.codegpt.co"><img src="https://img.shields.io/badge/CodeGPT-0d1117?style=flat&logo=openai&logoColor=white" alt="CodeGPT" /></a>
  <a href="https://www.tabnine.com"><img src="https://img.shields.io/badge/Tabnine-0d1117?style=flat&logo=tabnine&logoColor=white" alt="Tabnine" /></a>
  <a href="https://www.continue.dev"><img src="https://img.shields.io/badge/Continue-0d1117?style=flat&logo=visualstudiocode&logoColor=white" alt="Continue" /></a>
  <a href="https://github.com/QwenLM/qwen-code"><img src="https://img.shields.io/badge/Qwen%20Code-0d1117?style=flat&logo=alibabacloud&logoColor=white" alt="Qwen Code" /></a>
  <a href="https://github.com/mistralai/mistral-vibe"><img src="https://img.shields.io/badge/Mistral%20Vibe-0d1117?style=flat&logo=mistralai&logoColor=white" alt="Mistral Vibe" /></a>
  <a href="https://www.codebuff.com"><img src="https://img.shields.io/badge/Codebuff-0d1117?style=flat&logo=gnubash&logoColor=white" alt="Codebuff" /></a>
  <a href="https://qoder.com"><img src="https://img.shields.io/badge/Qoder-0d1117?style=flat&logo=visualstudiocode&logoColor=white" alt="Qoder" /></a>
  <a href="skills/cloudrenderkit/SKILL.md"><img src="https://img.shields.io/badge/%2B%20any%20CLI%20agent-161b22?style=flat&logo=gnubash&logoColor=white" alt="+ any CLI agent" /></a>
</p>

---

## Documentation

- **Setup Website:** [`sanjaysureshv.github.io/cloudrenderkit/site/`](https://sanjaysureshv.github.io/cloudrenderkit/site/) *(source: [`docs/site/index.html`](docs/site/index.html))*
- **Architecture & `job.json` v1:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`schemas/job.v1.schema.json`](schemas/job.v1.schema.json)
- **Troubleshooting FAQ:** [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md)
- **Measured Benchmarks:** [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)

## Roadmap (Post-MVP)

- [ ] **Rust packer/daemon (`cli-rs`)** for parallel hashing, zipping, and worker supervision using `job.json` v1
- [ ] **Render time & VRAM estimator** (dry-run 3 sample frames at 10% / 50% / 90%)
- [ ] **Webhook notifier** (Discord / Telegram) + lightweight web status dashboard
- [ ] **Poly Haven CC0 HDRI/PBR auto-fetcher** inside `job.json` to keep uploads tiny
- [ ] **Completed benchmark table** in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)

## Terms of Service Compliance

- **GitHub Actions** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs lint, schema validation, and unit tests only — **never** 3D renders.
- Respect published **Google Colab** and **Kaggle** free-tier quotas and policies. No keep-alive hacks, multi-account rotation, or abuse automation.

## Contributing

Contributions are welcome! See [`CONTRIBUTING.md`](CONTRIBUTING.md) for local dev setup, test commands, and ToS rules.

## License & Legal Notices

Core toolkit code is licensed under **[MIT](LICENSE)**.  
Third-party website asset notices (including the React Bits `Topography` shader under MIT + Commons Clause) and trademark non-affiliation disclaimers (Blender, Google Colab, Kaggle, NVIDIA, etc.) are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
