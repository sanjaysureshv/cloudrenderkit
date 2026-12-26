# Contributing to CloudRenderKit

Thanks for helping improve **CloudRenderKit**! Contributions of bug fixes, engine integrations, cloud GPU guardrails, docs, and verified benchmarks are welcome.

## Ground Rules (ToS & Legal)
- **No render abuse on GitHub Actions:** `.github/workflows/ci.yml` runs linting, schema validation, and unit tests only. Never add workflows that run Blender, Chromium, or video renders on GitHub Actions.
- **Respect free-tier cloud policies:** Contributions for Google Colab and Kaggle must stay strictly within official APIs and published quotas — no keep-alive scripts, CAPTCHA bypasses, or multi-account rotation.
- **Honest benchmarks only:** When updating [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), record only real measured numbers with scene name, resolution, sample count, GPU, and backend.
- **Third-party licenses:** Core code is MIT-licensed. Do not commit proprietary assets, `.blend` demo scenes, API tokens (`kaggle.json`), or copyleft/restricted code into `src/`. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for existing website notices.

## Local Development Setup
Requires **Python 3.10+** (zero third-party runtime dependencies for the core CLI).

```bash
git clone https://github.com/sanjaysureshv/cloudrenderkit.git
cd cloudrenderkit
python -m pip install -e ".[dev]"
```

Run checks before opening a pull request:

```bash
# Unit & integration tests (zero GPU/Blender/FFmpeg required)
python -m unittest discover -s tests -v
# or with pytest:
pytest

# Lint (if ruff is installed)
ruff check src tests

# Syntax check Blender scripts
python -m py_compile src/cloudrenderkit/blender_scripts/pack_check.py src/cloudrenderkit/blender_scripts/render_chunk.py
```

## Adding a New Engine
1. Add the `kind` and `engine` enum values to [`schemas/job.v1.schema.json`](schemas/job.v1.schema.json) and [`src/cloudrenderkit/schema.py`](src/cloudrenderkit/schema.py).
2. Add auto-detection + validation + packing in [`src/cloudrenderkit/packer.py`](src/cloudrenderkit/packer.py).
3. Add a command builder and runner branch in [`src/cloudrenderkit/renderer.py`](src/cloudrenderkit/renderer.py) (with `--dry-run` support).
4. Add runtime install/render/stitch branches in both [`notebooks/kaggle_render.ipynb`](notebooks/kaggle_render.ipynb) and [`notebooks/colab_render.ipynb`](notebooks/colab_render.ipynb).
5. Add unit tests in `tests/` and update `README.md`, `skills/cloudrenderkit/SKILL.md` (and keep `docs/site/assets/SKILL.md` synced byte-for-byte), and `docs/site/index.html`.

## Pull Request Checklist
- [ ] All tests pass (`python -m unittest discover -s tests -v`).
- [ ] `ruff check src tests` passes (no unused imports or style issues).
- [ ] No large binary outputs (`.zip`, `.blend`, `.mp4`, `frames/`), `.env`, or `kaggle.json` committed.
- [ ] If you modified `skills/cloudrenderkit/SKILL.md`, copy it to `docs/site/assets/SKILL.md`.
- [ ] Clear PR description explaining the problem solved and how you tested it.
