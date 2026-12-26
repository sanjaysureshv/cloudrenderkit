from __future__ import annotations

import ast
import json
import re
import sys
import unittest
from pathlib import Path

from cloudrenderkit.schema import load_manifest

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ("kaggle_render.ipynb", "colab_render.ipynb")
OWNED_TEXT_FILES = (
    "README.md",
    "docs/ARCHITECTURE.md",
    "docs/TROUBLESHOOTING.md",
    "docs/BENCHMARKS.md",
    "skills/cloudrenderkit/SKILL.md",
    "notebooks/kaggle_render.ipynb",
    "notebooks/colab_render.ipynb",
    "examples/sample_job.json",
    "examples/sample_threejs_comp/index.html",
    "examples/sample_threejs_comp/README.md",
    ".github/workflows/ci.yml",
    "pyproject.toml",
)


class TestNotebooks(unittest.TestCase):
    def _load_nb(self, name: str) -> dict:
        nb_path = REPO_ROOT / "notebooks" / name
        self.assertTrue(nb_path.is_file(), f"Missing {nb_path}")
        return json.loads(nb_path.read_text(encoding="utf-8"))

    def test_notebooks_valid_nbformat_ids_and_parseable_code_cells(self) -> None:
        for name in NOTEBOOKS:
            nb = self._load_nb(name)
            self.assertEqual(nb["nbformat"], 4)
            self.assertEqual(nb["nbformat_minor"], 5)
            self.assertGreaterEqual(len(nb["cells"]), 7)
            seen_ids: set[str] = set()
            for cell in nb["cells"]:
                cid = cell["id"]
                self.assertNotIn(cid, seen_ids, f"Duplicate cell id {cid} in {name}")
                seen_ids.add(cid)
                self.assertIn(cell["cell_type"], ("markdown", "code"))
                self.assertIsInstance(cell["source"], list)
                if cell["cell_type"] == "code":
                    self.assertIn("execution_count", cell)
                    self.assertIn("outputs", cell)
                    src = "".join(cell["source"])
                    ast.parse(src, filename=f"{name}:{cid}")

    def test_notebooks_cover_all_six_engines_and_safe_runtime_vars(self) -> None:
        for name in NOTEBOOKS:
            nb = self._load_nb(name)
            cells = {c["id"]: "".join(c["source"]) for c in nb["cells"]}
            prefix = "k" if name.startswith("kaggle") else "c"
            runtime_src = cells[f"{prefix}-runtime"]
            progress_src = cells[f"{prefix}-progress"]
            stitch_src = cells[f"{prefix}-stitch"]

            for engine_token in ("blender", "threejs", "HYPERFRAMES", "remotion", "manim", "motion_canvas"):
                self.assertIn(engine_token, runtime_src, f"{name} runtime missing {engine_token}")
            for var_name in ("BLENDER_BIN = None", "NODE_BIN = None", "NPX_BIN = None", "MANIM_BIN = None"):
                self.assertIn(var_name, runtime_src, f"{name} missing init {var_name}")
            for token in ("remotion_frames", "motion_canvas_dist", "manim", "EFFECTIVE_HYPERFRAMES"):
                self.assertIn(token, progress_src, f"{name} progress cell missing {token}")
                self.assertIn(token, stitch_src, f"{name} stitch cell missing {token}")
            self.assertIn("Path.cwd()", runtime_src, f"{name} missing CWD fallback for Playwright")
            self.assertIn("stitch_step = 1", stitch_src, f"{name} missing Remotion step reset")
            self.assertIn(
                "stitch_fps = manifest.scene.fps / manifest.scene.frame_step",
                stitch_src,
                f"{name} missing Remotion fps adjustment for frame_step",
            )
            self.assertIn("fps=stitch_fps", stitch_src, f"{name} stitch cell missing fps=stitch_fps")
            self.assertIn("frame_step=stitch_step", stitch_src, f"{name} stitch cell missing frame_step=stitch_step")

    def test_kaggle_notebook_noninteractive_and_multidataset_safe(self) -> None:
        nb = self._load_nb("kaggle_render.ipynb")
        full_code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        full_text = (REPO_ROOT / "notebooks" / "kaggle_render.ipynb").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"(?<![.\w])input\s*\(", full_code), "Kaggle notebook must not call input()")
        self.assertIn("find_kaggle_job", full_text)
        self.assertIn("assert_gpu_available", full_text)
        self.assertIn("Save & Run All", full_text)
        self.assertIn("_is_crk_pyproject", full_code)
        self.assertIn("importlib.invalidate_caches()", full_code)

    def test_colab_notebook_uses_drive_queue_and_cache(self) -> None:
        text = (REPO_ROOT / "notebooks" / "colab_render.ipynb").read_text(encoding="utf-8")
        self.assertIn("drive.mount", text)
        self.assertIn("pick_next_queued_job", text)
        self.assertIn("cache", text)
        self.assertIn("_is_crk_pyproject", text)
        self.assertIn("importlib.invalidate_caches()", text)

    def test_no_stale_placeholders_in_docs_and_notebooks(self) -> None:
        for rel in OWNED_TEXT_FILES:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8").lower()
            self.assertNotIn("your-org", text, f"Stale 'your-org' in {rel}")
            self.assertNotIn("cloudblend", text, f"Stale 'cloudblend' in {rel}")

    def test_skill_frontmatter_and_engines(self) -> None:
        skill = (REPO_ROOT / "skills" / "cloudrenderkit" / "SKILL.md").read_text(encoding="utf-8")
        self.assertTrue(skill.startswith("---\n"), "SKILL.md must begin with YAML frontmatter")
        parts = skill.split("---\n", 2)
        self.assertEqual(len(parts), 3, "SKILL.md frontmatter must be closed with ---")
        fm = parts[1]
        self.assertIn("name: cloudrenderkit", fm)
        self.assertRegex(fm, r"description:\s+\S+")
        for token in ("Blender", "Three.js", "HyperFrames", "Remotion", "Manim", "Motion Canvas"):
            self.assertIn(token, skill)

    def test_sample_job_and_schema_valid(self) -> None:
        schema = json.loads((REPO_ROOT / "schemas" / "job.v1.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(schema["properties"]["schema_version"]["const"], "1.0")
        manifest = load_manifest(REPO_ROOT / "examples" / "sample_job.json")
        self.assertEqual(manifest.kind, "blender")
        self.assertEqual(manifest.chunking.chunk_count, 2)

    def test_readme_ci_and_pyproject(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("docs/assets/banner.jpg", readme)
        self.assertIn("https://github.com/sanjaysureshv/cloudrenderkit", readme)

        ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertNotIn("blender -b", ci.lower())
        self.assertNotIn("render local", ci.lower())
        self.assertNotIn("kaggle kernels push", ci.lower())
        self.assertIn("jsonschema", ci)

        if sys.version_info >= (3, 11):
            import tomllib

            data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
            self.assertEqual(data["project"]["name"], "cloudrenderkit")
            self.assertIn("kaggle", data["project"]["optional-dependencies"])
            self.assertIn("manim", data["project"]["optional-dependencies"])
            self.assertIn("dev", data["project"]["optional-dependencies"])


if __name__ == "__main__":
    unittest.main()
