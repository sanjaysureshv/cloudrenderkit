from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cloudrenderkit.packer import detect_input_kind, pack_job
from cloudrenderkit.renderer import build_remotion_command, render_job
from cloudrenderkit.resume import FrameRange


class TestNewEngines(unittest.TestCase):
    def test_remotion_detect_pack_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            proj = tmp_path / "my_remotion"
            (proj / "src").mkdir(parents=True)
            (proj / "package.json").write_text(
                json.dumps({"name": "demo", "dependencies": {"remotion": "^4.0.0"}}),
                encoding="utf-8",
            )
            (proj / "src" / "index.ts").write_text("export {};\n", encoding="utf-8")

            self.assertEqual(detect_input_kind(proj), "remotion")
            out_zip = tmp_path / "remotion.zip"
            res = pack_job(
                proj,
                out_zip,
                target="kaggle",
                frame_start=1,
                frame_end=60,
                chunk_count=2,
                entry_symbol="MyIntro",
            )
            self.assertEqual(res.manifest.kind, "remotion")
            self.assertEqual(res.manifest.scene.engine, "REMOTION")
            self.assertEqual(res.manifest.metadata["entry_symbol"], "MyIntro")

            frames_dir = tmp_path / "frames"
            rr = render_job(out_zip, frames_dir=frames_dir, gpus=[0, 1], dry_run=True)
            self.assertFalse(frames_dir.exists())  # dry_run should not create output dir
            self.assertEqual(len(rr.commands_run), 2)
            self.assertIn("remotion", " ".join(rr.commands_run[0]))
            self.assertIn("MyIntro", rr.commands_run[0])
            # Default 1-based CloudRenderKit range [1..60] maps to 0-based Remotion [0..59]
            self.assertIn("--frames=0-29", rr.commands_run[0])
            self.assertIn("--frames=30-59", rr.commands_run[1])
            self.assertTrue(any("resume" in w.lower() for w in rr.warnings))

            # Explicit 0-based range stays unshifted; explicit slice >=2 stays unshifted
            cmd_zero = build_remotion_command(
                res.manifest, tmp_path, frames_dir, FrameRange(0, 29), frame_offset=0
            )
            self.assertIn("--frames=0-29", cmd_zero)
            out_slice = tmp_path / "remotion_slice.zip"
            res_slice = pack_job(
                proj, out_slice, target="kaggle", frame_start=10, frame_end=20, frame_step=2, chunk_count=1, entry_symbol="MyIntro"
            )
            cmd_slice = build_remotion_command(
                res_slice.manifest, tmp_path, frames_dir, FrameRange(10, 20)
            )
            self.assertIn("--frames=10-20", cmd_slice)
            self.assertIn("--every-nth-frame=2", cmd_slice)

    def test_manim_detect_pack_and_dry_run_single_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            scene = tmp_path / "math_demo.py"
            scene.write_text(
                "from manim import *\n\nclass IntroMathScene(Scene):\n    def construct(self):\n        pass\n",
                encoding="utf-8",
            )
            self.assertEqual(detect_input_kind(scene), "manim")
            out_zip = tmp_path / "manim.zip"
            res = pack_job(scene, out_zip, target="colab", frame_start=1, frame_end=120, chunk_count=2)
            self.assertEqual(res.manifest.kind, "manim")
            self.assertEqual(res.manifest.scene.engine, "MANIM")
            self.assertEqual(res.manifest.metadata["entry_symbol"], "IntroMathScene")

            rr = render_job(out_zip, frames_dir=tmp_path / "frames", gpus=[0, 1], dry_run=True)
            # Whole-scene engine runs ONCE instead of duplicating per chunk
            self.assertEqual(len(rr.commands_run), 1)
            self.assertIn("manim", rr.commands_run[0][0])
            self.assertIn("IntroMathScene", rr.commands_run[0])
            self.assertTrue(any("once" in w.lower() for w in rr.warnings))

    def test_motion_canvas_detect_pack_and_dry_run_single_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            proj = tmp_path / "mc_demo"
            (proj / "src").mkdir(parents=True)
            (proj / "package.json").write_text(
                json.dumps({"name": "mc", "dependencies": {"@motion-canvas/core": "^3.16.0"}}),
                encoding="utf-8",
            )
            (proj / "src" / "project.ts").write_text("export default {};\n", encoding="utf-8")

            self.assertEqual(detect_input_kind(proj), "motion_canvas")
            out_zip = tmp_path / "mc.zip"
            res = pack_job(proj, out_zip, target="kaggle", frame_start=1, frame_end=90, chunk_count=2)
            self.assertEqual(res.manifest.kind, "motion_canvas")
            self.assertEqual(res.manifest.scene.engine, "MOTION_CANVAS")

            rr = render_job(out_zip, frames_dir=tmp_path / "frames", dry_run=True)
            self.assertEqual(len(rr.commands_run), 1)
            self.assertIn("vite", rr.commands_run[0])
            self.assertIn("build", rr.commands_run[0])

    def test_render_job_uses_utf8_and_project_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            proj = tmp_path / "rem_proj"
            (proj / "src").mkdir(parents=True)
            (proj / "package.json").write_text(
                json.dumps({"name": "demo", "dependencies": {"remotion": "^4.0.0"}}),
                encoding="utf-8",
            )
            (proj / "src" / "index.ts").write_text("export {};\n", encoding="utf-8")
            out_zip = tmp_path / "rem.zip"
            pack_job(proj, out_zip, frame_start=0, frame_end=29, chunk_count=1, entry_symbol="Intro")

            fake_proc = mock.MagicMock()
            fake_proc.stdout = mock.MagicMock()
            fake_proc.stdout.__iter__.return_value = iter(["Rendered frame ✓ 1/30\n"])
            fake_proc.wait.return_value = 0

            with (
                mock.patch("cloudrenderkit.renderer.shutil.which", return_value="npx"),
                mock.patch("cloudrenderkit.renderer.subprocess.Popen", return_value=fake_proc) as popen_mock,
            ):
                rr = render_job(out_zip, frames_dir=tmp_path / "frames", work_dir=tmp_path / "work")
            self.assertEqual(rr.job_id, json.loads((tmp_path / "work" / "job.json").read_text(encoding="utf-8"))["job_id"])
            kwargs = popen_mock.call_args.kwargs
            self.assertEqual(kwargs["encoding"], "utf-8")
            self.assertEqual(kwargs["errors"], "replace")
            self.assertEqual(Path(kwargs["cwd"]).resolve(), (tmp_path / "work" / "scene" / "project").resolve())
            state = json.loads((tmp_path / "frames" / "state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["state"], "complete")

    def test_manim_log_with_zero_percent_gpu_does_not_abort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            scene = tmp_path / "m.py"
            scene.write_text("from manim import *\nclass S(Scene):\n    pass\n", encoding="utf-8")
            out_zip = tmp_path / "m.zip"
            pack_job(scene, out_zip, frame_start=1, frame_end=10, chunk_count=1)

            fake_proc = mock.MagicMock()
            fake_proc.stdout = mock.MagicMock()
            fake_proc.stdout.__iter__.return_value = iter(["Info: running on CPU (0% GPU)\n"])
            fake_proc.wait.return_value = 0

            with (
                mock.patch("cloudrenderkit.renderer.shutil.which", return_value="manim"),
                mock.patch("cloudrenderkit.renderer.subprocess.Popen", return_value=fake_proc),
            ):
                rr = render_job(out_zip, frames_dir=tmp_path / "frames", work_dir=tmp_path / "work")
            self.assertEqual(len(rr.commands_run), 1)

    def test_threejs_origin_frame_preserved_across_chunks(self) -> None:
        sample_comp = Path(__file__).resolve().parent.parent / "examples" / "sample_threejs_comp"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_zip = tmp_path / "tjs.zip"
            pack_job(sample_comp, out_zip, frame_start=1, frame_end=120, chunk_count=2)
            rr = render_job(out_zip, frames_dir=tmp_path / "frames", gpus=[0, 1], dry_run=True)
            self.assertEqual(len(rr.commands_run), 2)
            # Chunk 0 starts at 1, chunk 1 starts at 61; both MUST pass --origin-frame 1
            for cmd in rr.commands_run:
                idx = cmd.index("--origin-frame")
                self.assertEqual(cmd[idx + 1], "1")
            c1_idx = rr.commands_run[1].index("--frame-start")
            self.assertEqual(rr.commands_run[1][c1_idx + 1], "61")
            mjs = (
                Path(__file__).resolve().parent.parent
                / "src"
                / "cloudrenderkit"
                / "threejs_scripts"
                / "render_comp.mjs"
            ).read_text(encoding="utf-8")
            self.assertIn("(frame - args.originFrame) / args.fps", mjs)

    def test_remotion_multi_gpu_runs_sequentially_in_shared_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            proj = tmp_path / "rem_seq"
            (proj / "src").mkdir(parents=True)
            (proj / "package.json").write_text(
                json.dumps({"name": "demo", "dependencies": {"remotion": "^4.0.0"}}),
                encoding="utf-8",
            )
            (proj / "src" / "index.ts").write_text("export {};\n", encoding="utf-8")
            out_zip = tmp_path / "rem_seq.zip"
            pack_job(proj, out_zip, frame_start=0, frame_end=59, chunk_count=2, entry_symbol="Intro")

            fake_proc = mock.MagicMock()
            fake_proc.stdout = mock.MagicMock()
            fake_proc.stdout.__iter__.return_value = iter(["ok\n"])
            fake_proc.wait.return_value = 0

            with (
                mock.patch("cloudrenderkit.renderer.shutil.which", return_value="npx"),
                mock.patch("cloudrenderkit.renderer.subprocess.Popen", return_value=fake_proc),
                mock.patch("cloudrenderkit.renderer.concurrent.futures.ThreadPoolExecutor") as pool_mock,
            ):
                rr = render_job(
                    out_zip, frames_dir=tmp_path / "frames", work_dir=tmp_path / "work", gpus=[0, 1]
                )
            pool_mock.assert_not_called()
            self.assertEqual(len(rr.commands_run), 2)
            self.assertTrue(any("sequentially" in w for w in rr.warnings))


if __name__ == "__main__":
    unittest.main()
