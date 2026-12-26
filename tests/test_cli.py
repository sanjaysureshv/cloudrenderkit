from __future__ import annotations

import io
import struct
import tempfile
import unittest
import zlib
from contextlib import redirect_stdout
from pathlib import Path

from cloudrenderkit.cli import main

REPO_ROOT = Path(__file__).resolve().parent.parent


def _minimal_png() -> bytes:
    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00")) + chunk(b"IEND", b"")


class TestCLI(unittest.TestCase):
    def test_end_to_end_cli_dry_run_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bundle = tmp_path / "demo.zip"
            frames_dir = tmp_path / "frames"
            frames_dir.mkdir()
            # Pre-seed frame 1 and 2 to verify resume skipping
            (frames_dir / "frame_0001.png").write_bytes(_minimal_png())
            (frames_dir / "frame_0002.png").write_bytes(_minimal_png())

            def run_cli(*args: str) -> tuple[int, str]:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = main(list(args))
                return rc, buf.getvalue()

            rc, out = run_cli(
                "pack",
                str(REPO_ROOT / "examples" / "sample_threejs_comp"),
                "-o",
                str(bundle),
                "--target",
                "kaggle",
                "--frame-start",
                "1",
                "--frame-end",
                "10",
                "--chunks",
                "2",
            )
            self.assertEqual(rc, 0)
            self.assertIn("Packed job:", out)

            rc, out = run_cli("inspect", str(bundle))
            self.assertEqual(rc, 0)
            self.assertIn("chunk 0: 1-5", out)
            self.assertIn("chunk 1: 6-10", out)

            rc, out = run_cli("split", str(bundle), "--chunks", "3")
            self.assertEqual(rc, 0)
            self.assertIn("GPU/Worker 2:", out)

            rc, out = run_cli(
                "render",
                "local",
                str(bundle),
                "-o",
                str(frames_dir),
                "--gpus",
                "0,1",
                "--dry-run",
            )
            self.assertEqual(rc, 0)
            self.assertIn("skipped 2", out)
            self.assertIn("--frame-start 3", out)

            rc, out = run_cli(
                "stitch",
                str(frames_dir),
                "-o",
                str(tmp_path / "out.mp4"),
                "--fps",
                "30",
                "--dry-run",
            )
            self.assertEqual(rc, 0)
            self.assertIn("libx264", out)
            self.assertIn("+faststart", out)

            rc, out = run_cli("doctor")
            self.assertEqual(rc, 0)
            self.assertIn("CloudRenderKit", out)
            for tool in ("manim", "npx", "kaggle", "colab"):
                self.assertIn(tool, out)

    def test_stitch_from_job_bundle_and_explicit_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bundle = tmp_path / "job.zip"
            audio = tmp_path / "music.wav"
            audio.write_bytes(b"RIFF" + b"\x00" * 40)

            def run_cli(*args: str) -> tuple[int, str]:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = main(list(args))
                return rc, buf.getvalue()

            rc, _ = run_cli(
                "pack",
                str(REPO_ROOT / "examples" / "sample_threejs_comp"),
                "-o",
                str(bundle),
                "--fps",
                "24",
                "--frame-start",
                "5",
                "--frame-end",
                "12",
                "--crf",
                "18",
                "--audio",
                str(audio),
                "--target-lufs",
                "-16",
            )
            self.assertEqual(rc, 0)

            rc, out = run_cli(
                "stitch",
                str(tmp_path / "frames"),
                "--job",
                str(bundle),
                "-o",
                str(tmp_path / "out.mp4"),
                "--dry-run",
            )
            self.assertEqual(rc, 0)
            self.assertIn("-framerate 24", out)
            self.assertIn("-start_number 5", out)
            self.assertIn("-crf 18", out)
            self.assertIn("music.wav", out)

            rc, out = run_cli(
                "stitch",
                str(tmp_path / "frames"),
                "--job",
                str(bundle),
                "--fps",
                "60",
                "-o",
                str(tmp_path / "out2.mp4"),
                "--dry-run",
            )
            self.assertEqual(rc, 0)
            self.assertIn("-framerate 60", out)

    def test_validate_dispatches_manim_and_rejects_bad_gpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "anim.py"
            scene.write_text("from manim import *\nclass DemoScene(Scene):\n    pass\n", encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["validate", str(scene), "--json"])
            self.assertEqual(rc, 0)
            self.assertIn('"kind": "manim"', buf.getvalue())

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["validate", str(Path(tmp) / "missing.py"), "--json"])
            self.assertEqual(rc, 1)
            self.assertIn('"kind": "manim"', buf.getvalue())
            self.assertIn("Python scene file not found", buf.getvalue())

            bundle = Path(tmp) / "demo.zip"
            with redirect_stdout(io.StringIO()):
                main(["pack", str(REPO_ROOT / "examples" / "sample_threejs_comp"), "-o", str(bundle)])

            err = io.StringIO()
            from contextlib import redirect_stderr
            with redirect_stderr(err):
                rc = main(["render", "local", str(bundle), "--gpus", "bad", "--dry-run"])
            self.assertEqual(rc, 1)
            self.assertIn("Invalid GPU ID", err.getvalue())

            err = io.StringIO()
            with redirect_stderr(err):
                rc = main(["status", tmp, "--frame-start", "10", "--frame-end", "5"])
            self.assertEqual(rc, 1)
            self.assertIn("Invalid frame range", err.getvalue())


if __name__ == "__main__":
    unittest.main()
