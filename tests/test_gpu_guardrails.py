from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from cloudrenderkit.notebooks_helper import (
    GpuInfo,
    assert_gpu_available,
    copy_input_to_writable,
    find_kaggle_job,
    pick_next_queued_job,
)
from cloudrenderkit.packer import pack_job, safe_extract_zip
from cloudrenderkit.renderer import (
    build_gpu_env,
    build_hyperframes_command,
    detect_software_webgl_in_logs,
    is_nvenc_error,
    run_hyperframes_with_nvenc_fallback,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestGpuGuardrails(unittest.TestCase):
    def test_gpu_env_exports_nvidia_offload_vars(self) -> None:
        env = build_gpu_env(base_env={"PATH": "/usr/bin"}, gpu_id=1)
        self.assertEqual(env["__GLX_VENDOR_LIBRARY_NAME"], "nvidia")
        self.assertEqual(env["__NV_PRIME_RENDER_OFFLOAD"], "1")
        self.assertEqual(env["PYTHONUNBUFFERED"], "1")
        self.assertEqual(env["PYTHONIOENCODING"], "utf-8")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(env["CLOUDRENDERKIT_GPU_INDEX"], "1")

    def test_assert_gpu_available_fails_loudly_without_gpu(self) -> None:
        with mock.patch("cloudrenderkit.notebooks_helper.detect_gpus", return_value=[]):
            with self.assertRaises(RuntimeError):
                assert_gpu_available(require_gpu=True)
            self.assertEqual(assert_gpu_available(require_gpu=False), [])

        fake = [GpuInfo(index=0, name="Tesla T4", memory_mb=15360)]
        with mock.patch("cloudrenderkit.notebooks_helper.detect_gpus", return_value=fake):
            self.assertEqual(assert_gpu_available(require_gpu=True), fake)

    def test_kaggle_auto_unzip_copies_to_writable_workdir(self) -> None:
        sample_comp = REPO_ROOT / "examples" / "sample_threejs_comp"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bundle_zip = tmp_path / "demo.zip"
            pack_job(sample_comp, bundle_zip, target="kaggle", frame_start=1, frame_end=10, chunk_count=2)

            kaggle_input = tmp_path / "kaggle_input"
            safe_extract_zip(bundle_zip, kaggle_input / "my-dataset")
            writable = tmp_path / "kaggle_working" / "job"
            resolved_dir, manifest = find_kaggle_job(kaggle_input, work_dir=writable)
            self.assertEqual(resolved_dir, writable.resolve())
            self.assertTrue((writable / "job.json").is_file())
            self.assertEqual(manifest.kind, "threejs")

    def test_kaggle_raw_scene_without_manifest_gives_helpful_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "my-scene").mkdir()
            (tmp_path / "my-scene" / "index.html").write_text("<html></html>", encoding="utf-8")
            with self.assertRaises(FileNotFoundError) as ctx:
                find_kaggle_job(tmp_path, work_dir=tmp_path / "work")
            self.assertIn("index.html", str(ctx.exception))
            self.assertIn("cloudrenderkit pack", str(ctx.exception))

    def test_hyperframes_cli_flags_and_nvenc_fallback(self) -> None:
        cmd = build_hyperframes_command(
            Path("comp"),
            Path("out.mp4"),
            workers=4,
            enable_gpu_encode=True,
            resolution_preset="portrait-1440p",
        )
        self.assertIn("--browser-gpu", cmd)
        self.assertIn("--gpu", cmd)
        self.assertIn("--workers", cmd)
        self.assertIn("4", cmd)
        self.assertIn("portrait-1440p", cmd)

        self.assertTrue(is_nvenc_error("Error: Cannot load libnvidia-encode.so.1"))
        self.assertTrue(detect_software_webgl_in_logs("ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device))"))
        self.assertTrue(detect_software_webgl_in_logs("WARNING: 0% GPU utilization detected"))
        self.assertFalse(detect_software_webgl_in_logs("ANGLE (NVIDIA, Tesla T4)"))

        responses = [
            subprocess.CompletedProcess(cmd, 1, "", "h264_nvenc: OpenEncodeSessionEx failed"),
            subprocess.CompletedProcess(cmd, 0, "WebGL renderer: Tesla T4", ""),
        ]
        with mock.patch("cloudrenderkit.renderer.subprocess.run", side_effect=responses) as mocked:
            cmds_used, warns = run_hyperframes_with_nvenc_fallback(
                Path("comp"),
                Path("out.mp4"),
                hyperframes_bin="hyperframes",
                workers=4,
                resolution_preset="portrait-1440p",
            )
            self.assertEqual(mocked.call_count, 2)
            self.assertEqual(len(cmds_used), 2)
            self.assertIn("--gpu", cmds_used[0])
            self.assertNotIn("--gpu", cmds_used[1])
            self.assertIn("--browser-gpu", cmds_used[1])
            self.assertTrue(any("NVENC" in w for w in warns))

    def test_hyperframes_aborts_on_swiftshader_log(self) -> None:
        resp = subprocess.CompletedProcess(["hyperframes"], 0, "Using SwiftShader software WebGL", "")
        with mock.patch("cloudrenderkit.renderer.subprocess.run", return_value=resp):
            with self.assertRaises(RuntimeError) as ctx:
                run_hyperframes_with_nvenc_fallback(Path("comp"), Path("out.mp4"), hyperframes_bin="hyperframes")
            self.assertIn("SwiftShader", str(ctx.exception))

    def test_find_kaggle_job_skips_non_job_zip(self) -> None:
        sample_comp = REPO_ROOT / "examples" / "sample_threejs_comp"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            kaggle_input = tmp_path / "kaggle_input"
            repo_ds = kaggle_input / "aaa-cloudrenderkit-repo"
            job_ds = kaggle_input / "zzz-my-job"
            repo_ds.mkdir(parents=True)
            job_ds.mkdir(parents=True)
            with zipfile.ZipFile(repo_ds / "cloudrenderkit-repo.zip", "w") as zf:
                zf.writestr("pyproject.toml", "[project]\nname='cloudrenderkit'\n")
            pack_job(sample_comp, job_ds / "render.zip", target="kaggle", frame_start=1, frame_end=5, chunk_count=1)
            writable = tmp_path / "work"
            _, manifest = find_kaggle_job(kaggle_input, work_dir=writable)
            self.assertEqual(manifest.kind, "threejs")

    def test_copy_input_to_writable_handles_readonly_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "src"
            dest = tmp_path / "dest"
            src.mkdir()
            ro_file = src / "scene.txt"
            ro_file.write_text("hello", encoding="utf-8")
            os.chmod(ro_file, stat.S_IREAD)
            try:
                copy_input_to_writable(src, dest)
                # Copy again to ensure rmtree handles previously read-only destination files
                copy_input_to_writable(src, dest)
                self.assertTrue((dest / "scene.txt").is_file())
                (dest / "scene.txt").write_text("updated", encoding="utf-8")
            finally:
                os.chmod(ro_file, stat.S_IREAD | stat.S_IWRITE)

    def test_pick_next_queued_job_returns_oldest_and_ignores_hidden(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            q = Path(tmp)
            hidden = q / ".partial.zip"
            hidden.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
            newer = q / "a_newer.zip"
            older = q / "z_older.zip"
            older.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
            newer.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
            os.utime(older, (1000, 1000))
            os.utime(newer, (2000, 2000))
            self.assertEqual(pick_next_queued_job(q), older)

    def test_notebooks_include_all_cloud_gpu_fixes(self) -> None:
        for name in ("kaggle_render.ipynb", "colab_render.ipynb"):
            text = (REPO_ROOT / "notebooks" / name).read_text(encoding="utf-8")
            self.assertIn("assert_gpu_available", text)
            self.assertIn("vulkan-tools", text)
            self.assertIn("mesa-vulkan-drivers", text)
            self.assertIn("__GLX_VENDOR_LIBRARY_NAME", text)
            self.assertIn("__NV_PRIME_RENDER_OFFLOAD", text)
            self.assertIn("run_hyperframes_with_nvenc_fallback", text)


if __name__ == "__main__":
    unittest.main()
