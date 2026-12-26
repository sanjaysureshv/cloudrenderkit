from __future__ import annotations

import io
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from cloudrenderkit.cli import main
from cloudrenderkit.kaggle_api import (
    build_dataset_metadata,
    build_kernel_metadata,
    fetch_kaggle_output,
    get_kaggle_kernel_status,
    normalize_kaggle_slug,
    normalize_kaggle_title,
    submit_to_kaggle,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestKaggleApi(unittest.TestCase):
    def test_normalize_kaggle_slug_and_title(self) -> None:
        self.assertEqual(normalize_kaggle_slug("My Test_Job.v1!"), "my-test-job-v1")
        # Truncation at 50 chars must not leave a trailing hyphen
        long_val = "a" * 49 + "-bbbb"
        slug = normalize_kaggle_slug(long_val)
        self.assertFalse(slug.endswith("-"))
        self.assertLessEqual(len(slug), 50)
        # Too-short slug/title fall back to valid Kaggle minimum lengths
        self.assertGreaterEqual(len(normalize_kaggle_slug("a")), 3)
        self.assertGreaterEqual(len(normalize_kaggle_title("demo")), 6)
        ds_meta = build_dataset_metadata("alice/demo", title="demo")
        self.assertGreaterEqual(len(ds_meta["title"]), 6)
        kr_meta = build_kernel_metadata("alice/run", title="run", dataset_sources=["alice/demo", "alice/demo"])
        self.assertGreaterEqual(len(kr_meta["title"]), 6)
        self.assertEqual(kr_meta["dataset_sources"], ["alice/demo"])

    def test_submit_dry_run_creates_metadata_and_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            job_zip = Path(tmp) / "demo_job.zip"
            job_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)

            res = submit_to_kaggle(
                job_zip,
                kaggle_user="alice",
                dataset_slug="my-job",
                kernel_slug="my-run",
                extra_datasets=["alice/cloudrenderkit-repo", "alice/my-job"],
                notebook_path=REPO_ROOT / "notebooks" / "kaggle_render.ipynb",
                dry_run=True,
            )
            self.assertTrue(res.dry_run)
            self.assertEqual(res.dataset_id, "alice/my-job")
            self.assertEqual(res.kernel_id, "alice/my-run")
            self.assertTrue(res.kernel_metadata["enable_gpu"])
            self.assertTrue(res.kernel_metadata["enable_internet"])
            self.assertEqual(
                res.kernel_metadata["dataset_sources"],
                ["alice/my-job", "alice/cloudrenderkit-repo"],
            )
            self.assertIn("create", res.commands[0])
            self.assertIn("skip", res.commands[0])
            self.assertIn("push", res.commands[1])

    def test_submit_update_existing_uses_dataset_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            job_zip = Path(tmp) / "demo.zip"
            job_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
            res = submit_to_kaggle(
                job_zip,
                kaggle_user="alice",
                notebook_path=REPO_ROOT / "notebooks" / "kaggle_render.ipynb",
                update_existing=True,
                dry_run=True,
            )
            self.assertIn("version", res.commands[0])
            self.assertIn("skip", res.commands[0])

    def test_submit_accepts_job_dir_and_rejects_raw_blend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            job_dir = Path(tmp) / "unpacked_job"
            job_dir.mkdir()
            (job_dir / "job.json").write_text("{}", encoding="utf-8")
            res = submit_to_kaggle(
                job_dir,
                kaggle_user="alice",
                notebook_path=REPO_ROOT / "notebooks" / "kaggle_render.ipynb",
                dry_run=True,
            )
            self.assertTrue(res.dry_run)
            raw_blend = Path(tmp) / "scene.blend"
            raw_blend.write_bytes(b"BLENDER")
            with self.assertRaises(ValueError) as ctx:
                submit_to_kaggle(
                    raw_blend,
                    kaggle_user="alice",
                    notebook_path=REPO_ROOT / "notebooks" / "kaggle_render.ipynb",
                    dry_run=True,
                )
            self.assertIn("cloudrenderkit pack", str(ctx.exception))

    def test_status_fetch_and_auth_error_use_utf8(self) -> None:
        fake_bin = str(REPO_ROOT / "pyproject.toml")  # existing file to pass Path.is_file check
        ok = subprocess.CompletedProcess(["kaggle"], 0, "alice/my-run has status 'complete'\n", "")
        with mock.patch("cloudrenderkit.kaggle_api.subprocess.run", return_value=ok) as mocked:
            status = get_kaggle_kernel_status("alice/my-run", kaggle_bin=fake_bin)
            self.assertIn("complete", status)
            self.assertEqual(mocked.call_args[0][0], [fake_bin, "kernels", "status", "alice/my-run"])
            self.assertEqual(mocked.call_args.kwargs["encoding"], "utf-8")
            self.assertEqual(mocked.call_args.kwargs["errors"], "replace")

        unauth = subprocess.CompletedProcess(["kaggle"], 1, "", "401 - Unauthorized: Could not find kaggle.json")
        with mock.patch("cloudrenderkit.kaggle_api.subprocess.run", return_value=unauth):
            with self.assertRaises(RuntimeError) as ctx:
                get_kaggle_kernel_status("alice/my-run", kaggle_bin=fake_bin)
            self.assertIn("KAGGLE_USERNAME", str(ctx.exception))

        with self.assertRaises(ValueError):
            get_kaggle_kernel_status("missing-slash", kaggle_bin=fake_bin)

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("cloudrenderkit.kaggle_api.subprocess.run", return_value=ok) as mocked:
                out_dir = fetch_kaggle_output("alice/my-run", Path(tmp) / "out", kaggle_bin=fake_bin)
                self.assertTrue(out_dir.is_dir())
                self.assertEqual(
                    mocked.call_args[0][0][:4],
                    [fake_bin, "kernels", "output", "alice/my-run"],
                )
                self.assertEqual(mocked.call_args.kwargs["encoding"], "utf-8")

    def test_cli_submit_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            job_zip = Path(tmp) / "demo.zip"
            job_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(
                    [
                        "submit",
                        str(job_zip),
                        "--target",
                        "kaggle",
                        "--kaggle-user",
                        "alice",
                        "--extra-dataset",
                        "alice/cloudrenderkit-repo",
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("[DRY-RUN] Kaggle dataset: alice/crk-demo", out)
            self.assertIn("[DRY-RUN] Kaggle kernel : alice/crk-run-demo", out)

    def test_resolve_kaggle_cmd_fallbacks(self) -> None:
        from cloudrenderkit.kaggle_api import resolve_kaggle_cmd

        with tempfile.TemporaryDirectory() as tmp:
            fake_py = Path(tmp) / "python.exe"
            fake_py.write_bytes(b"")
            fake_scripts = Path(tmp) / "Scripts"
            fake_scripts.mkdir()
            fake_kaggle = fake_scripts / "kaggle.exe"
            fake_kaggle.write_bytes(b"")

            # Sibling Scripts/kaggle.exe detected even when PATH has no kaggle
            with (
                mock.patch("cloudrenderkit.kaggle_api.shutil.which", return_value=None),
                mock.patch("cloudrenderkit.kaggle_api.sys.executable", str(fake_py)),
            ):
                self.assertEqual(resolve_kaggle_cmd(), [str(fake_kaggle.resolve())])

            # Falls back to [sys.executable, "-m", "kaggle"] when no script exe exists
            fake_kaggle.unlink()
            with (
                mock.patch("cloudrenderkit.kaggle_api.shutil.which", return_value=None),
                mock.patch("cloudrenderkit.kaggle_api.sys.executable", str(fake_py)),
                mock.patch("cloudrenderkit.kaggle_api.importlib.util.find_spec", return_value=object()),
            ):
                self.assertEqual(resolve_kaggle_cmd(), [str(fake_py), "-m", "kaggle"])


if __name__ == "__main__":
    unittest.main()
