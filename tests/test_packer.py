from __future__ import annotations

import gzip
import json
import stat
import tempfile
import unittest
import zipfile
from pathlib import Path

from cloudrenderkit.blend_inspect import _stdlib_zstd, inspect_blend_file
from cloudrenderkit.notebooks_helper import find_kaggle_job
from cloudrenderkit.packer import (
    _validate_zip_member,
    detect_input_kind,
    pack_job,
    resolve_job_bundle,
    safe_extract_zip,
    validate_manim_source,
    validate_threejs_source,
)
from cloudrenderkit.schema import ManifestError

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPacker(unittest.TestCase):
    def test_pack_and_resolve_threejs_bundle_zip_and_dir(self) -> None:
        sample_comp = REPO_ROOT / "examples" / "sample_threejs_comp"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_zip = tmp_path / "demo_kaggle.zip"
            audio = tmp_path / "music.wav"
            audio.write_bytes(b"RIFFdemoWAVE")

            res = pack_job(
                sample_comp,
                out_zip,
                target="kaggle",
                width=1280,
                height=720,
                fps=30,
                frame_start=1,
                frame_end=100,
                chunk_count=2,
                audio_path=audio,
            )
            self.assertTrue(out_zip.is_file())
            self.assertEqual(res.manifest.kind, "threejs")
            self.assertEqual(res.manifest.audio.path, "audio/music.wav")
            self.assertEqual(res.manifest.chunking.chunk_count, 2)

            # Resolve from zip
            extracted_dir, manifest_zip = resolve_job_bundle(out_zip, work_dir=tmp_path / "unzipped")
            self.assertEqual(manifest_zip.job_id, res.manifest.job_id)
            self.assertTrue((extracted_dir / "scene/comp/index.html").is_file())

            # Resolve from auto-unzipped Kaggle directory (copied to writable work_dir)
            kaggle_input = tmp_path / "kaggle_input" / "my-dataset"
            kaggle_work = tmp_path / "kaggle_working"
            safe_extract_zip(out_zip, kaggle_input)
            k_dir, k_manifest = find_kaggle_job(tmp_path / "kaggle_input", work_dir=kaggle_work)
            self.assertEqual(k_dir, kaggle_work.resolve())
            self.assertEqual(k_manifest.job_id, res.manifest.job_id)

    def test_blend_inspector_detects_header_and_external_refs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blend = Path(tmp) / "test.blend"
            payload = (
                b"BLENDER-v403"
                + b"\x00" * 32
                + b"//textures/wood_albedo.png"
                + b"\x00" * 16
                + b"https://example.com/ignored.png"
                + b"\x00" * 32
            )
            with gzip.open(blend, "wb") as gz:
                gz.write(payload)

            info = inspect_blend_file(blend)
            self.assertTrue(info.valid_header)
            self.assertEqual(info.compression, "gzip")
            self.assertEqual(info.blender_version, "4.3")
            self.assertEqual(info.pointer_size, 64)
            self.assertIn("//textures/wood_albedo.png", info.external_refs)
            self.assertFalse(any("example.com" in r for r in info.external_refs))

    def test_blend_inspector_handles_empty_truncated_gzip_and_zstd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            empty = tmp_path / "empty.blend"
            empty.write_bytes(b"")
            info_empty = inspect_blend_file(empty)
            self.assertFalse(info_empty.valid_header)
            self.assertEqual(info_empty.compression, "none")

            corrupt_gz = tmp_path / "corrupt.blend"
            corrupt_gz.write_bytes(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xffbad")
            info_gz = inspect_blend_file(corrupt_gz)
            self.assertFalse(info_gz.valid_header)
            self.assertEqual(info_gz.compression, "gzip")
            self.assertTrue(any("gzip" in w.lower() for w in info_gz.warnings))

            # Blender 5.0 header format (plain)
            v5_blend = tmp_path / "v5.blend"
            v5_blend.write_bytes(b"BLENDER17-01v0500" + b"\x00" * 64)
            info_v5 = inspect_blend_file(v5_blend)
            self.assertTrue(info_v5.valid_header)
            self.assertEqual(info_v5.blender_version, "5.0")
            self.assertEqual(info_v5.pointer_size, 64)
            self.assertEqual(info_v5.endianness, "little")

            if _stdlib_zstd is not None:
                zstd_blend = tmp_path / "zstd_ok.blend"
                payload = b"BLENDER-v402" + b"\x00" * 32 + b"//tex/a.png" + b"\x00" * 16
                zstd_blend.write_bytes(_stdlib_zstd.compress(payload))
                info_zstd = inspect_blend_file(zstd_blend)
                self.assertTrue(info_zstd.valid_header)
                self.assertEqual(info_zstd.compression, "zstd")
                self.assertEqual(info_zstd.blender_version, "4.2")
                self.assertIn("//tex/a.png", info_zstd.external_refs)

                bad_zstd = tmp_path / "zstd_bad.blend"
                bad_zstd.write_bytes(b"\x28\xb5\x2f\xfd\x00\x00\xff\xff")
                info_bad_zstd = inspect_blend_file(bad_zstd)
                self.assertFalse(info_bad_zstd.valid_header)
                self.assertEqual(info_bad_zstd.compression, "zstd")

    def test_pack_blend_bundle_without_blender_installed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            blend = tmp_path / "scene.blend"
            blend.write_bytes(b"BLENDER-v403" + b"\x00" * 128)
            out_zip = tmp_path / "scene_colab.zip"
            res = pack_job(
                blend,
                out_zip,
                target="colab",
                engine="CYCLES",
                samples=32,
                frame_start=1,
                frame_end=1800,
                chunk_count=2,
                blender_bin="nonexistent-blender-binary",
            )
            self.assertEqual(res.manifest.kind, "blender")
            self.assertEqual(res.manifest.scene.engine, "CYCLES")
            self.assertFalse(res.manifest.scene.packed_verified)
            self.assertTrue(any("not found" in w.lower() for w in res.warnings))

            # Deterministic zip timestamps and POSIX arcnames
            with zipfile.ZipFile(out_zip, "r") as zf:
                for info in zf.infolist():
                    self.assertNotIn("\\", info.filename)
                    self.assertEqual(info.date_time, (2025, 1, 1, 0, 0, 0))

    def test_pack_job_validates_manifest_and_excludes_output_zip_in_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            comp = tmp_path / "comp"
            comp.mkdir()
            (comp / "index.html").write_text("<html></html>", encoding="utf-8")
            out_zip = comp / "bundle.zip"
            # Pre-create stale output inside source directory
            out_zip.write_bytes(b"old")
            res = pack_job(comp, out_zip, frame_start=1, frame_end=10, chunk_count=1)
            self.assertFalse(any(a.path.endswith("bundle.zip") for a in res.manifest.assets))

            audio = tmp_path / "tone.wav"
            audio.write_bytes(b"RIFFdemoWAVE")
            with self.assertRaises(ManifestError):
                pack_job(comp, tmp_path / "bad.zip", audio_path=audio, target_lufs=0.0)

    def test_safe_extract_blocks_zipslip_backslashes_abs_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cases = [
                ("parent_traversal", "../escape.txt", 0),
                ("backslash_traversal", "..\\escape.txt", 0),
                ("posix_abs", "/etc/passwd", 0),
                ("win_drive", "C:evil.txt", 0),
            ]
            for label, name, ext_attr in cases:
                bad_zip = tmp_path / f"{label}.zip"
                safe_placeholder = name.replace("\\", "/")
                with zipfile.ZipFile(bad_zip, "w") as zf:
                    info = zipfile.ZipInfo(safe_placeholder)
                    info.external_attr = ext_attr
                    zf.writestr(info, "oops")
                if "\\" in name:
                    # Bypass Python zipfile's Windows separator normalization to write literal backslashes.
                    raw = bad_zip.read_bytes().replace(
                        safe_placeholder.encode("utf-8"),
                        name.encode("utf-8"),
                    )
                    bad_zip.write_bytes(raw)
                with self.assertRaises(ValueError, msg=f"Should block {label}: {name!r}"):
                    safe_extract_zip(bad_zip, tmp_path / f"dest_{label}")

            # On Windows, zipfile normalizes '\' on read; verify literal backslash rejection directly for Linux safety.
            bs_info = zipfile.ZipInfo("scene/file.txt")
            bs_info.filename = "scene\\file.txt"
            with self.assertRaises(ValueError):
                _validate_zip_member(bs_info, tmp_path / "dest_bs")

            symlink_zip = tmp_path / "symlink.zip"
            with zipfile.ZipFile(symlink_zip, "w") as zf:
                info = zipfile.ZipInfo("link")
                info.create_system = 3
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                zf.writestr(info, "/etc/passwd")
            with self.assertRaises(ValueError):
                safe_extract_zip(symlink_zip, tmp_path / "dest_symlink")

    def test_validate_threejs_warns_on_missing_outside_and_handles_bad_pkg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "outside.js").write_text("x", encoding="utf-8")
            comp = tmp_path / "comp"
            comp.mkdir()
            (comp / "my asset.js").write_text("ok", encoding="utf-8")
            (comp / "package.json").write_text('{"dependencies": null}', encoding="utf-8")
            (comp / "index.html").write_text(
                '<!-- <script src="./commented.js"></script> -->'
                '<html>'
                '<script src="./missing.js"></script>'
                '<script src="./my%20asset.js"></script>'
                '<script src="../outside.js"></script>'
                '<script src="C:/abs/local.js"></script>'
                '<script src="https://cdn.example.com/a.js"></script>'
                '</html>',
                encoding="utf-8",
            )
            self.assertEqual(detect_input_kind(comp), "threejs")
            report = validate_threejs_source(comp)
            self.assertTrue(report.ok)
            joined = "\n".join(report.warnings).lower()
            self.assertIn("missing local asset", joined)
            self.assertNotIn("commented.js", joined)
            self.assertNotIn("my%20asset.js", joined)
            self.assertIn("outside project directory", joined)
            self.assertIn("absolute local filesystem", joined)
            self.assertIn("remote url", joined)

    def test_validate_threejs_rejects_non_object_package_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            comp = Path(tmp)
            (comp / "package.json").write_text("[]", encoding="utf-8")
            report = validate_threejs_source(comp)
            self.assertFalse(report.ok)

    def test_detect_and_validate_manim_ignores_comment_mentions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            (proj / "helper.py").write_text("# not a manim file\n", encoding="utf-8")
            (proj / "demo.blend").write_bytes(b"BLENDER-v403" + b"\x00" * 64)
            self.assertEqual(detect_input_kind(proj), "blender")
            report = validate_manim_source(proj)
            self.assertFalse(report.ok)

            (proj / "scene.py").write_text(
                "from manim import Scene\n# class IgnoredScene(Scene):\nclass RealScene(Scene):\n    pass\n",
                encoding="utf-8",
            )
            report_ok = validate_manim_source(proj)
            self.assertTrue(report_ok.ok)
            self.assertEqual(report_ok.metadata["scene_classes"], ["RealScene"])

    def test_resolve_job_bundle_prefers_shallowest_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sample = (REPO_ROOT / "examples" / "sample_job.json").read_text(encoding="utf-8")
            deep = tmp_path / "a" / "nested" / "deep"
            shallow = tmp_path / "z"
            deep.mkdir(parents=True)
            shallow.mkdir(parents=True)
            deep_data = json.loads(sample)
            deep_data["job_id"] = "deep-job-0001"
            shallow_data = json.loads(sample)
            shallow_data["job_id"] = "shallow-job-0001"
            (deep / "job.json").write_text(json.dumps(deep_data), encoding="utf-8")
            (shallow / "job.json").write_text(json.dumps(shallow_data), encoding="utf-8")

            resolved_dir, manifest = resolve_job_bundle(tmp_path)
            self.assertEqual(resolved_dir, shallow.resolve())
            self.assertEqual(manifest.job_id, "shallow-job-0001")

    def test_pack_blend_auto_detects_scene_settings_when_omitted(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            blend = tmp_path / "auto_scene.blend"
            blend.write_bytes(b"BLENDER-v403" + b"\x00" * 64)
            fake_report = {
                "ok": True,
                "blender_version": "4.3.0",
                "unpacked_files": [],
                "missing_files": [],
                "scene": {
                    "name": "MainScene",
                    "engine": "CYCLES",
                    "width": 1280,
                    "height": 720,
                    "scale_percent": 50,
                    "fps": 24.0,
                    "frame_start": 10,
                    "frame_end": 250,
                    "frame_step": 2,
                    "samples": 48,
                },
            }
            out_auto = tmp_path / "auto.zip"
            with mock.patch("cloudrenderkit.packer.run_blender_pack_check", return_value=fake_report):
                res_auto = pack_job(blend, out_auto, chunk_count=2)
            s = res_auto.manifest.scene
            self.assertEqual((s.frame_start, s.frame_end, s.frame_step), (10, 250, 2))
            self.assertEqual((s.resolution.width, s.resolution.height, s.resolution.scale_percent), (1280, 720, 50))
            self.assertEqual(s.fps, 24.0)
            self.assertEqual(s.samples, 48)
            self.assertTrue(res_auto.manifest.metadata.get("scene_auto_detected"))

            # Explicit CLI overrides still win
            out_override = tmp_path / "override.zip"
            with mock.patch("cloudrenderkit.packer.run_blender_pack_check", return_value=fake_report):
                res_ov = pack_job(blend, out_override, frame_start=1, frame_end=30, samples=16, chunk_count=1)
            self.assertEqual((res_ov.manifest.scene.frame_start, res_ov.manifest.scene.frame_end), (1, 30))
            self.assertEqual(res_ov.manifest.scene.samples, 16)
            self.assertEqual(res_ov.manifest.scene.fps, 24.0)

            # Without Blender, emits clear warning about defaulting to 1-120
            out_nob = tmp_path / "noblender.zip"
            with mock.patch("cloudrenderkit.packer.run_blender_pack_check", return_value=None):
                res_nb = pack_job(blend, out_nob, chunk_count=1)
            self.assertEqual((res_nb.manifest.scene.frame_start, res_nb.manifest.scene.frame_end), (1, 120))
            self.assertTrue(any("defaulted to frames 1-120" in w for w in res_nb.warnings))


if __name__ == "__main__":
    unittest.main()
