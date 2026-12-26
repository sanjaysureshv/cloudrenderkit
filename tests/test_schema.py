from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from cloudrenderkit.schema import (
    ManifestError,
    choose_output_pattern,
    load_manifest,
    plan_chunks,
    validate_manifest_dict,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_sample() -> dict:
    return json.loads((REPO_ROOT / "examples" / "sample_job.json").read_text(encoding="utf-8"))


class TestSchema(unittest.TestCase):
    def test_sample_job_manifest_is_valid(self) -> None:
        manifest = load_manifest(REPO_ROOT / "examples" / "sample_job.json")
        self.assertEqual(manifest.schema_version, "1.0")
        self.assertEqual(manifest.kind, "blender")
        self.assertEqual(manifest.chunking.chunk_count, 2)
        self.assertEqual(manifest.chunking.chunks[0].frame_start, 1)
        self.assertEqual(manifest.chunking.chunks[0].frame_end, 900)
        self.assertEqual(manifest.chunking.chunks[1].frame_start, 901)
        self.assertEqual(manifest.chunking.chunks[1].frame_end, 1800)

    def test_plan_chunks_balanced_and_contiguous(self) -> None:
        plan = plan_chunks(1, 10, 3)
        self.assertEqual(plan.chunk_count, 3)
        self.assertEqual(
            [(c.frame_start, c.frame_end, c.frame_count) for c in plan.chunks],
            [
                (1, 4, 4),
                (5, 7, 3),
                (8, 10, 3),
            ],
        )

    def test_plan_chunks_clamps_to_frame_count(self) -> None:
        plan = plan_chunks(1, 2, 8)
        self.assertEqual(plan.chunk_count, 2)

    def test_plan_chunks_rejects_bool_inputs(self) -> None:
        with self.assertRaises(ManifestError):
            plan_chunks(True, 10, 2)  # type: ignore[arg-type]
        with self.assertRaises(ManifestError):
            plan_chunks(1, 10, True)  # type: ignore[arg-type]
        with self.assertRaises(ManifestError):
            plan_chunks(1, 10, 2, frame_step=True)  # type: ignore[arg-type]

    def test_choose_output_pattern_widens_for_large_ranges(self) -> None:
        self.assertEqual(choose_output_pattern(1800), "frame_%04d.png")
        self.assertEqual(choose_output_pattern(12000), "frame_%05d.png")

    def test_rejects_path_traversal_and_bad_version(self) -> None:
        raw = _load_sample()
        bad_ver = dict(raw, schema_version="2.0")
        with self.assertRaises(ManifestError):
            validate_manifest_dict(bad_ver)

        for bad_path in ("../secret.blend", "/etc/passwd", "C:\\evil.blend", "C:/evil.blend", "a\\b.blend"):
            bad_entry = _load_sample()
            bad_entry["scene"]["entry"] = bad_path
            with self.assertRaises(ManifestError, msg=f"Should reject {bad_path!r}"):
                validate_manifest_dict(bad_entry)

            bad_audio = _load_sample()
            bad_audio["audio"]["path"] = bad_path
            with self.assertRaises(ManifestError, msg=f"Should reject audio {bad_path!r}"):
                validate_manifest_dict(bad_audio)

            bad_asset = _load_sample()
            bad_asset["assets"][0]["path"] = bad_path
            with self.assertRaises(ManifestError, msg=f"Should reject asset {bad_path!r}"):
                validate_manifest_dict(bad_asset)

    def test_rejects_bool_subclass_of_int_and_non_finite_numbers(self) -> None:
        cases: list[tuple[str, object]] = [
            ("width", True),
            ("height", False),
            ("scale_percent", True),
        ]
        for key, bad_val in cases:
            raw = _load_sample()
            raw["scene"]["resolution"][key] = bad_val
            with self.assertRaises(ManifestError):
                validate_manifest_dict(raw)

        for bad_fps in (True, False, float("nan"), float("inf")):
            raw = _load_sample()
            raw["scene"]["fps"] = bad_fps
            with self.assertRaises(ManifestError):
                validate_manifest_dict(raw)

        raw = _load_sample()
        raw["output"]["crf"] = True
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

        raw = _load_sample()
        raw["scene"]["samples"] = True
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

        raw = _load_sample()
        raw["assets"][0]["size_bytes"] = False
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

        raw = _load_sample()
        raw["chunking"]["chunks"] = raw["chunking"]["chunks"][:1]
        raw["chunking"]["chunk_count"] = True
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

    def test_schema_parity_constraints_and_additional_properties(self) -> None:
        # Resolution bounds from schemas/job.v1.schema.json
        raw = _load_sample()
        raw["scene"]["resolution"]["width"] = 8
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

        raw = _load_sample()
        raw["scene"]["resolution"]["scale_percent"] = 500
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

        # Audio bounds
        raw = _load_sample()
        raw["audio"]["target_lufs"] = 0.0
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

        raw = _load_sample()
        raw["audio"]["true_peak_db"] = 1.0
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

        raw = _load_sample()
        raw["audio"]["lra"] = 30.0
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

        # additionalProperties: false
        raw = _load_sample()
        raw["unexpected"] = 123
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

        raw = _load_sample()
        raw["scene"]["extra_key"] = "nope"
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

        # output_pattern blocks separators, stray %, and trailing newline
        for bad_pat in ("../frame_%04d.png", "sub/frame_%04d.png", "foo%s_%04d.png", "frame_%04d.png\n"):
            raw = _load_sample()
            raw["scene"]["output_pattern"] = bad_pat
            with self.assertRaises(ManifestError, msg=f"Should reject pattern {bad_pat!r}"):
                validate_manifest_dict(raw)

        # created_at, job_id, name, packed_verified, requirements, metadata
        raw = _load_sample()
        raw["created_at"] = "not-a-timestamp"
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

        raw = _load_sample()
        raw["job_id"] = "ab"
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

        raw = _load_sample()
        raw["scene"]["packed_verified"] = "false"
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

        raw = _load_sample()
        raw["requirements"]["estimated_vram_gb"] = -1.0
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

        raw = _load_sample()
        raw["metadata"] = "bad"
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

        # Duplicate chunk index
        raw = _load_sample()
        raw["chunking"]["chunks"][1]["index"] = 0
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

        # Non-lowercase or trailing-newline sha256
        raw = _load_sample()
        raw["assets"][0]["sha256"] = "0" * 64 + "\n"
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

        # Missing required output fields
        raw = _load_sample()
        del raw["output"]["faststart"]
        with self.assertRaises(ManifestError):
            validate_manifest_dict(raw)

    def test_load_manifest_rejects_malformed_and_nan_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "job.json"
            bad.write_text("{broken json", encoding="utf-8")
            with self.assertRaises(ManifestError):
                load_manifest(bad)

            raw = _load_sample()
            text = json.dumps(raw).replace("30.0", "NaN", 1)
            nan_file = Path(tmp) / "nan_job.json"
            nan_file.write_text(text, encoding="utf-8")
            with self.assertRaises(ManifestError):
                load_manifest(nan_file)

    def test_manifest_schema_json_matches_sample(self) -> None:
        schema = json.loads((REPO_ROOT / "schemas" / "job.v1.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(schema["properties"]["schema_version"]["const"], "1.0")
        self.assertIn("^[^/", schema["properties"]["scene"]["properties"]["output_pattern"]["pattern"])


if __name__ == "__main__":
    unittest.main()
