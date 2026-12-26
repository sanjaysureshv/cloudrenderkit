from __future__ import annotations

import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from cloudrenderkit.resume import (
    FrameRange,
    coalesce_ranges,
    is_valid_png,
    scan_resume_status,
    write_state_file,
)


def _make_minimal_png(width: int = 1, height: int = 1) -> bytes:
    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"\x00\xff\x00\x00"
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


class TestResume(unittest.TestCase):
    def test_png_integrity_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "frame_0001.png"
            good.write_bytes(_make_minimal_png())
            self.assertTrue(is_valid_png(good))

            truncated = Path(tmp) / "frame_0002.png"
            truncated.write_bytes(_make_minimal_png()[:-8])
            self.assertFalse(is_valid_png(truncated))

            empty = Path(tmp) / "frame_0003.png"
            empty.write_bytes(b"")
            self.assertFalse(is_valid_png(empty))

            # Bad IHDR CRC
            bad_crc = bytearray(_make_minimal_png())
            bad_crc[30] ^= 0xFF
            bad_crc_path = Path(tmp) / "frame_0004.png"
            bad_crc_path.write_bytes(bytes(bad_crc))
            self.assertFalse(is_valid_png(bad_crc_path))

            # Zero width PNG with valid CRC
            zero_w = Path(tmp) / "frame_0005.png"
            zero_w.write_bytes(_make_minimal_png(width=0, height=1))
            self.assertFalse(is_valid_png(zero_w))

    def test_frame_range_count_with_step(self) -> None:
        self.assertEqual(FrameRange(1, 5).count, 5)
        self.assertEqual(FrameRange(1, 9, step=2).count, 5)
        self.assertEqual(FrameRange(7, 7, step=3).count, 1)
        self.assertEqual(FrameRange(10, 5, step=1).count, 0)

    def test_coalesce_ranges_and_scan_status(self) -> None:
        self.assertEqual(
            [(r.start, r.end, r.count) for r in coalesce_ranges([3, 4, 5, 8, 10, 11])],
            [(3, 5, 3), (8, 8, 1), (10, 11, 2)],
        )
        self.assertEqual(
            [(r.start, r.end, r.step, r.count) for r in coalesce_ranges([1, 3, 5, 9, 11], frame_step=2)],
            [(1, 5, 2, 3), (9, 11, 2, 2)],
        )
        with self.assertRaises(ValueError):
            coalesce_ranges([1, 2], frame_step=0)

        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp)
            valid_bytes = _make_minimal_png()
            for f in (1, 2, 5):
                (frames_dir / f"frame_{f:04d}.png").write_bytes(valid_bytes)
            # Corrupt frame 3
            (frames_dir / "frame_0003.png").write_bytes(valid_bytes[:-10])

            status = scan_resume_status(frames_dir, 1, 6, remove_corrupted=True)
            self.assertEqual(status.completed_frames, [1, 2, 5])
            self.assertEqual(status.corrupted_frames, [3])
            self.assertEqual(status.missing_frames, [3, 4, 6])
            self.assertEqual([(r.start, r.end) for r in status.missing_ranges], [(3, 4), (6, 6)])
            self.assertFalse((frames_dir / "frame_0003.png").exists())

            state_path = frames_dir / "state.json"
            sibling_tmp = frames_dir / "state.tmp"
            sibling_tmp.write_text("keep-me", encoding="utf-8")
            write_state_file(state_path, job_id="job-1", chunk_index=0, status=status, state="partial")
            self.assertTrue(state_path.is_file())
            self.assertEqual(sibling_tmp.read_text(encoding="utf-8"), "keep-me")
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["frame_step"], 1)
            self.assertEqual(saved["missing_ranges"][0]["step"], 1)

    def test_scan_resume_status_stepped_and_directory_named_like_frame(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp)
            valid_bytes = _make_minimal_png()
            (frames_dir / "frame_0001.png").write_bytes(valid_bytes)
            (frames_dir / "frame_0003.png").mkdir()  # directory colliding with frame filename

            status = scan_resume_status(frames_dir, 1, 9, frame_step=2, remove_corrupted=True)
            self.assertEqual(status.total_frames, 5)
            self.assertEqual(status.completed_frames, [1])
            self.assertEqual(status.corrupted_frames, [3])
            self.assertEqual(status.missing_frames, [3, 5, 7, 9])
            self.assertEqual(status.missing_ranges[0].count, 4)
            self.assertTrue((frames_dir / "frame_0003.png").is_dir())


if __name__ == "__main__":
    unittest.main()
