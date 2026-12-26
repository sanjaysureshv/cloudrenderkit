"""Auto-resume helpers: PNG integrity checks, missing-frame coalescing, state tracking."""

from __future__ import annotations

import json
import os
import struct
import tempfile
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

from cloudrenderkit.schema import utc_now_iso

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_IEND_TRAILER = b"\x00\x00\x00\x00IEND\xaeB`\x82"


@dataclass(frozen=True)
class FrameRange:
    start: int
    end: int
    step: int = 1

    @property
    def count(self) -> int:
        if self.end < self.start or self.step < 1:
            return 0
        return ((self.end - self.start) // self.step) + 1


@dataclass
class ResumeStatus:
    frame_start: int
    frame_end: int
    frame_step: int
    total_frames: int
    completed_frames: list[int]
    missing_frames: list[int]
    corrupted_frames: list[int]
    missing_ranges: list[FrameRange]

    @property
    def percent_complete(self) -> float:
        if self.total_frames == 0:
            return 100.0
        return (len(self.completed_frames) / self.total_frames) * 100.0


def format_frame_filename(pattern: str, frame: int) -> str:
    return pattern % frame


def is_valid_png(path: Path, min_bytes: int = 32, check_iend: bool = True) -> bool:
    """Verify a PNG file exists, has valid signature, IHDR dimensions/CRC, and optional IEND trailer."""
    try:
        if not path.is_file():
            return False
        size = path.stat().st_size
        if size < min_bytes:
            return False
        with path.open("rb") as handle:
            head = handle.read(33)
            if len(head) < 33 or head[:8] != PNG_SIGNATURE:
                return False
            ihdr_len = struct.unpack(">I", head[8:12])[0]
            if ihdr_len != 13 or head[12:16] != b"IHDR":
                return False
            width, height = struct.unpack(">II", head[16:24])
            if width == 0 or height == 0:
                return False
            expected_crc = struct.unpack(">I", head[29:33])[0]
            actual_crc = zlib.crc32(head[12:29]) & 0xFFFFFFFF
            if actual_crc != expected_crc:
                return False
            if check_iend:
                if size < 45:
                    return False
                handle.seek(size - 12)
                tail = handle.read(12)
                if tail != PNG_IEND_TRAILER:
                    return False
        return True
    except OSError:
        return False


def coalesce_ranges(frames: list[int], frame_step: int = 1) -> list[FrameRange]:
    """Merge sorted frame numbers into contiguous ranges (for given frame_step)."""
    if frame_step < 1:
        raise ValueError(f"frame_step must be >= 1, got {frame_step}")
    if not frames:
        return []
    ordered = sorted(set(frames))
    ranges: list[FrameRange] = []
    start = prev = ordered[0]
    for f in ordered[1:]:
        if f - prev == frame_step:
            prev = f
        else:
            ranges.append(FrameRange(start=start, end=prev, step=frame_step))
            start = prev = f
    ranges.append(FrameRange(start=start, end=prev, step=frame_step))
    return ranges


def scan_resume_status(
    frames_dir: Path,
    frame_start: int,
    frame_end: int,
    pattern: str = "frame_%04d.png",
    frame_step: int = 1,
    remove_corrupted: bool = False,
) -> ResumeStatus:
    """Inspect ``frames_dir`` and compute completed, missing, and corrupted frames."""
    if frame_start < 0 or frame_end < frame_start:
        raise ValueError(f"Invalid frame range: {frame_start}..{frame_end}")
    if frame_step < 1:
        raise ValueError(f"frame_step must be >= 1, got {frame_step}")

    expected = list(range(frame_start, frame_end + 1, frame_step))
    completed: list[int] = []
    missing: list[int] = []
    corrupted: list[int] = []

    for frame in expected:
        frame_path = frames_dir / format_frame_filename(pattern, frame)
        if not frame_path.exists():
            missing.append(frame)
        elif is_valid_png(frame_path):
            completed.append(frame)
        else:
            corrupted.append(frame)
            missing.append(frame)
            if remove_corrupted and (frame_path.is_file() or frame_path.is_symlink()):
                frame_path.unlink(missing_ok=True)

    return ResumeStatus(
        frame_start=frame_start,
        frame_end=frame_end,
        frame_step=frame_step,
        total_frames=len(expected),
        completed_frames=completed,
        missing_frames=missing,
        corrupted_frames=corrupted,
        missing_ranges=coalesce_ranges(missing, frame_step=frame_step),
    )


def write_state_file(
    state_path: Path,
    *,
    job_id: str,
    chunk_index: int | None,
    status: ResumeStatus,
    state: str,
) -> None:
    payload = {
        "job_id": job_id,
        "chunk_index": chunk_index,
        "state": state,
        "updated_at": utc_now_iso(),
        "frame_start": status.frame_start,
        "frame_end": status.frame_end,
        "frame_step": status.frame_step,
        "total_frames": status.total_frames,
        "completed_count": len(status.completed_frames),
        "missing_count": len(status.missing_frames),
        "corrupted_count": len(status.corrupted_frames),
        "percent_complete": round(status.percent_complete, 2),
        "missing_ranges": [asdict(r) for r in status.missing_ranges],
    }
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=state_path.parent,
            prefix=f".{state_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(json.dumps(payload, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, state_path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
