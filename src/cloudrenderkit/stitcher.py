"""FFmpeg auto-stitcher, EBU R128 (-14 LUFS) audio normalizer, and ffprobe validator."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)
PATTERN_SLOT_RE = re.compile(r"%0?\d*d")
FPS_MODE_ERROR_RE = re.compile(
    r"(?:unrecognized option\s+['\"]?-?fps_mode['\"]?|option\s+['\"]?-?fps_mode['\"]?\s+not found)",
    re.IGNORECASE,
)

_LOUDNORM_BOUNDS: dict[str, tuple[float, float]] = {
    "input_i": (-99.0, 0.0),
    "input_tp": (-99.0, 99.0),
    "input_lra": (0.0, 99.0),
    "input_thresh": (-99.0, 0.0),
    "target_offset": (-99.0, 99.0),
}


@dataclass
class StitchConfig:
    frames_dir: Path
    output_mp4: Path
    fps: float = 30.0
    pattern: str = "frame_%04d.png"
    start_number: int = 1
    audio_path: Path | None = None
    target_lufs: float = -14.0
    true_peak_db: float = -1.5
    lra: float = 11.0
    video_codec: str = "libx264"
    crf: int = 16
    pixel_format: str = "yuv420p"
    faststart: bool = True
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"
    two_pass_loudnorm: bool = True
    shortest: bool = True
    frame_step: int = 1
    audio_start: float = 0.0


@dataclass
class StitchResult:
    output_mp4: Path
    command: list[str]
    loudnorm_stats: dict[str, Any] | None = None
    probe_report: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)


def _format_fps(fps: float) -> str:
    if fps.is_integer():
        return str(int(fps))
    return f"{fps:.12g}"


def _validate_config(config: StitchConfig) -> None:
    if not math.isfinite(config.fps) or config.fps <= 0:
        raise ValueError(f"fps must be a finite number > 0, got {config.fps}")
    if isinstance(config.frame_step, bool) or config.frame_step < 1:
        raise ValueError(f"frame_step must be an integer >= 1, got {config.frame_step}")
    if isinstance(config.start_number, bool) or config.start_number < 0:
        raise ValueError(f"start_number must be an integer >= 0, got {config.start_number}")
    if isinstance(config.crf, bool) or not (0 <= config.crf <= 51):
        raise ValueError(f"crf must be an integer between 0 and 51, got {config.crf}")
    if not math.isfinite(config.audio_start) or config.audio_start < 0:
        raise ValueError(f"audio_start must be a finite number >= 0, got {config.audio_start}")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {token}")


def _has_valid_loudnorm_stats(measured: dict[str, Any] | None) -> bool:
    if not isinstance(measured, dict):
        return False
    for key, (lo, hi) in _LOUDNORM_BOUNDS.items():
        if key not in measured:
            return False
        raw = measured[key]
        if isinstance(raw, bool):
            return False
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(value) or not (lo <= value <= hi):
            return False
    return True


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _collect_stepped_frames(config: StitchConfig) -> list[Path]:
    match = PATTERN_SLOT_RE.search(config.pattern)
    if not match:
        raise ValueError(f"Invalid frame pattern (missing %d specifier): {config.pattern}")
    prefix = re.escape(config.pattern[: match.start()])
    suffix = re.escape(config.pattern[match.end() :])
    name_re = re.compile(rf"^{prefix}(\d+){suffix}\Z")

    matched: list[tuple[int, Path]] = []
    if config.frames_dir.is_dir():
        for entry in config.frames_dir.iterdir():
            if not entry.is_file():
                continue
            m = name_re.match(entry.name)
            if not m:
                continue
            num = int(m.group(1))
            if num >= config.start_number and (num - config.start_number) % config.frame_step == 0:
                matched.append((num, entry))
    matched.sort(key=lambda item: item[0])
    return [path for _, path in matched]


def _write_concat_list(frames: list[Path], frame_duration: float, dest: Path) -> None:
    lines: list[str] = []
    for frame in frames:
        escaped = frame.resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
        lines.append(f"duration {frame_duration:.9f}")
    # FFmpeg concat demuxer requires repeating the final file without duration
    # so the last frame is displayed for its full interval.
    last_escaped = frames[-1].resolve().as_posix().replace("'", "'\\''")
    lines.append(f"file '{last_escaped}'")
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_loudnorm_measure_cmd(config: StitchConfig, ffmpeg_bin: str = "ffmpeg") -> list[str]:
    _validate_config(config)
    if config.audio_path is None:
        raise ValueError("audio_path is required to measure loudness")
    af = f"loudnorm=I={config.target_lufs}:TP={config.true_peak_db}:LRA={config.lra}:print_format=json"
    cmd = [ffmpeg_bin, "-hide_banner"]
    if config.audio_start > 0:
        cmd.extend(["-ss", _format_fps(config.audio_start)])
    cmd.extend(
        [
            "-i",
            str(config.audio_path),
            "-af",
            af,
            "-f",
            "null",
            "-",
        ]
    )
    return cmd


def parse_loudnorm_stats(stderr_text: str) -> dict[str, Any] | None:
    matches = list(LOUDNORM_JSON_RE.finditer(stderr_text))
    for match in reversed(matches):
        try:
            parsed = json.loads(match.group(0), parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError):
            continue
        if _has_valid_loudnorm_stats(parsed):
            return parsed
    return None


def build_audio_filter(
    config: StitchConfig,
    measured: dict[str, Any] | None = None,
) -> str:
    base = f"loudnorm=I={config.target_lufs}:TP={config.true_peak_db}:LRA={config.lra}"
    if _has_valid_loudnorm_stats(measured):
        assert measured is not None
        return (
            f"{base}:"
            f"measured_I={measured['input_i']}:"
            f"measured_TP={measured['input_tp']}:"
            f"measured_LRA={measured['input_lra']}:"
            f"measured_thresh={measured['input_thresh']}:"
            f"offset={measured['target_offset']}:"
            "linear=true:print_format=summary"
        )
    return f"{base}:print_format=summary"


def build_ffmpeg_mux_cmd(
    config: StitchConfig,
    ffmpeg_bin: str = "ffmpeg",
    loudnorm_stats: dict[str, Any] | None = None,
    concat_file: Path | None = None,
) -> list[str]:
    """Construct the delivery-ready FFmpeg H.264/AAC command.

    When ``config.frame_step > 1``, pass ``concat_file`` (created by
    ``stitch_sequence``) so FFmpeg reads non-consecutive frame indices and
    paces them at ``fps / frame_step`` to keep audio synchronized.
    """
    _validate_config(config)
    cmd = [ffmpeg_bin, "-y", "-hide_banner"]
    if concat_file is not None:
        effective_fps = config.fps / config.frame_step
        cmd.extend(["-f", "concat", "-safe", "0", "-i", str(concat_file)])
        fps_out = _format_fps(effective_fps)
    elif config.frame_step > 1:
        effective_fps = config.fps / config.frame_step
        cmd.extend(["-f", "concat", "-safe", "0", "-i", str(config.frames_dir / "frames_concat.txt")])
        fps_out = _format_fps(effective_fps)
    else:
        input_seq = str(config.frames_dir / config.pattern)
        cmd.extend(
            [
                "-framerate",
                _format_fps(config.fps),
                "-start_number",
                str(config.start_number),
                "-i",
                input_seq,
            ]
        )
        fps_out = None

    if config.audio_path is not None:
        if config.audio_start > 0:
            cmd.extend(["-ss", _format_fps(config.audio_start)])
        cmd.extend(["-i", str(config.audio_path)])

    cmd.extend(
        [
            "-c:v",
            config.video_codec,
            "-crf",
            str(config.crf),
            "-preset",
            "slow",
            "-pix_fmt",
            config.pixel_format,
        ]
    )
    if fps_out is not None:
        cmd.extend(["-r", fps_out, "-fps_mode", "cfr"])
    if config.faststart:
        cmd.extend(["-movflags", "+faststart"])

    if config.audio_path is not None:
        cmd.extend(
            [
                "-af",
                build_audio_filter(config, loudnorm_stats),
                "-c:a",
                config.audio_codec,
                "-b:a",
                config.audio_bitrate,
                "-ar",
                "48000",
            ]
        )
        if config.shortest:
            cmd.append("-shortest")

    cmd.append(str(config.output_mp4))
    return cmd


def probe_video(video_path: Path, ffprobe_bin: str | None = None) -> dict[str, Any]:
    """Run ffprobe and return a compact delivery-validation report."""
    exe = ffprobe_bin or shutil.which("ffprobe")
    if not exe or (not shutil.which(exe) and not Path(exe).is_file()):
        raise FileNotFoundError("ffprobe not found on PATH. Install FFmpeg to validate rendered MP4s.")
    cmd = [
        exe,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-print_format",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed ({proc.returncode}): {(proc.stderr or '').strip()}")
    try:
        raw = json.loads(proc.stdout or "")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise RuntimeError("ffprobe returned unexpected JSON structure")
    streams = raw.get("streams")
    streams = streams if isinstance(streams, list) else []
    fmt = raw.get("format")
    fmt = fmt if isinstance(fmt, dict) else {}
    video_stream = next((s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if isinstance(s, dict) and s.get("codec_type") == "audio"), None)

    checks: list[str] = []
    if video_stream:
        if video_stream.get("codec_name") != "h264":
            checks.append(f"Expected h264 video codec, got {video_stream.get('codec_name')}")
        if video_stream.get("pix_fmt") != "yuv420p":
            checks.append(f"Expected yuv420p pixel format, got {video_stream.get('pix_fmt')}")
    else:
        checks.append("No video stream found in output MP4")

    return {
        "file": str(video_path),
        "size_bytes": _safe_int(fmt.get("size")),
        "duration_sec": _safe_float(fmt.get("duration")),
        "bit_rate": _safe_int(fmt.get("bit_rate")),
        "video": (
            {
                "codec": video_stream.get("codec_name"),
                "pix_fmt": video_stream.get("pix_fmt"),
                "width": video_stream.get("width"),
                "height": video_stream.get("height"),
                "avg_frame_rate": video_stream.get("avg_frame_rate"),
                "nb_frames": video_stream.get("nb_frames"),
            }
            if video_stream
            else None
        ),
        "audio": (
            {
                "codec": audio_stream.get("codec_name"),
                "sample_rate": audio_stream.get("sample_rate"),
                "channels": audio_stream.get("channels"),
                "bit_rate": audio_stream.get("bit_rate"),
            }
            if audio_stream
            else None
        ),
        "delivery_ok": len(checks) == 0,
        "issues": checks,
    }


def stitch_sequence(
    config: StitchConfig,
    *,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    run_probe: bool = True,
    dry_run: bool = False,
) -> StitchResult:
    """Stitch PNG frames (+ optional -14 LUFS audio) into a delivery-ready MP4."""
    _validate_config(config)
    exe = ffmpeg_bin or shutil.which("ffmpeg") or "ffmpeg"
    warnings: list[str] = []
    loudnorm_stats: dict[str, Any] | None = None

    if dry_run:
        cmd = build_ffmpeg_mux_cmd(config, ffmpeg_bin=exe)
        return StitchResult(output_mp4=config.output_mp4, command=cmd, warnings=warnings)

    if not shutil.which(exe) and not Path(exe).is_file():
        raise FileNotFoundError(
            "ffmpeg not found on PATH. Install FFmpeg (apt/brew/winget) before stitching."
        )
    if config.audio_path is not None and not config.audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {config.audio_path}")

    concat_file: Path | None = None
    try:
        if config.frame_step > 1:
            frames = _collect_stepped_frames(config)
            if not frames:
                raise FileNotFoundError(
                    f"No matching frames found in '{config.frames_dir}' for pattern "
                    f"'{config.pattern}' (start_number={config.start_number}, frame_step={config.frame_step})."
                )
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".txt",
                prefix="cloudrenderkit_concat_",
                delete=False,
            ) as tmp:
                concat_file = Path(tmp.name)
            _write_concat_list(frames, config.frame_step / config.fps, concat_file)

        if config.audio_path is not None and config.two_pass_loudnorm:
            measure_cmd = build_loudnorm_measure_cmd(config, ffmpeg_bin=exe)
            measure_proc = subprocess.run(
                measure_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if measure_proc.returncode == 0:
                loudnorm_stats = parse_loudnorm_stats(measure_proc.stderr or "")
            if loudnorm_stats is None:
                warnings.append(
                    "Two-pass loudnorm measurement unavailable or non-finite (e.g. silent audio); "
                    "falling back to single-pass loudnorm."
                )

        config.output_mp4.parent.mkdir(parents=True, exist_ok=True)
        cmd = build_ffmpeg_mux_cmd(
            config,
            ffmpeg_bin=exe,
            loudnorm_stats=loudnorm_stats,
            concat_file=concat_file,
        )
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        stderr_text = proc.stderr or ""
        if proc.returncode != 0 and "-fps_mode" in cmd and FPS_MODE_ERROR_RE.search(stderr_text):
            warnings.append(
                "FFmpeg does not support '-fps_mode' (pre-5.1 build); retrying with legacy '-vsync cfr'."
            )
            cmd = ["-vsync" if token == "-fps_mode" else token for token in cmd]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            stderr_text = proc.stderr or ""
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg stitch failed ({proc.returncode}): {stderr_text.strip()}")
    finally:
        if concat_file is not None:
            concat_file.unlink(missing_ok=True)

    probe_report = None
    if run_probe:
        try:
            probe_report = probe_video(config.output_mp4, ffprobe_bin=ffprobe_bin)
        except FileNotFoundError as exc:
            warnings.append(str(exc))

    return StitchResult(
        output_mp4=config.output_mp4,
        command=cmd,
        loudnorm_stats=loudnorm_stats,
        probe_report=probe_report,
        warnings=warnings,
    )
