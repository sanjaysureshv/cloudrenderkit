"""Job manifest schema, validation, chunk planning, and integrity helpers."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

SCHEMA_VERSION = "1.0"
VALID_KINDS = ("blender", "threejs", "remotion", "manim", "motion_canvas")
VALID_TARGETS = ("local", "kaggle", "colab")
VALID_ENGINES = ("CYCLES", "EEVEE_NEXT", "THREEJS", "HYPERFRAMES", "REMOTION", "MANIM", "MOTION_CANVAS")
VALID_DEVICES = ("AUTO", "CUDA", "OPTIX", "HIP", "METAL", "CPU", "EGL")
PATTERN_RE = re.compile(r"^[^/\\%]*%0?\d*d\.png\Z")
SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")
SLUG_RE = re.compile(r"[^a-z0-9]+")

_TOP_REQUIRED_KEYS = (
    "schema_version",
    "job_id",
    "name",
    "created_at",
    "kind",
    "target",
    "scene",
    "chunking",
    "output",
    "assets",
)
_TOP_ALLOWED_KEYS = frozenset(_TOP_REQUIRED_KEYS + ("audio", "requirements", "metadata"))

_SCENE_REQUIRED_KEYS = (
    "entry",
    "engine",
    "device",
    "resolution",
    "fps",
    "frame_start",
    "frame_end",
    "frame_step",
    "output_pattern",
    "packed_verified",
    "warnings",
)
_SCENE_ALLOWED_KEYS = frozenset(_SCENE_REQUIRED_KEYS + ("samples", "color_management"))

_RES_REQUIRED_KEYS = ("width", "height", "scale_percent")
_RES_ALLOWED_KEYS = frozenset(_RES_REQUIRED_KEYS)

_AUDIO_REQUIRED_KEYS = ("path", "target_lufs", "true_peak_db", "lra")
_AUDIO_ALLOWED_KEYS = frozenset(_AUDIO_REQUIRED_KEYS)

_CHUNKING_REQUIRED_KEYS = ("chunk_count", "chunks")
_CHUNKING_ALLOWED_KEYS = frozenset(_CHUNKING_REQUIRED_KEYS)

_CHUNK_REQUIRED_KEYS = ("index", "frame_start", "frame_end", "frame_count")
_CHUNK_ALLOWED_KEYS = frozenset(_CHUNK_REQUIRED_KEYS)

_OUTPUT_REQUIRED_KEYS = (
    "format",
    "video_codec",
    "crf",
    "pixel_format",
    "faststart",
    "audio_codec",
    "audio_bitrate",
)
_OUTPUT_ALLOWED_KEYS = frozenset(_OUTPUT_REQUIRED_KEYS)

_ASSET_REQUIRED_KEYS = ("path", "size_bytes", "sha256")
_ASSET_ALLOWED_KEYS = frozenset(_ASSET_REQUIRED_KEYS)


class ManifestError(ValueError):
    """Raised when a job.json manifest is invalid or incompatible."""


@dataclass(frozen=True)
class Resolution:
    width: int = 1920
    height: int = 1080
    scale_percent: int = 100


@dataclass(frozen=True)
class FrameChunk:
    index: int
    frame_start: int
    frame_end: int
    frame_count: int


@dataclass(frozen=True)
class ChunkPlan:
    chunk_count: int
    chunks: list[FrameChunk]


@dataclass(frozen=True)
class SceneSpec:
    entry: str
    engine: str
    device: str = "AUTO"
    samples: int | None = 64
    resolution: Resolution = field(default_factory=Resolution)
    fps: float = 30.0
    frame_start: int = 1
    frame_end: int = 120
    frame_step: int = 1
    output_pattern: str = "frame_%04d.png"
    color_management: dict[str, str] | None = None
    packed_verified: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AudioSpec:
    path: str
    target_lufs: float = -14.0
    true_peak_db: float = -1.5
    lra: float = 11.0


@dataclass(frozen=True)
class OutputSpec:
    format: str = "mp4"
    video_codec: str = "libx264"
    crf: int = 16
    pixel_format: str = "yuv420p"
    faststart: bool = True
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"


@dataclass(frozen=True)
class AssetRecord:
    path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class JobManifest:
    schema_version: str
    job_id: str
    name: str
    created_at: str
    kind: str
    target: str
    scene: SceneSpec
    audio: AudioSpec | None
    chunking: ChunkPlan
    output: OutputSpec
    assets: list[AssetRecord] = field(default_factory=list)
    requirements: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False) + "\n"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JobManifest:
        validate_manifest_dict(data)
        scene_raw = data["scene"]
        res_raw = scene_raw["resolution"]
        cm_raw = scene_raw.get("color_management")
        scene = SceneSpec(
            entry=scene_raw["entry"],
            engine=scene_raw["engine"],
            device=scene_raw["device"],
            samples=scene_raw.get("samples"),
            resolution=Resolution(
                width=res_raw["width"],
                height=res_raw["height"],
                scale_percent=res_raw["scale_percent"],
            ),
            fps=float(scene_raw["fps"]),
            frame_start=scene_raw["frame_start"],
            frame_end=scene_raw["frame_end"],
            frame_step=scene_raw["frame_step"],
            output_pattern=scene_raw["output_pattern"],
            color_management=dict(cm_raw) if cm_raw is not None else None,
            packed_verified=scene_raw["packed_verified"],
            warnings=list(scene_raw["warnings"]),
        )
        audio_raw = data.get("audio")
        audio = (
            AudioSpec(
                path=audio_raw["path"],
                target_lufs=float(audio_raw["target_lufs"]),
                true_peak_db=float(audio_raw["true_peak_db"]),
                lra=float(audio_raw["lra"]),
            )
            if audio_raw is not None
            else None
        )
        chunk_raw = data["chunking"]
        chunks = [
            FrameChunk(
                index=c["index"],
                frame_start=c["frame_start"],
                frame_end=c["frame_end"],
                frame_count=c["frame_count"],
            )
            for c in chunk_raw["chunks"]
        ]
        out_raw = data["output"]
        output = OutputSpec(
            format=out_raw["format"],
            video_codec=out_raw["video_codec"],
            crf=out_raw["crf"],
            pixel_format=out_raw["pixel_format"],
            faststart=out_raw["faststart"],
            audio_codec=out_raw["audio_codec"],
            audio_bitrate=out_raw["audio_bitrate"],
        )
        assets = [
            AssetRecord(
                path=a["path"],
                size_bytes=a["size_bytes"],
                sha256=a["sha256"],
            )
            for a in data["assets"]
        ]
        return cls(
            schema_version=data["schema_version"],
            job_id=data["job_id"],
            name=data["name"],
            created_at=data["created_at"],
            kind=data["kind"],
            target=data["target"],
            scene=scene,
            audio=audio,
            chunking=ChunkPlan(chunk_count=chunk_raw["chunk_count"], chunks=chunks),
            output=output,
            assets=assets,
            requirements=dict(data.get("requirements", {})),
            metadata=dict(data.get("metadata", {})),
        )


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_required_keys(obj: dict[str, Any], required: tuple[str, ...], label: str) -> None:
    missing = [k for k in required if k not in obj]
    if missing:
        prefix = f"{label}: " if label else ""
        raise ManifestError(f"{prefix}missing required manifest fields: {', '.join(missing)}")


def _check_no_extra_keys(obj: dict[str, Any], allowed: frozenset[str], label: str) -> None:
    extra = sorted(k for k in obj if k not in allowed)
    if extra:
        prefix = f"{label}: " if label else ""
        raise ManifestError(f"{prefix}unexpected manifest fields: {', '.join(extra)}")


def _is_safe_rel_path(value: Any) -> bool:
    if not isinstance(value, str) or not value or "\x00" in value or "\\" in value:
        return False
    posix = PurePosixPath(value)
    win = PureWindowsPath(value)
    if posix.is_absolute() or win.is_absolute() or win.drive or win.root:
        return False
    if ".." in posix.parts or value == ".":
        return False
    return True


def _is_iso_datetime(value: Any) -> bool:
    if not isinstance(value, str) or not value or ("T" not in value and "t" not in value):
        return False
    normalized = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return False
    return dt.tzinfo is not None


def _reject_json_constant(token: str) -> Any:
    raise ManifestError(f"Invalid JSON numeric constant: {token}")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def make_job_id(name: str, seed: str = "") -> str:
    slug = SLUG_RE.sub("-", name.lower()).strip("-")[:40] or "render-job"
    digest = hashlib.sha256(f"{slug}:{seed}:{utc_now_iso()}".encode()).hexdigest()[:8]
    return f"{slug}-{digest}"


def choose_output_pattern(frame_end: int) -> str:
    digits = max(4, len(str(max(frame_end, 1))))
    return f"frame_%0{digits}d.png"


def plan_chunks(
    frame_start: int,
    frame_end: int,
    chunk_count: int,
    frame_step: int = 1,
) -> ChunkPlan:
    """Split a frame range into balanced, contiguous, non-overlapping chunks."""
    if not _is_int(frame_start) or not _is_int(frame_end):
        raise ManifestError(f"frame_start and frame_end must be integers: {frame_start}..{frame_end}")
    if frame_start < 0 or frame_end < frame_start:
        raise ManifestError(f"Invalid frame range: {frame_start}..{frame_end}")
    if not _is_int(frame_step) or frame_step < 1:
        raise ManifestError(f"frame_step must be an integer >= 1, got {frame_step}")
    if not _is_int(chunk_count) or chunk_count < 1:
        raise ManifestError(f"chunk_count must be an integer >= 1, got {chunk_count}")

    frames = list(range(frame_start, frame_end + 1, frame_step))
    if not frames:
        raise ManifestError("Frame range produced zero frames")

    effective_count = min(chunk_count, len(frames))
    base, remainder = divmod(len(frames), effective_count)
    chunks: list[FrameChunk] = []
    cursor = 0
    for idx in range(effective_count):
        size = base + (1 if idx < remainder else 0)
        group = frames[cursor : cursor + size]
        cursor += size
        chunks.append(
            FrameChunk(
                index=idx,
                frame_start=group[0],
                frame_end=group[-1],
                frame_count=len(group),
            )
        )
    return ChunkPlan(chunk_count=effective_count, chunks=chunks)


def validate_manifest_dict(data: dict[str, Any]) -> None:
    """Validate a raw dict against the CloudRenderKit job.json v1 contract."""
    if not isinstance(data, dict):
        raise ManifestError("job.json must be a JSON object")

    _check_required_keys(data, _TOP_REQUIRED_KEYS, "")
    _check_no_extra_keys(data, _TOP_ALLOWED_KEYS, "")

    if data["schema_version"] != SCHEMA_VERSION:
        raise ManifestError(
            f"Unsupported schema_version '{data['schema_version']}' (expected '{SCHEMA_VERSION}')"
        )

    job_id = data["job_id"]
    if not isinstance(job_id, str) or not (3 <= len(job_id) <= 80):
        raise ManifestError("job_id must be a string between 3 and 80 characters")

    name = data["name"]
    if not isinstance(name, str) or not (1 <= len(name) <= 120):
        raise ManifestError("name must be a string between 1 and 120 characters")

    if not _is_iso_datetime(data["created_at"]):
        raise ManifestError(f"created_at must be an ISO-8601 date-time with timezone, got '{data['created_at']}'")

    kind = data["kind"]
    if not isinstance(kind, str) or kind not in VALID_KINDS:
        raise ManifestError(f"Invalid kind '{kind}', expected one of {VALID_KINDS}")

    target = data["target"]
    if not isinstance(target, str) or target not in VALID_TARGETS:
        raise ManifestError(f"Invalid target '{target}', expected one of {VALID_TARGETS}")

    scene = data["scene"]
    if not isinstance(scene, dict):
        raise ManifestError("scene must be an object")
    _check_required_keys(scene, _SCENE_REQUIRED_KEYS, "scene")
    _check_no_extra_keys(scene, _SCENE_ALLOWED_KEYS, "scene")

    entry = scene["entry"]
    if not _is_safe_rel_path(entry):
        raise ManifestError(f"scene.entry must be a safe relative POSIX path, got '{entry}'")

    engine = scene["engine"]
    if not isinstance(engine, str) or engine not in VALID_ENGINES:
        raise ManifestError(f"Invalid engine '{engine}', expected one of {VALID_ENGINES}")

    device = scene["device"]
    if not isinstance(device, str) or device not in VALID_DEVICES:
        raise ManifestError(f"Invalid device '{device}', expected one of {VALID_DEVICES}")

    if "samples" in scene and scene["samples"] is not None:
        if not _is_int(scene["samples"]) or scene["samples"] < 1:
            raise ManifestError("scene.samples must be null or an integer >= 1")

    res = scene["resolution"]
    if not isinstance(res, dict):
        raise ManifestError("scene.resolution must be an object")
    _check_required_keys(res, _RES_REQUIRED_KEYS, "scene.resolution")
    _check_no_extra_keys(res, _RES_ALLOWED_KEYS, "scene.resolution")
    for dim in ("width", "height"):
        val = res[dim]
        if not _is_int(val) or not (16 <= val <= 16384):
            raise ManifestError(f"scene.resolution.{dim} must be an integer between 16 and 16384")
    scale = res["scale_percent"]
    if not _is_int(scale) or not (1 <= scale <= 400):
        raise ManifestError("scene.resolution.scale_percent must be an integer between 1 and 400")

    fps = scene["fps"]
    if not _is_number(fps) or fps <= 0 or fps > 240:
        raise ManifestError("scene.fps must be a finite number in (0, 240]")

    f_start = scene["frame_start"]
    f_end = scene["frame_end"]
    f_step = scene["frame_step"]
    if not _is_int(f_start) or not _is_int(f_end) or f_start < 0 or f_end < f_start:
        raise ManifestError(f"Invalid scene frame range: {f_start}..{f_end}")
    if not _is_int(f_step) or f_step < 1:
        raise ManifestError("scene.frame_step must be an integer >= 1")

    pattern = scene["output_pattern"]
    if not isinstance(pattern, str) or not PATTERN_RE.match(pattern):
        raise ManifestError(
            f"scene.output_pattern '{pattern}' must be a filename ending with %0Nd.png (no path separators)"
        )

    if "color_management" in scene and scene["color_management"] is not None:
        cm = scene["color_management"]
        if not isinstance(cm, dict):
            raise ManifestError("scene.color_management must be an object or null")
        for key in ("view_transform", "look"):
            if key in cm and not isinstance(cm[key], str):
                raise ManifestError(f"scene.color_management.{key} must be a string")

    if not isinstance(scene["packed_verified"], bool):
        raise ManifestError("scene.packed_verified must be a boolean")

    warnings = scene["warnings"]
    if not isinstance(warnings, list) or not all(isinstance(w, str) for w in warnings):
        raise ManifestError("scene.warnings must be a list of strings")

    audio = data.get("audio")
    if audio is not None:
        if not isinstance(audio, dict):
            raise ManifestError("audio must be an object or null")
        _check_required_keys(audio, _AUDIO_REQUIRED_KEYS, "audio")
        _check_no_extra_keys(audio, _AUDIO_ALLOWED_KEYS, "audio")
        apath = audio["path"]
        if not _is_safe_rel_path(apath):
            raise ManifestError(f"audio.path must be a safe relative POSIX path, got '{apath}'")
        for key, lo, hi in (
            ("target_lufs", -40, -5),
            ("true_peak_db", -12, 0),
            ("lra", 1, 25),
        ):
            val = audio[key]
            if not _is_number(val) or not (lo <= val <= hi):
                raise ManifestError(f"audio.{key} must be a finite number between {lo} and {hi}")

    chunking = data["chunking"]
    if not isinstance(chunking, dict):
        raise ManifestError("chunking must be an object")
    _check_required_keys(chunking, _CHUNKING_REQUIRED_KEYS, "chunking")
    _check_no_extra_keys(chunking, _CHUNKING_ALLOWED_KEYS, "chunking")

    chunks = chunking["chunks"]
    if not isinstance(chunks, list) or not chunks:
        raise ManifestError("chunking.chunks must be a non-empty list")
    chunk_count = chunking["chunk_count"]
    if not _is_int(chunk_count) or chunk_count < 1:
        raise ManifestError("chunking.chunk_count must be an integer >= 1")
    if chunk_count != len(chunks):
        raise ManifestError("chunking.chunk_count must match len(chunking.chunks)")

    seen_indices: set[int] = set()
    for idx, chunk in enumerate(chunks):
        label = f"chunking.chunks[{idx}]"
        if not isinstance(chunk, dict):
            raise ManifestError(f"{label} must be an object")
        _check_required_keys(chunk, _CHUNK_REQUIRED_KEYS, label)
        _check_no_extra_keys(chunk, _CHUNK_ALLOWED_KEYS, label)
        c_index = chunk["index"]
        c_start = chunk["frame_start"]
        c_end = chunk["frame_end"]
        c_count = chunk["frame_count"]
        if not _is_int(c_index) or c_index < 0:
            raise ManifestError(f"{label}.index must be an integer >= 0")
        if c_index in seen_indices:
            raise ManifestError(f"{label}.index duplicates chunk index {c_index}")
        seen_indices.add(c_index)
        if not _is_int(c_start) or not _is_int(c_end) or c_start < 0 or c_end < c_start:
            raise ManifestError(f"{label} has invalid frame range: {c_start}..{c_end}")
        if not _is_int(c_count) or c_count < 1:
            raise ManifestError(f"{label}.frame_count must be an integer >= 1")

    output = data["output"]
    if not isinstance(output, dict):
        raise ManifestError("output must be an object")
    _check_required_keys(output, _OUTPUT_REQUIRED_KEYS, "output")
    _check_no_extra_keys(output, _OUTPUT_ALLOWED_KEYS, "output")
    if output["format"] != "mp4":
        raise ManifestError("output.format must be 'mp4'")
    for key in ("video_codec", "pixel_format", "audio_codec", "audio_bitrate"):
        if not isinstance(output[key], str):
            raise ManifestError(f"output.{key} must be a string")
    crf = output["crf"]
    if not _is_int(crf) or not (0 <= crf <= 51):
        raise ManifestError("output.crf must be an integer between 0 and 51")
    if not isinstance(output["faststart"], bool):
        raise ManifestError("output.faststart must be a boolean")

    assets = data["assets"]
    if not isinstance(assets, list):
        raise ManifestError("assets must be a list")
    for idx, asset in enumerate(assets):
        label = f"assets[{idx}]"
        if not isinstance(asset, dict):
            raise ManifestError(f"{label} must be an object")
        _check_required_keys(asset, _ASSET_REQUIRED_KEYS, label)
        _check_no_extra_keys(asset, _ASSET_ALLOWED_KEYS, label)
        if not _is_safe_rel_path(asset["path"]):
            raise ManifestError(f"{label}.path must be a safe relative POSIX path, got '{asset['path']}'")
        if not _is_int(asset["size_bytes"]) or asset["size_bytes"] < 0:
            raise ManifestError(f"{label}.size_bytes must be an integer >= 0")
        sha = asset["sha256"]
        if not isinstance(sha, str) or not SHA256_RE.match(sha):
            raise ManifestError(f"{label}.sha256 must be a 64-char lowercase hex string")

    if "requirements" in data:
        req = data["requirements"]
        if not isinstance(req, dict):
            raise ManifestError("requirements must be an object")
        for key in ("blender_version", "node_version"):
            if key in req and req[key] is not None and not isinstance(req[key], str):
                raise ManifestError(f"requirements.{key} must be a string or null")
        if "hyperframes" in req and not isinstance(req["hyperframes"], bool):
            raise ManifestError("requirements.hyperframes must be a boolean")
        if "estimated_vram_gb" in req and req["estimated_vram_gb"] is not None:
            vram = req["estimated_vram_gb"]
            if not _is_number(vram) or vram < 0:
                raise ManifestError("requirements.estimated_vram_gb must be a non-negative finite number or null")

    if "metadata" in data and not isinstance(data["metadata"], dict):
        raise ManifestError("metadata must be an object")


def load_manifest(path: Path) -> JobManifest:
    """Load and validate a job.json file from disk."""
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ManifestError(f"Invalid job.json '{path}': {exc}") from exc
    return JobManifest.from_dict(data)
