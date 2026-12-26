"""Pure-Python lightweight `.blend` file inspector.

Works even when Blender is not installed locally: detects file compression
(plain / gzip / zstd), Blender header version, and scans uncompressed `.blend`
bytes (plus zstd-compressed bytes on Python 3.14+ where stdlib ``compression.zstd``
is available) for suspicious absolute/relative external texture or font paths.
When Blender *is* available, use ``blender_scripts/pack_check.py`` for
authoritative ``bpy.data`` validation and automatic packing.
"""

from __future__ import annotations

import gzip
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

try:
    from compression import zstd as _stdlib_zstd
except ImportError:
    _stdlib_zstd = None  # type: ignore[assignment]

GZIP_MAGIC = b"\x1f\x8b"
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
BLEND_HEADER_RE = re.compile(rb"^BLENDER([_-])([vV])(\d{3})")
BLEND_HEADER_V5_RE = re.compile(rb"^BLENDER\d{2}([_-])\d{2}([vV])(\d{4})")

EXTERNAL_PATH_RE = re.compile(
    rb"(?:(?<![A-Za-z0-9:])//|(?<![A-Za-z])[A-Za-z]:[\\/]|/Users/|/home/|/mnt/)[^\x00\r\n\"'<>]{2,180}"
    rb"\.(?:png|jpe?g|exr|hdr|tiff?|tga|webp|bmp|otf|ttf|woff2?|mp4|mov|wav|mp3|ogg|flac)",
    re.IGNORECASE,
)

_READ_CHUNK_SIZE = 64 * 1024


@dataclass
class BlendInspection:
    path: Path
    size_bytes: int
    compression: str = "none"
    blender_version: str | None = None
    pointer_size: int | None = None
    endianness: str | None = None
    valid_header: bool = False
    external_refs: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _read_bounded(stream: BinaryIO, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    remaining = max_bytes
    while remaining > 0:
        block = stream.read(min(_READ_CHUNK_SIZE, remaining))
        if not block:
            break
        chunks.append(block)
        remaining -= len(block)
    return b"".join(chunks)


def _read_header_and_sample(
    path: Path,
    max_bytes: int = 8 * 1024 * 1024,
) -> tuple[str, bytes, str | None]:
    with path.open("rb") as handle:
        prefix = handle.read(4)
        handle.seek(0)
        if prefix.startswith(GZIP_MAGIC):
            chunks: list[bytes] = []
            remaining = max_bytes
            try:
                with gzip.GzipFile(fileobj=handle, mode="rb") as gz:
                    while remaining > 0:
                        block = gz.read(min(_READ_CHUNK_SIZE, remaining))
                        if not block:
                            break
                        chunks.append(block)
                        remaining -= len(block)
                return "gzip", b"".join(chunks), None
            except (EOFError, OSError, zlib.error) as exc:
                return "gzip", b"".join(chunks), f"Corrupted or truncated gzip stream: {exc}"
        if prefix.startswith(ZSTD_MAGIC):
            if _stdlib_zstd is None:
                return "zstd", b"", None
            chunks = []
            remaining = max_bytes
            try:
                with _stdlib_zstd.ZstdFile(handle, mode="rb") as zf:
                    while remaining > 0:
                        block = zf.read(min(_READ_CHUNK_SIZE, remaining))
                        if not block:
                            break
                        chunks.append(block)
                        remaining -= len(block)
                return "zstd", b"".join(chunks), None
            except (EOFError, OSError, ValueError, RuntimeError, _stdlib_zstd.ZstdError) as exc:
                return "zstd", b"".join(chunks), f"Corrupted or truncated zstd stream: {exc}"
        return "none", _read_bounded(handle, max_bytes), None


def _parse_blend_header(sample: bytes) -> tuple[int, str, str] | None:
    head = sample[:24]
    match_v5 = BLEND_HEADER_V5_RE.match(head)
    if match_v5:
        ptr_char, endian_char, ver_digits = match_v5.groups()
        ver_str = ver_digits.decode("ascii")
        version = f"{int(ver_str[:2])}.{int(ver_str[2:])}"
    else:
        match = BLEND_HEADER_RE.match(head)
        if not match:
            return None
        ptr_char, endian_char, ver_digits = match.groups()
        ver_str = ver_digits.decode("ascii")
        version = f"{int(ver_str[0])}.{int(ver_str[1:])}"
    pointer_size = 64 if ptr_char == b"-" else 32
    endianness = "little" if endian_char == b"v" else "big"
    return pointer_size, endianness, version


def inspect_blend_file(path: Path) -> BlendInspection:
    """Inspect a `.blend` file without launching Blender."""
    if not path.is_file():
        raise FileNotFoundError(f"Blend file not found: {path}")

    info = BlendInspection(path=path, size_bytes=path.stat().st_size)
    compression, sample, read_error = _read_header_and_sample(path)
    info.compression = compression

    if compression == "zstd" and _stdlib_zstd is None:
        # Blender 3.0+ defaults to zstd compression; stdlib Python <3.14 lacks zstd.
        info.valid_header = True
        info.warnings.append(
            "File uses zstd compression (Blender 3.0+). Run with Blender installed "
            "or pass --pack for authoritative texture/font verification."
        )
        return info

    if read_error:
        info.warnings.append(read_error)

    parsed = _parse_blend_header(sample)
    if parsed is None:
        if read_error:
            info.warnings.append(
                f"File begins with {compression} magic bytes but could not be decoded into a valid BLENDER header."
            )
        else:
            info.warnings.append(
                "File does not begin with a standard BLENDER header (may be corrupted or non-blend)."
            )
        return info

    info.valid_header = True
    info.pointer_size, info.endianness, info.blender_version = parsed

    refs: set[str] = set()
    for ref_match in EXTERNAL_PATH_RE.finditer(sample):
        decoded = ref_match.group(0).decode("utf-8", errors="ignore").strip()
        if decoded:
            refs.add(decoded)

    info.external_refs = sorted(refs)
    if info.external_refs:
        info.warnings.append(
            f"Detected {len(info.external_refs)} potential external texture/font/media path reference(s). "
            "Verify they are packed (File > External Data > Pack Resources) or re-run with --pack."
        )
    return info
