"""Smart packer for Blender (.blend) and Three.js / HyperFrames / Remotion / Manim / Motion Canvas bundles."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any
from urllib.parse import unquote

from cloudrenderkit import __version__
from cloudrenderkit.blend_inspect import inspect_blend_file
from cloudrenderkit.schema import (
    SCHEMA_VERSION,
    AssetRecord,
    AudioSpec,
    JobManifest,
    OutputSpec,
    Resolution,
    SceneSpec,
    choose_output_pattern,
    load_manifest,
    make_job_id,
    plan_chunks,
    sha256_file,
    utc_now_iso,
    validate_manifest_dict,
)

IGNORED_NAMES = {
    ".DS_Store",
    "Thumbs.db",
    "node_modules",
    ".git",
    "__pycache__",
    ".ipynb_checkpoints",
    ".venv",
    "__MACOSX",
}
IGNORED_SUFFIXES = {".blend1", ".blend2", ".pyc", ".tmp"}

HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
HTML_LOCAL_REF_RE = re.compile(
    r"""(?:src|href)\s*=\s*["']([^"']+)["']""",
    re.IGNORECASE,
)
ABS_FS_REF_RE = re.compile(
    r"""^(?:[A-Za-z]:[\\/]|\\\\|file://|/Users/|/home/|/mnt/|/tmp/|/var/|/opt/)""",
    re.IGNORECASE,
)
MANIM_IMPORT_RE = re.compile(r"\b(?:from|import)\s+manim\b")
MANIM_SCENE_RE = re.compile(r"^\s*class\s+(\w+)\s*\([^)]*Scene[^)]*\)", re.MULTILINE)

_DETERMINISTIC_ZIP_DATE = (2025, 1, 1, 0, 0, 0)
_ZIP_FILE_MODE = (stat.S_IFREG | 0o644) << 16


@dataclass
class ValidationReport:
    kind: str
    source: Path
    ok: bool
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PackResult:
    bundle_path: Path
    manifest: JobManifest
    warnings: list[str]
    total_uncompressed_bytes: int
    bundle_size_bytes: int


def _scripts_dir() -> Path:
    return Path(__file__).resolve().parent / "blender_scripts"


def _read_package_deps(root: Path) -> dict[str, Any]:
    pkg_file = root / "package.json"
    if not pkg_file.is_file():
        return {}
    try:
        pkg_data = json.loads(pkg_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return {}
    if not isinstance(pkg_data, dict):
        return {}
    deps = pkg_data.get("dependencies")
    dev_deps = pkg_data.get("devDependencies")
    merged: dict[str, Any] = {}
    if isinstance(deps, dict):
        merged.update(deps)
    if isinstance(dev_deps, dict):
        merged.update(dev_deps)
    return merged


def detect_input_kind(source: Path) -> str:
    if source.is_file():
        suffix = source.suffix.lower()
        if suffix == ".blend":
            return "blender"
        if suffix == ".py":
            return "manim"
    if source.is_dir():
        deps = _read_package_deps(source)
        dep_keys = {k.lower() for k in deps}
        if any(k == "remotion" or k.startswith("@remotion/") for k in dep_keys):
            return "remotion"
        if any(k.startswith("@motion-canvas/") for k in dep_keys):
            return "motion_canvas"
        if (source / "index.html").is_file() or (source / "package.json").is_file():
            return "threejs"
        for py in sorted(source.glob("*.py")):
            try:
                content = py.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if MANIM_IMPORT_RE.search(content):
                return "manim"
        blend_files = sorted(source.glob("*.blend"))
        if len(blend_files) == 1:
            return "blender"
    raise ValueError(
        f"Cannot detect scene type for '{source}'. Provide a .blend file, a Manim .py scene, "
        "or a Three.js/HyperFrames/Remotion/Motion Canvas project directory."
    )


def run_blender_pack_check(
    blend_path: Path,
    auto_pack: bool = False,
    output_blend_path: Path | None = None,
    blender_bin: str | None = None,
) -> dict[str, Any] | None:
    """Run Blender headless to inspect unpacked assets and optionally pack them."""
    exe = blender_bin or shutil.which("blender")
    if not exe or (not shutil.which(exe) and not Path(exe).is_file()):
        return None

    script = _scripts_dir() / "pack_check.py"
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        report_path = Path(tmp.name)

    cmd = [exe, "-b", str(blend_path), "--python-exit-code", "1", "-P", str(script), "--"]
    cmd.extend(["--report", str(report_path)])
    if auto_pack:
        cmd.append("--pack")
        if output_blend_path:
            cmd.extend(["--save-as", str(output_blend_path)])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or "").strip() or (proc.stdout or "").strip()
            return {
                "ok": False,
                "error": f"Blender pack check exited with {proc.returncode}: {detail}",
            }
        if report_path.is_file():
            try:
                return json.loads(report_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
                return {"ok": False, "error": f"Invalid JSON report from Blender pack check: {exc}"}
        return {"ok": False, "error": "Blender pack check produced no report JSON."}
    finally:
        report_path.unlink(missing_ok=True)


def _apply_bpy_report(
    bpy_report: dict[str, Any] | None,
    metadata: dict[str, Any],
    warnings: list[str],
    errors: list[str],
) -> None:
    if bpy_report is not None:
        metadata["bpy_report"] = bpy_report
        metadata["packed_verified"] = bool(bpy_report.get("ok")) and not bpy_report.get("unpacked_files")
        if not bpy_report.get("ok"):
            errors.append(bpy_report.get("error", "Blender inspection failed"))
        else:
            unpacked = bpy_report.get("unpacked_files", [])
            missing = bpy_report.get("missing_files", [])
            if unpacked:
                warnings.append(
                    f"Blender reports {len(unpacked)} unpacked external resource(s). "
                    "Re-run with --pack or pack inside Blender before uploading."
                )
            if missing:
                warnings.append(
                    f"Blender reports {len(missing)} missing external file(s): {', '.join(missing[:5])}"
                )
    else:
        metadata["packed_verified"] = False
        warnings.append(
            "Blender binary not found on PATH; used lightweight header/byte scan. "
            "Install Blender or run pack_check inside Colab/Kaggle for full bpy verification."
        )


def validate_blend_source(
    blend_path: Path,
    auto_pack: bool = False,
    blender_bin: str | None = None,
) -> ValidationReport:
    warnings: list[str] = []
    errors: list[str] = []
    metadata: dict[str, Any] = {}

    if not blend_path.is_file():
        return ValidationReport("blender", blend_path, False, warnings, [f"File not found: {blend_path}"])

    quick = inspect_blend_file(blend_path)
    metadata.update(
        {
            "size_bytes": quick.size_bytes,
            "compression": quick.compression,
            "blender_version": quick.blender_version,
            "external_refs_heuristic": quick.external_refs,
        }
    )
    if not quick.valid_header:
        errors.append(f"'{blend_path.name}' does not have a valid BLENDER header.")
    warnings.extend(quick.warnings)

    bpy_report = run_blender_pack_check(blend_path, auto_pack=False, blender_bin=blender_bin)
    _apply_bpy_report(bpy_report, metadata, warnings, errors)

    return ValidationReport(
        kind="blender",
        source=blend_path,
        ok=len(errors) == 0,
        warnings=warnings,
        errors=errors,
        metadata=metadata,
    )


def validate_threejs_source(comp_dir: Path) -> ValidationReport:
    warnings: list[str] = []
    errors: list[str] = []
    metadata: dict[str, Any] = {}

    if not comp_dir.is_dir():
        return ValidationReport("threejs", comp_dir, False, warnings, [f"Directory not found: {comp_dir}"])

    index_file = comp_dir / "index.html"
    pkg_file = comp_dir / "package.json"
    if not index_file.is_file() and not pkg_file.is_file():
        errors.append("Three.js comp directory must contain index.html or package.json.")

    hyperframes = False
    if pkg_file.is_file():
        try:
            pkg_data = json.loads(pkg_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
            errors.append(f"Invalid package.json: {exc}")
        else:
            if not isinstance(pkg_data, dict):
                errors.append("Invalid package.json: root value must be a JSON object.")
            else:
                deps = pkg_data.get("dependencies")
                dev_deps = pkg_data.get("devDependencies")
                merged: dict[str, Any] = {}
                if isinstance(deps, dict):
                    merged.update(deps)
                if isinstance(dev_deps, dict):
                    merged.update(dev_deps)
                hyperframes = any("hyperframes" in k.lower() for k in merged)
                metadata["package_name"] = pkg_data.get("name")

    if index_file.is_file():
        comp_root = comp_dir.resolve()
        html = index_file.read_text(encoding="utf-8", errors="ignore")
        html_no_comments = HTML_COMMENT_RE.sub("", html)
        if "hyperframes" in html_no_comments.lower() or "data-composition" in html_no_comments.lower():
            hyperframes = True
        missing_local: list[str] = []
        outside_refs: list[str] = []
        external_urls: list[str] = []
        abs_refs: list[str] = []
        for match in HTML_LOCAL_REF_RE.finditer(html_no_comments):
            ref = match.group(1).strip()
            ref_lower = ref.lower()
            if not ref or ref_lower.startswith(("#", "data:", "javascript:", "mailto:", "blob:", "tel:")):
                continue
            if ref_lower.startswith(("http://", "https://", "//")):
                external_urls.append(ref)
                continue
            if ABS_FS_REF_RE.match(ref):
                abs_refs.append(ref)
                continue
            clean_ref = unquote(ref.split("?", 1)[0].split("#", 1)[0]).replace("\\", "/").lstrip("/")
            if not clean_ref:
                continue
            candidate = (comp_root / clean_ref).resolve()
            if not candidate.is_relative_to(comp_root):
                outside_refs.append(ref)
            elif not candidate.exists():
                missing_local.append(ref)
        if outside_refs:
            warnings.append(
                f"index.html references path(s) outside project directory (will not be bundled): "
                f"{', '.join(sorted(set(outside_refs))[:5])}"
            )
        if missing_local:
            warnings.append(
                f"index.html references missing local asset(s): {', '.join(sorted(set(missing_local))[:8])}"
            )
        if abs_refs:
            warnings.append(
                f"index.html contains absolute local filesystem path(s): {', '.join(sorted(set(abs_refs))[:5])}"
            )
        if external_urls:
            warnings.append(
                f"index.html loads {len(set(external_urls))} remote URL(s) (CDN/fonts). "
                "Ensure cloud notebooks have internet enabled or vendor them locally."
            )

    metadata["hyperframes"] = hyperframes
    metadata["packed_verified"] = len(errors) == 0
    return ValidationReport(
        kind="threejs",
        source=comp_dir,
        ok=len(errors) == 0,
        warnings=warnings,
        errors=errors,
        metadata=metadata,
    )


def validate_remotion_source(project_dir: Path) -> ValidationReport:
    warnings: list[str] = []
    errors: list[str] = []
    metadata: dict[str, Any] = {}
    if not project_dir.is_dir():
        return ValidationReport("remotion", project_dir, False, warnings, [f"Directory not found: {project_dir}"])
    pkg_file = project_dir / "package.json"
    if not pkg_file.is_file():
        errors.append("Remotion project directory must contain package.json.")
    else:
        deps = _read_package_deps(project_dir)
        dep_keys = {k.lower() for k in deps}
        if not any(k == "remotion" or k.startswith("@remotion/") for k in dep_keys):
            warnings.append("package.json does not list 'remotion' or '@remotion/*' in dependencies.")
        metadata["deps_count"] = len(deps)
    entry_candidates = [
        p for p in ("src/index.ts", "src/index.tsx", "src/Root.tsx", "index.ts", "index.tsx")
        if (project_dir / p).is_file()
    ]
    if not entry_candidates:
        warnings.append("Could not find standard Remotion entry (src/index.ts or src/Root.tsx).")
    metadata["entry"] = entry_candidates[0] if entry_candidates else "package.json"
    metadata["packed_verified"] = len(errors) == 0
    return ValidationReport("remotion", project_dir, len(errors) == 0, warnings, errors, metadata)


def validate_manim_source(source: Path) -> ValidationReport:
    warnings: list[str] = []
    errors: list[str] = []
    metadata: dict[str, Any] = {}
    target_py = source
    if source.is_dir():
        py_files = sorted(source.glob("*.py"))
        manim_pys = [
            p for p in py_files
            if MANIM_IMPORT_RE.search(p.read_text(encoding="utf-8", errors="ignore"))
        ]
        if not manim_pys:
            errors.append(f"No Manim Python scene file found in {source}.")
            return ValidationReport("manim", source, False, warnings, errors, metadata)
        target_py = manim_pys[0]
    if not target_py.is_file():
        return ValidationReport("manim", source, False, warnings, [f"Python scene file not found: {target_py}"])
    text = target_py.read_text(encoding="utf-8", errors="ignore")
    scene_classes = MANIM_SCENE_RE.findall(text)
    if not scene_classes:
        warnings.append(f"No '*Scene' subclass detected in {target_py.name}; pass --entry-symbol explicitly.")
    metadata["scene_file"] = target_py.relative_to(source).as_posix() if source.is_dir() else target_py.name
    metadata["scene_classes"] = scene_classes
    metadata["packed_verified"] = len(errors) == 0
    return ValidationReport("manim", source, len(errors) == 0, warnings, errors, metadata)


def validate_motion_canvas_source(project_dir: Path) -> ValidationReport:
    warnings: list[str] = []
    errors: list[str] = []
    metadata: dict[str, Any] = {}
    if not project_dir.is_dir():
        return ValidationReport("motion_canvas", project_dir, False, warnings, [f"Directory not found: {project_dir}"])
    if not (project_dir / "package.json").is_file():
        errors.append("Motion Canvas project directory must contain package.json.")
    else:
        deps = _read_package_deps(project_dir)
        dep_keys = {k.lower() for k in deps}
        if not any(k.startswith("@motion-canvas/") for k in dep_keys):
            warnings.append("package.json does not list '@motion-canvas/*' in dependencies.")
    entry_candidates = [
        p for p in ("src/project.ts", "src/project.tsx", "package.json")
        if (project_dir / p).is_file()
    ]
    metadata["entry"] = entry_candidates[0] if entry_candidates else "package.json"
    metadata["packed_verified"] = len(errors) == 0
    return ValidationReport("motion_canvas", project_dir, len(errors) == 0, warnings, errors, metadata)


def _iter_comp_files(root: Path, exclude: set[Path] | None = None) -> list[Path]:
    excluded = {p.resolve() for p in exclude} if exclude else set()
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_NAMES)
        for fname in sorted(filenames):
            if fname in IGNORED_NAMES:
                continue
            fpath = Path(dirpath) / fname
            if fpath.suffix.lower() in IGNORED_SUFFIXES:
                continue
            if fpath.is_symlink() and not fpath.exists():
                continue
            if not fpath.is_file():
                continue
            if fpath.resolve() in excluded:
                continue
            files.append(fpath)
    return files


def _write_deterministic_zip_entry(zf: zipfile.ZipFile, arcname: str, data: bytes) -> None:
    info = zipfile.ZipInfo(filename=arcname, date_time=_DETERMINISTIC_ZIP_DATE)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3  # Unix POSIX metadata for cross-platform determinism
    info.external_attr = _ZIP_FILE_MODE
    zf.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def _write_deterministic_zip_file(zf: zipfile.ZipFile, arcname: str, disk_path: Path) -> None:
    info = zipfile.ZipInfo(filename=arcname, date_time=_DETERMINISTIC_ZIP_DATE)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = _ZIP_FILE_MODE
    with disk_path.open("rb") as src, zf.open(info, mode="w") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)


def _pick_int(explicit: int | None, detected: object, default: int, *, min_value: int = 1) -> int:
    if explicit is not None:
        return explicit
    if isinstance(detected, (int, float)) and not isinstance(detected, bool):
        val = int(round(detected))
        if val >= min_value:
            return val
    return default


def _pick_float(explicit: float | None, detected: object, default: float) -> float:
    if explicit is not None:
        return explicit
    if isinstance(detected, (int, float)) and not isinstance(detected, bool) and float(detected) > 0:
        return float(detected)
    return default


def pack_job(
    source: Path,
    output_zip: Path,
    *,
    name: str | None = None,
    target: str = "kaggle",
    kind: str | None = None,
    engine: str | None = None,
    device: str = "AUTO",
    samples: int | None = None,
    width: int | None = None,
    height: int | None = None,
    scale_percent: int | None = None,
    fps: float | None = None,
    frame_start: int | None = None,
    frame_end: int | None = None,
    frame_step: int | None = None,
    chunk_count: int = 2,
    audio_path: Path | None = None,
    target_lufs: float = -14.0,
    crf: int = 16,
    auto_pack: bool = False,
    blender_bin: str | None = None,
    estimated_vram_gb: float | None = None,
    notes: str | None = None,
    entry_symbol: str | None = None,
) -> PackResult:
    """Validate a scene and produce a deterministic CloudRenderKit job `.zip` bundle."""
    source = source.resolve()
    if not source.exists():
        raise FileNotFoundError(f"Source path not found: {source}")
    output_zip = output_zip.resolve()
    resolved_kind = kind or detect_input_kind(source)
    warnings: list[str] = []
    bpy_scene: dict[str, Any] = {}
    scene_auto_detected = False
    if resolved_kind == "blender" and source.is_dir():
        blend_files = sorted(source.glob("*.blend"))
        if not blend_files:
            raise FileNotFoundError(f"No .blend file found in directory: {source}")
        if len(blend_files) > 1:
            warnings.append(
                f"Multiple .blend files found in '{source}'; selected '{blend_files[0].name}'."
            )
        source = blend_files[0]

    staged_files: list[tuple[str, Path]] = []
    temp_dir: tempfile.TemporaryDirectory[str] | None = None

    try:
        if resolved_kind == "blender":
            quick = inspect_blend_file(source)
            if not quick.valid_header:
                raise ValueError(f"'{source.name}' does not have a valid BLENDER header.")
            warnings.extend(quick.warnings)

            blend_to_pack = source
            metadata: dict[str, Any] = {
                "size_bytes": quick.size_bytes,
                "compression": quick.compression,
                "blender_version": quick.blender_version,
                "external_refs_heuristic": quick.external_refs,
            }
            errors: list[str] = []

            if auto_pack:
                temp_dir = tempfile.TemporaryDirectory(prefix="cloudrenderkit_pack_")
                packed_out = Path(temp_dir.name) / source.name
                bpy_res = run_blender_pack_check(
                    source,
                    auto_pack=True,
                    output_blend_path=packed_out,
                    blender_bin=blender_bin,
                )
                if bpy_res is None:
                    metadata["packed_verified"] = False
                    warnings.append(
                        "--pack requested, but Blender was not found on PATH; bundled original .blend unchanged."
                    )
                elif not bpy_res.get("ok"):
                    metadata["bpy_report"] = bpy_res
                    metadata["packed_verified"] = False
                    warnings.append(f"Auto-pack failed ({bpy_res.get('error')}); bundled original .blend.")
                else:
                    metadata["bpy_report"] = bpy_res
                    if packed_out.is_file():
                        blend_to_pack = packed_out
                    missing = bpy_res.get("missing_files", [])
                    metadata["packed_verified"] = not missing
                    if missing:
                        warnings.append(
                            f"Blender reports {len(missing)} missing external file(s): {', '.join(missing[:5])}"
                        )
            else:
                bpy_report = run_blender_pack_check(source, auto_pack=False, blender_bin=blender_bin)
                _apply_bpy_report(bpy_report, metadata, warnings, errors)
                if errors:
                    raise ValueError("; ".join(errors))

            packed_verified = bool(metadata.get("packed_verified", False))
            entry = f"scene/{source.name}"
            staged_files.append((entry, blend_to_pack))

            bpy_scene = (metadata.get("bpy_report") or {}).get("scene") or {}
            resolved_engine = engine or bpy_scene.get("engine") or "CYCLES"
            if resolved_engine not in ("CYCLES", "EEVEE_NEXT"):
                resolved_engine = "EEVEE_NEXT" if "EEVEE" in str(resolved_engine).upper() else "CYCLES"
            resolved_device = device
            resolved_samples = _pick_int(samples, bpy_scene.get("samples"), 64, min_value=1)
            omitted_scene_fields = [
                label
                for label, val in (
                    ("--frame-start", frame_start),
                    ("--frame-end", frame_end),
                )
                if val is None
            ]
            if bpy_scene:
                scene_auto_detected = True
            elif omitted_scene_fields:
                warnings.append(
                    f"Blender not available locally to auto-read {', '.join(omitted_scene_fields)} "
                    "from the .blend file; defaulted to frames 1-120 @ 30 fps (1920x1080, 64 samples). "
                    "Pass --frame-start/--frame-end explicitly or run `cloudrenderkit validate` inside Colab/Kaggle."
                )
            requirements: dict[str, Any] = {
                "blender_version": metadata.get("blender_version") or "4.3.0",
                "node_version": None,
                "hyperframes": False,
                "estimated_vram_gb": estimated_vram_gb,
            }
            scene_name = name or source.stem
            color_mgmt = {"view_transform": "AgX", "look": "None"}

        elif resolved_kind == "threejs":
            report = validate_threejs_source(source)
            if not report.ok:
                raise ValueError("; ".join(report.errors))
            warnings.extend(report.warnings)

            for file_path in _iter_comp_files(source, exclude={output_zip}):
                rel = file_path.relative_to(source).as_posix()
                staged_files.append((f"scene/comp/{rel}", file_path))

            entry = "scene/comp/index.html" if (source / "index.html").is_file() else "scene/comp/package.json"
            is_hf = bool(report.metadata.get("hyperframes"))
            resolved_engine = engine or ("HYPERFRAMES" if is_hf else "THREEJS")
            resolved_device = "EGL" if device == "AUTO" else device
            resolved_samples = None
            packed_verified = True
            requirements = {
                "blender_version": None,
                "node_version": "22",
                "hyperframes": is_hf,
                "estimated_vram_gb": estimated_vram_gb,
            }
            scene_name = name or source.name
            color_mgmt = None
        elif resolved_kind == "remotion":
            report = validate_remotion_source(source)
            if not report.ok:
                raise ValueError("; ".join(report.errors))
            warnings.extend(report.warnings)
            for file_path in _iter_comp_files(source, exclude={output_zip}):
                rel = file_path.relative_to(source).as_posix()
                staged_files.append((f"scene/project/{rel}", file_path))
            entry = f"scene/project/{report.metadata.get('entry', 'package.json')}"
            resolved_engine = engine or "REMOTION"
            resolved_device = "EGL" if device == "AUTO" else device
            resolved_samples = None
            packed_verified = True
            requirements = {
                "blender_version": None,
                "node_version": "22",
                "hyperframes": False,
                "estimated_vram_gb": estimated_vram_gb,
            }
            scene_name = name or source.name
            color_mgmt = None
        elif resolved_kind == "manim":
            report = validate_manim_source(source)
            if not report.ok:
                raise ValueError("; ".join(report.errors))
            warnings.extend(report.warnings)
            if source.is_file():
                entry = f"scene/{source.name}"
                staged_files.append((entry, source))
                scene_name = name or source.stem
            else:
                for file_path in _iter_comp_files(source, exclude={output_zip}):
                    rel = file_path.relative_to(source).as_posix()
                    staged_files.append((f"scene/{rel}", file_path))
                entry = f"scene/{report.metadata['scene_file']}"
                scene_name = name or source.name
            if not entry_symbol and report.metadata.get("scene_classes"):
                entry_symbol = report.metadata["scene_classes"][0]
            resolved_engine = engine or "MANIM"
            resolved_device = "CPU" if device == "AUTO" else device
            resolved_samples = None
            packed_verified = True
            requirements = {
                "blender_version": None,
                "node_version": None,
                "hyperframes": False,
                "estimated_vram_gb": estimated_vram_gb,
            }
            color_mgmt = None
        elif resolved_kind == "motion_canvas":
            report = validate_motion_canvas_source(source)
            if not report.ok:
                raise ValueError("; ".join(report.errors))
            warnings.extend(report.warnings)
            for file_path in _iter_comp_files(source, exclude={output_zip}):
                rel = file_path.relative_to(source).as_posix()
                staged_files.append((f"scene/project/{rel}", file_path))
            entry = f"scene/project/{report.metadata.get('entry', 'package.json')}"
            resolved_engine = engine or "MOTION_CANVAS"
            resolved_device = "EGL" if device == "AUTO" else device
            resolved_samples = None
            packed_verified = True
            requirements = {
                "blender_version": None,
                "node_version": "22",
                "hyperframes": False,
                "estimated_vram_gb": estimated_vram_gb,
            }
            scene_name = name or source.name
            color_mgmt = None
        else:
            raise ValueError(f"Unsupported job kind: {resolved_kind}")

        audio_spec: AudioSpec | None = None
        if audio_path is not None:
            audio_resolved = audio_path.resolve()
            if not audio_resolved.is_file():
                raise FileNotFoundError(f"Audio file not found: {audio_resolved}")
            audio_rel = f"audio/{audio_resolved.name}"
            staged_files.append((audio_rel, audio_resolved))
            audio_spec = AudioSpec(path=audio_rel, target_lufs=target_lufs)

        assets: list[AssetRecord] = []
        total_bytes = 0
        for arcname, disk_path in staged_files:
            size = disk_path.stat().st_size
            total_bytes += size
            assets.append(
                AssetRecord(path=arcname, size_bytes=size, sha256=sha256_file(disk_path))
            )

        resolved_width = _pick_int(width, bpy_scene.get("width"), 1920, min_value=1)
        resolved_height = _pick_int(height, bpy_scene.get("height"), 1080, min_value=1)
        resolved_scale = _pick_int(scale_percent, bpy_scene.get("scale_percent"), 100, min_value=1)
        resolved_fps = _pick_float(fps, bpy_scene.get("fps"), 30.0)
        resolved_frame_start = _pick_int(frame_start, bpy_scene.get("frame_start"), 1, min_value=0)
        resolved_frame_end = _pick_int(
            frame_end,
            bpy_scene.get("frame_end"),
            max(120, resolved_frame_start),
            min_value=0,
        )
        resolved_frame_step = _pick_int(frame_step, bpy_scene.get("frame_step"), 1, min_value=1)

        chunk_plan = plan_chunks(
            frame_start=resolved_frame_start,
            frame_end=resolved_frame_end,
            chunk_count=chunk_count,
            frame_step=resolved_frame_step,
        )
        job_id = make_job_id(scene_name, seed=assets[0].sha256 if assets else scene_name)
        manifest = JobManifest(
            schema_version=SCHEMA_VERSION,
            job_id=job_id,
            name=scene_name,
            created_at=utc_now_iso(),
            kind=resolved_kind,
            target=target,
            scene=SceneSpec(
                entry=entry,
                engine=resolved_engine,
                device=resolved_device,
                samples=resolved_samples,
                resolution=Resolution(
                    width=resolved_width,
                    height=resolved_height,
                    scale_percent=resolved_scale,
                ),
                fps=resolved_fps,
                frame_start=resolved_frame_start,
                frame_end=resolved_frame_end,
                frame_step=resolved_frame_step,
                output_pattern=choose_output_pattern(resolved_frame_end),
                color_management=color_mgmt,
                packed_verified=packed_verified,
                warnings=warnings,
            ),
            audio=audio_spec,
            chunking=chunk_plan,
            output=OutputSpec(crf=crf),
            assets=assets,
            requirements=requirements,
            metadata={
                "packer_version": __version__,
                "source_os": platform.system(),
                "notes": notes or "",
                **({"entry_symbol": entry_symbol} if entry_symbol else {}),
                **({"scene_auto_detected": True} if scene_auto_detected else {}),
            },
        )
        validate_manifest_dict(manifest.to_dict())

        output_zip.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(
            prefix=f".{output_zip.name}.",
            suffix=".tmp",
            dir=output_zip.parent,
        )
        os.close(tmp_fd)
        tmp_zip = Path(tmp_name)
        try:
            with zipfile.ZipFile(
                tmp_zip,
                mode="w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=6,
            ) as zf:
                _write_deterministic_zip_entry(zf, "job.json", manifest.to_json().encode("utf-8"))
                for arcname, disk_path in staged_files:
                    _write_deterministic_zip_file(zf, arcname, disk_path)
            os.replace(tmp_zip, output_zip)
        except Exception:
            tmp_zip.unlink(missing_ok=True)
            raise

        return PackResult(
            bundle_path=output_zip,
            manifest=manifest,
            warnings=warnings,
            total_uncompressed_bytes=total_bytes,
            bundle_size_bytes=output_zip.stat().st_size,
        )
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


def _validate_zip_member(member: zipfile.ZipInfo, dest_dir: Path) -> None:
    name = member.filename
    if not name or "\x00" in name or "\\" in name:
        raise ValueError(f"Blocked unsafe zip entry path: {name!r}")

    posix = PurePosixPath(name)
    win = PureWindowsPath(name)
    if posix.is_absolute() or win.is_absolute() or win.drive or win.root or ".." in posix.parts:
        raise ValueError(f"Blocked unsafe zip entry path: {name}")

    mode = member.external_attr >> 16
    file_type = stat.S_IFMT(mode)
    if file_type != 0 and file_type not in (stat.S_IFREG, stat.S_IFDIR):
        raise ValueError(f"Blocked unsafe zip entry type (symlink/special file): {name}")

    member_path = (dest_dir / name).resolve()
    if member_path != dest_dir and not member_path.is_relative_to(dest_dir):
        raise ValueError(f"Blocked unsafe zip entry path: {name}")


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> Path:
    """Extract a job zip safely (blocks ZipSlip, backslashes, absolute paths, and symlinks)."""
    dest_dir = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        for member in members:
            _validate_zip_member(member, dest_dir)
        for member in members:
            zf.extract(member, dest_dir)
    return dest_dir


def _find_manifest_in_dir(root: Path) -> Path | None:
    direct = root / "job.json"
    if direct.is_file():
        return direct
    nested = [
        p for p in root.rglob("job.json")
        if p.is_file() and "__MACOSX" not in p.parts
    ]
    if not nested:
        return None
    nested.sort(key=lambda p: (len(p.relative_to(root).parts), p.relative_to(root).as_posix()))
    return nested[0]


def resolve_job_bundle(input_path: Path, work_dir: Path | None = None) -> tuple[Path, JobManifest]:
    """Load a CloudRenderKit job from either a `.zip` file or an already-unzipped folder.

    This handles Kaggle's auto-unzipped `/kaggle/input/<dataset>/` quirk natively.
    """
    input_path = input_path.resolve()
    if input_path.is_dir():
        manifest_path = _find_manifest_in_dir(input_path)
        if manifest_path is None:
            raise FileNotFoundError(f"No job.json found inside directory: {input_path}")
        return manifest_path.parent.resolve(), load_manifest(manifest_path)

    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        created_temp = work_dir is None
        target_dir = (work_dir or Path(tempfile.mkdtemp(prefix="cloudrenderkit_job_"))).resolve()
        try:
            safe_extract_zip(input_path, target_dir)
            manifest_path = _find_manifest_in_dir(target_dir)
            if manifest_path is None:
                raise FileNotFoundError(f"No job.json found inside zip bundle: {input_path}")
            return manifest_path.parent.resolve(), load_manifest(manifest_path)
        except Exception:
            if created_temp:
                shutil.rmtree(target_dir, ignore_errors=True)
            raise

    raise FileNotFoundError(f"Job bundle not found or unsupported: {input_path}")
