"""Runtime helpers shared by Kaggle and Google Colab notebooks."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

from cloudrenderkit.packer import resolve_job_bundle
from cloudrenderkit.schema import JobManifest


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    memory_mb: int


def _probe_nvidia_smi() -> tuple[list[GpuInfo], str | None]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return [], "nvidia-smi not found on PATH"
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return [], f"nvidia-smi failed to execute: {exc}"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip() or f"exit code {proc.returncode}"
        return [], f"nvidia-smi failed (rc={proc.returncode}): {detail}"
    gpus: list[GpuInfo] = []
    for line in (proc.stdout or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                gpus.append(GpuInfo(index=int(parts[0]), name=parts[1], memory_mb=int(float(parts[2]))))
            except ValueError:
                continue
    return gpus, None


def detect_gpus() -> list[GpuInfo]:
    """Detect NVIDIA GPUs via nvidia-smi (handles Kaggle T4x2, P100, Colab T4, CPU)."""
    gpus, _ = _probe_nvidia_smi()
    return gpus


def assert_gpu_available(require_gpu: bool = True) -> list[GpuInfo]:
    """GPU sanity gate: abort early instead of silently burning hours on CPU."""
    gpus = detect_gpus()
    if gpus:
        for g in gpus:
            print(f"[cloudrenderkit] GPU {g.index}: {g.name} ({g.memory_mb} MiB)")
        return gpus
    _, err = _probe_nvidia_smi()
    detail = f" ({err})" if err else ""
    msg = (
        f"GPU sanity check FAILED: nvidia-smi did not report any usable NVIDIA GPU{detail}. "
        "Enable GPU acceleration in your Kaggle/Colab notebook settings (T4/P100) "
        "before rendering, or pass require_gpu=False / --allow-cpu to override."
    )
    if require_gpu:
        raise RuntimeError(msg)
    print(f"[cloudrenderkit] WARNING: {msg}")
    return []


def _force_writable(path: Path) -> None:
    try:
        mode = path.stat().st_mode
        extra = stat.S_IWUSR | (stat.S_IXUSR if path.is_dir() else 0)
        os.chmod(path, mode | extra)
    except OSError:
        pass


def _rmtree_writable(dest_dir: Path) -> None:
    def _handle_readonly(func: object, path_str: str, _exc: object) -> None:
        _force_writable(Path(path_str))
        if callable(func):
            func(path_str)

    if sys.version_info >= (3, 12):
        shutil.rmtree(dest_dir, onexc=_handle_readonly)
    else:
        shutil.rmtree(dest_dir, onerror=_handle_readonly)


def copy_input_to_writable(src_dir: Path, dest_dir: Path) -> Path:
    """Copy an auto-unzipped read-only /kaggle/input/ directory into writable working storage."""
    src_dir = src_dir.resolve()
    dest_dir = dest_dir.resolve()
    if src_dir == dest_dir:
        return dest_dir
    if dest_dir.exists():
        _rmtree_writable(dest_dir)
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_dir, dest_dir)
    _force_writable(dest_dir)
    for root, dirs, files in os.walk(dest_dir):
        root_path = Path(root)
        for dname in dirs:
            _force_writable(root_path / dname)
        for fname in files:
            _force_writable(root_path / fname)
    return dest_dir


def _zip_contains_manifest(zip_path: Path) -> bool:
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            return any(Path(name).name == "job.json" for name in zf.namelist())
    except (OSError, zipfile.BadZipFile):
        return False


def find_kaggle_job(
    input_root: Path = Path("/kaggle/input"),
    work_dir: Path = Path("/kaggle/working/cloudrenderkit_job"),
) -> tuple[Path, JobManifest]:
    """Locate a CloudRenderKit job in Kaggle input.

    Handles multiple attached datasets (e.g. ``cloudrenderkit-repo`` + ``my-job``),
    raw `.zip` archives, AND Kaggle's auto-unzipped folders (copies extracted input
    into writable ``work_dir`` so Blender/Node can write safely).
    """
    if not input_root.exists():
        raise FileNotFoundError(f"Kaggle input root not found: {input_root}")

    # 1. Prefer already-unzipped folders containing job.json (shallowest first)
    manifests = sorted(
        input_root.rglob("job.json"),
        key=lambda p: (len(p.relative_to(input_root).parts), str(p)),
    )
    if manifests:
        writable_dir = copy_input_to_writable(manifests[0].parent, work_dir)
        return resolve_job_bundle(writable_dir)

    # 2. Fall back to raw .zip uploads that actually contain job.json (skip repo/asset zips)
    zips = sorted(
        input_root.rglob("*.zip"),
        key=lambda p: (len(p.relative_to(input_root).parts), str(p)),
    )
    job_zips = [z for z in zips if _zip_contains_manifest(z)]
    if job_zips:
        return resolve_job_bundle(job_zips[0], work_dir=work_dir)

    # 3. Surface helpful diagnostic if raw un-manifested scene files were uploaded
    raw_scenes = (
        sorted(input_root.rglob("index.html"))
        + sorted(input_root.rglob("scene.py"))
        + sorted(input_root.rglob("*.blend"))
    )
    if raw_scenes:
        found = ", ".join(str(p.relative_to(input_root)) for p in raw_scenes[:8])
        raise FileNotFoundError(
            f"Found scene file(s) under {input_root} ({found}), but no job.json manifest or .zip bundle. "
            "Pack the scene first with `cloudrenderkit pack <source> --target kaggle`."
        )

    raise FileNotFoundError(
        f"No CloudRenderKit job.json, .zip bundle, or scene files found under {input_root}. "
        "Attach your packed job zip as a Kaggle Dataset."
    )


def ensure_drive_queue_dirs(drive_root: Path) -> dict[str, Path]:
    """Create standard Google Drive queue directories for Colab runs."""
    dirs = {
        "root": drive_root,
        "queue": drive_root / "queue",
        "work": drive_root / "work",
        "output": drive_root / "output",
        "cache": drive_root / "cache",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def pick_next_queued_job(queue_dir: Path) -> Path | None:
    """Return the oldest .zip or unzipped job folder waiting in a Drive queue."""
    if not queue_dir.is_dir():
        return None
    candidates: list[Path] = []
    for entry in queue_dir.iterdir():
        if entry.name.startswith("."):
            continue
        if entry.is_file() and entry.suffix.lower() == ".zip":
            candidates.append(entry)
        elif entry.is_dir() and (entry / "job.json").is_file():
            candidates.append(entry)
    if not candidates:
        return None
    candidates.sort(key=lambda p: (p.stat().st_mtime, p.name))
    return candidates[0]
