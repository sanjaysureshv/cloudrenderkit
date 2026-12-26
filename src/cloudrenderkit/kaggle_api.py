"""Official Kaggle CLI automation helpers (ToS-compliant: datasets + kernels push/status/output)."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SLUG_RE = re.compile(r"[^a-z0-9-]+")
MULTI_SPACE_RE = re.compile(r"\s+")
KAGGLE_REF_RE = re.compile(r"^[A-Za-z0-9_-]+/[A-Za-z0-9-]+$")
AUTH_ERROR_RE = re.compile(r"401|unauthorized|kaggle\.json|credentials|api token|authenticate", re.IGNORECASE)


@dataclass
class KaggleSubmitResult:
    dataset_id: str
    kernel_id: str
    commands: list[list[str]] = field(default_factory=list)
    dataset_metadata: dict[str, Any] = field(default_factory=dict)
    kernel_metadata: dict[str, Any] = field(default_factory=dict)
    dry_run: bool = False


def normalize_kaggle_slug(value: str, fallback: str = "cloudrenderkit-job") -> str:
    slug = SLUG_RE.sub("-", value.lower()).strip("-")[:50].strip("-")
    if len(slug) < 3:
        return fallback[:50].strip("-")
    return slug


def normalize_kaggle_title(value: str, fallback: str = "CloudRenderKit Job") -> str:
    title = MULTI_SPACE_RE.sub(" ", value).strip()[:50].strip()
    if len(title) < 6:
        title = MULTI_SPACE_RE.sub(" ", fallback).strip()[:50].strip()
    return title


def _validate_kaggle_ref(ref: str, label: str) -> str:
    cleaned = ref.strip()
    if not KAGGLE_REF_RE.match(cleaned):
        raise ValueError(f"Invalid {label} '{ref}'. Expected '<username>/<slug>' using letters, digits, '_' or '-'.")
    return cleaned


def _auth_hint(detail: str) -> str:
    if AUTH_ERROR_RE.search(detail):
        return (
            "\nHint: Place your API token at ~/.kaggle/kaggle.json "
            "(or set KAGGLE_USERNAME & KAGGLE_KEY / KAGGLE_API_TOKEN)."
        )
    return ""


def build_dataset_metadata(
    dataset_id: str,
    title: str,
    *,
    license_name: str = "CC0-1.0",
) -> dict[str, Any]:
    return {
        "title": normalize_kaggle_title(title, fallback="CloudRenderKit Job"),
        "id": dataset_id,
        "licenses": [{"name": license_name}],
    }


def build_kernel_metadata(
    kernel_id: str,
    title: str,
    dataset_sources: list[str],
    *,
    code_file: str = "kaggle_render.ipynb",
    enable_gpu: bool = True,
    enable_internet: bool = True,
    is_private: bool = True,
) -> dict[str, Any]:
    deduped_sources: list[str] = []
    for src in dataset_sources:
        cleaned = src.strip()
        if cleaned and cleaned not in deduped_sources:
            deduped_sources.append(cleaned)
    return {
        "id": kernel_id,
        "title": normalize_kaggle_title(title, fallback="CloudRenderKit Run"),
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": is_private,
        "enable_gpu": enable_gpu,
        "enable_tpu": False,
        "enable_internet": enable_internet,
        "dataset_sources": deduped_sources,
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def _kaggle_sibling_candidates() -> list[Path]:
    py_dir = Path(sys.executable).resolve().parent
    return [
        py_dir / "Scripts" / "kaggle.exe",
        py_dir / "Scripts" / "kaggle",
        py_dir / "bin" / "kaggle",
        py_dir / "kaggle.exe",
        py_dir / "kaggle",
    ]


def resolve_kaggle_cmd(kaggle_bin: str | None = None, *, require: bool = True) -> list[str]:
    """Resolve Kaggle CLI as a command prefix, handling Windows Scripts/ not on PATH."""
    if kaggle_bin:
        found = shutil.which(kaggle_bin)
        if found:
            return [found]
        if Path(kaggle_bin).is_file():
            return [kaggle_bin]
        if require:
            raise FileNotFoundError(
                f"Specified Kaggle CLI '{kaggle_bin}' not found. "
                "Install with: python -m pip install 'cloudrenderkit[kaggle]'"
            )
        return [kaggle_bin]

    on_path = shutil.which("kaggle")
    if on_path:
        return [on_path]

    for cand in _kaggle_sibling_candidates():
        if cand.is_file():
            return [str(cand)]

    if importlib.util.find_spec("kaggle") is not None:
        return [sys.executable, "-m", "kaggle"]

    if require:
        raise FileNotFoundError(
            "Kaggle CLI ('kaggle') not found on PATH or next to Python. Install with:\n"
            "  python -m pip install \"cloudrenderkit[kaggle]\"   (Windows Store stub? use: py -m pip ...)\n"
            "Then download kaggle.json from Kaggle -> Settings -> API -> Legacy API Credentials "
            "-> Create Legacy API Key, and place it at ~/.kaggle/kaggle.json "
            "(Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json)."
        )
    return ["kaggle"]


def _require_kaggle_bin(kaggle_bin: str | None = None) -> str:
    return resolve_kaggle_cmd(kaggle_bin, require=True)[0]


def default_notebook_path() -> Path:
    """Locate notebooks/kaggle_render.ipynb relative to the package or current repo."""
    pkg_file = Path(__file__).resolve()
    candidates = [
        Path.cwd() / "notebooks" / "kaggle_render.ipynb",
        pkg_file.parents[2] / "notebooks" / "kaggle_render.ipynb",
        pkg_file.parents[3] / "notebooks" / "kaggle_render.ipynb",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Could not locate notebooks/kaggle_render.ipynb. Pass --notebook <path> explicitly."
    )


def _zip_job_directory(job_dir: Path, dest_zip: Path) -> Path:
    with zipfile.ZipFile(dest_zip, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(job_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(job_dir).as_posix())
    return dest_zip


def submit_to_kaggle(
    job_zip: Path,
    *,
    kaggle_user: str,
    dataset_slug: str | None = None,
    kernel_slug: str | None = None,
    extra_datasets: list[str] | None = None,
    notebook_path: Path | None = None,
    is_private: bool = True,
    update_existing: bool = False,
    version_message: str = "CloudRenderKit job update",
    kaggle_bin: str | None = None,
    dry_run: bool = False,
) -> KaggleSubmitResult:
    """Upload a packed job.zip (or unzipped job dir) as a Kaggle Dataset and push kaggle_render.ipynb."""
    job_zip = job_zip.resolve()
    if not job_zip.exists():
        raise FileNotFoundError(f"Job bundle not found: {job_zip}")
    is_job_dir = job_zip.is_dir()
    if is_job_dir:
        if not (job_zip / "job.json").is_file():
            raise ValueError(
                f"Directory '{job_zip}' does not contain job.json. "
                f"Run: cloudrenderkit pack \"{job_zip}\" --target kaggle"
            )
    elif job_zip.suffix.lower() != ".zip":
        raise ValueError(
            f"Expected a packed .zip bundle or unzipped job directory with job.json, got '{job_zip.name}'. "
            f"Run: cloudrenderkit pack \"{job_zip}\" --target kaggle"
        )
    elif not zipfile.is_zipfile(job_zip):
        raise ValueError(f"Job bundle is not a valid .zip archive: {job_zip}")

    user = kaggle_user.strip()
    if not user or "/" in user or any(ch.isspace() for ch in user):
        raise ValueError("kaggle_user is required and must be a single Kaggle username without spaces or '/'.")

    nb_path = (notebook_path or default_notebook_path()).resolve()
    if not nb_path.is_file():
        raise FileNotFoundError(f"Notebook not found: {nb_path}")

    ds_slug = normalize_kaggle_slug(dataset_slug or f"crk-{job_zip.stem}", "cloudrenderkit-job")
    kr_slug = normalize_kaggle_slug(kernel_slug or f"crk-run-{job_zip.stem}", "cloudrenderkit-run")
    dataset_id = f"{user}/{ds_slug}"
    kernel_id = f"{user}/{kr_slug}"
    extras = [_validate_kaggle_ref(d, "extra dataset") for d in (extra_datasets or []) if d.strip()]
    dataset_sources = [dataset_id] + [d for d in extras if d != dataset_id]

    ds_meta = build_dataset_metadata(dataset_id, title=ds_slug)
    kr_meta = build_kernel_metadata(
        kernel_id,
        title=kr_slug,
        dataset_sources=dataset_sources,
        code_file=nb_path.name,
        enable_gpu=True,
        enable_internet=True,
        is_private=is_private,
    )

    kaggle_cmd = resolve_kaggle_cmd(kaggle_bin, require=not dry_run)

    with tempfile.TemporaryDirectory(prefix="cloudrenderkit_kaggle_") as tmp:
        tmp_path = Path(tmp)
        ds_dir = tmp_path / "dataset"
        kr_dir = tmp_path / "kernel"
        ds_dir.mkdir()
        kr_dir.mkdir()

        if is_job_dir:
            _zip_job_directory(job_zip, ds_dir / f"{job_zip.name}.zip")
        else:
            shutil.copy2(job_zip, ds_dir / job_zip.name)
        (ds_dir / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2) + "\n", encoding="utf-8")

        shutil.copy2(nb_path, kr_dir / nb_path.name)
        (kr_dir / "kernel-metadata.json").write_text(json.dumps(kr_meta, indent=2) + "\n", encoding="utf-8")

        # Keep --dir-mode skip because ds_dir contains a pre-built root .zip bundle (no subdirs).
        # Kaggle's backend auto-unzips root .zip archives; zip mode is only for local subdirectories.
        if update_existing:
            ds_cmd = [*kaggle_cmd, "datasets", "version", "-p", str(ds_dir), "-m", version_message, "--dir-mode", "skip"]
        else:
            ds_cmd = [*kaggle_cmd, "datasets", "create", "-p", str(ds_dir), "--dir-mode", "skip"]
            if not is_private:
                ds_cmd.append("--public")

        kr_cmd = [*kaggle_cmd, "kernels", "push", "-p", str(kr_dir)]
        commands = [ds_cmd, kr_cmd]

        if not dry_run:
            for cmd in commands:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
                if proc.returncode != 0:
                    detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip() or "<no output>"
                    raise RuntimeError(
                        f"Kaggle command failed (rc={proc.returncode}, {' '.join(cmd[:3])}): "
                        f"{detail}{_auth_hint(detail)}"
                    )

    return KaggleSubmitResult(
        dataset_id=dataset_id,
        kernel_id=kernel_id,
        commands=commands,
        dataset_metadata=ds_meta,
        kernel_metadata=kr_meta,
        dry_run=dry_run,
    )


def get_kaggle_kernel_status(kernel_id: str, *, kaggle_bin: str | None = None) -> str:
    """Query status of a Kaggle kernel run via the official CLI."""
    validated_id = _validate_kaggle_ref(kernel_id, "kernel_id")
    kaggle_cmd = resolve_kaggle_cmd(kaggle_bin, require=True)
    proc = subprocess.run(
        [*kaggle_cmd, "kernels", "status", validated_id],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip() or "<no output>"
        raise RuntimeError(
            f"kaggle kernels status failed (rc={proc.returncode}): {detail}{_auth_hint(detail)}"
        )
    return (proc.stdout or proc.stderr or "").strip()


def fetch_kaggle_output(
    kernel_id: str,
    output_dir: Path,
    *,
    kaggle_bin: str | None = None,
) -> Path:
    """Download finished MP4 + ffprobe JSON output from a completed Kaggle kernel run."""
    validated_id = _validate_kaggle_ref(kernel_id, "kernel_id")
    kaggle_cmd = resolve_kaggle_cmd(kaggle_bin, require=True)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [*kaggle_cmd, "kernels", "output", validated_id, "-p", str(output_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip() or "<no output>"
        raise RuntimeError(
            f"kaggle kernels output failed (rc={proc.returncode}): {detail}{_auth_hint(detail)}"
        )
    return output_dir
