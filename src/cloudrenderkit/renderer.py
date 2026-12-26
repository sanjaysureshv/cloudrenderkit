"""Local and cloud-reusable render runner for Blender and Three.js/HyperFrames."""

from __future__ import annotations

import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from cloudrenderkit.packer import resolve_job_bundle
from cloudrenderkit.resume import FrameRange, scan_resume_status, write_state_file
from cloudrenderkit.schema import FrameChunk, JobManifest, plan_chunks

SOFTWARE_WEBGL_LOG_RE = re.compile(r"swiftshader|llvmpipe|software webgl|0%\s*gpu", re.IGNORECASE)
NVENC_ERROR_RE = re.compile(
    r"nvenc|h264_nvenc|hevc_nvenc|cannot load libnvidia-encode|openencodesessionex failed|no capable devices found",
    re.IGNORECASE,
)
WEBGL_ENGINES_KINDS = ("threejs", "remotion", "motion_canvas")
NON_PATTERN_RESUME_KINDS = ("remotion", "manim", "motion_canvas")
SINGLE_PASS_WHOLE_SCENE_KINDS = ("manim", "motion_canvas")


@dataclass
class RenderPlan:
    bundle_dir: Path
    manifest: JobManifest
    frames_dir: Path
    selected_chunks: list[FrameChunk]
    commands: list[tuple[FrameChunk, list[str], dict[str, str]]] = field(default_factory=list)


@dataclass
class RenderResult:
    bundle_dir: Path
    frames_dir: Path
    job_id: str
    completed_frames: int
    total_frames: int
    skipped_frames: int
    commands_run: list[list[str]]
    dry_run: bool
    warnings: list[str] = field(default_factory=list)


def _blender_script_path() -> Path:
    return Path(__file__).resolve().parent / "blender_scripts" / "render_chunk.py"


def _threejs_script_path() -> Path:
    return Path(__file__).resolve().parent / "threejs_scripts" / "render_comp.mjs"


def is_nvenc_error(output_text: str) -> bool:
    """Detect hardware NVENC failure inside Linux containers so HyperFrames can fall back."""
    return bool(NVENC_ERROR_RE.search(output_text))


def detect_software_webgl_in_logs(output_text: str) -> bool:
    """Detect silent SwiftShader / llvmpipe / 0% GPU software rendering in logs."""
    return bool(SOFTWARE_WEBGL_LOG_RE.search(output_text))


def _resolve_exe(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    if os.name == "nt":
        for ext in (".cmd", ".exe", ".bat"):
            cand = shutil.which(f"{name}{ext}")
            if cand:
                return cand
        if name in ("npx", "hyperframes"):
            return f"{name}.cmd"
    return name


def _find_project_root(entry: Path) -> Path:
    start = entry.parent if entry.is_file() or entry.suffix else entry
    for cand in (start, *start.parents):
        if (cand / "package.json").is_file():
            return cand
    return start.parent if start.name == "src" else start


def build_gpu_env(base_env: dict[str, str] | None = None, gpu_id: int | None = None) -> dict[str, str]:
    """Build subprocess environment with explicit NVIDIA Vulkan/GLX offload variables."""
    env = dict(os.environ if base_env is None else base_env)
    env["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"
    env["__NV_PRIME_RENDER_OFFLOAD"] = "1"
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["CLOUDRENDERKIT_GPU_INDEX"] = str(gpu_id)
    return env


def build_blender_command(
    manifest: JobManifest,
    bundle_dir: Path,
    frames_dir: Path,
    frame_range: FrameRange,
    *,
    blender_bin: str = "blender",
    device_override: str | None = None,
    samples_override: int | None = None,
    allow_cpu: bool = False,
    force_eevee: bool = False,
) -> list[str]:
    blend_file = bundle_dir / manifest.scene.entry
    device = device_override or manifest.scene.device
    samples = samples_override if samples_override is not None else manifest.scene.samples
    cmd = [
        blender_bin,
        "-b",
        str(blend_file),
        "--python-exit-code",
        "1",
        "-P",
        str(_blender_script_path()),
        "--",
        "--output-dir",
        str(frames_dir),
        "--pattern",
        manifest.scene.output_pattern,
        "--engine",
        manifest.scene.engine,
        "--device",
        device,
        "--width",
        str(manifest.scene.resolution.width),
        "--height",
        str(manifest.scene.resolution.height),
        "--scale",
        str(manifest.scene.resolution.scale_percent),
        "--fps",
        str(manifest.scene.fps),
        "--frame-start",
        str(frame_range.start),
        "--frame-end",
        str(frame_range.end),
        "--frame-step",
        str(manifest.scene.frame_step),
    ]
    if samples is not None:
        cmd.extend(["--samples", str(samples)])
    if allow_cpu:
        cmd.append("--allow-cpu")
    if force_eevee:
        cmd.append("--force-eevee")
    return cmd


def build_threejs_command(
    manifest: JobManifest,
    bundle_dir: Path,
    frames_dir: Path,
    frame_range: FrameRange,
    *,
    node_bin: str = "node",
    gl_angle: str = "vulkan",
    allow_swiftshader: bool = False,
) -> list[str]:
    comp_entry = bundle_dir / manifest.scene.entry
    comp_dir = comp_entry.parent if comp_entry.is_file() else comp_entry
    cmd = [
        node_bin,
        str(_threejs_script_path()),
        "--comp-dir",
        str(comp_dir),
        "--output-dir",
        str(frames_dir),
        "--pattern",
        manifest.scene.output_pattern,
        "--width",
        str(manifest.scene.resolution.width),
        "--height",
        str(manifest.scene.resolution.height),
        "--fps",
        str(manifest.scene.fps),
        "--frame-start",
        str(frame_range.start),
        "--frame-end",
        str(frame_range.end),
        "--frame-step",
        str(manifest.scene.frame_step),
        "--origin-frame",
        str(manifest.scene.frame_start),
        "--engine",
        manifest.scene.engine,
        "--gl-angle",
        gl_angle,
    ]
    if allow_swiftshader:
        cmd.append("--allow-swiftshader")
    return cmd


def build_remotion_command(
    manifest: JobManifest,
    bundle_dir: Path,
    frames_dir: Path,
    frame_range: FrameRange,
    *,
    npx_bin: str = "npx",
    gl_angle: str = "angle",
    frame_offset: int | None = None,
) -> list[str]:
    """Build headless Remotion frame-sequence render command (0-based frames, GPU GL).

    Remotion frames are 0-indexed (0..durationInFrames-1). When a job uses
    CloudRenderKit's default 1-based start (``manifest.scene.frame_start == 1``),
    we shift by -1 automatically unless ``frame_offset`` is explicitly provided.
    """
    entry = bundle_dir / manifest.scene.entry
    comp_id = str(manifest.metadata.get("entry_symbol") or manifest.name)
    out_seq = frames_dir / "remotion_frames"
    offset = (1 if manifest.scene.frame_start == 1 else 0) if frame_offset is None else frame_offset
    r_start = max(0, frame_range.start - offset)
    r_end = max(r_start, frame_range.end - offset)
    cmd = [
        npx_bin,
        "remotion",
        "render",
        str(entry),
        comp_id,
        str(out_seq),
        "--sequence",
        "--image-format=png",
        f"--frames={r_start}-{r_end}",
        f"--gl={gl_angle}",
        f"--width={manifest.scene.resolution.width}",
        f"--height={manifest.scene.resolution.height}",
    ]
    if manifest.scene.frame_step > 1:
        cmd.append(f"--every-nth-frame={manifest.scene.frame_step}")
    return cmd


def build_manim_command(
    manifest: JobManifest,
    bundle_dir: Path,
    frames_dir: Path,
    *,
    manim_bin: str = "manim",
) -> list[str]:
    """Build headless Manim render command targeting high-quality MP4 output."""
    scene_file = bundle_dir / manifest.scene.entry
    scene_class = str(manifest.metadata.get("entry_symbol") or "").strip()
    cmd = [
        manim_bin,
        "render",
        "-qh",
        "--fps",
        str(max(1, int(round(manifest.scene.fps)))),
        "--resolution",
        f"{manifest.scene.resolution.width},{manifest.scene.resolution.height}",
        "--media_dir",
        str(frames_dir),
        str(scene_file),
    ]
    if scene_class:
        cmd.append(scene_class)
    return cmd


def build_motion_canvas_command(
    manifest: JobManifest,
    bundle_dir: Path,
    frames_dir: Path,
    *,
    npx_bin: str = "npx",
) -> list[str]:
    """Build Motion Canvas headless Vite bundle command for project verification/export."""
    entry = bundle_dir / manifest.scene.entry
    project_root = _find_project_root(entry)
    return [
        npx_bin,
        "vite",
        "build",
        str(project_root),
        "--outDir",
        str(frames_dir / "motion_canvas_dist"),
    ]


def build_hyperframes_command(
    comp_dir: Path,
    output_path: Path,
    *,
    hyperframes_bin: str = "hyperframes",
    workers: int = 4,
    enable_gpu_encode: bool = True,
    resolution_preset: str | None = None,
) -> list[str]:
    """Build real `hyperframes render` CLI command (never relies on CHROMIUM_FLAGS env var)."""
    cmd = [
        hyperframes_bin,
        "render",
        str(comp_dir),
        "--browser-gpu",
    ]
    if enable_gpu_encode:
        cmd.append("--gpu")
    cmd.extend(["--workers", str(max(1, workers))])
    if resolution_preset:
        cmd.extend(["--resolution", resolution_preset])
    cmd.extend(["--output", str(output_path)])
    return cmd


def run_hyperframes_with_nvenc_fallback(
    comp_dir: Path,
    output_path: Path,
    *,
    hyperframes_bin: str | None = None,
    workers: int = 4,
    resolution_preset: str | None = None,
    gpu_id: int | None = None,
    allow_swiftshader: bool = False,
    dry_run: bool = False,
) -> tuple[list[list[str]], list[str]]:
    """Run HyperFrames with --browser-gpu --gpu, retrying with --browser-gpu alone if NVENC fails."""
    exe = hyperframes_bin or _resolve_exe("hyperframes")
    env = build_gpu_env(gpu_id=gpu_id)
    primary_cmd = build_hyperframes_command(
        comp_dir,
        output_path,
        hyperframes_bin=exe,
        workers=workers,
        enable_gpu_encode=True,
        resolution_preset=resolution_preset,
    )
    fallback_cmd = build_hyperframes_command(
        comp_dir,
        output_path,
        hyperframes_bin=exe,
        workers=workers,
        enable_gpu_encode=False,
        resolution_preset=resolution_preset,
    )
    warnings: list[str] = []
    if dry_run:
        return [primary_cmd], warnings

    output_path.parent.mkdir(parents=True, exist_ok=True)
    commands_used = [primary_cmd]
    try:
        proc = subprocess.run(
            primary_cmd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"HyperFrames CLI '{exe}' not found on PATH. Install with `npm install -g hyperframes`."
        ) from exc
    combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"

    if proc.returncode != 0 and is_nvenc_error(combined):
        warnings.append(
            "NVENC hardware encoding unavailable in container; retrying with "
            "`--browser-gpu` alone (GPU WebGL capture + CPU x264 encode)."
        )
        commands_used.append(fallback_cmd)
        proc = subprocess.run(
            fallback_cmd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"

    if proc.returncode != 0:
        raise RuntimeError(f"HyperFrames render failed (rc={proc.returncode}): {combined.strip()[-1000:]}")

    if detect_software_webgl_in_logs(combined) and not allow_swiftshader:
        raise RuntimeError(
            "GPU sanity gate FAILED: HyperFrames logs indicate SwiftShader/llvmpipe/0% GPU fallback. "
            "Install Vulkan/EGL libs and export __GLX_VENDOR_LIBRARY_NAME=nvidia __NV_PRIME_RENDER_OFFLOAD=1."
        )

    return commands_used, warnings


def select_chunks(
    manifest: JobManifest,
    *,
    chunk_index: int | None = None,
    chunk_count: int | None = None,
) -> list[FrameChunk]:
    plan = (
        plan_chunks(
            manifest.scene.frame_start,
            manifest.scene.frame_end,
            chunk_count,
            manifest.scene.frame_step,
        )
        if chunk_count is not None
        else manifest.chunking
    )
    if chunk_index is None:
        return plan.chunks
    if not (0 <= chunk_index < len(plan.chunks)):
        raise ValueError(f"chunk_index {chunk_index} out of range (0..{len(plan.chunks) - 1})")
    return [plan.chunks[chunk_index]]


def render_job(
    job_path: Path,
    *,
    frames_dir: Path,
    work_dir: Path | None = None,
    chunk_index: int | None = None,
    chunk_count: int | None = None,
    gpus: list[int] | None = None,
    resume: bool = True,
    device_override: str | None = None,
    samples_override: int | None = None,
    blender_bin: str | None = None,
    node_bin: str | None = None,
    gl_angle: str = "vulkan",
    allow_cpu: bool = False,
    allow_swiftshader: bool = False,
    force_eevee: bool = False,
    dry_run: bool = False,
) -> RenderResult:
    """Execute one or more chunks of a CloudRenderKit job with auto-resume and multi-GPU support.

    Note: when ``job_path`` is a ``.zip`` and ``work_dir`` is ``None``, the extracted bundle
    directory is retained and returned in ``RenderResult.bundle_dir`` so callers can access
    bundled audio/assets afterwards.
    """
    bundle_dir, manifest = resolve_job_bundle(job_path, work_dir=work_dir)
    frames_dir = frames_dir.resolve()
    if not dry_run:
        frames_dir.mkdir(parents=True, exist_ok=True)
    state_path = frames_dir / "state.json"

    chosen_chunks = select_chunks(manifest, chunk_index=chunk_index, chunk_count=chunk_count)
    b_exe = blender_bin or _resolve_exe("blender")
    n_exe = node_bin or _resolve_exe("node")
    npx_exe = _resolve_exe("npx")
    manim_exe = _resolve_exe("manim")
    entry_path = bundle_dir / manifest.scene.entry
    remotion_gl = (
        "angle-egl"
        if (gl_angle == "egl" and sys.platform.startswith("linux"))
        else ("egl" if gl_angle == "egl" else "angle")
    )

    tasks: list[tuple[FrameChunk, list[str], dict[str, str], int, Path | None]] = []
    skipped_total = 0
    total_target_frames = 0
    warnings: list[str] = []

    if manifest.kind in NON_PATTERN_RESUME_KINDS and resume:
        warnings.append(
            f"Engine '{manifest.kind}' does not write '{manifest.scene.output_pattern}' directly; "
            "PNG-pattern resume scanning will report 0 skipped frames."
        )

    if manifest.kind in SINGLE_PASS_WHOLE_SCENE_KINDS:
        if len(chosen_chunks) > 1:
            warnings.append(
                f"Engine '{manifest.kind}' renders as a single whole-scene job; "
                f"running once instead of {len(chosen_chunks)} duplicate chunks."
            )
        whole_chunk = chosen_chunks[0]
        total_target_frames = len(
            range(chosen_chunks[0].frame_start, chosen_chunks[-1].frame_end + 1, manifest.scene.frame_step)
        )
        gpu_id = gpus[0] if gpus else None
        env = build_gpu_env(gpu_id=gpu_id)
        if manifest.kind == "manim":
            cmd = build_manim_command(manifest, bundle_dir, frames_dir, manim_bin=manim_exe)
            cwd: Path | None = entry_path.parent
        else:
            cmd = build_motion_canvas_command(manifest, bundle_dir, frames_dir, npx_bin=npx_exe)
            cwd = _find_project_root(entry_path)
        tasks.append((whole_chunk, cmd, env, gpu_id if gpu_id is not None else -1, cwd))
    else:
        for idx, chunk in enumerate(chosen_chunks):
            status = scan_resume_status(
                frames_dir,
                chunk.frame_start,
                chunk.frame_end,
                pattern=manifest.scene.output_pattern,
                frame_step=manifest.scene.frame_step,
                remove_corrupted=resume and not dry_run,
            )
            total_target_frames += status.total_frames
            if resume:
                skipped_total += len(status.completed_frames)
                ranges = status.missing_ranges
            else:
                ranges = [
                    FrameRange(
                        start=chunk.frame_start,
                        end=chunk.frame_end,
                        step=manifest.scene.frame_step,
                    )
                ]

            if not ranges:
                continue

            gpu_id = gpus[idx % len(gpus)] if gpus else None
            env = build_gpu_env(gpu_id=gpu_id)

            for fr in ranges:
                cwd = None
                if manifest.kind == "blender":
                    cmd = build_blender_command(
                        manifest,
                        bundle_dir,
                        frames_dir,
                        fr,
                        blender_bin=b_exe,
                        device_override=device_override,
                        samples_override=samples_override,
                        allow_cpu=allow_cpu,
                        force_eevee=force_eevee,
                    )
                elif manifest.kind == "remotion":
                    cmd = build_remotion_command(
                        manifest,
                        bundle_dir,
                        frames_dir,
                        fr,
                        npx_bin=npx_exe,
                        gl_angle=remotion_gl,
                    )
                    cwd = _find_project_root(entry_path)
                else:
                    cmd = build_threejs_command(
                        manifest,
                        bundle_dir,
                        frames_dir,
                        fr,
                        node_bin=n_exe,
                        gl_angle=gl_angle,
                        allow_swiftshader=allow_swiftshader,
                    )
                tasks.append((chunk, cmd, env, gpu_id if gpu_id is not None else -1, cwd))

    commands_run = [t[1] for t in tasks]

    overall_start = chosen_chunks[0].frame_start
    overall_end = chosen_chunks[-1].frame_end
    if dry_run:
        overall = scan_resume_status(
            frames_dir,
            overall_start,
            overall_end,
            pattern=manifest.scene.output_pattern,
            frame_step=manifest.scene.frame_step,
        )
        return RenderResult(
            bundle_dir=bundle_dir,
            frames_dir=frames_dir,
            job_id=manifest.job_id,
            completed_frames=len(overall.completed_frames),
            total_frames=total_target_frames,
            skipped_frames=skipped_total,
            commands_run=commands_run,
            dry_run=True,
            warnings=warnings,
        )

    if manifest.kind == "blender":
        needed_bin = b_exe
        install_hint = "Blender 4.3+"
    elif manifest.kind == "manim":
        needed_bin = manim_exe
        install_hint = "Manim (`pip install manim`)"
    elif manifest.kind in ("remotion", "motion_canvas"):
        needed_bin = npx_exe
        install_hint = "Node 22+ (`npx`)"
    else:
        needed_bin = n_exe
        install_hint = "Node 22+"
    if tasks and not shutil.which(needed_bin) and not Path(needed_bin).is_file():
        raise FileNotFoundError(
            f"Required renderer '{needed_bin}' not found on PATH. "
            f"Install {install_hint} or run with --dry-run."
        )

    print_lock = threading.Lock()
    check_software_webgl = manifest.kind in WEBGL_ENGINES_KINDS and not allow_swiftshader

    def _exec(task: tuple[FrameChunk, list[str], dict[str, str], int, Path | None]) -> tuple[int, str, bool]:
        chunk, cmd, env, gpu_id, cwd = task
        prefix = f"[chunk {chunk.index}" + (f" gpu {gpu_id}] " if gpu_id >= 0 else "] ")
        tail: deque[str] = deque(maxlen=200)
        saw_software_webgl = False
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                tail.append(line)
                if check_software_webgl and not saw_software_webgl and detect_software_webgl_in_logs(line):
                    saw_software_webgl = True
                stripped = line.rstrip()
                if stripped:
                    with print_lock:
                        print(f"{prefix}{stripped}", flush=True)
        finally:
            proc.stdout.close()
        rc = proc.wait()
        return rc, "".join(tail), saw_software_webgl

    max_workers = max(1, len(gpus)) if gpus and len(tasks) > 1 else 1
    if manifest.kind == "remotion" and max_workers > 1:
        warnings.append(
            "Remotion chunks share 'remotion_frames/'; running chunks sequentially to avoid concurrent directory races."
        )
        max_workers = 1
    failures: list[str] = []
    if max_workers == 1:
        for task in tasks:
            try:
                rc, tail_out, saw_sw = _exec(task)
            except OSError as exc:
                failures.append(f"Chunk {task[0].index} failed to start: {exc}")
                break
            if saw_sw:
                failures.append(
                    f"Chunk {task[0].index} aborted: software WebGL (SwiftShader/llvmpipe/0% GPU) detected."
                )
                break
            if rc != 0:
                failures.append(f"Chunk {task[0].index} failed (rc={rc}): {tail_out.strip()[-500:]}")
                break
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {pool.submit(_exec, t): t for t in tasks}
            for fut in concurrent.futures.as_completed(future_map):
                t = future_map[fut]
                try:
                    rc, tail_out, saw_sw = fut.result()
                except OSError as exc:
                    failures.append(f"Chunk {t[0].index} failed to start: {exc}")
                    continue
                if saw_sw:
                    failures.append(
                        f"Chunk {t[0].index} aborted: software WebGL (SwiftShader/llvmpipe/0% GPU) detected."
                    )
                elif rc != 0:
                    failures.append(f"Chunk {t[0].index} failed (rc={rc}): {tail_out.strip()[-500:]}")

    overall = scan_resume_status(
        frames_dir,
        overall_start,
        overall_end,
        pattern=manifest.scene.output_pattern,
        frame_step=manifest.scene.frame_step,
    )
    final_state = (
        "failed"
        if failures
        else (
            "complete"
            if (manifest.kind in NON_PATTERN_RESUME_KINDS or not overall.missing_frames)
            else "partial"
        )
    )
    write_state_file(
        state_path,
        job_id=manifest.job_id,
        chunk_index=chunk_index,
        status=overall,
        state=final_state,
    )
    if failures:
        raise RuntimeError("\n".join(failures))

    return RenderResult(
        bundle_dir=bundle_dir,
        frames_dir=frames_dir,
        job_id=manifest.job_id,
        completed_frames=len(overall.completed_frames),
        total_frames=total_target_frames,
        skipped_frames=skipped_total,
        commands_run=commands_run,
        dry_run=False,
        warnings=warnings,
    )
