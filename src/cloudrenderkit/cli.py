"""CloudRenderKit command-line interface."""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import shutil
import sys
from pathlib import Path

from cloudrenderkit import __version__
from cloudrenderkit.kaggle_api import (
    fetch_kaggle_output,
    get_kaggle_kernel_status,
    submit_to_kaggle,
)
from cloudrenderkit.notebooks_helper import assert_gpu_available, detect_gpus
from cloudrenderkit.packer import (
    detect_input_kind,
    pack_job,
    resolve_job_bundle,
    validate_blend_source,
    validate_manim_source,
    validate_motion_canvas_source,
    validate_remotion_source,
    validate_threejs_source,
)
from cloudrenderkit.renderer import render_job
from cloudrenderkit.resume import scan_resume_status
from cloudrenderkit.schema import plan_chunks
from cloudrenderkit.stitcher import StitchConfig, stitch_sequence


def _reconfigure_utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _human_bytes(num: int) -> str:
    value = float(num)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{num} B"


def cmd_pack(args: argparse.Namespace) -> int:
    source = Path(args.source)
    out = Path(args.output) if args.output else Path(f"{source.stem}_{args.target}.zip")
    result = pack_job(
        source=source,
        output_zip=out,
        name=args.name,
        target=args.target,
        kind=args.kind,
        engine=args.engine,
        device=args.device,
        samples=args.samples,
        width=args.width,
        height=args.height,
        scale_percent=args.scale,
        fps=args.fps,
        frame_start=args.frame_start,
        frame_end=args.frame_end,
        frame_step=args.frame_step,
        chunk_count=args.chunks,
        audio_path=Path(args.audio) if args.audio else None,
        target_lufs=args.target_lufs,
        crf=args.crf,
        auto_pack=args.pack,
        blender_bin=args.blender_bin,
        notes=args.notes,
        entry_symbol=args.entry_symbol,
    )
    m = result.manifest
    print(f"Packed job: {result.bundle_path}")
    print(f"  job_id   : {m.job_id}")
    print(f"  kind     : {m.kind} ({m.scene.engine}, device={m.scene.device})")
    print(f"  target   : {m.target}")
    print(f"  frames   : {m.scene.frame_start}-{m.scene.frame_end} (step {m.scene.frame_step}) @ {m.scene.fps:g} fps")
    print(f"  res      : {m.scene.resolution.width}x{m.scene.resolution.height} ({m.scene.resolution.scale_percent}%)")
    print(f"  chunks   : {m.chunking.chunk_count}")
    for c in m.chunking.chunks:
        print(f"    - chunk {c.index}: frames {c.frame_start}-{c.frame_end} ({c.frame_count} frames)")
    print(f"  size     : {_human_bytes(result.bundle_size_bytes)} (from {_human_bytes(result.total_uncompressed_bytes)})")
    if result.warnings:
        print("Warnings:")
        for w in result.warnings:
            print(f"  ! {w}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    source = Path(args.source)
    if source.exists():
        kind = detect_input_kind(source)
    elif source.suffix.lower() == ".blend":
        kind = "blender"
    elif source.suffix.lower() == ".py":
        kind = "manim"
    else:
        kind = "threejs"
    if kind == "blender":
        if source.is_dir():
            blends = sorted(source.glob("*.blend"))
            source = blends[0] if blends else source
        report = validate_blend_source(source, blender_bin=args.blender_bin)
    elif kind == "remotion":
        report = validate_remotion_source(source)
    elif kind == "manim":
        report = validate_manim_source(source)
    elif kind == "motion_canvas":
        report = validate_motion_canvas_source(source)
    else:
        report = validate_threejs_source(source)
    if args.json:
        print(
            json.dumps(
                {
                    "kind": report.kind,
                    "source": str(report.source),
                    "ok": report.ok,
                    "warnings": report.warnings,
                    "errors": report.errors,
                    "metadata": report.metadata,
                },
                indent=2,
            )
        )
    else:
        print(f"Validate [{report.kind}]: {'OK' if report.ok else 'FAILED'} — {report.source}")
        for err in report.errors:
            print(f"  ERROR: {err}")
        for warn in report.warnings:
            print(f"  WARN : {warn}")
    return 0 if report.ok else 1


def cmd_inspect(args: argparse.Namespace) -> int:
    bundle_dir, manifest = resolve_job_bundle(Path(args.job))
    if args.json:
        print(manifest.to_json().rstrip())
    else:
        s = manifest.scene
        print(f"Job: {manifest.name} [{manifest.job_id}]")
        print(f"  bundle   : {bundle_dir}")
        print(f"  kind     : {manifest.kind} | engine={s.engine} | device={s.device}")
        print(f"  target   : {manifest.target}")
        print(f"  entry    : {s.entry}")
        print(f"  frames   : {s.frame_start}-{s.frame_end} (step {s.frame_step}) @ {s.fps:g} fps")
        print(f"  res      : {s.resolution.width}x{s.resolution.height} ({s.resolution.scale_percent}%)")
        print(f"  samples  : {s.samples}")
        print(f"  audio    : {manifest.audio.path if manifest.audio else 'none'}")
        print(f"  assets   : {len(manifest.assets)} file(s)")
        print(f"  chunks   : {manifest.chunking.chunk_count}")
        for c in manifest.chunking.chunks:
            print(f"    - chunk {c.index}: {c.frame_start}-{c.frame_end} ({c.frame_count} frames)")
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    _, manifest = resolve_job_bundle(Path(args.job))
    plan = plan_chunks(
        manifest.scene.frame_start,
        manifest.scene.frame_end,
        args.chunks,
        manifest.scene.frame_step,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "job_id": manifest.job_id,
                    "chunk_count": plan.chunk_count,
                    "chunks": [c.__dict__ for c in plan.chunks],
                },
                indent=2,
            )
        )
    else:
        print(f"Split plan for {manifest.job_id} ({plan.chunk_count} chunk(s)):")
        for c in plan.chunks:
            print(f"  GPU/Worker {c.index}: frames {c.frame_start}-{c.frame_end} ({c.frame_count} frames)")
    return 0


def cmd_resume_status(args: argparse.Namespace) -> int:
    if args.frame_step < 1:
        raise ValueError(f"--frame-step must be >= 1, got {args.frame_step}")
    if args.frame_end < args.frame_start:
        raise ValueError(f"Invalid frame range: {args.frame_start}..{args.frame_end}")
    status = scan_resume_status(
        Path(args.frames_dir),
        args.frame_start,
        args.frame_end,
        pattern=args.pattern,
        frame_step=args.frame_step,
    )
    print(
        f"Progress: {len(status.completed_frames)}/{status.total_frames} "
        f"({status.percent_complete:.1f}%)"
    )
    if status.corrupted_frames:
        print(f"  corrupted: {len(status.corrupted_frames)} -> {status.corrupted_frames[:10]}")
    if status.missing_ranges:
        print("  missing ranges:")
        for r in status.missing_ranges:
            print(f"    - {r.start}-{r.end} ({r.count} frames)")
    return 0


def _parse_gpu_list(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    gpus: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            idx = int(token)
        except ValueError as exc:
            raise ValueError(f"Invalid GPU ID '{token}' in --gpus (expected non-negative integers).") from exc
        if idx < 0:
            raise ValueError(f"GPU ID must be >= 0, got {idx}.")
        gpus.append(idx)
    return gpus or None


def cmd_render_local(args: argparse.Namespace) -> int:
    gpus = _parse_gpu_list(args.gpus)
    result = render_job(
        Path(args.job),
        frames_dir=Path(args.output_dir),
        chunk_index=args.chunk_index,
        chunk_count=args.chunk_count,
        gpus=gpus,
        resume=not args.no_resume,
        device_override=args.device,
        samples_override=args.samples,
        blender_bin=args.blender_bin,
        node_bin=args.node_bin,
        gl_angle=args.gl_angle,
        allow_cpu=args.allow_cpu,
        allow_swiftshader=args.allow_swiftshader,
        force_eevee=args.force_eevee,
        dry_run=args.dry_run,
    )
    mode = "DRY-RUN" if result.dry_run else "DONE"
    print(f"[{mode}] job={result.job_id}")
    print(f"  frames_dir: {result.frames_dir}")
    print(f"  progress  : {result.completed_frames}/{result.total_frames} (skipped {result.skipped_frames})")
    print(f"  commands  : {len(result.commands_run)}")
    for w in result.warnings:
        print(f"  WARN: {w}")
    if args.dry_run:
        for cmd in result.commands_run:
            print("  $", " ".join(cmd))
    return 0


def cmd_stitch(args: argparse.Namespace) -> int:
    bundle_dir = None
    manifest = None
    if args.job:
        bundle_dir, manifest = resolve_job_bundle(Path(args.job))

    fps = args.fps if args.fps is not None else (manifest.scene.fps if manifest else 30.0)
    pattern = args.pattern if args.pattern is not None else (manifest.scene.output_pattern if manifest else "frame_%04d.png")
    start_number = (
        args.start_number if args.start_number is not None else (manifest.scene.frame_start if manifest else 1)
    )
    frame_step = (
        args.frame_step if args.frame_step is not None else (manifest.scene.frame_step if manifest else 1)
    )
    target_lufs = (
        args.target_lufs
        if args.target_lufs is not None
        else (manifest.audio.target_lufs if (manifest and manifest.audio) else -14.0)
    )
    true_peak_db = manifest.audio.true_peak_db if (manifest and manifest.audio) else -1.5
    lra = manifest.audio.lra if (manifest and manifest.audio) else 11.0
    crf = args.crf if args.crf is not None else (manifest.output.crf if manifest else 16)
    audio_path = Path(args.audio) if args.audio else None
    if audio_path is None and bundle_dir is not None and manifest is not None and manifest.audio is not None:
        candidate = bundle_dir / manifest.audio.path
        if candidate.is_file():
            audio_path = candidate

    cfg = StitchConfig(
        frames_dir=Path(args.frames_dir),
        output_mp4=Path(args.output),
        fps=fps,
        pattern=pattern,
        start_number=start_number,
        frame_step=frame_step,
        audio_path=audio_path,
        audio_start=args.audio_start,
        target_lufs=target_lufs,
        true_peak_db=true_peak_db,
        lra=lra,
        crf=crf,
        two_pass_loudnorm=not args.single_pass,
    )
    res = stitch_sequence(
        cfg,
        ffmpeg_bin=args.ffmpeg_bin,
        ffprobe_bin=args.ffprobe_bin,
        run_probe=args.probe,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print("DRY-RUN FFmpeg command:")
        print(" ", " ".join(res.command))
        return 0
    print(f"Stitched MP4: {res.output_mp4}")
    if res.loudnorm_stats:
        in_i = res.loudnorm_stats.get("input_i")
        in_tp = res.loudnorm_stats.get("input_tp")
        print(
            f"  Audio loudnorm: input={in_i} LUFS (tp={in_tp} dB) -> target={target_lufs:.1f} LUFS"
        )
    for w in res.warnings:
        print(f"  WARN: {w}")
    if res.probe_report:
        print(json.dumps(res.probe_report, indent=2))
    return 0


def cmd_submit(args: argparse.Namespace) -> int:
    res = submit_to_kaggle(
        Path(args.job),
        kaggle_user=args.kaggle_user,
        dataset_slug=args.dataset_slug,
        kernel_slug=args.kernel_slug,
        extra_datasets=args.extra_dataset,
        notebook_path=Path(args.notebook) if args.notebook else None,
        is_private=not args.public,
        update_existing=args.update_dataset,
        version_message=args.message,
        kaggle_bin=args.kaggle_bin,
        dry_run=args.dry_run,
    )
    mode = "DRY-RUN" if res.dry_run else "SUBMITTED"
    print(f"[{mode}] Kaggle dataset: {res.dataset_id}")
    print(f"[{mode}] Kaggle kernel : {res.kernel_id}")
    for cmd in res.commands:
        print("  $", " ".join(cmd))
    if not res.dry_run:
        print(f"Check status: cloudrenderkit kaggle-status {res.kernel_id}")
        print(f"Fetch output: cloudrenderkit fetch {res.kernel_id} -o output")
    return 0


def cmd_kaggle_status(args: argparse.Namespace) -> int:
    print(get_kaggle_kernel_status(args.kernel_id, kaggle_bin=args.kaggle_bin))
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    out_dir = fetch_kaggle_output(args.kernel_id, Path(args.output_dir), kaggle_bin=args.kaggle_bin)
    print(f"Downloaded Kaggle output to: {out_dir}")
    return 0


def cmd_gpu_check(args: argparse.Namespace) -> int:
    assert_gpu_available(require_gpu=not args.allow_cpu)
    return 0


def cmd_doctor(_args: argparse.Namespace) -> int:
    print(f"CloudRenderKit v{__version__} environment check")
    print(f"  python      : {platform.python_version()} ({sys.executable})")
    print(f"  os          : {platform.platform()}")
    tools = (
        "blender",
        "ffmpeg",
        "ffprobe",
        "node",
        "npm",
        "npx",
        "manim",
        "hyperframes",
        "kaggle",
        "colab",
        "nvidia-smi",
        "git",
    )
    for tool in tools:
        path = shutil.which(tool)
        if not path and tool == "kaggle":
            py_dir = Path(sys.executable).resolve().parent
            for cand in (
                py_dir / "Scripts" / "kaggle.exe",
                py_dir / "Scripts" / "kaggle",
                py_dir / "bin" / "kaggle",
            ):
                if cand.is_file():
                    path = f"{cand} (not on PATH; CloudRenderKit auto-detects it)"
                    break
            if not path and importlib.util.find_spec("kaggle") is not None:
                path = f"{sys.executable} -m kaggle (not on PATH; CloudRenderKit auto-detects it)"
        print(f"  {tool:<12}: {path or 'MISSING'}")
    gpus = detect_gpus()
    if gpus:
        print("  gpus        :")
        for g in gpus:
            print(f"    - GPU {g.index}: {g.name} ({g.memory_mb} MiB)")
    else:
        print("  gpus        : none detected via nvidia-smi")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cloudrenderkit",
        description=(
            "Hybrid local + free cloud batch rendering toolkit for Blender, Three.js, "
            "HyperFrames, Remotion, Manim, and Motion Canvas."
        ),
    )
    parser.add_argument("--version", action="version", version=f"cloudrenderkit {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # pack
    p_pack = sub.add_parser("pack", help="Validate a scene and build a compressed job .zip bundle.")
    p_pack.add_argument(
        "source",
        help="Path to .blend file, Manim .py scene, or Three.js/HyperFrames/Remotion/Motion Canvas folder.",
    )
    p_pack.add_argument("-o", "--output", help="Output .zip path.")
    p_pack.add_argument("--name", help="Human-readable job name.")
    p_pack.add_argument("--target", choices=("local", "kaggle", "colab"), default="kaggle")
    p_pack.add_argument("--kind", choices=("blender", "threejs", "remotion", "manim", "motion_canvas"), help="Override auto-detected kind.")
    p_pack.add_argument("--engine", choices=("CYCLES", "EEVEE_NEXT", "THREEJS", "HYPERFRAMES", "REMOTION", "MANIM", "MOTION_CANVAS"))
    p_pack.add_argument("--device", choices=("AUTO", "CUDA", "OPTIX", "HIP", "METAL", "CPU", "EGL"), default="AUTO")
    p_pack.add_argument("--samples", type=int, default=None, help="Override render samples (auto-detected from .blend; default 64).")
    p_pack.add_argument("--width", type=int, default=None, help="Override width in pixels (auto-detected from .blend; default 1920).")
    p_pack.add_argument("--height", type=int, default=None, help="Override height in pixels (auto-detected from .blend; default 1080).")
    p_pack.add_argument("--scale", type=int, default=None, help="Override resolution percentage (auto-detected from .blend; default 100).")
    p_pack.add_argument("--fps", type=float, default=None, help="Override FPS (auto-detected from .blend; default 30).")
    p_pack.add_argument("--frame-start", type=int, default=None, help="Override start frame (auto-detected from .blend; default 1).")
    p_pack.add_argument("--frame-end", type=int, default=None, help="Override end frame (auto-detected from .blend; default 120).")
    p_pack.add_argument("--frame-step", type=int, default=None, help="Override frame step (auto-detected from .blend; default 1).")
    p_pack.add_argument("--chunks", type=int, default=2)
    p_pack.add_argument("--audio", help="Optional audio file to include and normalize.")
    p_pack.add_argument("--target-lufs", type=float, default=-14.0)
    p_pack.add_argument("--crf", type=int, default=16)
    p_pack.add_argument("--pack", action="store_true", help="Auto-pack external Blender resources (requires blender).")
    p_pack.add_argument("--blender-bin", help="Path to Blender executable.")
    p_pack.add_argument("--notes", help="Optional note stored in job.json metadata.")
    p_pack.add_argument("--entry-symbol", help="Remotion compositionId or Manim Scene class name.")
    p_pack.set_defaults(func=cmd_pack)

    # validate
    p_val = sub.add_parser(
        "validate",
        help="Validate a .blend, Manim .py, or Three.js/HyperFrames/Remotion/Motion Canvas folder.",
    )
    p_val.add_argument("source")
    p_val.add_argument("--blender-bin")
    p_val.add_argument("--json", action="store_true")
    p_val.set_defaults(func=cmd_validate)

    # inspect
    p_ins = sub.add_parser("inspect", help="Inspect a job .zip bundle or unzipped folder.")
    p_ins.add_argument("job")
    p_ins.add_argument("--json", action="store_true")
    p_ins.set_defaults(func=cmd_inspect)

    # split
    p_spl = sub.add_parser("split", help="Preview frame chunk splitting for N workers/GPUs.")
    p_spl.add_argument("job")
    p_spl.add_argument("--chunks", type=int, default=2)
    p_spl.add_argument("--json", action="store_true")
    p_spl.set_defaults(func=cmd_split)

    # status
    p_st = sub.add_parser("status", help="Check PNG completion and resume ranges in a frames folder.")
    p_st.add_argument("frames_dir")
    p_st.add_argument("--frame-start", type=int, required=True)
    p_st.add_argument("--frame-end", type=int, required=True)
    p_st.add_argument("--frame-step", type=int, default=1)
    p_st.add_argument("--pattern", default="frame_%04d.png")
    p_st.set_defaults(func=cmd_resume_status)

    # render
    p_ren = sub.add_parser("render", help="Run a CloudRenderKit job.")
    ren_sub = p_ren.add_subparsers(dest="render_mode", required=True)
    p_loc = ren_sub.add_parser("local", help="Render locally or inside a cloud notebook runtime.")
    p_loc.add_argument("job", help="Path to job .zip or unzipped job directory.")
    p_loc.add_argument("-o", "--output-dir", default="frames", help="Output PNG frames directory.")
    p_loc.add_argument("--chunk-index", type=int, help="Render only a single chunk (0-based).")
    p_loc.add_argument("--chunk-count", type=int, help="Override manifest chunk count.")
    p_loc.add_argument("--gpus", help="Comma-separated GPU IDs (e.g., 0,1 for Kaggle T4x2).")
    p_loc.add_argument("--no-resume", action="store_true", help="Re-render existing PNG frames.")
    p_loc.add_argument("--device", choices=("AUTO", "CUDA", "OPTIX", "HIP", "METAL", "CPU", "EGL"))
    p_loc.add_argument("--samples", type=int)
    p_loc.add_argument("--blender-bin")
    p_loc.add_argument("--node-bin")
    p_loc.add_argument("--gl-angle", choices=("vulkan", "egl"), default="vulkan")
    p_loc.add_argument("--allow-cpu", action="store_true", help="Allow Blender CPU fallback if no GPU is enabled.")
    p_loc.add_argument("--allow-swiftshader", action="store_true", help="Allow Chrome SwiftShader software WebGL.")
    p_loc.add_argument("--force-eevee", action="store_true", help="Keep BLENDER_EEVEE_NEXT on headless Linux.")
    p_loc.add_argument("--dry-run", action="store_true")
    p_loc.set_defaults(func=cmd_render_local)

    # submit (Kaggle 1-command automation via official CLI)
    p_sub = sub.add_parser("submit", help="Upload job.zip and launch Kaggle GPU notebook via official Kaggle CLI.")
    p_sub.add_argument("job", help="Path to packed job .zip bundle (or unzipped job directory with job.json).")
    p_sub.add_argument("--target", choices=("kaggle",), default="kaggle")
    p_sub.add_argument("--kaggle-user", required=True, help="Your Kaggle username.")
    p_sub.add_argument("--dataset-slug", help="Override auto-generated dataset slug.")
    p_sub.add_argument("--kernel-slug", help="Override auto-generated kernel slug.")
    p_sub.add_argument("--extra-dataset", action="append", default=[], help="Extra dataset source (<user>/<slug>), e.g. your repo dataset.")
    p_sub.add_argument("--notebook", help="Path to kaggle_render.ipynb.")
    p_sub.add_argument("--public", action="store_true", help="Create public dataset/kernel (default: private).")
    p_sub.add_argument("--update-dataset", action="store_true", help="Push a new version of an existing dataset.")
    p_sub.add_argument("--message", default="CloudRenderKit job update", help="Version message for --update-dataset.")
    p_sub.add_argument("--kaggle-bin", help="Path to kaggle CLI executable.")
    p_sub.add_argument("--dry-run", action="store_true", help="Print metadata and commands without uploading.")
    p_sub.set_defaults(func=cmd_submit)

    # kaggle-status
    p_ks = sub.add_parser("kaggle-status", help="Check status of a submitted Kaggle kernel run.")
    p_ks.add_argument("kernel_id", help="Kaggle kernel slug (<user>/<kernel-slug>).")
    p_ks.add_argument("--kaggle-bin", help="Path to kaggle CLI executable.")
    p_ks.set_defaults(func=cmd_kaggle_status)

    # fetch
    p_fe = sub.add_parser("fetch", help="Download MP4 + ffprobe output from a completed Kaggle run.")
    p_fe.add_argument("kernel_id", help="Kaggle kernel slug (<user>/<kernel-slug>).")
    p_fe.add_argument("-o", "--output-dir", default="output", help="Local destination folder.")
    p_fe.add_argument("--kaggle-bin", help="Path to kaggle CLI executable.")
    p_fe.set_defaults(func=cmd_fetch)

    # gpu-check
    p_gpu = sub.add_parser("gpu-check", help="GPU sanity gate: fail loudly if nvidia-smi finds no GPU.")
    p_gpu.add_argument("--allow-cpu", action="store_true", help="Warn instead of failing when no GPU exists.")
    p_gpu.set_defaults(func=cmd_gpu_check)

    # stitch
    p_sti = sub.add_parser("stitch", help="Stitch PNG sequence + optional -14 LUFS audio into MP4.")
    p_sti.add_argument("frames_dir")
    p_sti.add_argument("-o", "--output", default="output.mp4")
    p_sti.add_argument("--job", help="Optional job .zip or folder to pull default fps, pattern, start, audio, LUFS, and CRF.")
    p_sti.add_argument("--fps", type=float)
    p_sti.add_argument("--pattern")
    p_sti.add_argument("--start-number", type=int)
    p_sti.add_argument("--frame-step", type=int, help="Frame step interval used when rendering PNGs.")
    p_sti.add_argument("--audio")
    p_sti.add_argument("--audio-start", type=float, default=0.0, help="Audio offset in seconds (-ss).")
    p_sti.add_argument("--target-lufs", type=float)
    p_sti.add_argument("--crf", type=int)
    p_sti.add_argument("--single-pass", action="store_true", help="Use single-pass loudnorm.")
    p_sti.add_argument("--probe", action="store_true", help="Run ffprobe validation after muxing.")
    p_sti.add_argument("--ffmpeg-bin")
    p_sti.add_argument("--ffprobe-bin")
    p_sti.add_argument("--dry-run", action="store_true")
    p_sti.set_defaults(func=cmd_stitch)

    # doctor
    p_doc = sub.add_parser("doctor", help="Check local dependencies (Blender, FFmpeg, Node, Manim, CLIs, GPUs).")
    p_doc.set_defaults(func=cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    _reconfigure_utf8_streams()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
