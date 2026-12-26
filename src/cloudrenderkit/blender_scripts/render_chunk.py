"""Headless Blender frame-chunk renderer with strict GPU verification and auto-resume.

Key cloud fixes baked in:
  - Uses CYCLES GPU with adaptive sampling + denoising + explicit CUDA/OPTIX device selection.
  - Prints every enabled GPU name and fails loudly (exit code 2) if GPU was requested but none enabled.
  - Detects headless Linux + BLENDER_EEVEE_NEXT (no DISPLAY/WAYLAND_DISPLAY) and auto-switches
    to CYCLES GPU to prevent silent 0% GPU / idle CUDA runs on Colab & Kaggle (override with --force-eevee).
  - Supports both cprefs.refresh_devices() and legacy cprefs.get_devices().
  - Skips valid existing PNG frames (signature + IEND check) for disconnect-safe resume.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import time
from pathlib import Path

import bpy

PNG_SIG = b"\x89PNG\r\n\x1a\n"
PNG_IEND = b"IEND\xaeB`\x82"


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--pattern", default="frame_%04d.png")
    parser.add_argument("--engine", default="CYCLES")
    parser.add_argument("--device", default="AUTO")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--scale", type=int, default=100)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--frame-start", type=int, required=True)
    parser.add_argument("--frame-end", type=int, required=True)
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--allow-cpu", action="store_true", help="Allow silent CPU fallback if no GPU is found.")
    parser.add_argument(
        "--force-eevee",
        action="store_true",
        help="Keep BLENDER_EEVEE_NEXT even on headless Linux without DISPLAY/WAYLAND_DISPLAY.",
    )
    return parser.parse_args(argv)


def _is_valid_png(path: Path) -> bool:
    try:
        if not path.is_file():
            return False
        size = path.stat().st_size
        if size < 32:
            return False
        with path.open("rb") as handle:
            head = handle.read(24)
            if len(head) < 24 or head[:8] != PNG_SIG:
                return False
            ihdr_len = struct.unpack(">I", head[8:12])[0]
            if ihdr_len != 13 or head[12:16] != b"IHDR":
                return False
            handle.seek(max(0, size - 12))
            return handle.read(12).endswith(PNG_IEND)
    except OSError:
        return False


def _is_headless_linux() -> bool:
    return sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    )


def _refresh_cycles_devices(cprefs: object) -> None:
    if hasattr(cprefs, "refresh_devices"):
        cprefs.refresh_devices()
    elif hasattr(cprefs, "get_devices"):
        cprefs.get_devices()


NON_RT_GPU_TOKENS = ("P100", "P40", "P4", "V100", "K80", "K40", "M60", "M40", "GTX 10", "GTX 9")


def _is_non_rt_gpu(name: str) -> bool:
    upper = name.upper()
    return any(tok in upper for tok in NON_RT_GPU_TOKENS)


def _configure_cycles_denoising(scene: bpy.types.Scene, backend: str) -> None:
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = True
    if hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = backend != "CPU"
    if hasattr(scene.cycles, "denoiser"):
        denoiser_prop = scene.cycles.bl_rna.properties.get("denoiser")
        available = {item.identifier for item in denoiser_prop.enum_items} if denoiser_prop else set()
        current = getattr(scene.cycles, "denoiser", "")
        if backend == "OPTIX" and (not available or "OPTIX" in available):
            scene.cycles.denoiser = "OPTIX"
        elif backend != "OPTIX" and current == "OPTIX":
            if not available or "OPENIMAGEDENOISE" in available:
                scene.cycles.denoiser = "OPENIMAGEDENOISE"
                print(
                    "[cloudrenderkit] Switched Cycles denoiser from OPTIX to OPENIMAGEDENOISE "
                    f"for backend={backend} (safe on Pascal P100 / non-RT GPUs)."
                )
        elif available and current not in available and "OPENIMAGEDENOISE" in available:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(scene.cycles, "denoising_input_passes"):
        passes_prop = scene.cycles.bl_rna.properties.get("denoising_input_passes")
        available_passes = {item.identifier for item in passes_prop.enum_items} if passes_prop else set()
        if not available_passes or "RGB_ALBEDO_NORMAL" in available_passes:
            scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    if hasattr(scene.render, "use_persistent_data"):
        scene.render.use_persistent_data = True
    active_denoiser = getattr(scene.cycles, "denoiser", "unknown")
    gpu_denoise = getattr(scene.cycles, "denoising_use_gpu", None)
    print(
        f"[cloudrenderkit] Cycles denoiser={active_denoiser} "
        f"denoising_use_gpu={gpu_denoise} "
        f"adaptive_sampling={scene.cycles.use_adaptive_sampling} "
        f"persistent_data={getattr(scene.render, 'use_persistent_data', None)}"
    )


def _configure_cycles_device(scene: bpy.types.Scene, requested: str, allow_cpu: bool = False) -> str:
    scene.render.engine = "CYCLES"
    req = requested.upper()
    _configure_cycles_denoising(scene, req)

    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs is None:
        if not allow_cpu and req != "CPU":
            raise RuntimeError("Cycles addon preferences unavailable and GPU was required (--allow-cpu not set).")
        scene.cycles.device = "CPU"
        print("[cloudrenderkit] WARNING: Cycles addon missing; using CPU.")
        return "CPU"

    cprefs = prefs.preferences
    if req == "CPU":
        scene.cycles.device = "CPU"
        cprefs.compute_device_type = "NONE"
        for dev in getattr(cprefs, "devices", ()):
            dev.use = False
        _configure_cycles_denoising(scene, "CPU")
        print("[cloudrenderkit] Using Cycles CPU (explicitly requested).")
        return "CPU"

    # On AUTO, prefer OPTIX on RT-capable GPUs (T4/L4/RTX/A100) for fast RT path-tracing + GPU denoising,
    # and skip OPTIX on known non-RT GPUs (P100/V100/K80/Pascal) so CUDA is selected cleanly.
    candidates = ["OPTIX", "CUDA", "HIP", "METAL"] if req == "AUTO" else [req]
    for backend in candidates:
        try:
            cprefs.compute_device_type = backend
            _refresh_cycles_devices(cprefs)
            # Match backend strictly so the same physical GPU isn't double-enabled as both CUDA and OPTIX.
            for dev in cprefs.devices:
                dev.use = dev.type == backend
            enabled = [dev.name for dev in cprefs.devices if dev.use]
            if req == "AUTO" and backend == "OPTIX" and enabled and any(_is_non_rt_gpu(n) for n in enabled):
                print(f"[cloudrenderkit] Skipping OPTIX on non-RT GPU(s) {enabled}; preferring CUDA.")
                continue
            if enabled:
                scene.cycles.device = "GPU"
                _configure_cycles_denoising(scene, backend)
                print(f"[cloudrenderkit] Using Cycles GPU backend={backend}; enabled devices: {enabled}")
                return backend
        except Exception as exc:
            print(f"[cloudrenderkit] Backend {backend} unavailable: {exc}")

    if not allow_cpu:
        all_devices = [(d.name, d.type, d.use) for d in cprefs.devices]
        raise RuntimeError(
            f"GPU sanity gate FAILED: requested device='{req}' but no GPU devices were enabled. "
            f"Detected Cycles devices: {all_devices}. "
            "Check CUDA/OptiX drivers or pass --allow-cpu to intentionally render on CPU."
        )

    scene.cycles.device = "CPU"
    cprefs.compute_device_type = "NONE"
    for dev in getattr(cprefs, "devices", ()):
        dev.use = False
    _configure_cycles_denoising(scene, "CPU")
    print("[cloudrenderkit] WARNING: Falling back to Cycles CPU (--allow-cpu enabled).")
    return "CPU"


def _configure_engine(
    scene: bpy.types.Scene,
    engine: str,
    device: str,
    samples: int | None,
    *,
    allow_cpu: bool = False,
    force_eevee: bool = False,
) -> None:
    eng = engine.upper()
    if eng in {"EEVEE_NEXT", "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"} and _is_headless_linux() and not force_eevee:
        print(
            "[cloudrenderkit] WARNING: Headless Linux detected with no DISPLAY/WAYLAND_DISPLAY. "
            "BLENDER_EEVEE_NEXT often fails to engage CUDA on Colab/Kaggle ('not using GPU'). "
            "Auto-switching to CYCLES GPU with adaptive sampling + denoising "
            "(pass --force-eevee to override)."
        )
        eng = "CYCLES"

    if eng == "CYCLES":
        _configure_cycles_device(scene, device, allow_cpu=allow_cpu)
        if samples is not None:
            scene.cycles.samples = samples
    elif eng in {"EEVEE_NEXT", "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"}:
        available = {item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items}
        scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in available else "BLENDER_EEVEE"
        if samples is not None and hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = samples
    else:
        scene.render.engine = eng


def main() -> int:
    args = _parse_args()
    if args.frame_step < 1 or args.frame_end < args.frame_start:
        print(
            f"[cloudrenderkit] FATAL: Invalid frame range {args.frame_start}..{args.frame_end} (step {args.frame_step}).",
            file=sys.stderr,
        )
        return 2
    if args.fps <= 0:
        print(f"[cloudrenderkit] FATAL: --fps must be > 0, got {args.fps}.", file=sys.stderr)
        return 2

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    try:
        _configure_engine(
            scene,
            args.engine,
            args.device,
            args.samples,
            allow_cpu=args.allow_cpu,
            force_eevee=args.force_eevee,
        )
    except RuntimeError as exc:
        print(f"[cloudrenderkit] FATAL: {exc}", file=sys.stderr)
        return 2

    seq_editor = getattr(scene, "sequence_editor", None)
    if seq_editor is not None and getattr(scene.render, "use_sequencer", False):
        strips = getattr(seq_editor, "strips_all", None)
        if strips is None:
            strips = getattr(seq_editor, "sequences_all", ())
        if len(strips) > 0:
            print(f"[cloudrenderkit] NOTE: VSE sequence_editor active with {len(strips)} strip(s).")

    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = args.scale
    scene.render.fps = max(1, int(round(args.fps)))
    scene.render.fps_base = scene.render.fps / args.fps
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.use_file_extension = False
    scene.render.use_overwrite = True
    scene.render.use_placeholder = False

    blender_ver = getattr(bpy.app, "version_string", "unknown")
    print(
        f"[cloudrenderkit] Blender {blender_ver} | engine={scene.render.engine} | "
        f"res={args.width}x{args.height} ({args.scale}%) | fps={args.fps:g} | "
        f"frames={args.frame_start}-{args.frame_end} (step {args.frame_step})"
    )

    frames = list(range(args.frame_start, args.frame_end + 1, args.frame_step))
    total_frames = len(frames)
    last_frame = frames[-1]
    rendered = 0
    skipped = 0
    for frame in frames:
        target = out_dir / (args.pattern % frame)
        if _is_valid_png(target):
            skipped += 1
            continue
        if target.exists():
            target.unlink(missing_ok=True)
        t_frame = time.perf_counter()
        scene.frame_set(frame)
        scene.render.filepath = str(target)
        bpy.ops.render.render(write_still=True)
        dt = time.perf_counter() - t_frame
        rendered += 1
        if rendered <= 2 or rendered % 10 == 0 or frame == last_frame:
            print(
                f"[cloudrenderkit] progress frame={frame} rendered={rendered}/{total_frames} "
                f"skipped={skipped} dt={dt:.2f}s",
                flush=True,
            )

    print(f"[cloudrenderkit] chunk complete: rendered={rendered} skipped={skipped}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
