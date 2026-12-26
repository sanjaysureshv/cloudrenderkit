"""Headless Blender script: inspect external assets, optionally pack all, write JSON report.

Usage:
    blender -b scene.blend --python-exit-code 1 -P pack_check.py -- --report out.json [--pack --save-as packed.blend]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--save-as")
    return parser.parse_args(argv)


def _collect_external_files() -> tuple[list[str], list[str]]:
    unpacked: list[str] = []
    missing: list[str] = []

    for img in bpy.data.images:
        if img.source not in {"FILE", "SEQUENCE", "MOVIE"}:
            continue
        if getattr(img, "packed_file", None) is None and img.filepath:
            unpacked.append(img.filepath)
            if "<UDIM>" in img.filepath or "####" in img.filepath:
                continue
            abs_path = Path(bpy.path.abspath(img.filepath))
            if not abs_path.exists():
                missing.append(img.filepath)

    for font in bpy.data.fonts:
        if font.filepath in {"<builtin>", ""}:
            continue
        if getattr(font, "packed_file", None) is None:
            abs_path = Path(bpy.path.abspath(font.filepath))
            unpacked.append(font.filepath)
            if not abs_path.exists():
                missing.append(font.filepath)

    for sound in bpy.data.sounds:
        if getattr(sound, "packed_file", None) is None and sound.filepath:
            abs_path = Path(bpy.path.abspath(sound.filepath))
            unpacked.append(sound.filepath)
            if not abs_path.exists():
                missing.append(sound.filepath)

    for lib in getattr(bpy.data, "libraries", ()):
        if getattr(lib, "packed_file", None) is None and lib.filepath:
            abs_path = Path(bpy.path.abspath(lib.filepath))
            unpacked.append(lib.filepath)
            if not abs_path.exists():
                missing.append(lib.filepath)

    return sorted(set(unpacked)), sorted(set(missing))


def main() -> int:
    args = _parse_args()
    pack_message = ""
    if args.pack:
        try:
            bpy.ops.file.pack_all()
            pack_message = "Packed all external resources."
        except RuntimeError as exc:
            pack_message = f"pack_all warning: {exc}"
        if args.save_as:
            save_target = Path(args.save_as).resolve()
            save_target.parent.mkdir(parents=True, exist_ok=True)
            bpy.ops.wm.save_as_mainfile(filepath=str(save_target))

    unpacked, missing = _collect_external_files()
    scene = bpy.context.scene
    has_cycles = scene.render.engine == "CYCLES" and hasattr(scene, "cycles")
    report = {
        "ok": True,
        "blender_version": bpy.app.version_string,
        "pack_message": pack_message,
        "unpacked_files": unpacked,
        "missing_files": missing,
        "scene": {
            "name": scene.name,
            "engine": scene.render.engine,
            "width": int(scene.render.resolution_x),
            "height": int(scene.render.resolution_y),
            "scale_percent": int(scene.render.resolution_percentage),
            "fps": float(scene.render.fps / max(scene.render.fps_base, 1e-6)),
            "frame_start": int(scene.frame_start),
            "frame_end": int(scene.frame_end),
            "frame_step": int(scene.frame_step),
            "samples": int(scene.cycles.samples) if has_cycles else None,
        },
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
