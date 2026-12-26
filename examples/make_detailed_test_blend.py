"""Generate a detailed, fast-rendering Blender Cycles GPU smoke-test scene (.blend).

Designed to finish in UNDER 5 minutes on a free Tesla T4 (and ~2 min on Kaggle T4x2)
while stressing real movie/studio shading features:
  - Glass refractive core (IOR 1.45, subtle blue tint)
  - 3 counter-rotating beveled metallic gimbal rings (procedural bump + roughness variation)
  - 8 orbiting emissive accent spheres pulsing on every 0.5 s beat (120 BPM)
  - Architectural dark studio floor with procedural checker/noise roughness
  - Stepped studio plinth with metallic trim ring
  - 3-point area cinema lighting (warm amber key, cool cyan rim, soft fill)
  - Smooth orbiting camera with shallow depth of field
  - Optional packed audio strip in the VSE (--audio quick_smoke_audio.wav)

Usage (inside Colab/Kaggle or locally with Blender 4.2+):
    blender -b --python-exit-code 1 -P examples/make_detailed_test_blend.py -- \
        --output quick_smoke.blend --audio quick_smoke_audio.wav
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", default="quick_smoke.blend")
    parser.add_argument("--audio", help="Optional WAV/MP3 path to pack into the VSE.")
    parser.add_argument("--frames", type=int, default=90, help="90 frames @ 30fps = 3.0s (<5 min on T4).")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--samples", type=int, default=24)
    return parser.parse_args(argv)


def _add_noise_metal(
    name: str,
    base_color: tuple[float, float, float, float],
    metallic: float,
    base_roughness: float,
    noise_scale: float = 28.0,
    bump_strength: float = 0.08,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = noise_scale
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.65

    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.inputs["To Min"].default_value = max(0.04, base_roughness - 0.08)
    ramp.inputs["To Max"].default_value = min(0.95, base_roughness + 0.14)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.015

    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Value"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    if bsdf:
        bsdf.inputs["Base Color"].default_value = base_color
        bsdf.inputs["Metallic"].default_value = metallic
        nt.links.new(ramp.outputs["Result"], bsdf.inputs["Roughness"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _add_glass_material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.72, 0.89, 1.0, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.05
        if "IOR" in bsdf.inputs:
            bsdf.inputs["IOR"].default_value = 1.45
        if "Transmission Weight" in bsdf.inputs:
            bsdf.inputs["Transmission Weight"].default_value = 0.94
        elif "Transmission" in bsdf.inputs:
            bsdf.inputs["Transmission"].default_value = 0.94
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.5
    return mat


def _add_emissive_material(
    name: str, color: tuple[float, float, float, float], strength: float
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = color
            bsdf.inputs["Emission Strength"].default_value = strength
        elif "Emission" in bsdf.inputs:
            bsdf.inputs["Emission"].default_value = color
            bsdf.inputs["Emission Strength"].default_value = strength
    return mat


def _add_studio_floor_material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    checker = nt.nodes.new("ShaderNodeTexChecker")
    checker.inputs["Scale"].default_value = 10.0
    checker.inputs["Color1"].default_value = (0.025, 0.028, 0.036, 1.0)
    checker.inputs["Color2"].default_value = (0.055, 0.06, 0.075, 1.0)

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 22.0
    noise.inputs["Detail"].default_value = 5.0

    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.inputs["To Min"].default_value = 0.14
    ramp.inputs["To Max"].default_value = 0.38

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.03
    bump.inputs["Distance"].default_value = 0.01

    nt.links.new(coord.outputs["Object"], checker.inputs["Vector"])
    nt.links.new(coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Value"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    if bsdf:
        bsdf.inputs["Metallic"].default_value = 0.35
        nt.links.new(checker.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(ramp.outputs["Result"], bsdf.inputs["Roughness"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _build_scene(args: argparse.Namespace) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = args.samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.transmission_bounces = 6
    scene.cycles.glossy_bounces = 4
    scene.cycles.diffuse_bounces = 3
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.fps = args.fps
    scene.frame_start = 1
    scene.frame_end = args.frames
    scene.render.image_settings.file_format = "PNG"

    # Moody dark studio world
    world = bpy.data.worlds.new("CRKSmokeWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.012, 0.016, 0.028, 1.0)
        bg.inputs["Strength"].default_value = 0.45

    # Materials
    floor_mat = _add_studio_floor_material("FloorCheckerMetal")
    dark_metal = _add_noise_metal("DarkGraphite", (0.08, 0.09, 0.11, 1.0), 0.92, 0.24, 34.0, 0.07)
    brass_mat = _add_noise_metal("BrushedBrass", (0.86, 0.56, 0.22, 1.0), 0.98, 0.22, 42.0, 0.06)
    chrome_mat = _add_noise_metal("SatinChrome", (0.78, 0.82, 0.88, 1.0), 1.0, 0.16, 48.0, 0.04)
    glass_mat = _add_glass_material("CrystalCore")
    amber_emit = _add_emissive_material("AmberPulse", (1.0, 0.46, 0.08, 1.0), 9.0)
    cyan_emit = _add_emissive_material("CyanPulse", (0.22, 0.74, 0.98, 1.0), 8.0)

    # Architectural floor
    bpy.ops.mesh.primitive_plane_add(size=32, location=(0, 0, 0))
    floor = bpy.context.active_object
    floor.name = "StudioFloor"
    floor.data.materials.append(floor_mat)

    # Stepped plinth + accent trim ring
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=2.6, depth=0.22, location=(0, 0, 0.11))
    base = bpy.context.active_object
    base.name = "PlinthBase"
    bpy.ops.object.shade_smooth()
    base.data.materials.append(dark_metal)

    bpy.ops.mesh.primitive_torus_add(major_segments=64, minor_segments=18, major_radius=2.6, minor_radius=0.03, location=(0, 0, 0.22))
    trim = bpy.context.active_object
    trim.name = "PlinthGlowTrim"
    bpy.ops.object.shade_smooth()
    trim.data.materials.append(amber_emit)

    # Glass refractive hero core with small inner glowing kernel
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=28, radius=0.68, location=(0, 0, 1.95))
    core = bpy.context.active_object
    core.name = "GlassCore"
    bpy.ops.object.shade_smooth()
    core.data.materials.append(glass_mat)

    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.26, location=(0, 0, 1.95))
    kernel = bpy.context.active_object
    kernel.name = "EnergyKernel"
    kernel.data.materials.append(amber_emit)

    # 3 nested counter-rotating gyroscope rings
    rings = []
    ring_specs = [
        ("GimbalOuter", 1.72, 0.085, dark_metal),
        ("GimbalMid", 1.34, 0.070, brass_mat),
        ("GimbalInner", 0.98, 0.055, chrome_mat),
    ]
    for name, maj_r, min_r, mat in ring_specs:
        bpy.ops.mesh.primitive_torus_add(
            major_segments=72,
            minor_segments=20,
            major_radius=maj_r,
            minor_radius=min_r,
            location=(0, 0, 1.95),
        )
        obj = bpy.context.active_object
        obj.name = name
        bpy.ops.object.shade_smooth()
        obj.data.materials.append(mat)
        rings.append(obj)

    # 8 orbiting micro-spheres (4 amber, 4 cyan)
    orbiters = []
    for idx in range(8):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.11, location=(2.2, 0, 1.95))
        orb = bpy.context.active_object
        orb.name = f"Orbiter_{idx + 1}"
        bpy.ops.object.shade_smooth()
        orb.data.materials.append(amber_emit if idx % 2 == 0 else cyan_emit)
        orbiters.append(orb)

    # Subtle background architectural columns for parallax depth
    for idx in range(6):
        ang = (idx / 6.0) * math.pi * 2.0 + 0.35
        x = math.cos(ang) * 7.8
        y = math.sin(ang) * 7.8
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.22, depth=8.0, location=(x, y, 4.0))
        col = bpy.context.active_object
        col.name = f"BackColumn_{idx + 1}"
        bpy.ops.object.shade_smooth()
        col.data.materials.append(dark_metal)

    # 3-point cinema area lighting
    def add_area(name: str, loc: tuple[float, float, float], rot_deg: tuple[float, float, float], energy: float, size: float, color: tuple[float, float, float]) -> None:
        bpy.ops.object.light_add(type="AREA", location=loc)
        lt = bpy.context.active_object
        lt.name = name
        lt.data.energy = energy
        lt.data.size = size
        lt.data.color = color
        lt.rotation_euler = tuple(math.radians(a) for a in rot_deg)

    add_area("KeyLight_Amber", (4.8, -4.0, 5.6), (50, 0, 42), 750.0, 3.2, (1.0, 0.88, 0.72))
    add_area("RimLight_Cyan", (-4.8, 3.8, 4.2), (62, 0, -132), 620.0, 2.8, (0.35, 0.75, 1.0))
    add_area("FillLight_Soft", (0.0, -5.8, 3.4), (72, 0, 0), 180.0, 4.5, (0.85, 0.9, 1.0))

    # Orbit camera aimed at (0, 0, 1.95) with subtle DOF
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0, 0, 1.95))
    target = bpy.context.active_object
    target.name = "CameraTarget"

    bpy.ops.object.camera_add(location=(0.0, -6.2, 2.8))
    cam = bpy.context.active_object
    cam.name = "MainCamera"
    cam.data.lens = 45
    cam.data.dof.use_dof = True
    cam.data.dof.focus_object = target
    cam.data.dof.aperture_fstop = 4.0
    track = cam.constraints.new(type="TRACK_TO")
    track.target = target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    scene.camera = cam

    # Animate all elements smoothly + pulse on 120 BPM beat (every 15 frames @ 30fps)
    beat_frames = max(1, args.fps // 2)
    for f in range(1, args.frames + 1):
        t = (f - 1) / max(args.fps, 1)
        progress = t / max(args.frames / args.fps, 1e-3)
        beat_phase = ((f - 1) % beat_frames) / beat_frames
        pulse = 1.0 + 0.25 * math.exp(-beat_phase * 7.5)

        kernel.scale = (pulse, pulse, pulse)
        kernel.rotation_euler = (t * 1.1, t * 1.6, 0.0)
        kernel.keyframe_insert(data_path="scale", frame=f)
        kernel.keyframe_insert(data_path="rotation_euler", frame=f)

        rings[0].rotation_euler = (math.radians(22) + t * 0.9, t * 0.55, 0.0)
        rings[1].rotation_euler = (-t * 1.25, math.radians(60) + t * 0.85, t * 0.35)
        rings[2].rotation_euler = (t * 1.75, -t * 1.4, math.radians(35))
        for ring in rings:
            ring.keyframe_insert(data_path="rotation_euler", frame=f)

        for idx, orb in enumerate(orbiters):
            base_ang = (idx / len(orbiters)) * math.pi * 2.0
            ang = base_ang + t * 1.8 * (1 if idx % 2 == 0 else -1)
            rad = 2.05 + 0.16 * math.sin(t * 4.0 + idx)
            z = 1.95 + 0.65 * math.sin(ang * 2.0 + idx * 0.5)
            orb.location = (math.cos(ang) * rad, math.sin(ang) * rad, z)
            s = 0.9 + 0.3 * math.exp(-beat_phase * 8.0)
            orb.scale = (s, s, s)
            orb.keyframe_insert(data_path="location", frame=f)
            orb.keyframe_insert(data_path="scale", frame=f)

        cam_ang = -math.pi * 0.5 + (progress - 0.5) * 0.85
        cam.location = (math.cos(cam_ang) * 6.2, math.sin(cam_ang) * 6.2, 2.75 + 0.35 * math.sin(progress * math.pi))
        cam.keyframe_insert(data_path="location", frame=f)

    # Optional sound strip packed inside .blend VSE (keep 3D render active)
    if args.audio:
        audio_path = Path(args.audio).resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        if not scene.sequence_editor:
            scene.sequence_editor_create()
        strips = (
            scene.sequence_editor.strips
            if hasattr(scene.sequence_editor, "strips")
            else scene.sequence_editor.sequences
        )
        strips.new_sound(name=audio_path.name, filepath=str(audio_path), channel=1, frame_start=1)
        scene.render.use_sequencer = False
        bpy.ops.file.pack_all()

    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path))
    print(f"[cloudrenderkit] Saved detailed smoke test: {out_path} ({args.frames}f @ {args.fps}fps, {args.width}x{args.height}, {args.samples} samples)")


def main() -> int:
    _build_scene(_parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
