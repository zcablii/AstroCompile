#!/usr/bin/env python3
"""Prepare, normalize, PBR-upgrade, and web-optimize official NASA 3D rover GLBs.

Run inside Blender 4.2 LTS headless:
  $ASTROCOMPILE_BLENDER_BIN -b --factory-startup \
      --python scripts/prepare_rover_assets.py

Outputs under data/assets_3d/:
  - Perseverance.glb & web/Perseverance.glb  (NASA-3D-Resources, mast deployed frame 120)
  - Curiosity.glb    & web/Curiosity.glb     (NASA-3D-Resources Dirty.blend -> Principled PBR)
  - VIPER.glb        & web/VIPER.glb         (NASA/Chrono exact 17-part CAD assembly + Kapton/Solar/Ti PBR)
  - Ingenuity.glb    & web/Ingenuity.glb     (NASA-3D-Resources Mars Helicopter)
  - assets_manifest.json                     (exact dims, axes, SHA-256, provenance)

Coordinate Convention (uniform across ALL 4 models):
  - Blender Z-up: Forward = +Y, Right = +X, Up = +Z, wheel/foot contact grounded at Z = 0.000 m.
  - glTF 2.0 Y-up (Three.js GLTFLoader): Forward = -Z, Right = +X, Up = +Y, grounded at Y = 0.000 m.
  - Uncompressed standard glTF 2.0 binary (.glb, Draco disabled) for universal trimesh/Three.js/Blender loading.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import time
import bpy
import bmesh
import mathutils

ROOT = pathlib.Path(os.environ.get("ASTROCOMPILE_ROOT", str(pathlib.Path(__file__).resolve().parents[1]))).resolve()
OUT_DIR = ROOT / "data" / "assets_3d"
RAW_DIR = OUT_DIR / "raw"
WEB_DIR = OUT_DIR / "web"
VIPER_OBJ_DIR = pathlib.Path(os.environ.get("CHRONO_DATA_DIR", str(pathlib.Path(os.environ.get("CONDA_PREFIX", ".")) / "share" / "chrono" / "data"))) / "robot" / "viper" / "obj"
VIPER_PARTS_JSON = pathlib.Path(os.environ.get("ASTROCOMPILE_CACHE_DIR", str(ROOT / ".cache"))) / "tmp" / "viper_parts.json"


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def world_bounds(objs: list[bpy.types.Object]) -> tuple[list[float], list[float]]:
    mn = [1e9, 1e9, 1e9]
    mx = [-1e9, -1e9, -1e9]
    for o in objs:
        if o.type != "MESH" or len(o.data.vertices) == 0:
            continue
        mw = o.matrix_world
        for v in o.data.vertices:
            w = mw @ v.co
            for k in range(3):
                if w[k] < mn[k]:
                    mn[k] = w[k]
                if w[k] > mx[k]:
                    mx[k] = w[k]
    return mn, mx


def bake_evaluated_meshes(exclude_fn=None) -> list[bpy.types.Object]:
    """Freeze all evaluated/animated/armature meshes into clean static world-space objects."""
    deps = bpy.context.evaluated_depsgraph_get()
    baked: list[bpy.types.Object] = []
    orig_meshes = [o for o in list(bpy.data.objects) if o.type == "MESH"]

    for o in orig_meshes:
        if exclude_fn and exclude_fn(o):
            continue
        if o.hide_render:
            continue
        eo = o.evaluated_get(deps)
        me = bpy.data.meshes.new_from_object(eo, preserve_all_data_layers=True, depsgraph=deps)
        if len(me.vertices) == 0:
            bpy.data.meshes.remove(me)
            continue
        me.transform(eo.matrix_world)
        new_obj = bpy.data.objects.new(f"{o.name}_baked", me)
        bpy.context.scene.collection.objects.link(new_obj)
        baked.append(new_obj)

    # Remove all original objects/armatures/actions/empties/lights/cameras
    for o in list(bpy.data.objects):
        if o not in baked:
            bpy.data.objects.remove(o, do_unlink=True)
    for a in list(bpy.data.actions):
        bpy.data.actions.remove(a)
    for arm in list(bpy.data.armatures):
        bpy.data.armatures.remove(arm)
    return baked


def normalize_meshes(
    objs: list[bpy.types.Object],
    rot_z_deg: float = 0.0,
    ground_objs: list[bpy.types.Object] | None = None,
    uniform_scale: float = 1.0,
) -> dict:
    """Rotate around Z, apply optional uniform scale, center XY, ground wheel bottom to Z=0."""
    rot_m = mathutils.Matrix.Rotation(math.radians(rot_z_deg), 4, "Z")
    scale_m = mathutils.Matrix.Scale(uniform_scale, 4)
    xf = scale_m @ rot_m
    for o in objs:
        o.data.transform(xf)
        o.matrix_world = mathutils.Matrix.Identity(4)

    ref_objs = ground_objs if ground_objs else objs
    ref_mn, ref_mx = world_bounds(ref_objs)
    all_mn, all_mx = world_bounds(objs)
    cx = 0.5 * (ref_mn[0] + ref_mx[0])
    cy = 0.5 * (ref_mn[1] + ref_mx[1])
    cz = ref_mn[2]  # exact wheel/foot bottom -> Z=0

    shift = mathutils.Matrix.Translation((-cx, -cy, -cz))
    for o in objs:
        o.data.transform(shift)
        o.data.update()

    mn, mx = world_bounds(objs)
    ext = [mx[i] - mn[i] for i in range(3)]
    verts = sum(len(o.data.vertices) for o in objs)
    faces = sum(len(o.data.polygons) for o in objs)
    return {
        "meshes": len(objs),
        "vertices": verts,
        "faces": faces,
        "blender_bounds_min_m": [round(x, 4) for x in mn],
        "blender_bounds_max_m": [round(x, 4) for x in mx],
        "extents_xyz_m": [round(x, 4) for x in ext],
    }


def export_glb(path: pathlib.Path, image_format: str = "AUTO", jpeg_quality: int = 85) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(path),
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_animations=False,
        export_lights=False,
        export_cameras=False,
        export_draco_mesh_compression_enable=False,
        export_image_format=image_format,
        export_image_quality=jpeg_quality,
    )


def shrink_for_web(objs: list[bpy.types.Object], max_tex: int = 512, decimate_thresh: int = 2500, decimate_ratio: float = 0.40) -> None:
    # Resize large packed images in-place
    for img in bpy.data.images:
        w, h = img.size[0], img.size[1]
        if w > max_tex or h > max_tex:
            scale = max_tex / float(max(w, h))
            nw = max(32, int(round(w * scale)))
            nh = max(32, int(round(h * scale)))
            img.scale(nw, nh)
            img.pack()

    # Decimate heavy meshes cleanly preserving UVs
    for o in objs:
        if len(o.data.polygons) > decimate_thresh:
            mod = o.modifiers.new(name="WebDecimate", type="DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.ratio = decimate_ratio
            mod.use_collapse_triangulate = True
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.modifier_apply(modifier=mod.name)


# =============================================================================
# 1. PERSEVERANCE (NASA-3D-Resources, Mast Deployed @ Frame 120)
# =============================================================================
def build_perseverance() -> dict:
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(RAW_DIR / "Perseverance_raw.glb"))
    bpy.context.scene.frame_set(120)  # Remote Sensing Mast fully upright (2.23 m), arm stowed!

    def exclude_stray(o: bpy.types.Object) -> bool:
        return o.name in ("Cube", "Icosphere")

    objs = bake_evaluated_meshes(exclude_fn=exclude_stray)
    wheel_objs = [o for o in objs if "wheel" in o.name.lower()]
    # Raw Perseverance faces -Y (front hazcams at -Y, RTG at +Y) -> rotate 180 deg around Z so forward = +Y
    full_stats = normalize_meshes(objs, rot_z_deg=180.0, ground_objs=wheel_objs)

    full_path = OUT_DIR / "Perseverance.glb"
    export_glb(full_path, image_format="AUTO", jpeg_quality=90)

    # Create <=5 MB web version
    shrink_for_web(objs, max_tex=512, decimate_thresh=1800, decimate_ratio=0.28)
    web_path = WEB_DIR / "Perseverance.glb"
    export_glb(web_path, image_format="JPEG", jpeg_quality=80)
    web_stats = {
        "vertices": sum(len(o.data.vertices) for o in objs),
        "faces": sum(len(o.data.polygons) for o in objs),
    }
    return {
        "name": "Perseverance",
        "mission": "NASA Mars 2020 Perseverance Rover (Mast Deployed)",
        "source_url": "https://github.com/nasa/NASA-3D-Resources/tree/master/3D%20Models/Mars%202020%20Perseverance%20Rover",
        "license": "NASA Public Domain (US Government Work)",
        "full_path": str(full_path),
        "web_path": str(web_path),
        "full_bytes": full_path.stat().st_size,
        "web_bytes": web_path.stat().st_size,
        "full_stats": full_stats,
        "web_stats": web_stats,
    }


# =============================================================================
# 2. CURIOSITY (NASA-3D-Resources Dirty.blend -> Principled PBR)
# =============================================================================
def upgrade_curiosity_materials() -> None:
    """Convert Curiosity_dirty.blend legacy BSDF_DIFFUSE shaders to glTF-compatible Principled BSDF."""
    tex03_normal = bpy.data.images.get("tex_03_n.png")
    for mat in bpy.data.materials:
        mat.use_nodes = True
        nt = mat.node_tree
        # Find any existing image texture node
        img_found = None
        for n in nt.nodes:
            if n.type == "TEX_IMAGE" and n.image is not None:
                img_found = n.image
                break
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        ml = mat.name.lower()
        if "wheel" in ml:
            bsdf.inputs["Metallic"].default_value = 0.65
            bsdf.inputs["Roughness"].default_value = 0.48
        elif "tex_03a" in ml:
            bsdf.inputs["Metallic"].default_value = 0.72
            bsdf.inputs["Roughness"].default_value = 0.35
        elif "base_gray" in ml or "parts_ao" in ml:
            bsdf.inputs["Base Color"].default_value = (0.48, 0.46, 0.44, 1.0)
            bsdf.inputs["Metallic"].default_value = 0.55
            bsdf.inputs["Roughness"].default_value = 0.45
        else:
            bsdf.inputs["Metallic"].default_value = 0.30
            bsdf.inputs["Roughness"].default_value = 0.52

        if img_found is not None:
            tex_node = nt.nodes.new("ShaderNodeTexImage")
            tex_node.image = img_found
            nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])

        if tex03_normal is not None and ("tex_03" in ml or "wheel" in ml):
            tex03_normal.colorspace_settings.name = "Non-Color"
            n_img = nt.nodes.new("ShaderNodeTexImage")
            n_img.image = tex03_normal
            nmap = nt.nodes.new("ShaderNodeNormalMap")
            nmap.inputs["Strength"].default_value = 0.7
            nt.links.new(n_img.outputs["Color"], nmap.inputs["Color"])
            nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])


def build_curiosity() -> dict:
    bpy.ops.wm.open_mainfile(filepath=str(RAW_DIR / "Curiosity_dirty.blend"))
    upgrade_curiosity_materials()

    def exclude_rig_helpers(o: bpy.types.Object) -> bool:
        n = o.name
        if n.endswith("_p") or n == "_root_p":
            return True
        # Exclude tiny 3cm camera-gizmo boxes at origin
        pts = [o.matrix_world @ mathutils.Vector(c) for c in o.bound_box]
        ext = [max(p[i] for p in pts) - min(p[i] for p in pts) for i in range(3)]
        if max(ext) < 0.04 and abs(pts[0].z) < 0.05:
            return True
        return False

    objs = bake_evaluated_meshes(exclude_fn=exclude_rig_helpers)
    wheel_objs = [o for o in objs if o.name.lower().startswith("wheel_")]
    # Raw Curiosity faces -Y (HazCam front & arm at -Y, RTG at +Y) -> rotate 180 deg around Z so forward = +Y
    full_stats = normalize_meshes(objs, rot_z_deg=180.0, ground_objs=wheel_objs)

    full_path = OUT_DIR / "Curiosity.glb"
    export_glb(full_path, image_format="AUTO", jpeg_quality=90)

    shrink_for_web(objs, max_tex=512, decimate_thresh=2000, decimate_ratio=0.55)
    web_path = WEB_DIR / "Curiosity.glb"
    export_glb(web_path, image_format="JPEG", jpeg_quality=80)
    web_stats = {
        "vertices": sum(len(o.data.vertices) for o in objs),
        "faces": sum(len(o.data.polygons) for o in objs),
    }
    return {
        "name": "Curiosity",
        "mission": "NASA Mars Science Laboratory (MSL) Curiosity Rover (Weathered)",
        "source_url": "https://github.com/nasa/NASA-3D-Resources/tree/master/3D%20Models/Curiosity%20Rover%20(MSL)",
        "license": "NASA Public Domain (US Government Work)",
        "full_path": str(full_path),
        "web_path": str(web_path),
        "full_bytes": full_path.stat().st_size,
        "web_bytes": web_path.stat().st_size,
        "full_stats": full_stats,
        "web_stats": web_stats,
    }


# =============================================================================
# 3. VIPER LUNAR ROVER (NASA Ames / Chrono Exact 17-Part CAD Assembly + PBR)
# =============================================================================
def make_pbr_mat(name: str, rgba: tuple[float, float, float, float], metallic: float, roughness: float) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def build_viper() -> dict:
    clear_scene()
    parts = json.loads(VIPER_PARTS_JSON.read_text(encoding="utf-8"))

    # Authentic NASA VIPER lunar spacecraft PBR materials
    mat_kapton_gold = make_pbr_mat("VIPER_Kapton_Gold_MLI", (0.84, 0.62, 0.14, 1.0), metallic=0.88, roughness=0.32)
    mat_solar_array = make_pbr_mat("VIPER_Solar_Array", (0.04, 0.08, 0.17, 1.0), metallic=0.35, roughness=0.16)
    mat_white_thermal = make_pbr_mat("VIPER_White_Thermal_Al", (0.85, 0.87, 0.90, 1.0), metallic=0.45, roughness=0.30)
    mat_alum_strut = make_pbr_mat("VIPER_Machined_Aluminum", (0.72, 0.75, 0.79, 1.0), metallic=0.86, roughness=0.28)
    mat_ti_wheel = make_pbr_mat("VIPER_Titanium_Grouser_Wheel", (0.34, 0.36, 0.39, 1.0), metallic=0.82, roughness=0.42)
    mat_optics_dark = make_pbr_mat("VIPER_Optics_Head", (0.08, 0.09, 0.11, 1.0), metallic=0.60, roughness=0.22)

    objs: list[bpy.types.Object] = []
    wheel_objs: list[bpy.types.Object] = []

    for idx, p in enumerate(parts):
        fn = p.get("filename", "")
        if not fn:
            continue
        base_fn = pathlib.Path(fn).name
        # Use clean manifold NASA grouser wheel (4080 verts) instead of raw 77k unindexed scan
        if base_fn == "viper_wheel.obj":
            obj_path = VIPER_OBJ_DIR / "nasa_viper_wheel.obj"
        else:
            obj_path = VIPER_OBJ_DIR / base_fn
        if not obj_path.is_file():
            raise FileNotFoundError(f"Missing VIPER CAD part: {obj_path}")

        before = set(bpy.data.objects)
        # Preserve exact Chrono local coordinates (forward_axis='Y', up_axis='Z' = identity import!)
        bpy.ops.wm.obj_import(filepath=str(obj_path), forward_axis="Y", up_axis="Z")
        imported = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]

        bpos = mathutils.Vector(p["body_pos"])
        brot = mathutils.Quaternion(p["body_rot"])  # Chrono (e0,e1,e2,e3) == Blender (w,x,y,z)
        lpos = mathutils.Vector(p["local_pos"])
        lrot = mathutils.Quaternion(p["local_rot"])
        mat_body = mathutils.Matrix.Translation(bpos) @ brot.to_matrix().to_4x4()
        mat_local = mathutils.Matrix.Translation(lpos) @ lrot.to_matrix().to_4x4()
        xf = mat_body @ mat_local

        for o in imported:
            o.name = f"viper_{p['body']}_{idx}"
            # Smooth shading for curved parts
            o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
            o.data.transform(xf)
            o.matrix_world = mathutils.Matrix.Identity(4)

            if "chassis" in p["body"]:
                # Assign multi-material zones on NASA VIPER chassis (Kapton MLI deck, side solar arrays, white mast & optics)
                o.data.materials.clear()
                o.data.materials.append(mat_white_thermal)  # 0: mast & structural aluminum
                o.data.materials.append(mat_kapton_gold)    # 1: gold MLI thermal blankets
                o.data.materials.append(mat_solar_array)    # 2: side vertical solar panels
                o.data.materials.append(mat_optics_dark)    # 3: NavCam/headlight optics head
                for poly in o.data.polygons:
                    c = poly.center
                    n = poly.normal
                    # Note: chassis body local before final rot_z has wheels at z~0, deck z in [0.15, 1.05], mast z > 1.05
                    if c.z > 1.85:
                        poly.material_index = 3 if abs(n.x) > 0.55 else 0
                    elif c.z > 1.38:
                        poly.material_index = 0
                    elif 0.32 <= c.z <= 1.28 and (abs(c.y) > 0.68 or abs(c.x) > 0.70) and abs(n.z) < 0.35:
                        poly.material_index = 2
                    elif 0.20 <= c.z <= 1.38:
                        poly.material_index = 1
                    else:
                        poly.material_index = 0
            elif "wheel" in p["body"]:
                o.data.materials.clear()
                o.data.materials.append(mat_ti_wheel)
                wheel_objs.append(o)
            else:
                o.data.materials.clear()
                o.data.materials.append(mat_alum_strut)

            objs.append(o)

    # Chrono VIPER drives forward along +X -> rotate +90 deg around Z so forward = +Y (consistent with Perseverance & Curiosity!)
    full_stats = normalize_meshes(objs, rot_z_deg=90.0, ground_objs=wheel_objs)

    full_path = OUT_DIR / "VIPER.glb"
    export_glb(full_path, image_format="AUTO", jpeg_quality=90)

    # VIPER is pure crisp CAD geometry (already ~1.5 MB uncompressed!) -> mild decimate only if >3.5 MB
    web_path = WEB_DIR / "VIPER.glb"
    if full_path.stat().st_size > 3_500_000:
        shrink_for_web(objs, max_tex=512, decimate_thresh=3000, decimate_ratio=0.55)
    export_glb(web_path, image_format="JPEG", jpeg_quality=85)
    web_stats = {
        "vertices": sum(len(o.data.vertices) for o in objs),
        "faces": sum(len(o.data.polygons) for o in objs),
    }
    return {
        "name": "VIPER",
        "mission": "NASA Volatiles Investigating Polar Exploration Rover (VIPER Lunar South Pole)",
        "source_url": "https://github.com/projectchrono/chrono/tree/main/data/robot/viper (NASA Ames VIPER CAD geometry)",
        "license": "BSD-3-Clause / NASA Public Domain Engineering CAD",
        "full_path": str(full_path),
        "web_path": str(web_path),
        "full_bytes": full_path.stat().st_size,
        "web_bytes": web_path.stat().st_size,
        "full_stats": full_stats,
        "web_stats": web_stats,
    }


# =============================================================================
# 4. INGENUITY MARS HELICOPTER (NASA-3D-Resources, Bonus)
# =============================================================================
def build_ingenuity() -> dict:
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(RAW_DIR / "Ingenuity_raw.glb"))
    objs = bake_evaluated_meshes()
    full_stats = normalize_meshes(objs, rot_z_deg=0.0)

    full_path = OUT_DIR / "Ingenuity.glb"
    export_glb(full_path, image_format="AUTO", jpeg_quality=90)

    shrink_for_web(objs, max_tex=512, decimate_thresh=4000, decimate_ratio=0.65)
    web_path = WEB_DIR / "Ingenuity.glb"
    export_glb(web_path, image_format="JPEG", jpeg_quality=82)
    web_stats = {
        "vertices": sum(len(o.data.vertices) for o in objs),
        "faces": sum(len(o.data.polygons) for o in objs),
    }
    return {
        "name": "Ingenuity",
        "mission": "NASA Mars 2020 Ingenuity Mars Helicopter",
        "source_url": "https://github.com/nasa/NASA-3D-Resources/tree/master/3D%20Models/Ingenuity%20Mars%20Helicopter",
        "license": "NASA Public Domain (US Government Work)",
        "full_path": str(full_path),
        "web_path": str(web_path),
        "full_bytes": full_path.stat().st_size,
        "web_bytes": web_path.stat().st_size,
        "full_stats": full_stats,
        "web_stats": web_stats,
    }


# =============================================================================
# 5. CYCLES OPTIX 4-ROVER VISUAL QA CONTACT SHEET
# =============================================================================
def render_qa_sheet(entries: list[dict], out_png: pathlib.Path) -> None:
    clear_scene()
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")
    scene.cycles.device = "GPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 600
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(out_png)

    # Bright studio ground plane at Z=0 so we can visually verify zero floating / exact wheel grounding!
    bpy.ops.mesh.primitive_plane_add(size=40.0, location=(0.0, 0.0, 0.0))
    plane = bpy.context.active_object
    pmat = make_pbr_mat("StudioFloor", (0.58, 0.42, 0.31, 1.0), metallic=0.0, roughness=0.88)
    plane.data.materials.append(pmat)

    # Nishita sky lighting
    world = bpy.data.worlds.new("QAWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_elevation = math.radians(28)
    sky.sun_rotation = math.radians(135)
    bg.inputs["Strength"].default_value = 0.20
    ow = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], ow.inputs["Surface"])

    # Place all 4 final GLB rovers side-by-side at X = -4.5, -1.2, +2.0, +4.2
    xs = [-4.6, -1.0, 2.2, 4.4]
    for x, ent in zip(xs, entries):
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=ent["full_path"])
        added = [o for o in bpy.data.objects if o not in before and o.parent is None]
        for root_o in added:
            root_o.location.x += x
            # Turn slightly 3/4 toward camera so front (+Y) and side profile are both visible!
            root_o.rotation_euler.z += math.radians(-145)

    # Camera looking at lineup from +Y/+X three-quarter angle
    cam_data = bpy.data.cameras.new("QACam")
    cam_data.lens = 35.0
    cam_obj = bpy.data.objects.new("QACam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_obj.location = (0.0, -11.8, 2.8)
    direction = mathutils.Vector((0.0, 0.0, 1.05)) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    print(f"QA_SHEET_RENDERED {out_png} in {time.perf_counter() - t0:.2f}s")


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DIR.mkdir(parents=True, exist_ok=True)

    entries = [
        build_perseverance(),
        build_curiosity(),
        build_viper(),
        build_ingenuity(),
    ]
    for e in entries:
        e["full_sha256"] = sha256_file(pathlib.Path(e["full_path"]))
        e["web_sha256"] = sha256_file(pathlib.Path(e["web_path"]))
        print(
            f"BUILT {e['name']:13s} | full={e['full_bytes']/1e6:5.2f}MB | web={e['web_bytes']/1e6:5.2f}MB | "
            f"ext={e['full_stats']['extents_xyz_m']} | z_min={e['full_stats']['blender_bounds_min_m'][2]}"
        )

    manifest = {
        "schema_version": "2.0",
        "coordinate_convention": {
            "blender_z_up": {"forward": "+Y", "right": "+X", "up": "+Z", "ground_plane": "Z=0.000m"},
            "gltf_threejs_y_up": {"forward": "-Z", "right": "+X", "up": "+Y", "ground_plane": "Y=0.000m"},
            "draco_compressed": False,
        },
        "assets": entries,
    }
    mpath = OUT_DIR / "assets_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"WROTE {mpath}")

    qa_png = pathlib.Path(os.environ.get("ASTROCOMPILE_CACHE_DIR", str(ROOT / ".cache"))) / "tmp" / "nasa_rovers_qa_sheet.png"
    render_qa_sheet(entries, qa_png)


if __name__ == "__main__":
    main()
