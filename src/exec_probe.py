"""Run a generated script inside Blender (-b --factory-startup) and print one JSON line: <tag> {...}.
Used by run_agent.py's run_blender tool. Usage: Blender -b --factory-startup -P exec_probe.py -- <script.py> <tag>"""
import sys, json, runpy, traceback, bpy
from mathutils import Vector

path, tag = sys.argv[sys.argv.index("--") + 1:][:2]
del sys.argv[1:]  # keep the tag away from the script
res = {"status": "OK", "n_meshes": 0, "n_verts": 0, "n_faces": 0, "total_area": 0.0, "bbox": [0.0, 0.0, 0.0], "error": ""}
def clear_scene():  # same as export_glb.py's _clear_scene, so both judges start from an empty scene
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    for col in (bpy.data.meshes, bpy.data.curves, bpy.data.cameras,
                bpy.data.lights, bpy.data.materials, bpy.data.node_groups):
        for item in list(col):
            col.remove(item)
    bpy.context.scene.cursor.location = (0, 0, 0)


clear_scene()
try:
    runpy.run_path(path, run_name="__main__")
except BaseException:
    res["status"] = "ERR_EXEC"
    tb = traceback.format_exc().strip().splitlines()
    res["error"] = "\n".join(l for l in tb if "exec_probe.py" not in l and "runpy" not in l and "frozen" not in l)[-1500:]
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
res["n_meshes"] = len(meshes)
res["n_verts"] = sum(len(o.data.vertices) for o in meshes)
res["n_faces"] = sum(len(o.data.polygons) for o in meshes)
res["total_area"] = round(sum(p.area for o in meshes for p in o.data.polygons), 6)
pts = [o.matrix_world @ Vector(c) for o in meshes if len(o.data.vertices) > 0 for c in o.bound_box]
if pts:
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    res["bbox"] = [round(hi[i] - lo[i], 4) for i in range(3)]
if res["status"] == "OK":
    min_area = 1e-4 * max(1.0, sum(d * d for d in res["bbox"]))
    if not meshes or res["n_verts"] == 0:
        res["status"] = "ERR_NO_MESH"
        res["error"] = f"Scene has {res['n_meshes']} mesh object(s) but 0 vertices. Create real 3D geometry."
    elif res["n_faces"] == 0 or res["total_area"] <= min_area:
        res["status"] = "ERR_DEGENERATE"
        res["error"] = (
            f"Degenerate mesh: n_verts={res['n_verts']}, n_faces={res['n_faces']}, total_area={res['total_area']}, "
            f"bbox={res['bbox']}. Faces are missing or collapsed to zero area. "
            "Use bmesh.ops.create_cube/create_cone/create_uvsphere or modifiers instead of manual bm.faces.new indexing."
        )
print(f"\n{tag} " + json.dumps(res))
