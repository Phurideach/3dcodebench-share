"""Generate an API member index from the Blender we actually run (our environment), mechanically, with no knowledge of our failures.
Run: Blender -b --factory-startup -P gen_api_index.py -- <out.txt>
Scope rule (fixed in advance, from the system prompt's allowed Blender modules bpy, bmesh, mathutils):
  * bmesh: every class in bmesh.types, function names of bmesh.ops, bmesh.utils, bmesh.geometry
  * mathutils: every class
  * bpy: RNA types reachable from bpy.context and bpy.data within DEPTH steps (properties + functions, names only)
Output is names only (no prose, no examples, no advice)."""
import sys, inspect, json, bpy, bmesh, mathutils
out = sys.argv[sys.argv.index("--") + 1]
DEPTH = 2
INCLUDE_BPY = "--no-bpy" not in sys.argv  # bpy part is ~100k chars: too big to put in a prompt
DOCS_JSON = "--docs-json" in sys.argv  # emit structured JSON with built-in docstrings & RNA signatures for lookup_api tool
lines = ["# Blender %s Python API member index (names only, generated from the installed Blender)\n" % bpy.app.version_string]


def clean_doc(obj, limit=600):
    d = inspect.cleandoc(getattr(obj, "__doc__", None) or "").strip()
    return d[:limit] + ("..." if len(d) > limit else "")


def members(cls):
    names = [n for n in dir(cls) if not n.startswith("_")]
    meth = [n for n in names if callable(getattr(cls, n, None))]
    attr = [n for n in names if n not in meth]
    return meth, attr


if DOCS_JSON:
    entries = []
    # 1. bmesh.types + mathutils classes and their methods' built-in docstrings
    for mod in (bmesh.types, mathutils):
        for n, c in sorted(inspect.getmembers(mod, inspect.isclass)):
            m, a = members(c)
            cdoc = clean_doc(c, 400)
            body = f"{mod.__name__}.{n}\n" + (f"{cdoc}\n" if cdoc else "") + f"methods: [{', '.join(m)}]\nattrs: [{', '.join(a)}]"
            entries.append({"key": n, "fqn": f"{mod.__name__}.{n}", "body": body})
            for mn in m:
                mdoc = clean_doc(getattr(c, mn, None), 500)
                if mdoc:
                    entries.append({"key": f"{n}.{mn}", "fqn": f"{mod.__name__}.{n}.{mn}", "body": f"{mod.__name__}.{n}.{mn}\n{mdoc}"})
    # 2. bmesh.ops / bmesh.utils / bmesh.geometry functions
    for mod in (bmesh.ops, bmesh.utils, bmesh.geometry):
        fns = sorted(n for n in dir(mod) if not n.startswith("_") and callable(getattr(mod, n)))
        entries.append({"key": mod.__name__, "fqn": mod.__name__, "body": f"{mod.__name__} functions: {', '.join(fns)}"})
        for fn in fns:
            fdoc = clean_doc(getattr(mod, fn, None), 500)
            if fdoc:
                entries.append({"key": f"{mod.__name__}.{fn}", "fqn": f"{mod.__name__}.{fn}", "body": f"{mod.__name__}.{fn}\n{fdoc}"})
    # 3. bpy RNA types reachable from bpy.context / bpy.data (depth 2) with function signatures
    seen, frontier = {}, [bpy.types.Context.bl_rna, bpy.types.BlendData.bl_rna]
    for depth in range(DEPTH + 1):
        nxt = []
        for s in frontier:
            if s.identifier in seen: continue
            props = [p for p in s.properties if p.identifier != "rna_type"]
            funcs = list(s.functions)
            seen[s.identifier] = (s, props, funcs)
            for p in props:
                fx = getattr(p, "fixed_type", None)
                if fx is not None: nxt.append(fx)
        frontier = nxt
    for ident in sorted(seen):
        s, props, funcs = seen[ident]
        fnames = [f.identifier for f in funcs]
        desc = (s.description or "").strip()[:250]
        body = f"bpy.types.{ident}" + (f": {desc}" if desc else "") + f"\nprops: [{', '.join(p.identifier for p in props)}]\nfuncs: [{', '.join(fnames)}]"
        entries.append({"key": ident, "fqn": f"bpy.types.{ident}", "body": body})
        for f in funcs:
            params = ", ".join(f"{p.identifier}: {p.type}" for p in f.parameters if not p.is_output)
            fdesc = (f.description or "").strip()[:250]
            entries.append({"key": f"{ident}.{f.identifier}", "fqn": f"bpy.types.{ident}.{f.identifier}",
                            "body": f"bpy.types.{ident}.{f.identifier}({params})" + (f"\n{fdesc}" if fdesc else "")})
    # 4. bpy.ops (mesh, object, curve) operator signatures from RNA
    for sub in ("mesh", "object", "curve"):
        mod = getattr(bpy.ops, sub, None)
        if mod is None: continue
        for op_name in sorted(dir(mod)):
            if op_name.startswith("_"): continue
            try:
                rna = getattr(mod, op_name).get_rna_type()
                params = ", ".join(f"{p.identifier}: {p.type}" for p in rna.properties if p.identifier != "rna_type")
                desc = (rna.description or "").strip()[:200]
                entries.append({"key": f"bpy.ops.{sub}.{op_name}", "fqn": f"bpy.ops.{sub}.{op_name}",
                                "body": f"bpy.ops.{sub}.{op_name}({params})" + (f"\n{desc}" if desc else "")})
            except Exception:
                continue
    # 5. All instantiable ShaderNode* types with exact input/output socket names and types
    tmp_mat = bpy.data.materials.new("_api_index_tmp"); tmp_mat.use_nodes = True
    tmp_nodes = tmp_mat.node_tree.nodes
    def fmt_sock(s):
        st = s.type
        if st == "RGBA": return f"'{s.name}': RGBA(4-tuple)"
        if st == "VECTOR": return f"'{s.name}': VECTOR(3-tuple)"
        if st == "VALUE": return f"'{s.name}': FLOAT"
        return f"'{s.name}': {st}"
    for name in sorted(dir(bpy.types)):
        if not name.startswith("ShaderNode") or name in ("ShaderNode", "ShaderNodeTree", "ShaderNodeCustomGroup", "ShaderNodeGroup"):
            continue
        try:
            n = tmp_nodes.new(name)
            ins = ", ".join(fmt_sock(s) for s in n.inputs)
            outs = ", ".join(fmt_sock(s) for s in n.outputs)
            entries.append({"key": name, "fqn": f"bpy.types.{name}",
                            "body": f"bpy.types.{name}\ninputs: [{ins}]\noutputs: [{outs}]"})
            tmp_nodes.remove(n)
        except Exception:
            continue
    bpy.data.materials.remove(tmp_mat)
    json.dump({"blender_version": bpy.app.version_string, "entries": entries}, open(out, "w"))
    print("WROTE_DOCS_JSON", out, len(entries), "entries")
    sys.exit(0)

lines.append("## bmesh.types")
for n, c in sorted(inspect.getmembers(bmesh.types, inspect.isclass)):
    m, a = members(c); lines.append(f"{n}: methods[{', '.join(m)}] attrs[{', '.join(a)}]")
for mod in (bmesh.ops, bmesh.utils, bmesh.geometry):
    lines.append(f"## {mod.__name__} functions"); lines.append(", ".join(sorted(n for n in dir(mod) if not n.startswith("_") and callable(getattr(mod, n)))))
lines.append("## mathutils")
for n, c in sorted(inspect.getmembers(mathutils, inspect.isclass)):
    m, a = members(c); lines.append(f"{n}: methods[{', '.join(m)}] attrs[{', '.join(a)}]")

if INCLUDE_BPY:
    lines.append("## bpy RNA types reachable from bpy.context / bpy.data (depth %d)" % DEPTH)
    seen, frontier = {}, [bpy.types.Context.bl_rna, bpy.types.BlendData.bl_rna]
    for depth in range(DEPTH + 1):
        nxt = []
        for s in frontier:
            if s.identifier in seen: continue
            props = [p for p in s.properties if p.identifier != "rna_type"]
            funcs = [f.identifier for f in s.functions]
            seen[s.identifier] = (props, funcs)
            for p in props:
                fx = getattr(p, "fixed_type", None)
                if fx is not None: nxt.append(fx)
        frontier = nxt
    for ident in sorted(seen):
        props, funcs = seen[ident]
        lines.append(f"{ident}: props[{', '.join(p.identifier for p in props)}] funcs[{', '.join(funcs)}]")
open(out, "w").write("\n".join(lines) + "\n")
print("WROTE", out, len("\n".join(lines)), "chars")
