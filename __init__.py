bl_info = {
    "name": "D-Player Tools",
    "author": "ChiakiMK (built with Claude)",
    "version": (2, 7, 1),
    "blender": (2, 93, 0),
    "location": "File > Import/Export, and 3D View > Sidebar (N) > D-Player",
    "description": "D-Player 2.0 stages (.dsz / .dsb, Quake 3 .bsp import), characters (.dcz) and dances (.dsq/.dmp): import and export; stages for D-Player FX (.glb)",
    "category": "Import-Export",
}

import os
import re
import shutil

import bpy
import bmesh
from bpy.props import StringProperty, FloatProperty, BoolProperty, PointerProperty, EnumProperty
from bpy_extras.io_utils import ImportHelper, ExportHelper
from mathutils import Vector

from . import dsz_format
from . import bsp_format
from . import classic_ops

# D-Player: millimetres, +Y up, character faces +Z (toward the default camera).
# Blender:  metres,      +Z up, front view looks along +Y (so "toward camera" = -Y).
MM = 1000.0


def bl_to_dp(co, scale):
    return (co.x * MM * scale, co.z * MM * scale, -co.y * MM * scale)


def dp_to_bl(v, scale):
    return Vector((v[0] / MM / scale, -v[2] / MM / scale, v[1] / MM / scale))


def safe_name(s):
    s = re.sub(r'[^A-Za-z0-9_\-]+', '_', s).strip('_')
    return s or 'stage'


# --------------------------------------------------------------------------- settings
class DPlayerSettings(bpy.types.PropertyGroup):
    dplayer_dir: StringProperty(
        name="D-Player folder",
        description="Your D-Player install folder (the one with D-Player20.exe, Stages, Characters ...)",
        subtype='DIR_PATH',
        default=r"C:\D-Player",
    )
    stage_name: StringProperty(name="Stage name", default="MyStage")
    character_name: StringProperty(name="Character name", default="", description="Folder/file name in Characters (empty = mesh name)")
    dance_name: StringProperty(name="Dance name", default="", description="File name in Sequences (empty = armature name)")
    dance_camera: BoolProperty(name="Include camera work", default=True,
                               description="Save the scene camera's movement with the dance (Camera Pool/<name>.dcp)")
    dance_song: StringProperty(name="Song", default="", subtype='FILE_PATH', description="MP3 to play with the dance (empty = the sound strip in the timeline, if any)")
    selected_only: BoolProperty(name="Selected objects only", default=False)
    scale: FloatProperty(
        name="Scale", default=1.0, min=0.01, max=100.0,
        description="Extra scale applied on export. 1.0 = 1 Blender metre is 1 metre in D-Player",
    )
    max_texture: EnumProperty(
        name="Max texture size",
        items=[('256', '256', ''), ('512', '512', ''), ('1024', '1024', ''), ('2048', '2048', '')],
        default='1024',
        description="Textures are resized to a power of two no bigger than this (old D-Player likes power-of-two textures)",
    )


# --------------------------------------------------------------------------- helpers
def material_image(mat):
    """Return the image used for a material's colour, or None."""
    if mat is None or not mat.use_nodes or not mat.node_tree:
        return None
    nodes = mat.node_tree.nodes
    out = None
    for n in nodes:
        if n.type == 'BSDF_PRINCIPLED':
            inp = n.inputs.get('Base Color')
            if inp and inp.is_linked:
                src = inp.links[0].from_node
                # walk back through simple nodes (mix, hue/sat, etc.)
                seen = 0
                while src and src.type != 'TEX_IMAGE' and seen < 6:
                    nxt = None
                    for i in src.inputs:
                        if i.is_linked:
                            nxt = i.links[0].from_node
                            break
                    src = nxt
                    seen += 1
                if src is not None and src.type == 'TEX_IMAGE' and src.image:
                    return src.image
    for n in nodes:
        if n.type == 'TEX_IMAGE' and n.image:
            out = n.image
            break
    return out


def material_color(mat):
    if mat is None:
        return (0.8, 0.8, 0.8, 1.0)
    if mat.use_nodes and mat.node_tree:
        for n in mat.node_tree.nodes:
            if n.type == 'BSDF_PRINCIPLED':
                c = n.inputs['Base Color'].default_value
                return (c[0], c[1], c[2], 1.0)
    c = mat.diffuse_color
    return (c[0], c[1], c[2], 1.0)


def material_uses_alpha(mat):
    """Does the material really have see-through parts? (Blender 4.2+ reports every material as "HASHED", so the
    blend mode alone says nothing: look at the shader's Alpha.)"""
    if mat is None:
        return False
    if mat.use_nodes and mat.node_tree:
        for nd in mat.node_tree.nodes:
            if nd.type == 'BSDF_PRINCIPLED' and 'Alpha' in nd.inputs:
                a = nd.inputs['Alpha']
                return a.is_linked or a.default_value < 0.999
            if nd.type == 'BSDF_TRANSPARENT':
                return True
        return False
    return getattr(mat, 'blend_method', 'OPAQUE') in ('BLEND', 'CLIP')


def pot(n, cap):
    p = 1
    while p < n and p < cap:
        p *= 2
    return min(p, cap)


def tga_set_rows(path, top_down):
    """Store an uncompressed TGA top row first (top_down) or bottom row first, and say so in its header. iDance hands
    TGA rows to the card as stored: a top-down TGA shows the same way up as a JPG with the same texture coordinates,
    a bottom-up one the other way up (what the stages made with iDance's tools expect)."""
    with open(path, 'rb') as f:
        d = bytearray(f.read())
    if len(d) < 18 or d[2] not in (2, 3) or bool(d[17] & 0x20) == bool(top_down):
        return
    idl = d[0]
    w, h, bpp = d[12] | d[13] << 8, d[14] | d[15] << 8, d[16]
    row = w * (bpp // 8)
    start = 18 + idl + (d[5] | d[6] << 8) * ((d[7] + 7) // 8)
    px = d[start:start + row * h]
    if len(px) < row * h:
        return
    d[start:start + row * h] = b''.join(px[(h - 1 - y) * row:(h - y) * row] for y in range(h))
    d[17] = (d[17] | 0x20) if top_down else (d[17] & ~0x20 & 0xff)
    with open(path, 'wb') as f:
        f.write(d)


def write_texture(mat, image, tex_dir, cap, used_names, top_down_tga=None):
    """Save a power-of-two copy of the material's texture (or a colour swatch). Returns file name."""
    alpha = material_uses_alpha(mat)
    ext = '.tga' if alpha else '.jpg'
    if image is not None:
        base = safe_name(os.path.splitext(image.name)[0])
    else:
        base = safe_name((mat.name if mat else 'default') + '_color')
    name = base + ext
    i = 1
    while name.lower() in used_names:
        name = '%s_%d%s' % (base, i, ext)
        i += 1
    used_names.add(name.lower())
    path = os.path.join(tex_dir, name)

    if image is not None and image.size[0] > 0:
        img = image.copy()
        w, h = img.size
        img.scale(pot(w, cap), pot(h, cap))
    else:
        img = bpy.data.images.new('dp_swatch', 8, 8, alpha=False)
        col = material_color(mat)
        img.pixels[:] = list(col) * 64
    img.filepath_raw = path
    tfmt = 'TARGA' if top_down_tga is None else 'TARGA_RAW'
    img.file_format = tfmt if alpha else 'JPEG'
    try:
        img.save()
    except RuntimeError:
        # fall back to save_render (handles generated / float images)
        scn = bpy.context.scene
        settings = scn.render.image_settings
        old = settings.file_format
        settings.file_format = tfmt if alpha else 'JPEG'
        img.save_render(path, scene=scn)
        settings.file_format = old
    bpy.data.images.remove(img)
    if alpha and top_down_tga is not None:
        try:
            tga_set_rows(path, top_down_tga)
        except Exception as e:
            print('D-Player Tools: tga rows', name, e)
    return name


def write_thumbnail(stage_dir, name, first_tex):
    """64x64 BMP preview D-Player shows in its stage list."""
    path = os.path.join(stage_dir, name + '.bmp')
    img = None
    if first_tex and os.path.exists(first_tex):
        try:
            img = bpy.data.images.load(first_tex, check_existing=False)
            img.scale(64, 64)
        except Exception:
            img = None
    if img is None:
        img = bpy.data.images.new('dp_thumb', 64, 64)
        img.pixels[:] = [0.2, 0.3, 0.6, 1.0] * 64 * 64
    img.filepath_raw = path
    img.file_format = 'BMP'
    img.save()
    bpy.data.images.remove(img)


def collect_meshes(context, selected_only):
    objs = context.selected_objects if selected_only else context.scene.objects
    out = []
    for o in objs:
        if o.type in {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'} and o.visible_get():
            out.append(o)
    return out


def gather_geometry(context, objects, scale):
    """Triangulate evaluated meshes; return verts, uvs, {material_key: (mat, [indices])}."""
    depsgraph = context.evaluated_depsgraph_get()
    verts, uvs = [], []
    vmap = {}
    groups = {}
    order = []
    for obj in objects:
        ev = obj.evaluated_get(depsgraph)
        try:
            mesh = ev.to_mesh()
        except RuntimeError:
            continue
        if mesh is None:
            continue
        mesh.calc_loop_triangles()
        mw = ev.matrix_world
        uv_layer = mesh.uv_layers.active.data if mesh.uv_layers.active else None
        mats = list(ev.material_slots)
        flip = mw.determinant() < 0
        for tri in mesh.loop_triangles:
            mat = mats[tri.material_index].material if tri.material_index < len(mats) else None
            key = mat.name if mat else '__default__'
            if key not in groups:
                groups[key] = (mat, [])
                order.append(key)
            idx_list = groups[key][1]
            loops = list(tri.loops)
            if flip:
                loops = [loops[0], loops[2], loops[1]]
            for li in loops:
                vi = mesh.loops[li].vertex_index
                co = bl_to_dp(mw @ mesh.vertices[vi].co, scale)
                uv = tuple(uv_layer[li].uv) if uv_layer else (0.0, 0.0)
                k = (round(co[0]), round(co[1]), round(co[2]), round(uv[0], 5), round(uv[1], 5))
                if k not in vmap:
                    vmap[k] = len(verts)
                    verts.append(co)
                    uvs.append(uv)
                idx_list.append(vmap[k])
        ev.to_mesh_clear()
    return verts, uvs, [(k, groups[k][0], groups[k][1]) for k in order]


# --------------------------------------------------------------------------- export .dsz
def export_dsz(context, stage_dir, name, selected_only, scale, cap, report):
    objects = collect_meshes(context, selected_only)
    if not objects:
        report({'ERROR'}, "Nothing to export - no visible mesh objects")
        return False
    verts, uvs, groups = gather_geometry(context, objects, scale)
    if not verts:
        report({'ERROR'}, "The meshes have no faces")
        return False
    if len(verts) > 65535:
        report({'ERROR'}, "Too many vertices (%d). D-Player allows 65,535 - decimate or simplify the stage" % len(verts))
        return False
    big = max(max(abs(c) for c in v) for v in verts)
    if big > 32767:
        report({'WARNING'}, "Stage is bigger than D-Player allows (about 32 m from the centre); parts were clamped. Lower the Scale")

    os.makedirs(stage_dir, exist_ok=True)
    tex_folder = name + '_tex'
    tex_dir = os.path.join(stage_dir, tex_folder)
    os.makedirs(tex_dir, exist_ok=True)
    used = set()
    materials = []
    first_tex = None
    for key, mat, idx in groups:
        if len(idx) // 3 > 65535:
            report({'ERROR'}, "Material %s has too many triangles; split it into two materials" % key)
            return False
        fname = write_texture(mat, material_image(mat), tex_dir, cap, used)
        if first_tex is None:
            first_tex = os.path.join(tex_dir, fname)
        materials.append(('./%s/%s' % (tex_folder, fname), idx))
    if len(materials) > 255:
        report({'ERROR'}, "Too many materials (max 255)")
        return False
    dsz_format.save(os.path.join(stage_dir, name + '.dsz'), verts, uvs, materials)
    write_thumbnail(stage_dir, name, first_tex)
    tris = sum(len(i) for _, i in materials) // 3
    report({'INFO'}, "Exported %s: %d triangles, %d materials -> %s" % (name, tris, len(materials), stage_dir))
    return True


class DPLAYER_OT_export_dsz(bpy.types.Operator, ExportHelper):
    """Export the scene as a D-Player 2.0 stage (.dsz + textures)"""
    bl_idname = "export_scene.dplayer_dsz"
    bl_label = "Export D-Player Stage (.dsz)"
    filename_ext = ".dsz"
    filter_glob: StringProperty(default="*.dsz", options={'HIDDEN'})
    selected_only: BoolProperty(name="Selected only", default=False)
    scale: FloatProperty(name="Scale", default=1.0, min=0.01, max=100)
    max_texture: EnumProperty(name="Max texture size",
                              items=[('256', '256', ''), ('512', '512', ''), ('1024', '1024', ''), ('2048', '2048', '')],
                              default='1024')

    def execute(self, context):
        name = safe_name(os.path.splitext(os.path.basename(self.filepath))[0])
        stage_dir = os.path.dirname(self.filepath)
        ok = export_dsz(context, stage_dir, name, self.selected_only, self.scale, int(self.max_texture), self.report)
        return {'FINISHED'} if ok else {'CANCELLED'}


# --------------------------------------------------------------------------- separate parts of a stage
def _components(bm):
    """Groups of faces that touch each other (share a vertex, or sit on the same spot: stages repeat a vertex
    wherever its texture coordinates change)."""
    key = lambda v: (round(v.co.x, 4), round(v.co.y, 4), round(v.co.z, 4))
    parent = {}
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a
    for v in bm.verts:
        parent[key(v)] = key(v)
    for f in bm.faces:
        ks = [key(v) for v in f.verts]
        for k in ks[1:]:
            union(ks[0], k)
    groups = {}
    for f in bm.faces:
        groups.setdefault(find(key(f.verts[0])), []).append(f)
    return list(groups.values())


def separate_stage(context, obj, mode='PARTS', max_parts=400):
    """Split an imported stage into separate objects you can move, hide or delete one by one: every piece that does
    not touch the rest ('PARTS', e.g. a speaker, a light rig, a floor) or one object per texture ('MATERIAL').
    Each part keeps its own centre as its origin; all of them hang under an empty with the stage's name, so the
    whole stage still moves together. Export puts them back into one stage (positions included)."""
    if obj is None or obj.type != 'MESH':
        return []
    src = bmesh.new(); src.from_mesh(obj.data)
    src.faces.ensure_lookup_table()
    uv_src = list(src.loops.layers.uv.items())          # every UV layer: the textures AND the lightmaps
    col_src = list(src.loops.layers.color.items())
    if mode == 'PARTS':
        groups = _components(src)
        if len(groups) > max_parts:
            mode = 'MATERIAL'
    if mode == 'MATERIAL':
        by = {}
        for f in src.faces:
            by.setdefault(f.material_index, []).append(f)
        groups = list(by.values())
    if len(groups) < 2:
        src.free()
        return [obj]
    mats = list(obj.data.materials)
    root = bpy.data.objects.new(obj.name, None)
    root.empty_display_type = 'PLAIN_AXES'
    for c in obj.users_collection:
        c.objects.link(root)
    context.view_layer.update()
    root.location, root.rotation_euler, root.scale = obj.location.copy(), obj.rotation_euler.copy(), obj.scale.copy()
    root.rotation_mode = obj.rotation_mode
    for k in obj.keys():
        root[k] = obj[k]
    # biggest first, named after the texture most of the part uses
    groups.sort(key=lambda g: -len(g))
    parts, names = [], {}
    for g in groups:
        used = {}
        for f in g:
            used[f.material_index] = used.get(f.material_index, 0) + len(f.verts)
        mi = max(used, key=used.get)
        base = (mats[mi].name if mi < len(mats) and mats[mi] else 'part')
        names[base] = names.get(base, 0) + 1
        pname = '%s_%s_%d' % (obj.name, base, names[base])
        # the part's centre: middle of its bounding box
        cos = [v.co for f in g for v in f.verts]
        lo = Vector((min(c.x for c in cos), min(c.y for c in cos), min(c.z for c in cos)))
        hi = Vector((max(c.x for c in cos), max(c.y for c in cos), max(c.z for c in cos)))
        mid = (lo + hi) / 2
        bm = bmesh.new()
        uvs = [(bm.loops.layers.uv.new(n), l) for n, l in uv_src]
        cols = [(bm.loops.layers.color.new(n), l) for n, l in col_src]
        vmap = {}
        for f in g:
            vs = []
            for v in f.verts:
                nv = vmap.get(v.index)
                if nv is None:
                    nv = vmap[v.index] = bm.verts.new(v.co - mid)
                vs.append(nv)
            try:
                nf = bm.faces.new(vs)
            except ValueError:
                nf = bm.faces.new([bm.verts.new(x.co) for x in vs])
            nf.material_index = f.material_index
            nf.smooth = f.smooth
            for la, lb in zip(f.loops, nf.loops):
                for dst, srcl in uvs:
                    lb[dst].uv = la[srcl].uv
                for dst, srcl in cols:
                    lb[dst] = la[srcl]
        me = bpy.data.meshes.new(pname)
        bm.to_mesh(me); bm.free()
        if obj.data.uv_layers.active and obj.data.uv_layers.active.name in me.uv_layers:
            me.uv_layers.active = me.uv_layers[obj.data.uv_layers.active.name]
        for l in obj.data.uv_layers:
            if l.active_render and l.name in me.uv_layers:
                me.uv_layers[l.name].active_render = True
        for m in mats:
            me.materials.append(m)
        po = bpy.data.objects.new(pname, me)
        for c in obj.users_collection:
            c.objects.link(po)
        po.parent = root
        po.location = mid
        parts.append(po)
    src.free()
    old = obj.data
    bpy.data.objects.remove(obj)
    if old.users == 0:
        bpy.data.meshes.remove(old)
    for o in context.selected_objects:
        o.select_set(False)
    for p in parts:
        p.select_set(True)
    context.view_layer.objects.active = root
    root.select_set(True)
    return parts


class DPLAYER_OT_separate_stage(bpy.types.Operator):
    """Split the selected stage into separate objects (each piece that does not touch the rest, or one per texture)
    so they can be moved, hidden or deleted one by one"""
    bl_idname = "dplayer.separate_stage"
    bl_label = "Separate Stage Parts"
    bl_options = {'REGISTER', 'UNDO'}
    mode: EnumProperty(name="Split by", items=[('PARTS', 'Loose parts', 'Every piece that does not touch the rest'),
                                               ('MATERIAL', 'Texture', 'One object per texture')], default='PARTS')

    def execute(self, context):
        obs = [o for o in context.selected_objects if o.type == 'MESH'] or ([context.active_object] if context.active_object and context.active_object.type == 'MESH' else [])
        if not obs:
            self.report({'ERROR'}, "Select the stage first")
            return {'CANCELLED'}
        if context.object and context.object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        n = 0
        for o in obs:
            n += len(separate_stage(context, o, self.mode))
        self.report({'INFO'}, "Separated into %d parts" % n)
        return {'FINISHED'}


# --------------------------------------------------------------------------- import .dsz
def import_dsz(context, path, scale=1.0):
    stage = dsz_format.load(path)
    base_dir = os.path.dirname(path)
    name = os.path.splitext(os.path.basename(path))[0]
    verts = stage['verts']
    uvs = stage['uvs']

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bverts = [bm.verts.new(dp_to_bl(v, scale)) for v in verts]
    uv_layer = bm.loops.layers.uv.new('UVMap')
    mat_index = {}
    for mi, (tex, idx) in enumerate(stage['materials']):
        mat_index[mi] = len(mesh.materials)
        mat = make_material(tex, base_dir)
        make_unlit(mat)
        mesh.materials.append(mat)
        for t in range(len(idx) // 3):
            a, b, c = idx[3 * t:3 * t + 3]
            if len({a, b, c}) < 3:
                continue
            try:
                f = bm.faces.new((bverts[a], bverts[b], bverts[c]))
            except ValueError:
                # duplicate face in the same vertices: make a copy so nothing is lost
                nv = [bm.verts.new(bverts[i].co) for i in (a, b, c)]
                f = bm.faces.new(nv)
            f.material_index = mat_index[mi]
            for loop, vi in zip(f.loops, (a, b, c)):
                loop[uv_layer].uv = uvs[vi]
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    context.collection.objects.link(obj)
    for o in context.selected_objects:
        o.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    game_view(context)
    return obj


def find_file_ci(base_dir, rel):
    rel = rel.replace('\\', '/')
    if rel.startswith('./'):
        rel = rel[2:]
    p = os.path.join(base_dir, rel)
    if os.path.exists(p):
        return p
    cur = base_dir
    for part in rel.split('/'):
        if not os.path.isdir(cur):
            return None
        hit = None
        for e in os.listdir(cur):
            if e.lower() == part.lower():
                hit = e
                break
        if hit is None:
            return None
        cur = os.path.join(cur, hit)
    return cur


FLIP_NODE = 'iDance TGA rows'


def tga_bottom_up(path):
    """True for a .tga stored bottom row first (the usual kind). iDance hands those rows to the card as stored, so in
    a .dsb they show the other way up than a JPG with the same texture coordinates."""
    if not path or not path.lower().endswith('.tga'):
        return False
    try:
        with open(path, 'rb') as f:
            h = f.read(18)
        return len(h) == 18 and not (h[17] & 0x20)
    except OSError:
        return False


def add_vflip(nt, tex):
    """Show an image node's picture upside down (u, 1 - v), the way iDance draws bottom-up TGAs."""
    mp = nt.nodes.new('ShaderNodeMapping')
    mp.name = mp.label = FLIP_NODE
    mp.location = (tex.location.x - 220, tex.location.y - 120)
    mp.inputs['Location'].default_value[1] = 1.0
    mp.inputs['Scale'].default_value[1] = -1.0
    vin = tex.inputs['Vector']
    if vin.is_linked:
        src = vin.links[0].from_socket
        nt.links.remove(vin.links[0])
        nt.links.new(src, mp.inputs['Vector'])
    else:
        uv = nt.nodes.new('ShaderNodeUVMap'); uv.uv_map = 'UVMap'
        uv.location = (mp.location.x - 200, mp.location.y)
        nt.links.new(uv.outputs['UV'], mp.inputs['Vector'])
    nt.links.new(mp.outputs['Vector'], vin)


def has_vflip(mat):
    return bool(mat and mat.use_nodes and mat.node_tree and any(n.name.startswith(FLIP_NODE) for n in mat.node_tree.nodes))


def make_unlit(mat):
    """D-Player and iDance draw stages without lighting: the picture as it is. The Principled node stays (export
    reads the texture and transparency from it) but the surface becomes emission + see-through, so Blender's lights
    and its default view do not wash the stage out."""
    if mat is None or not mat.use_nodes:
        return
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    out = next((n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'), None)
    if bsdf is None or out is None:
        return
    col = None
    for name in ('Emission Color', 'Emission', 'Base Color'):
        s = bsdf.inputs.get(name)
        if s is not None and s.is_linked:
            col = s.links[0].from_socket
            break
    if col is None:
        return
    em = nt.nodes.new('ShaderNodeEmission'); em.location = (bsdf.location.x + 60, bsdf.location.y - 420)
    em.inputs['Strength'].default_value = 1.0
    nt.links.new(col, em.inputs['Color'])
    surf = em.outputs['Emission']
    a = bsdf.inputs.get('Alpha')
    if a is not None and a.is_linked:
        tr = nt.nodes.new('ShaderNodeBsdfTransparent'); tr.location = (em.location.x, em.location.y - 120)
        mix = nt.nodes.new('ShaderNodeMixShader'); mix.location = (em.location.x + 220, em.location.y - 40)
        nt.links.new(a.links[0].from_socket, mix.inputs['Fac'])
        nt.links.new(tr.outputs['BSDF'], mix.inputs[1])
        nt.links.new(surf, mix.inputs[2])
        surf = mix.outputs['Shader']
    nt.links.new(surf, out.inputs['Surface'])


def game_view(context):
    """The plain sRGB view (Blender's AgX / Filmic default makes game textures look pale)"""
    try:
        vs = context.scene.view_settings
        vs.view_transform = 'Standard'
        vs.look = 'None'
        vs.exposure = 0.0
        vs.gamma = 1.0
    except Exception:
        pass


def fullbright(nt, bsdf, color_out):
    """D-Player draws stages unlit: let the texture glow at full strength so the stage looks the same in
    Blender (and is not black inside a sky dome that keeps the world light out)."""
    if bsdf is None or color_out is None:
        return
    for name in ('Emission Color', 'Emission'):
        if name in bsdf.inputs and bsdf.inputs[name].type == 'RGBA':
            nt.links.new(color_out, bsdf.inputs[name])
            break
    if 'Emission Strength' in bsdf.inputs:
        bsdf.inputs['Emission Strength'].default_value = 1.0


def make_material(tex_rel, base_dir):
    mname = os.path.splitext(os.path.basename(tex_rel.replace('\\', '/')))[0]
    mat = bpy.data.materials.new(mname)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get('Principled BSDF')
    path = find_file_ci(base_dir, tex_rel)
    if bsdf is not None:
        if 'Specular' in bsdf.inputs:
            bsdf.inputs['Specular'].default_value = 0.0
        elif 'Specular IOR Level' in bsdf.inputs:
            bsdf.inputs['Specular IOR Level'].default_value = 0.0
        bsdf.inputs['Roughness'].default_value = 1.0
    if path and bsdf is not None:
        tex = nt.nodes.new('ShaderNodeTexImage')
        tex.location = (-350, 250)
        try:
            tex.image = bpy.data.images.load(path, check_existing=True)
        except RuntimeError:
            return mat
        nt.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
        fullbright(nt, bsdf, tex.outputs['Color'])
        if path.lower().endswith('.tga'):
            nt.links.new(tex.outputs['Alpha'], bsdf.inputs['Alpha'])
            for attr, val in (('blend_method', 'BLEND'), ('surface_render_method', 'BLENDED')):
                try:
                    setattr(mat, attr, val)
                except Exception:
                    pass
    return mat


class DPLAYER_OT_import_dsz(bpy.types.Operator, ImportHelper):
    """Import a D-Player stage (.dsz) so you can edit it"""
    bl_idname = "import_scene.dplayer_dsz"
    bl_label = "Import D-Player Stage (.dsz)"
    filename_ext = ".dsz"
    filter_glob: StringProperty(default="*.dsz", options={'HIDDEN'})
    split: EnumProperty(name="Parts", items=[('PARTS', 'Separate parts', 'Every piece that does not touch the rest is its own object'),
                                             ('MATERIAL', 'One per texture', 'One object per texture'),
                                             ('NONE', 'One object', 'The whole stage as one object')], default='PARTS')

    def execute(self, context):
        try:
            obj = import_dsz(context, self.filepath)
        except Exception as e:
            self.report({'ERROR'}, "Could not read stage: %s" % e)
            return {'CANCELLED'}
        s = context.scene.dplayer
        s.stage_name = safe_name(obj.name) + "_edit"
        nm = obj.name
        n = len(separate_stage(context, obj, self.split)) if self.split != 'NONE' else 1
        self.report({'INFO'}, "Imported %s (%d parts)" % (nm, n))
        return {'FINISHED'}


# --------------------------------------------------------------------------- panel operators
def stage_root(settings):
    root = bpy.path.abspath(settings.dplayer_dir)
    return root


class DPLAYER_OT_quick_export(bpy.types.Operator):
    """Export straight into <D-Player>/Stages/<Stage name>/ so it shows up in D-Player"""
    bl_idname = "dplayer.quick_export_dsz"
    bl_label = "Export to D-Player (.dsz)"

    def execute(self, context):
        s = context.scene.dplayer
        root = stage_root(s)
        if not os.path.isdir(root):
            self.report({'ERROR'}, "Set your D-Player folder first")
            return {'CANCELLED'}
        name = safe_name(s.stage_name)
        stage_dir = os.path.join(root, 'Stages', name)
        ok = export_dsz(context, stage_dir, name, s.selected_only, s.scale, int(s.max_texture), self.report)
        return {'FINISHED'} if ok else {'CANCELLED'}


class DPLAYER_OT_export_fx(bpy.types.Operator):
    """Export to <D-Player>/Stages3D/<Stage name>/<Stage name>.glb for D-Player FX (keeps full quality, lights and alpha)"""
    bl_idname = "dplayer.export_fx_stage"
    bl_label = "Export to D-Player FX (.glb)"

    def execute(self, context):
        s = context.scene.dplayer
        root = stage_root(s)
        if not os.path.isdir(root):
            self.report({'ERROR'}, "Set your D-Player folder first")
            return {'CANCELLED'}
        name = safe_name(s.stage_name)
        out_dir = os.path.join(root, 'Stages3D', name)
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, name + '.glb')
        kw = dict(filepath=path, export_format='GLB', use_selection=s.selected_only, export_apply=True,
                  export_lights=True, export_cameras=False, export_yup=True)
        try:
            bpy.ops.export_scene.gltf(**kw)
        except TypeError:
            kw.pop('export_lights', None)
            bpy.ops.export_scene.gltf(**kw)
        self.report({'INFO'}, "Exported %s" % path)
        return {'FINISHED'}


class DPLAYER_OT_import_from_dplayer(bpy.types.Operator):
    """Pick one of the stages in your D-Player Stages folder to edit"""
    bl_idname = "dplayer.import_from_dplayer"
    bl_label = "Open D-Player Stage"
    bl_property = "stage"

    def stage_items(self, context):
        root = stage_root(context.scene.dplayer)
        items = []
        sdir = os.path.join(root, 'Stages')
        if os.path.isdir(sdir):
            for d in sorted(os.listdir(sdir), key=str.lower):
                p = os.path.join(sdir, d)
                if os.path.isdir(p):
                    for f in sorted(os.listdir(p), key=lambda x: (not x.lower().endswith('.dsz'), x.lower())):
                        if f.lower().endswith(('.dsz', '.dsb', '.bsp')):
                            items.append((os.path.join(p, f), d + ('' if f.lower().endswith('.dsz') else ' (%s)' % f[-3:].lower()), ''))
                            break
        return items or [('NONE', 'No stages found', '')]

    stage: EnumProperty(items=stage_items)

    def invoke(self, context, event):
        context.window_manager.invoke_search_popup(self)
        return {'FINISHED'}

    def execute(self, context):
        if self.stage == 'NONE':
            return {'CANCELLED'}
        try:
            if self.stage.lower().endswith(('.dsb', '.bsp')):
                obj = import_bsp(context, self.stage)
            else:
                obj = import_dsz(context, self.stage)
        except Exception as e:
            self.report({'ERROR'}, "Could not read stage: %s" % e)
            return {'CANCELLED'}
        context.scene.dplayer.stage_name = safe_name(obj.name) + "_edit"
        nm = obj.name
        n = len(separate_stage(context, obj, 'PARTS'))
        self.report({'INFO'}, "Imported %s (%d parts)" % (nm, n))
        return {'FINISHED'}


# --------------------------------------------------------------------------- .dsb / .bsp stages
TEX_EXTS = ('.tga', '.jpg', '.jpeg', '.png', '.bmp', '.dds')
SKIP_SHADERS = ('clip', 'trigger', 'nodraw', 'caulk', 'hint', 'skip', 'origin', 'areaportal')


def find_bsp_texture(base_dirs, name):
    """Texture names in a BSP have no extension; look for the usual picture types."""
    rel = name.replace('\\', '/')
    tries = [rel, rel.split('/')[-1]]
    for d in base_dirs:
        for r in tries:
            for ext in ('',) + TEX_EXTS:
                p = find_file_ci(d, r + ext)
                if p and os.path.isfile(p) and p.lower().endswith(TEX_EXTS):
                    return p
    return None


def _drive(sock_owner, path, index, expr):
    """animate a node input with a simple driver expression of the frame (no Python needed)"""
    try:
        fc = sock_owner.driver_add(path, index) if index is not None else sock_owner.driver_add(path)
        fc.driver.type = 'SCRIPTED'
        fc.driver.expression = expr
    except Exception as e:
        print('D-Player Tools: driver', e)


def shader_layers(context, mat, sh, dirs, idance=False):
    """iDance stage shaders: every stage after the first is a layer over the surface - added light (blendFunc add),
    darkening (filter) or a see-through picture (blend) - with moving texture coordinates (tcMod scroll / rotate /
    scale) and pulsing brightness (rgbGen wave). The layers add to the surface's emission (stages are unlit), and the
    movements are drivers of the frame, so they play on the timeline."""
    nt = mat.node_tree
    bsdf = nt.nodes.get('Principled BSDF')
    if bsdf is None or len(sh['stages']) < 2:
        return
    fps = context.scene.render.fps / max(1e-6, context.scene.render.fps_base)
    t = '(frame/%g)' % fps
    em = None
    for name in ('Emission Color', 'Emission'):
        if name in bsdf.inputs and bsdf.inputs[name].type == 'RGBA':
            em = bsdf.inputs[name]
            break
    if em is None:
        return
    cur = em.links[0].from_socket if em.is_linked else None
    uvn = nt.nodes.new('ShaderNodeUVMap'); uvn.uv_map = 'UVMap'; uvn.location = (-1500, -400)
    y = -400
    for si, st in enumerate(sh['stages'][1:], 1):
        if not st['map'] or st['map'].startswith('$'):
            continue
        path = find_bsp_texture(dirs, st['map'].rsplit('.', 1)[0] if '.' in st['map'].split('/')[-1] else st['map'])
        if not path:
            continue
        y -= 260
        mp = nt.nodes.new('ShaderNodeMapping'); mp.location = (-1250, y)
        nt.links.new(uvn.outputs['UV'], mp.inputs['Vector'])
        for m in st['tcmods']:
            num = lambda k: float(m[k]) if len(m) > k and m[k].replace('.', '', 1).replace('-', '', 1).isdigit() else 0.0
            if m[0] == 'scroll':
                # Quake t runs down the picture; our v runs up
                if num(1):
                    _drive(mp.inputs['Location'], 'default_value', 0, '%s*%g' % (t, -num(1)))
                if num(2):
                    _drive(mp.inputs['Location'], 'default_value', 1, '%s*%g' % (t, num(2)))
            elif m[0] == 'rotate' and num(1):
                _drive(mp.inputs['Rotation'], 'default_value', 2, '%s*%g' % (t, num(1) * 3.14159265 / 180))
            elif m[0] == 'scale':
                mp.inputs['Scale'].default_value[0] = num(1) or 1.0
                mp.inputs['Scale'].default_value[1] = num(2) or 1.0
        tex = nt.nodes.new('ShaderNodeTexImage'); tex.location = (-1000, y)
        try:
            tex.image = bpy.data.images.load(path, check_existing=True)
        except RuntimeError:
            continue
        nt.links.new(mp.outputs['Vector'], tex.inputs['Vector'])
        if idance and tga_bottom_up(path):
            add_vflip(nt, tex)
        col = tex.outputs['Color']
        rgb = st['rgb'] or []
        if rgb[:1] == ['wave'] and len(rgb) >= 6:
            # base + amp * wave(phase + t * freq): sin, or a square / triangle made from it
            fn, base, amp, ph, fr = rgb[1], rgb[2], rgb[3], rgb[4], rgb[5]
            arg = '(%s+%s*%s)' % (ph, t, fr)
            wave = {'square': '(1 if sin(%s*6.2832)>=0 else -1)' % arg, 'triangle': '(asin(sin(%s*6.2832))/1.5708)' % arg,
                    'sawtooth': '(%s-floor(%s))' % (arg, arg), 'inversesawtooth': '(1-(%s-floor(%s)))' % (arg, arg)}.get(fn, 'sin(%s*6.2832)' % arg)
            sc = nt.nodes.new('ShaderNodeVectorMath'); sc.operation = 'SCALE'; sc.location = (-750, y)
            nt.links.new(col, sc.inputs[0])
            _drive(sc.inputs['Scale'], 'default_value', None, 'max(0,min(1,%s+%s*%s))' % (base, amp, wave))
            col = sc.outputs[0]
        blend = st['blend'] or []
        kind = 'add' if blend[:1] == ['add'] or blend[:2] == ['gl_one', 'gl_one'] else \
               'mul' if blend[:1] == ['filter'] or blend[:2] in (['gl_dst_color', 'gl_zero'], ['gl_zero', 'gl_src_color']) else \
               'mix'
        if cur is None:
            # the base picture: use the first texture already in the material
            first = next((nd for nd in nt.nodes if nd.type == 'TEX_IMAGE' and nd is not tex), None)
            cur = first.outputs['Color'] if first else None
        mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'; mix.location = (-500, y)
        mix.blend_type = {'add': 'ADD', 'mul': 'MULTIPLY', 'mix': 'MIX'}[kind]
        if kind == 'mix':
            nt.links.new(tex.outputs['Alpha'], mix.inputs['Factor'])
        else:
            mix.inputs['Factor'].default_value = 1.0
        if cur is not None:
            nt.links.new(cur, mix.inputs[6])
        else:
            mix.inputs[6].default_value = (0, 0, 0, 1)
        nt.links.new(col, mix.inputs[7])
        cur = mix.outputs[2]
    if cur is not None:
        nt.links.new(cur, em)
        if 'Emission Strength' in bsdf.inputs:
            bsdf.inputs['Emission Strength'].default_value = 1.0


def bsp_material(tex_name, tex_path, lm_image, idance=False):
    mname = (tex_name.replace('\\', '/').split('/')[-1] or 'bsp') + ('_lm' if lm_image else '')
    mat = bpy.data.materials.new(mname)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get('Principled BSDF')
    if bsdf is None:
        return mat
    if 'Specular' in bsdf.inputs:
        bsdf.inputs['Specular'].default_value = 0.0
    elif 'Specular IOR Level' in bsdf.inputs:
        bsdf.inputs['Specular IOR Level'].default_value = 0.0
    bsdf.inputs['Roughness'].default_value = 1.0
    color_out = None
    if tex_path:
        tex = nt.nodes.new('ShaderNodeTexImage')
        tex.location = (-600, 250)
        try:
            tex.image = bpy.data.images.load(tex_path, check_existing=True)
            color_out = tex.outputs['Color']
            if idance and tga_bottom_up(tex_path):
                add_vflip(nt, tex)
            if tex_path.lower().endswith(('.tga', '.png')):
                nt.links.new(tex.outputs['Alpha'], bsdf.inputs['Alpha'])
                for attr, val in (('blend_method', 'CLIP'), ('surface_render_method', 'DITHERED')):
                    try:
                        setattr(mat, attr, val)
                    except Exception:
                        pass
        except RuntimeError:
            pass
    if lm_image is not None:
        uvn = nt.nodes.new('ShaderNodeUVMap')
        uvn.uv_map = 'Lightmap'
        uvn.location = (-850, -100)
        lmt = nt.nodes.new('ShaderNodeTexImage')
        lmt.image = lm_image
        lmt.location = (-600, -100)
        nt.links.new(uvn.outputs['UV'], lmt.inputs['Vector'])
        try:        # Blender 3.4+: Mix node in colour mode
            mix = nt.nodes.new('ShaderNodeMix')
            mix.data_type = 'RGBA'
            mix.blend_type = 'MULTIPLY'
            mix.inputs[0].default_value = 1.0
            ins = [i for i in mix.inputs if i.type == 'RGBA']
            outp = [o for o in mix.outputs if o.type == 'RGBA'][0]
        except Exception:
            mix = nt.nodes.new('ShaderNodeMixRGB')
            mix.blend_type = 'MULTIPLY'
            mix.inputs['Fac'].default_value = 1.0
            ins = [mix.inputs['Color1'], mix.inputs['Color2']]
            outp = mix.outputs['Color']
        mix.location = (-300, 150)
        if color_out is not None:
            nt.links.new(color_out, ins[0])
        else:
            ins[0].default_value = (1, 1, 1, 1)
        nt.links.new(lmt.outputs['Color'], ins[1])
        color_out = outp
    if color_out is not None:
        nt.links.new(color_out, bsdf.inputs['Base Color'])
        fullbright(nt, bsdf, color_out)
    else:
        bsdf.inputs['Base Color'].default_value = (0.55, 0.55, 0.55, 1.0)
    return mat


def y_up_stage(stage):
    """True when the map stands on Y (an iDance / D-Player stage) rather than on Z (a Quake map): floors and
    ceilings are the biggest flat areas, so add up how much surface faces along Y and along Z."""
    ay = az = 0.0
    for f, vs, tris in bsp_format.triangles(stage):
        for a, b, c in tris:
            p, q, r = vs[a]['pos'], vs[b]['pos'], vs[c]['pos']
            u = (q[0] - p[0], q[1] - p[1], q[2] - p[2]); v = (r[0] - p[0], r[1] - p[1], r[2] - p[2])
            nx, ny, nz = u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]
            ay += abs(ny); az += abs(nz)
    return ay > az * 1.15


def import_bsp(context, path, scale=1.0):
    """Import an iDance/D-Player .dsb stage or a Quake 3 .bsp map as one editable mesh."""
    stage = bsp_format.read(path)
    base_dir = os.path.dirname(path)
    name = os.path.splitext(os.path.basename(path))[0]
    # Quake maps are Z-up, iDance stages Y-up. Going by the file name was wrong: a .dsb is a zip with a .bsp inside,
    # and that .bsp opened on its own came in sideways with the wrong textures. Look at which way the floors face.
    quake = not y_up_stage(stage) if path.lower().endswith('.bsp') else False
    # textures sit next to the map or a folder or two up (maps/x.bsp + textures/...)
    dirs = [base_dir, os.path.dirname(base_dir), os.path.dirname(os.path.dirname(base_dir))]

    def to_bl(p):
        if quake:   # Quake: Z up, ~1 inch units
            return Vector((p[0] * 0.0254 / scale, p[1] * 0.0254 / scale, p[2] * 0.0254 / scale))
        return dp_to_bl(p, scale)

    lm_images = []
    for i, raw in enumerate(stage['lightmaps']):
        img = bpy.data.images.new('%s_lightmap_%d' % (name, i), 128, 128)
        px = []
        for k in range(128 * 128):
            px += [min(1.0, raw[k * 3] * 2 / 255.0), min(1.0, raw[k * 3 + 1] * 2 / 255.0), min(1.0, raw[k * 3 + 2] * 2 / 255.0), 1.0]
        img.pixels[:] = px
        img.pack()
        lm_images.append(img)

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new('UVMap')
    lm_layer = bm.loops.layers.uv.new('Lightmap') if lm_images else None
    mats = {}
    tex_cache = {}
    faces = 0
    for f, vs, tris in bsp_format.triangles(stage):
        t = stage['textures'][f['texture']] if 0 <= f['texture'] < len(stage['textures']) else {'name': ''}
        tname = t['name']
        low = tname.lower()
        if any(s in low for s in SKIP_SHADERS) and ('common' in low or 'noshader' in low):
            continue
        if low in ('noshader',) or not tris:
            continue
        lm = f['lightmap'] if 0 <= f['lightmap'] < len(lm_images) else -1
        key = (tname, lm)
        if key not in mats:
            if tname not in tex_cache:
                tex_cache[tname] = find_bsp_texture(dirs, tname) if tname else None
            mats[key] = len(mesh.materials)
            mat = bsp_material(tname, tex_cache[tname], lm_images[lm] if lm >= 0 else None, idance=not quake)
            sh = stage.get('shaders', {}).get(bsp_format.shader_key(tname)) if tname else None
            raw = stage.get('shader_text', {}).get(bsp_format.shader_key(tname)) if tname else None
            if raw and not quake:
                # kept for export: moving / blended / animated surfaces stay that way in the exported stage
                mat['dplayer_shader'] = raw
                mat['dplayer_shader_dir'] = base_dir
            if sh:
                try:
                    shader_layers(context, mat, sh, dirs, idance=not quake)
                except Exception as e:      # the layers are extra: never lose the stage over them
                    print('D-Player Tools: shader', tname, e)
            make_unlit(mat)
            mesh.materials.append(mat)
        bv = [bm.verts.new(to_bl(v['pos'])) for v in vs]
        for a, b, c in tris:
            order = (a, c, b)          # stored clockwise; Blender wants counter-clockwise
            try:
                face = bm.faces.new([bv[i] for i in order])
            except ValueError:
                # the same triangle twice (two-sided walls): keep both with their own vertices
                try:
                    face = bm.faces.new([bm.verts.new(bv[i].co) for i in order])
                except ValueError:
                    continue
            face.material_index = mats[key]
            for loop, vi in zip(face.loops, order):
                u, v = vs[vi]['uv']
                loop[uv_layer].uv = (u, 1.0 - v)
                if lm_layer is not None:
                    loop[lm_layer].uv = tuple(vs[vi]['lm'])
            faces += 1
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    context.collection.objects.link(obj)
    for o in context.selected_objects:
        o.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    obj["dplayer_triangles"] = faces
    game_view(context)
    return obj


def carry_shader(mat, tname, fname, tex_folder, tex_dir, used):
    """The iDance shader a material came with, renamed for the exported stage; the pictures its layers use are
    copied next to the exported textures."""
    import re
    import shutil
    raw = mat.get('dplayer_shader') if mat else None
    if not raw:
        return None
    src_dir = mat.get('dplayer_shader_dir') or ''
    own_stem = os.path.splitext(fname)[0].lower()
    body = raw[raw.index('{'):]

    def swap(path_tok):
        if path_tok.startswith('$') or path_tok.startswith('*'):
            return path_tok
        stem, ext = os.path.splitext(path_tok.replace('\\', '/').split('/')[-1])
        if stem.lower() != own_stem:
            src = find_bsp_texture([src_dir], path_tok.rsplit('.', 1)[0] if ext else path_tok)
            if src:
                dst_name = os.path.basename(src)
                if dst_name.lower() not in used:
                    shutil.copyfile(src, os.path.join(tex_dir, dst_name))
                    used.add(dst_name.lower())
        return './%s/%s%s' % (tex_folder, stem, ext)

    def line(m):
        kw, args = m.group(1), m.group(2).split()
        if kw.lower() == 'animmap' and args:
            return kw + ' ' + ' '.join([args[0]] + [swap(a) for a in args[1:]])
        return kw + ' ' + ' '.join(swap(a) if k == 0 else a for k, a in enumerate(args))
    body = re.sub(r'(?im)^\s*(map|clampmap|animmap)\s+([^\r\n]+)', lambda m: '\t\t' + line(m), body)
    return tname + '\n' + body


def export_dsb(context, stage_dir, name, selected_only, scale, cap, report):
    """Write <stage_dir>/<name>.dsb + <name>_tex/ textures + <name>.bmp, like iDance's own .dsb stages."""
    objects = collect_meshes(context, selected_only)
    if not objects:
        report({'ERROR'}, "Nothing to export - no visible mesh objects")
        return False
    depsgraph = context.evaluated_depsgraph_get()
    groups = {}
    order = []
    for obj in objects:
        ev = obj.evaluated_get(depsgraph)
        try:
            me = ev.to_mesh()
        except RuntimeError:
            continue
        if me is None:
            continue
        me.calc_loop_triangles()
        mw = ev.matrix_world
        nmat = mw.to_3x3().inverted_safe().transposed()
        uv_layer = me.uv_layers.active.data if me.uv_layers.active else None
        slots = list(ev.material_slots)
        flip = mw.determinant() < 0
        for tri in me.loop_triangles:
            mat = slots[tri.material_index].material if tri.material_index < len(slots) else None
            key = mat.name if mat else '__default__'
            if key not in groups:
                groups[key] = {'mat': mat, 'verts': [], 'vmap': {}, 'tris': []}
                order.append(key)
            g = groups[key]
            loops = list(tri.loops)
            if flip:
                loops = [loops[0], loops[2], loops[1]]
            idx = []
            for li in loops:
                vi = me.loops[li].vertex_index
                co = bl_to_dp(mw @ me.vertices[vi].co, scale)
                n = nmat @ (me.vertices[vi].normal if tri.use_smooth else tri.normal)
                if n.length > 0:
                    n.normalize()
                nd = (n.x, n.z, -n.y)
                uv = tuple(uv_layer[li].uv) if uv_layer else (0.0, 0.0)
                k = (round(co[0], 2), round(co[1], 2), round(co[2], 2), round(uv[0], 5), round(uv[1], 5),
                     round(nd[0], 3), round(nd[1], 3), round(nd[2], 3))
                if k not in g['vmap']:
                    g['vmap'][k] = len(g['verts'])
                    g['verts'].append((co[0], co[1], co[2], uv[0], 1.0 - uv[1], nd[0], nd[1], nd[2]))
                idx.append(g['vmap'][k])
            if len(set(idx)) == 3:
                g['tris'].append((idx[0], idx[2], idx[1]))     # D-Player .dsb winds clockwise
        ev.to_mesh_clear()
    order = [k for k in order if groups[k]['tris']]
    if not order:
        report({'ERROR'}, "The meshes have no faces")
        return False
    os.makedirs(stage_dir, exist_ok=True)
    tex_folder = name + '_tex'
    tex_dir = os.path.join(stage_dir, tex_folder)
    os.makedirs(tex_dir, exist_ok=True)
    used = set()
    out = []
    first_tex = None
    shaders = []
    for key in order:
        g = groups[key]
        # a material imported from an iDance stage keeps iDance's way up (bottom-up TGA); a new one is written top-down
        fname = write_texture(g['mat'], material_image(g['mat']), tex_dir, cap, used, top_down_tga=not has_vflip(g['mat']))
        if first_tex is None:
            first_tex = os.path.join(tex_dir, fname)
        tname = './%s/%s' % (tex_folder, os.path.splitext(fname)[0])
        out.append((tname, g['verts'], g['tris']))
        try:
            sh = carry_shader(g['mat'], tname, fname, tex_folder, tex_dir, used)
            if sh:
                shaders.append(sh)
        except Exception as e:
            print('D-Player Tools: shader export', key, e)
    bsp_format.write(os.path.join(stage_dir, name + '.dsb'), out, shader_text='\n\n'.join(shaders))
    write_thumbnail(stage_dir, name, first_tex)
    tris = sum(len(t) for _, _, t in out)
    report({'INFO'}, "Exported %s.dsb: %d triangles, %d textures -> %s" % (name, tris, len(out), stage_dir))
    return True


class DPLAYER_OT_import_bsp(bpy.types.Operator, ImportHelper):
    """Import an iDance / D-Player stage (.dsb) or a Quake 3 map (.bsp) so you can edit it"""
    bl_idname = "import_scene.dplayer_bsp"
    bl_label = "Import D-Player Stage (.dsb / .bsp)"
    filename_ext = ".dsb"
    filter_glob: StringProperty(default="*.dsb;*.bsp", options={'HIDDEN'})
    split: EnumProperty(name="Parts", items=[('PARTS', 'Separate parts', 'Every piece that does not touch the rest is its own object'),
                                             ('MATERIAL', 'One per texture', 'One object per texture'),
                                             ('NONE', 'One object', 'The whole stage as one object')], default='PARTS')

    def execute(self, context):
        try:
            obj = import_bsp(context, self.filepath)
        except Exception as e:
            self.report({'ERROR'}, "Could not read stage: %s" % e)
            return {'CANCELLED'}
        context.scene.dplayer.stage_name = safe_name(obj.name) + "_edit"
        nm, tris = obj.name, obj.get("dplayer_triangles", 0)
        n = len(separate_stage(context, obj, self.split)) if self.split != 'NONE' else 1
        self.report({'INFO'}, "Imported %s (%d triangles, %d parts)" % (nm, tris, n))
        return {'FINISHED'}


class DPLAYER_OT_export_dsb(bpy.types.Operator, ExportHelper):
    """Export the scene as an iDance / D-Player stage (.dsb + textures)"""
    bl_idname = "export_scene.dplayer_dsb"
    bl_label = "Export D-Player Stage (.dsb)"
    filename_ext = ".dsb"
    filter_glob: StringProperty(default="*.dsb", options={'HIDDEN'})
    selected_only: BoolProperty(name="Selected only", default=False)
    scale: FloatProperty(name="Scale", default=1.0, min=0.01, max=100)
    max_texture: EnumProperty(name="Max texture size",
                              items=[('256', '256', ''), ('512', '512', ''), ('1024', '1024', ''), ('2048', '2048', '')],
                              default='1024')

    def execute(self, context):
        name = safe_name(os.path.splitext(os.path.basename(self.filepath))[0])
        ok = export_dsb(context, os.path.dirname(self.filepath), name, self.selected_only, self.scale, int(self.max_texture), self.report)
        return {'FINISHED'} if ok else {'CANCELLED'}


class DPLAYER_OT_quick_export_dsb(bpy.types.Operator):
    """Export straight into <D-Player>/Stages/<Stage name>/<Stage name>.dsb so it shows up in D-Player"""
    bl_idname = "dplayer.quick_export_dsb"
    bl_label = "Export to D-Player (.dsb)"

    def execute(self, context):
        s = context.scene.dplayer
        root = stage_root(s)
        if not os.path.isdir(root):
            self.report({'ERROR'}, "Set your D-Player folder first")
            return {'CANCELLED'}
        name = safe_name(s.stage_name)
        ok = export_dsb(context, os.path.join(root, 'Stages', name), name, s.selected_only, s.scale, int(s.max_texture), self.report)
        return {'FINISHED'} if ok else {'CANCELLED'}


class DPLAYER_OT_add_scale_ref(bpy.types.Operator):
    """Add a 1.7 m tall dancer-sized box at the stage centre (where the D-Player character stands, facing -Y / the front view)"""
    bl_idname = "dplayer.add_scale_ref"
    bl_label = "Add dancer size guide"

    def execute(self, context):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.85))
        o = context.active_object
        o.scale = (0.5, 0.3, 1.7)
        o.name = "DancerGuide (not exported)"
        o.display_type = 'WIRE'
        o.hide_render = True
        o.hide_set(False)
        # keep it out of exports
        o.hide_select = False
        o["dplayer_ignore"] = True
        return {'FINISHED'}


_orig_collect = collect_meshes


def collect_meshes(context, selected_only):  # noqa: F811 - skip guide objects
    return [o for o in _orig_collect(context, selected_only) if not o.get("dplayer_ignore")]


class DPLAYER_PT_panel(bpy.types.Panel):
    bl_label = "D-Player"
    bl_idname = "DPLAYER_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "D-Player"

    def draw(self, context):
        s = context.scene.dplayer
        col = self.layout.column()
        col.prop(s, "dplayer_dir")
        col.separator()
        col.operator("dplayer.import_from_dplayer", icon='FILE_FOLDER')
        col.operator("dplayer.add_scale_ref", icon='OUTLINER_OB_ARMATURE')
        col.operator("dplayer.separate_stage", icon='MOD_EXPLODE')
        col.separator()
        col.prop(s, "stage_name")
        col.prop(s, "selected_only")
        col.prop(s, "scale")
        col.prop(s, "max_texture")
        col.separator()
        col.operator("dplayer.quick_export_dsz", icon='EXPORT')
        col.operator("dplayer.quick_export_dsb", icon='EXPORT')
        col.operator("dplayer.export_fx_stage", icon='EXPORT')
        col.separator()
        col.label(text="Characters (.dcz)", icon='ARMATURE_DATA')
        col.operator("dplayer.open_character", icon='FILE_FOLDER')
        col.prop(s, "character_name")
        col.operator("dplayer.export_character", icon='EXPORT')
        col.separator()
        col.label(text="Dances (.dsq)", icon='ACTION')
        col.operator("dplayer.open_dance", icon='FILE_FOLDER')
        col.prop(s, "dance_name")
        col.prop(s, "dance_song")
        row = col.row(align=True)
        row.prop(s, "dance_camera")
        row.operator("dplayer.add_camera", text="", icon='OUTLINER_OB_CAMERA')
        col.operator("dplayer.export_dance", icon='EXPORT')
        box = col.box()
        box.label(text="Floor = Z 0, dancer at the origin")
        box.label(text="Dancer faces the front view (-Y)")
        box.label(text="Classic D-Player: max ~32 m wide")
        col.separator()
        col.label(text="D-Player Tools by ChiakiMK", icon='HEART')


def menu_import(self, context):
    self.layout.operator(DPLAYER_OT_import_dsz.bl_idname, text="D-Player Stage (.dsz)")
    self.layout.operator(DPLAYER_OT_import_bsp.bl_idname, text="D-Player Stage (.dsb) / Quake 3 Map (.bsp)")
    self.layout.operator(classic_ops.DPLAYER_OT_import_dcz.bl_idname, text="D-Player Character (.dcz)")
    self.layout.operator(classic_ops.DPLAYER_OT_import_dance.bl_idname, text="D-Player Dance (.dsq / .dmp)")


def menu_export(self, context):
    self.layout.operator(DPLAYER_OT_export_dsz.bl_idname, text="D-Player Stage (.dsz)")
    self.layout.operator(DPLAYER_OT_export_dsb.bl_idname, text="D-Player Stage (.dsb)")
    self.layout.operator(classic_ops.DPLAYER_OT_export_character.bl_idname, text="D-Player Character (.dcz)")
    self.layout.operator(classic_ops.DPLAYER_OT_export_dance.bl_idname, text="D-Player Dance (.dsq)")


classes = (
    DPlayerSettings,
    DPLAYER_OT_export_dsz,
    DPLAYER_OT_import_dsz,
    DPLAYER_OT_quick_export,
    DPLAYER_OT_export_fx,
    DPLAYER_OT_import_from_dplayer,
    DPLAYER_OT_import_bsp,
    DPLAYER_OT_export_dsb,
    DPLAYER_OT_quick_export_dsb,
    DPLAYER_OT_add_scale_ref,
    DPLAYER_OT_separate_stage,
    DPLAYER_PT_panel,
) + classic_ops.classes


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.dplayer = PointerProperty(type=DPlayerSettings)
    bpy.types.TOPBAR_MT_file_import.append(menu_import)
    bpy.types.TOPBAR_MT_file_export.append(menu_export)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_import)
    bpy.types.TOPBAR_MT_file_export.remove(menu_export)
    del bpy.types.Scene.dplayer
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
