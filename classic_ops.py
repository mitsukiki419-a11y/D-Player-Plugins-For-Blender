"""Blender operators for classic D-Player characters (.dcz) and dances (.dsq / .dmp)."""
import math
import os
import re
import shutil

import bpy
import bmesh
from bpy.props import StringProperty, BoolProperty
from bpy_extras.io_utils import ImportHelper, ExportHelper
from mathutils import Vector, Quaternion, Matrix

from . import classic_format as cf

MM = 1000.0
B = cf.CLASSIC_BONES
PAR = cf.PARENTS
# reference skeleton (mm) used when a dance is imported with no armature selected
REF_OFFSETS = [[0, 1100, 0], [0, 70, 0], [0, 150, 0], [0, 260, 0], [0, 50, 0], [70, 220, -10], [80, -20, 0], [240, 0, 0], [250, 0, 0],
               [-70, 220, -10], [-80, -20, 0], [-240, 0, 0], [-250, 0, 0], [80, -80, 0], [10, -400, 0], [20, -400, 0], [-80, -80, 0], [-10, -400, 0], [-20, -400, 0]]


# D-Player (mm, +Y up, faces +Z)  <->  Blender (m, +Z up, faces -Y)
def dp2bl(v):
    return Vector((v[0] / MM, -v[2] / MM, v[1] / MM))


def bl2dp(v):
    return (v.x * MM, v.z * MM, -v.y * MM)


def qdp2bl(q):          # q = (x, y, z, w) in D-Player space -> mathutils Quaternion (w, x, y, z)
    return Quaternion((q[3], q[0], -q[2], q[1]))


def qbl2dp(q):
    return (q.x, q.z, -q.y, q.w)


def settings(context):
    return context.scene.dplayer


# ---------------------------------------------------------------- bone names
SIDE_RE = re.compile(r'^(?:left|l)[_\.\- ]?(.*)$|^(.*?)[_\.\- ](?:l|left)$', re.I)


def canon(name):
    """Map a bone name from Mixamo / Unreal / Blender rigs / VRoid / D-Player to a classic bone name (or None)."""
    n = name.split(':')[-1].split('|')[-1]
    n = re.sub(r'^(mixamorig\d*|bip0?1|j_bip_[clr]_|def[-_]|orig[-_])', '', n, flags=re.I)
    n = re.sub(r'[_\.\- ]?(jnt|joint|bone)$', '', n, flags=re.I)
    side = ''
    m = re.match(r'^([LR])[_\.\- ](.+)$', n) or re.match(r'^(left|right)[_\.\- ]?(.+)$', n, re.I)
    if m:
        side = 'Left' if m.group(1).lower().startswith('l') else 'Right'
        n = m.group(2)
    else:
        m = re.match(r'^(.+?)[_\.\- ]?([LR]|left|right)$', n, re.I)
        if m and (len(m.group(2)) > 1 or re.search(r'[_\.\- ]', n)):
            side = 'Left' if m.group(2).lower().startswith('l') else 'Right'
            n = m.group(1)
    k = re.sub(r'[^a-z0-9]', '', n.lower())
    if not side:
        if k in ('hips', 'pelvis', 'hip', 'cog'):
            return 'Hips'
        if k in ('spine', 'spine0', 'spine00', 'spine01', 'abdomen', 'spinelower'):
            return 'Spine'
        if k in ('spine2', 'spine02', 'spine03', 'chest', 'upperchest', 'spineupper'):
            return 'Spine2'
        if k in ('spine1',):
            return 'Spine1'
        if k in ('neck', 'neck01', 'neck1'):
            return 'Neck'
        if k in ('head',):
            return 'Head'
        return None
    table = {
        'Shoulder': ('shoulder', 'clavicle', 'collar'),
        'Arm': ('arm', 'upperarm', 'uparm'),
        'ForeArm': ('forearm', 'lowerarm', 'elbow'),
        'Hand': ('hand', 'wrist'),
        'UpLeg': ('upleg', 'thigh', 'upperleg'),
        'Leg': ('leg', 'calf', 'shin', 'lowerleg', 'knee'),
        'Foot': ('foot', 'ankle'),
    }
    for c, keys in table.items():
        if k in keys:
            return side + c
    return None


def map_armature(arm):
    """classic name -> bone name in this armature (Spine2 falls back to Spine1/chest when needed)"""
    found = {}
    spines = []
    for b in arm.data.bones:
        c = canon(b.name)
        if c and c not in found:
            found[c] = b.name
        if re.search(r'spine|chest', b.name, re.I):
            spines.append(b.name)
    if 'Spine' not in found and spines:
        found['Spine'] = spines[0]
    s1 = found.pop('Spine1', None)
    if 'Spine2' not in found and s1:
        found['Spine2'] = s1
    if 'Spine2' not in found and len(spines) > 1:
        found['Spine2'] = spines[-1]
    return found


# ---------------------------------------------------------------- textures
def resolve_texture(char_dir, name):
    rel = name.replace('\\', '/').lstrip('./')
    if not rel.strip():
        return None
    p = os.path.join(char_dir, *rel.split('/'))
    if os.path.isfile(p):
        return p
    stem = os.path.splitext(os.path.basename(rel))[0].lower()
    files = []
    for base, _d, fs in os.walk(char_dir):
        for f in fs:
            files.append(os.path.join(base, f))
    # <stem>.txt texture swap file: first <map> entry
    for f in files:
        if os.path.basename(f).lower() == stem + '.txt':
            try:
                txt = open(f, 'rb').read().decode('cp949', 'replace')
                # "<map> <texture/x.tga> <0>" (iDance / D-Player texture files) or "<map> 0 texture/x.tga"
                lines = [ln for ln in txt.splitlines() if not ln.lstrip().startswith('#')]
                body = '\n'.join(lines)
                m = re.search(r'<\s*map\s*>\s*<([^>\r\n]+)>', body, re.I) or re.search(r'<\s*map\s*>\s*(?:\d+\s+)?([^\r\n<]+)', body, re.I)
                if m and m.group(1).strip():
                    q = resolve_texture(char_dir, m.group(1).strip()) if m.group(1).strip().lower() != rel.lower() else None
                    if q:
                        return q
            except OSError:
                pass
    for f in files:
        b = os.path.basename(f).lower()
        if os.path.splitext(b)[0] == stem and b.endswith(('.jpg', '.jpeg', '.bmp', '.tga', '.png')):
            return f
    return None


def make_material(name, tex_path):
    mat = bpy.data.materials.new(os.path.splitext(os.path.basename(name.replace('\\', '/')))[0] or 'part')
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if tex_path and bsdf:
        tn = nt.nodes.new('ShaderNodeTexImage')
        try:
            tn.image = bpy.data.images.load(tex_path, check_existing=True)
        except RuntimeError:
            tn.image = None
        nt.links.new(tn.outputs['Color'], bsdf.inputs['Base Color'])
        if tex_path.lower().endswith('.tga'):
            nt.links.new(tn.outputs['Alpha'], bsdf.inputs['Alpha'])
            mat.blend_method = 'CLIP'
        if 'Roughness' in bsdf.inputs:
            bsdf.inputs['Roughness'].default_value = 0.8
    mat['dplayer_texture'] = name
    return mat


# ---------------------------------------------------------------- armature
def build_armature(context, name, bone_world_mm):
    arm_data = bpy.data.armatures.new(name)
    arm = bpy.data.objects.new(name, arm_data)
    context.collection.objects.link(arm)
    context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    heads = [dp2bl(p) for p in bone_world_mm]
    kids = {i: [j for j in range(19) if PAR[j] == i] for i in range(19)}
    ebs = []
    for i, n in enumerate(B):
        eb = arm_data.edit_bones.new(n)
        eb.head = heads[i]
        if kids[i]:
            # point at the main child (spine for the hips, the next limb bone otherwise)
            c = kids[i][0]
            tail = heads[c].copy()
        elif PAR[i] >= 0:
            d = heads[i] - heads[PAR[i]]
            tail = heads[i] + (d.normalized() * 0.08 if d.length > 1e-4 else Vector((0, 0, 0.08)))
        else:
            tail = heads[i] + Vector((0, 0, 0.1))
        if n == 'Head':
            tail = heads[i] + Vector((0, 0, 0.2))
        if (tail - eb.head).length < 0.01:
            tail = eb.head + Vector((0, 0, 0.05))
        eb.tail = tail
        eb.roll = 0
        ebs.append(eb)
    for i, eb in enumerate(ebs):
        if PAR[i] >= 0:
            eb.parent = ebs[PAR[i]]
    bpy.ops.object.mode_set(mode='OBJECT')
    arm.show_in_front = True
    return arm


# ---------------------------------------------------------------- finger bones
FINGER_KEYS = (('Thumb', ('thumb',)), ('Index', ('index', 'pointer', 'fore')), ('Middle', ('middle', 'mid')),
               ('Ring', ('ring',)), ('Pinky', ('pinky', 'little', 'small')))


def add_finger_bones(context, arm, hands):
    """hands: {hand bone index: dict(joints=[16 positions mm], parents=[16])} -> LeftHandThumb1 ... RightHandPinky3"""
    context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    ebs = arm.data.edit_bones
    for hb, h in hands.items():
        side = cf.HAND_BONES[hb]
        hand = ebs[B[hb]]
        J = [dp2bl(j) for j in h['joints']]
        made = {0: hand}
        for i in range(1, 16):
            eb = ebs.new(side + 'Hand' + cf.HAND16[i])
            eb.head = J[i]
            kid = i + 1 if i % 3 != 0 else None          # the next joint of the same finger
            par = h['parents'][i] if h['parents'][i] > 0 else 0
            if kid:
                tail = J[kid].copy()
            else:
                d = J[i] - (J[par] if par else J[0])
                tail = J[i] + (d.normalized() * max(0.006, d.length * 0.8) if d.length > 1e-5 else Vector((0.01, 0, 0)))
            if (tail - eb.head).length < 0.002:
                tail = eb.head + Vector((0.006 if side == 'Left' else -0.006, 0, 0))
            eb.tail = tail
            eb.roll = 0
            eb.parent = made[par]
            eb.use_connect = False
            made[i] = eb
    bpy.ops.object.mode_set(mode='OBJECT')
    for hb in hands:
        arm.data.bones[B[hb]]['dp_palm'] = (0.0, 0.0, -1.0)      # classic palms face down in the T-pose


def finger_chains(arm, hand_name):
    """{'Thumb': [3 bone names], 'Index': [...], ...} below a hand bone, found by name (D-Player, Mixamo, VRoid...)"""
    hand = arm.data.bones.get(hand_name)
    if hand is None:
        return {}
    out = {}
    for b in hand.children_recursive:
        low = b.name.lower().split(':')[-1]
        for f, keys in FINGER_KEYS:
            if any(k in low for k in keys) and 'metacarpal' not in low:
                out.setdefault(f, []).append(b)
                break
    res = {}
    for f, bs in out.items():
        bs.sort(key=lambda b: len(b.parent_recursive))
        res[f] = [b.name for b in bs[:3]]
    return res


# ---------------------------------------------------------------- import character
def clear_tga(path):
    """A tiny picture that is completely see-through (r.tga): character packs use it to hide the parts a piece does
    not own"""
    if not path or not path.lower().endswith('.tga') or os.path.getsize(path) > 4096:
        return False
    try:
        img = bpy.data.images.load(path, check_existing=True)
        if img.size[0] * img.size[1] > 16 or img.channels < 4:
            return False
        px = list(img.pixels)
        return all(px[i] == 0 for i in range(3, len(px), 4))
    except Exception:
        return False


def split_parts(context, ob, arm):
    """One object per texture, sorted into a "<name> body" and a "<name> accessories" collection: a piece moved
    rigidly by one bone that does not touch the body (hat, glasses, bag, earrings...) is an accessory."""
    me = ob.data
    if len(me.materials) < 2:
        return [ob]
    name = ob.name
    parts = []
    for mi, mat in enumerate(me.materials):
        if not any(pl.material_index == mi for pl in me.polygons):
            continue
        no = ob.copy(); no.data = me.copy()
        bm = bmesh.new(); bm.from_mesh(no.data)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index != mi], context='FACES')
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
        for f in bm.faces:
            f.material_index = 0
        bm.to_mesh(no.data); bm.free()
        no.data.materials.clear(); no.data.materials.append(mat)
        no.name = no.data.name = (mat.name if mat else name + '_part')
        parts.append(no)
    # which bones move each part (strongest bone per vertex)
    info = []
    for no in parts:
        names = {g.index: g.name for g in no.vertex_groups}
        bones, pos = set(), set()
        for v in no.data.vertices:
            if v.groups:
                g = max(v.groups, key=lambda x: x.weight)
                bones.add(names.get(g.group))
            pos.add((round(v.co.x, 4), round(v.co.y, 4), round(v.co.z, 4)))
        info.append([no, bones, pos, False])
    # the body: the part moved by the most bones (the skin) and everything sewn onto it (sharing edge vertices),
    # directly or through other parts. Loose pieces (rings, glasses, a bag, a hat...) are accessories.
    seed = max(info, key=lambda it: (len(it[1]), len(it[2])))
    seed[3] = True
    grew = True
    while grew:
        grew = False
        for it in info:
            if not it[3] and any(o[3] and len(it[2] & o[2]) >= 3 for o in info if o is not it):
                it[3] = grew = True
    root_coll = ob.users_collection[0] if ob.users_collection else context.collection
    cb = bpy.data.collections.new(name + ' body'); root_coll.children.link(cb)
    ca = bpy.data.collections.new(name + ' accessories'); root_coll.children.link(ca)
    for no, _b, _p, body in info:
        (cb if body else ca).objects.link(no)
        no.parent = arm
        no['dplayer_character'] = name
        no['dplayer_part'] = 'body' if body else 'accessory'
    if not any(not it[3] for it in info):
        bpy.data.collections.remove(ca)
    if not any(it[3] for it in info):
        bpy.data.collections.remove(cb)
    old = ob.data
    bpy.data.objects.remove(ob)
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return [it[0] for it in info]


def import_dcz(context, path, split=True):
    d = cf.load_dcz(path)
    name = os.path.splitext(os.path.basename(path))[0]
    char_dir = os.path.dirname(path)
    nb = len(d['bones'])
    if nb != 19:
        raise ValueError('This character has %d bones; only the standard 19-bone D-Player skeleton is supported' % nb)
    # stand on the floor (D-Player characters are stored with their own origin)
    low = min(v[1] for v in d['verts'])
    d['verts'] = [(v[0], v[1] - low, v[2]) for v in d['verts']]
    d['bone_world'] = [(b[0], b[1] - low, b[2]) for b in d['bone_world']]
    arm = build_armature(context, name + '_rig', d['bone_world'])
    hands = {hb: dict(h, joints=[(j[0], j[1] - low, j[2]) for j in h['joints']]) for hb, h in d.get('hands', {}).items()}
    if hands:
        add_finger_bones(context, arm, hands)
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bverts = [bm.verts.new(dp2bl(v)) for v in d['verts']]
    bm.verts.index_update()
    uvl = bm.loops.layers.uv.new('UVMap')
    extra = {}                                   # duplicated vertices (same triangle used twice) -> original
    for mi, (n, idx) in enumerate(d['materials']):
        tp = resolve_texture(char_dir, n)
        mat = make_material(n, tp)
        if clear_tga(tp):
            # hidden part of a multi-piece character
            mat['dplayer_hidden'] = True
            for attr, val in (('blend_method', 'CLIP'), ('surface_render_method', 'DITHERED')):
                try:
                    setattr(mat, attr, val)
                except Exception:
                    pass
        me.materials.append(mat)
        for t in range(len(idx) // 3):
            tri = idx[3 * t:3 * t + 3]
            if len(set(tri)) < 3:
                continue
            try:
                f = bm.faces.new([bverts[i] for i in tri])
            except ValueError:
                nv = []
                for i in tri:
                    v = bm.verts.new(bverts[i].co)
                    nv.append(v)
                    extra[v] = i
                f = bm.faces.new(nv)
            f.material_index = mi
            for loop, vi in zip(f.loops, tri):
                loop[uvl].uv = d['uvs'][vi]
    bm.verts.index_update()
    dup = {v.index: i for v, i in extra.items()}
    bm.to_mesh(me)
    bm.free()
    me.update()
    ob = bpy.data.objects.new(name, me)
    context.collection.objects.link(ob)
    groups = [ob.vertex_groups.new(name=n) for n in B]
    src = list(range(len(d['verts']))) + [None] * (len(me.vertices) - len(d['verts']))
    for k, i in dup.items():
        src[k] = i
    fgroups = {}
    for hb, h in hands.items():
        for j in range(1, 16):
            n = cf.HAND_BONES[hb] + 'Hand' + cf.HAND16[j]
            fgroups[(hb, j)] = ob.vertex_groups.new(name=n)
    for vi in range(len(me.vertices)):
        o, w = d['owner'][src[vi]], d['weights'][src[vi]]
        j = hands[o]['finger'].get(src[vi], 0) if o in hands else 0
        if j:                                    # a finger vertex follows its finger joint only
            fgroups[(o, j)].add([vi], 1.0, 'REPLACE')
            continue
        share = max(0, min(127, w)) / 127.0
        groups[o].add([vi], share if PAR[o] >= 0 else 1.0, 'REPLACE')
        if PAR[o] >= 0 and share < 1.0:
            groups[PAR[o]].add([vi], 1.0 - share, 'ADD')
    ob.parent = arm
    mod = ob.modifiers.new('Armature', 'ARMATURE')
    mod.object = arm
    ob['dplayer_character'] = name
    # pieces whose texture is the see-through r.tga are hidden parts: drop them
    hidden = [i for i, m in enumerate(me.materials) if m and m.get('dplayer_hidden')]
    if hidden and len(hidden) < len(me.materials):
        bm = bmesh.new(); bm.from_mesh(me)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index in hidden], context='FACES')
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
        bm.to_mesh(me); bm.free()
    if split:
        parts = split_parts(context, ob, arm)
        ob = max(parts, key=lambda o: len(o.data.vertices))
        ob.name = ob.name                     # the biggest part is reported / made active
    return arm, ob


# ---------------------------------------------------------------- dances
def classic_armature(context):
    ob = context.active_object
    if ob and ob.type == 'MESH' and ob.parent and ob.parent.type == 'ARMATURE':
        ob = ob.parent
    if ob and ob.type == 'ARMATURE':
        return ob
    # no armature selected: make the reference D-Player skeleton
    world = []
    for i, off in enumerate(REF_OFFSETS):
        base = world[PAR[i]] if PAR[i] >= 0 else (0, 0, 0)
        world.append((base[0] + off[0], base[1] + off[1], base[2] + off[2]))
    return build_armature(context, 'DPlayer_rig', world)


# ---------------------------------------------------------------- F-curves on any Blender version
# Blender 4.4 introduced "slotted" actions and Blender 5.0 removed Action.fcurves: curves now live in
# action -> layer -> keyframe strip -> channelbag (one per slot). This works on 2.8 ... 5.x.
class _Curves:
    def __init__(self, ob, act):
        self.groups = {}
        self.cb = None
        if hasattr(act, 'layers') and hasattr(act, 'slots') and not hasattr(act, 'fcurves'):
            try:
                slot = act.slots[0] if len(act.slots) else act.slots.new(id_type='OBJECT', name=ob.name)
            except TypeError:
                slot = act.slots.new('OBJECT', ob.name)
            try:
                ob.animation_data.action_slot = slot
            except Exception:
                pass
            cb = None
            try:
                from bpy_extras import anim_utils
                cb = anim_utils.action_ensure_channelbag_for_slot(act, slot)
            except Exception:
                layer = act.layers[0] if len(act.layers) else act.layers.new('Layer')
                strip = layer.strips[0] if len(layer.strips) else layer.strips.new(type='KEYFRAME')
                cb = strip.channelbag(slot, ensure=True)
            self.cb = cb
            self.fcurves = cb.fcurves
        else:
            self.fcurves = act.fcurves

    def new(self, path, index=0, group=None):
        if self.cb is None:
            return self.fcurves.new(path, index=index, action_group=group) if group else self.fcurves.new(path, index=index)
        fc = self.fcurves.new(path, index=index)
        if group:
            g = self.groups.get(group)
            if g is None:
                g = self.cb.groups.get(group) if hasattr(self.cb.groups, 'get') else None
                if g is None:
                    g = self.cb.groups.new(group)
                self.groups[group] = g
            try:
                fc.group = g
            except Exception:
                pass
        return fc


def new_action(ob, name):
    act = bpy.data.actions.new(name)
    ob.animation_data_create()
    ob.animation_data.action = act
    return act, _Curves(ob, act)


def apply_frames(context, arm, frames, action_name):
    """frames: [(root_mm, [19 local quats (D-Player)])] at 30 fps -> Blender action on arm."""
    mapping = map_armature(arm)
    if 'Hips' not in mapping:
        raise ValueError('The selected armature has no hips/pelvis bone')
    scn = context.scene
    scn.render.fps = 30
    scn.render.fps_base = 1.0
    act, curves = new_action(arm, action_name)
    bones = arm.data.bones
    rest_q = {c: bones[n].matrix_local.to_quaternion() for c, n in mapping.items()}
    hips_rest = bones[mapping['Hips']].head_local.copy()
    hips_scale = max(0.2, hips_rest.z) / (cf.HIPS_MM / MM)        # dances are made for a 1.1 m hips height
    n = len(frames)
    for c, bn in mapping.items():
        pb = arm.pose.bones[bn]
        pb.rotation_mode = 'QUATERNION'
        bi = B.index(c)
        qr = rest_q[c]
        qri = qr.inverted()
        vals = [[], [], [], []]
        prev = None
        for _r, qs in frames:
            # D-Player local rotation (rest = no rotation) -> pose basis of this Blender bone
            # (missing in-between classic bones are folded into their child)
            q = qdp2bl(qs[bi])
            p = PAR[bi]
            while p >= 0 and B[p] not in mapping:
                q = qdp2bl(qs[p]) @ q
                p = PAR[p]
            basis = qri @ q @ qr
            if prev is not None and prev.dot(basis) < 0:
                basis.negate()
            prev = basis
            for k in range(4):
                vals[k].append(basis[k])
        path = 'pose.bones["%s"].rotation_quaternion' % bn
        for k in range(4):
            fc = curves.new(path, index=k, group=bn)
            fc.keyframe_points.add(n)
            co = []
            for f in range(n):
                co += [f + 1, vals[k][f]]
            fc.keyframe_points.foreach_set('co', co)
            fc.update()
    # hips travel
    hb = mapping['Hips']
    qri = rest_q['Hips'].inverted()
    vals = [[], [], []]
    for r, _qs in frames:
        pos = dp2bl(r) * hips_scale
        delta = qri @ (pos - hips_rest)
        for k in range(3):
            vals[k].append(delta[k])
    for k in range(3):
        fc = curves.new('pose.bones["%s"].location' % hb, index=k, group=hb)
        fc.keyframe_points.add(n)
        co = []
        for f in range(n):
            co += [f + 1, vals[k][f]]
        fc.keyframe_points.foreach_set('co', co)
        fc.update()
    scn.frame_start = 1
    scn.frame_end = n
    return act


def _strips(se):
    # Blender 5 renamed the sequencer's "sequences" to "strips"
    return se.strips if hasattr(se, 'strips') else se.sequences


def add_song(context, song_path):
    if not song_path or not os.path.exists(song_path):
        return False
    scn = context.scene
    if not scn.sequence_editor:
        scn.sequence_editor_create()
    for s in list(_strips(scn.sequence_editor)):
        if s.type == 'SOUND' and s.name.startswith('DP_'):
            _strips(scn.sequence_editor).remove(s)
    st = _strips(scn.sequence_editor).new_sound('DP_' + os.path.basename(song_path), song_path, 1, 1)
    st.show_waveform = True
    return True


def find_song(dplayer_dir, name):
    if not name:
        return None
    stem = os.path.splitext(os.path.basename(name.replace('\\', '/')))[0].lower()
    for sub in ('Sounds', 'Music'):
        d = os.path.join(dplayer_dir, sub)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            fs, ext = os.path.splitext(f)
            if fs.lower() == stem and ext.lower() in ('.mp3', '.wav', '.ogg'):
                return os.path.join(d, f)
    return None


def guess_dplayer_dir(path, fallback):
    p = os.path.dirname(path)
    for _ in range(4):
        if os.path.isdir(os.path.join(p, 'Sequences')) and os.path.isdir(os.path.join(p, 'Characters')):
            return p
        p = os.path.dirname(p)
    return fallback


# ---------------------------------------------------------------- camera work
# D-Player cameras orbit a pivot 0.9 m above the dancer's feet: yaw/pitch turn the orbit, z is minus the distance,
# panX/panY slide camera and target sideways/up in the camera's own frame.
CAM_FOV = 40.0          # vertical field of view used by D-Player FX
_C = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))           # D-Player axes -> Blender axes


def _rot_dp(pitch, yaw, roll):
    return (Matrix.Rotation(math.radians(yaw), 3, 'Y') @ Matrix.Rotation(math.radians(-pitch), 3, 'X')
            @ Matrix.Rotation(math.radians(roll), 3, 'Z'))


def dp_cam_matrix(v):
    """(panX, panY, z, pitch, yaw, roll) -> Blender camera world matrix"""
    px, py, z, pitch, yaw, roll = v
    R = _rot_dp(pitch, yaw, roll)
    pos = Vector((0, cf.CAM_PIVOT_MM, 0)) + R @ Vector((px, py, abs(z)))
    m = (_C @ R).to_4x4()
    m.translation = dp2bl(pos)
    return m


def cam_dp_values(mw):
    """Blender camera world matrix -> (panX, panY, z, pitch, yaw, roll)"""
    R = _C.transposed() @ mw.to_3x3().normalized()
    f = -R.col[2]
    yaw = math.degrees(math.atan2(-f.x, -f.z))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -f.y))))
    R0 = _rot_dp(pitch, yaw, 0)
    Rz = R0.transposed() @ R
    roll = math.degrees(math.atan2(Rz[1][0], Rz[0][0]))
    local = _rot_dp(pitch, yaw, roll).transposed() @ (Vector(bl2dp(mw.translation)) - Vector((0, cf.CAM_PIVOT_MM, 0)))
    d = max(100.0, local.z)
    return (local.x, local.y, -d, pitch, yaw, roll)


def dplayer_camera(context, name='DP_Camera'):
    ob = bpy.data.objects.get(name)
    if ob is None or ob.type != 'CAMERA':
        cd = bpy.data.cameras.new(name)
        ob = bpy.data.objects.new(name, cd)
        context.scene.collection.objects.link(ob)
    cd = ob.data
    cd.sensor_fit = 'VERTICAL'
    cd.angle_y = math.radians(CAM_FOV)
    cd.clip_start, cd.clip_end = 0.05, 500
    context.scene.camera = ob
    return ob


def apply_camera(context, values, name):
    """values: per 30 fps frame (panX, panY, z, pitch, yaw, roll) or None -> keyframed DP_Camera"""
    ob = dplayer_camera(context)
    ob.rotation_mode = 'XYZ'
    act, curves = new_action(ob, name + ' camera')
    locs, rots = [], []
    prev = None
    last = None
    for v in values:
        if v is None:
            v = last
        if v is None:
            v = (0, 0, -3000, 5, 0, 0)
        last = v
        m = dp_cam_matrix(v)
        e = m.to_euler('XYZ', prev) if prev else m.to_euler('XYZ')
        prev = e
        locs.append(m.translation.copy())
        rots.append(e)
    n = len(values)
    for path, data in (('location', locs), ('rotation_euler', rots)):
        for k in range(3):
            fc = curves.new(path, index=k)
            fc.keyframe_points.add(n)
            co = []
            for f in range(n):
                co += [f + 1, data[f][k]]
            fc.keyframe_points.foreach_set('co', co)
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
            fc.update()
    return ob


def apply_fingers(context, arm, fingers, act):
    """fingers: per frame 44 angles (centidegrees) or None -> keys on the finger bones (like D-Player FX plays them)"""
    if not fingers or not any(fingers):
        return 0
    mapping = map_armature(arm)
    bones = arm.data.bones
    curves = None
    made = 0
    n = len(fingers)
    rad = math.pi / 18000.0
    for h, side in enumerate(('Left', 'Right')):
        hn = mapping.get(side + 'Hand')
        ch = finger_chains(arm, hn) if hn else {}
        if 'Middle' not in ch:
            continue
        hand = bones[hn]
        P = lambda name: bones[name].head_local.copy()
        F = (P(ch['Middle'][0]) - hand.head_local).normalized()
        if 'Index' in ch and ('Pinky' in ch or 'Ring' in ch):
            s = P((ch.get('Pinky') or ch['Ring'])[0]) - P(ch['Index'][0])
        else:
            s = Vector((0, 1, 0)) if side == 'Left' else Vector((0, -1, 0))
        s = (s - F * s.dot(F)).normalized()
        N = F.cross(s).normalized()                                   # palm normal
        if 'dp_palm' in hand:
            if N.dot(Vector(hand['dp_palm'])) < 0:
                N.negate()
        else:
            hint = 0.0
            if len(ch['Middle']) > 2:
                hint += (P(ch['Middle'][2]) - P(ch['Middle'][0])).dot(N)
            if 'Thumb' in ch:
                hint += (P(ch['Thumb'][min(1, len(ch['Thumb']) - 1)]) - hand.head_local).dot(N)
            if (hint < 0) if abs(hint) > 1e-7 else (N.z > 0):
                N.negate()
        spread = F.cross(s).normalized()                             # + = towards the pinky
        keys = []          # (bone, [(axis in bone space, value index, scale)])
        for fi, fname in enumerate(('Index', 'Middle', 'Ring', 'Pinky')):
            names = ch.get(fname, [])
            o = 6 + fi * 4
            for j, bn in enumerate(names):
                b = bones[bn]
                nxt = names[j + 1] if j + 1 < len(names) else None
                seg = (P(nxt) - P(bn)) if nxt else ((P(bn) - P(names[j - 1])) if j else F.copy())
                if seg.length < 1e-9:
                    seg = F.copy()
                seg.normalize()
                nn = (N - seg * N.dot(seg)).normalized()
                curl = nn.cross(seg).normalized()
                inv = b.matrix_local.to_3x3().inverted()
                parts = [((inv @ curl).normalized(), h * 22 + o + 1 + j, 0.85 if j else 1.0)]
                if j == 0:
                    parts.append(((inv @ spread).normalized(), h * 22 + o, 1.0))
                keys.append((bn, parts))
        tb = ch.get('Thumb', [])
        for j, bn in enumerate(tb[:3]):
            b = bones[bn]
            nxt = tb[j + 1] if j + 1 < len(tb) else None
            Ft = ((P(nxt) - P(bn)) if nxt else (P(bn) - P(tb[max(0, j - 1)]))).normalized()
            D = P(ch['Middle'][0]) - P(bn)
            D = (D - Ft * D.dot(Ft)).normalized() + N * 0.5
            D = (D - Ft * D.dot(Ft)).normalized()
            to_palm = Ft.cross(D).normalized()
            out_palm = Ft.cross(-N).normalized()
            inv = b.matrix_local.to_3x3().inverted()
            if j == 0:
                parts = [((inv @ to_palm).normalized(), h * 22 + 1, 1.0), ((inv @ out_palm).normalized(), h * 22 + 3, 1.0)]
            else:
                parts = [((inv @ to_palm).normalized(), h * 22 + 3 + j, 1.0)]
            keys.append((bn, parts))
        if curves is None:
            curves = _Curves(arm, act)
        for bn, parts in keys:
            pb = arm.pose.bones[bn]
            pb.rotation_mode = 'QUATERNION'
            vals = [[], [], [], []]
            prev = None
            for fv in fingers:
                q = Quaternion()
                if fv:
                    for axis, idx, sc in parts:
                        q = q @ Quaternion(axis, fv[idx] * rad * sc)
                if prev is not None and prev.dot(q) < 0:
                    q.negate()
                prev = q
                for k in range(4):
                    vals[k].append(q[k])
            path = 'pose.bones["%s"].rotation_quaternion' % bn
            for k in range(4):
                fc = curves.new(path, index=k, group=bn)
                fc.keyframe_points.add(n)
                co = []
                for f in range(n):
                    co += [f + 1, vals[k][f]]
                fc.keyframe_points.foreach_set('co', co)
                fc.update()
            made += 1
    return made


def import_dance(context, path):
    ext = os.path.splitext(path)[1].lower()
    name = os.path.splitext(os.path.basename(path))[0]
    dp_dir = guess_dplayer_dir(path, settings(context).dplayer_dir)
    song = None
    cam_vals = None
    if ext == '.dmp':
        pool = cf.parse_dmp(open(path, 'rb').read())
        sc = cf.HIPS_MM / cf.ROOT_REF
        frames = []
        fingers = []
        for m in pool['motions']:
            for f in range(m['frames']):
                frames.append((tuple(c * sc for c in m['root'][f]), m['quats'][f]))
                fingers.append(cf.finger_values(m['fing'], f) if m.get('fing') else None)
    else:
        dsq = cf.parse_dsq(open(path, 'rb').read())
        files = cf.find_pool_files(dp_dir)
        pools = {}
        for pid in dsq['pools']:
            if pid in files:
                pools[pid] = cf.parse_dmp(open(files[pid], 'rb').read())
        if not pools:
            raise ValueError('The motion file for this routine is not in Sequences/Motion Pool')
        fingers = []
        frames = cf.sample_routine(dsq, pools, fingers)
        song = find_song(dp_dir, dsq['sound'])
        if dsq.get('cam'):
            cfiles = cf.find_cam_pool_files(dp_dir)
            cpools = {}
            for pid, _m in dsq['cam']['pools']:
                if pid in cfiles and pid not in cpools:
                    try:
                        cpools[pid] = cf.parse_dcp(open(cfiles[pid], 'rb').read())
                    except Exception:
                        pass
            cam_vals = cf.sample_camera(dsq, cpools)
    arm = classic_armature(context)
    act = apply_frames(context, arm, frames, name)
    try:
        apply_fingers(context, arm, fingers, act)
    except Exception as e:      # hands are a bonus: never lose the dance over them
        print('D-Player Tools: finger keys skipped:', e)
    if cam_vals:
        apply_camera(context, cam_vals, name)
        context.scene.frame_end = max(context.scene.frame_end, len(cam_vals))
    if song:
        add_song(context, song)
    else:
        se = context.scene.sequence_editor
        if se:
            for st in list(_strips(se)):
                if st.type == 'SOUND' and st.name.startswith('DP_'):
                    _strips(se).remove(st)
    return arm, len(frames), song, bool(cam_vals)


def export_dance(context, arm, dp_dir, name, song_path=None, camera=None):
    """Sample the armature's animation at 30 fps and write Sequences/<name>.dsq + Motion Pool/<name>.dmp"""
    mapping = map_armature(arm)
    missing = [c for c in ('Hips', 'LeftArm', 'RightArm', 'LeftUpLeg', 'RightUpLeg') if c not in mapping]
    if missing:
        raise ValueError('Could not find these bones in the armature: ' + ', '.join(missing))
    scn = context.scene
    f0, f1 = scn.frame_start, scn.frame_end
    step = (scn.render.fps / scn.render.fps_base) / 30.0     # sample at 30 fps whatever the scene rate
    mw = arm.matrix_world
    mq = mw.to_quaternion()
    bones = arm.data.bones
    rest_w = {c: mq @ bones[n].matrix_local.to_quaternion() for c, n in mapping.items()}
    # D-Player's own skeleton stands in a T-pose facing the camera. Rigs in an A-pose, with arms down or
    # facing another way would otherwise come out twisted in the original D-Player (arms up, legs bent):
    # measure how this rig's rest pose differs and convert every pose into D-Player's T-pose terms.
    rest_head = {c: mw @ bones[n].head_local for c, n in mapping.items()}
    face = Quaternion()
    if 'LeftUpLeg' in mapping and 'RightUpLeg' in mapping:
        side = rest_head['LeftUpLeg'] - rest_head['RightUpLeg']
        if side.length > 1e-6:
            face = Quaternion((0, 0, 1), -math.atan2(side.y, side.x))     # left hip on +X = facing -Y
    face_i = face.inverted()
    CHILD = {'Spine': 'Spine2', 'Spine2': 'Neck', 'Neck': 'Head',
             'LeftShoulder': 'LeftArm', 'LeftArm': 'LeftForeArm', 'LeftForeArm': 'LeftHand',
             'RightShoulder': 'RightArm', 'RightArm': 'RightForeArm', 'RightForeArm': 'RightHand',
             'LeftUpLeg': 'LeftLeg', 'LeftLeg': 'LeftFoot', 'RightUpLeg': 'RightLeg', 'RightLeg': 'RightFoot'}
    align = {}
    for c, ch in CHILD.items():
        if c in mapping and ch in mapping:
            rest_dir = face @ (rest_head[ch] - rest_head[c])
            ref_dir = dp2bl(REF_OFFSETS[B.index(ch)])
            if rest_dir.length > 1e-6 and ref_dir.length > 1e-6:
                q = ref_dir.normalized().rotation_difference(rest_dir.normalized())
                if q.angle > math.radians(2):
                    align[c] = q
    # hands and feet follow their limb's correction
    for c, p in (('LeftHand', 'LeftForeArm'), ('RightHand', 'RightForeArm'), ('LeftFoot', 'LeftLeg'), ('RightFoot', 'RightLeg'), ('Head', 'Neck')):
        if c in mapping and p in align and c not in align:
            align[c] = align[p]
    hips_rest_h = (mw @ bones[mapping['Hips']].head_local).z
    if hips_rest_h <= 1e-4:
        hips_rest_h = 1.0
    root_scale = cf.ROOT_REF / (hips_rest_h * MM)
    roots, quats, cams = [], [], []
    t = float(f0)
    old = scn.frame_current
    while t <= f1 + 1e-6:
        scn.frame_set(int(t), subframe=t - int(t))
        D = [None] * 19
        for i, c in enumerate(B):
            if c in mapping:
                pb = arm.pose.bones[mapping[c]]
                Dw = (mq @ pb.matrix.to_quaternion()) @ rest_w[c].inverted()    # world-space change from rest
                Dw = face @ Dw @ face_i                                          # in D-Player's facing
                if c in align:
                    Dw = Dw @ align[c]                                           # from D-Player's T-pose
                D[i] = Dw
            else:
                D[i] = D[PAR[i]] if PAR[i] >= 0 else Quaternion()
        fr = []
        for i in range(19):
            L = (D[PAR[i]].inverted() @ D[i]) if PAR[i] >= 0 else D[i]
            fr.append(qbl2dp(L.normalized()))
        quats.append(fr)
        head = face @ (mw @ arm.pose.bones[mapping['Hips']].head)
        dpp = bl2dp(head)
        roots.append(tuple(c * root_scale for c in dpp))
        if camera is not None:
            cams.append(cam_dp_values(camera.matrix_world.copy()))
        t += step
    scn.frame_set(old)
    frames = len(roots)
    if frames < 2:
        raise ValueError('The animation is empty - set the scene frame range')
    seg_frames = 60                                   # one routine slot per 2 seconds
    segs = max(1, min(255, int(math.ceil(frames / seg_frames))))
    seg_ms = frames / segs / 30.0 * 1000.0
    pid = cf.new_pool_id()
    seq_dir = os.path.join(dp_dir, 'Sequences')
    pool_dir = os.path.join(seq_dir, 'Motion Pool')
    os.makedirs(pool_dir, exist_ok=True)
    with open(os.path.join(pool_dir, name + '.dmp'), 'wb') as f:
        f.write(cf.build_dmp(pid, [dict(segs=segs, root=roots, quats=quats)]))
    sound = None
    if song_path and os.path.exists(song_path):
        sdir = os.path.join(dp_dir, 'Sounds')
        os.makedirs(sdir, exist_ok=True)
        sound = os.path.basename(song_path)
        dst = os.path.join(sdir, sound)
        if os.path.abspath(dst) != os.path.abspath(song_path):
            shutil.copyfile(song_path, dst)
    cam_id = None
    if cams:
        # one camera move per routine part, sampled every 2 frames (D-Player keeps up to 255 keys per move)
        L = frames / segs
        motions = []
        for i in range(segs):
            K = max(2, min(255, int(math.ceil(L / 2)) + 1))
            keys = []
            prev_yaw = None
            for j in range(K):
                u = j / (K - 1)
                v = list(cams[min(frames - 1, int(round(i * L + u * L)))])
                if prev_yaw is not None:                      # keep yaw continuous inside a move
                    while v[4] - prev_yaw > 180: v[4] -= 360
                    while v[4] - prev_yaw < -180: v[4] += 360
                prev_yaw = v[4]
                keys.append((u, *v))
            motions.append(keys)
        cam_id = cf.new_cam_pool_id()
        cam_dir = os.path.join(seq_dir, 'Camera Pool')
        os.makedirs(cam_dir, exist_ok=True)
        with open(os.path.join(cam_dir, name + '.dcp'), 'wb') as f:
            f.write(cf.build_dcp(cam_id, motions))
    with open(os.path.join(seq_dir, name + '.dsq'), 'wb') as f:
        f.write(cf.build_dsq(pid, segs, [seg_ms] * segs, sound, cam_id))
    return frames, segs, sound, bool(cam_id)


def scene_song(context):
    se = context.scene.sequence_editor
    if not se:
        return None
    for s in (se.strips_all if hasattr(se, 'strips_all') else se.sequences_all):
        if s.type == 'SOUND' and s.sound and s.sound.filepath:
            return bpy.path.abspath(s.sound.filepath)
    return None


# ---------------------------------------------------------------- export character
def export_character(context, mesh_objs, arm, dp_dir, name, cap, write_texture, material_image, write_thumbnail):
    mapping = map_armature(arm)
    if 'Hips' not in mapping:
        raise ValueError('The armature needs a hips/pelvis bone')
    mw = arm.matrix_world
    bones = arm.data.bones
    # each armature bone -> classic bone (its own, or the nearest mapped ancestor's)
    inv = {v: B.index(k) for k, v in mapping.items()}

    def classic_of(bname):
        b = bones.get(bname)
        while b is not None:
            if b.name in inv:
                return inv[b.name]
            b = b.parent
        return None          # a vertex group that is no bone of this armature (placed by position instead)
    # rest positions of the 19 classic bones (mm)
    world = [None] * 19
    for i, c in enumerate(B):
        if c in mapping:
            world[i] = bl2dp(mw @ bones[mapping[c]].head_local)
    for i in range(19):
        if world[i] is None:
            world[i] = world[PAR[i]] if PAR[i] >= 0 else (0, 1000, 0)
    # finger rigs: each hand's finger bones (Thumb/Index/Middle/Ring/Pinky, 3 joints) -> the "BNHD" hand section
    finger_of = {}           # armature bone name -> (hand bone index, joint 1..15)
    hand_joints = {}
    order = ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')
    for hb, side in cf.HAND_BONES.items():
        hn = mapping.get(side + 'Hand')
        ch = finger_chains(arm, hn) if hn else {}
        if any(len(ch.get(f, [])) < 3 for f in order):
            continue
        joints = [world[hb]]
        for fi, f in enumerate(order):
            for k, bn in enumerate(ch[f]):
                joints.append(bl2dp(mw @ bones[bn].head_local))
                finger_of[bn] = (hb, 1 + fi * 3 + k)
        hand_joints[hb] = joints
    if len(hand_joints) < 2:
        finger_of, hand_joints = {}, {}
    finger_v = {}            # exported vertex -> (hand bone, joint)
    char_dir = os.path.join(dp_dir, 'Characters', name)
    tex_dir = os.path.join(char_dir, name + '_tex')
    os.makedirs(tex_dir, exist_ok=True)
    # every armature that deforms these meshes goes to its rest pose while they are read (not only the main one)
    rigs = {arm.data}
    for ob in mesh_objs:
        for m in ob.modifiers:
            if m.type == 'ARMATURE' and m.object and m.object.type == 'ARMATURE':
                rigs.add(m.object.data)
    old_poses = {r: r.pose_position for r in rigs}
    for r in rigs:
        r.pose_position = 'REST'
    context.view_layer.update()
    deps = context.evaluated_depsgraph_get()
    verts, uvs, owner, weights = [], [], [], []
    unweighted = [0]
    mats = {}          # texture file name -> index list
    used = set()
    tex_of_mat = {}
    first_tex = None
    try:
        for ob in mesh_objs:
            ev = ob.evaluated_get(deps)
            me = ev.to_mesh()
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.triangulate(bm, faces=bm.faces[:])
            uvl = bm.loops.layers.uv.active
            dvl = bm.verts.layers.deform.active
            groups = {g.index: g.name for g in ob.vertex_groups}
            omw = ob.matrix_world
            cache = {}
            for f in bm.faces:
                mat = ob.material_slots[f.material_index].material if f.material_index < len(ob.material_slots) else None
                key = mat.name if mat else '__none__'
                if key not in tex_of_mat:
                    tn = write_texture(mat, material_image(mat), tex_dir, cap, used)
                    tex_of_mat[key] = './' + name + '_tex/' + tn
                    if first_tex is None:
                        first_tex = os.path.join(tex_dir, tn)
                tname = tex_of_mat[key]
                lst = mats.setdefault(tname, [])
                tri = []
                for loop in f.loops:
                    uv = tuple(loop[uvl].uv) if uvl else (0.0, 0.0)
                    k = (ob.name, loop.vert.index, round(uv[0], 5), round(uv[1], 5))
                    if k not in cache:
                        v = loop.vert
                        cache[k] = len(verts)
                        verts.append(bl2dp(omw @ v.co))
                        uvs.append(uv)
                        share = {}
                        fshare = {}
                        if dvl is not None:
                            for gi, w in v[dvl].items():
                                if gi in groups and w > 0:
                                    ci = classic_of(groups[gi])
                                    if ci is None:
                                        continue
                                    share[ci] = share.get(ci, 0) + w
                                    fj = finger_of.get(groups[gi])
                                    if fj is None and groups[gi] in bones:
                                        # bones below a finger joint (tips, nails...) follow that joint
                                        pb_ = bones[groups[gi]].parent
                                        while pb_ is not None and fj is None:
                                            fj = finger_of.get(pb_.name)
                                            pb_ = pb_.parent
                                    if fj:
                                        fshare[fj] = fshare.get(fj, 0) + w
                        if not share:
                            # no weights we can use: the bone it sits on, not the hips (an arm left on the hips
                            # stretched into a pole in every dance)
                            share = {cf.nearest_bone(world, PAR, verts[-1]): 1.0}
                            unweighted[0] += 1
                        o = max(share, key=share.get)
                        p = PAR[o]
                        wp = share.get(p, 0.0) if p >= 0 else 0.0
                        owner.append(o)
                        weights.append(int(round(127 * share[o] / (share[o] + wp))) if wp > 0 else 127)
                        if fshare:
                            fj = max(fshare, key=fshare.get)
                            if fj[0] == o and fshare[fj] >= 0.5 * sum(share.values()):
                                finger_v[len(verts) - 1] = fj
                    tri.append(cache[k])
                lst += tri
            bm.free()
            ev.to_mesh_clear()
    finally:
        for r, p in old_poses.items():
            r.pose_position = p
    if len(verts) > 65535:
        raise ValueError('Too many vertices (%d). D-Player characters can have at most 65535 - decimate the mesh.' % len(verts))
    materials = [(n, idx) for n, idx in mats.items()]
    hands = None
    if hand_joints:
        hands = {}
        for hb, joints in hand_joints.items():
            parents = [-1] + [0 if (j - 1) % 3 == 0 else j - 1 for j in range(1, 16)]
            hands[hb] = dict(joints=joints, parents=parents, finger={v: fj[1] for v, fj in finger_v.items() if fj[0] == hb})
    cf.save_dcz(os.path.join(char_dir, name + '.dcz'), world, PAR, verts, owner, weights, uvs, materials, hands=hands)
    try:
        write_thumbnail(char_dir, name, first_tex)
    except Exception:
        pass
    return len(verts), len(materials), unweighted[0]


# ---------------------------------------------------------------- operators
class DPLAYER_OT_import_dcz(bpy.types.Operator, ImportHelper):
    """Import a classic D-Player character (.dcz) with its skeleton and textures"""
    bl_idname = "import_scene.dplayer_dcz"
    bl_label = "Import D-Player Character (.dcz)"
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = ".dcz"
    filter_glob: StringProperty(default="*.dcz", options={'HIDDEN'})
    split_parts: BoolProperty(name="Separate body parts and accessories", default=True,
                              description="One object per texture, in a body and an accessories collection")

    def execute(self, context):
        try:
            if context.object and context.object.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            arm, ob = import_dcz(context, self.filepath, split=self.split_parts)
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        self.report({'INFO'}, 'Imported %s (%d vertices)' % (ob.name, len(ob.data.vertices)))
        return {'FINISHED'}


class DPLAYER_OT_import_dance(bpy.types.Operator, ImportHelper):
    """Import a classic D-Player dance (.dsq routine or .dmp motion) onto the selected armature
(or a new D-Player skeleton); the routine's song is added to the timeline"""
    bl_idname = "import_anim.dplayer_dance"
    bl_label = "Import D-Player Dance (.dsq / .dmp)"
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = ".dsq"
    filter_glob: StringProperty(default="*.dsq;*.dmp", options={'HIDDEN'})

    def execute(self, context):
        try:
            if context.object and context.object.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            arm, n, song, has_cam = import_dance(context, self.filepath)
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        self.report({'INFO'}, 'Dance on %s: %d frames (%.1f s)%s%s' % (arm.name, n, n / 30.0, ', with song' if song else '', ', with camera work (DP_Camera)' if has_cam else ''))
        return {'FINISHED'}


def object_mode(context):
    """Leave Edit/Pose/Weight Paint mode the same way wherever the export was started. From File > Export the
    operator runs in the top bar, where mode_set can fail or not flush the edit, and the mesh was then read with
    stale (posed or half-edited) data: stretched fingers. Run it with a 3D View override, then flush."""
    ob = context.view_layer.objects.active
    if ob is None or ob.mode == 'OBJECT':
        return
    area = next((a for w in context.window_manager.windows for a in w.screen.areas if a.type == 'VIEW_3D'), None)
    try:
        if area is not None:
            win = next(w for w in context.window_manager.windows if area in w.screen.areas[:])
            region = next((r for r in area.regions if r.type == 'WINDOW'), None)
            with context.temp_override(window=win, area=area, region=region, active_object=ob, object=ob):
                bpy.ops.object.mode_set(mode='OBJECT')
        else:
            bpy.ops.object.mode_set(mode='OBJECT')
    except Exception:
        try:
            bpy.ops.object.mode_set(mode='OBJECT')
        except Exception:
            pass
    if ob.type == 'MESH' and ob.mode == 'OBJECT':
        ob.update_from_editmode()
    context.view_layer.update()


class DPLAYER_OT_export_dance(bpy.types.Operator):
    """Save the active armature's animation as a D-Player dance (Sequences/<name>.dsq + Motion Pool/<name>.dmp).
Works with D-Player, Mixamo and most humanoid rigs whose rest pose is a T-pose"""
    bl_idname = "dplayer.export_dance"
    bl_label = "Export Dance to D-Player (.dsq)"

    def execute(self, context):
        s = settings(context)
        ob = context.active_object
        if ob and ob.type == 'MESH' and ob.parent and ob.parent.type == 'ARMATURE':
            ob = ob.parent
        if not ob or ob.type != 'ARMATURE':
            self.report({'ERROR'}, 'Select the dancing armature first')
            return {'CANCELLED'}
        if not os.path.isdir(bpy.path.abspath(s.dplayer_dir)):
            self.report({'ERROR'}, 'Set your D-Player folder in the D-Player panel')
            return {'CANCELLED'}
        object_mode(context)
        name = re.sub(r'[\\/:*?"<>|]+', '_', s.dance_name.strip() or ob.name)
        song = bpy.path.abspath(s.dance_song) if s.dance_song else scene_song(context)
        try:
            cam = context.scene.camera if s.dance_camera else None
            frames, segs, sound, has_cam = export_dance(context, ob, bpy.path.abspath(s.dplayer_dir), name, song, cam)
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        self.report({'INFO'}, 'Saved %s.dsq: %.1f s in %d parts%s%s' % (name, frames / 30.0, segs, (', song ' + sound) if sound else '',
                                                                       ', camera work from ' + cam.name if has_cam else ''))
        return {'FINISHED'}


class DPLAYER_OT_export_character(bpy.types.Operator):
    """Save the selected skinned mesh(es) as a D-Player character (Characters/<name>/<name>.dcz).
The armature needs a T-pose rest pose; Mixamo and D-Player rigs work as they are"""
    bl_idname = "dplayer.export_character"
    bl_label = "Export Character to D-Player (.dcz)"

    def execute(self, context):
        from . import write_texture, material_image, write_thumbnail
        s = settings(context)
        meshes = [o for o in context.selected_objects if o.type == 'MESH']
        if not meshes and context.active_object and context.active_object.type == 'ARMATURE':
            arm = context.active_object
            meshes = [o for o in context.scene.objects if o.type == 'MESH' and any(m.type == 'ARMATURE' and m.object == arm for m in o.modifiers)]
        arm = None
        for o in meshes:
            for m in o.modifiers:
                if m.type == 'ARMATURE' and m.object:
                    arm = m.object
            if not arm and o.parent and o.parent.type == 'ARMATURE':
                arm = o.parent
        if not meshes or not arm:
            self.report({'ERROR'}, 'Select the character mesh(es) - they need an Armature modifier')
            return {'CANCELLED'}
        if not os.path.isdir(bpy.path.abspath(s.dplayer_dir)):
            self.report({'ERROR'}, 'Set your D-Player folder in the D-Player panel')
            return {'CANCELLED'}
        name = re.sub(r'[\\/:*?"<>|]+', '_', s.character_name.strip() or meshes[0].name)
        object_mode(context)
        try:
            nv, nm, nu = export_character(context, meshes, arm, bpy.path.abspath(s.dplayer_dir), name, int(s.max_texture),
                                          write_texture, material_image, write_thumbnail)
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        if nu:
            self.report({'WARNING'}, 'Saved Characters/%s/%s.dcz, but %d vertices had no weights on this armature\'s bones '
                        '(their vertex groups do not match the bone names): they were given to the nearest bone. '
                        'Check the weights if parts look stiff.' % (name, name, nu))
        else:
            self.report({'INFO'}, 'Saved Characters/%s/%s.dcz (%d vertices, %d textures)' % (name, name, nv, nm))
        return {'FINISHED'}


class DPLAYER_OT_open_character(bpy.types.Operator):
    """Pick a character from your D-Player Characters folder"""
    bl_idname = "dplayer.open_character"
    bl_label = "Open D-Player Character"

    def invoke(self, context, event):
        s = settings(context)
        d = os.path.join(bpy.path.abspath(s.dplayer_dir), 'Characters')
        return bpy.ops.import_scene.dplayer_dcz('INVOKE_DEFAULT', filepath=d + os.sep if os.path.isdir(d) else '')


class DPLAYER_OT_open_dance(bpy.types.Operator):
    """Pick a dance from your D-Player Sequences folder"""
    bl_idname = "dplayer.open_dance"
    bl_label = "Open D-Player Dance"

    def invoke(self, context, event):
        s = settings(context)
        d = os.path.join(bpy.path.abspath(s.dplayer_dir), 'Sequences')
        return bpy.ops.import_anim.dplayer_dance('INVOKE_DEFAULT', filepath=d + os.sep if os.path.isdir(d) else '')


class DPLAYER_OT_add_camera(bpy.types.Operator):
    """Add a camera set up like D-Player's (40° view, looking at the dancer from the front).
Animate it and it is saved with the dance"""
    bl_idname = "dplayer.add_camera"
    bl_label = "Add D-Player camera"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        ob = dplayer_camera(context)
        ob.matrix_world = dp_cam_matrix((0, 0, -3500, 5, 0, 0))
        for o in context.selected_objects:
            o.select_set(False)
        ob.select_set(True)
        context.view_layer.objects.active = ob
        self.report({'INFO'}, 'DP_Camera is the scene camera - keyframe it (I key) to make camera moves')
        return {'FINISHED'}


classes = (
    DPLAYER_OT_add_camera,
    DPLAYER_OT_import_dcz,
    DPLAYER_OT_import_dance,
    DPLAYER_OT_export_dance,
    DPLAYER_OT_export_character,
    DPLAYER_OT_open_character,
    DPLAYER_OT_open_dance,
)
