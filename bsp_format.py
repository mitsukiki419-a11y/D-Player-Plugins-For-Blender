"""iDance / D-Player .dsb stages and Quake 3 .bsp maps (IBSP version 46).

A .dsb is a Quake 3 BSP (sometimes zipped) that only uses four lumps: textures, vertexes,
meshverts and faces.  Each face is one texture's whole mesh (face type 0), coordinates are
D-Player millimetres with +Y up, triangles are wound clockwise and texture names have no
extension ("./<stage>_tex/<name>").  A Quake 3 .bsp is Z up in Quake units (about an inch).
Pure Python, no Blender imports, so it can be tested on its own.
"""
import io
import struct
import zipfile

LUMP_NAMES = ['entities', 'textures', 'planes', 'nodes', 'leafs', 'leaffaces', 'leafbrushes', 'models',
              'brushes', 'brushsides', 'vertexes', 'meshverts', 'effects', 'faces', 'lightmaps', 'lightvols', 'visdata']
L = {n: i for i, n in enumerate(LUMP_NAMES)}
HEADER = 8 + 17 * 8


_zip_shaders = []


def unpack(data):
    """Raw IBSP bytes from a .dsb/.bsp (unzips if needed)."""
    del _zip_shaders[:]
    if data[:2] == b'PK':
        z = zipfile.ZipFile(io.BytesIO(data))
        best = None
        found = None
        for info in z.infolist():
            if info.is_dir():
                continue
            b = z.read(info)
            if info.filename.lower().endswith('.shader'):
                _zip_shaders.append(b.decode('latin-1'))
                continue
            if b[:4] == b'IBSP' and found is None:
                found = b
            best = best or b
        if found is not None:
            return found
        if best is None:
            raise ValueError('empty stage archive')
        data = best
    if data[:4] != b'IBSP':
        raise ValueError('not a Quake 3 / D-Player BSP stage')
    return data


def read(path):
    with open(path, 'rb') as f:
        d = unpack(f.read())
    ver = struct.unpack_from('<i', d, 4)[0]
    lumps = [struct.unpack_from('<ii', d, 8 + i * 8) for i in range(17)]

    def lump(name):
        o, n = lumps[L[name]]
        return o, max(0, n)

    o, n = lump('textures')
    textures = []
    for k in range(o, o + n - 71, 72):
        name = d[k:k + 64].split(b'\0')[0].decode('latin-1')
        flags, contents = struct.unpack_from('<ii', d, k + 64)
        textures.append({'name': name, 'flags': flags, 'contents': contents})

    o, n = lump('vertexes')
    verts = []
    for k in range(o, o + n - 43, 44):
        v = struct.unpack_from('<10f4B', d, k)
        verts.append({'pos': v[0:3], 'uv': v[3:5], 'lm': v[5:7], 'normal': v[7:10], 'color': v[10:14]})

    o, n = lump('meshverts')
    meshverts = list(struct.unpack_from('<%di' % (n // 4), d, o)) if n else []

    o, n = lump('faces')
    faces = []
    for k in range(o, o + n - 103, 104):
        t, eff, typ, v0, nv, m0, nm, lm = struct.unpack_from('<8i', d, k)
        sx, sy = struct.unpack_from('<2i', d, k + 96)
        faces.append({'texture': t, 'type': typ, 'vertex': v0, 'n_vertexes': nv, 'meshvert': m0,
                      'n_meshverts': nm, 'lightmap': lm, 'size': (sx, sy)})

    o, n = lump('lightmaps')
    lightmaps = [d[k:k + 49152] for k in range(o, o + n - 49151, 49152)]
    # iDance appends its Quake 3 shader scripts after the lumps
    end = max([8 + 17 * 8] + [lo + ln for lo, ln in lumps if ln > 0])
    text = '\n'.join(_zip_shaders)
    if end < len(d) - 8:
        text += '\n' + d[end:].decode('latin-1')
    return {'version': ver, 'textures': textures, 'verts': verts, 'meshverts': meshverts,
            'faces': faces, 'lightmaps': lightmaps, 'shaders': parse_shaders(text), 'shader_text': shader_blocks(text)}


def shader_blocks(text):
    """The raw text of each shader: {key: 'name\n{ ... }'} (kept so an exported stage can carry it again)"""
    import re
    out = {}
    clean = re.sub(r'//[^\n]*', '', text)
    i, n = 0, len(clean)
    while i < n:
        b = clean.find('{', i)
        if b < 0:
            break
        name = clean[i:b].strip().split()
        depth, j = 0, b
        while j < n:
            if clean[j] == '{':
                depth += 1
            elif clean[j] == '}':
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if name:
            out[shader_key(name[-1])] = name[-1] + '\n' + clean[b:j + 1]
        i = j + 1
    return out


def shader_key(name):
    n = name.lower().replace('\\', '/')
    if n.startswith('./'):
        n = n[2:]
    for ext in ('.tga', '.jpg', '.jpeg', '.png', '.bmp', '.dds'):
        if n.endswith(ext):
            n = n[:-len(ext)]
    return n


def parse_shaders(text):
    """Quake 3 shader scripts -> {key: {'stages': [{'map', 'blend', 'rgb', 'tcmods', 'alpha'}], 'cull'}}"""
    import re
    out = {}
    tok = []
    for line in re.sub(r'//[^\n]*', '', text).splitlines():
        line = line.strip()
        if not line:
            continue
        tok += re.findall(r'[{}]|[^\s{}]+', line)
        tok.append('\n')
    i, n = 0, len(tok)

    def rest():
        nonlocal i
        r = []
        while i < n and tok[i] not in ('\n', '{', '}'):
            r.append(tok[i]); i += 1
        return r
    while i < n:
        while i < n and tok[i] == '\n':
            i += 1
        if i >= n:
            break
        name = tok[i]; i += 1
        while i < n and tok[i] == '\n':
            i += 1
        if i >= n or tok[i] != '{':
            rest(); continue
        i += 1
        sh = {'name': name, 'stages': [], 'cull': 'front'}
        depth, st = 1, None
        while i < n and depth > 0:
            w = tok[i]
            if w == '\n':
                i += 1; continue
            if w == '{':
                depth += 1; i += 1
                if depth == 2:
                    st = {'map': None, 'blend': None, 'rgb': None, 'tcmods': [], 'alpha': None, 'anim': None}
                    sh['stages'].append(st)
                continue
            if w == '}':
                depth -= 1; i += 1
                if depth == 1:
                    st = None
                continue
            i += 1
            args = rest()
            k = w.lower()
            if st is not None:
                if k in ('map', 'clampmap') and args:
                    st['map'] = args[0]
                elif k == 'animmap' and len(args) > 1:
                    st['anim'] = args[1:]; st['map'] = args[1]
                elif k == 'blendfunc':
                    st['blend'] = [x.lower() for x in args]
                elif k == 'rgbgen':
                    st['rgb'] = [x.lower() for x in args]
                elif k == 'alphafunc':
                    st['alpha'] = (args[0] if args else '').lower()
                elif k == 'tcmod':
                    a2 = [x.lower() for x in args]
                    while a2 and a2[0] == 'tcmod':
                        a2 = a2[1:]
                    if a2:
                        st['tcmods'].append(a2)
            elif k == 'cull' and args:
                sh['cull'] = args[0].lower()
        out[shader_key(name)] = sh
    return out


def _bezier(a, b, c, t):
    return [a[i] * (1 - t) * (1 - t) + 2 * b[i] * (1 - t) * t + c[i] * t * t for i in range(len(a))]


def tessellate(ctrl, w, h, level=6):
    """Quadratic Bezier patch (Q3 face type 2) -> (vertex tuples, triangles), clockwise like the rest."""
    out_v, out_t = [], []
    for py in range(0, h - 2, 2):
        for px in range(0, w - 2, 2):
            base = len(out_v)
            cp = lambda x, y: ctrl[(py + y) * w + (px + x)]
            for j in range(level + 1):
                tv = j / level
                for i in range(level + 1):
                    tu = i / level
                    rows = [_bezier(cp(0, y), cp(1, y), cp(2, y), tu) for y in range(3)]
                    out_v.append(_bezier(rows[0], rows[1], rows[2], tv))
            for j in range(level):
                for i in range(level):
                    a = base + j * (level + 1) + i
                    b, c = a + 1, a + level + 1
                    dd = c + 1
                    out_t.append((a, c, b))
                    out_t.append((b, c, dd))
    return out_v, out_t


def triangles(stage):
    """Yield (face, [(vertex dict), ...], [(i, j, k) clockwise]) for every drawable face."""
    V, M = stage['verts'], stage['meshverts']
    for f in stage['faces']:
        if f['type'] in (0, 1, 3):
            vs = V[f['vertex']:f['vertex'] + f['n_vertexes']]
            tris = []
            for k in range(0, f['n_meshverts'] - 2, 3):
                m = M[f['meshvert'] + k:f['meshvert'] + k + 3]
                if len(m) == 3 and all(0 <= x < len(vs) for x in m):
                    tris.append(tuple(m))
            yield f, vs, tris
        elif f['type'] == 2:
            ctrl = []
            for v in V[f['vertex']:f['vertex'] + f['n_vertexes']]:
                ctrl.append(list(v['pos']) + list(v['uv']) + list(v['lm']) + list(v['normal']) + list(v['color']))
            pts, tris = tessellate(ctrl, f['size'][0], f['size'][1])
            vs = [{'pos': p[0:3], 'uv': p[3:5], 'lm': p[5:7], 'normal': p[7:10], 'color': tuple(int(c) for c in p[10:14])} for p in pts]
            yield f, vs, tris


def write(path, groups, zipped=False, inner_name=None, shader_text=''):
    """Write a D-Player .dsb.

    groups: [(texture name without extension, verts, tris)] where verts are
    (x, y, z, u, v, nx, ny, nz) in D-Player space (mm, +Y up) and tris are clockwise index triples.
    """
    tex = b''
    vbuf = io.BytesIO()
    mbuf = io.BytesIO()
    fbuf = io.BytesIO()
    vstart = mstart = 0
    for ti, (name, verts, tris) in enumerate(groups):
        nb = name.encode('latin-1', 'replace')[:63]
        tex += nb + b'\0' * (64 - len(nb)) + struct.pack('<ii', 0, 1)
        for v in verts:
            vbuf.write(struct.pack('<10f4B', v[0], v[1], v[2], v[3], v[4], 0.0, 0.0, v[5], v[6], v[7], 255, 255, 255, 255))
        for t in tris:
            mbuf.write(struct.pack('<3i', *t))
        fbuf.write(struct.pack('<8i', ti, 0, 0, vstart, len(verts), mstart, len(tris) * 3, -1))
        fbuf.write(b'\0' * (104 - 32))
        vstart += len(verts)
        mstart += len(tris) * 3
    blobs = {'textures': tex, 'vertexes': vbuf.getvalue(), 'meshverts': mbuf.getvalue(), 'faces': fbuf.getvalue()}
    head = bytearray(b'IBSP' + struct.pack('<i', 46) + b'\0' * (17 * 8))
    body = bytearray()
    off = HEADER
    for name in ['textures', 'vertexes', 'meshverts', 'faces']:
        b = blobs[name]
        struct.pack_into('<ii', head, 8 + L[name] * 8, off, len(b))
        body += b
        off += len(b)
    data = bytes(head) + bytes(body)
    if shader_text:
        # iDance keeps its shader scripts after the lumps
        data += b'\r\n' + shader_text.replace('\r\n', '\n').replace('\n', '\r\n').encode('latin-1', 'replace') + b'\r\n'
    if zipped:
        with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
            z.writestr(inner_name or 'stage.bin', data)
    else:
        with open(path, 'wb') as f:
            f.write(data)
    return len(data)
