"""Parametric parts for the local Blender runner, Z up. No package imports."""

import json
import math
import re
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
TAU = math.tau
PARAMS = json.loads(Path(__file__).with_name("controls.json").read_text("utf8"))
_VIEWS_PATH = PARAMS.pop("_studio_views", None)
_STUDIO_PREVIEW = bool(PARAMS.pop("_studio_preview", False))
_STUDIO_BUDGET = PARAMS.pop("_studio_budget", None)
_STUDIO_MATERIALS = PARAMS.pop("_studio_materials", None)
_STUDIO_MATERIAL_REPORT = PARAMS.pop("_studio_material_report", None)
_STUDIO_CROPS_DIR = PARAMS.pop("_studio_crops_dir", None)
VIEWS = None
if _VIEWS_PATH:
    import studio_views
    VIEWS = studio_views.Sheet(_VIEWS_PATH)
_parts = []
_materials = {}


_NAMED = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}


def unit(value):
    # Scripts often write an axis as "X" or "-Z" instead of importing the vector.
    if isinstance(value, str):
        name = value.strip().upper()
        sign = -1 if name.startswith("-") else 1
        if name.lstrip("+-") not in _NAMED:
            raise ValueError("An axis is X, Y, Z or a vector, got " + repr(value))
        value = tuple(sign * c for c in _NAMED[name.lstrip("+-")])
    v = Vector(value)
    if v.length < 1e-10:
        raise ValueError("A direction or segment cannot have zero length")
    return v.normalized()


def frame(axis):
    w = unit(axis)
    u = unit((Y if abs(w.y) < 0.8 else Z).cross(w))
    return u, w.cross(u), w


def mat(name, color, metal=0.0, rough=0.4, *, glow=0.0, transmission=0.0, ior=None):
    """Declare a working geometry material slot for parts built with `studio_forms`.

    Working colours are used only for unauthored geometry previews. Final PBR textures are authored
    explicitly per part as typed layer stacks via `materials` in `asset_preview` or `finish(materials=...)`
    (never picked from a named library and never auto-assigned).
    """
    if name in _materials:
        raise ValueError("Duplicate material " + name)
    hex_clean = "#" + str(color).strip().lstrip("#").lower()
    rgb = np.array(list(bytes.fromhex(hex_clean.lstrip("#")))) / 255
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in (metal, rough, transmission, glow)):
        raise ValueError("Material factors must be finite numbers")
    if not 0 <= transmission <= 1 or glow < 0:
        raise ValueError("Expected transmission in [0,1] and nonnegative glow")
    if ior is not None and (type(ior) not in (int, float) or not 1 <= ior <= 4):
        raise ValueError("Expected IOR in [1,4]")
    if len(rgb) != 3 or not (0 <= metal <= 1 and 0 <= rough <= 1):
        raise ValueError("Expected RRGGBB and metallic/roughness factors in range")
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.diffuse_color = (*linear, 1)
    m["studio_color_hex"] = hex_clean
    m["studio_metal"] = float(metal)
    m["studio_rough"] = float(rough)
    m["studio_glow"] = float(glow)
    tree = m.node_tree
    n = tree.nodes.get("Principled BSDF")
    n.inputs["Base Color"].default_value = (*linear, 1)
    n.inputs["Metallic"].default_value = metal
    n.inputs["Roughness"].default_value = rough
    n.inputs["Transmission Weight"].default_value = transmission
    if ior is not None:
        n.inputs["IOR"].default_value = ior
    if glow:
        n.inputs["Emission Color"].default_value = (*linear, 1)
        n.inputs["Emission Strength"].default_value = glow
    _materials[name] = m
    return m


def ring(center, axis, radius, n=24, phase=0):
    u, v, _ = frame(axis)
    rx, ry = radius if isinstance(radius, (tuple, list)) else (radius, radius)
    if min(rx, ry) <= 0 or n < 3:
        raise ValueError("A ring needs positive radii and at least three points")
    return [Vector(center) + u * (rx * math.cos(t)) + v * (ry * math.sin(t))
            for t in (phase + TAU * i / n for i in range(n))]


def _separate_inlays(verts, faces, materials):
    """Lift nested circular end caps just enough to avoid coincident surfaces.

    Only co-facing concentric disks, never opposite-facing joints or adjacent
    coplanar panels. Move the shared rim so its side wall stays closed.
    """
    groups = {}
    for face, material in zip(faces, materials):
        if len(face) < 8:
            continue
        points = [verts[i] for i in face]
        center = sum(points, Vector()) / len(points)
        radial = [v - center for v in points]
        r = radial[0].length
        normal = radial[0].cross(radial[1]).normalized()
        if r < 1e-6 or normal.length < .9:
            continue
        if any(abs(normal.dot(v)) > r*1e-4 or abs(v.length-r) > r*1e-4 for v in radial):
            continue
        key = tuple(round(x, 5) for x in center) + tuple(round(x, 4) for x in normal)
        groups.setdefault(key, []).append((r, face, material, normal, center))
    count = 0
    for group in groups.values():
        group.sort(key=lambda item: -item[0])
        for i, (r, face, mat, normal, center) in enumerate(group):
            if not any(other > r*1.001 and m != mat and (c-center).length < r*1e-5
                       for other, _, m, _, c in group[:i]):
                continue
            for index in face:
                verts[index] += normal * (min(group[0][0]*.001, r*.005)*i)
            count += 1
    return count


def _separate_overlays(objects):
    """Lift co-facing, different-material triangle interiors across assembled objects."""
    count = sum(len(ob.data.polygons) for ob in objects)
    if not 2 <= count <= 200000:
        return 0
    points, faces, materials, ranges = [], [], [], []
    offset = 0
    for ob in objects:
        me = ob.data
        xyz = np.empty(len(me.vertices)*3, np.float32)
        me.vertices.foreach_get("co", xyz)
        pts = xyz.reshape(-1,3).astype(float) + np.asarray(ob.location)
        if len(me.loops) != 3*len(me.polygons):
            return 0
        indices = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", indices)
        slot = np.empty(len(me.polygons), np.int32)
        me.polygons.foreach_get("material_index",slot)
        materials.append(np.asarray([m.as_pointer() if m else 0 for m in me.materials])[slot])
        points.append(pts)
        faces.append(indices.reshape(-1,3)+offset)
        ranges.append(slice(offset,offset+len(pts)))
        offset += len(pts)
    xyz, tri, mat = np.vstack(points), np.vstack(faces), np.concatenate(materials)
    if len(np.unique(mat)) == 1:
        return 0
    extent = float(np.ptp(xyz, axis=0).max())
    if extent <= 1e-8:
        return 0
    tol = extent*2e-6
    vertices = xyz[tri]
    a,b,c = vertices.transpose(1,0,2)
    raw = np.cross(b-a,c-a)
    areas = np.linalg.norm(raw,axis=1)
    normal = raw / np.maximum(areas[:,None],1e-15)
    # A triangle intersection BVH often ignores exactly parallel faces.
    # Bin by oriented plane first, then cull by bounds before the exact test.
    distance = np.sum((a-xyz.mean(0))*normal,axis=1)/extent
    codes = np.round(np.column_stack([normal,distance])*4096).astype(np.int64)
    _, group, counts = np.unique(codes,axis=0,return_inverse=True,return_counts=True)
    group = group.reshape(-1)
    lo = np.full(len(counts),np.iinfo(np.int64).max,dtype=np.int64)
    hi = np.zeros(len(counts),dtype=np.int64)
    np.minimum.at(lo,group,mat)
    np.maximum.at(hi,group,mat)
    order = np.argsort(group)
    starts = np.cumsum(counts)-counts
    bottom, top = vertices.min(1), vertices.max(1)
    left,right = [],[]
    work = 0
    for key_id in np.flatnonzero(lo!=hi):
        ids = order[starts[key_id]:starts[key_id]+counts[key_id]]
        work += len(ids)**2
        if work > 12000000:
            continue
        for start in range(0,len(ids),64):
            x,y=ids[start:start+64,None],ids[None,:]
            possible = (x<y)&(mat[x]!=mat[y])
            possible &= np.all((bottom[x] <= top[y]+tol)&(top[x]+tol >= bottom[y]),axis=-1)
            ii,jj = np.nonzero(possible)
            if len(ii):
                left.append(x[ii,0])
                right.append(ids[jj])
    if not left:
        return 0
    i,j = np.concatenate(left),np.concatenate(right)
    keep = (normal[i]*normal[j]).sum(1) > .999999
    i,j = i[keep],j[keep]
    if not len(i):
        return 0
    shared = (tri[i,:,None]==tri[j,None,:]).any(axis=(1,2))
    distance = np.abs(np.einsum("pkj,pj->pk",vertices[j]-a[i,None],normal[i])).max(1)
    i,j = i[~shared & (distance<=tol)], j[~shared & (distance<=tol)]
    if not len(i):
        return 0

    def interior(p,q):
        # Strict separating-axis test excludes common boundaries and tangent contacts.
        v = vertices[p]
        axis = np.cross(np.roll(v,-1,axis=1)-v,normal[p,None])
        delta = vertices[q,None,:,:]-v[:,:,None,:]
        dist = np.einsum("pijk,pik->pij",delta,axis).min(axis=2)
        return (dist < -tol*np.linalg.norm(axis,axis=2)).all(1)

    keep = interior(i,j)&interior(j,i)
    i,j = i[keep],j[keep]
    if not len(i):
        return 0
    # A stable order avoids alternating which patch is lifted across a triangulation.
    _, key = np.unique(mat,return_inverse=True)
    key = key.reshape(-1)
    coverage = np.bincount(key,weights=areas)[key]
    first = np.full(key.max()+1,len(key))
    np.minimum.at(first,key,np.arange(len(key)))
    choose = (coverage[i] < coverage[j]) | ((coverage[i] == coverage[j]) & (first[key[i]]>first[key[j]]))
    lifted = np.unique(np.where(choose,i,j))
    normals = np.zeros_like(xyz)
    np.add.at(normals,tri[lifted].reshape(-1),np.repeat(raw[lifted],3,axis=0))
    norm = np.linalg.norm(normals,axis=1)
    touched = norm>1e-13
    normals[touched] /= norm[touched,None]
    # Bound by incident edge length, and reject any inversion of the original mesh.
    lengths = np.linalg.norm(vertices-np.roll(vertices,-1,axis=1),axis=2)
    limit = np.full(len(xyz),extent*8e-5)
    np.minimum.at(limit,tri.ravel(),.04*np.minimum(lengths,np.roll(lengths,1,axis=1)).ravel())
    delta = normals*limit[:,None]
    u,v,w = (xyz+delta)[tri].transpose(1,0,2)
    signed = (np.cross(v-u,w-u)*normal).sum(1)
    if np.any(signed < .75*areas):
        return 0
    for ob, section in zip(objects,ranges):
        for k in np.flatnonzero(touched[section]):
            ob.data.vertices[int(k)].co += Vector(delta[section][k])
        if touched[section].any():
            ob.data.update()
    return len(lifted)



class Survey:
    """Orthographic construction frame. Pixels use source image coordinates."""
    def __init__(self, azimuth, elevation, origin, ppm):
        if ppm <= 0:
            raise ValueError("Pixels per unit must be positive")
        a, e = map(math.radians, (azimuth, elevation))
        c, s = math.cos(a), math.sin(a)
        self.axes = np.array([[c, s, 0.], [s*math.sin(e), -c*math.sin(e), -math.cos(e)]]) * ppm
        self.origin = np.asarray(origin, float)

    def project(self, point):
        return tuple(self.origin + self.axes @ np.asarray(point))

    def at(self, pixel, *, x=None, y=None, z=None):
        fixed = [(k,v) for k,v in enumerate((x,y,z)) if v is not None]
        if len(fixed) != 1:
            raise ValueError("Fix one world coordinate to intersect a plane")
        k, value = fixed[0]
        free = [j for j in range(3) if j != k]
        design = self.axes[:,free]
        if np.linalg.cond(design) > 60:
            raise ValueError("Plane too close to edge-on")
        p = np.zeros(3)
        p[k] = value
        p[free] = np.linalg.solve(design, pixel-self.origin-self.axes[:,k]*value)
        return Vector(p)

    def disk(self, rim, facing=1):
        """Observed ellipse -> hypothesized circle radius and axis (two possible tilts)."""
        major, minor = rim["major"], rim["minor"]
        if not 0 < minor <= major or facing not in (-1, 1):
            raise ValueError("Expected a positive ellipse and a facing sign")
        ppm = np.linalg.norm(self.axes[0])
        right, down = self.axes / ppm
        view = np.cross(down, right)
        angle = math.radians(rim["angle"])
        projected = -math.sin(angle)*right + math.cos(angle)*down
        ratio = minor/major
        return major/(2*ppm), Vector(view*ratio + facing*math.sqrt(1-ratio**2)*projected)

    def pair(self, p, q, x=0.):
        """Triangulate a symmetric pair on opposite sides of a common X plane."""
        u = self.axes[:, 0]
        if u@u < 1e-10:
            raise ValueError("Symmetry axis points into the camera")
        mid = self.at((np.asarray(p)+q)*.5, x=x)
        d = np.subtract(q, p)
        half = float(d@u/(u@u))*.5
        return mid-X*half, mid+X*half, float(np.linalg.norm(d-u*2*half))

    def span(self, p, q, axis=X):
        """Projected separation along a unit world axis. Returns length and residual pixels."""
        d = self.axes @ np.asarray(unit(axis))
        observed = np.asarray(q)-p
        if d@d < 1e-8:
            raise ValueError("Axis points into view")
        length = float(d@observed/(d@d))
        return abs(length), float(np.linalg.norm(observed-d*length))


def fair(rows, steps=3):
    """Shape-preserving interpolation for paths or corresponding section loops."""
    a = np.asarray(rows, dtype=float)
    if len(a) < 2 or not 1 <= steps <= 32 or not np.isfinite(a).all():
        raise ValueError("Expected finite coordinates, at least two stations and 1..32 steps")
    delta = np.diff(a,axis=0)
    d = np.zeros_like(a)
    d[0], d[-1] = delta[0], delta[-1]
    u, v = delta[:-1], delta[1:]
    np.divide(2*u*v, u+v, out=d[1:-1], where=u*v>0)
    result = []
    for j in range(len(a)-1):
        for k in range(steps):
            t = k/steps
            result.append(a[j]+t*t*(3-2*t)*delta[j]+t*(1-t)*((1-t)*d[j]-t*d[j+1]))
    return [p.tolist() for p in result+[a[-1]]]




class Part:
    """One movable pivot. Primitives are combined without losing material assignments."""

    def __init__(self, name, pivot=(0, 0, 0)):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) or any(p.name.lower() == name.lower() for p in _parts):
            raise ValueError("Expected a unique ASCII node name: " + name)
        self.name, self.pivot = name, Vector(pivot)
        self.verts, self.faces, self.mats = [], [], []
        self.cutters = []
        self.traced = False
        self._copy_source = None
        self._copy_kind = None
        self._copy_mirrored = False
        self._copy_matrix = None
        self._array_groups = []
        self._face_array_slice = []
        _parts.append(self)

    def mesh(self, vertices, faces, material):
        start = len(self.verts)
        self.verts.extend(Vector(p) for p in vertices)
        for i, face in enumerate(faces):
            self.faces.append(tuple(int(k) + start for k in face))
            self.mats.append(material[i] if isinstance(material, (list, tuple)) else material)
            self._face_array_slice.append(-1)
        return self

    def loft(self, rings, material, caps=True):
        """Explicit closed section loops, same order, without duplicate endpoint."""
        k, n = len(rings), len(rings[0])
        if k < 2 or n < 3 or any(len(row) != n for row in rings):
            raise ValueError("A loft needs matching section sizes")
        faces, materials = [], []
        for j in range(k - 1):
            m = material[j] if isinstance(material, (list, tuple)) else material
            for i in range(n):
                a, b = j * n + i, j * n + (i + 1) % n
                faces.append((a, b, b + n, a + n))
                materials.append(m)
        if caps:
            faces.extend((tuple(reversed(range(n))), tuple(range((k - 1) * n, k * n))))
            materials.extend((materials[0], materials[-1]))
        return self.mesh([p for row in rings for p in row], faces, materials)

    def turn(self, center, axis, profile, material, n=24, caps=True):
        w = unit(axis)
        return self.loft([ring(Vector(center) + w * z, w, r, n) for z, r in profile], material, caps)

    def cylinder(self, center, axis, radius, length, material, n=24, bevel=0):
        h = length / 2
        if bevel == "auto":
            bevel = min(radius, h)*.115
        d = min(bevel, radius * .45, h * .65)
        profile = [(-h, radius), (h, radius)]
        if d > 0:
            profile = [(-h, radius-d), (-h+d, radius), (h-d, radius), (h, radius-d)]
        return self.turn(center, axis, profile, material, n)

    def pipe(self, points, radius, material, n=12, caps=True):
        pts = [Vector(q) for q in points]
        if len(pts) < 2:
            raise ValueError("Sweep needs a path")
        rings = []
        u = None
        for i, p in enumerate(pts):
            w = unit(pts[min(i+1, len(pts)-1)] - pts[max(i-1, 0)])
            if u is None or abs(u.dot(w)) > .999:
                u = frame(w)[0]
            u = unit(u - u.dot(w) * w)
            v = w.cross(u)
            r = radius[i] if isinstance(radius, (list, tuple)) else radius
            if r <= 0:
                raise ValueError("Sweep radius must be positive")
            rings.append([p + r * (u * math.cos(t) + v * math.sin(t)) for t in (j * TAU / n for j in range(n))])
        return self.loft(rings, material, caps)

    def box(self, center, size, material, bevel=0, rotation=(0, 0, 0), segments=2):
        from mathutils import Euler

        b = bmesh.new()
        try:
            bmesh.ops.create_cube(b, size=1)
            for v in b.verts:
                v.co = Vector(tuple(a * s for a, s in zip(v.co, size)))
            if bevel == "auto":
                bevel = min(size)*.075
            if bevel:
                bmesh.ops.bevel(b, geom=list(b.edges), offset=min(bevel, min(size)*.48),
                                segments=segments, profile=.5, affect="EDGES")
            b.verts.index_update()
            R = Euler(rotation).to_matrix()
            return self.mesh([Vector(center) + R @ v.co for v in b.verts],
                             [tuple(v.index for v in f.verts) for f in b.faces], material)
        finally:
            b.free()

    def shell(self, center, axis, profile, wall, material, n=24, inside=None):
        """Watertight open-ended revolved wall with separate inner faces and annular rims."""
        if len(profile)<2 or wall<=0 or any(r<=wall for _,r in profile):
            raise ValueError("Wall must be positive and smaller than all radii")
        w = unit(axis)
        outer = list(profile)
        rows = outer + [(z,r-wall) for z,r in reversed(outer)]
        points = [v for z,r in rows for v in ring(Vector(center)+w*z,w,r,n)]
        faces, mats = [], []
        for i in range(len(rows)):
            base = i*n
            other = (i+1)%len(rows)*n
            for j in range(n):
                k=(j+1)%n
                faces.append((base+j,base+k,other+k,other+j))
                mats.append(inside if inside is not None and len(outer)<=i<len(rows)-1 else material)
        return self.mesh(points,faces,mats)

    def patch(self, grid, thickness, material, edge=None):
        """Solidify a rectangular grid along local vertex normals. First layer stays fixed."""
        a = np.asarray(grid,dtype=float)
        if a.ndim!=3 or min(a.shape[:2])<2 or a.shape[2]!=3 or thickness<=0 or not np.isfinite(a).all():
            raise ValueError("Expected a rectangular 3D grid, positive thickness")
        m,n,_ = a.shape
        dy,dx = np.gradient(a,axis=(0,1))
        normals = np.cross(dx,dy)
        length = np.linalg.norm(normals,axis=-1,keepdims=True)
        if np.any(length < 1e-10):
            raise ValueError("Collapsed grid point")
        b = a-thickness*normals/length
        vertices = np.vstack([a.reshape(-1,3),b.reshape(-1,3)])
        count = m*n
        faces, mats = [], []
        side = material if edge is None else edge
        for i in range(m-1):
            for j in range(n-1):
                k=i*n+j
                face=(k,k+1,k+n+1,k+n)
                faces.extend([face,tuple(count+v for v in reversed(face))])
                mats.extend([material,side])
        border = [*range(n), *range(2*n-1,count,n), *range(count-2,count-n-1,-1), *range(count-2*n,0,-n)]
        for k,j in zip(border,border[1:]+border[:1]):
            faces.append((j,k,k+count,j+count))
            mats.append(side)
        return self.mesh(vertices,faces,mats)

    def slot(self, center, axis, along, length, width, depth, segments=6):
        """Capsule-shaped negative volume, centred in the wall. Axis is the cut direction."""
        if not length>width>0 or depth<=0 or not 2<=segments<=48:
            raise ValueError("Expected length > width > 0, positive depth, 2..48 segments")
        w=unit(axis)
        u=unit(unit(along)-w*unit(along).dot(w))
        v=w.cross(u)
        points=[]
        for side in [1,-1]:
            for j in range(segments+1):
                t=math.pi*(j/segments-.5)
                points.append(Vector(center)+side*(u*((length-width)*.5+math.cos(t)*width*.5)+v*(math.sin(t)*width*.5)))
        n=len(points)
        vertices=[p+w*z for z in (-depth*.5,depth*.5) for p in points]
        faces=[(j,(j+1)%n,n+(j+1)%n,n+j) for j in range(n)]
        faces.extend([tuple(reversed(range(n))),tuple(range(n,2*n))])
        self.cutters.append((vertices,faces))
        return self



    def _sheet(self):
        if VIEWS is None:
            raise ValueError("This job has no turnaround views. Call asset_views first.")
        return VIEWS

    def form(self, material, axis=Z, front=None, side=None, top=None, back=None, power=2.0,
             steps=40, n=32, color=None, caps=True):
        """Solid traced from two drawings that both show `axis`.

        Each argument is that view's box (u0, v0, u1, v1) or True for the whole
        drawing. Sections along the axis take one extent from each drawing.
        power 2 is elliptical, 4 rounded, 10 nearly boxy.
        """
        sheet = self._sheet()
        k = max(range(3), key=lambda i: abs(unit(axis)[i]))
        given = [(view, None if box is True else box, color)
                 for view, box in (("front", front), ("back", back), ("side", side), ("top", top)) if box is not None]
        if not 1 <= len(given) <= 2:
            raise ValueError("form needs one or two views that show the axis")
        rings = studio_views.form_rings(sheet, k, given[0], given[1] if len(given) > 1 else None, power, steps, n)
        self.traced = True
        return self.loft([[Vector(p) for p in ring] for ring in rings], material, caps)

    def trace(self, material, view, depth, box=None, color=None, tol=60, detail=0.004, round=0, edge=None):
        """A region of one drawing, holes included, between two coordinates along
        the view direction (front and back: y, side: x, top: z). Flat-sided by
        default. round 0..1 bends both faces down to the outline, from a rounded
        rim to a fully rounded cross-section. edge ("left", "right", "top",
        "bottom" as drawn) thins it linearly to a sharp edge on that side."""
        vertices, faces = studio_views.prism(self._sheet(), view, box, depth, color, tol, detail, round, edge)
        self.traced = True
        return self.mesh(vertices, faces, material)

    def tubes(self, material, view, depth, box=None, color=None, tol=60, radius=None, along="v", n=12):
        """Round tubes along the centre lines of a region of one drawing, as thick
        as drawn unless radius is given. depth is one coordinate along the view
        direction, or [(position, depth), ...] read off another view, interpolated
        along the drawing's v axis (or u with along="u")."""
        runs, joints = studio_views.tubes(self._sheet(), view, box, color, tol, depth, radius, along)
        for points, r in runs:
            self.pipe(points, r, material, n)
        for centre, r in joints:
            self.ball(centre, r, material, n)
        self.traced = True
        return self

    def ball(self, center, radius, material, n=16):
        b = bmesh.new()
        try:
            bmesh.ops.create_uvsphere(b, u_segments=max(n, 6), v_segments=max(n // 2, 4), radius=radius)
            b.verts.index_update()
            return self.mesh([Vector(center) + v.co for v in b.verts],
                             [tuple(v.index for v in f.verts) for f in b.faces], material)
        finally:
            b.free()

    def copy(self, name, matrix):
        m = matrix.to_4x4()
        out = Part(name, m @ self.pivot)
        indices = self.faces if m.determinant() > 0 else [row[::-1] for row in self.faces]
        out.mesh([m @ p for p in self.verts], indices, self.mats)
        out.traced = self.traced
        out.cutters = [([m @ p for p in verts], faces if m.determinant()>0 else [row[::-1] for row in faces])
                       for verts, faces in self.cutters]
        # Track copy provenance for shared-island UV/paint deduplication (Item 3)
        if self._copy_source is not None and self._copy_matrix is not None:
            prev_m = Matrix(self._copy_matrix)
            full_m = m @ prev_m
            out._copy_source = self._copy_source
            out._copy_mirrored = bool(full_m.determinant() < 0)
            out._copy_kind = "mirror" if out._copy_mirrored else "copy"
            out._copy_matrix = [[float(v) for v in row] for row in full_m]
        else:
            out._copy_source = self.name
            out._copy_mirrored = bool(m.determinant() < 0)
            out._copy_kind = "mirror" if out._copy_mirrored else "copy"
            out._copy_matrix = [[float(v) for v in row] for row in m]
        return out

    def mirror(self, name, axis=0):
        factors = [1, 1, 1, 1]
        factors[axis] = -1
        return self.copy(name, Matrix.Diagonal(factors))

    def array(self, count, axis=Z, center=(0, 0, 0)):
        """Repeat current geometry around an axis inside this part."""
        if not 1 <= count <= 512:
            raise ValueError("Array count must be between 1 and 512")
        verts, faces, mats = list(self.verts), list(self.faces), list(self.mats)
        cutters = list(self.cutters)
        c = Vector(center)
        u_axis = unit(axis)
        base_face_count = len(faces)
        if count > 1 and base_face_count > 0:
            # Mark canonical slice 0 on existing faces
            for fi in range(base_face_count):
                if fi < len(self._face_array_slice):
                    self._face_array_slice[fi] = 0
        for i in range(1, count):
            R = Matrix.Rotation(i * TAU / count, 3, u_axis)
            start_f = len(self.faces)
            self.mesh([c + R @ (p-c) for p in verts], faces, mats)
            if count > 1:
                for fi in range(start_f, len(self._face_array_slice)):
                    self._face_array_slice[fi] = i
            self.cutters.extend(([c + R @ (p-c) for p in vs],fs) for vs,fs in cutters)
        if count > 1 and base_face_count > 0:
            self._array_groups.append({
                "count": int(count),
                "axis": [float(u_axis.x), float(u_axis.y), float(u_axis.z)],
                "center": [float(c.x), float(c.y), float(c.z)],
                "base_faces": int(base_face_count),
            })
        return self

    def bore(self, center, axis, radius, length, n=24):
        off = unit(axis) * (length / 2)
        v = ring(Vector(center) - off, axis, radius, n) + ring(Vector(center) + off, axis, radius, n)
        f = [(i, (i+1) % n, n+(i+1) % n, n+i) for i in range(n)]
        self.cutters.append((v, f + [list(reversed(range(n))), list(range(n, 2*n))]))
        return self

    def _emit(self, scale, uv_scale, crease):
        if not self.faces:
            raise ValueError("Empty part " + self.name)
        mesh = bpy.data.meshes.new(self.name)
        mesh.from_pydata([(v-self.pivot)*scale for v in self.verts], [], self.faces)
        mesh.update()
        slots = {}
        for face, mat in zip(mesh.polygons, self.mats):
            if mat.name not in slots:
                slots[mat.name] = len(slots)
                mesh.materials.append(mat)
            face.material_index = slots[mat.name]
        ob = bpy.data.objects.new(self.name, mesh)
        bpy.context.collection.objects.link(ob)
        ob.location = self.pivot * scale
        for vs, fs in self.cutters:
            tool = bpy.data.meshes.new("Cut")
            tool.from_pydata([v * scale for v in vs], [], fs)
            tool.update()
            cutter = bpy.data.objects.new("Cut", tool)
            bpy.context.collection.objects.link(cutter)
            mod = ob.modifiers.new("Recess", "BOOLEAN")
            mod.object, mod.operation, mod.solver = cutter, "DIFFERENCE", "EXACT"
            bpy.context.view_layer.objects.active = ob
            bpy.ops.object.modifier_apply(modifier=mod.name)
            bpy.data.objects.remove(cutter, do_unlink=True)
            mesh = ob.data
        # Exact boolean cuts can introduce a blank material slot. Use the
        # parent surface finish for the new wall instead of exporting white.
        if self.cutters:
            for index, material in enumerate(mesh.materials):
                if material is None:
                    mesh.materials[index] = self.mats[0]
        bm = bmesh.new()
        bm.from_mesh(mesh)
        if not bm.faces:
            bm.free()
            raise ValueError("No faces remain in " + self.name)
        if self._array_groups and not self.cutters and len(bm.faces) == len(self._face_array_slice):
            arr_layer = bm.faces.layers.int.new("studio_array_copy")
            for f, sl in zip(bm.faces, self._face_array_slice):
                f[arr_layer] = int(sl)
        # Exact intersections at existing seams and traced outlines can leave
        # edges only a few float32 steps long. Collapse connected slivers
        # before UV projection, without welding nearby independent layers.
        span = max(abs(c) for vert in bm.verts for c in vert.co)
        tolerance = max(1e-10, span * 2e-6)
        sliver = self.cutters or self.traced
        if sliver:
            bmesh.ops.dissolve_degenerate(bm, edges=list(bm.edges), dist=tolerance)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bmesh.ops.triangulate(bm, faces=list(bm.faces), quad_method="BEAUTY", ngon_method="BEAUTY")
        if sliver:
            bmesh.ops.dissolve_degenerate(bm, edges=list(bm.edges), dist=tolerance)
            bmesh.ops.triangulate(bm, faces=list(bm.faces), quad_method="BEAUTY", ngon_method="BEAUTY")
            # Collinear corners survive an edge-length test. A triangle without area shows nothing.
            flat = [f for f in bm.faces if f.calc_area() < tolerance * tolerance]
            if flat:
                bmesh.ops.delete(bm, geom=flat, context="FACES_ONLY")
        bm.normal_update()
        uv = bm.loops.layers.uv.verify()
        for edge in bm.edges:
            edge.smooth = edge.is_manifold and edge.calc_face_angle(0) < math.radians(crease)
        for f in bm.faces:
            drop = max(range(3), key=lambda i: abs(f.normal[i]))
            axes = ((1, 2), (0, 2), (0, 1))[drop]
            for loop in f.loops:
                p = loop.vert.co + ob.location
                loop[uv].uv = tuple(p[k] / uv_scale for k in axes)
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        if self._copy_source is not None:
            import json as _json
            ob["studio_copy_source"] = str(self._copy_source)
            ob["studio_copy_kind"] = str(self._copy_kind or "copy")
            ob["studio_copy_mirrored"] = bool(self._copy_mirrored)
            if self._copy_matrix is not None:
                m_scaled = [row[:] for row in self._copy_matrix]
                for r_i in range(3):
                    m_scaled[r_i][3] *= float(scale)
                ob["studio_copy_matrix"] = _json.dumps(m_scaled)
        if self._array_groups:
            import json as _json
            scaled_groups = []
            for g in self._array_groups:
                sg = dict(g)
                sg["center"] = [float(v) * float(scale) for v in g["center"]]
                scaled_groups.append(sg)
            ob["studio_array_groups"] = _json.dumps(scaled_groups)
        return ob


def finish(
    scale=1.0,
    uv_scale=.45,
    crease=43,
    separate_caps=True,
    texture=True,
    texture_size=None,
    materials=None,
):
    """Emit all buffered parts once and run the Standard Material Process.

    When explicit `materials` are supplied (via `finish(materials=...)` or `asset_preview(params={"materials": ...})`),
    runs Stages 1-4 strictly (stopping if any part lacks an authored layer stack). When no `materials` are
    supplied yet (geometry-only preview), runs Stages 1-2 to emit per-part measurements and concept crops
    so the agent can author explicit materials for every part (no grey fallback, no auto-assignment).
    """
    if scale <= 0 or uv_scale <= 0:
        raise ValueError("scale and uv_scale must be positive")
    if separate_caps:
        for part in _parts:
            count = _separate_inlays(part.verts, part.faces, part.mats)
            if count:
                print(f"Separated {count} coincident inlays on {part.name}")
    result = [part._emit(scale, uv_scale, crease) for part in _parts]
    if separate_caps and (lifted := _separate_overlays(result)):
        print(f"Separated {lifted} co-facing overlay triangles")
    _parts.clear()

    if texture and result:
        import studio_materials

        eff_budget = dict(_STUDIO_BUDGET) if isinstance(_STUDIO_BUDGET, dict) else {}
        if texture_size is not None:
            eff_budget["atlasSize"] = int(texture_size)
        elif _STUDIO_PREVIEW:
            eff_budget.setdefault("texMax", 1024)
            eff_budget.setdefault("texelDensity", 512)
        else:
            eff_budget.setdefault("texMax", 2048)
            eff_budget.setdefault("texelDensity", 1024)

        merged_mats = {}
        if isinstance(materials, dict):
            merged_mats.update(materials)
        if isinstance(_STUDIO_MATERIALS, dict):
            merged_mats.update(_STUDIO_MATERIALS)

        report_path = _STUDIO_MATERIAL_REPORT or str(Path(__file__).with_name("material_plan.json"))
        crops_dir = _STUDIO_CROPS_DIR or str(Path(report_path).resolve().parent / "part_crops")

        if merged_mats:
            report = studio_materials.apply_material_process(
                result,
                budget=eff_budget,
                materials=merged_mats,
                sheet=VIEWS,
                crops_dir=crops_dir,
                auto_unwrap=True,
                crease_deg=crease,
                ao_samples=6 if _STUDIO_PREVIEW else 8,
                thickness_samples=4,
                bevel_samples=4,
            )
            report["status"] = "textured"
            report["missingParts"] = []
        else:
            # Geometry-only pass: compute measurements & concept crops for every part, no auto-assignment!
            meas = studio_materials.measure_scene_parts(
                result,
                sheet=VIEWS,
                crops_dir=crops_dir,
                budget=eff_budget,
                auto_unwrap=True,
                crease_deg=crease,
                ao_samples=4,
                thickness_samples=4,
                bevel_samples=2,
            )
            missing_parts = studio_materials._required_part_keys_from_blender(result)
            report = {
                "status": "awaiting_authored_materials",
                "missingParts": missing_parts,
                "ready": meas["ready"],
                "partMeasurements": meas["parts"],
                "materialPlan": {},
                "textureSets": [],
            }
        try:
            Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        except OSError:
            pass
    return result
