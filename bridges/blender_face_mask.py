"""An anatomical quad disk and a calibrated rest-surface fitting/stitching pass."""
import math

import numpy as np


def _disk(x, y):
    return np.array([x * math.sqrt(max(0, 1 - y*y/2)), y * math.sqrt(max(0, 1 - x*x/2))])


def _build_concentric_face_mask_mesh():
    """Recursively inset quad disks in a shared grid. Each annulus is a closed edge cycle.

    Coordinates are image-right and image-down. Eye and mouth centres are quad-filled
    so a character with painted or closed eyelids/lips keeps its underlying skin.
    """
    vertices, faces, loops, anchors = [], [], {}, {}

    def vertex(xy):
        vertices.append(xy)
        return len(vertices) - 1

    def shell(box, mapping, outer, name, scales, children=()):
        x0, y0, x1, y1 = box
        grid_keys = ([(x, y0) for x in range(x0, x1)] + [(x1, y) for y in range(y0, y1)] +
                     [(x, y1) for x in range(x1, x0, -1)] + [(x0, y) for y in range(y1, y0, -1)])
        def mapped(x, y, scale):
            u, v = 2*(x-x0)/(x1-x0)-1, 2*(y-y0)/(y1-y0)-1
            dx, dy = _disk(u, v) * scale
            return mapping((dx+1)*(x1-x0)/2+x0, (dy+1)*(y1-y0)/2+y0)

        rings = []
        previous = outer
        for scale in scales:
            ring = [vertex(mapped(x, y, scale)) for x, y in grid_keys]
            if previous is not None:
                for i in range(len(ring)):
                    j = (i+1) % len(ring)
                    faces.append((previous[i], previous[j], ring[j], ring[i]))
            rings.append(ring)
            previous = ring
        loops[name] = rings
        grid = dict(zip(grid_keys, previous))

        def at(x, y):
            if (x, y) not in grid:
                grid[x, y] = vertex(mapped(x, y, scales[-1]))
            return grid[x, y]

        for y in range(y0, y1):
            for x in range(x0, x1):
                if not any(a <= x < c and b <= y < d for (a,b,c,d), *_ in children):
                    faces.append((at(x,y), at(x+1,y), at(x+1,y+1), at(x,y+1)))
        for child_box, child_name, child_scales, sub in children:
            a,b,c,d = child_box
            perimeter = ([at(x,b) for x in range(a,c)] + [at(c,y) for y in range(b,d)] +
                         [at(x,d) for x in range(c,a,-1)] + [at(a,y) for y in range(d,b,-1)])
            shell(child_box, lambda x,y: mapped(x,y,scales[-1]), perimeter, child_name, child_scales, sub)

    eyes = [((-7,-7,-1,-3), 'right_eye', (.97,.82,.67,.55), ()),
            ((1,-7,7,-3), 'left_eye', (.97,.82,.67,.55), ())]
    muzzle = [((-3,-1,3,2), 'nose', (.92,.72), ()),
              ((-5,3,5,7), 'mouth', (.98,.84,.68,.49), ())]
    shell((-9,-11,9,11), lambda x,y: np.array([x/9,y/11]), None, 'jaw', (1.,.96,.91),
          [((-8,-9,8,-2), 'goggles', (.96,), eyes),
           ((-7,-2,7,9), 'muzzle', (.95,), muzzle)])

    def mark(name, ring, correspondences):
        ids = loops[name][ring]
        points = np.array([vertices[i] for i in ids])
        center = (points.max(0)+points.min(0))/2
        unit = (points-center) / np.maximum(points.max(0)-center, 1e-6)
        for angle, landmark in correspondences:
            direction = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
            i = ids[np.argmin(np.linalg.norm(unit-direction, axis=1))]
            anchors[i] = landmark

    mark('right_eye', -1, [(180,33),(225,160),(270,159),(315,158),(0,133),(45,153),(90,145),(135,144)])
    mark('left_eye', -1, [(0,263),(315,387),(270,386),(225,385),(180,362),(135,380),(90,374),(45,373)])
    mark('mouth', -2, [(180,61),(225,37),(270,0),(315,267),(0,291),(45,321),(90,17),(135,91)])
    mark('nose', -1, [(180,98),(270,4),(0,327),(90,2)])
    mark('jaw', 0, [(180,234),(215,54),(270,10),(325,284),(0,454),(38,397),(90,152),(142,172)])
    mark('goggles', 0, [(220,70),(250,105),(290,334),(320,300)])
    xy = np.array(vertices)
    # Give the canonical surface depth so all four affine terms of the 3-D spline have rank.
    depth = -.15*(xy*xy).sum(1) + .12*np.exp(-12*(xy*xy).sum(1))
    return np.column_stack((xy, depth)), faces, loops, anchors


def _tps_warp(points, control, target):
    """Order-two polyharmonic spline in R3 (radial kernel -r), with affine tail."""
    origin = control.mean(0)
    scale = max(float(np.ptp(control, axis=0).max()), 1e-8)
    control, points = (control-origin)/scale, (points-origin)/scale
    def kernel(a, b):
        return -np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    n = len(control)
    affine = np.column_stack((np.ones(n), control))
    system = np.block([[kernel(control, control) + np.eye(n)*1e-6, affine],
                       [affine.T, np.zeros((4,4))]])
    coeff = np.linalg.solve(system, np.vstack((target, np.zeros((4,3)))))
    return kernel(points, control) @ coeff[:n] + np.column_stack((np.ones(len(points)), points)) @ coeff[n:]


def _fit_contours(projected, canonical, faces, loops, controls, coords, guide):
    """Relax the TPS projection around explicit eyelid, vermilion and jaw contours."""
    uv = projected.copy()
    fixed = set(controls)

    def ring_angles(ids):
        xy = canonical[ids,:2]
        middle = (xy.max(0)+xy.min(0))/2
        delta = (xy-middle)/np.maximum(np.ptp(xy,axis=0),1e-9)
        return np.arctan2(delta[:,1],delta[:,0])

    def sample(contour, angle):
        points = np.array(contour)
        center = (points.max(0)+points.min(0))/2
        delta = (points-center)/np.maximum(np.ptp(points,axis=0),1e-9)
        phi = np.arctan2(delta[:,1],delta[:,0])
        return np.column_stack([np.interp(angle,phi,points[:,i],period=2*math.pi) for i in (0,1)])

    landmarks = guide['landmarks_uv']
    for key, indices in [('left_eye',[263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466]),
                         ('right_eye',[33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246])]:
        contour = np.array(coords)[indices]
        width = np.ptp(contour[:,0])
        for j,ring in enumerate(loops[key]):
            angle = ring_angles(ring)
            outward = np.stack((np.cos(angle)*.19, np.sin(angle)*.23),axis=1)
            uv[ring] = sample(contour, angle) + outward*width*(3-j)/3
            fixed.update(ring)
    for j,ring in enumerate(loops['mouth']):
        angle = ring_angles(ring)
        outer = sample(landmarks['outer_lip'],angle)
        inner = sample(landmarks['inner_lip'],angle)
        width = np.ptp(outer[:,0])
        if j == 3:
            # Closed lips still have finite thickness in the filled recessed loop.
            uv[ring] = .64*inner + .36*outer
        else:
            uv[ring] = outer + width*.10*(2-j)*np.column_stack((np.cos(angle),np.sin(angle)))
        fixed.update(ring)
    # Start with the 3-D TPS positions and solve the remaining tangent degrees of
    # freedom with positive edge weights, holding every authored feature ring fixed.
    fixed.update(loops['jaw'][0])
    free = np.ones(len(uv),dtype=bool)
    free[list(fixed)] = False
    quads = np.array(faces)
    pairs = np.unique(np.sort(np.stack((quads.ravel(), np.roll(quads,1,axis=1).ravel()),axis=1),axis=1),axis=0)
    left,right = np.vstack((pairs,pairs[:,::-1])).T
    w = 1/np.maximum(np.linalg.norm(canonical[left,:2]-canonical[right,:2],axis=1),1e-5)
    norm = np.bincount(left,weights=w,minlength=len(uv))
    for _ in range(120):
        average = np.column_stack([np.bincount(left,weights=w*uv[right,i])/norm for i in (0,1)])
        uv[free] += .72*(average[free]-uv[free])
    return _untangle_uv(uv,canonical,faces,list(set(controls)-set(loops['goggles'][0])))


def _untangle_uv(uv, canonical, faces, locked):
    """Project violated quad-corner area constraints while pinning anatomical anchors."""
    polygons = np.array(faces)
    triangles = np.concatenate([polygons[:, [i, (i+1)%4, (i+2)%4]] for i in range(4)])
    mobile = np.ones(len(uv))
    mobile[locked] = 0
    uv = uv.copy()
    def areas(coords):
        a,b,c = coords[triangles].transpose(1,0,2)
        return (b[:,0]-a[:,0])*(c[:,1]-a[:,1]) - (b[:,1]-a[:,1])*(c[:,0]-a[:,0])
    minimum = np.maximum(areas(canonical[:,:2]), 1e-8) * .08 * np.prod(np.ptp(uv, axis=0))/4
    for _ in range(5000):
        deficit = minimum - areas(uv)
        bad = deficit > 0
        if not np.any(bad):
            return uv
        idx = triangles[bad]
        q = uv[idx]
        delta = np.roll(q, -1, axis=1) - np.roll(q, 1, axis=1)
        grad = np.stack((delta[:,:,1], -delta[:,:,0]), axis=2) * mobile[idx,None]
        gain = deficit[bad]/np.maximum((grad*grad).sum((1,2)), 1e-16)
        change = np.zeros_like(uv)
        np.add.at(change, idx.ravel(), (grad * gain[:,None,None]).reshape(-1,2))
        count = np.maximum(1, np.bincount(idx.ravel(), minlength=len(uv)))
        uv += 1.1 * change / count[:,None]
    if np.any(areas(uv) <= 0):
        raise ValueError("Landmark constraints fold the projected face")
    return uv


def _inset_to_hole(uv, rim, boundary, margin, protected_boundary):
    """Keep the patch within the first visible body boundary along each radial line."""
    center = (rim.max(0)+rim.min(0))/2
    angles = np.arange(720)*2*math.pi/720
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    def radial_extent(segments):
        a = segments[:,0]-center
        edge = segments[:,1]-segments[:,0]
        def cross(a,b):
            return a[...,0]*b[...,1]-a[...,1]*b[...,0]
        den = cross(directions[:,None],edge)
        den[np.abs(den)<1e-12] = np.nan
        t = cross(a,edge)/den
        s = cross(a,directions[:,None])/den
        return np.where((s>=0)&(s<=1)&(t>0),t,np.inf).min(1)
    body = radial_extent(boundary)
    face = radial_extent(np.stack([rim,np.roll(rim,-1,axis=0)],axis=1))
    if not np.isfinite(body).all() or not np.isfinite(face).all():
        raise ValueError("Body cut does not enclose the face centre")
    safe = np.minimum.reduce([np.roll(body,k) for k in range(-5,6)])*margin
    limit = np.minimum(face,safe)
    delta = uv-center
    r = np.linalg.norm(delta,axis=1)
    phi = np.arctan2(delta[:,1],delta[:,0])
    outer = np.interp(phi,angles,face,period=2*math.pi)
    end = np.interp(phi,angles,limit,period=2*math.pi)
    core = radial_extent(protected_boundary)
    start = np.minimum(end*.98, np.interp(phi,angles,core,period=2*math.pi))
    amount = np.clip((r-start)/np.maximum(outer-start,1e-10),0,1)
    adjusted = r - amount*(outer-end)
    return center + delta*(adjusted/np.maximum(r,1e-10))[:,None]


def _planar_seam(bm, border, inner, project):
    """Constrained triangulation of the actual two contours, including unequal counts."""
    from mathutils.geometry import delaunay_2d_cdt
    neighbors = {}
    for e in border:
        a,b = e.verts
        neighbors.setdefault(a,[]).append(b)
        neighbors.setdefault(b,[]).append(a)
    if any(len(ns)!=2 for ns in neighbors.values()):
        return []
    outer = [next(iter(neighbors))]
    previous = None
    while True:
        next_vert = next(v for v in neighbors[outer[-1]] if v != previous)
        if next_vert == outer[0]:
            break
        if len(outer)>=len(border):
            return []
        previous = outer[-1]
        outer.append(next_vert)
    if len(outer)!=len(border):
        return []
    verts = outer + inner
    positions = [project(v.co) for v in verts]
    contours = [list(range(len(outer))),list(range(len(outer),len(verts)))]
    for contour in contours:
        poly = np.array([positions[i] for i in contour])
        if np.sum(poly[:,0]*np.roll(poly[:,1],-1)-poly[:,1]*np.roll(poly[:,0],-1))<0:
            contour.reverse()
    _,_,triangles,ids,_,regions = delaunay_2d_cdt(positions, [], contours, 1, 1e-8)
    if any(len(v)!=1 for v in ids):
        # An overhanging brow can fold the same clipping plane through several
        # depths. Match the ordered contours by angle so seams stay local in 3-D.
        center = np.mean([project(v.co) for v in inner], axis=0)
        def ordered(contour):
            loop = [verts[i] for i in contour]
            xy = np.array([project(v.co) for v in loop])-center
            phase = np.mod(np.arctan2(xy[:,1],xy[:,0]),2*math.pi)
            start = np.argmin(phase)
            loop = loop[start:]+loop[:start]
            angles = np.maximum.accumulate(np.unwrap(np.roll(phase,-start)))
            return loop+[loop[0]],np.r_[angles,angles[0]+2*math.pi]
        a,pa = ordered(contours[0])
        b,pb = ordered(contours[1])
        i=j=0
        sewn = []
        while i<len(a)-1 or j<len(b)-1:
            if j==len(b)-1 or (i<len(a)-1 and pa[i+1]<=pb[j+1]):
                face = (a[i],a[i+1],b[j])
                i+=1
            else:
                face = (a[i],b[j+1],b[j])
                j+=1
            sewn.append(bm.faces.new(face))
        return sewn
    return [bm.faces.new([verts[ids[i][0]] for i in tri]) for tri,region in zip(triangles,regions)
            if 0 in region and 1 not in region]


def _convex_hull(points):
    points = sorted(set(tuple(p) for p in points))
    def half(sequence):
        result = []
        for p in sequence:
            while len(result)>=2:
                a,b = result[-2:]
                if (b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0]) > 1e-10:
                    break
                result.pop()
            result.append(p)
        return result
    return np.array(half(points)[:-1]+half(reversed(points))[:-1])


def _stitch(obj, points, faces, perimeter, protected, project, ray, surface, scale,
            *, compact, feature_outline):
    """Cut a closed polygon into the visible low surface and triangulate the transition.

    Splitting at the actual outline keeps coarse quads from straddling the eye sockets.
    Flooding only the component reached by the central camera ray preserves rear shells.
    """
    import bmesh
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    uv = np.array([project(p) for p in points])
    rim = uv[perimeter]
    center = (rim.max(0)+rim.min(0))/2
    if compact:
        # A hood may occupy the outer oval. Keep an envelope around the visible
        # features with just enough forehead/cheek/chin to accommodate the final rings.
        vmin,vmax = rim.min(0),rim.max(0)
        span = vmax-vmin
        hull = _convex_hull(np.vstack((uv[feature_outline],center+span*np.array([
            [0,-.42],[-.39,.02],[.39,.02],[-.25,.34],[.25,.34],[0,.46]]))))
        hull = center+1.04*(hull-center)
        edges = np.stack((hull,np.roll(hull,-1,axis=0)),axis=1)
        core = _convex_hull(uv[protected])
        adjusted = _inset_to_hole(uv,rim,edges,.99,np.stack((core,np.roll(core,-1,axis=0)),axis=1))
        adjusted[protected] = uv[protected]
        uv = _untangle_uv(adjusted,uv,faces,protected)
    else:
        uv = _untangle_uv(uv,uv,faces,protected)
    positions = [surface(q) for q in uv]
    if any(p is None for p in positions):
        raise ValueError("Facial patch extends past the visible surface")
    rim = uv[perimeter]
    outline = _convex_hull(rim)
    outline = center+(outline-center)*(1.045 if compact else 1.075)
    minimum, maximum = outline.min(0),outline.max(0)
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        candidate = bm.faces.layers.int.new("Face cut candidate")
        tight = bm.verts.layers.float.new("Face projection")
        lower,upper = minimum-.02,maximum+.02
        eye,direction = ray(center)
        depths = [(p-eye).dot(direction) for p in positions]
        padding = scale*float(np.ptp(uv,axis=0).max())*.22
        near,far = min(depths)-padding,max(depths)+padding
        for f in bm.faces:
            if not near <= (f.calc_center_median()-eye).dot(direction) <= far:
                continue
            pts = np.array([project(v.co) for v in f.verts])
            if np.all(pts.max(0)>=lower) and np.all(pts.min(0)<=upper):
                f[candidate]=1
        for a,b in zip(outline,np.roll(outline,-1,axis=0)):
            # Clip only faces touched by this finite segment, retaining outer body topology.
            lo,hi = np.minimum(a,b)-1e-7,np.maximum(a,b)+1e-7
            active = []
            for f in bm.faces:
                if not f[candidate]:
                    continue
                pts = np.array([project(v.co) for v in f.verts])
                if np.all(pts.max(0)>=lo) and np.all(pts.min(0)<=hi):
                    active.append(f)
            if active:
                edges = {e for f in active for e in f.edges}
                geom = active+list(edges)+list({v for e in edges for v in e.verts})
                origin, direction = ray(a)
                normal = (ray(b)[0]-origin).cross(direction).normalized()
                bmesh.ops.bisect_plane(bm,geom=geom,plane_co=origin,plane_no=normal,
                                       dist=max(scale*1e-8,1e-10))
        sides=np.roll(outline,-1,axis=0)-outline
        def inside(p):
            v = p-outline
            return np.all(sides[:,0]*v[:,1]-sides[:,1]*v[:,0]>=-1e-9)
        inside_faces = {f for f in bm.faces if f[candidate] and inside(project(f.calc_center_median()))}
        bm.faces.index_update()
        bm.faces.ensure_lookup_table()
        idx = BVHTree.FromBMesh(bm).ray_cast(*ray(center))[2]
        if idx is None or bm.faces[idx] not in inside_faces:
            raise ValueError("No body surface beneath the face centre")
        cut = {bm.faces[idx]}
        stack = list(cut)
        while stack:
            face = stack.pop()
            for edge in face.edges:
                for neighbor in edge.link_faces:
                    if neighbor in inside_faces and neighbor not in cut:
                        cut.add(neighbor)
                        stack.append(neighbor)
        border = [e for e in {e for f in cut for e in f.edges} if sum(f in cut for f in e.link_faces)==1]
        if not border or any(not e.is_manifold for e in border):
            raise ValueError("Open boundary on the body at the facial cut")
        removed = len(cut)
        bmesh.ops.delete(bm,geom=list(cut),context='FACES')
        verts = [bm.verts.new(p) for p in positions]
        for v in verts:
            v[tight]=1.
        for poly in faces:
            bm.faces.new([verts[i] for i in reversed(poly)]).smooth=True
        inner=[verts[i] for i in perimeter]
        ring=[bm.edges.get((v,inner[(k+1)%len(inner)])) for k,v in enumerate(inner)]
        seam=_planar_seam(bm,border,inner,project)
        if not seam:
            seam=bmesh.ops.bridge_loops(bm,edges=border+ring)['faces']
        if not seam or any(not e.is_manifold for e in border+ring):
            raise ValueError("Facial seam is not closed")
        for f in seam:
            f.smooth=True
        bmesh.ops.triangulate(bm,faces=[f for f in bm.faces if len(f.verts)>4])
        triangles = [f for f in bm.faces if len(f.verts)==3
                     and (f[candidate] or any(v[tight] for v in f.verts))]
        if triangles:
            bmesh.ops.join_triangles(bm,faces=triangles,angle_face_threshold=math.radians(50),
                                     angle_shape_threshold=math.radians(85))
        seam_count = sum(any(v[tight] for v in f.verts) and not all(v[tight] for v in f.verts)
                         for f in bm.faces)
        bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
        bm.verts.index_update()
        moving,fixed=[],[]
        for f in bm.faces:
            (moving if any(v[tight] for v in f.verts) else fixed).append(tuple(v.index for v in f.verts))
        xyz=[v.co for v in bm.verts]
        new=BVHTree.FromPolygons(xyz,moving)
        old=BVHTree.FromPolygons(xyz,fixed)
        if any(not set(moving[a]).intersection(fixed[b]) for a,b in new.overlap(old)):
            raise ValueError("Retained body intersects the projected face")
        if any(a<b and not set(moving[a]).intersection(moving[b]) for a,b in new.overlap(new)):
            raise ValueError("Fold in the facial transition")
        bm.faces.layers.int.remove(candidate)
        mesh=obj.data.copy()
        bm.to_mesh(mesh)
        if mesh.validate():
            bpy.data.meshes.remove(mesh)
            raise ValueError("Invalid facial seam")
        old_mesh=obj.data
        obj.data=mesh
        if not old_mesh.users:
            bpy.data.meshes.remove(old_mesh)
        return removed,seam_count
    finally:
        bm.free()



def visible_face_object(objects, guide):
    """Vote across the scene so a separate hood, accessory or rear shell cannot claim the face."""
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    camera = guide['camera']
    origin,right,up,forward = [Vector(camera[k]) for k in ('ortho_origin','cam_right','cam_up','cam_forward')]
    coords = guide.get('fit_landmarks_uv',guide['landmarks_uv']['all'])
    deps = bpy.context.evaluated_depsgraph_get()
    casts = [(obj,obj.matrix_world.inverted_safe(),BVHTree.FromObject(obj,deps)) for obj in objects]
    votes = {}
    for index in (33,133,263,362,1,98,327,0,17,61,291):
        u,v = coords[index]
        start = origin + camera['ortho_scale']*((u-.5)*right+(.5-v)*up)
        best, nearest = None, math.inf
        for obj,inv,tree in casts:
            hit = tree.ray_cast(inv @ start, (inv.to_3x3() @ forward).normalized())[0]
            if hit is not None:
                depth = (obj.matrix_world @ hit - start).dot(forward)
                if depth < nearest:
                    best, nearest = obj, depth
        if best is not None:
            votes[best] = votes.get(best,0)+1
    winner = max(votes,key=votes.get) if votes else None
    return winner if votes.get(winner,0)>=6 else None


def fit_face_mask(obj, high, guide):
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    result = dict(face_retopo_applied=False, face_landmarks_hit=0, face_quad_count=0,
                  eye_loop_rings=0, mouth_loop_rings=0)
    camera = guide['camera']
    origin, right, up, forward = [Vector(camera[k]) for k in
                                  ('ortho_origin','cam_right','cam_up','cam_forward')]
    scale = camera['ortho_scale']
    world, inv = high.matrix_world.copy(), high.matrix_world.inverted_safe()
    local_dir = (inv.to_3x3() @ forward).normalized()
    bvh = BVHTree.FromObject(high, bpy.context.evaluated_depsgraph_get())
    def ray(uv):
        return inv @ (origin + scale*((float(uv[0])-.5)*right + (.5-float(uv[1]))*up)), local_dir
    def project(local):
        rel = world @ Vector(local) - origin
        return np.array([.5+rel.dot(right)/scale, .5-rel.dot(up)/scale])
    coords = guide.get('fit_landmarks_uv', guide['landmarks_uv']['all'])
    hits = [bvh.ray_cast(*ray(uv))[0] for uv in coords]
    result['face_landmarks_hit'] = sum(p is not None for p in hits)
    template, faces, loops, anchors = _build_concentric_face_mask_mesh()
    if any(hits[i] is None for i in (33,133,263,362,61,291,1)):
        return {**result, 'reason': 'Missing eye, lip or nose surface'}
    eye_depth = np.mean([(world @ hits[i]).dot(forward) for i in (33,133,263,362)])
    width = (world @ hits[33] - world @ hits[263]).length
    def visible(hit):
        return hit is not None and (world @ hit).dot(forward) > eye_depth - .32*width
    oval = [bvh.ray_cast(*ray(uv))[0] for uv in guide['landmarks_uv']['face_oval']]
    clipped = bool(sum(map(visible, oval)) < .6*len(oval))
    controls, targets = [], []
    for v,i in anchors.items():
        if hits[i] is None:
            continue
        pos = hits[i]
        if v in loops['jaw'][0] and clipped:
            # Bring an occluded outline inside the exposed oval before fitting.
            uv = np.array(coords[i])*.80 + np.array(coords[1])*.20
            pos = bvh.ray_cast(*ray(uv))[0]
            if not visible(pos):
                continue
        controls.append(v)
        targets.append(world @ pos)
    if len(controls)<20:
        return {**result, 'reason': 'Insufficient exposed facial anchors'}
    fitted = _tps_warp(template, template[controls], np.array(targets))
    fitted = [inv @ Vector(p) for p in fitted]
    # Use a camera-direction projection to avoid nearest-point jumps to the other side
    # of the hood, followed by the surface modifier to keep sub-voxel relief.
    try:
        uv = _fit_contours(np.array([project(p) for p in fitted]), template, faces, loops, controls, coords, guide)
    except ValueError as exc:
        return {**result, 'reason': str(exc)}
    fitted = [bvh.ray_cast(*ray(q))[0] or p for q, p in zip(uv, fitted)]
    mesh = bpy.data.meshes.new('Concentric face')
    mesh.from_pydata(fitted, [], [tuple(reversed(poly)) for poly in faces])
    patch = bpy.data.objects.new('Concentric face', mesh)
    bpy.context.collection.objects.link(patch)
    patch.matrix_world = world
    group = patch.vertex_groups.new(name='Relax interior')
    locked = set(controls) | set(loops['jaw'][0])
    for key in ('left_eye','right_eye','mouth'):
        locked.update(loops[key][-1])
    group.add(sorted(set(range(len(fitted))) - locked), 1., 'REPLACE')
    try:
        for name in ('Project', 'Relax', 'Finish'):
            if name == 'Relax':
                mod = patch.modifiers.new(name, 'SMOOTH')
                mod.vertex_group, mod.factor, mod.iterations = group.name, .2, 1
            else:
                mod = patch.modifiers.new(name, 'SHRINKWRAP')
                mod.target = high
                mod.wrap_method = 'NEAREST_SURFACEPOINT'
        deps = bpy.context.evaluated_depsgraph_get()
        fitted = [v.co.copy() for v in patch.evaluated_get(deps).data.vertices]
        protected = [i for key in ('right_eye','left_eye','mouth','nose') for i in loops[key][-1]]
        outline = [i for key in ('right_eye','left_eye','mouth') for i in loops[key][0]]
        for compact in ((True,) if clipped else (False,True)):
            try:
                removed,seam = _stitch(obj,fitted,faces,loops['jaw'][0],protected,project,ray,
                    lambda q:bvh.ray_cast(*ray(q))[0],scale*(inv.to_3x3() @ forward).length,
                    compact=compact,feature_outline=outline)
                clipped=compact
                break
            except ValueError:
                if compact:
                    raise
    except (ValueError, RuntimeError) as exc:
        return {**result, 'reason': str(exc)}
    finally:
        bpy.data.objects.remove(patch, do_unlink=True)
        bpy.data.meshes.remove(mesh)
    return dict(face_retopo_applied=True, face_landmarks_hit=result['face_landmarks_hit'],
                face_quad_count=len(faces), eye_loop_rings=4, mouth_loop_rings=4,
                removed_body_faces=removed, seam_faces=seam, restricted_visible_face=clipped)
