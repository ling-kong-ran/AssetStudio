import * as T from "three";

const { sin, cos, PI } = Math;
const tau = 2 * PI;
type V = T.Vector3;
const p = (x: number, y: number, z: number) => new T.Vector3(x, y, z);

// The third attribute is a per-vertex material payload. Exporters can retain
// it alongside POSITION, NORMAL and TEXCOORD_0 as the custom _DETAIL stream.
class Surface {
  position: number[] = [];
  uv: number[] = [];
  detail: number[] = [];
  vertex(point: V, u: number, v: number, x: number, y: number, z: number) {
    this.position.push(point.x, point.y, point.z);
    this.uv.push(u, v);
    this.detail.push(x, y, z);
  }
  finish(name: string) {
    const g = new T.BufferGeometry();
    g.name = name;
    g.setAttribute("position", new T.Float32BufferAttribute(this.position, 3));
    g.setAttribute("uv", new T.Float32BufferAttribute(this.uv, 2));
    g.setAttribute("detail", new T.Float32BufferAttribute(this.detail, 3));
    g.computeVertexNormals();
    return g;
  }
}

// The dual of a subdivided icosahedron has seamless hexagons and twelve
// pentagons. A separate fan per plate lets impacts lift individual tiles.
export function shieldPlates(frequency: number) {
  const base = new T.IcosahedronGeometry(1, frequency - 1);
  const source = base.getAttribute("position");
  const cells = new Map<string, { normal: V; corners: V[] }>();
  for (let i = 0; i < source.count; i += 3) {
    const tri = [0, 1, 2].map((j) =>
      new T.Vector3().fromBufferAttribute(source, i + j),
    );
    const corner = tri[0].clone().add(tri[1]).add(tri[2]).normalize();
    for (const normal of tri) {
      const key = normal
        .toArray()
        .map((n) => Math.round(n * 1e4))
        .join(",");
      if (!cells.has(key)) cells.set(key, { normal, corners: [] });
      cells.get(key)!.corners.push(corner);
    }
  }
  base.dispose();
  const surface = new Surface();
  for (const { normal: n, corners } of cells.values()) {
    const u = n.clone().cross(corners[0]).normalize();
    const v = n.clone().cross(u);
    const angle = (c: V) => Math.atan2(v.dot(c), u.dot(c));
    corners.sort((a, b) => angle(a) - angle(b));
    const center = n.clone().multiplyScalar(0.985);
    corners.forEach((a, j) => {
      const b = corners[(j + 1) % corners.length];
      surface.vertex(center, 0, 0, n.x, n.y, n.z);
      surface.vertex(a, 1, -1, n.x, n.y, n.z);
      surface.vertex(b, 1, 1, n.x, n.y, n.z);
    });
  }
  return surface.finish("Geodesic plates " + frequency);
}

// Local +Y follows the crystal's growth. Independent, lopsided shoulder
// heights and a slanted crown break up the prism into long cleavage planes.
export function crystal(cluster: boolean) {
  const surface = new Surface();
  let seed = 39;
  const rand = () => (seed = (1664525 * seed + 1013904223) >>> 0) / 4294967296;
  function prism(
    at: V,
    h: number,
    r: number,
    lean: number,
    a: number,
    sides: number,
  ) {
    const point = (theta: number, radius: number, y: number) =>
      p(
        at.x + cos(a) * y * lean + radius * cos(theta) * r,
        at.y + h * y,
        at.z + sin(a) * y * lean + radius * sin(theta) * r,
      );
    const root: V[] = [],
      body: V[] = [],
      crown: V[] = [];
    const start = tau * rand();
    for (let i = 0; i < sides; ++i) {
      const theta = start + (tau * (i + 0.21 * rand())) / sides;
      root.push(point(theta, 0.56 + 0.22 * rand(), 0));
      body.push(
        point(theta + 0.14, 0.83 + 0.24 * rand(), 0.16 + rand() * 0.24),
      );
      crown.push(
        point(theta + 0.03, 0.58 + 0.26 * rand(), 0.53 + rand() * 0.27),
      );
    }
    const tip = point(start, 0.23, 1);
    // A constant barycentric component suppresses the edging opposite that
    // corner. Only actual prism ridges and crown edges catch the light.
    const tri = (a: V, b: V, c: V, x: number, y: number, z: number) => {
      const face = rand();
      surface.vertex(a, h, face, 1, y, z);
      surface.vertex(b, h, face, x, 1, z);
      surface.vertex(c, h, face, x, y, 1);
    };
    for (let i = 0; i < sides; i++) {
      const j = (i + 1) % sides;
      tri(at, root[i], root[j], 1, 1, 1);
      tri(root[i], body[i], body[j], 1, 1, 0);
      tri(root[i], body[j], root[j], 0, 1, 1);
      tri(body[i], crown[i], body[j], 1, 1, 0);
      tri(crown[i], crown[j], body[j], 0, 1, 1);
      tri(crown[i], tip, crown[j], 0, 1, 0);
    }
  }
  prism(p(0, 0, 0), 1, cluster ? 0.301 : 0.407, 0.06, 0.54, 6);
  if (cluster) {
    for (let i = 0; i < 14; i++) {
      const a = i * 2.39996;
      const h = i < 2 ? 0.38 + 0.19 * rand() : 0.044 + 0.23 * rand() ** 2;
      const r = 0.06 + 0.28 * rand();
      prism(
        p(cos(a) * r, 0, sin(a) * r),
        h,
        h * 0.24 + 0.045,
        0.085 + h * (0.42 + 0.5 * rand()),
        a,
        i < 2 ? 5 : 4,
      );
    }
  }
  return surface.finish(cluster ? "Ice bloom" : "Prismatic shard");
}

const polar = (a: number, r: number, z: number) => p(cos(a) * r, sin(a) * r, z);

// Recessed throat. Rings remain close to the rim so that the portal has a
// narrow profile edge-on. The shader clips the geometry to its opening.
export function throat() {
  const mesh = new Surface();
  const vertex = (u: number, v: number) => {
    const a = tau * u;
    const h = (1 - v) ** 2;
    const r = 0.5 * h;
    const d = 0.31 * (1 - h ** 1.9);
    mesh.vertex(polar(a, r, -d), u, v, 0, 0, 0);
  };
  for (let i = 0; i < 96; i++) {
    for (let j = 0; j < 22; j++) {
      const u = i / 96,
        v = j / 22,
        s = (i + 1) / 96,
        t = (j + 1) / 22;
      vertex(u, v);
      vertex(s, v);
      vertex(s, t);
      vertex(u, v);
      vertex(s, t);
      vertex(u, t);
    }
  }
  return mesh.finish("Aperture");
}

// The throat's rings laid flat (an accretion disc, ribbons): the old DISC program set
// z to its waves instead of keeping the recess; the effect material adds the waves.
export function disc() {
  const mesh = throat();
  const position = mesh.getAttribute("position");
  for (let i = 0; i < position.count; i++) position.setZ(i, 0);
  return mesh;
}

// A broken ornamental torus. The cross-section runs from the inner lip
// through an inlaid band to the sharpened outside edge. Metal, luminous
// wire, stone and jewel are separate material regions in the same draw.
export function gate(outer: boolean) {
  const mesh = new Surface();
  function strip(
    start: number,
    length: number,
    count: number,
    kind: number,
    path: (a: number, t: number) => V[],
  ) {
    let last = path(start, 0);
    for (let j = 1; j <= count; j++) {
      const t = j / count;
      const now = path(start + length * t, t);
      for (let k = 0; k < now.length - 1; k++) {
        const corner = (q: V[], i: number, u: number) =>
          mesh.vertex(q[i], u, i / (q.length - 1), kind, k, start);
        corner(last, k, t - 1 / count);
        corner(last, k + 1, t - 1 / count);
        corner(now, k, t);
        corner(now, k, t);
        corner(last, k + 1, t - 1 / count);
        corner(now, k + 1, t);
      }
      last = now;
    }
  }
  const band = (r: number, h: number, w: number, kind: number) =>
    strip(0, tau, 128, kind, (a) => [
      polar(a, r - w, h - w),
      polar(a, r, h + w),
      polar(a, r + w, h - w),
    ]);
  if (!outer) {
    band(0.457, 0.008, 0.009, 1);
    band(0.47, 0.016, 0.002, 1);
    band(0.508, 0.002, 0.003, 0);
  }
  const parts = outer ? 16 : 12;
  const step = tau / parts;
  for (let i = 0; i < parts; i++) {
    const a = step * i;
    const rad = outer ? 0.521 : 0.485;
    const width = outer ? 0.009 : 0.017;
    strip(a + 0.079 * step, step * 0.842, 9, 0, (angle, t) => {
      const w = width * (0.72 + 0.34 * Math.sin(PI * t));
      return [
        polar(angle, rad - w, -0.018),
        polar(angle, rad - w, 0.014),
        polar(angle, rad - 0.57 * w, 0.022),
        polar(angle, rad + 0.5 * w, 0.023),
        polar(angle, rad + w, 0.011),
        polar(angle, rad + w, -0.014),
        polar(angle, rad - w, -0.018),
      ];
    });
    // Engraved knotwork. Alternate sets of teeth run in opposite directions.
    for (const side of [-1, 1]) {
      strip(a + 0.1 * step, step * 0.8, 12, 1, (angle, t) => {
        const r = rad + side * width * 0.43 * Math.sin(3 * PI * t);
        return [
          polar(angle, r - 0.0017, 0.024),
          polar(angle, r + 0.0017, 0.024),
        ];
      });
    }
    const far = i % 3 === 0 && !outer;
    const fin = far ? 0.11 : outer ? 0.027 : 0.045;
    const l = far ? 0.095 : 0.042;
    for (const side of [-1, 1]) {
      strip(a, side * l, 5, 0, (angle, t) => {
        const tip = rad + fin * (1 - t) ** 2;
        return [
          polar(angle, rad - 0.012, 0.024),
          polar(angle, tip - 0.006, 0.048 - 0.019 * t),
          polar(angle, tip, 0.013),
          polar(angle, tip, -0.017),
          polar(angle, rad - 0.012, -0.008),
        ];
      });
    }
    strip(a - l * 0.42, l * 0.84, 2, 2, (angle, t) => {
      const h = 1 - Math.abs(2 * t - 1);
      return [
        polar(angle, rad + 0.011 - h * 0.037, 0.049),
        polar(angle, rad + 0.011, 0.051 + 0.024 * h),
        polar(angle, rad + 0.011 + h * fin * 0.52, 0.049),
      ];
    });
  }
  return mesh.finish(outer ? "Counter ring" : "Inlaid gate");
}

// Solid bodies (layer.solid; core_daemon/vfx_art.py rock() and blade() build the same).
// Faces wind counter-clockwise seen from outside (front faces); uv is (height, face id)
// and the detail stream marks every facet edge so the effect material catches them.
function facet(surface: Surface, a: V, b: V, c: V, face: number, centre: V | null = null) {
  // Turn the triangle outward: away from `centre`, or without one away from the Y axis.
  const n = new T.Vector3().subVectors(b, a).cross(new T.Vector3().subVectors(c, a));
  const out = p((a.x + b.x + c.x) / 3, (a.y + b.y + c.y) / 3, (a.z + b.z + c.z) / 3);
  out.sub(centre ?? p(0, out.y, 0));
  if (n.dot(out) < 0) [b, c] = [c, b];
  surface.vertex(a, a.y + 0.5, face, 1, 0, 0);
  surface.vertex(b, b.y + 0.5, face, 0, 1, 0);
  surface.vertex(c, c.y + 0.5, face, 0, 0, 1);
}

/** A rock: a once-subdivided icosahedron (80 facets) with hashed radii, a little flat. */
export function rock() {
  const surface = new Surface();
  let seed = 71;
  const rand = () => (seed = (1664525 * seed + 1013904223) >>> 0) / 4294967296;
  const t = (1 + Math.sqrt(5)) / 2;
  const corners = [
    [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
    [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
    [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
  ];
  const faces = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
    [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
    [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ];
  const unit = corners.map(([x, y, z]) => p(x, y, z).normalize());
  const middle = new Map<string, number>();
  const half = (a: number, b: number) => {
    const key = a < b ? a + "/" + b : b + "/" + a;
    let index = middle.get(key);
    if (index === undefined) {
      index = unit.length;
      unit.push(p(unit[a].x + unit[b].x, unit[a].y + unit[b].y, unit[a].z + unit[b].z).normalize());
      middle.set(key, index);
    }
    return index;
  };
  const fine: number[][] = [];
  for (const [a, b, c] of faces) {
    const ab = half(a, b), bc = half(b, c), ca = half(c, a);
    fine.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
  }
  const points = unit.map((u) => {
    const r = 0.5 * (0.76 + 0.36 * rand());
    return p(u.x * r, u.y * r * 0.84, u.z * r);
  });
  for (const [a, b, c] of fine) facet(surface, points[a], points[b], points[c], rand(), p(0, 0, 0));
  return surface.finish("Rock");
}

/** A sword along +Y, centred: pommel, grip, crossguard and a diamond-section blade. */
export function blade() {
  const surface = new Surface();
  const box = (x0: number, x1: number, y0: number, y1: number, z0: number, z1: number, face: number) => {
    const c = [p(x0, y0, z0), p(x1, y0, z0), p(x1, y1, z0), p(x0, y1, z0), p(x0, y0, z1), p(x1, y0, z1), p(x1, y1, z1), p(x0, y1, z1)];
    for (const [a, b, d, e] of [[0, 1, 2, 3], [5, 4, 7, 6], [4, 0, 3, 7], [1, 5, 6, 2], [3, 2, 6, 7], [4, 5, 1, 0]]) {
      const centre = p((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2);
      facet(surface, c[a], c[b], c[d], face, centre);
      facet(surface, c[a], c[d], c[e], face, centre);
    }
  };
  box(-0.06, 0.06, -0.5, -0.43, -0.06, 0.06, 0.1);
  box(-0.035, 0.035, -0.43, -0.2, -0.035, 0.035, 0.3);
  box(-0.5, 0.5, -0.2, -0.155, -0.07, 0.07, 0.5);
  // Blade: a diamond section (half width w, half thickness d) from the guard to the tip.
  const rows = [[-0.155, 0.17, 0.035], [0.3, 0.14, 0.03], [0.44, 0.07, 0.016]];
  const ring = ([y, w, d]: number[]) => [p(w, y, 0), p(0, y, d), p(-w, y, 0), p(0, y, -d)];
  for (let r = 0; r + 1 < rows.length; r++) {
    const lo = ring(rows[r]), hi = ring(rows[r + 1]);
    for (let k = 0; k < 4; k++) {
      const j = (k + 1) % 4;
      facet(surface, lo[k], lo[j], hi[j], 0.7 + 0.1 * r);
      facet(surface, lo[k], hi[j], hi[k], 0.7 + 0.1 * r);
    }
  }
  const tip = p(0, 0.5, 0), last = ring(rows[rows.length - 1]);
  for (let k = 0; k < 4; k++) facet(surface, last[k], last[(k + 1) % 4], tip, 0.95);
  return surface.finish("Blade");
}
