import * as THREE from "three";
import type { EditStroke, EditStrokePoint } from "../types";

type Canvas = HTMLCanvasElement;

const makeCanvas = (w: number, h: number): Canvas => {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
};

const rgb = (c: [number, number, number]) => `rgb(${c[0]},${c[1]},${c[2]})`;

/** One mesh's triangles in model space, with the colour-map coordinates and the block (connected UV area) each one belongs to. */
interface TriMesh {
  mesh: THREE.Mesh;
  count: number;
  pos: Float32Array;
  uv: Float32Array;
  island: Int32Array;
  perMetre: Float32Array;
  centre: Float32Array;
  radius: Float32Array;
  key: string;
}

export interface SurfaceHit {
  point: THREE.Vector3;
  /** The same spot on every block of the colour map the brush reaches, so a stroke across a seam paints both sides. */
  dabs: EditStrokePoint[];
}

/**
 * The colour map of one material as the user edits it: the generated image, one RGBA layer of hand paint over it, and the
 * canvas that is shown. The layer is the only thing that is ever drawn on; the generated image is never touched.
 */
export class PaintTarget {
  readonly width: number;
  readonly height: number;
  readonly layer: Canvas;
  readonly display: Canvas;
  readonly texture: THREE.CanvasTexture;
  private readonly base: CanvasImageSource;
  private mask: Canvas | null = null;
  private maskBox: DOMRect | null = null;
  private snap: Canvas | null = null;
  private work: Canvas | null = null;
  private dirty: DOMRect | null = null;
  private tri = new Map<THREE.Mesh, TriMesh>();
  private grid: Map<number, Array<[TriMesh, number]>> | null = null;
  private gridKey = "";
  hidden = false;
  /** Counts every change to the shown picture, so a second view knows when to redraw. */
  version = 0;

  constructor(readonly material: string, readonly meshes: THREE.Mesh[], readonly materials: THREE.MeshStandardMaterial[], source: CanvasImageSource & { width: number; height: number }) {
    this.width = source.width;
    this.height = source.height;
    this.base = source;
    this.layer = makeCanvas(this.width, this.height);
    this.display = makeCanvas(this.width, this.height);
    this.display.getContext("2d")!.drawImage(source, 0, 0);
    const original = materials[0].map;
    this.texture = new THREE.CanvasTexture(this.display);
    this.texture.flipY = false;
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.anisotropy = original?.anisotropy ?? 4;
    this.texture.wrapS = original?.wrapS ?? THREE.RepeatWrapping;
    this.texture.wrapT = original?.wrapT ?? THREE.RepeatWrapping;
    this.texture.channel = original?.channel ?? 0;
    for (const m of materials) { m.map = this.texture; m.needsUpdate = true; }
  }

  /* ---------- the surface under the pointer ---------- */

  private triMesh(mesh: THREE.Mesh): TriMesh {
    mesh.updateWorldMatrix(true, false);
    const key = mesh.matrixWorld.elements.join(",");
    const known = this.tri.get(mesh);
    if (known && known.key === key) return known;
    const geo = mesh.geometry;
    const pos = geo.getAttribute("position");
    const uvA = geo.getAttribute("uv");
    const index = geo.getIndex();
    const count = Math.floor((index ? index.count : pos.count) / 3);
    const out: TriMesh = {
      mesh, count, key,
      pos: new Float32Array(count * 9), uv: new Float32Array(count * 6), island: new Int32Array(count),
      perMetre: new Float32Array(count), centre: new Float32Array(count * 3), radius: new Float32Array(count),
    };
    const v = new THREE.Vector3();
    const idx: number[] = [];
    for (let i = 0; i < count * 3; i++) idx.push(index ? index.getX(i) : i);
    for (let i = 0; i < count; i++) {
      for (let k = 0; k < 3; k++) {
        const vi = idx[i * 3 + k];
        v.fromBufferAttribute(pos, vi).applyMatrix4(mesh.matrixWorld);
        out.pos.set([v.x, v.y, v.z], i * 9 + k * 3);
        out.uv[i * 6 + k * 2] = uvA ? uvA.getX(vi) : 0;
        out.uv[i * 6 + k * 2 + 1] = uvA ? uvA.getY(vi) : 0;
      }
      const a = new THREE.Vector3().fromArray(out.pos, i * 9);
      const b = new THREE.Vector3().fromArray(out.pos, i * 9 + 3);
      const c = new THREE.Vector3().fromArray(out.pos, i * 9 + 6);
      const cen = a.clone().add(b).add(c).divideScalar(3);
      out.centre.set([cen.x, cen.y, cen.z], i * 3);
      out.radius[i] = Math.max(cen.distanceTo(a), cen.distanceTo(b), cen.distanceTo(c));
      const area = b.clone().sub(a).cross(c.clone().sub(a)).length() / 2;
      const du1 = out.uv[i * 6 + 2] - out.uv[i * 6], dv1 = out.uv[i * 6 + 3] - out.uv[i * 6 + 1];
      const du2 = out.uv[i * 6 + 4] - out.uv[i * 6], dv2 = out.uv[i * 6 + 5] - out.uv[i * 6 + 1];
      const uvArea = Math.abs(du1 * dv2 - du2 * dv1) / 2;
      out.perMetre[i] = area > 1e-12 ? Math.sqrt(uvArea / area) : 0;
    }
    // Triangles that share a corner with the same position and the same map coordinates are one block.
    const parent = Array.from({ length: count }, (_, i) => i);
    const find = (i: number): number => { while (parent[i] !== i) { parent[i] = parent[parent[i]]; i = parent[i]; } return i; };
    const seen = new Map<string, number>();
    for (let i = 0; i < count; i++) {
      for (let k = 0; k < 3; k++) {
        const key2 = [0, 1, 2].map((q) => Math.round(out.pos[i * 9 + k * 3 + q] * 1e4)).join(",") + "|" +
          Math.round(out.uv[i * 6 + k * 2] * 1e5) + "," + Math.round(out.uv[i * 6 + k * 2 + 1] * 1e5);
        const other = seen.get(key2);
        if (other === undefined) seen.set(key2, i);
        else parent[find(i)] = find(other);
      }
    }
    for (let i = 0; i < count; i++) out.island[i] = find(i);
    this.tri.set(mesh, out);
    this.grid = null;
    return out;
  }

  private triangle(t: TriMesh, i: number, out = new THREE.Triangle()) {
    return out.set(new THREE.Vector3().fromArray(t.pos, i * 9), new THREE.Vector3().fromArray(t.pos, i * 9 + 3), new THREE.Vector3().fromArray(t.pos, i * 9 + 6));
  }

  private pointFor(t: TriMesh, i: number, p: THREE.Vector3): EditStrokePoint {
    const tri = this.triangle(t, i);
    const closest = tri.closestPointToPoint(p, new THREE.Vector3());
    const bary = tri.getBarycoord(closest, new THREE.Vector3()) ?? new THREE.Vector3(1, 0, 0);
    const u = bary.x * t.uv[i * 6] + bary.y * t.uv[i * 6 + 2] + bary.z * t.uv[i * 6 + 4];
    const v = bary.x * t.uv[i * 6 + 1] + bary.y * t.uv[i * 6 + 3] + bary.z * t.uv[i * 6 + 5];
    const n = tri.getNormal(new THREE.Vector3());
    return { uv: [u, v], pos: closest.toArray() as [number, number, number], normal: n.toArray() as [number, number, number], uvPerMetre: t.perMetre[i] };
  }

  /** What a click on `mesh` at triangle `face` reaches: the hit block first, then every other block within `radius` metres. */
  surface(mesh: THREE.Mesh, face: number, point: THREE.Vector3, radius: number): SurfaceHit {
    const home = this.triMesh(mesh);
    const dabs: EditStrokePoint[] = [this.pointFor(home, face, point)];
    const best = new Map<string, { d: number; t: TriMesh; i: number }>();
    const homeKey = `${this.meshes.indexOf(mesh)}:${home.island[face]}`;
    const tri = new THREE.Triangle();
    const closest = new THREE.Vector3();
    this.meshes.forEach((m, mi) => {
      const t = this.triMesh(m);
      for (let i = 0; i < t.count; i++) {
        const dx = t.centre[i * 3] - point.x, dy = t.centre[i * 3 + 1] - point.y, dz = t.centre[i * 3 + 2] - point.z;
        const reach = radius + t.radius[i];
        if (dx * dx + dy * dy + dz * dz > reach * reach) continue;
        const key = `${mi}:${t.island[i]}`;
        if (key === homeKey) continue;
        this.triangle(t, i, tri).closestPointToPoint(point, closest);
        const d = closest.distanceTo(point);
        if (d > radius) continue;
        const known = best.get(key);
        if (!known || d < known.d) best.set(key, { d, t, i });
      }
    });
    for (const b of [...best.values()].sort((x, y) => x.d - y.d)) dabs.push(this.pointFor(b.t, b.i, point));
    return { point: point.clone(), dabs };
  }

  private buildGrid() {
    const key = this.meshes.map((m) => this.triMesh(m).key).join("|");
    if (this.grid && this.gridKey === key) return;
    const N = 64;
    const grid = new Map<number, Array<[TriMesh, number]>>();
    for (const m of this.meshes) {
      const t = this.triMesh(m);
      for (let i = 0; i < t.count; i++) {
        const us = [t.uv[i * 6], t.uv[i * 6 + 2], t.uv[i * 6 + 4]], vs = [t.uv[i * 6 + 1], t.uv[i * 6 + 3], t.uv[i * 6 + 5]];
        const x0 = Math.floor(Math.max(0, Math.min(...us)) * N), x1 = Math.floor(Math.min(0.9999, Math.max(...us)) * N);
        const y0 = Math.floor(Math.max(0, Math.min(...vs)) * N), y1 = Math.floor(Math.min(0.9999, Math.max(...vs)) * N);
        for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
          const cell = y * N + x;
          const list = grid.get(cell);
          if (list) list.push([t, i]); else grid.set(cell, [[t, i]]);
        }
      }
    }
    this.grid = grid;
    this.gridKey = key;
  }

  /** The surface point that shows colour-map position (u, v): used when painting on the flat layout. Null outside every block. */
  atUv(u: number, v: number): EditStrokePoint | null {
    if (u < 0 || v < 0 || u >= 1 || v >= 1) return null;
    this.buildGrid();
    const list = this.grid!.get(Math.floor(v * 64) * 64 + Math.floor(u * 64));
    if (!list) return null;
    for (const [t, i] of list) {
      const x0 = t.uv[i * 6], y0 = t.uv[i * 6 + 1], x1 = t.uv[i * 6 + 2], y1 = t.uv[i * 6 + 3], x2 = t.uv[i * 6 + 4], y2 = t.uv[i * 6 + 5];
      const den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
      if (Math.abs(den) < 1e-12) continue;
      const a = ((y1 - y2) * (u - x2) + (x2 - x1) * (v - y2)) / den;
      const b = ((y2 - y0) * (u - x2) + (x0 - x2) * (v - y2)) / den;
      const c = 1 - a - b;
      if (a < -1e-6 || b < -1e-6 || c < -1e-6) continue;
      const p = new THREE.Vector3(
        a * t.pos[i * 9] + b * t.pos[i * 9 + 3] + c * t.pos[i * 9 + 6],
        a * t.pos[i * 9 + 1] + b * t.pos[i * 9 + 4] + c * t.pos[i * 9 + 7],
        a * t.pos[i * 9 + 2] + b * t.pos[i * 9 + 5] + c * t.pos[i * 9 + 8],
      );
      const n = this.triangle(t, i).getNormal(new THREE.Vector3());
      return { uv: [u, v], pos: p.toArray() as [number, number, number], normal: n.toArray() as [number, number, number], uvPerMetre: t.perMetre[i] };
    }
    return null;
  }

  /** Triangle outlines for the flat layout, as pairs of map coordinates. */
  outlines(): Float32Array {
    const out: number[] = [];
    for (const m of this.meshes) {
      const t = this.triMesh(m);
      for (let i = 0; i < t.count; i++) {
        for (let k = 0; k < 3; k++) {
          const a = k, b = (k + 1) % 3;
          out.push(t.uv[i * 6 + a * 2], t.uv[i * 6 + a * 2 + 1], t.uv[i * 6 + b * 2], t.uv[i * 6 + b * 2 + 1]);
        }
      }
    }
    return new Float32Array(out);
  }

  /** Corner positions (model space, three per triangle) of the block that triangle `face` of `mesh` belongs to. */
  block(mesh: THREE.Mesh, face: number): Float32Array {
    const t = this.triMesh(mesh);
    const id = t.island[face];
    const out: number[] = [];
    for (let i = 0; i < t.count; i++) if (t.island[i] === id) out.push(...t.pos.subarray(i * 9, i * 9 + 9));
    return new Float32Array(out);
  }

  /* ---------- drawing ---------- */

  private px(point: EditStrokePoint) {
    return { x: point.uv[0] * this.width, y: point.uv[1] * this.height };
  }

  private radius(stroke: EditStroke, point: EditStrokePoint) {
    return Math.max(0.6, (stroke.size / 2) * point.uvPerMetre * this.width);
  }

  private ensureMask() {
    this.mask ??= makeCanvas(this.width, this.height);
    return this.mask;
  }

  private grow(box: DOMRect | null, x: number, y: number, w: number, h: number): DOMRect {
    if (!box) return new DOMRect(x, y, w, h);
    const x0 = Math.min(box.x, x), y0 = Math.min(box.y, y);
    return new DOMRect(x0, y0, Math.max(box.right, x + w) - x0, Math.max(box.bottom, y + h) - y0);
  }

  private clip(r: DOMRect): DOMRect | null {
    const x0 = Math.max(0, Math.floor(r.x)), y0 = Math.max(0, Math.floor(r.y));
    const x1 = Math.min(this.width, Math.ceil(r.right)), y1 = Math.min(this.height, Math.ceil(r.bottom));
    return x1 > x0 && y1 > y0 ? new DOMRect(x0, y0, x1 - x0, y1 - y0) : null;
  }

  /** The current shown result, taken before a clone stroke starts, so the sample does not follow the paint. */
  private snapshot() {
    this.snap ??= makeCanvas(this.width, this.height);
    const g = this.snap.getContext("2d")!;
    g.clearRect(0, 0, this.width, this.height);
    g.drawImage(this.display, 0, 0);
  }

  begin(stroke: EditStroke) {
    this.maskBox = null;
    this.dirty = null;
    if (stroke.tool === "clone") this.snapshot();
    const m = this.ensureMask();
    m.getContext("2d")!.clearRect(0, 0, this.width, this.height);
  }

  /** Draws the new points into the stroke mask; the shown picture is updated by flush(). */
  addPoints(stroke: EditStroke, points: EditStrokePoint[]) {
    const g = this.ensureMask().getContext("2d")!;
    for (const point of points) {
      const { x, y } = this.px(point);
      const r = this.radius(stroke, point);
      const box = new DOMRect(x - r - 1, y - r - 1, r * 2 + 2, r * 2 + 2);
      if (stroke.tool === "clone" && stroke.cloneOffsetUv) this.cloneDab(g, stroke, x, y, r);
      else {
        const f = g.createRadialGradient(x, y, r * stroke.hardness * 0.98, x, y, r);
        const color = stroke.tool === "eraser" ? "rgb(0,0,0)" : rgb(stroke.color);
        f.addColorStop(0, color);
        f.addColorStop(1, color.replace("rgb", "rgba").replace(")", ",0)"));
        g.fillStyle = f;
        g.fillRect(box.x, box.y, box.width, box.height);
      }
      this.maskBox = this.grow(this.maskBox, box.x, box.y, box.width, box.height);
      this.dirty = this.grow(this.dirty, box.x, box.y, box.width, box.height);
    }
  }

  private cloneDab(g: CanvasRenderingContext2D, stroke: EditStroke, x: number, y: number, r: number) {
    const [du, dv] = stroke.cloneOffsetUv!;
    const size = Math.ceil(r * 2 + 2);
    const tmp = (this.work ??= makeCanvas(size, size));
    if (tmp.width < size || tmp.height < size) { tmp.width = tmp.height = size; }
    const t = tmp.getContext("2d")!;
    t.globalCompositeOperation = "source-over";
    t.clearRect(0, 0, tmp.width, tmp.height);
    t.drawImage(this.snap!, x + du * this.width - r - 1, y + dv * this.height - r - 1, size, size, 0, 0, size, size);
    const f = t.createRadialGradient(r + 1, r + 1, r * stroke.hardness * 0.98, r + 1, r + 1, r);
    f.addColorStop(0, "rgba(0,0,0,1)");
    f.addColorStop(1, "rgba(0,0,0,0)");
    t.globalCompositeOperation = "destination-in";
    t.fillStyle = f;
    t.fillRect(0, 0, size, size);
    t.globalCompositeOperation = "source-over";
    g.drawImage(tmp, 0, 0, size, size, x - r - 1, y - r - 1, size, size);
  }

  private composite(stroke: EditStroke, target: CanvasRenderingContext2D, rect: DOMRect, dx: number, dy: number) {
    target.save();
    target.globalAlpha = stroke.opacity;
    target.globalCompositeOperation = stroke.tool === "eraser" ? "destination-out" : "source-over";
    target.drawImage(this.mask!, rect.x, rect.y, rect.width, rect.height, dx, dy, rect.width, rect.height);
    target.restore();
  }

  /** Redraws the shown picture where new points landed. Returns the rectangle that changed, or null. */
  flush(stroke: EditStroke): DOMRect | null {
    const rect = this.dirty && this.clip(this.dirty);
    this.dirty = null;
    if (!rect) return null;
    const w = (this.work ??= makeCanvas(rect.width, rect.height));
    if (w.width < rect.width || w.height < rect.height) { w.width = Math.max(w.width, rect.width); w.height = Math.max(w.height, rect.height); }
    const g = w.getContext("2d")!;
    g.globalCompositeOperation = "source-over";
    g.clearRect(0, 0, w.width, w.height);
    g.drawImage(this.layer, rect.x, rect.y, rect.width, rect.height, 0, 0, rect.width, rect.height);
    this.composite(stroke, g, rect, 0, 0);
    const d = this.display.getContext("2d")!;
    d.clearRect(rect.x, rect.y, rect.width, rect.height);
    this.version++;
    d.drawImage(this.base, rect.x, rect.y, rect.width, rect.height, rect.x, rect.y, rect.width, rect.height);
    if (!this.hidden) d.drawImage(w, 0, 0, rect.width, rect.height, rect.x, rect.y, rect.width, rect.height);
    return rect;
  }

  /** Moves the finished stroke from the mask into the layer. */
  end(stroke: EditStroke) {
    const rect = this.maskBox && this.clip(this.maskBox);
    if (rect) this.composite(stroke, this.layer.getContext("2d")!, rect, rect.x, rect.y);
    this.maskBox = null;
    this.mask?.getContext("2d")!.clearRect(0, 0, this.width, this.height);
    this.snap = null;
  }

  /** Everything again from the records: the layer is rebuilt from imported layers and strokes, then shown. */
  rebuild(steps: Array<{ stroke: EditStroke } | { image: CanvasImageSource }>) {
    this.layer.getContext("2d")!.clearRect(0, 0, this.width, this.height);
    for (const step of steps) {
      if ("image" in step) { this.layer.getContext("2d")!.drawImage(step.image, 0, 0, this.width, this.height); continue; }
      this.redraw();
      this.begin(step.stroke);
      this.addPoints(step.stroke, step.stroke.points);
      this.dirty = null;
      this.end(step.stroke);
    }
    this.redraw();
  }

  /** Base picture plus the layer, in full. */
  redraw() {
    const g = this.display.getContext("2d")!;
    g.clearRect(0, 0, this.width, this.height);
    g.drawImage(this.base, 0, 0);
    if (!this.hidden) g.drawImage(this.layer, 0, 0);
    this.version++;
    this.texture.needsUpdate = true;
  }

  colorAt(u: number, v: number): [number, number, number] | null {
    const x = Math.floor(u * this.width), y = Math.floor(v * this.height);
    if (x < 0 || y < 0 || x >= this.width || y >= this.height) return null;
    const d = this.display.getContext("2d")!.getImageData(x, y, 1, 1).data;
    return [d[0], d[1], d[2]];
  }

  layerAlphaAt(x: number, y: number): number {
    return this.layer.getContext("2d")!.getImageData(x, y, 1, 1).data[3];
  }

  /** Pixels of the shown picture that differ from `exported` by more than the threshold, as an opaque layer; others transparent. */
  diffLayer(edited: ImageData, exported: ImageData, threshold = 3): { canvas: Canvas; changed: number } {
    const out = new ImageData(this.width, this.height);
    let changed = 0;
    const a = edited.data, b = exported.data, o = out.data;
    for (let i = 0; i < a.length; i += 4) {
      if (Math.abs(a[i] - b[i]) > threshold || Math.abs(a[i + 1] - b[i + 1]) > threshold || Math.abs(a[i + 2] - b[i + 2]) > threshold) {
        o[i] = a[i]; o[i + 1] = a[i + 1]; o[i + 2] = a[i + 2]; o[i + 3] = 255;
        changed++;
      }
    }
    const canvas = makeCanvas(this.width, this.height);
    canvas.getContext("2d")!.putImageData(out, 0, 0);
    return { canvas, changed };
  }

  dispose() {
    for (const m of this.materials) m.needsUpdate = true;
    this.texture.dispose();
  }
}
