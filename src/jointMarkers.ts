import * as THREE from "three";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";

export interface JointMark {
  at: THREE.Vector3;
  color: number;
  /** Radius on screen, in CSS pixels. */
  radius: number;
  /** The mark a line leads to. */
  parent?: string | null;
  /** Drawn, but a click does not find it. */
  fixed?: boolean;
}

const POINTS = {
  vertexShader: `
    attribute float radius;
    uniform float pixelRatio;
    varying vec3 vColor;
    varying float vEdge;
    void main() {
      vColor = color;
      vEdge = radius;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      gl_PointSize = (radius + 1.5) * 2.0 * pixelRatio;
    }`,
  fragmentShader: `
    varying vec3 vColor;
    varying float vEdge;
    void main() {
      float at = length(gl_PointCoord - 0.5) * 2.0 * (vEdge + 1.5);
      float alpha = 1.0 - smoothstep(vEdge + 0.75, vEdge + 1.5, at);
      if (alpha <= 0.0) discard;
      gl_FragColor = vec4(mix(vColor, vec3(0.012), smoothstep(vEdge - 0.75, vEdge, at)), alpha);
      #include <colorspace_fragment>
    }`,
};

/**
 * Joints drawn over a model: a point for each, a line to its parent, both with a dark edge and of one size on screen. The
 * owner says where they are, and what a click on one means.
 */
export class JointMarkers {
  private readonly group = new THREE.Group();
  private readonly points: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private readonly lines: LineSegments2[];
  private marks: ReadonlyMap<string, JointMark> = new Map();

  constructor(private readonly scene: THREE.Scene, private readonly camera: THREE.Camera, private readonly domElement: HTMLElement) {
    this.points = new THREE.Points(new THREE.BufferGeometry(), new THREE.ShaderMaterial({
      ...POINTS, uniforms: { pixelRatio: { value: 1 } }, vertexColors: true, transparent: true, depthTest: false, depthWrite: false, toneMapped: false,
    }));
    this.points.renderOrder = 998;
    this.points.onBeforeRender = (renderer) => { this.points.material.uniforms.pixelRatio.value = renderer.getPixelRatio(); };
    this.lines = [[0x101010, 4], [0xffffff, 1.75]].map(([color, linewidth], i) => {
      const line = new LineSegments2(new LineSegmentsGeometry(), new LineMaterial({ color, linewidth, transparent: true, opacity: 0.85, depthTest: false, depthWrite: false, toneMapped: false }));
      line.renderOrder = 996 + i;
      return line;
    });
    for (const part of [...this.lines, this.points]) {
      part.frustumCulled = false;
      this.group.add(part);
    }
    this.group.visible = false;
    scene.add(this.group);
  }

  get visible(): boolean {
    return this.group.visible;
  }

  set(marks: ReadonlyMap<string, JointMark>) {
    this.marks = marks;
    this.group.visible = marks.size > 0;
    if (!marks.size) return;
    const color = new THREE.Color();
    const at: number[] = [], colors: number[] = [], radii: number[] = [], ends: number[] = [];
    for (const mark of marks.values()) {
      at.push(...mark.at.toArray());
      colors.push(...color.setHex(mark.color).toArray());
      radii.push(mark.radius);
      const parent = mark.parent && marks.get(mark.parent);
      if (parent) ends.push(...parent.at.toArray(), ...mark.at.toArray());
    }
    this.fill(this.points.geometry, "position", at, 3);
    this.fill(this.points.geometry, "color", colors, 3);
    this.fill(this.points.geometry, "radius", radii, 1);
    for (const line of this.lines) {
      line.visible = ends.length > 0;
      if (!ends.length) continue;
      const had = line.geometry.getAttribute("instanceStart") as THREE.InterleavedBufferAttribute | undefined;
      if (had && had.count * 6 === ends.length) {
        had.data.set(ends, 0);
        had.data.needsUpdate = true;
      } else {
        line.geometry.dispose();
        line.geometry = new LineSegmentsGeometry().setPositions(ends);
      }
    }
  }

  private fill(geometry: THREE.BufferGeometry, name: string, values: number[], size: number) {
    const had = geometry.getAttribute(name) as THREE.BufferAttribute | undefined;
    if (had && had.array.length === values.length) {
      had.set(values);
      had.needsUpdate = true;
    } else geometry.setAttribute(name, new THREE.Float32BufferAttribute(values, size).setUsage(THREE.DynamicDrawUsage));
  }

  /** The joint under the pointer: the nearest one within a few pixels of its edge. */
  pick(e: { clientX: number; clientY: number }): string | null {
    if (!this.visible) return null;
    const rect = this.domElement.getBoundingClientRect(), on = new THREE.Vector3();
    let best: string | null = null, nearest = Infinity;
    for (const [joint, mark] of this.marks) {
      if (mark.fixed) continue;
      on.copy(mark.at).project(this.camera);
      if (on.z > 1) continue;
      const away = Math.hypot(rect.left + ((on.x + 1) / 2) * rect.width - e.clientX, rect.top + ((1 - on.y) / 2) * rect.height - e.clientY);
      if (away < mark.radius + 5 && away < nearest) [best, nearest] = [joint, away];
    }
    return best;
  }

  dispose() {
    for (const part of [...this.lines, this.points]) {
      part.geometry.dispose();
      part.material.dispose();
    }
    this.scene.remove(this.group);
  }
}
