import * as THREE from "three";
import {drawDesignCanvas} from "./vfxDesign";
import { previewAnchorAt } from "./anchor";

interface ScreenPoint {
  x: number;
  y: number;
  depth: number;
  distance: number;
}
const tau = Math.PI * 2;

/** Both backends consume the evaluated Three scene, including the actual world matrices and particle buffers. */
export class SoftwareRenderer {
  private gridImage = document.createElement("canvas");
  private gridKey = "";
  private vec = new THREE.Vector3();

  draw(
    ctx: CanvasRenderingContext2D,
    camera: THREE.Camera,
    width: number,
    height: number,
    effects: { group: THREE.Object3D }[],
    grid: boolean,
    anchor: THREE.Vector3 | undefined,
    marker: THREE.Object3D,
    snap: boolean,
  ) {
    const project = (
      x: number,
      y: number,
      z: number,
      matrix?: THREE.Matrix4,
    ): ScreenPoint => {
      const v = this.vec.set(x, y, z);
      if (matrix) v.applyMatrix4(matrix);
      v.applyMatrix4(camera.matrixWorldInverse);
      const distance = -v.z;
      v.applyMatrix4(camera.projectionMatrix);
      return {
        x: ((v.x + 1) * width) / 2,
        y: ((1 - v.y) * height) / 2,
        depth: v.z,
        distance,
      };
    };
    const gridKey = [
      width,
      height,
      grid,
      ...camera.matrixWorld.elements,
      ...camera.projectionMatrix.elements,
    ].join(",");
    if (this.gridKey !== gridKey) {
      this.gridKey = gridKey;
      this.gridImage.width = Math.ceil(width);
      this.gridImage.height = Math.ceil(height);
      const g = this.gridImage.getContext("2d")!;
      const bg = g.createLinearGradient(0, 0, 0, height);
      bg.addColorStop(0, "#10181d");
      bg.addColorStop(0.57, "#18252c");
      bg.addColorStop(1, "#101a1f");
      g.fillStyle = bg;
      g.fillRect(0, 0, width, height);
      if (grid) {
        const line = (a: ScreenPoint, b: ScreenPoint) => {
          if (a.distance < 0.1 || b.distance < 0.1) return;
          g.beginPath();
          g.moveTo(a.x, a.y);
          g.lineTo(b.x, b.y);
          g.stroke();
        };
        g.lineWidth = 0.8;
        for (let i = -22; i <= 22; i++)
          for (let j = -22; j < 22; j++) {
            g.strokeStyle = `rgba(120,164,172,${Math.exp(-(Math.abs(j) + Math.abs(i)) * 0.08) * (i % 5 ? 0.24 : 0.44)})`;
            line(project(i, 0, j), project(i, 0, j + 1));
            line(project(j, 0, i), project(j + 1, 0, i));
          }
      }
    }
    ctx.drawImage(this.gridImage, 0, 0, width, height);
    if (anchor) {
      ctx.save();
      ctx.strokeStyle = "#b08c62";
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      for (let i = 0; i <= 120; i += 2) {
        const a = previewAnchorAt(i),
          p = project(a.x, a.y, a.z);
        if (i === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      const p = project(anchor.x, anchor.y, anchor.z),
        r = snap ? 10 : 7;
      ctx.beginPath();
      ctx.moveTo(p.x, p.y - r);
      ctx.lineTo(p.x + r, p.y);
      ctx.lineTo(p.x, p.y + r);
      ctx.lineTo(p.x - r, p.y);
      ctx.closePath();
      ctx.strokeStyle = snap ? "#fff2c8" : "#ffd493";
      ctx.lineWidth = 1.7;
      ctx.stroke();
      ctx.restore();
    }
    const depth = (effect: { group: THREE.Object3D }) =>
      project(0, 0, 0, effect.group.matrixWorld).distance;
    const ordered = effects
      .filter((effect) => effect.group.visible)
      .sort((a, b) => depth(b) - depth(a));
    for (const fx of ordered) {
      const design = fx.group.getObjectByName("VfxDesign");
      if (design?.visible) drawDesignCanvas(ctx, design, project);
    }
    if (marker.visible) {
      const p = project(
        marker.position.x,
        marker.position.y,
        marker.position.z,
      );
      ctx.strokeStyle = "#7effd1";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.ellipse(p.x, p.y, 10, 5, 0, 0, tau);
      ctx.stroke();
    }
  }
}
