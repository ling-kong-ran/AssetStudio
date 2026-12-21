import * as THREE from "three";

/* Stage colours for the 3D viewports, read from the Darkroom --stage-* tokens (docs/design/darkroom/SPEC.md §2.8)
   so the picture follows the theme: a neutral grey cyclorama that never tints PBR materials. */

const DARK_FALLBACK: Record<string, string> = {
  "--stage-top": "#1f2124",
  "--stage-wall": "#2d3034",
  "--stage-horizon": "#474a51",
  "--stage-floor": "#3b3e44",
  "--stage-floor-deep": "#25272b",
  "--stage-key": "rgba(255, 255, 255, 0.14)",
  "--stage-key-core": "rgba(255, 255, 255, 0.07)",
  "--stage-grid": "rgba(255, 255, 255, 0.075)",
  "--stage-grid-axis": "rgba(255, 255, 255, 0.16)",
  "--stage-vignette": "rgba(10, 11, 12, 0.6)",
};

export function stageToken(name: string): string {
  const fallback = DARK_FALLBACK[name] ?? "#2d3034";
  if (typeof document === "undefined") return fallback;
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

/** Parses "#rrggbb" or "rgb(a)(r, g, b, a)" into a linear THREE.Color plus alpha. */
export function stageColor(name: string): { color: THREE.Color; alpha: number } {
  const raw = stageToken(name);
  const m = raw.match(/^rgba?\(([^)]*)\)$/i);
  if (m) {
    const [r, g, b, a = 1] = m[1].split(/[\s,/]+/).filter(Boolean).map(Number);
    return { color: new THREE.Color().setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace), alpha: a };
  }
  return { color: new THREE.Color(raw), alpha: 1 };
}

/** A token colour composited over another (opaque) token, for lines that must not need blending. */
export function stageColorOver(name: string, base: string): THREE.Color {
  const top = stageColor(name);
  return stageColor(base).color.clone().lerp(top.color, top.alpha);
}

/** The seamless studio as a screen-filling backdrop: wall → horizon → floor, key spill and pool, vignette. */
export function createStageBackdrop(): THREE.CanvasTexture | null {
  if (typeof document === "undefined") return null;
  const size = 256;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  const sweep = ctx.createLinearGradient(0, 0, 0, size);
  sweep.addColorStop(0, stageToken("--stage-top"));
  sweep.addColorStop(0.3, stageToken("--stage-wall"));
  sweep.addColorStop(0.5, stageToken("--stage-horizon"));
  sweep.addColorStop(0.62, stageToken("--stage-floor"));
  sweep.addColorStop(1, stageToken("--stage-floor-deep"));
  ctx.fillStyle = sweep;
  ctx.fillRect(0, 0, size, size);
  const ellipse = (cx: number, cy: number, rx: number, ry: number, inner: string, outer: string, stop: number) => {
    ctx.save();
    ctx.translate(cx * size, cy * size);
    ctx.scale(1, ry / rx);
    const g = ctx.createRadialGradient(0, 0, 0, 0, 0, rx * size);
    g.addColorStop(stop, inner);
    g.addColorStop(1, outer);
    ctx.fillStyle = g;
    ctx.fillRect(-size * 2, -size * 2, size * 4, size * 4);
    ctx.restore();
  };
  ellipse(0.5, 0.44, 0.46, 0.52, stageToken("--stage-key-core"), "rgba(0, 0, 0, 0)", 0);
  ellipse(0.5, 0.74, 0.4, 0.125, stageToken("--stage-key"), "rgba(0, 0, 0, 0)", 0);
  ellipse(0.5, 0.5, 0.9 * 0.5 * 1.15, 0.85 * 0.5 * 1.15, "rgba(0, 0, 0, 0)", stageToken("--stage-vignette"), 0.58);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  return tex;
}

/** Calls back when the app switches between the dark and light theme. */
export function onThemeChange(callback: () => void): () => void {
  if (typeof MutationObserver === "undefined" || typeof document === "undefined") return () => {};
  const observer = new MutationObserver(callback);
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  return () => observer.disconnect();
}
