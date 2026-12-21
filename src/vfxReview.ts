/** Offscreen version of the studio's WebGL preview. No agent, network or input UI. */
import * as T from "three";
import type { VfxGraph } from "./vfx";
import { createLinearOutput } from "./postProcess";
import { createDesignView } from "./vfxDesign";
import { sampleReady } from "./vfxSpatialBake";
import { materialFraming } from "./vfxFraming";
import { vertical } from "./vfxMotion";
import { createStudyScene } from "./vfxStudyScene";
import { createBlocking } from "./vfxBlocking";

type Sample = { frame: number; view: "play" | "side" | "top" | "day" | "stage" | "layout" | "layoutTop"; size: number };
type Input = { graph: VfxGraph; color: string };
const dark = 0x11151c;
const light = 0x89919c;

function encode(a: ArrayBufferView, bytes = a.byteLength) {
  const chunk = new Uint8Array(a.buffer, a.byteOffset, bytes);
  const slices: string[] = [];
  for(let i=0;i<bytes;i+=16384) slices.push(String.fromCharCode(...chunk.subarray(i,i+16384)));
  return btoa(slices.join(""));
}

export function open({ graph, color }: Input) {
  const d = graph.design!;
  const renderer = new T.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  const output = createLinearOutput(renderer);
  renderer.info.autoReset = false;
  let shaderFailure = "";
  renderer.debug.onShaderError = (gl, program, vertex, fragment) => {
    shaderFailure = [gl.getProgramInfoLog(program), gl.getShaderInfoLog(vertex), gl.getShaderInfoLog(fragment)]
      .filter(Boolean).join(" ").replace(/\s+/g, " ").slice(0, 96) || "SHADER";
  };
  const view = createDesignView(), scene = new T.Scene();
  const planning = !graph.materialAtlas && graph.layers.some(l => l.medium);
  const shot = materialFraming(graph, planning);
  let blocking: ReturnType<typeof createBlocking> | undefined;
  const camera = new T.PerspectiveCamera(shot?.fov ?? 38, 1, 0.018, 80);
  const world = createStudyScene(graph, false);
  scene.add(view.group, world.root);
  world.root.scale.setScalar(1);
  // Constant crop across the whole time series. Never zoom in to conceal a weak silhouette.
  const upright = graph.layers.some(l => l.visible && vertical.has(l.motion!));
  const tall = graph.layers.some(l => l.visible && (l.medium?.mode==="apparition" || ["jet","strike","hail","updraft"].includes(l.motion!)));
  const height = shot?.height ?? (tall ? 0.82 : upright ? 0.47 : 0.14);
  const range = shot?.range ?? (tall ? 4.14 : 3.8);
  let dim = 0;
  return {
    /** Source for 3D export. Read the exact bound buffers, before projection or
     * lighting. Unused capacity and invisible emitters must never be serialized. */
    async geometry(frame: number, withTopology: number[]) {
      await sampleReady(view,graph,frame,color,1);
      const output: { [index:number]: object } = {};
      view.group.traverseVisible(o=>{
        const id=o.userData.vfxLayerId;
        if (!(o instanceof T.Mesh) || !id || !(o.material instanceof T.ShaderMaterial)) return;
        const index=graph.layers.findIndex(l=>l.id===id);
        const g=o.geometry as T.BufferGeometry;
        const count=g.drawRange.count;
        if(index<0 || !Number.isInteger(count) || !g.index || count<=0 || count>g.index.count) return;
        const last=g.index.getX(count-2);
        const vertices=last+1;
        const positions=g.getAttribute("position"), attrs=g.getAttribute("state");
        if(!attrs || vertices>positions.count) throw new Error("MESH_LAYOUT");
        // Each complete grid ends on the upper-right vertex, the penultimate
        // index of its final triangle. Count changes therefore leave a stable prefix.
        output[index]={
          vertices, count, order:o.renderOrder, mode:o.material.uniforms.mode.value,
          opacity:o.material.uniforms.life.value, burst:o.material.uniforms.burst.value,
          positions:encode(positions.array,vertices*12), state:encode(attrs.array,vertices*16),
          ...(withTopology[index]>=vertices?{}:{
            indices:encode(new Uint32Array(g.index.array.subarray(0,count))),
            uv:encode(g.getAttribute("uv").array,vertices*8)
          })
        };
      });
      return output;
    },
    async capture(sample: Sample) {
      const { frame, size, view: angle } = sample;
      if (dim !== size) {
        dim = size;
        renderer.setSize(size, size, false);
        output.setSize(size, size, 1);
      }
      const [az, el] = angle === "side" ? [1.58, 0.25]
        : angle === "top" || angle === "layoutTop" ? [0, 1.54] : [shot?.az ?? 0.46, shot?.el ?? 0.78];
      camera.position.set(range * Math.cos(el) * Math.sin(az),
        height + range * Math.sin(el), range * Math.cos(el) * Math.cos(az));
      camera.lookAt(0, height, 0);
      renderer.setClearColor(angle === "day" ? light : dark);
      const stage = angle === "stage";
      world.root.visible = stage;
      const guide = angle === "layout" || angle === "layoutTop";
      view.group.visible = !guide;
      if (guide) {
        if (!blocking) {
          blocking = createBlocking(graph);
          scene.add(blocking.root);
        }
        blocking.update(frame);
      } else {
        await sampleReady(view, graph, frame, color, 1);
      }
      if (blocking) blocking.root.visible = guide;
      if (view.group.userData.spatialNotice) throw new Error("MATERIAL_SUBSTITUTION");
      renderer.info.reset();
      output.render(scene, camera);
      const gl = renderer.getContext();
      const error = gl.getError();
      if (shaderFailure || gl.isContextLost() || error !== gl.NO_ERROR) {
        const detail=shaderFailure || (gl.isContextLost() ? "CONTEXT_LOST" : "GL_"+error.toString(16));
        throw new Error("WEBGL_PREVIEW_FAILED "+angle+" F"+frame+" "+detail);
      }
      return {
        png: renderer.domElement.toDataURL("image/png").split(",")[1],
        triangles: renderer.info.render.triangles,
        calls: renderer.info.render.calls,
        background: angle === "day" ? light : dark,
      };
    },
    dispose() {
      blocking?.dispose();
      world.dispose();
      view.dispose();
      output.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
    },
  };
}
