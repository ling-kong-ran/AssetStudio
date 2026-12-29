import * as THREE from "three";
import type { GLTF } from "three/addons/loaders/GLTFLoader.js";

export type SurfaceId = { node: number; material: number | null; index: number };

/** The loader can rename nodes or group several primitives under one node. Follow its glTF links. */
export function surfaceAddress(asset: GLTF, mesh: THREE.Mesh) {
  const links = asset.parser.associations;
  let node: number | undefined;
  for (let obj: THREE.Object3D | null = mesh; obj && node === undefined; obj = obj.parent)
    node = links.get(obj)?.nodes;
  const gltf = asset.parser.json;
  const part = links.get(mesh) as { meshes?: number; primitives?: number } | undefined;
  if (node === undefined || part?.meshes === undefined || part.primitives === undefined
    || gltf.nodes[node].mesh !== part.meshes) throw Error("Missing source node or primitive for surface check");
  const material: number | null = gltf.meshes[part.meshes].primitives[part.primitives].material ?? null;
  return { node, primitive: part.primitives, material };
}

function source(asset: GLTF, mesh: THREE.Mesh) {
  const { node, primitive, material } = surfaceAddress(asset, mesh);
  const links = asset.parser.associations;
  if (Array.isArray(mesh.material) || material !== (links.get(mesh.material)?.materials ?? null))
    throw Error(`The material changed on node ${node}, primitive ${primitive}`);
  return { node, material };
}

function marked(material: THREE.Material, index: number) {
  if (!(material instanceof THREE.MeshStandardMaterial || material instanceof THREE.MeshBasicMaterial))
    throw Error(`Unsupported material for surface check: ${material.type}`);
  const marker = new THREE.MeshBasicMaterial({
    map: material.map, opacity: material.opacity, alphaMap: material.alphaMap, alphaTest: material.alphaTest,
    vertexColors: material.vertexColors, side: material.side, visible: material.visible,
    toneMapped: false, blending: THREE.NoBlending,
  });
  // Keep the loader's texture transform, per-vertex alpha, cutout tests and face culling. Write an
  // exact little-endian index to a single-sample RGBA8 target before lighting or colour correction.
  marker.onBeforeCompile = shader => {
    const end = shader.fragmentShader.indexOf("#include <opaque_fragment>");
    if (end < 0) throw Error("Missing material output stage for surface check");
    shader.uniforms.surfaceId = { value: new THREE.Vector4(
      index & 255, (index >>> 8) & 255, (index >>> 16) & 255, index >>> 24,
    ).divideScalar(255) };
    shader.uniforms.blended = { value: material.transparent };
    shader.fragmentShader = `uniform vec4 surfaceId;
uniform bool blended;
${shader.fragmentShader.slice(0, end)}
if (blended && diffuseColor.a <= 0.0) discard;
gl_FragColor = surfaceId;
}`;
  };
  return marker;
}

function encoded(bytes: Uint8Array<ArrayBuffer>) {
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(new Blob([bytes], { type: "application/octet-stream" }));
  });
}

/** The foreground layer locates the named surfaces. It does not measure refraction or translucency. */
export function surfaceIds(renderer: THREE.WebGLRenderer, asset: GLTF, scene: THREE.Scene,
  size: number, surfaces: SurfaceId[]) {
  const targets = new Map<number, Map<number | null, number>>();
  for (const { node, material, index } of surfaces) {
    const slots = targets.get(node) ?? new Map();
    if (slots.has(material)) throw Error(`Duplicate surface on node ${node}`);
    slots.set(material, index);
    targets.set(node, slots);
  }
  const found = new Set<number>();
  const meshes: Array<{ mesh: THREE.Mesh; original: THREE.Material; marker: THREE.Material }> = [];
  asset.scene.traverse(obj => {
    if (!(obj instanceof THREE.Mesh)) return;
    const { node, material } = source(asset, obj);
    const index = targets.get(node)?.get(material) ?? 0;
    if (index) found.add(index);
    meshes.push({ mesh: obj, original: obj.material, marker: marked(obj.material, index) });
  });
  if (found.size !== surfaces.length) throw Error("Missing projected surface in the viewer");
  const target = new THREE.WebGLRenderTarget(size, size);
  const pixels = new Uint8Array(size * size * 4);
  return {
    draw(camera: THREE.Camera) {
      const backdrop = scene.background;
      const clear = renderer.getClearColor(new THREE.Color()), alpha = renderer.getClearAlpha();
      try {
        scene.background = null;
        for (const { mesh, marker } of meshes) mesh.material = marker;
        renderer.setRenderTarget(target);
        renderer.setClearColor(0, 0);
        renderer.render(scene, camera);
        renderer.readRenderTargetPixels(target, 0, 0, size, size, pixels);
        const gl = renderer.getContext();
        if (gl.isContextLost() || gl.getError() !== gl.NO_ERROR) throw Error("Cannot read viewer surface IDs");
        return encoded(pixels);
      } finally {
        renderer.setRenderTarget(null);
        renderer.setClearColor(clear, alpha);
        for (const { mesh, original } of meshes) mesh.material = original;
        scene.background = backdrop;
      }
    },
    dispose() {
      for (const { marker } of meshes) marker.dispose();
      target.dispose();
    },
  };
}
