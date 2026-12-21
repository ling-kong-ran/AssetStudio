import * as THREE from "three";

export type InspectionMode = "standard" | "chrome" | "checker" | "wireframe";

function createUvChecker() {
  const pixels = new Uint8Array([230, 230, 230, 255, 55, 63, 73, 255,
                                 55, 63, 73, 255, 230, 230, 230, 255]);
  const texture = new THREE.DataTexture(pixels, 2, 2);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(16, 16);
  texture.magFilter = THREE.NearestFilter;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.generateMipmaps = true;
  texture.needsUpdate = true;
  return texture;
}

/** Replace render materials for this inspection and return the matching cleanup. */
export function inspectMaterials(root: THREE.Object3D, mode: Exclude<InspectionMode, "standard">) {
  const originals = new Map<THREE.Mesh, THREE.Material | THREE.Material[]>();
  const overrides = new Map<THREE.Material, THREE.Material>();
  const checker = mode === "checker" ? createUvChecker() : null;
  const override = (source: THREE.Material) => {
    let mat = overrides.get(source);
    if (mat) return mat;
    if (mode === "chrome") {
      const chrome = new THREE.MeshStandardMaterial({
        color: 0xd8dde3, metalness: 1, roughness: 0.2, side: source.side,
      });
      if (source instanceof THREE.MeshStandardMaterial) {
        chrome.normalMap = source.normalMap;
        chrome.normalMapType = source.normalMapType;
        chrome.normalScale.copy(source.normalScale);
        chrome.flatShading = source.flatShading;
      }
      mat = chrome;
    } else {
      mat = new THREE.MeshBasicMaterial({
        map: checker, wireframe: mode === "wireframe", side: source.side,
        toneMapped: false,
      });
    }
    overrides.set(source, mat);
    return mat;
  };
  root.traverse(node => {
    if (!(node instanceof THREE.Mesh) || node.userData.__asHighlightOverlay) return;
    originals.set(node, node.material);
    node.material = Array.isArray(node.material) ? node.material.map(override) : override(node.material);
  });
  return () => {
    for (const [mesh, material] of originals) mesh.material = material;
    for (const material of overrides.values()) material.dispose();
    checker?.dispose();
  };
}
