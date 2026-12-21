import * as THREE from "three";

export function createDarkStudioEnvironment(renderer: THREE.WebGLRenderer): {
  envRT: THREE.WebGLRenderTarget;
  pmrem: THREE.PMREMGenerator;
} {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color("#05070b");
  const plane = new THREE.PlaneGeometry();
  const materials: THREE.MeshBasicMaterial[] = [];
  function panel(position: [number, number, number], width: number, height: number, color: number, gain: number) {
    const material = new THREE.MeshBasicMaterial({
      color: new THREE.Color(color).multiplyScalar(gain),
      toneMapped: false,
    });
    materials.push(material);
    const mesh = new THREE.Mesh(plane, material);
    mesh.scale.set(width, height, 1);
    mesh.position.set(...position);
    mesh.lookAt(0, 0, 0);
    scene.add(mesh);
    return mesh;
  }
  panel([3.5, 1.5, 3], 1.2, 6, 0xffe1ba, 8);
  panel([-3, 0.8, -2.5], 0.72, 5, 0x92beee, 6);
  panel([0, 4, -0.7], 3.2, 0.3, 0xd8e9ff, 3);
  panel([0, -4, 0], 30, 30, 0x030406, 1).rotation.set(-Math.PI / 2, 0, 0);

  const pmrem = new THREE.PMREMGenerator(renderer);
  try {
    return { envRT: pmrem.fromScene(scene, 0.02), pmrem };
  } catch (error) {
    pmrem.dispose();
    throw error;
  } finally {
    plane.dispose();
    for (const material of materials) material.dispose();
  }
}
