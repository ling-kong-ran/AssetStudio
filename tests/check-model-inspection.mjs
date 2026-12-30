import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import { inspectMaterials } from "../src/modelInspection.ts";

for (const mode of ["chrome", "checker", "wireframe", "baseColor", "normals", "clay"]) {
  test(`inspection ${mode} restores shared materials and releases only temporary GPU resources`, () => {
    const root = new THREE.Group();
    const original = new THREE.MeshStandardMaterial({ normalMap: new THREE.Texture(), map: new THREE.Texture() });
    original.normalScale.set(0.7, -0.7);
    original.onBeforeCompile = () => {}; // Represents the Studio micro-detail hook.
    const slots = [original, original];
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(), slots);
    const shared = new THREE.SkinnedMesh(mesh.geometry, original);
    root.add(mesh, shared);
    const disposed = [];
    const observe = item => item.addEventListener("dispose", () => disposed.push(item));
    [original, original.normalMap, original.map].forEach(observe);
    const restore = inspectMaterials(root, mode);
    const override = shared.material;
    observe(override);
    assert.notEqual(override, original);
    assert.equal(mesh.material[0], override);
    assert.equal(mesh.material[1], override);
    assert.notEqual(override.onBeforeCompile, original.onBeforeCompile);
    const expected = [override];
    if (mode === "chrome") {
      assert.equal(override.normalMap, original.normalMap);
      assert.deepEqual(override.normalScale, original.normalScale);
      assert.equal(override.map, null);
    } else if (mode === "baseColor") {
      assert.equal(override.map, original.map);
      assert.equal(override.vertexColors, false);
      assert.equal(override.toneMapped, false);
      assert.ok(override.isMeshBasicMaterial);
    } else if (mode === "normals") {
      assert.ok(override.isMeshNormalMaterial);
      assert.equal(override.normalMap, null);
    } else if (mode === "clay") {
      assert.equal(override.color.r, .18);
      assert.equal(override.map, null);
      assert.equal(override.normalMap, null);
      assert.equal(override.metalness, 0);
    } else if (mode === "checker") {
      assert.ok(override.map.isDataTexture);
      assert.equal(override.map.channel, 0);
      assert.equal(override.map.wrapS, THREE.RepeatWrapping);
      observe(override.map);
      expected.push(override.map);
    } else {
      assert.equal(override.wireframe, true);
    }
    restore();
    assert.equal(mesh.material, slots);
    assert.equal(shared.material, original);
    assert.deepEqual(disposed, expected);
  });
}
