import { expect, test } from "@playwright/test";
import * as T from "three";
import { createContacts } from "../src/vfxContacts";
import { pose } from "../src/vfxPose";
import type { VfxGraph, VfxLayer } from "../src/vfx";

function fixture(...parts: [string, string][]) {
  const layers: VfxLayer[] = parts.map(([shape, motion], i) => ({
    id: "form" + i, name: shape, shape, motion, visible: true, layout: "center",
    nodes: [{ id: "form" + i, name: shape, kind: "form", keys: {},
      params: { count: 1, size: 0.5, opacity: 1, speed: 1, spin: 0 } }],
  }));
  const graph: VfxGraph = {
    version: 1, layers,
    design: { version: 1, seed: 1, radius: 2, loop: false, frames: 60, spatial: true, surface: "flow" },
  };
  const d = graph.design!;
  const world = new T.Group();
  world.position.set(9, -5, 7);
  world.scale.set(1.3, 0.7, 1.9);
  world.rotation.set(0.2, 0.41, 0.08);
  const root = new T.Group(), objects = new T.Group();
  for (const g of [root, objects]) {
    g.scale.setScalar(d.radius);
    g.position.set(-1, 0.2, 0.5);
    g.rotation.y = -0.51;
    world.add(g);
  }
  const contacts = createContacts();
  const batches = layers.map((layer) => {
    const batch = new T.InstancedMesh(new T.PlaneGeometry(), new T.MeshBasicMaterial(), 1);
    batch.userData.vfxLayerId = layer.id;
    root.add(batch);
    return batch;
  });
  function render(frame: number) {
    const f = d.loop ? frame % d.frames : frame;
    const original = batches.map((batch, i) => {
      const [x, y, z, yaw, width, length] = pose(
        layers[i], d.seed, 0, 1, f / d.frames, f / d.frames, 0, 0.5, 0.015 + i * 0.009, d.loop, d,
      );
      const obj = new T.Object3D();
      obj.position.set(x, y, z);
      obj.rotation.set(layers[i].motion === "splash" ? 0 : Math.PI / 2, yaw, 0);
      obj.scale.set(Math.max(0.00001, width), 1, Math.max(0.00001, length));
      obj.updateMatrix();
      batch.visible = true;
      batch.setMatrixAt(0, obj.matrix);
      return matrix(i);
    });
    contacts.update(root, graph, frame, [objects], "#ee6821", 1);
    return original;
  }
  function matrix(i: number) {
    const m = new T.Matrix4();
    batches[i].getMatrixAt(0, m);
    return m;
  }
  function box(x: number, y: number, width: number, height: number) {
    const mesh = new T.Mesh(new T.BoxGeometry(width, height, 2));
    mesh.position.set(x, y, 0);
    objects.add(mesh);
    return mesh;
  }
  return {
    layers, d, root, objects, contacts, render, matrix, batches, box,
    pos: (i: number) => new T.Vector3().setFromMatrixPosition(matrix(i)),
  };
}

test("倾斜屋顶按三角面截住带风雨丝，水纹跟随最高接触面的法线与位移", () => {
  const fx = fixture(["drop", "fall"], ["wave", "splash"]);
  fx.box(0, 0.2, 2, 0.4);
  const slope = new T.Mesh(new T.PlaneGeometry(3, 3).rotateX(-Math.PI / 2));
  slope.position.y = 0.72;
  slope.rotation.z = 0.22;
  fx.objects.add(slope);
  fx.render(2);
  const height = 0.72 / (1 - (0.17 / 1.75) * Math.tan(0.22));
  const face = new T.Vector3(-Math.sin(0.22), Math.cos(0.22), 0);
  const wave = fx.pos(1).addScaledVector(face, -0.004);
  expect(wave.y).toBeCloseTo(height, 5);
  expect(wave.x).toBeCloseTo(0.17 * height / 1.75, 5);
  expect(new T.Vector3(0, 1, 0).transformDirection(fx.matrix(1)).distanceTo(face)).toBeLessThan(1e-5);
  expect(fx.pos(0).y).toBeGreaterThan(height);
  expect(fx.pos(0).x).toBeCloseTo((fx.pos(0).y - 0.015) * 0.17 / 1.75, 5);
  expect((fx.root.getObjectByName("VfxSplashSpray") as T.InstancedMesh).count).toBe(4);
  slope.position.x = 4;
  fx.render(2);
  expect(fx.pos(1).y).toBeCloseTo(0.404, 5);
  fx.objects.visible = false;
  const original = fx.render(2);
  expect(fx.matrix(0)).toEqual(original[0]);
  expect(fx.matrix(1)).toEqual(original[1]);
  expect(fx.root.getObjectByName("VfxSplashSpray")?.visible).toBe(false);
  fx.contacts.dispose();
  expect(fx.root.children).toEqual(fx.batches);
});

test("手工屋顶优先于较低模型，网格孔洞不会被包围盒填满，旧设计逐实例不变", () => {
  const fx = fixture(["drop", "fall"], ["wave", "splash"]);
  fx.d.roof = { width: 0.5, depth: 0.5, height: 0.65 };
  fx.box(0, 0.1, 2, 0.2);
  const ring = new T.Mesh(new T.RingGeometry(0.3, 1, 24).rotateX(-Math.PI / 2));
  ring.position.y = 1.2;
  fx.objects.add(ring);
  const original = fx.render(2);
  expect(fx.matrix(0)).toEqual(original[0]);
  expect(fx.matrix(1)).toEqual(original[1]);
  ring.position.x = -0.4;
  fx.render(2);
  expect(fx.pos(1).y).toBeCloseTo(1.204);
  fx.d.spatial = false;
  fx.render(2);
  expect(fx.matrix(1)).toEqual(original[1]);
  fx.d.spatial = true;
  fx.d.surface = "classic";
  const classic = fx.render(2);
  expect(fx.matrix(1)).toEqual(classic[1]);
  fx.contacts.dispose();
});

test("雪花跟随已变形的角色网格，时间轴循环可复现", () => {
  const fx = fixture(["flake", "fall"]);
  fx.d.loop = true;
  const plane = new T.PlaneGeometry(4, 4).rotateX(-Math.PI / 2);
  plane.setAttribute("skinIndex", new T.Uint16BufferAttribute(new Uint16Array(16), 4));
  plane.setAttribute("skinWeight", new T.Float32BufferAttribute([1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0], 4));
  const skin = new T.SkinnedMesh(plane);
  const bone = new T.Bone();
  skin.add(bone);
  skin.bind(new T.Skeleton([bone]));
  fx.objects.add(skin);
  function move(y: number) {
    bone.position.y = y;
    fx.objects.updateWorldMatrix(true, false);
    fx.objects.updateMatrixWorld(true);
  }
  move(0.9);
  fx.render(46);
  expect(fx.pos(0).y).toBeGreaterThan(0.9);
  const first = fx.matrix(0);
  move(0.43);
  fx.render(46);
  expect(fx.pos(0).y).toBeGreaterThan(0.43);
  expect(fx.pos(0).y).toBeLessThan(0.6);
  move(0.9);
  fx.render(106);
  expect(fx.matrix(0)).toEqual(first);
  fx.contacts.dispose();
});

test("薄墙扫掠命中会遮断拖尾、朝外迸射并衰减，跳帧和移除物体后恢复", () => {
  const fx = fixture(["comet", "advect"], ["flare", "stream"]);
  fx.layers[0].emitter = {followStream:"form1"};
  fx.layers[1].impactResponse = "burst";
  const wall = fx.box(0.001, 0.7, 0.002, 2);
  fx.render(32);
  const hit = fx.root.userData.vfxImpact;
  expect(hit.age).toBeCloseTo(2, 4);
  expect(hit.point.x).toBeCloseTo(0, 5);
  expect(hit.normal.x).toBeCloseTo(-1);
  expect(fx.batches.every((batch) => !batch.visible)).toBe(true);
  const flash = fx.root.getObjectByName("VfxContactFlash") as T.InstancedMesh<T.PlaneGeometry, T.MeshBasicMaterial>;
  const alpha = flash.material.opacity;
  const matrix = new T.Matrix4();
  flash.getMatrixAt(5, matrix);
  expect(new T.Vector3().setFromMatrixPosition(matrix).x).toBeLessThan(0);
  fx.render(37);
  expect(flash.material.opacity).toBeLessThan(alpha);
  fx.render(48);
  expect(flash.visible).toBe(false);
  expect(fx.batches[0].visible).toBe(false);
  fx.render(14);
  expect(fx.batches[0].visible).toBe(true);
  expect(fx.root.userData.vfxImpact).toBeNull();
  fx.render(32);
  const again = new T.Matrix4();
  flash.getMatrixAt(5, again);
  expect(again).toEqual(matrix);
  wall.removeFromParent();
  fx.render(39);
  expect(fx.batches[0].visible).toBe(true);
  expect(flash.visible).toBe(false);
  fx.contacts.dispose();
  expect(fx.root.children).toEqual(fx.batches);
});

test("各自检测投射物碰撞，未关联图层和另一条轨迹不受影响", () => {
  const fx = fixture(["comet", "stream"], ["flare", "stream"], ["star", "advect"],
                     ["star", "advect"], ["star", "advect"]);
  fx.layers[1].nodes[0].params.speed = 0.25;
  fx.layers[2].emitter = {followStream:"form0"};
  fx.layers[3].emitter = {followStream:"form1"};
  fx.box(0.001, 0.7, 0.002, 2);
  fx.render(38);
  expect([...fx.root.userData.vfxImpacts.keys()]).toEqual(["form0"]);
  expect(fx.batches.map(b => b.visible)).toEqual([false,true,false,true,true]);
  expect(fx.root.getObjectByName("VfxContactFlash")).toBeUndefined();
  fx.render(5);
  expect(fx.batches.every(b => b.visible)).toBe(true);
  fx.contacts.dispose();
});
