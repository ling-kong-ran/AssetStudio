// node --experimental-transform-types --import ./tests/ts-resolve.mjs --test tests/check-ui-cleanup.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { collapseAssetLineages } from "../src/useProduction.ts";
import { isAnimatedModel, normalizeEnvironmentId, parseEnvironmentId } from "../src/director/model.ts";

test("collapseAssetLineages joins ONLY by explicit parentAssetId/operation.parentId, never by name", () => {
  const items = [
    { id: "a1", name: "Knight", source: "agent_model", createdAt: 100 },
    { id: "a2", name: "Knight · R2", source: "agent_model", createdAt: 200 },
    { id: "b1", name: "Alpha", source: "agent_model", createdAt: 150 },
    { id: "b2", name: "CompletelyDifferentName", source: "agent_model", parentAssetId: "b1", createdAt: 250 },
  ];
  const { heads, historyById, selectedCanonicalId } = collapseAssetLineages(items, "b1");
  assert.equal(heads.length, 3, "same-name assets without parentAssetId must NOT be collapsed");
  assert.deepEqual(
    heads.map((h) => h.id),
    ["b2", "a2", "a1"],
  );
  assert.equal(selectedCanonicalId, "b2");
  assert.equal(historyById.get("b2")?.length, 2);
  assert.equal(historyById.get("a2")?.length, 1);
  assert.equal(heads.find((h) => h.id === "b2")?.name, "CompletelyDifferentName");
});

test("parseEnvironmentId and normalizeEnvironmentId reject aliases and unknown values", () => {
  for (const id of ["studio", "saltlake", "aurora", "lava", "starport", "sanctum"]) {
    assert.equal(parseEnvironmentId(id), id);
    assert.equal(normalizeEnvironmentId(id), id);
  }
  for (const bad of ["dusk", "sunset", "cyber", "night", "space", "forest", "snow", "volcano", "ruins", "temple", "unknown", ""]) {
    assert.equal(parseEnvironmentId(bad), null);
    assert.throws(() => normalizeEnvironmentId(bad));
  }
});

test("isAnimatedModel uses explicit category or skin/animation counts, never names or tags", () => {
  // Counterexample: prop named like an animated character with animation tags must NOT be classified as animated
  assert.equal(
    isAnimatedModel({
      id: "m1",
      name: "Mixamo 动画绑定施法人偶",
      source: "import",
      category: "scene_prop",
      tags: ["动画", "绑定", "rig", "anim"],
    }),
    false,
  );
  // Explicit skinCount / animationCount or category on an arbitrarily named asset IS animated
  assert.equal(
    isAnimatedModel({
      id: "m2",
      name: "Box",
      source: "import",
      category: "scene_prop",
      skinCount: 1,
    }),
    true,
  );
  assert.equal(
    isAnimatedModel({
      id: "m3",
      name: "Crate",
      source: "import",
      category: "scene_prop",
      operation: { animationCount: 2 },
    }),
    true,
  );
  assert.equal(
    isAnimatedModel({
      id: "m4",
      name: "Crate",
      source: "import",
      category: "rigged_char",
    }),
    true,
  );
});
