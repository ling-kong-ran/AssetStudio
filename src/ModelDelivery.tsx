import budgets from "../core_daemon/data/game_budgets.json";
import {t} from "./i18n";

type Primitive = {indices?: number; mode?: number; attributes: Record<string, number>};
type Glb = {
  scene?: number;
  scenes?: { nodes?: number[] }[];
  nodes?: { mesh?: number; children?: number[];
    extensions?: { EXT_mesh_gpu_instancing?: { attributes: Record<string, number> } } }[];
  meshes: {primitives: Primitive[]}[];
  accessors: {count: number}[];
  materials?: unknown[];
  images?: {uri?: string}[];
  buffers?: {uri?: string}[];
  animations?: unknown[];
  skins?: unknown[];
};

/** Budget categories offered in the delivery section, and the shared limits from core_daemon/data/game_budgets.json. */
export const budgetCategories = ["small_prop","medium_prop","large_prop","character","vehicle","architecture"] as const;
export type BudgetCategory = typeof budgetCategories[number];
export const gameBudgets = budgets;

export type GameSpec = {
  category: BudgetCategory;
  platform: "pc" | "mobile";
  maxTriangles: number | null;
  lodLevels?: number[];
  includeColliders?: boolean;
};

/** Revisions may also come from older builds or imported assets. */
export function readGameSpec(raw: unknown): GameSpec | null {
  if (!raw || typeof raw !== "object") return null;
  const { category, platform, maxTriangles, lodLevels, includeColliders } = raw as Partial<GameSpec>;
  if (!category || !budgetCategories.includes(category) || (platform !== "pc" && platform !== "mobile")
      || !Number.isInteger(maxTriangles) || !maxTriangles || maxTriangles < 1) return null;
  const validLevels = Array.isArray(lodLevels) && lodLevels[0] === 1
    && lodLevels.every(r => Number.isFinite(r) && r > 0 && r <= 1);
  return { category, platform, maxTriangles, lodLevels: validLevels ? lodLevels : undefined,
    ...(typeof includeColliders === "boolean" ? { includeColliders } : {}) };
}

function readDocument(bytes:ArrayBuffer):Glb {
  const view = new DataView(bytes);
  if (view.getUint32(0,true)!==0x46546c67 || view.getUint32(4,true)!==2 ||
      view.getUint32(8,true)!==bytes.byteLength || view.getUint32(16,true)!==0x4e4f534a) {
    throw Error(t("无法读取 GLB 2.0 文件头"));
  }
  const json = new Uint8Array(bytes,20,view.getUint32(12,true));
  return JSON.parse(new TextDecoder().decode(json));
}

// Count geometry stored in each mesh once. Instancing, active LOD and culling belong to runtime profiling.
export function inspectGlb(bytes: ArrayBuffer) {
  const doc=readDocument(bytes);
  // A prototype can appear several times in the active scene. Count each
  // placement, without allocating a copy of the primitive list per instance.
  const nodes = doc.nodes;
  const counts = (doc.meshes ?? []).map(() => nodes?.length ? 0 : 1);
  if (nodes?.length) {
    const pending = [...(doc.scenes?.[doc.scene ?? 0]?.nodes ?? nodes.keys())];
    const seen = new Set<number>();
    while (pending.length) {
      const index = pending.pop()!;
      const node = nodes[index];
      if (!node || seen.has(index)) continue;
      seen.add(index);
      for (const child of node.children ?? []) pending.push(child);
      if (node.mesh === undefined || counts[node.mesh] === undefined) continue;
      const attr = Object.values(node.extensions?.EXT_mesh_gpu_instancing?.attributes ?? {})[0];
      counts[node.mesh] += doc.accessors[attr]?.count ?? 1;
    }
  }
  const primitives = (doc.meshes ?? []).flatMap((m, i) => counts[i] ? m.primitives : []);
  let triangles = 0;
  for (const [i, copies] of counts.entries()) {
    if (!copies) continue;
    for (const prim of doc.meshes[i].primitives) {
      const count = doc.accessors[prim.indices ?? prim.attributes.POSITION].count;
      const mode = prim.mode ?? 4;
      if (mode === 4) triangles += copies * Math.floor(count/3);
      if (mode === 5 || mode === 6) triangles += copies * Math.max(0,count-2);
    }
  }
  const warnings: string[] = [];
  const missingNormals = primitives.some(p=>p.attributes.NORMAL===undefined);
  const missingUv = primitives.some(p=>p.attributes.TEXCOORD_0===undefined);
  const externalRefs = [...doc.images??[],...doc.buffers??[]].some(item=>item.uri && !item.uri.startsWith("data:"));
  if (!triangles) warnings.push(t("没有三角面，检查是否仅包含动作。"));
  if (missingNormals) warnings.push(t("部分网格缺少法线，可能出现硬边。"));
  if (missingUv) warnings.push(t("部分网格缺少 UV0，贴图前需要展开。"));
  if (externalRefs) warnings.push(t("文件有外部引用，请检查资源是否齐全。"));
  return {
    triangles, missingNormals, missingUv, externalRefs,
    materials: doc.materials?.length ?? 0, textures: doc.images?.length ?? 0,
    animations: doc.animations?.length ?? 0, rigged: !!doc.skins?.length, warnings,
  };
}
