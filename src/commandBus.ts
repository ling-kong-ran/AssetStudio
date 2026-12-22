import { parseDraft, serializeDraft } from "./draftTextures";
import { VFX_CATEGORIES } from "./library";
import { LAST_FRAME, MAX_INTENSITY } from "./sceneLimits";
import type {
  ActorRole,
  Asset,
  AudioCategory,
  RowSoundSpec,
  SceneActor,
  SceneAudioClip,
  SceneAudioCue,
  SceneItem,
  PointBinding, SocketBinding,
  VfxCategory,
} from "./types";
import { SOUND_WEIGHTS } from "./types";
import { t } from "./i18n";
import { fieldAt, isGraph, textureUsers, withField, type VfxGraph, type VfxLayer, type VfxTexture } from "./vfx";

export const DRAFT_KEY = "asset-studio.v1.draft";
/** The default names a scene can carry until it is renamed: shown in the interface language. */
export type DefaultSceneName = "untitled" | "starter" | "stage";
export interface Draft {
  name: string;
  /** Set while the scene keeps a default name; `name` then only holds that name as first written. */
  defaultName?: DefaultSceneName;
  selectedId: string | null;
  items: SceneItem[];
  actors?: SceneActor[];
  audioClips?: SceneAudioClip[];
  audioCues?: SceneAudioCue[];
  customAssets?: Asset[];
}
export type ItemPatch = Partial<Omit<SceneItem, "id" | "category" | "assetId" | "anchor" | "socketBinding" | "pointBindings" | "unavailable" | "sound">> & {
  anchor?: "preview" | null;
  socketBinding?: SocketBinding | null;
  pointBindings?: PointBinding[] | null;
  sound?: RowSoundSpec | null;
  unavailable?: SceneItem["unavailable"] | null;
};
export type ActorPatch = Partial<Omit<SceneActor, "id" | "assetId" | "surface" | "footstepWeight" | "sound">> & {
  surface?: string | null;
  footstepWeight?: SceneActor["footstepWeight"] | null;
  sound?: RowSoundSpec | null;
};
/** A row of a stored scene that cannot be read. It is left out so that the rest opens, and the user is told. */
export interface SkippedRow { list: "customAssets" | "items" | "actors" | "audioClips" | "audioCues"; name: string; reason: string }
export function skippedRowsText(rows: readonly SkippedRow[]): string {
  return t("场景里有 {n} 项无法读取，已跳过，其余内容已打开：{rows}", {
    n: rows.length, rows: rows.map((row) => t("{name}（{reason}）", { name: row.name, reason: row.reason.replace(/[。.]$/, "") })).join(" · "),
  });
}
export type AudioPatch = Partial<Omit<SceneAudioClip, "id" | "audioId" | "url">>;
export type WorkspaceCommand = (
  | {type: "workspace.read" | "asset.list" | "history.list" | "history.undo" | "history.redo" | "scene.new"}
  | {type: "item.read" | "item.remove" | "item.duplicate"; id: string}
  | {type:"asset.read";assetId:string}
  | {type:"vfx.create"; name:string;color:string;category:Asset["category"];tags?:string[];description?:string;graph:VfxGraph}
  | {type: "item.select"; id: string | null}
  | {type: "item.update"; id: string; patch: ItemPatch}
  | {type: "item.add"; assetId: string; x?: number; y?: number; z?: number; anchor?: "preview"; vfx?: VfxGraph; preset?: PresetFields; originPreset?: string; previewOnly?: boolean}
  | {type: "actor.add"; actor: Partial<SceneActor> & { assetId: string }}
  | {type: "actor.update"; id: string; patch: ActorPatch}
  | {type: "actor.remove"; id: string}
  | {type: "audio.add"; audio: Partial<SceneAudioClip> & { audioId: string; url: string }}
  | {type: "audio.update"; id: string; patch: AudioPatch}
  | {type: "audio.remove"; id: string}
  | {type: "audioCue.merge"; cues: Partial<SceneAudioCue>[]}
  | {type: "audioCue.remove"; id: string}
  | {type: "audioCue.clear"}
  | {type: "audioCue.fill"; id: string; audio: Partial<SceneAudioClip> & { audioId: string; url: string }}
  | {type: "audioCue.applyPlan"; clips: Array<Partial<SceneAudioClip> & { audioId: string; url: string }>; filledKeys?: Array<{ startFrame: number; soundClass?: string; material?: string }>; openCues?: Partial<SceneAudioCue>[]}
  | {type: "scene.rename" | "history.branch"; name: string}
  | {type: "scene.restore"; draft: Draft}
  | {type: "scene.load"; name: string; scene: Draft}
  | {type: "history.checkout"; revisionId: string}
  | {type: "history.replay"; revisionIds: string[]}
  /** One field of a layer, named by its dotted path (`look.glow`, `visible`); without a value an optional field goes. */
  | {type: "vfx.layer.set"; id: string; layerId: string; field: string; value?: unknown}
  /** The picture behind a texture name of a design; null takes an unused one away. */
  | {type: "vfx.texture"; id: string; name: string; texture: VfxTexture | null}
) & {expectedRevision?: string; requestId?: string};
export interface CommandResult { ok: boolean; revision: string; data?: unknown; error?: string; code?: string }
export interface RevisionInfo { id: string; parentId: string | null; timestamp: number; label: string; type: string; replayedFrom?: string }
type EditCommand = Extract<WorkspaceCommand, {type:"vfx.layer.set" | "vfx.texture"}>;
interface Delta {
  name?: string;
  /** Sent with every name change; deltas saved before it existed carry only the name. */
  defaultName?: DefaultSceneName | null;
  selectedId: string | null;
  added: SceneItem[];
  removed: string[];
  updated: {id: string; patch: ItemPatch}[];
  order?: string[];
  assetsAdded?:Asset[];
  assetsRemoved?:string[];
  actors?: SceneActor[];
  audioClips?: SceneAudioClip[];
  audioCues?: SceneAudioCue[];
}
interface Revision extends RevisionInfo { delta?: Delta; command?: EditCommand; snapshot: Draft }
interface Receipt { requestId: string; fingerprint: string; result: CommandResult }
interface BusState {
  head: string; nodes: ReadonlyMap<string, Revision>; selectedId: string | null;
  redoPath: Record<string,string>; receipts: Receipt[];
}
type Preview =
  | { kind: "item"; id: string; revision: string; item: SceneItem }
  | { kind: "actor"; id: string; revision: string; actor: SceneActor };
const LIMITS: Record<string, readonly [number,number]> = {
  x:[-1000,1000], y:[-1000,1000], z:[-1000,1000], scale:[.05,20], intensity:[0,MAX_INTENSITY],
  rotation:[-3600,3600], startFrame:[0,LAST_FRAME],
};
// What a scene item of a cloud preset needs (src/vfxPresets.ts): the design comes with the command.
type PresetFields = {name:string;color:string;category:Asset["category"];tags?:string[];description?:string};
const COLOR = /^#[0-9a-f]{6}$/i;
// A placed preset is the user's scene data: the saved instance carries its own category, colour and design, so it loads
// as a standalone effect whatever the cloud offers today.
type PlacedAsset = Pick<Asset, "id" | "name" | "category" | "color" | "vfx">;
function standaloneAsset(row:Record<string,unknown>):PlacedAsset {
  const id=row.assetId, category=normalizeVfxCategory(row.category);
  if(typeof id!=="string"||!(isObject(row.vfx)||isObject(row.unavailable)||typeof row.originPreset==="string")) fail("INVALID",t("未知资产或重复实例 ID。"));
  if(!category) fail("INVALID",t("缺少特效类别，或类别不是 {names} 之一。",{names:VFX_CATEGORIES.join(" / ")}));
  if(typeof row.color!=="string"||!COLOR.test(row.color)) fail("INVALID",t("特效颜色需要六位 RGB（#RRGGBB）"));
  return {id,name:nameOf(row.name)||id,color:row.color,category};
}
const patchKeys = ["name","color","anchor","socketBinding","pointBindings","x","y","z","rotation","scale","intensity","startFrame","visible","sound","vfx","originPreset","previewOnly","unavailable"] as const;
const jsonEqual = (a:unknown,b:unknown) => a === b || JSON.stringify(a) === JSON.stringify(b);
export function isObject(value: unknown): value is Record<string,unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}
export function generateId() {
  return typeof crypto.randomUUID === "function" ? crypto.randomUUID()
    : Array.from(crypto.getRandomValues(new Uint32Array(4)), n => n.toString(16).padStart(8,"0")).join("");
}
export function nameOf(value: unknown): string { return typeof value === "string" ? value.trim().slice(0,80) : ""; }

function readDefaultName(value: unknown): DefaultSceneName | undefined {
  return value === "untitled" || value === "starter" || value === "stage" ? value : undefined;
}
export function defaultSceneTitle(kind: DefaultSceneName): string {
  return kind === "starter" ? t("未命名特效") : kind === "stage" ? t("未命名舞台") : t("未命名特效组合");
}
/** A scene's name as shown, exported and sent to the daemon: a default name in the interface language. */
export function sceneTitle(scene: {name: string; defaultName?: DefaultSceneName | null}): string {
  return scene.defaultName ? defaultSceneTitle(scene.defaultName) : scene.name;
}
function withName(scene: Draft, name: string, defaultName: DefaultSceneName | undefined): Draft {
  const {defaultName: _old, ...rest} = scene;
  return defaultName ? {...rest, name, defaultName} : {...rest, name};
}
class CommandError extends Error { constructor(readonly code:string, message:string){ super(message); } }
function fail(code:string, message:string): never { throw new CommandError(code,message); }
function checkedName(value:unknown) {
  if(typeof value!=="string" || !value.trim() || value.trim().length>80) fail("INVALID",t("名称须为 1 至 80 个字符。"));
  return value.trim();
}
function freeze<T>(obj:T):T {
  if(obj && typeof obj==="object" && !Object.isFrozen(obj)) {
    for(const value of Object.values(obj)) freeze(value);
    Object.freeze(obj);
  }
  return obj;
}
const SOUND_FIELDS=["soundClass","material","weight","at","marker","volume","durationSec","name"];
/** The shape of a chosen sound; which classes and materials exist is the daemon's to say (/production/sfx/classes). */
function readSound(raw:unknown):RowSoundSpec {
  const bad=():never=>fail("INVALID",t("声音设置无效：需要 soundClass、material 和 weight（light / medium / heavy）。"));
  if(!isObject(raw)||typeof raw.soundClass!=="string"||!raw.soundClass.trim()||typeof raw.material!=="string") return bad();
  const unknown=Object.keys(raw).find(k=>!SOUND_FIELDS.includes(k));
  if(unknown) fail("INVALID",t("声音设置里没有 {field} 这一项。",{field:unknown}));
  if(raw.at!=null&&raw.marker!=null) fail("INVALID",t("声音的 at 和 marker 只能写一个。"));
  if(raw.marker!=null&&(typeof raw.marker!=="string"||!raw.marker.trim())) return bad();
  const weight=SOUND_WEIGHTS.find(w=>w===raw.weight)??bad();
  const number=(value:unknown,lo:number,hi:number,whole=false)=>
    typeof value==="number"&&value>=lo&&value<=hi&&(!whole||Number.isInteger(value))?value:bad();
  return {
    soundClass:raw.soundClass.trim(),material:raw.material.trim(),weight,
    ...(raw.at==null?{}:{at:number(raw.at,0,LAST_FRAME,true)}),
    ...(typeof raw.marker==="string"?{marker:raw.marker}:{}),
    ...(raw.volume==null?{}:{volume:number(raw.volume,0,1.5)}),
    ...(raw.durationSec==null?{}:{durationSec:number(raw.durationSec,.01,60)}),
    ...(nameOf(raw.name)?{name:nameOf(raw.name)}:{}),
  };
}
/** `raw`'s sound fields on top of an actor: a value sets, null clears, absent keeps. */
function withActorSound(actor:SceneActor,raw:Record<string,unknown>):SceneActor {
  const next={...actor};
  if(raw.surface===null) delete next.surface;
  else if(raw.surface!==undefined) {
    if(typeof raw.surface!=="string"||!raw.surface.trim()) fail("INVALID",t("脚步地面需要是一种材质。"));
    next.surface=raw.surface.trim();
  }
  if(raw.footstepWeight===null) delete next.footstepWeight;
  else if(raw.footstepWeight!==undefined)
    next.footstepWeight=SOUND_WEIGHTS.find(w=>w===raw.footstepWeight)??fail("INVALID",t("脚步轻重需要是 light、medium 或 heavy。"));
  if(raw.sound===null) delete next.sound;
  else if(raw.sound!==undefined) next.sound=readSound(raw.sound);
  return next;
}
function makeItem(asset:PlacedAsset,id:string):SceneItem {
  return {id,assetId:asset.id,name:asset.name,category:asset.category,color:asset.color,x:0,y:0,z:0,rotation:0,
    scale:1,intensity:1,startFrame:0,visible:true,...(asset.vfx?{vfx:structuredClone(asset.vfx)}:{})};
}
function applyPatch(base:SceneItem, raw:unknown, strict=true):SceneItem {
  if(!isObject(raw)) fail("INVALID",t("实例属性必须是对象。"));
  const item={...base};
  for(const [key,val] of Object.entries(raw)) {
    if(Object.hasOwn(LIMITS,key)) {
      const [lo,hi]=LIMITS[key];
      if(typeof val!=="number" || !Number.isFinite(val) || (strict && (val<lo || val>hi || (key==="startFrame"&&!Number.isInteger(val))))) {
        if(strict) fail("INVALID",t("{key} 超出有效范围。",{key})); continue;
      }
      const number=Math.min(hi,Math.max(lo,val));
      Object.assign(item,{[key]:key==="startFrame"?Math.round(number):number});
    } else if(key==="name" && nameOf(val)) item.name=strict?checkedName(val):nameOf(val);
    else if(key==="visible" && typeof val==="boolean") item.visible=val;
    else if(key==="color" && typeof val==="string" && COLOR.test(val)) item.color=val;
    else if(key==="anchor" && val==="preview") item.anchor="preview";
    else if(key==="anchor" && val==null) delete item.anchor;
    else if(key==="socketBinding" && val==null) delete item.socketBinding;
    else if(key==="socketBinding" && isObject(val) && typeof val.actorId==="string" && val.actorId.trim() && typeof val.boneName==="string" && val.boneName.trim()) {
      const mode = val.mode === "detach_at_start" ? "detach_at_start" : "follow";
      item.socketBinding = { actorId: val.actorId.trim().slice(0, 128), boneName: val.boneName.trim().slice(0, 128), mode };
    }
    else if(key==="pointBindings") { const rows=val==null?[]:readPointBindings(val); if(rows.length) item.pointBindings=rows; else delete item.pointBindings; }
    else if(key==="sound") { if(val==null) delete item.sound; else item.sound=readSound(val); }
    else if(key==="vfx" && val==null) delete item.vfx;
    else if(key==="vfx" && isGraph(val)) {
      item.vfx=val;
      delete item.unavailable;
    } else if(key==="originPreset" && val==null) delete item.originPreset;
    else if(key==="originPreset" && typeof val==="string" && val.trim()) item.originPreset=val.trim().slice(0,160);
    else if(key==="previewOnly" && val==null) delete item.previewOnly;
    else if(key==="previewOnly" && typeof val==="boolean") { if (val) item.previewOnly = true; else delete item.previewOnly; }
    else if(key==="unavailable" && val==null) delete item.unavailable;
    else if(key==="unavailable" && isObject(val) && typeof val.code==="string") {
      item.unavailable = {
        code: val.code.slice(0, 64),
        detail: typeof val.detail === "string" ? val.detail.slice(0, 240) : "",
        ...(typeof val.assetId === "string" ? { assetId: val.assetId.slice(0, 160) } : {}),
        ...(typeof val.subscriptionLapsed === "boolean" ? { subscriptionLapsed: val.subscriptionLapsed } : {}),
        ...(typeof val.subscriptionRequired === "boolean" ? { subscriptionRequired: val.subscriptionRequired } : {}),
      };
    } else if(strict) fail("INVALID",t("不支持的属性或值：{key}",{key}));
  }
  // A scene that names a point the design no longer has still opens; the inspector shows it.
  if(strict && raw.pointBindings!=null && item.vfx) {
    const points=Object.keys(item.vfx.design.points??{}), wrong=item.pointBindings?.find(b=>!points.includes(b.point));
    if(wrong) fail("INVALID",t("特效没有外部点 {point}，可用：{names}。",{point:wrong.point,names:points.join(", ")||"-"}));
  }
  return item;
}
function readPointBindings(raw:unknown):PointBinding[] {
  if(!Array.isArray(raw)) fail("INVALID",t("外部点的绑定需要是列表。"));
  const rows=raw.map((row):PointBinding=>{
    if(!isObject(row)||[row.point,row.actorId,row.boneName].some(v=>typeof v!=="string"||!v.trim())) fail("INVALID",t("外部点的绑定需要写明 point、actorId 和 boneName。"));
    const unknown=Object.keys(row).find(k=>!["point","actorId","boneName","offset"].includes(k));
    if(unknown) fail("INVALID",t("不支持的属性或值：{key}",{key:`pointBindings.${unknown}`}));
    const {point,actorId,boneName,offset}=row as {point:string;actorId:string;boneName:string;offset?:unknown};
    if(offset==null) return {point,actorId,boneName};
    if(!Array.isArray(offset)||offset.length!==3||offset.some(v=>typeof v!=="number"||!(Math.abs(v)<=100))) fail("INVALID",t("外部点的偏移需要三个 -100 到 100 之间的数，单位是米。"));
    return {point,actorId,boneName,offset:offset as [number,number,number]};
  });
  if(new Set(rows.map(r=>r.point)).size<rows.length) fail("INVALID",t("同一个外部点只能绑定一次。"));
  return rows;
}
function normalizeVfxCategory(raw: unknown): VfxCategory | null {
  return typeof raw === "string" && (VFX_CATEGORIES as readonly string[]).includes(raw)
    ? raw as VfxCategory : null;
}
function normalizeVfxTags(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const out: string[] = [];
  for (const item of raw) {
    if (typeof item !== "string") continue;
    const tag = item.trim().replace(/^#+/, "").slice(0, 12);
    if (tag && !out.includes(tag)) out.push(tag);
    if (out.length >= 6) break;
  }
  return out;
}
function effectAsset(raw:unknown,graph:unknown,id:string):Asset {
  if(!isObject(raw)) fail("INVALID",t("特效源资产必须是对象。"));
  const category=normalizeVfxCategory(raw.category);
  if(!category) fail("INVALID",t("缺少特效类别，或类别不是 {names} 之一。",{names:VFX_CATEGORIES.join(" / ")}));
  if(typeof raw.color!=="string"||!COLOR.test(raw.color)) fail("INVALID",t("特效颜色需要六位 RGB（#RRGGBB）"));
  if(!isGraph(graph)) fail("INVALID",t("特效方案不完整，或不是当前版本的格式。"));
  const name=checkedName(raw.name);
  const tags=normalizeVfxTags(raw.tags);
  return {id,name,color:raw.color,category,tags,description:typeof raw.description==="string"?raw.description.slice(0,500):"",vfx:graph};
}
export function readCustomAssets(value:unknown,skipped?:SkippedRow[]):Asset[] {
  if(value===undefined)return [];
  if(!Array.isArray(value))fail("INVALID",t("自定义源定义不是列表。"));
  return readRows(value,"customAssets",()=>t("自定义源标识重复或无效。"),raw=>{
    if(!isObject(raw)||typeof raw.id!=="string"||!/^fx-[a-zA-Z0-9-]{1,80}$/.test(raw.id))fail("INVALID",t("自定义源标识重复或无效。"));
    return effectAsset(raw,raw.vfx,raw.id);
  },skipped);
}
/** The rows of one list of a scene. Without `skipped` a bad row fails the read; with it the row is left out and named there. */
function readRows<T extends {id:string}>(rows:unknown[],list:SkippedRow["list"],duplicate:()=>string,read:(row:unknown)=>T,skipped?:SkippedRow[]):T[] {
  const ids=new Set<string>(), out:T[]=[];
  rows.forEach((row,index)=>{
    try {
      const entry=read(row);
      if(ids.has(entry.id)) fail("INVALID",duplicate());
      ids.add(entry.id);out.push(entry);
    } catch(error) {
      if(!skipped||!(error instanceof CommandError)) throw error;
      skipped.push({list,name:(isObject(row)&&(nameOf(row.name)||nameOf(row.id)))||`${list}[${index}]`,reason:error.message});
    }
  });
  return out;
}
export function readItems(raw: unknown,customAssets:Asset[]=[],skipped?:SkippedRow[]):SceneItem[] {
  if(!Array.isArray(raw)) fail("INVALID",t("缺少实例列表。"));
  return readRows(raw,"items",()=>t("未知资产或重复实例 ID。"),row=>{
    if(!isObject(row)||typeof row.assetId!=="string"||!nameOf(row.id)) fail("INVALID",t("无效实例。"));
    if(row.vfx!=null&&!isGraph(row.vfx)) fail("INVALID",t("特效方案不完整，或不是当前版本的格式。"));
    const asset=customAssets.find(a=>a.id===row.assetId)??standaloneAsset(row);
    return applyPatch(makeItem(asset,nameOf(row.id)),row,false);
  },skipped);
}
const ACTOR_ROLES: readonly ActorRole[] = ["character", "prop", "environment"];
const AUDIO_CATS: readonly AudioCategory[] = ["sfx", "ambient", "voice"];

function clampNum(val: unknown, lo: number, hi: number, fallback: number): number {
  return typeof val === "number" && Number.isFinite(val) ? Math.min(hi, Math.max(lo, val)) : fallback;
}

export function normalizeActor(raw: unknown, idOverride?: string): SceneActor {
  if (!isObject(raw) || typeof raw.assetId !== "string" || !raw.assetId.trim()) {
    fail("INVALID", t("3D 模型角色缺少有效的 assetId。"));
  }
  const id = idOverride || nameOf(raw.id) || `actor-${generateId().slice(0, 10)}`;
  if (!ACTOR_ROLES.includes(raw.role as ActorRole)) {
    fail("INVALID", t("3D 模型角色 role 必须为 character、prop 或 environment。"));
  }
  const role = raw.role as ActorRole;
  return withActorSound({
    id,
    assetId: raw.assetId.trim().slice(0, 160),
    name: nameOf(raw.name) || t("3D 模型"),
    role,
    x: clampNum(raw.x, -1000, 1000, 0),
    y: clampNum(raw.y, -1000, 1000, 0),
    z: clampNum(raw.z, -1000, 1000, 0),
    rotation: clampNum(raw.rotation, -3600, 3600, 0),
    scale: clampNum(raw.scale, 0.05, 25, 1),
    visible: typeof raw.visible === "boolean" ? raw.visible : true,
    clipIndex: Math.max(0, Math.round(clampNum(raw.clipIndex, 0, 64, 0))),
    startFrame: Math.round(clampNum(raw.startFrame, 0, LAST_FRAME, 0)),
    speed: clampNum(raw.speed, 0.1, 4, 1),
    loop: typeof raw.loop === "boolean" ? raw.loop : true,
  }, raw);
}

function applyActorPatch(base: SceneActor, raw: unknown): SceneActor {
  if (!isObject(raw)) fail("INVALID", t("模型属性必须是对象。"));
  const next = { ...base };
  if (raw.name !== undefined && nameOf(raw.name)) next.name = nameOf(raw.name);
  if (raw.role !== undefined) {
    if (!ACTOR_ROLES.includes(raw.role as ActorRole)) {
      fail("INVALID", t("3D 模型角色 role 必须为 character、prop 或 environment。"));
    }
    next.role = raw.role as ActorRole;
  }
  if (raw.x !== undefined) next.x = clampNum(raw.x, -1000, 1000, next.x);
  if (raw.y !== undefined) next.y = clampNum(raw.y, -1000, 1000, next.y);
  if (raw.z !== undefined) next.z = clampNum(raw.z, -1000, 1000, next.z);
  if (raw.rotation !== undefined) next.rotation = clampNum(raw.rotation, -3600, 3600, next.rotation);
  if (raw.scale !== undefined) next.scale = clampNum(raw.scale, 0.05, 25, next.scale);
  if (typeof raw.visible === "boolean") next.visible = raw.visible;
  if (raw.clipIndex !== undefined) next.clipIndex = Math.max(0, Math.round(clampNum(raw.clipIndex, 0, 64, next.clipIndex)));
  if (raw.startFrame !== undefined) next.startFrame = Math.round(clampNum(raw.startFrame, 0, LAST_FRAME, next.startFrame));
  if (raw.speed !== undefined) next.speed = clampNum(raw.speed, 0.1, 4, next.speed);
  if (typeof raw.loop === "boolean") next.loop = raw.loop;
  return withActorSound(next, raw);
}

export function readActors(raw: unknown, skipped?: SkippedRow[]): SceneActor[] {
  if (raw === undefined) return [];
  if (!Array.isArray(raw)) fail("INVALID", t("角色列表格式无效。"));
  return readRows(raw, "actors", () => t("角色 ID 重复。"), (row) => normalizeActor(row), skipped);
}

export function normalizeAudioClip(raw: unknown, idOverride?: string): SceneAudioClip {
  if (!isObject(raw) || typeof raw.audioId !== "string" || typeof raw.url !== "string") {
    fail("INVALID", t("音效轨道缺少有效的 audioId 或 url。"));
  }
  const id = idOverride || nameOf(raw.id) || `sfx-${generateId().slice(0, 10)}`;
  if (!AUDIO_CATS.includes(raw.category as AudioCategory)) {
    fail("INVALID", t("音效分类 category 必须为 sfx、ambient 或 voice。"));
  }
  const category = raw.category as AudioCategory;
  const waveform = Array.isArray(raw.waveform)
    ? raw.waveform.slice(0, 96).map((v) => clampNum(v, 0.05, 1, 0.3))
    : Array.from({ length: 32 }, () => 0.35);
  return {
    id,
    audioId: raw.audioId.trim().slice(0, 128),
    name: nameOf(raw.name) || t("技能音效"),
    url: raw.url.trim().slice(0, 1024),
    startFrame: Math.round(clampNum(raw.startFrame, 0, LAST_FRAME, 0)),
    durationSec: clampNum(raw.durationSec, 0.1, 30, 2.0),
    volume: clampNum(raw.volume, 0, 1.5, 0.85),
    muted: typeof raw.muted === "boolean" ? raw.muted : false,
    category,
    ...(typeof raw.prompt === "string" && raw.prompt ? { prompt: raw.prompt.slice(0, 240) } : {}),
    waveform,
  };
}

function applyAudioPatch(base: SceneAudioClip, raw: unknown): SceneAudioClip {
  if (!isObject(raw)) fail("INVALID", t("音效属性必须是对象。"));
  const next = { ...base };
  if (raw.name !== undefined && nameOf(raw.name)) next.name = nameOf(raw.name);
  if (raw.startFrame !== undefined) next.startFrame = Math.round(clampNum(raw.startFrame, 0, LAST_FRAME, next.startFrame));
  if (raw.durationSec !== undefined) next.durationSec = clampNum(raw.durationSec, 0.1, 30, next.durationSec);
  if (raw.volume !== undefined) next.volume = clampNum(raw.volume, 0, 1.5, next.volume);
  if (typeof raw.muted === "boolean") next.muted = raw.muted;
  if (raw.category !== undefined) {
    if (!AUDIO_CATS.includes(raw.category as AudioCategory)) {
      fail("INVALID", t("音效分类 category 必须为 sfx、ambient 或 voice。"));
    }
    next.category = raw.category as AudioCategory;
  }
  return next;
}

export function readAudioClips(raw: unknown, skipped?: SkippedRow[]): SceneAudioClip[] {
  if (raw === undefined) return [];
  if (!Array.isArray(raw)) fail("INVALID", t("音效列表格式无效。"));
  return readRows(raw, "audioClips", () => t("音效 ID 重复。"), (row) => normalizeAudioClip(row), skipped);
}

export function normalizeAudioCue(raw: unknown, idOverride?: string): SceneAudioCue {
  if (!isObject(raw)) fail("INVALID", t("音效空位必须是对象。"));
  const id = idOverride || nameOf(raw.id) || `cue-${generateId().slice(0, 10)}`;
  const soundClass = typeof raw.soundClass === "string" ? raw.soundClass.trim().slice(0, 64) : "";
  const material = typeof raw.material === "string" && raw.material.trim() ? raw.material.trim().slice(0, 64) : undefined;
  const weight = typeof raw.weight === "string" && raw.weight.trim() ? raw.weight.trim().slice(0, 32) : undefined;
  const linkedTargetName = typeof raw.linkedTargetName === "string" && raw.linkedTargetName.trim()
    ? raw.linkedTargetName.trim().slice(0, 80) : undefined;
  return {
    id,
    startFrame: Math.round(clampNum(raw.startFrame, 0, LAST_FRAME, 0)),
    soundClass,
    ...(material ? { material } : {}),
    ...(weight ? { weight } : {}),
    name: nameOf(raw.name) || soundClass || t("音效空位"),
    reason: typeof raw.reason === "string" ? raw.reason.slice(0, 240) : "",
    unfilledReason: typeof raw.unfilledReason === "string" && raw.unfilledReason.trim()
      ? raw.unfilledReason.trim().slice(0, 64) : "no_source",
    ...(linkedTargetName ? { linkedTargetName } : {}),
  };
}

export function readAudioCues(raw: unknown, skipped?: SkippedRow[]): SceneAudioCue[] {
  if (raw === undefined) return [];
  if (!Array.isArray(raw)) fail("INVALID", t("音效空位列表格式无效。"));
  return readRows(raw, "audioCues", () => t("音效空位 ID 重复。"), (row) => normalizeAudioCue(row), skipped)
    .sort((a, b) => a.startFrame - b.startFrame);
}

function mergeAudioCueList(prev: SceneAudioCue[], next: SceneAudioCue[]): SceneAudioCue[] {
  const key = (c: SceneAudioCue) => `${c.startFrame}|${c.soundClass}|${c.material ?? ""}`;
  const seen = new Set(next.map(key));
  return [...prev.filter((c) => !seen.has(key(c))), ...next].sort((a, b) => a.startFrame - b.startFrame);
}

function cueMatchesFilled(
  cue: SceneAudioCue,
  filled: { startFrame: number; soundClass?: string; material?: string },
): boolean {
  if (cue.startFrame !== Math.round(clampNum(filled.startFrame, 0, LAST_FRAME, 0))) return false;
  if (!cue.soundClass || !filled.soundClass) return true;
  if (cue.soundClass !== filled.soundClass) return false;
  if (cue.material && filled.material && cue.material !== filled.material) return false;
  return true;
}

function decodeScene(raw:unknown,skipped?:SkippedRow[]):Draft {
  if(!isObject(raw)) fail("INVALID",t("无效场景。"));
  const customAssets=readCustomAssets(raw.customAssets,skipped),items=readItems(raw.items ?? [],customAssets,skipped);
  const actors=readActors(raw.actors,skipped), audioClips=readAudioClips(raw.audioClips,skipped), audioCues=readAudioCues(raw.audioCues,skipped);
  const name=nameOf(raw.name), defaultName=readDefaultName(raw.defaultName)??(name?undefined:"untitled");
  return {
    name:name||defaultSceneTitle("untitled"),
    ...(defaultName?{defaultName}:{}),
    items,
    actors,
    audioClips,
    audioCues,
    customAssets,
    selectedId:items.find(i=>i.id===raw.selectedId)?.id??null,
  };
}
function findItem(scene:Draft,id:unknown):SceneItem {
  const item=scene.items.find(entry=>entry.id===id);
  if(!item) fail("NOT_FOUND",t("找不到实例。"));
  return item;
}
function replaceItem(scene:Draft,item:SceneItem):Draft {
  return {...scene,items:scene.items.map(entry=>entry.id===item.id?item:entry)};
}
function uniqueName(name:string,scene:Draft):string {
  const names=new Set(scene.items.map(i=>i.name)); let index=2;
  if(!names.has(name)) return name;
  while(names.has(name+" "+index)) index++;
  return name+" "+index;
}
function diffItem(old:SceneItem,item:SceneItem):ItemPatch {
  const patch:Record<string,unknown>={};
  for (const key of patchKeys) if (!jsonEqual(old[key],item[key])) patch[key]=item[key]??null;
  return patch;
}
function diff(before:Draft,after:Draft):Delta {
  const old=new Map(before.items.map(i=>[i.id,i])), next=new Map(after.items.map(i=>[i.id,i]));
  const delta:Delta={selectedId:after.selectedId,added:[],removed:[],updated:[]};
  const added=(after.customAssets??[]).filter(a=>!before.customAssets?.some(b=>a.id===b.id));
  const removed=(before.customAssets??[]).filter(a=>!after.customAssets?.some(b=>a.id===b.id));
  if(added.length)delta.assetsAdded=added;
  if(removed.length)delta.assetsRemoved=removed.map(a=>a.id);
  if(before.name!==after.name||before.defaultName!==after.defaultName) {delta.name=after.name;delta.defaultName=after.defaultName??null;}
  for(const item of before.items) if(!next.has(item.id)) delta.removed.push(item.id);
  for(const item of after.items) {
    const previous=old.get(item.id);
    if(!previous) delta.added.push(item);
    else if(previous.assetId!==item.assetId) {delta.removed.push(item.id);delta.added.push(item);}
    else if(previous!==item) {
      const patch=diffItem(previous,item);
      if(Object.keys(patch).length) delta.updated.push({id:item.id,patch});
    }
  }
  const order=after.items.map(i=>i.id);
  const implicit=before.items.filter(i=>next.has(i.id)).map(i=>i.id).concat(delta.added.map(i=>i.id));
  if(!jsonEqual(order,implicit)) delta.order=order;
  if(!jsonEqual(before.actors??[],after.actors??[])) delta.actors=structuredClone(after.actors??[]);
  if(!jsonEqual(before.audioClips??[],after.audioClips??[])) delta.audioClips=structuredClone(after.audioClips??[]);
  if(!jsonEqual(before.audioCues??[],after.audioCues??[])) delta.audioCues=structuredClone(after.audioCues??[]);
  return delta;
}
function applyDelta(scene:Draft,d:Delta,strict=false):Draft {
  const updates=new Map(d.updated.map(u=>[u.id,u.patch])), removed=new Set(d.removed);
  const customAssets=(scene.customAssets??[]).filter(a=>!d.assetsRemoved?.includes(a.id)).concat(readCustomAssets(d.assetsAdded));
  if(new Set(customAssets.map(a=>a.id)).size!==customAssets.length)fail("CONFLICT",t("自定义特效源标识已存在。"));
  const items=scene.items.filter(i=>!removed.has(i.id)).map(i=>updates.has(i.id)?applyPatch(i,updates.get(i.id),strict):i).concat(readItems(d.added,customAssets));
  if(new Set(items.map(i=>i.id)).size!==items.length) fail("CONFLICT",t("实例 ID 已被占用。"));
  if(d.order) {
    const indices=new Map(d.order.map((id,i)=>[id,i]));
    items.sort((a,b)=>(indices.get(a.id)??Infinity)-(indices.get(b.id)??Infinity));
  }
  const actors = d.actors !== undefined ? readActors(d.actors) : (scene.actors ?? []);
  const audioClips = d.audioClips !== undefined ? readAudioClips(d.audioClips) : (scene.audioClips ?? []);
  const audioCues = d.audioCues !== undefined ? readAudioCues(d.audioCues) : (scene.audioCues ?? []);
  const name=d.name??scene.name;
  const defaultName=d.name===undefined?scene.defaultName:readDefaultName(d.defaultName);
  return {name,...(defaultName?{defaultName}:{}),selectedId:items.some(i=>i.id===d.selectedId)?d.selectedId:null,items,actors,audioClips,audioCues,customAssets};
}
function info(r:Revision):RevisionInfo {
  return {id:r.id,parentId:r.parentId,timestamp:r.timestamp,label:r.label,type:r.type,...(r.replayedFrom?{replayedFrom:r.replayedFrom}:{})};
}
function initialState(draft:Draft):BusState {
  const root:Revision=freeze({id:generateId(),parentId:null,type:"root",label:t("初始场景"),timestamp:Date.now(),snapshot:draft});
  return {head:root.id,nodes:new Map([[root.id,root]]),selectedId:draft.selectedId,redoPath:{},receipts:[]};
}
function stripPaidItem(item:SceneItem):SceneItem {
  if (!item.originPreset && !item.previewOnly) return item;
  const { vfx: _vfx, ...rest } = item;
  return {
    ...rest,
    unavailable: item.unavailable ?? {
      code: "ONLINE_REQUIRED",
      detail: t("付费内容需要联网使用"),
      assetId: item.originPreset,
    },
  };
}
function stripPaidDraft(draft:Draft):Draft {
  const hasPaid = draft.items.some((i) => Boolean(i.originPreset));
  return hasPaid ? { ...draft, items: draft.items.map(stripPaidItem) } : draft;
}
function stripPaidDelta(delta:Delta | undefined):Delta | undefined {
  if (!delta) return delta;
  const hasAddedPaid = delta.added.some((i) => Boolean(i.originPreset));
  const hasUpdatedVfx = delta.updated.some((u) => Object.prototype.hasOwnProperty.call(u.patch, "vfx"));
  if (!hasAddedPaid && !hasUpdatedVfx) return delta;
  return {
    ...delta,
    added: delta.added.map(stripPaidItem),
    updated: delta.updated.map((u) => {
      if (!Object.prototype.hasOwnProperty.call(u.patch, "vfx")) return u;
      if (!u.patch.originPreset) return u;
      const { vfx: _vfx, ...rest } = u.patch;
      return { ...u, patch: rest };
    }),
  };
}
function encode(state:BusState) {
  const draft=stripPaidDraft(state.nodes.get(state.head)!.snapshot);
  return {version:1,...draft,selectedId:state.selectedId,history:{
    version:1,head:state.head,redoPath:state.redoPath,receipts:state.receipts,
    revisions:Array.from(state.nodes.values(),r=>{
      const meta={...info(r),command:r.command};
      if (!r.parentId) return {...meta,initial:stripPaidDraft(r.snapshot)};
      return {...meta,delta:stripPaidDelta(r.delta)};
    }),
  }};
}
function restore(raw:string):BusState {
  const obj:unknown=parseDraft(raw);
  if(!isObject(obj)||obj.version!==1) fail("INVALID",t("无效草稿。"));
  const draft=decodeScene(obj);
  if(obj.history===undefined) return initialState(draft);
  const h=obj.history;
  if(!isObject(h)||h.version!==1||!Array.isArray(h.revisions)) fail("INVALID",t("无效修订历史。"));
  const nodes=new Map<string,Revision>();
  for(const row of h.revisions) {
    if(!isObject(row)||typeof row.id!=="string"||nodes.has(row.id)||typeof row.label!=="string"||typeof row.timestamp!=="number"||typeof row.type!=="string") fail("INVALID",t("无效修订记录。"));
    const parent=typeof row.parentId==="string"?nodes.get(row.parentId):undefined;
    if(row.parentId!==null&&!parent) fail("INVALID",t("修订的父节点缺失。"));
    if(row.parentId===null&&nodes.size) fail("INVALID",t("修订历史有多个根。"));
    const delta=row.delta as Delta|undefined;
    const snapshot=parent?applyDelta(parent.snapshot,delta!):decodeScene(row.initial);
    const record:Revision={id:row.id,parentId:parent?.id??null,type:row.type,label:row.label,timestamp:row.timestamp,snapshot,delta};
    if(typeof row.replayedFrom==="string") record.replayedFrom=row.replayedFrom;
    if(isObject(row.command)) record.command=row.command as EditCommand;
    nodes.set(row.id,freeze(record));
  }
  if(typeof h.head!=="string"||!nodes.has(h.head)) fail("INVALID",t("当前修订缺失。"));
  return {nodes,head:h.head,selectedId:draft.selectedId,redoPath:isObject(h.redoPath)?h.redoPath as Record<string,string>:{},
    receipts:Array.isArray(h.receipts)?h.receipts.filter(r=>isObject(r)&&typeof r.requestId==="string"&&typeof r.fingerprint==="string"&&isObject(r.result)).slice(-128):[]};
}

/** The design after one edit, and the value that stood there before. Whether the value fits is the daemon's to check. */
export function editDesign(item:SceneItem,command:EditCommand):{graph:VfxGraph;before:unknown} {
  const graph=item.vfx;
  if(!graph) fail("NOT_FOUND",t("这个实例还没有特效方案。"));
  if(command.type==="vfx.texture") {
    const {name,texture}=command,textures={...graph.textures},before=textures[name];
    if(typeof name!=="string"||!name) fail("INVALID",t("缺少贴图名称。"));
    if(texture===null) {
      if(!before) fail("NOT_FOUND",t("方案里没有贴图 {name}。",{name}));
      const users=textureUsers(graph,name);
      if(users.length) fail("INVALID",t("贴图 {name} 还被图层使用：{layers}",{name,layers:users.map(l=>l.name).join(" / ")}));
      delete textures[name];
    } else {
      if(!isObject(texture)||typeof texture.url!=="string") fail("INVALID",t("贴图需要内嵌的 PNG 图片。"));
      const {url,prompt,textureId}=texture;
      textures[name]={url,...(prompt===undefined?{}:{prompt}),...(textureId===undefined?{}:{textureId})};
    }
    const {textures:_old,...rest}=graph;
    return {graph:Object.keys(textures).length?{...rest,textures}:rest,before};
  }
  const layer=graph.layers.find(entry=>entry.id===command.layerId);
  if(!layer) fail("NOT_FOUND",t("特效图层不存在。"));
  const {field,value}=command;
  if(layer.locked&&field!=="locked") fail("INVALID",t("请先解锁该图层。"));
  if(typeof field!=="string"||!field||field==="id"||field==="kind") fail("INVALID",t("不能修改图层的 {field}。",{field:String(field)}));
  const before=fieldAt(layer,field);
  let next:VfxLayer;
  try { next=withField(layer,field,value); } catch { return fail("NOT_FOUND",t("图层没有字段 {field}。",{field})); }
  return {graph:{...graph,layers:graph.layers.map(entry=>entry===layer?next:entry)},before};
}
function append(state:BusState,scene:Draft,type:string,label:string,extras:{command?:EditCommand;replayedFrom?:string}={}):BusState {
  const parent=state.nodes.get(state.head)!;
  const id=generateId(), nodes=new Map(state.nodes);
  nodes.set(id,freeze({...extras,id,parentId:parent.id,type,label,timestamp:Date.now(),snapshot:scene,delta:diff(parent.snapshot,scene)}));
  return {...state,nodes,head:id,selectedId:scene.selectedId,redoPath:{...state.redoPath,[parent.id]:id}};
}
function replay(state:BusState,ids:string[]) {
  if(!Array.isArray(ids)||!ids.length||ids.length>256||new Set(ids).size!==ids.length) fail("INVALID",t("选择 1 至 256 个不同的修订重放。"));
  let staged=state;
  for(const id of ids) {
    const src=state.nodes.get(id);
    if(!src?.parentId||!src.delta) fail("UNSUPPORTED_REPLAY",t("根或未知修订不可重放。"));
    if(!["item.add","item.update","item.remove","item.duplicate","vfx.create","vfx.layer.set","vfx.texture"].includes(src.type))
      fail("UNSUPPORTED_REPLAY",t("此修订包含整场景或分支操作，不支持重放。"));
    const current=staged.nodes.get(staged.head)!.snapshot;
    const original=state.nodes.get(src.parentId)!.snapshot;
    const conflict=(field:string)=>fail("CONFLICT",t("重放冲突：{label} / {field}",{label:src.label,field}));
    let scene:Draft;
    if(src.command) {
      const command=src.command;
      const target=current.items.find(i=>i.id===command.id);
      if(!target) conflict(command.id);
      const expected=editDesign(findItem(original,command.id),command).before;
      let result;
      try { result=editDesign(target!,command); } catch { return conflict(command.id); }
      if(!jsonEqual(expected,result.before)) conflict(command.type==="vfx.texture"?command.name:command.layerId);
      scene=replaceItem(current,{...target!,vfx:result.graph});
    } else {
      const d=src.delta;
      for(const item of d.added) if(current.items.some(i=>i.id===item.id)) conflict(item.id);
      for(const removed of d.removed) if(!jsonEqual(current.items.find(i=>i.id===removed),findItem(original,removed))) conflict(removed);
      for(const {id,patch} of d.updated) {
        const old=findItem(original,id), actual=current.items.find(i=>i.id===id);
        if(!actual||actual.assetId!==old.assetId) conflict(id);
        for(const k of Object.keys(patch) as (keyof SceneItem)[]) if(!jsonEqual(old[k],actual![k])) conflict(id+"."+k);
      }
      scene=applyDelta(current,d);
    }
    staged=append(staged,scene,src.type,t("重放 · {label}",{label:src.label}),{replayedFrom:src.id,command:src.command});
  }
  return staged;
}
interface ViewState {
  /** Show sceneTitle({name: sceneName, defaultName: sceneDefaultName}), not sceneName. */
  sceneName:string; sceneDefaultName:DefaultSceneName|null; selectedId:string|null; items:SceneItem[]; actors:SceneActor[]; audioClips:SceneAudioClip[]; audioCues:SceneAudioCue[]; customAssets:Asset[];currentRevision:string; revisions:RevisionInfo[];
  storageError:string|null; canUndo:boolean; canRedo:boolean; editingId:string|null;
  /** The rows the last opened scene or draft lost because they could not be read. A new array for every opening. */
  skippedRows:readonly SkippedRow[];
}
type DraftStorage=Pick<Storage,"getItem"|"setItem">;
const canonical=(_:string,value:unknown):unknown=>isObject(value)
  ?Object.fromEntries(Object.keys(value).sort().map(k=>[k,value[k]])):value;

export class WorkspaceBus {
  private state:BusState;
  private preview:Preview|null=null;
  private listeners=new Set<()=>void>();
  private view!:ViewState;
  private error:string|null=null;
  private skipped:readonly SkippedRow[]=[];
  private persisted:string|null=null;
  private readonly draftKey:string;
  constructor(
    private storage?:DraftStorage|null,
    options?:{draftKey?:string;initialDraft?:Draft},
  ) {
    this.draftKey = options?.draftKey || DRAFT_KEY;
    const defaultDraft:Draft = options?.initialDraft
      ? structuredClone(options.initialDraft)
      : (() => {
          return {name:defaultSceneTitle("starter"),defaultName:"starter",items:[],actors:[],audioClips:[],audioCues:[],selectedId:null,customAssets:[]};
        })();
    this.state=initialState(defaultDraft);
    if(storage) try {
      this.persisted=storage.getItem(this.draftKey);
      if(this.persisted) this.state=restore(this.persisted);
    } catch {
      try {
        const skipped:SkippedRow[]=[];
        if(this.persisted) this.state=initialState(decodeScene(parseDraft(this.persisted),skipped));
        this.skipped=skipped;
        this.error=t("修订历史无法读取，已恢复可用的场景快照。");
      } catch {
        // Keep the unread original. Stale-workspace protection prevents a
        // new command from silently overwriting it.
        this.persisted=null;
        this.error=t("本机草稿无法读取，已打开初始场景。");
      }
    }
    this.publish();
  }
  readonly subscribe=(listener:()=>void)=>{this.listeners.add(listener);return ()=>{this.listeners.delete(listener);};};
  readonly getSnapshot=()=>this.view;
  private scene():Draft {return {...this.state.nodes.get(this.state.head)!.snapshot,selectedId:this.state.selectedId};}
  private children(){return [...this.state.nodes.values()].filter(r=>r.parentId===this.state.head);}
  private publish(){
    let scene=this.scene();
    if(this.preview) {
      if(this.preview.kind === "item") scene=replaceItem(scene,this.preview.item);
      else scene={...scene,actors:(scene.actors??[]).map(a=>a.id===this.preview!.id?(this.preview as {kind:"actor";actor:SceneActor}).actor:a)};
    }
    const node=this.state.nodes.get(this.state.head)!;
    this.view={sceneName:scene.name,sceneDefaultName:scene.defaultName??null,items:scene.items,actors:scene.actors??[],audioClips:scene.audioClips??[],audioCues:scene.audioCues??[],customAssets:scene.customAssets??[],selectedId:scene.selectedId,currentRevision:node.id,
      revisions:[...this.state.nodes.values()].map(info),storageError:this.error,canUndo:node.parentId!==null,
      canRedo:this.children().length>0,editingId:this.preview?.id??null,skippedRows:this.skipped};
    this.listeners.forEach(fn=>fn());
  }
  readonly readWorkspace=()=>structuredClone({...this.scene(),sceneName:this.scene().name,
    currentRevision:this.state.head,revisions:this.view.revisions,editingId:this.preview?.id??null});
  /** Consume another tab's complete committed envelope outside an active edit. */
  syncStorage(){
    if(!this.storage || this.preview) return;
    try {
      const raw=this.storage.getItem(this.draftKey);
      if(raw&&raw!==this.persisted){this.state=restore(raw);this.persisted=raw;this.error=null;this.publish();}
    } catch {this.error=t("另一工作区的草稿无法读取。");this.publish();}
  }
  private write(next:BusState,required:boolean) {
    if(this.storage) {
      let current:string|null;
      try {
        current=this.storage.getItem(this.draftKey);
      } catch {
        this.error=t("草稿未写入本机存储，当前编辑仅保存在本次会话。");
        if(required){this.publish();fail("PERSIST_FAILED",t("命令未提交。无法写入持久化修订与回执。"));}
        this.state=next;this.publish();
        return;
      }
      if(current!==this.persisted) fail("STALE_WORKSPACE",t("本机草稿已被另一窗口更新，请重新读取后重试。"));
      try {
        const raw=serializeDraft(encode(next));this.storage.setItem(this.draftKey,raw);this.persisted=raw;this.error=null;
      } catch {
        this.error=t("草稿未写入本机存储，当前编辑仅保存在本次会话。");
        if(required){this.publish();fail("PERSIST_FAILED",t("命令未提交。无法写入持久化修订与回执。"));}
      }
    } else if(required) fail("PERSIST_FAILED",t("此工作区没有可用的持久化存储。"));
    this.state=next;this.publish();
  }
  readonly beginEdit=(id:string)=>{
    if(this.preview?.id===id) return;
    if(this.preview) this.commitEdit();
    const item=this.scene().items.find(i=>i.id===id);
    if(item) {
      this.preview={kind:"item",id,revision:this.state.head,item};this.publish();return;
    }
    const actor=(this.scene().actors??[]).find(a=>a.id===id);
    if(actor) {
      this.preview={kind:"actor",id,revision:this.state.head,actor};this.publish();
    }
  };
  readonly updatePreview=(id:string,patch:ItemPatch | ActorPatch)=>{
    if(this.preview?.id!==id) this.beginEdit(id);
    if(!this.preview||this.preview.id!==id)return;
    if(this.preview.kind === "item") {
      const item=applyPatch(this.preview.item,patch,false);
      if(jsonEqual(item,this.preview.item))return;
      this.preview={...this.preview,item};this.publish();
    } else {
      const actor=applyActorPatch(this.preview.actor,patch);
      if(jsonEqual(actor,this.preview.actor))return;
      this.preview={...this.preview,actor};this.publish();
    }
  };
  readonly cancelEdit=()=>{if(this.preview){this.preview=null;this.publish();}};
  readonly commitEdit=():CommandResult=>{
    const p=this.preview;
    if(!p)return {ok:true,revision:this.state.head};
    this.preview=null;
    if(p.kind === "item") {
      const item=this.scene().items.find(i=>i.id===p.id);
      if(!item||p.revision!==this.state.head){this.publish();return {ok:false,revision:this.state.head,code:"CONFLICT",error:t("编辑的基础修订已改变。")};}
      const patch=diffItem(item,p.item);
      if(!Object.keys(patch).length){this.publish();return {ok:true,revision:this.state.head};}
      const result=this.dispatchCommand({type:"item.update",id:p.id,patch,expectedRevision:p.revision});
      if(!result.ok)this.publish();
      return result;
    } else {
      const actor=(this.scene().actors??[]).find(a=>a.id===p.id);
      if(!actor||p.revision!==this.state.head){this.publish();return {ok:false,revision:this.state.head,code:"CONFLICT",error:t("编辑的基础修订已改变。")};}
      if(jsonEqual(actor,p.actor)){this.publish();return {ok:true,revision:this.state.head};}
      const result=this.dispatchCommand({type:"actor.update",id:p.id,patch:p.actor,expectedRevision:p.revision});
      if(!result.ok)this.publish();
      return result;
    }
  };
  private run(command:WorkspaceCommand):{state:BusState;data?:unknown;skipped?:SkippedRow[]} {
    let state=this.state;
    const scene=this.scene();
    const commit=(draft:Draft,label:string,extra?:EditCommand)=>append(state,draft,command.type,label,{command:extra});
    switch(command.type) {
      case "workspace.read": return {state,data:this.readWorkspace()};
      case "asset.list":return {state,data:structuredClone([...scene.customAssets??[]])};
      case "asset.read": {
        const asset=scene.customAssets?.find(a=>a.id===command.assetId);
        if(!asset)fail("NOT_FOUND",t("找不到源资产。"));
        return {state,data:structuredClone(asset)};
      }
      case "vfx.create": {
        const asset=effectAsset(command,command.graph,"fx-"+generateId());
        return {state:commit({...scene,customAssets:[...scene.customAssets??[],asset]},t("创建特效 {name}",{name:asset.name})),data:{assetId:asset.id}};
      }
      case "item.read": {
        const item=findItem(scene,command.id);
        return {state,data:structuredClone(item)};
      }
      case "history.list":return {state,data:{currentRevision:state.head,revisions:this.view.revisions.map(r=>({...r}))}};
      case "item.select": {
        if(command.id!==null)findItem(scene,command.id);
        return {state:command.id===scene.selectedId?state:{...state,selectedId:command.id}};
      }
      case "item.add": {
        // A cloud preset arrives with its design and its fields (src/vfxPresets.ts); anything else is a custom effect.
        const asset=scene.customAssets?.find(a=>a.id===command.assetId)
          ??(command.preset&&command.vfx?effectAsset(command.preset,command.vfx,command.assetId):undefined);
        if(!asset)fail("NOT_FOUND",t("找不到源资产。"));
        const id=generateId();
        const item=applyPatch(makeItem(asset,id),{
          x:command.x??0,
          y:command.y??0,
          z:command.z??0,
          anchor:command.anchor,
          name:uniqueName(asset.name,scene),
          ...(command.vfx?{vfx:command.vfx}:{}),
          ...(command.originPreset?{originPreset:command.originPreset}:{}),
          ...(command.previewOnly?{previewOnly:true}:{}),
        }, false);
        return {state:commit({...scene,selectedId:id,items:[...scene.items,item]},t("添加 {name}",{name:item.name})),data:{id}};
      }
      case "item.duplicate": {
        const source=findItem(scene,command.id),id=generateId();
        const original=scene.customAssets?.find(a=>a.id===source.assetId);
        const item=applyPatch({...source,id},{name:uniqueName(original?.name??source.name,scene),x:source.x+.7,z:source.z+.7},false);
        return {state:commit({...scene,selectedId:id,items:[...scene.items,item]},t("复制 {name}",{name:source.name})),data:{id}};
      }
      case "item.update": {
        const old=findItem(scene,command.id),item=applyPatch(old,command.patch);
        return {state:jsonEqual(old,item)?state:commit(replaceItem(scene,item),t("调整 {name}",{name:item.name}))};
      }
      case "item.remove": {
        const item=findItem(scene,command.id),idx=scene.items.indexOf(item),items=scene.items.filter(i=>i!==item);
        const selectedId=scene.selectedId===item.id?items[Math.min(idx,items.length-1)]?.id??null:scene.selectedId;
        return {state:commit({...scene,items,selectedId},t("移除 {name}",{name:item.name}))};
      }
      case "actor.add": {
        const actor = normalizeActor(command.actor);
        const actors = [...(scene.actors ?? []), actor];
        return {state:commit({...scene,actors},t("添加模型 {name}",{name:actor.name})),data:{id:actor.id,actor}};
      }
      case "actor.update": {
        const actors = scene.actors ?? [];
        const old = actors.find(a=>a.id===command.id);
        if(!old) fail("NOT_FOUND",t("找不到场景模型。"));
        const next = applyActorPatch(old, command.patch);
        if(jsonEqual(old,next)) return {state};
        return {state:commit({...scene,actors:actors.map(a=>a.id===next.id?next:a)},t("调整模型 {name}",{name:next.name})),data:{actor:next}};
      }
      case "actor.remove": {
        const actors = scene.actors ?? [];
        const target = actors.find(a=>a.id===command.id);
        if(!target) fail("NOT_FOUND",t("找不到场景模型。"));
        const nextActors = actors.filter(a=>a.id!==command.id);
        const nextItems = scene.items.map(it=>it.socketBinding?.actorId===command.id ? (({socketBinding:_sb,...rest})=>rest)(it) : it)
          .map(it=>{
            if(!it.pointBindings?.some(b=>b.actorId===command.id)) return it;
            const {pointBindings,...rest}=it, left=pointBindings.filter(b=>b.actorId!==command.id);
            return left.length?{...rest,pointBindings:left}:rest;
          });
        return {state:commit({...scene,actors:nextActors,items:nextItems},t("移除模型 {name}",{name:target.name}))};
      }
      case "audio.add": {
        const clip = normalizeAudioClip(command.audio);
        const audioClips = [...(scene.audioClips ?? []), clip];
        return {state:commit({...scene,audioClips},t("添加音效 {name}",{name:clip.name})),data:{id:clip.id,audio:clip}};
      }
      case "audio.update": {
        const clips = scene.audioClips ?? [];
        const old = clips.find(c=>c.id===command.id);
        if(!old) fail("NOT_FOUND",t("找不到音效轨道。"));
        const next = applyAudioPatch(old, command.patch);
        if(jsonEqual(old,next)) return {state};
        return {state:commit({...scene,audioClips:clips.map(c=>c.id===next.id?next:c)},t("调整音效 {name}",{name:next.name})),data:{audio:next}};
      }
      case "audio.remove": {
        const clips = scene.audioClips ?? [];
        const target = clips.find(c=>c.id===command.id);
        if(!target) fail("NOT_FOUND",t("找不到音效轨道。"));
        return {state:commit({...scene,audioClips:clips.filter(c=>c.id!==command.id)},t("移除音效 {name}",{name:target.name}))};
      }
      case "audioCue.merge": {
        const incoming = readAudioCues(command.cues);
        if (!incoming.length) return {state, data: {cues: scene.audioCues ?? []}};
        const audioCues = mergeAudioCueList(scene.audioCues ?? [], incoming);
        return {state:commit({...scene, audioCues}, t("标记 {n} 个音效空位", {n: incoming.length})), data: {cues: audioCues}};
      }
      case "audioCue.remove": {
        const cues = scene.audioCues ?? [];
        const target = cues.find(c=>c.id===command.id);
        if(!target) fail("NOT_FOUND",t("找不到音效空位。"));
        return {state:commit({...scene, audioCues: cues.filter(c=>c.id!==command.id)}, t("移除音效空位 {name}", {name: target.name}))};
      }
      case "audioCue.clear": {
        const cues = scene.audioCues ?? [];
        if(!cues.length) return {state};
        return {state:commit({...scene, audioCues: []}, t("清除全部音效空位"))};
      }
      case "audioCue.fill": {
        const cues = scene.audioCues ?? [];
        const target = cues.find(c=>c.id===command.id);
        if(!target) fail("NOT_FOUND",t("找不到音效空位。"));
        const clip = normalizeAudioClip({...command.audio, startFrame: target.startFrame});
        const audioClips = [...(scene.audioClips ?? []), clip];
        const audioCues = cues.filter(c=>c.id!==command.id);
        return {state:commit({...scene, audioClips, audioCues}, t("填充音效空位 {name}", {name: clip.name})), data: {id: clip.id, audio: clip, cueId: target.id}};
      }
      case "audioCue.applyPlan": {
        const addedClips = (command.clips ?? []).map(c => normalizeAudioClip(c));
        const open = readAudioCues(command.openCues ?? []);
        const filledKeys = command.filledKeys ?? [];
        const prevCues = scene.audioCues ?? [];
        const remaining = filledKeys.length
          ? prevCues.filter((cue) => !filledKeys.some((f) => cueMatchesFilled(cue, f)))
          : prevCues;
        const audioCues = open.length ? mergeAudioCueList(remaining, open) : remaining;
        const audioClips = [...(scene.audioClips ?? []), ...addedClips];
        if (!addedClips.length && jsonEqual(prevCues, audioCues)) return {state, data: {clips: [], cues: audioCues}};
        const label = addedClips.length
          ? t("自动拟音 · 添加 {n} 条音效", {n: addedClips.length})
          : t("标记 {n} 个音效空位", {n: open.length});
        return {state:commit({...scene, audioClips, audioCues}, label), data: {clips: addedClips, cues: audioCues}};
      }
      case "scene.new": return {state:commit({...withName(scene,defaultSceneTitle("untitled"),"untitled"),items:[],actors:[],audioClips:[],audioCues:[],selectedId:null},t("新建场景"))};
      case "scene.load":
      case "scene.restore": {
        const rawDraft = command.type === "scene.load" ? { ...command.scene, name: command.name || command.scene.name } : command.draft;
        const skipped:SkippedRow[]=[];
        const next=decodeScene(rawDraft,command.type==="scene.load"?skipped:undefined),merged=new Map((scene.customAssets??[]).map(a=>[a.id,a]));
        for(const asset of next.customAssets??[]) {
          const existing=merged.get(asset.id);
          if(existing&&!jsonEqual(asset,existing))fail("CONFLICT",t("组合引用的源资产与当前同名 ID 定义不同。"));
          merged.set(asset.id,asset);
        }
        return {state:commit({...next,customAssets:[...merged.values()]},t("载入场景 {name}",{name:next.name})),
          ...(command.type==="scene.load"?{data:{skippedRows:skipped},skipped}:{})};
      }
      case "scene.rename": {
        const name=checkedName(command.name);
        return {state:scene.name===name&&scene.defaultName===undefined?state:commit(withName(scene,name,undefined),t("场景命名"))};
      }
      case "history.branch":return {state:commit(scene,t("分支 · {name}",{name:checkedName(command.name)}))};
      case "history.undo":
      case "history.redo":
      case "history.checkout": {
        let target:string|null;
        const redoPath={...state.redoPath};
        if(command.type==="history.undo") {
          target=state.nodes.get(state.head)!.parentId;if(target)redoPath[target]=state.head;
        } else if(command.type==="history.redo") {
          const children=this.children(),choice=children.find(r=>r.id===redoPath[state.head]);
          if(!choice&&children.length>1)fail("AMBIGUOUS_BRANCH",t("存在多个后继修订，请选择分支。"));
          target=choice?.id??children[0]?.id??null;
        } else target="revisionId" in command?command.revisionId:null;
        const rev=target?state.nodes.get(target):null;
        if(!rev)fail("NOT_FOUND",t("指定修订不存在。"));
        if(rev.parentId)redoPath[rev.parentId]=rev.id;
        return {state:{...state,head:rev.id,redoPath,selectedId:rev.snapshot.selectedId}};
      }
      case "history.replay":return {state:replay(state,command.revisionIds)};
      case "vfx.layer.set":
      case "vfx.texture": {
        const item=findItem(scene,command.id),{graph}=editDesign(item,command);
        const label=command.type==="vfx.texture"
          ?(command.texture?t("替换贴图 {name}",{name:command.name}):t("移除贴图 {name}",{name:command.name}))
          :t("编辑特效 · {layer}",{layer:graph.layers.find(l=>l.id===command.layerId)!.name});
        return {state:jsonEqual(item.vfx,graph)?state:commit(replaceItem(scene,{...item,vfx:graph}),label,structuredClone(command))};
      }
      default:fail("UNSUPPORTED",t("未知工作区命令。"));
    }
  }
  readonly dispatchCommand=(input:unknown):CommandResult=>{
    try {
      if(!isObject(input)||typeof input.type!=="string") fail("INVALID",t("缺少命令类型。"));
      const command=input as WorkspaceCommand;
      const read=["workspace.read","item.read","asset.list","asset.read","history.list"].includes(command.type);
      const requestId=command.requestId;
      if(requestId!==undefined&&(typeof requestId!=="string"||requestId.length===0||requestId.length>160))fail("INVALID",t("无效请求 ID。"));
      const fingerprint=requestId&&!read?JSON.stringify(command,canonical):"";
      const prior=requestId&&!read?this.state.receipts.find(r=>r.requestId===requestId):null;
      if(prior) {
        if(prior.fingerprint!==fingerprint)fail("REQUEST_ID_CONFLICT",t("同一请求 ID 对应不同命令。"));
        return structuredClone(prior.result);
      }
      if(command.expectedRevision!==undefined && command.expectedRevision!==this.state.head)fail("CONFLICT",t("当前修订与预期修订不符。"));
      if(!read && this.preview)fail("EDIT_ACTIVE",t("实例正在交互编辑，请结束后重试。"));
      const outcome=this.run(command);
      let state=outcome.state;
      const result={ok:true,revision:state.head,...(outcome.data===undefined?{}:{data:outcome.data})};
      if(!read && requestId)state={...state,receipts:[...state.receipts,{requestId,fingerprint,result}].slice(-128)};
      if(outcome.skipped)this.skipped=outcome.skipped;
      if(state!==this.state)this.write(state,Boolean(requestId));
      return result;
    } catch(error) {
      return {ok:false,revision:this.state.head,error:error instanceof Error?error.message:t("命令执行失败。"),
        code:error instanceof CommandError?error.code:"INVALID"};
    }
  };
}
