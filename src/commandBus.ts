import { parseDraft, serializeDraft } from "./draftTextures";
import { VFX_CATEGORIES } from "./library";
import { blank, wrongField, wrongRow, type Named, type SceneParts, type SceneProblem } from "./scene/format";
import { fitted, sceneWithout, shotsOnlyOf, wrongShots } from "./scene/shots";
import { asRowSound, withoutStrays, wrongOrigins, wrongSounds } from "./scene/sounds";
import type {
  Asset,
  Scene,
  SceneActor,
  SceneAudioClip,
  SceneAudioCue,
  SceneItem,
  Shot,
  VfxCategory,
} from "./types";
import { t } from "./i18n";
import { fieldAt, isGraph, textureUsers, withField, type VfxGraph, type VfxLayer, type VfxTexture } from "./vfx";

export const DRAFT_KEY = "asset-studio.v1.draft";
/** The default names a scene can carry until it is renamed: shown in the interface language. */
export type DefaultSceneName = "untitled" | "starter" | "stage";
/** A scene while it is worked on, before it is saved. */
type SceneData = Required<Omit<Scene, "controls">> & Pick<Scene, "controls">;
export interface Draft extends SceneData {
  /** Set while the scene keeps a default name; `name` then only holds that name as first written. */
  defaultName?: DefaultSceneName;
  selectedId: string | null;
}
/** A value sets a field, null takes an optional one away, a field left out stays. */
type Patch<T> = { [K in keyof T]?: undefined extends T[K] ? T[K] | null : T[K] };
export type ItemPatch = Patch<Omit<SceneItem, "id" | "assetId">>;
export type ActorPatch = Patch<Omit<SceneActor, "id" | "assetId">>;
export type AudioPatch = Patch<Omit<SceneAudioClip, "id" | "audioId" | "url">>;
export type CuePatch = Partial<Omit<SceneAudioCue, "id">>;
/** What belongs to the scene as a whole. */
export type ScenePatch = Partial<Pick<Scene, "fps" | "frames" | "frame" | "ui" | "set" | "controls">>;
/** A row of a stored scene that cannot be read. It is left out so that the rest opens, and the user is told. */
export interface SkippedRow { list: string; name: string; reason: string }
export function skippedRowsText(rows: readonly SkippedRow[]): string {
  return t("场景里有 {n} 项无法读取，已跳过，其余内容已打开：{rows}", {
    n: rows.length, rows: rows.map((row) => t("{name}（{reason}）", { name: row.name, reason: row.reason.replace(/[。.]$/, "") })).join(" · "),
  });
}
type NewAudio = Partial<SceneAudioClip> & { audioId: string; url: string };
export type WorkspaceCommand = (
  | {type: "workspace.read" | "asset.list" | "history.list" | "history.undo" | "history.redo" | "scene.new"}
  | {type: "item.read" | "item.remove" | "item.duplicate"; id: string}
  | {type:"asset.read";assetId:string}
  | {type:"vfx.create"; name:string;color:string;category:Asset["category"];tags?:string[];description?:string;graph:VfxGraph}
  | {type: "item.select"; id: string | null}
  | {type: "item.update"; id: string; patch: ItemPatch}
  /** `id`: the id the item gets, when it is known elsewhere already. */
  | {type: "item.add" | "item.preview"; assetId: string; id?: string; x?: number; y?: number; z?: number; anchor?: "preview"; vfx?: VfxGraph; preset?: PresetFields; originPreset?: string; previewOnly?: boolean}
  | {type: "actor.add"; actor: Partial<SceneActor> & Pick<SceneActor, "assetId" | "name">}
  | {type: "actor.update"; id: string; patch: ActorPatch}
  | {type: "actor.remove"; id: string}
  | {type: "audio.add"; audio: NewAudio}
  | {type: "audio.update"; id: string; patch: AudioPatch}
  /** Clips fall silent or are heard again, all in one step. */
  | {type: "audio.mute"; ids: string[]; muted: boolean}
  | {type: "audio.remove"; id: string}
  /** Gives a clip to an actor or effect as one of its sounds, so that it moves along. */
  | {type: "audio.attach"; id: string; row: string}
  /** The clips the daemon has dealt from the sounds of the rows. Those a person placed stay as they are here. `follows`:
   * it only carries out the change before it, and is undone together with that. */
  | {type: "audio.deal"; clips: SceneAudioClip[]; follows?: boolean}
  | {type: "audioCue.merge"; cues: Partial<SceneAudioCue>[]}
  | {type: "audioCue.update"; id: string; patch: CuePatch}
  | {type: "audioCue.remove"; id: string}
  | {type: "audioCue.clear"}
  | {type: "audioCue.fill"; id: string; audio: NewAudio}
  | {type: "scene.update"; patch: ScenePatch}
  | {type: "shots.set"; shots: Shot[]}
  | {type: "scene.rename" | "history.branch"; name: string}
  /** Opens a scene. With `id` and `revision` it is the stored one, and saving goes back to it. */
  | {type: "scene.load"; name: string; scene: Scene; id?: string; revision?: number}
  /** The library has taken the scene as it was at the workspace revision `of`. */
  | {type: "scene.saved"; id: string; revision: number; name: string; of: string}
  /** The library does not have this scene any more. */
  | {type: "scene.forget"; id: string}
  | {type: "history.checkout"; revisionId: string}
  | {type: "history.replay"; revisionIds: string[]}
  /** One field of a layer, named by its dotted path (`look.glow`, `visible`); without a value an optional field goes. */
  | {type: "vfx.layer.set"; id: string; layerId: string; field: string; value?: unknown}
  /** The picture behind a texture name of a design; null takes an unused one away. */
  | {type: "vfx.texture"; id: string; name: string; texture: VfxTexture | null}
) & {expectedRevision?: string; requestId?: string};
export interface CommandResult { ok: boolean; revision: string; data?: unknown; error?: string; code?: string }
/** `requestId`: the command from outside of the window that made it. A run finds its own changes by that, to take them back. */
export interface RevisionInfo { id: string; parentId: string | null; timestamp: number; label: string; type: string; replayedFrom?: string; follows?: boolean; requestId?: string }
type EditCommand = Extract<WorkspaceCommand, {type:"vfx.layer.set" | "vfx.texture"}>;
// The parts of a scene that a revision keeps whole when they change. Effects are kept row by row: their designs are large.
const WHOLE = ["fps", "frames", "frame", "actors", "audioClips", "audioCues", "ui", "shots", "set", "controls"] as const;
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
  whole?: Partial<Pick<Draft, (typeof WHOLE)[number]>>;
}
interface Revision extends RevisionInfo { delta?: Delta; command?: EditCommand; snapshot: Draft }
interface Receipt { requestId: string; fingerprint: string; result: CommandResult }
/** The scene of the library that a document is, and the workspace revision it was last saved or opened at. */
interface Stored { id: string; revision: number; head: string }
interface BusState {
  head: string; nodes: ReadonlyMap<string, Revision>; selectedId: string | null;
  redoPath: Record<string,string>; receipts: Receipt[];
  /** By the workspace revision a document begins with, so that undo keeps what a scene is stored as. */
  stored: Record<string, Stored>;
}
type Preview =
  | { kind: "item"; id: string; revision: string; item: SceneItem }
  | { kind: "actor"; id: string; revision: string; actor: SceneActor };
// What a cloud preset needs to become a row of a scene (src/vfxPresets.ts): the design comes with the command.
type PresetFields = {name:string;color:string;category:Asset["category"];tags?:string[];description?:string};
const COLOR = /^#[0-9a-f]{6}$/i;
// Where a new row stands and how it plays until someone says otherwise.
const PLACED = {x:0,y:0,z:0,rotation:0,scale:1,visible:true,startFrame:0};
const NEW = {
  actors: {...PLACED,pivot:[0,0,0],clipIndex:0,speed:1,loop:true},
  items: {...PLACED,intensity:1},
  audioClips: {startFrame:0,volume:1,muted:false},
};
/** Whether two values say the same. What has been through the daemon has its keys in another order. */
export function jsonEqual(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((one, i) => jsonEqual(one, b[i]));
  return isObject(a) && isObject(b) && [...new Set([...Object.keys(a), ...Object.keys(b)])].every((key) => jsonEqual(a[key], b[key]));
}
export function isObject(value: unknown): value is Record<string,unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}
export function generateId() {
  return typeof crypto.randomUUID === "function" ? crypto.randomUUID()
    : Array.from(crypto.getRandomValues(new Uint32Array(4)), n => n.toString(16).padStart(8,"0")).join("");
}
export function nameOf(value: unknown): string { return typeof value === "string" ? value.trim() : ""; }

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
/** An empty scene under one of the default names. */
export function emptyDraft(kind: DefaultSceneName): Draft {
  return {audioCues:[],customAssets:[],...blank(defaultSceneTitle(kind)),defaultName:kind,selectedId:null};
}
/** The scene of a draft as everything outside the workspace takes it. */
function plainScene(draft: Draft): Scene {
  const {selectedId: _selected, defaultName: _kind, ...scene} = draft;
  return {...scene, name: sceneTitle(draft)};
}
class CommandError extends Error { constructor(readonly code:string, message:string){ super(message); } }
function fail(code:string, message:string): never { throw new CommandError(code,message); }
function checkedName(value:unknown) {
  if(typeof value!=="string" || !value.trim()) fail("INVALID",t("名称不能为空。"));
  return value.trim();
}
function freeze<T>(obj:T):T {
  if(obj && typeof obj==="object" && !Object.isFrozen(obj)) {
    for(const value of Object.values(obj)) freeze(value);
    Object.freeze(obj);
  }
  return obj;
}

// ---------------------------------------------------------------- rows
/** Refuses values outside the format of a scene. */
function right(wrong:SceneProblem[]) {
  if(wrong.length) fail("INVALID",wrong.map(p=>`${p.path}: ${p.message}`).join(" · "));
}
const namesOf=(scene:Pick<Scene,"actors"|"items">):Named=>({actors:new Set(scene.actors.map(a=>a.id)),items:new Set(scene.items.map(i=>i.id))});
function madeId(raw:Record<string,unknown>,before:string,taken:(id:string)=>boolean):string {
  if(raw.id===undefined) return `${before}-${generateId().slice(0,10)}`;
  const id=checkedName(raw.id);
  if(taken(id)) fail("INVALID",t("{id} 已经用过了。",{id}));
  return id;
}
/** What was said, without the fields that are only there as nothing. */
const said=(raw:Record<string,unknown>)=>Object.fromEntries(Object.entries(raw).filter(([,value])=>value!=null));
// What a row shows is no property of it: another model or effect is another row.
const FIXED:readonly string[]=["id","assetId","audioId","url"];
function patched<T extends object>(part:SceneParts,row:T,raw:unknown,named?:Named,strict=true):T {
  if(!isObject(raw)) fail("INVALID",t("要改的属性必须是对象。"));
  const next={...row} as Record<string,unknown>;
  for(const [key,value] of Object.entries(raw)) {
    if(value===undefined) continue;
    if(FIXED.includes(key)&&!jsonEqual(value,next[key])) fail("INVALID",t("不支持的属性或值：{key}",{key}));
    if(value===null) delete next[key];
    else next[key]=key==="name"&&typeof value==="string"&&strict?value.trim():value;
  }
  if(strict) right(wrongRow(part,next,named));
  return next as T;
}
function patchedItem(base:SceneItem,raw:unknown,named?:Named,strict=true):SceneItem {
  const item=patched("items",base,raw,undefined,false), given=raw as Record<string,unknown>;
  if(given.vfx!=null) {
    if(!isGraph(given.vfx)) fail("INVALID",t("特效方案不完整，或不是当前版本的格式。"));
    if(given.unavailable===undefined) delete item.unavailable;
  }
  for(const key of ["pointBindings","bodyBindings"] as const) if(item[key]==null||jsonEqual(item[key],[])) delete item[key];
  if(!item.previewOnly) delete item.previewOnly;
  if(!strict) return item;
  if(typeof item.name==="string") item.name=item.name.trim();
  right(wrongRow("items",item,named));
  right(wrongSounds("items",item));
  if(given.pointBindings!=null&&item.vfx) {
    const points=Object.keys(item.vfx.design.points??{}), wrong=item.pointBindings?.find(b=>!points.includes(b.point));
    if(wrong) fail("INVALID",t("特效没有外部点 {point}，可用：{names}。",{point:wrong.point,names:points.join(", ")||"-"}));
  }
  if(given.bodyBindings!=null&&item.vfx) {
    const bodies=Object.keys(item.vfx.design.bodies??{}), wrong=item.bodyBindings?.find(b=>!bodies.includes(b.body));
    if(wrong) fail("INVALID",t("特效没有外部模型 {body}，可用：{names}。",{body:wrong.body,names:bodies.join(", ")||"-"}));
  }
  return item;
}
function makeItem(asset:Pick<Asset,"id"|"name"|"category"|"color"|"vfx">,id:string):SceneItem {
  return {...NEW.items,id,assetId:asset.id,name:asset.name,category:asset.category,color:asset.color,
    ...(asset.vfx?{vfx:structuredClone(asset.vfx)}:{})};
}
function newAudio(scene:Draft,raw:unknown):SceneAudioClip {
  if(!isObject(raw)) fail("INVALID",t("音效属性必须是对象。"));
  const clip={...NEW.audioClips,...said(raw),id:madeId(raw,"sfx",id=>scene.audioClips.some(c=>c.id===id))} as unknown as SceneAudioClip;
  if(!nameOf(clip.audioId)||!nameOf(clip.url)) fail("INVALID",t("音效轨道缺少有效的 audioId 或 url。"));
  right(wrongRow("audioClips",clip));
  right(wrongOrigins(scene,[clip]));
  return clip;
}
function newCues(scene:Draft,raw:unknown):SceneAudioCue[] {
  if(!Array.isArray(raw)) fail("INVALID",t("音效空位列表格式无效。"));
  return raw.map(row=>{
    if(!isObject(row)) fail("INVALID",t("音效空位必须是对象。"));
    const cue={...said(row),id:madeId(row,"cue",id=>scene.audioCues.some(c=>c.id===id))} as SceneAudioCue;
    right(wrongRow("audioCues",cue));
    return cue;
  });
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
    const tag = item.trim().replace(/^#+/, "");
    if (tag && !out.includes(tag)) out.push(tag);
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
  return {id,name,color:raw.color,category,tags,description:typeof raw.description==="string"?raw.description:"",vfx:graph};
}

// ---------------------------------------------------------------- reading a scene
/** The rows of one list of a scene. Without `skipped` a bad row fails the read; with it the row is left out and named there. */
function readRows<T extends {id:string}>(list:string,rows:unknown,read:(row:Record<string,unknown>)=>T,skipped?:SkippedRow[],taken=new Set<string>()):T[] {
  if(rows===undefined) return [];
  if(!Array.isArray(rows)) fail("INVALID",t("{list} 需要是列表。",{list}));
  const out:T[]=[];
  rows.forEach((row,index)=>{
    try {
      if(!isObject(row)||typeof row.id!=="string"||!row.id.trim()) fail("INVALID",t("缺少字段 {field}",{field:"id"}));
      if(taken.has(row.id)) fail("INVALID",t("{id} 已经用过了。",{id:row.id}));
      const entry=read(row);
      taken.add(entry.id);out.push(entry);
    } catch(error) {
      if(!skipped||!(error instanceof CommandError)) throw error;
      skipped.push({list,name:(isObject(row)&&(nameOf(row.name)||nameOf(row.id)))||`${list}[${index}]`,reason:error.message});
    }
  });
  return out;
}
function readCustomAssets(value:unknown,skipped?:SkippedRow[]):Asset[] {
  return readRows("customAssets",value,raw=>{
    if(!/^fx-[a-zA-Z0-9-]{1,80}$/.test(raw.id as string)) fail("INVALID",t("自定义源标识重复或无效。"));
    return effectAsset(raw,raw.vfx,raw.id as string);
  },skipped);
}
const readItem=(row:Record<string,unknown>,named?:Named)=>patchedItem(row as unknown as SceneItem,{vfx:row.vfx,unavailable:row.unavailable},named);
/** A scene of the present format. Older ones are converted by the daemon (`/scenes/convert`) before they come here. */
function readScene(raw:unknown,skipped?:SkippedRow[]):Draft {
  if(!isObject(raw)) fail("INVALID",t("无效场景。"));
  if(raw.version!==2) fail("INVALID",t("这个场景不是当前版本的格式。"));
  const customAssets=readCustomAssets(raw.customAssets,skipped), taken=new Set<string>();
  const row=<T>(part:SceneParts)=>(one:Record<string,unknown>)=>{right(wrongRow(part,one));return one as T;};
  const actors=readRows<SceneActor>("actors",raw.actors,row("actors"),skipped,taken);
  const items=readRows<SceneItem>("items",raw.items,one=>readItem(one),skipped,taken);
  const audioClips=readRows<SceneAudioClip>("audioClips",raw.audioClips,row("audioClips"),skipped);
  const audioCues=readRows<SceneAudioCue>("audioCues",raw.audioCues,row("audioCues"),skipped);
  const shots=readRows<Shot>("shots",raw.shots,one=>one as unknown as Shot);
  if(!shots.length) fail("INVALID",t("场景至少要有一个镜头。"));
  const {selectedId,defaultName:kind,...parts}=raw as unknown as Draft;
  const name=nameOf(raw.name), defaultName=readDefaultName(kind)??(name?undefined:"untitled");
  // What was left out is taken out of everything that names it.
  const lost=[raw.actors,raw.items].flatMap(rows=>Array.isArray(rows)?rows.map(one=>isObject(one)?String(one.id):""):[]).filter(id=>!taken.has(id));
  const scene=sceneWithout({...parts,ui:readRows<Scene["ui"][number]>("ui",raw.ui,row("ui")),name:name||defaultSceneTitle("untitled"),actors,items,audioClips,audioCues,shots,customAssets,
    selectedId:items.some(i=>i.id===selectedId)?selectedId:null,...(defaultName?{defaultName}:{})} as Draft,new Set(lost));
  for(const key of ["fps","frames","frame","set","shots"] as const) right(wrongField(key,scene[key],namesOf(scene)));
  if(scene.controls) right(wrongField("controls",scene.controls,namesOf(scene)));
  right(wrongShots(scene.shots,scene.frames));
  for(const item of scene.items) right(wrongRow("items",item,namesOf(scene)));
  for(const actor of scene.actors) right(wrongSounds("actors",actor));
  right(wrongOrigins(scene,scene.audioClips));
  return scene;
}
/** The same sound wanted twice at one frame is one open place, and stays the one it was. */
function mergeAudioCueList(prev: SceneAudioCue[], next: SceneAudioCue[]): SceneAudioCue[] {
  const all = new Map<string, SceneAudioCue>();
  for (const c of [...prev, ...next]) { const key = `${c.startFrame}|${c.request}`; if (!all.has(key)) all.set(key, c); }
  return [...all.values()].sort((a, b) => a.startFrame - b.startFrame);
}
/** The clips that were dealt, in an order of their own. */
const dealtOf=(clips:readonly SceneAudioClip[])=>clips.filter(c=>c.by).sort((a,b)=>a.id<b.id?-1:1);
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
/** What makes the one row into the other. */
function changesOf<T extends object>(old:T,row:T):Record<string,unknown> {
  const patch:Record<string,unknown>={};
  for(const key of new Set([...Object.keys(old),...Object.keys(row)]) as Set<keyof T&string>) if(!jsonEqual(old[key],row[key])) patch[key]=row[key]??null;
  return patch;
}
function diff(before:Draft,after:Draft):Delta {
  const old=new Map(before.items.map(i=>[i.id,i])), next=new Map(after.items.map(i=>[i.id,i]));
  const delta:Delta={selectedId:after.selectedId,added:[],removed:[],updated:[]};
  const added=after.customAssets.filter(a=>!before.customAssets.some(b=>a.id===b.id));
  const removed=before.customAssets.filter(a=>!after.customAssets.some(b=>a.id===b.id));
  if(added.length)delta.assetsAdded=added;
  if(removed.length)delta.assetsRemoved=removed.map(a=>a.id);
  if(before.name!==after.name||before.defaultName!==after.defaultName) {delta.name=after.name;delta.defaultName=after.defaultName??null;}
  for(const item of before.items) if(!next.has(item.id)) delta.removed.push(item.id);
  for(const item of after.items) {
    const previous=old.get(item.id);
    if(!previous) delta.added.push(item);
    else if(previous.assetId!==item.assetId) {delta.removed.push(item.id);delta.added.push(item);}
    else if(previous!==item) {
      const patch=changesOf(previous,item);
      if(Object.keys(patch).length) delta.updated.push({id:item.id,patch:patch as ItemPatch});
    }
  }
  const order=after.items.map(i=>i.id);
  const implicit=before.items.filter(i=>next.has(i.id)).map(i=>i.id).concat(delta.added.map(i=>i.id));
  if(!jsonEqual(order,implicit)) delta.order=order;
  const whole=WHOLE.filter(key=>!jsonEqual(before[key],after[key]));
  if(whole.length) delta.whole=Object.fromEntries(whole.map(key=>[key,after[key]]));
  return delta;
}
function applyDelta(scene:Draft,d:Delta):Draft {
  const updates=new Map(d.updated.map(u=>[u.id,u.patch])), removed=new Set(d.removed);
  const customAssets=scene.customAssets.filter(a=>!d.assetsRemoved?.includes(a.id)).concat(readCustomAssets(d.assetsAdded));
  if(new Set(customAssets.map(a=>a.id)).size!==customAssets.length)fail("CONFLICT",t("自定义特效源标识已存在。"));
  const items=scene.items.filter(i=>!removed.has(i.id)).map(i=>updates.has(i.id)?patchedItem(i,updates.get(i.id),undefined,false):i)
    .concat(readRows("items",d.added,row=>readItem(row)));
  if(new Set(items.map(i=>i.id)).size!==items.length) fail("CONFLICT",t("实例 ID 已被占用。"));
  if(d.order) {
    const indices=new Map(d.order.map((id,i)=>[id,i]));
    items.sort((a,b)=>(indices.get(a.id)??Infinity)-(indices.get(b.id)??Infinity));
  }
  const next={...scene,...d.whole,items,customAssets,selectedId:items.some(i=>i.id===d.selectedId)?d.selectedId:null};
  return d.name===undefined?next:withName(next,d.name,readDefaultName(d.defaultName));
}
function info(r:Revision):RevisionInfo {
  return {id:r.id,parentId:r.parentId,timestamp:r.timestamp,label:r.label,type:r.type,...(r.replayedFrom?{replayedFrom:r.replayedFrom}:{}),...(r.follows?{follows:true}:{}),...(r.requestId?{requestId:r.requestId}:{})};
}
function initialState(draft:Draft):BusState {
  const root:Revision=freeze({id:generateId(),parentId:null,type:"root",label:t("初始场景"),timestamp:Date.now(),snapshot:draft});
  return {head:root.id,nodes:new Map([[root.id,root]]),selectedId:draft.selectedId,redoPath:{},receipts:[],stored:{}};
}
/** The revision a document begins with: where it was opened or begun. */
function documentOf(state:Pick<BusState,"nodes">,id:string):string {
  let node=state.nodes.get(id)!;
  while(node.parentId&&node.type!=="scene.load"&&node.type!=="scene.new") node=state.nodes.get(node.parentId)!;
  return node.id;
}
/** The design of a paid effect belongs to the account, not to a file: only what names it is kept. */
export function stripPaidItem(item:SceneItem):SceneItem {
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
  return {...draft,selectedId:state.selectedId,stored:state.stored,history:{
    version:2,head:state.head,redoPath:state.redoPath,receipts:state.receipts,
    revisions:Array.from(state.nodes.values(),r=>{
      const meta={...info(r),command:r.command};
      if (!r.parentId) return {...meta,initial:stripPaidDraft(r.snapshot)};
      return {...meta,delta:stripPaidDelta(r.delta)};
    }),
  }};
}
function restore(raw:string):BusState {
  const obj:unknown=parseDraft(raw);
  if(!isObject(obj)) fail("INVALID",t("无效草稿。"));
  const {history:h,stored,...scene}=obj, draft=readScene(scene);
  if(h===undefined) return initialState(draft);
  if(!isObject(h)||h.version!==2||!Array.isArray(h.revisions)) fail("INVALID",t("无效修订历史。"));
  const nodes=new Map<string,Revision>();
  for(const row of h.revisions) {
    if(!isObject(row)||typeof row.id!=="string"||nodes.has(row.id)||typeof row.label!=="string"||typeof row.timestamp!=="number"||typeof row.type!=="string") fail("INVALID",t("无效修订记录。"));
    const parent=typeof row.parentId==="string"?nodes.get(row.parentId):undefined;
    if(row.parentId!==null&&!parent) fail("INVALID",t("修订的父节点缺失。"));
    if(row.parentId===null&&nodes.size) fail("INVALID",t("修订历史有多个根。"));
    const delta=row.delta as Delta|undefined;
    const snapshot=parent?applyDelta(parent.snapshot,delta!):readScene(row.initial);
    const record:Revision={id:row.id,parentId:parent?.id??null,type:row.type,label:row.label,timestamp:row.timestamp,snapshot,delta};
    if(typeof row.replayedFrom==="string") record.replayedFrom=row.replayedFrom;
    if(row.follows===true) record.follows=true;
    if(typeof row.requestId==="string") record.requestId=row.requestId;
    if(isObject(row.command)) record.command=row.command as EditCommand;
    nodes.set(row.id,freeze(record));
  }
  if(typeof h.head!=="string"||!nodes.has(h.head)) fail("INVALID",t("当前修订缺失。"));
  const known=Object.entries(isObject(stored)?stored:{}).filter(([at,s])=>nodes.has(at)&&isObject(s)&&typeof s.id==="string"&&typeof s.revision==="number"&&typeof s.head==="string");
  return {nodes,head:h.head,stored:Object.fromEntries(known) as Record<string,Stored>,selectedId:draft.selectedId,redoPath:isObject(h.redoPath)?h.redoPath as Record<string,string>:{},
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
      const {url,prompt,textureId,rgba}=texture;
      if(rgba!==undefined&&typeof rgba!=="boolean") fail("INVALID",t("rgba 需要布尔值"));
      textures[name]={url,...(prompt===undefined?{}:{prompt}),...(textureId===undefined?{}:{textureId}),...(rgba===undefined?{}:{rgba})};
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
function append(state:BusState,scene:Draft,type:string,label:string,extras:{command?:EditCommand;replayedFrom?:string;follows?:boolean}={}):BusState {
  const parent=state.nodes.get(state.head)!;
  const id=generateId(), nodes=new Map(state.nodes);
  nodes.set(id,freeze({...extras,id,parentId:parent.id,type,label,timestamp:Date.now(),snapshot:scene,delta:diff(parent.snapshot,scene)}));
  return {...state,nodes,head:id,selectedId:scene.selectedId,redoPath:{...state.redoPath,[parent.id]:id}};
}
/** The state with the name of the command on every revision that was not `known` before it. */
function madeBy(state:BusState,known:BusState["nodes"],requestId:string):BusState {
  if(state.nodes===known) return state;
  return {...state,nodes:new Map(Array.from(state.nodes,([id,r])=>[id,known.has(id)?r:freeze({...r,requestId})]))};
}
function replay(state:BusState,ids:string[]) {
  if(!Array.isArray(ids)||!ids.length||new Set(ids).size!==ids.length) fail("INVALID",t("请选择要重放的修订，每个只选一次。"));
  let staged=state;
  for(const id of ids) {
    const src=state.nodes.get(id);
    if(!src?.parentId||!src.delta) fail("UNSUPPORTED_REPLAY",t("根或未知修订不可重放。"));
    if(!["item.add","item.preview","item.update","item.remove","item.duplicate","vfx.create","vfx.layer.set","vfx.texture"].includes(src.type))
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
      for(const key of Object.keys(d.whole??{}) as (typeof WHOLE)[number][]) if(!jsonEqual(original[key],current[key])) conflict(key);
      scene=applyDelta(current,d);
    }
    staged=append(staged,scene,src.type,t("重放 · {label}",{label:src.label}),{replayedFrom:src.id,command:src.command});
  }
  return staged;
}
interface ViewState extends Omit<SceneData,"version"|"name"> {
  /** Show sceneTitle({name: sceneName, defaultName: sceneDefaultName}), not sceneName. */
  sceneName:string; sceneDefaultName:DefaultSceneName|null; selectedId:string|null; currentRevision:string; revisions:RevisionInfo[];
  /** Stable through edits and saves. Opening another scene or creating one changes it. */
  documentId:string;
  storageError:string|null; canUndo:boolean; canRedo:boolean; editingId:string|null;
  /** The scene of the library this one was opened from or saved as, null before that. */
  stored:{id:string;revision:number}|null;
  /** Something changed since then. */
  unsaved:boolean;
  /** The rows the last opened scene or draft lost because they could not be read. A new array for every opening. */
  skippedRows:readonly SkippedRow[];
}
type DraftStorage=Pick<Storage,"getItem"|"setItem">;
const SCENE_PARTS:readonly (keyof ScenePatch)[]=["fps","frames","frame","ui","set","controls"];
// What the library says about a scene comes when it comes, also while something is dragged.
const KEPT_BOOKS:readonly string[]=["scene.saved","scene.forget"];
/** The other documents that are the same scene of the library go on from the same revision of it. */
function withStored(state:BusState,start:string,now:Stored):Record<string,Stored> {
  const others=Object.entries(state.stored).map(([at,s])=>[at,s.id===now.id?{...s,revision:now.revision}:s]);
  return {...Object.fromEntries(others),[start]:now};
}
const isOlder=(raw:string)=>{const obj=parseDraft(raw);return isObject(obj)&&obj.version===1;};
const OLDER_PARTS=["name","actors","items","audioClips","audioCues","customAssets"];
/** A draft or composition of the first format without what only the browser kept beside the scene. */
export function olderScene(obj:unknown):Record<string,unknown> {
  if(!isObject(obj)) return {};
  return Object.fromEntries(OLDER_PARTS.filter(key=>obj[key]!==undefined).map(key=>[key,obj[key]]));
}
const canonical=(_:string,value:unknown):unknown=>isObject(value)
  ?Object.fromEntries(Object.keys(value).sort().map(k=>[k,value[k]])):value;

export class WorkspaceBus {
  private state:BusState;
  private preview:Preview|null=null;
  private listeners=new Set<()=>void>();
  private view!:ViewState;
  private error:string|null=null;
  private skipped:readonly SkippedRow[]=[];
  private older:string|null=null;
  private persisted:string|null=null;
  private readonly draftKey:string;
  constructor(
    private storage?:DraftStorage|null,
    options?:{draftKey?:string;initialDraft?:Draft},
  ) {
    this.draftKey = options?.draftKey || DRAFT_KEY;
    this.state=initialState(options?.initialDraft??emptyDraft("starter"));
    if(storage) try {
      this.persisted=storage.getItem(this.draftKey);
      if(this.persisted&&isOlder(this.persisted)) {this.older=this.persisted;this.persisted=null;}
      if(this.persisted) this.state=restore(this.persisted);
    } catch {
      try {
        const skipped:SkippedRow[]=[];
        if(this.persisted) this.state=initialState(readScene(parseDraft(this.persisted),skipped));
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
      else scene={...scene,actors:scene.actors.map(a=>a.id===this.preview!.id?(this.preview as {kind:"actor";actor:SceneActor}).actor:a)};
    }
    const node=this.state.nodes.get(this.state.head)!;
    const {version:_version,name:sceneName,defaultName,...parts}=scene, documentId=documentOf(this.state,node.id), stored=this.state.stored[documentId];
    this.view={...parts,sceneName,sceneDefaultName:defaultName??null,currentRevision:node.id,documentId,
      stored:stored?{id:stored.id,revision:stored.revision}:null,unsaved:stored?stored.head!==node.id:node.type!=="root"&&node.type!=="scene.new",
      revisions:[...this.state.nodes.values()].map(info),storageError:this.error,canUndo:node.parentId!==null,
      canRedo:this.children().length>0,editingId:this.preview?.id??null,skippedRows:this.skipped};
    this.listeners.forEach(fn=>fn());
  }
  readonly readWorkspace=()=>structuredClone({scene:plainScene(this.scene()),selectedId:this.state.selectedId,stored:this.view.stored,unsaved:this.view.unsaved,
    currentRevision:this.state.head,revisions:this.view.revisions,editingId:this.preview?.id??null});
  /** A draft of the first format, which the daemon has to convert. Until `adopt` or `setAside` nothing is written over it. */
  readonly olderDraft=():Record<string,unknown>|null=>this.older===null?null:olderScene(parseDraft(this.older));
  /** Goes on with the draft as the daemon has converted it. Only the first answer counts. */
  adopt(scene:Scene){
    if(this.older===null) return;
    const skipped:SkippedRow[]=[], older=parseDraft(this.older);
    const state=initialState(readScene({...scene,defaultName:isObject(older)?older.defaultName:undefined},skipped));
    this.persisted=this.older;this.older=null;this.skipped=skipped;
    this.write(state,false);
  }
  /** Keeps a draft nobody can read under a name of its own and begins with an empty one. */
  setAside(){
    if(this.older===null||!this.storage) return;
    this.storage.setItem(`${this.draftKey}.v1`,this.older);
    this.persisted=this.older;this.older=null;
    this.write(this.state,false);
  }
  /** Consume another tab's complete committed envelope outside an active edit. */
  syncStorage(){
    if(!this.storage || this.preview) return;
    try {
      const raw=this.storage.getItem(this.draftKey);
      if(raw&&raw!==this.persisted){this.state=restore(raw);this.persisted=raw;this.error=null;this.publish();}
    } catch {this.error=t("另一工作区的草稿无法读取。");this.publish();}
  }
  private write(next:BusState,required:boolean) {
    if(this.older!==null) fail("OLDER_DRAFT",t("本机的旧草稿还没有转换好，转换之前不能修改。"));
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
    const actor=this.scene().actors.find(a=>a.id===id);
    if(actor) {
      this.preview={kind:"actor",id,revision:this.state.head,actor};this.publish();
    }
  };
  readonly updatePreview=(id:string,patch:ItemPatch | ActorPatch)=>{
    if(this.preview?.id!==id) this.beginEdit(id);
    if(!this.preview||this.preview.id!==id)return;
    if(this.preview.kind === "item") {
      const item=patchedItem(this.preview.item,patch,undefined,false);
      if(jsonEqual(item,this.preview.item))return;
      this.preview={...this.preview,item};this.publish();
    } else {
      const actor=patched("actors",this.preview.actor,patch,undefined,false);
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
      const patch=changesOf(item,p.item);
      if(!Object.keys(patch).length){this.publish();return {ok:true,revision:this.state.head};}
      const result=this.dispatchCommand({type:"item.update",id:p.id,patch,expectedRevision:p.revision});
      if(!result.ok)this.publish();
      return result;
    } else {
      const actor=this.scene().actors.find(a=>a.id===p.id);
      if(!actor||p.revision!==this.state.head){this.publish();return {ok:false,revision:this.state.head,code:"CONFLICT",error:t("编辑的基础修订已改变。")};}
      if(jsonEqual(actor,p.actor)){this.publish();return {ok:true,revision:this.state.head};}
      const result=this.dispatchCommand({type:"actor.update",id:p.id,patch:changesOf(actor,p.actor),expectedRevision:p.revision});
      if(!result.ok)this.publish();
      return result;
    }
  };
  private run(command:WorkspaceCommand):{state:BusState;data?:unknown;skipped?:SkippedRow[]} {
    let state=this.state;
    const scene=this.scene();
    const commit=(draft:Draft,label:string,extra?:EditCommand)=>append(state,draft,command.type,label,{command:extra});
    const actorId=(id:string)=>scene.actors.some(a=>a.id===id)||scene.items.some(i=>i.id===id);
    switch(command.type) {
      case "workspace.read": return {state,data:this.readWorkspace()};
      case "asset.list":return {state,data:structuredClone([...scene.customAssets])};
      case "asset.read": {
        const asset=scene.customAssets.find(a=>a.id===command.assetId);
        if(!asset)fail("NOT_FOUND",t("找不到源资产。"));
        return {state,data:structuredClone(asset)};
      }
      case "vfx.create": {
        const asset=effectAsset(command,command.graph,"fx-"+generateId());
        return {state:commit({...scene,customAssets:[...scene.customAssets,asset]},t("创建特效 {name}",{name:asset.name})),data:{assetId:asset.id}};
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
      case "item.preview":
      case "item.add": {
        // A cloud preset arrives with its design and its fields (src/vfxPresets.ts); anything else is a custom effect.
        const asset=scene.customAssets.find(a=>a.id===command.assetId)
          ??(command.preset&&command.vfx?effectAsset(command.preset,command.vfx,command.assetId):undefined);
        if(!asset)fail("NOT_FOUND",t("找不到源资产。"));
        const browse=command.type==="item.preview";
        let base=scene;
        if(browse) {
          // Only an untouched instance created by the last library click is replaceable.
          // A drag, an edit or a workflow result has its own revision and stays in the project.
          const head=state.nodes.get(state.head)!;
          const previous=head.type==="item.preview" && this.view.unsaved && !head.replayedFrom && !head.requestId
            ? head.delta?.added.find(i=>i.id===head.snapshot.selectedId) : undefined;
          // A moved, tinted, bound or retimed copy is not a preview of the source asset.
          const matches=scene.items.filter(i=>i.assetId===asset.id && jsonEqual(i, {
            ...NEW.items,id:i.id,name:i.name,assetId:asset.id,category:asset.category,color:asset.color,
            originPreset:command.originPreset,previewOnly:command.previewOnly || undefined,vfx:asset.vfx,
          }));
          const current=matches.find(i=>i.id===scene.selectedId) ?? (matches.length===1?matches[0]:undefined);
          if(current && (!previous || previous.id===current.id)) {
            return {state:scene.selectedId===current.id?state:{...state,selectedId:current.id},data:{id:current.id}};
          }
          if(previous) base=sceneWithout(scene,new Set([previous.id]));
          if(current) return {state:commit({...base,selectedId:current.id},t("打开特效 {name}",{name:current.name})),data:{id:current.id}};
        }
        const id=command.id===undefined?generateId():madeId(command,"",actorId);
        const item=patchedItem(makeItem(asset,id),{
          x:command.x??0,
          y:command.y??0,
          z:command.z??0,
          anchor:command.anchor,
          name:uniqueName(asset.name,base),
          ...(command.vfx?{vfx:command.vfx}:{}),
          ...(command.originPreset?{originPreset:command.originPreset}:{}),
          ...(command.previewOnly?{previewOnly:true}:{}),
        });
        const label=browse?t("打开特效 {name}",{name:item.name}):t("添加 {name}",{name:item.name});
        return {state:commit({...base,selectedId:id,items:[...base.items,item]},label),data:{id}};
      }
      case "item.duplicate": {
        const source=findItem(scene,command.id),id=generateId();
        const original=scene.customAssets.find(a=>a.id===source.assetId);
        const item=patchedItem({...source,id},{name:uniqueName(original?.name??source.name,scene),x:source.x+.7,z:source.z+.7},namesOf(scene));
        return {state:commit({...scene,selectedId:id,items:[...scene.items,item]},t("复制 {name}",{name:source.name})),data:{id}};
      }
      case "item.update": {
        const old=findItem(scene,command.id),item=patchedItem(old,command.patch,namesOf(scene));
        return {state:jsonEqual(old,item)?state:commit(withoutStrays(replaceItem(scene,item)),t("调整 {name}",{name:item.name}))};
      }
      case "item.remove": {
        const item=findItem(scene,command.id),idx=scene.items.indexOf(item),items=scene.items.filter(i=>i!==item);
        const selectedId=scene.selectedId===item.id?items[Math.min(idx,items.length-1)]?.id??null:scene.selectedId;
        return {state:commit({...sceneWithout(scene,new Set([item.id])),selectedId},t("移除 {name}",{name:item.name})),data:{shotsOfAll:shotsOnlyOf(scene.shots,new Set([item.id])).map(s=>s.name)}};
      }
      case "actor.add": {
        if(!isObject(command.actor)||!nameOf(command.actor.assetId)) fail("INVALID",t("3D 模型角色缺少有效的 assetId。"));
        const actor={...NEW.actors,...said(command.actor),id:madeId(command.actor,"actor",actorId)} as SceneActor;
        right(wrongRow("actors",actor));
        right(wrongSounds("actors",actor));
        return {state:commit({...scene,actors:[...scene.actors,actor]},t("添加模型 {name}",{name:actor.name})),data:{id:actor.id,actor}};
      }
      case "actor.update": {
        const old=scene.actors.find(a=>a.id===command.id);
        if(!old) fail("NOT_FOUND",t("找不到场景模型。"));
        const next=patched("actors",old,command.patch);
        right(wrongSounds("actors",next));
        if(jsonEqual(old,next)) return {state};
        return {state:commit(withoutStrays({...scene,actors:scene.actors.map(a=>a.id===next.id?next:a)}),t("调整模型 {name}",{name:next.name})),data:{actor:next}};
      }
      case "actor.remove": {
        const target=scene.actors.find(a=>a.id===command.id);
        if(!target) fail("NOT_FOUND",t("找不到场景模型。"));
        return {state:commit(sceneWithout(scene,new Set([target.id])),t("移除模型 {name}",{name:target.name})),data:{shotsOfAll:shotsOnlyOf(scene.shots,new Set([target.id])).map(s=>s.name)}};
      }
      case "audio.add": {
        const clip=newAudio(scene,command.audio);
        return {state:commit({...scene,audioClips:[...scene.audioClips,clip]},t("添加音效 {name}",{name:clip.name})),data:{id:clip.id,audio:clip}};
      }
      case "audio.update": {
        const old=scene.audioClips.find(c=>c.id===command.id);
        if(!old) fail("NOT_FOUND",t("找不到音效轨道。"));
        const next=patched("audioClips",old,command.patch);
        if(jsonEqual(old,next)) return {state};
        // Changed by itself it is no longer what was dealt, and stays when that is dealt again.
        if(jsonEqual(old.by,next.by)&&Object.keys(changesOf(old,next)).some(key=>key!=="muted")) delete next.by;
        right(wrongOrigins(scene,[next]));
        return {state:commit({...scene,audioClips:scene.audioClips.map(c=>c.id===next.id?next:c)},t("调整音效 {name}",{name:next.name})),data:{audio:next}};
      }
      case "audio.mute": {
        const ids=new Set(Array.isArray(command.ids)?command.ids:[]), found=scene.audioClips.filter(c=>ids.has(c.id));
        if(!ids.size||found.length<ids.size) fail("NOT_FOUND",t("找不到音效轨道。"));
        const next=found.map(c=>patched("audioClips",c,{muted:command.muted}));
        if(jsonEqual(found,next)) return {state};
        return {state:commit({...scene,audioClips:scene.audioClips.map(c=>next.find(n=>n.id===c.id)??c)},command.muted?t("静音"):t("取消静音"))};
      }
      case "audio.remove": {
        const target=scene.audioClips.find(c=>c.id===command.id);
        if(!target) fail("NOT_FOUND",t("找不到音效轨道。"));
        return {state:commit({...scene,audioClips:scene.audioClips.filter(c=>c.id!==command.id)},t("移除音效 {name}",{name:target.name}))};
      }
      case "audio.attach": {
        const clip=scene.audioClips.find(c=>c.id===command.id);
        if(!clip) fail("NOT_FOUND",t("找不到音效轨道。"));
        const row=[...scene.actors,...scene.items].find(r=>r.id===command.row);
        if(!row) fail("NOT_FOUND",t("场景里没有 {id}",{id:String(command.row)}));
        const sound=asRowSound(clip,row,`sound-${generateId().slice(0,10)}`,Math.floor(Math.random()*1e6)), next={...row,sounds:[...row.sounds??[],sound]};
        const part=scene.actors.some(a=>a.id===row.id)?"actors":"items";
        right(wrongRow(part,next));
        // Until it is dealt, the clip itself is what is heard.
        const audioClips=scene.audioClips.map(c=>c===clip?{...clip,by:{row:row.id,sound:sound.id}}:c);
        return {state:commit({...scene,[part]:scene[part].map(r=>r.id===row.id?next:r),audioClips},t("「{name}」跟着「{row}」走",{name:clip.name,row:row.name})),data:{row:row.id,sound:sound.id}};
      }
      case "audio.deal": {
        if(!Array.isArray(command.clips)) fail("INVALID",t("{list} 需要是列表。",{list:"clips"}));
        const quiet=new Set(scene.audioClips.filter(c=>c.by&&c.muted).map(c=>c.id));
        const dealt=dealtOf(command.clips).map(c=>quiet.has(c.id)?{...c,muted:true}:c), own=scene.audioClips.filter(c=>!c.by);
        for(const clip of dealt) right(wrongRow("audioClips",clip));
        right(wrongOrigins(scene,dealt));
        const ids=[...own,...dealt].map(c=>c.id), twice=ids.find((id,i)=>ids.indexOf(id)<i);
        if(twice!==undefined) fail("INVALID",t("{id} 已经用过了。",{id:twice}));
        if(jsonEqual(dealtOf(scene.audioClips),dealt)) return {state};
        return {state:append(state,{...scene,audioClips:[...own,...dealt].sort((a,b)=>a.startFrame-b.startFrame)},command.type,t("分配声音"),{follows:command.follows===true||undefined})};
      }
      case "audioCue.merge": {
        const incoming=newCues(scene,command.cues);
        if(!incoming.length) return {state,data:{cues:scene.audioCues}};
        const audioCues=mergeAudioCueList(scene.audioCues,incoming);
        return {state:jsonEqual(scene.audioCues,audioCues)?state:commit({...scene,audioCues},t("标记 {n} 个音效空位",{n:incoming.length})),data:{cues:audioCues}};
      }
      case "audioCue.update": {
        const old=scene.audioCues.find(c=>c.id===command.id);
        if(!old) fail("NOT_FOUND",t("找不到音效空位。"));
        const next=patched("audioCues",old,command.patch);
        return {state:jsonEqual(old,next)?state:commit({...scene,audioCues:scene.audioCues.map(c=>c.id===next.id?next:c)},t("调整音效空位 {name}",{name:next.name}))};
      }
      case "audioCue.remove": {
        const target=scene.audioCues.find(c=>c.id===command.id);
        if(!target) fail("NOT_FOUND",t("找不到音效空位。"));
        return {state:commit({...scene,audioCues:scene.audioCues.filter(c=>c.id!==command.id)},t("移除音效空位 {name}",{name:target.name}))};
      }
      case "audioCue.clear":
        return {state:scene.audioCues.length?commit({...scene,audioCues:[]},t("清除全部音效空位")):state};
      case "audioCue.fill": {
        const target=scene.audioCues.find(c=>c.id===command.id);
        if(!target) fail("NOT_FOUND",t("找不到音效空位。"));
        const clip=newAudio(scene,{...command.audio,startFrame:target.startFrame});
        return {state:commit({...scene,audioClips:[...scene.audioClips,clip],audioCues:scene.audioCues.filter(c=>c.id!==command.id)},t("填充音效空位 {name}",{name:clip.name})),
          data:{id:clip.id,audio:clip,cueId:target.id}};
      }
      case "scene.update": {
        if(!isObject(command.patch)) fail("INVALID",t("要改的属性必须是对象。"));
        const keys=Object.keys(command.patch);
        for(const key of keys) {
          if(!SCENE_PARTS.includes(key as keyof ScenePatch)) fail("INVALID",t("不支持的属性或值：{key}",{key}));
          right(wrongField(key as keyof ScenePatch,command.patch[key as keyof ScenePatch]));
        }
        const next={...scene,...command.patch}, late=next.shots.find(shot=>shot.from>=next.frames);
        if(late) fail("INVALID",t("镜头「{name}」从第 {frame} 帧开始。先移动或移除它，再把场景改短。",{name:late.name,frame:late.from}));
        next.shots=fitted(next.shots,next.frames);
        return {state:jsonEqual(scene,next)?state:commit(next,t("调整场景"))};
      }
      case "shots.set": {
        right(wrongField("shots",command.shots,namesOf(scene)));
        right(wrongShots(command.shots,scene.frames));
        return {state:jsonEqual(scene.shots,command.shots)?state:commit({...scene,shots:structuredClone(command.shots)},t("调整镜头"))};
      }
      case "scene.new": return {state:commit({...emptyDraft("untitled"),customAssets:scene.customAssets},t("新建场景"))};
      case "scene.load": {
        if(!isObject(command.scene)) fail("INVALID",t("无效场景。"));
        const skipped:SkippedRow[]=[];
        const next=readScene({...command.scene,name:command.name||command.scene.name},skipped),merged=new Map(scene.customAssets.map(a=>[a.id,a]));
        for(const asset of next.customAssets) {
          const existing=merged.get(asset.id);
          if(existing&&!jsonEqual(asset,existing))fail("CONFLICT",t("场景里的自制特效和当前同一 ID 的不一样。"));
          merged.set(asset.id,asset);
        }
        const opened=commit({...next,customAssets:[...merged.values()]},t("载入场景 {name}",{name:next.name}));
        const stored=command.id!==undefined&&command.revision!==undefined
          ?withStored(opened,opened.head,{id:command.id,revision:command.revision,head:opened.head}):opened.stored;
        return {state:{...opened,stored},data:{skippedRows:skipped},skipped};
      }
      case "scene.saved": {
        const at=state.nodes.get(command.of);
        if(!at) fail("NOT_FOUND",t("指定修订不存在。"));
        const start=documentOf(state,command.of);
        // Named while it was saved: the name is a change of the scene like any other, and part of what was saved.
        const rename=at.snapshot.name!==command.name||at.snapshot.defaultName!==undefined;
        if(rename&&documentOf(state,state.head)===start) {
          const head=state.head;
          state=append(state,withName(scene,command.name,undefined),"scene.rename",t("场景命名"));
          return {state:{...state,stored:withStored(state,start,{id:command.id,revision:command.revision,head:head===command.of?state.head:command.of})}};
        }
        return {state:{...state,stored:withStored(state,start,{id:command.id,revision:command.revision,head:command.of})}};
      }
      case "scene.forget":
        return {state:{...state,stored:Object.fromEntries(Object.entries(state.stored).filter(([,s])=>s.id!==command.id))}};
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
          let node=state.nodes.get(state.head)!;
          // What followed the opening of the scene is a step of its own.
          for(let before;node.follows&&(before=state.nodes.get(node.parentId!)!).parentId;) node=before;
          target=node.parentId;if(target)redoPath[target]=node.id;
        } else if(command.type==="history.redo") {
          const children=this.children(),choice=children.find(r=>r.id===redoPath[state.head]);
          if(!choice&&children.length>1)fail("AMBIGUOUS_BRANCH",t("存在多个后继修订，请选择分支。"));
          target=choice?.id??children[0]?.id??null;
          for(let next=target&&redoPath[target];next&&state.nodes.get(next)?.follows;next=redoPath[next]) target=next;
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
      if(!read && this.preview && !KEPT_BOOKS.includes(command.type))fail("EDIT_ACTIVE",t("实例正在交互编辑，请结束后重试。"));
      const outcome=this.run(command);
      let state=outcome.state;
      const result={ok:true,revision:state.head,...(outcome.data===undefined?{}:{data:outcome.data})};
      if(!read && requestId)state={...madeBy(state,this.state.nodes,requestId),receipts:[...state.receipts,{requestId,fingerprint,result}].slice(-128)};
      if(outcome.skipped)this.skipped=outcome.skipped;
      if(state!==this.state)this.write(state,Boolean(requestId));
      if(this.preview)this.preview={...this.preview,revision:state.head};
      return result;
    } catch(error) {
      return {ok:false,revision:this.state.head,error:error instanceof Error?error.message:t("命令执行失败。"),
        code:error instanceof CommandError?error.code:"INVALID"};
    }
  };
}
