import { expect, test } from "@playwright/test";
import { DRAFT_KEY, WorkspaceBus, skippedRowsText, type SkippedRow, type WorkspaceCommand } from "../src/commandBus";
import { blank } from "../src/scene/format";
import type { VfxGraph } from "../src/vfx";
import { loadTables } from "./fixtures/sceneFormat";
import { design, fields, type DesignName } from "./fixtures/vfxDesigns";

test.beforeAll(({ request }) => loadTables(request));

// A preset is its layered design, and finished presets are cloud presets (src/vfxPresets.ts): tests edit copies of
// synthetic designs and place them the way the workshop places a delivered preset.
const placed = (name: DesignName = "lasting_aura") => ({
  type: "item.add" as const, assetId: "vfx.test_" + name, vfx: design(name),
  preset: { ...fields(name), category: fields(name).category as never, description: "" },
});

/** A row as the format wants it: every field that may not be left out. */
const actorRow = (id: string, more = {}) => ({ id, assetId: "m-" + id, name: "角色 " + id, role: "character", x: 0, y: 0, z: 0, rotation: 0, scale: 1, pivot: [0, 0, 0],
  clipIndex: 0, speed: 1, loop: true, startFrame: 0, visible: true, ...more });
const itemRow = (id: string, more = {}) => ({ id, assetId: "a-" + id, name: "特效 " + id, category: "战斗特效", color: "#ff8c2b", x: 0, y: 0, z: 0, rotation: 0, scale: 1, intensity: 1,
  startFrame: 0, visible: true, ...more });

class MemoryStorage {
  private values=new Map<string,string>();
  writes=0;
  full=false;
  getItem(key:string){return this.values.get(key)??null;}
  setItem(key:string,value:string){
    if(this.full)throw new Error("QuotaExceededError");
    this.values.set(key,value);this.writes++;
  }
}
function run(bus:WorkspaceBus,cmd:WorkspaceCommand){
  const r=bus.dispatchCommand(cmd); expect(r.error).toBeUndefined(); expect(r.ok).toBe(true); return r;
}

test("云端预设放进场景后是用户自己的场景数据：保存重开后还是同一份设计，预设不在目录里也能载入", () => {
  for (const name of ["lasting_aura", "shield"] as const) {
    const storage = new MemoryStorage(), bus = new WorkspaceBus(storage);
    expect(bus.readWorkspace().scene.items).toEqual([]);
    const id = (run(bus, placed(name)).data as {id:string}).id;
    const item = bus.readWorkspace().scene.items.find(i => i.id === id)!;
    expect(item.assetId).toBe("vfx.test_" + name);
    expect(item.vfx).toEqual(design(name));
    expect(item.category).toBe(fields(name).category);
    const full = design(name);
    full.layers[1].length = 5;
    run(bus, {type:"item.update", id, patch:{vfx:full, color:"#41aabb"}});
    const restored = new WorkspaceBus(storage).readWorkspace().scene.items.find(i => i.id === id)!;
    expect(restored.vfx).toEqual(full);
    expect(restored.color).toBe("#41aabb");
    expect(restored.assetId).toBe("vfx.test_" + name);
    // A command without the preset's design and fields is not a known asset: nothing is looked up in a catalogue.
    expect(bus.dispatchCommand({type:"item.add", assetId:"vfx.test_" + name}).ok).toBe(false);
  }
});

test("连续预览只提交一次，可取消，命令读取稳定的已提交状态",()=>{
  const storage=new MemoryStorage(),bus=new WorkspaceBus(storage);
  run(bus,placed());
  const original=bus.getSnapshot(), id=original.items[0].id, writes=storage.writes, base=original.revisions.length;
  bus.beginEdit(id);
  for(let i=0;i<50;i++)bus.updatePreview(id,{y:i*.1,color:"#ccddff"});
  expect(bus.getSnapshot().items[0].y).toBeCloseTo(4.9);
  expect(bus.readWorkspace().scene.items[0].y).toBe(0);
  expect(bus.getSnapshot().revisions).toHaveLength(base);
  expect(storage.writes).toBe(writes);
  expect(bus.dispatchCommand({type:"scene.new"}).code).toBe("EDIT_ACTIVE");
  expect(bus.commitEdit().ok).toBe(true);
  expect(storage.writes).toBe(writes+1);
  expect(bus.getSnapshot().revisions).toHaveLength(base+1);
  bus.beginEdit(id);bus.updatePreview(id,{color:"#ffffff"});bus.cancelEdit();
  expect(bus.getSnapshot().items[0].color).toBe("#ccddff");
  run(bus,{type:"history.undo"});expect(bus.getSnapshot().items[0].y).toBe(0);
  run(bus,{type:"history.redo"});expect(bus.getSnapshot().items[0].y).toBeCloseTo(4.9);
});

test("第一版草稿先交给守护进程转换，在那之前不能改；之后可从旧分支重放，冲突整批回退",()=>{
  const storage=new MemoryStorage(), item=itemRow("v1",{color:"#443322",x:5,vfx:design("lasting_aura")});
  const old=JSON.stringify({version:1,name:"旧项目",selectedId:"v1",cameraPreset:"top",items:[{id:"v1",assetId:"rune",vfx:design("lasting_aura")}]});
  storage.setItem(DRAFT_KEY,old);
  const bus=new WorkspaceBus(storage);
  expect(bus.olderDraft()).toEqual({name:"旧项目",items:[expect.objectContaining({id:"v1"})]});
  expect(bus.dispatchCommand({type:"scene.new"}).ok).toBe(false);
  expect(storage.getItem(DRAFT_KEY)).toBe(old);
  bus.adopt({...blank("旧项目"),items:[item]} as never);
  expect(bus.olderDraft()).toBeNull();
  // The window may have asked twice; the second answer must not take back what was done since.
  bus.adopt(blank("再来一次"));
  expect(bus.getSnapshot().sceneName).toBe("旧项目");
  const root=bus.getSnapshot().currentRevision;
  expect(bus.getSnapshot().items[0]).toMatchObject({x:5,y:0});
  const scale=run(bus,{type:"item.update",id:"v1",patch:{scale:1.5}}).revision;
  const height=run(bus,{type:"item.update",id:"v1",patch:{y:3}}).revision;
  run(bus,{type:"history.checkout",revisionId:root});
  run(bus,{type:"history.branch",name:"另一分支"});
  const local=run(bus,{type:"item.update",id:"v1",patch:{color:"#aa2233",y:5}}).revision;
  const count=bus.getSnapshot().revisions.length;
  expect(bus.dispatchCommand({type:"history.replay",revisionIds:[scale,height]}).code).toBe("CONFLICT");
  expect(bus.getSnapshot().revisions).toHaveLength(count);
  expect(bus.getSnapshot().currentRevision).toBe(local);
  const replayed=run(bus,{type:"history.replay",revisionIds:[scale]}).revision;
  const reload=new WorkspaceBus(storage);
  expect(reload.getSnapshot().items[0]).toMatchObject({y:5,scale:1.5,color:"#aa2233"});
  expect(reload.getSnapshot().revisions.find(r=>r.id===replayed)).toMatchObject({parentId:local,replayedFrom:scale});
  run(reload,{type:"history.checkout",revisionId:height});
  expect(reload.getSnapshot().items[0]).toMatchObject({y:3,color:"#443322"});
  expect(reload.dispatchCommand({type:"history.replay",revisionIds:[root]}).code).toBe("UNSUPPORTED_REPLAY");
});

test("图层命令按字段独立重放，改动不影响自定义源；自定义源可重用并随场景恢复",()=>{
  const storage=new MemoryStorage(),bus=new WorkspaceBus(storage),graph=design("lasting_aura");
  const [first,second]=graph.layers;
  const source=run(bus,{type:"vfx.create",name:"自制星环",color:"#1199ff",category:"战斗特效",tags:["冰霜","法阵"],graph});
  const assetId=(source.data as {assetId:string}).assetId;
  // Under the id it is known by elsewhere, or under a new one. An id is used once.
  expect((run(bus,{type:"item.add",assetId,id:"fx-known"}).data as {id:string}).id).toBe("fx-known");
  expect(bus.dispatchCommand({type:"item.add",assetId,id:"fx-known"}).code).toBe("INVALID");
  run(bus,{type:"history.undo"});
  const placed=run(bus,{type:"item.add",assetId});
  const id=(placed.data as {id:string}).id;
  const set:WorkspaceCommand={type:"vfx.layer.set",id,layerId:second.id,field:"look.opacity",value:[[0,0.2],[1,0.7]]};
  const edited=run(bus,set).revision;
  run(bus,{type:"history.checkout",revisionId:placed.revision});
  run(bus,{type:"vfx.layer.set",id,layerId:first.id,field:"visible",value:false});
  run(bus,{type:"history.replay",revisionIds:[edited]});
  // The same field changed on both branches is a conflict, and a layer the design does not have is refused.
  run(bus,{type:"vfx.layer.set",id,layerId:second.id,field:"look.opacity",value:0.4});
  expect(bus.dispatchCommand({type:"history.replay",revisionIds:[edited]}).code).toBe("CONFLICT");
  run(bus,{type:"history.undo"});
  expect(bus.dispatchCommand({...set,layerId:"nobody"}).ok).toBe(false);
  const reloaded=new WorkspaceBus(storage);
  const item=reloaded.getSnapshot().items.find(i=>i.id===id)!;
  const look=(graph:VfxGraph|undefined)=>(graph!.layers[1] as {look:{opacity?:unknown}}).look.opacity;
  expect(item.vfx?.layers[0].visible).toBe(false);
  expect(look(item.vfx)).toEqual([[0,0.2],[1,0.7]]);
  const custom=reloaded.getSnapshot().customAssets[0];
  expect(custom.vfx).toEqual(graph);
  run(reloaded,{type:"vfx.layer.set",id,layerId:first.id,field:"visible"});
  expect(reloaded.getSnapshot().items[0].vfx!.layers[0]).not.toHaveProperty("visible");
  run(reloaded,{type:"scene.new"});
  expect(reloaded.getSnapshot().customAssets[0].id).toBe(assetId);
  run(reloaded,{type:"scene.load",name:"快照",scene:{...blank("快照"),items:[item],customAssets:[custom]}});
  expect(reloaded.getSnapshot().items[0].vfx).toEqual(item.vfx);
});

test("贴图命令换图、增删，图层还在用的贴图不能删",()=>{
  const bus=new WorkspaceBus(new MemoryStorage()),graph=design("lasting_aura"),url="data:image/png;base64,iVBORw0KGgo=";
  const layer=graph.layers[0] as unknown as {look:Record<string,unknown>};
  layer.look.mask={type:"image",texture:"petal"};
  graph.textures={petal:{url}};
  const source=run(bus,{type:"vfx.create",name:"自制花环",color:"#1199ff",category:"战斗特效",graph});
  const id=(run(bus,{type:"item.add",assetId:(source.data as {assetId:string}).assetId}).data as {id:string}).id;
  run(bus,{type:"vfx.texture",id,name:"leaf",texture:{url,prompt:"一片叶子"}});
  expect(Object.keys(bus.getSnapshot().items[0].vfx!.textures!)).toEqual(["petal","leaf"]);
  expect(bus.dispatchCommand({type:"vfx.texture",id,name:"petal",texture:null}).error).toContain(graph.layers[0].name);
  run(bus,{type:"vfx.texture",id,name:"leaf",texture:null});
  expect(bus.getSnapshot().items[0].vfx!.textures).toEqual({petal:{url}});
  expect(bus.dispatchCommand({type:"vfx.texture",id,name:"leaf",texture:null}).code).toBe("NOT_FOUND");
});

test("MCP 重试幂等，提交与回执同写，损坏或占用不静默覆盖",()=>{
  const storage=new MemoryStorage(),bus=new WorkspaceBus(storage);
  const req:WorkspaceCommand={...placed(),requestId:"request01",expectedRevision:bus.getSnapshot().currentRevision};
  const first=run(bus,req),reloaded=new WorkspaceBus(storage);
  expect(run(reloaded,req)).toEqual(first);
  expect(reloaded.getSnapshot().items).toHaveLength(1);
  expect(reloaded.dispatchCommand({...req,assetId:"vfx.test_other"}).code).toBe("REQUEST_ID_CONFLICT");
  storage.full=true;
  const before=storage.getItem(DRAFT_KEY);
  expect(reloaded.dispatchCommand({...placed("shield"),requestId:"request02"}).code).toBe("PERSIST_FAILED");
  expect(reloaded.getSnapshot().items).toHaveLength(1);
  expect(storage.getItem(DRAFT_KEY)).toBe(before);
  storage.full=false;
  // Storage that cannot be read may hold newer work: nothing is written over it.
  const read=storage.getItem;storage.getItem=()=>{throw new Error("denied");};
  expect(reloaded.dispatchCommand({...placed("shield"),requestId:"request02"}).code).toBe("PERSIST_FAILED");
  storage.getItem=read;
  run(reloaded,{...placed("shield"),requestId:"request02"});
  expect(bus.dispatchCommand({type:"scene.new"}).code).toBe("STALE_WORKSPACE");
  bus.syncStorage();expect(bus.getSnapshot().items).toHaveLength(2);
  const broken=JSON.parse(storage.getItem(DRAFT_KEY)!);broken.history.head="broken";
  storage.setItem(DRAFT_KEY,JSON.stringify(broken));
  const recovered=new WorkspaceBus(storage);
  expect(recovered.getSnapshot().storageError).toContain("恢复");
  expect(recovered.getSnapshot().items).toHaveLength(2);
});

test("修订记下是哪条外来命令做的，重开后还在；没有改动的命令和人自己的改动都不算在它名下",()=>{
  const storage=new MemoryStorage(),bus=new WorkspaceBus(storage);
  const id=(run(bus,{...placed(),requestId:"request01"}).data as {id:string}).id;
  run(bus,{type:"item.update",id,patch:{x:3}});
  run(bus,{type:"item.update",id,patch:{x:3},requestId:"request02"});
  run(bus,{type:"history.undo",requestId:"request03"});
  const by=(from:WorkspaceBus)=>from.readWorkspace().revisions.map(r=>r.requestId);
  expect(by(bus)).toEqual([undefined,"request01",undefined]);
  expect(by(new WorkspaceBus(storage))).toEqual(by(bus));
});

test("素材标识不在任何目录里的实例仍按自身设计载入，没有设计的命令不能新建", () => {
  const storage = new MemoryStorage(), vfx = design("melee_slash");
  const row = itemRow("own-01", {assetId:"bonfire_checkpoint", category:"环境特效", x:1, vfx});
  run(new WorkspaceBus(storage), {type:"scene.load", name:"场景", scene:{...blank("场景"), items:[row]}} as never);
  const bus = new WorkspaceBus(storage);
  expect(bus.getSnapshot().storageError).toBeFalsy();
  const [item] = bus.readWorkspace().scene.items;
  expect(item).toMatchObject({assetId:"bonfire_checkpoint", category:"环境特效", color:"#ff8c2b", x:1});
  expect(item.vfx).toEqual(vfx);
  expect(bus.dispatchCommand({type:"item.add", assetId:"flame_wall"}).code).toBe("NOT_FOUND");
});

test("设计不是当前格式的一行被跳过并说明，其余实例照常载入", () => {
  const bus = new WorkspaceBus(new MemoryStorage());
  run(bus, {type:"scene.load", name:"场景", scene:{...blank("场景"), items:[itemRow("good", {vfx:design("shield")}),
    itemRow("bad", {vfx:{version:1, layers:[{id:"form0", nodes:[]}]}}), itemRow("blank", {vfx:design("shield"), startFrame:undefined})]}} as never);
  expect(bus.getSnapshot().items.map((item) => item.id)).toEqual(["good"]);
  expect(skippedRowsText(bus.getSnapshot().skippedRows)).toContain("特效 bad");
  expect(skippedRowsText(bus.getSnapshot().skippedRows)).toContain("特效 blank");
});

test("缺声音的位置随场景保存、重载、撤销重做；同一帧要同一个声音只占一个位置，填上后成为音轨", () => {
  const storage = new MemoryStorage(), bus = new WorkspaceBus(storage);
  run(bus, { type: "audioCue.merge", cues: [
    { id: "step", startFrame: 12, name: "落脚", request: "靴子踩在石板上" }, { id: "door", startFrame: 48, name: "铁门", request: "铁门重重关上" },
  ] });
  // Something may be made for the place already, so it stays the one it was.
  run(bus, { type: "audioCue.merge", cues: [{ startFrame: 48, name: "门", request: "铁门重重关上" }] });
  expect(bus.dispatchCommand({ type: "audioCue.merge", cues: [{ startFrame: 3, name: "没有说要什么" }] }).ok).toBe(false);
  run(bus, { type: "audioCue.update", id: "door", patch: { startFrame: 60 } });

  const reloaded = new WorkspaceBus(storage), cues = () => reloaded.getSnapshot().audioCues.map((c) => [c.id, c.startFrame, c.name]);
  expect(cues()).toEqual([["step", 12, "落脚"], ["door", 60, "铁门"]]);
  run(reloaded, { type: "audioCue.fill", id: "door", audio: { audioId: "a0123456789ab", name: "铁门 2", url: "/a.wav", durationSec: 0.25, category: "sfx" } });
  expect(cues()).toEqual([["step", 12, "落脚"]]);
  expect(reloaded.getSnapshot().audioClips).toMatchObject([{ audioId: "a0123456789ab", startFrame: 60 }]);
  run(reloaded, { type: "history.undo" });
  expect(cues()).toHaveLength(2);
  expect(reloaded.getSnapshot().audioClips).toEqual([]);
});

/** A clip the daemon dealt from a sound of a row. */
const dealt = (row: string, sound: string, startFrame: number, more = {}) => ({ id: `deal-${row}-${startFrame}`, audioId: "a0123456789ab", name: "脚步", url: "/a.wav", startFrame, durationSec: 0.3, volume: 0.8, muted: false, category: "sfx" as const, by: { row, sound }, ...more });
const steps = { id: "steps", audioIds: ["a0123456789ab"], when: { type: "contacts" as const }, volume: 1, spread: 3, seed: 7 };

test("分配出来的音轨跟着它的角色：重新分配只换这些，改动和分配一起撤销，静音保留，单独挪过的留下", () => {
  const bus = new WorkspaceBus(new MemoryStorage()), clips = () => bus.getSnapshot().audioClips.map((c) => [c.startFrame, c.by?.sound, c.muted]);
  const row = (run(bus, { type: "actor.add", actor: { assetId: "m1", name: "骑士", role: "character" } }).data as { id: string }).id;
  run(bus, { type: "audio.add", audio: { audioId: "own", name: "风", url: "/w.wav", startFrame: 5, durationSec: 2, category: "ambient" } });
  run(bus, { type: "actor.update", id: row, patch: { sounds: [steps] } });
  run(bus, { type: "audio.deal", clips: [dealt(row, "steps", 10), dealt(row, "steps", 30)], follows: true });
  run(bus, { type: "audio.update", id: `deal-${row}-30`, patch: { muted: true } });
  expect(clips()).toEqual([[5, undefined, false], [10, "steps", false], [30, "steps", true]]);

  // Dealt the same once more there is nothing to undo; later there are other moments, and what was quiet stays quiet.
  const before = bus.getSnapshot().revisions.length;
  run(bus, { type: "audio.deal", clips: [dealt(row, "steps", 10), dealt(row, "steps", 30)], follows: true });
  expect(bus.getSnapshot().revisions).toHaveLength(before);
  run(bus, { type: "actor.update", id: row, patch: { startFrame: 20 } });
  run(bus, { type: "audio.deal", clips: [dealt(row, "steps", 30), dealt(row, "steps", 50)], follows: true });
  expect(clips()).toEqual([[5, undefined, false], [30, "steps", true], [50, "steps", false]]);
  // The move and what followed from it are one step, both ways.
  run(bus, { type: "history.undo" });
  expect(bus.getSnapshot().actors[0].startFrame).toBe(0);
  expect(clips()).toEqual([[5, undefined, false], [10, "steps", false], [30, "steps", true]]);
  run(bus, { type: "history.redo" });
  expect(clips()).toEqual([[5, undefined, false], [30, "steps", true], [50, "steps", false]]);

  // All of them fall silent in one step, still belong to the row, and one step brings back what each was.
  run(bus, { type: "audio.mute", ids: bus.getSnapshot().audioClips.map((c) => c.id), muted: true });
  expect(clips()).toEqual([[5, undefined, true], [30, "steps", true], [50, "steps", true]]);
  run(bus, { type: "history.undo" });
  expect(clips()).toEqual([[5, undefined, false], [30, "steps", true], [50, "steps", false]]);

  // Moved by hand it belongs to the scene, and outlives the sound it came from.
  run(bus, { type: "audio.update", id: `deal-${row}-50`, patch: { startFrame: 55 } });
  run(bus, { type: "actor.update", id: row, patch: { sounds: null } });
  expect(clips()).toEqual([[5, undefined, false], [55, undefined, false]]);
  expect(bus.dispatchCommand({ type: "audio.deal", clips: [dealt(row, "steps", 10)] }).ok).toBe(false);
});

test("放在时间轴上的音轨可以交给角色，之后按角色的开始时间算", () => {
  const bus = new WorkspaceBus(new MemoryStorage());
  const row = (run(bus, { type: "actor.add", actor: { assetId: "m1", name: "骑士", role: "character", startFrame: 12 } }).data as { id: string }).id;
  const clip = (run(bus, { type: "audio.add", audio: { audioId: "a0123456789ab", name: "拔剑", url: "/w.wav", startFrame: 20, durationSec: 1, category: "sfx", volume: 0.6 } }).data as { id: string }).id;
  const { sound } = run(bus, { type: "audio.attach", id: clip, row }).data as { sound: string };
  const now = bus.getSnapshot();
  expect(now.actors[0].sounds).toMatchObject([{ id: sound, name: "拔剑", audioIds: ["a0123456789ab"], when: { type: "start" }, delay: 8, volume: 0.6 }]);
  expect(now.audioClips[0]).toMatchObject({ startFrame: 20, by: { row, sound } });
});

test("保存的场景里有读不出的条目：其余照常打开，读不出的逐条说明；命令里的同样条目仍然报错", () => {
  const bus = new WorkspaceBus(new MemoryStorage());
  const good = actorRow("a1", { name: "骑士" }), closeup = blank("").shots[0].frame;
  const scene = {
    ...blank("港口"),
    items: [{ id: "fx-gone", name: "火花" }],
    actors: [good, actorRow("a2", { name: "木箱", role: "bogus" }), { ...good, name: "重复" }],
    audioClips: [{ id: "s1", audioId: "x1", name: "脚步", url: "/x.wav", category: "music" }],
    shots: [{ ...blank("").shots[0], frame: { ...closeup, subjects: ["a1", "a2"] } }],
  };
  const loaded = run(bus, { type: "scene.load", name: "港口", scene } as never);
  const view = bus.getSnapshot();
  expect(view.actors.map((a) => a.id)).toEqual(["a1"]);
  expect(view.items).toEqual([]);
  expect(view.audioClips).toEqual([]);
  // Who could not be read is taken out of the shots too.
  expect(view.shots[0].frame?.subjects).toEqual(["a1"]);
  const skipped = (loaded.data as { skippedRows: SkippedRow[] }).skippedRows;
  expect(skipped.map((r) => [r.list, r.name])).toEqual([
    ["actors", "木箱"], ["actors", "重复"], ["items", "火花"], ["audioClips", "脚步"],
  ]);
  expect(skipped.every((r) => r.reason)).toBe(true);
  expect(view.skippedRows).toEqual(skipped);
  for (const row of skipped) expect(skippedRowsText(skipped)).toContain(row.name);

  // A scene without a bad row reports none, and the notice of the one before is gone.
  run(bus, { type: "scene.load", name: "码头", scene: { ...blank("码头"), actors: [good] } } as never);
  expect(bus.getSnapshot().skippedRows).toEqual([]);

  // Only opening is lenient: a command that adds such a row is refused.
  expect(bus.dispatchCommand({ type: "actor.add", actor: { assetId: "m2", role: "bogus" } } as never).ok).toBe(false);
  expect(bus.dispatchCommand({ type: "scene.load", name: "坏", scene: { ...blank("坏"), items: "?" } } as never).ok).toBe(false);
});

test("角色和特效的声音能设置、重开后还在、能清除；写错的说明是哪一项", () => {
  const storage = new MemoryStorage(), bus = new WorkspaceBus(storage);
  const actor = (run(bus, { type: "actor.add", actor: { assetId: "m1", name: "骑士", role: "character" } }).data as { id: string }).id;
  const effect = (run(bus, placed()).data as { id: string }).id;
  const boom = { id: "boom", audioIds: [], request: "低沉的爆炸", when: { type: "marker" as const, name: "impact" }, delay: -2, volume: 1, spread: 0, seed: 1 };
  run(bus, { type: "actor.update", id: actor, patch: { sounds: [steps] } });
  run(bus, { type: "item.update", id: effect, patch: { sounds: [boom] } });
  const reopened = new WorkspaceBus(storage).getSnapshot();
  expect(reopened.actors[0].sounds).toEqual([steps]);
  expect(reopened.items.find((i) => i.id === effect)?.sounds).toEqual([boom]);

  const refused = (id: string, sound: object) => bus.dispatchCommand({ type: id === actor ? "actor.update" : "item.update", id, patch: { sounds: [sound] } } as never);
  // Neither a sound nor words for one, a moment the actor does not have, a moment effects do not have, an unknown field.
  expect(refused(actor, { ...steps, audioIds: [] }).error).toContain("request");
  expect(refused(actor, { ...steps, when: { type: "marker", name: "impact" } }).error).toContain("impact");
  expect(refused(effect, { ...boom, when: { type: "contacts" } }).ok).toBe(false);
  expect(refused(effect, { ...boom, soundClass: "explosion" }).error).toContain("soundClass");

  run(bus, { type: "item.update", id: effect, patch: { sounds: null } });
  expect(bus.getSnapshot().items.find((i) => i.id === effect)?.sounds).toBeUndefined();
});

test("读不出来的草稿保持原样，之后的编辑不会覆盖它", () => {
  for (const raw of ["not json", JSON.stringify({version:2, name:"x", items:"?", customAssets:[{id:"a"}]})]) {
    const storage = new MemoryStorage();
    storage.setItem(DRAFT_KEY, raw);
    const bus = new WorkspaceBus(storage);
    expect(bus.getSnapshot().storageError).toContain("无法读取");
    expect(bus.dispatchCommand(placed()).ok).toBe(false);
    expect(storage.getItem(DRAFT_KEY)).toBe(raw);
  }
});

test("损坏的角色、音效和音效空位以及非法 role/category 补丁不会被静默跳过", () => {
  const storage = new MemoryStorage();
  const bus = new WorkspaceBus(storage);

  expect(bus.dispatchCommand({ type: "audioCue.merge", cues: [null as never] }).ok).toBe(false);

  // Invalid role/category in actor.update / audio.update fail instead of silently ignoring.
  const addedActor = run(bus, { type: "actor.add", actor: { assetId: "m1", name: "Hero", role: "character" } });
  const actorId = (addedActor.data as { id: string }).id;
  expect(bus.dispatchCommand({ type: "actor.update", id: actorId, patch: { role: "invalid" as never } }).ok).toBe(false);

  const addedAudio = run(bus, {
    type: "audio.add",
    audio: { audioId: "aud1", name: "Step", url: "/a.wav", startFrame: 0, durationSec: 1.0, volume: 0.9, muted: false, category: "sfx" },
  });
  const audioId = (addedAudio.data as { id: string }).id;
  expect(bus.dispatchCommand({ type: "audio.update", id: audioId, patch: { category: "music" as never } }).ok).toBe(false);
});

test("外部点的绑定：不认识的点、缺字段、重复和多余字段都报错；删掉角色只去掉它带动的点；重开后还在", () => {
  const storage = new MemoryStorage(), bus = new WorkspaceBus(storage);
  const id = (run(bus, placed("held_lines")).data as { id: string }).id;
  const [one, two] = ["One", "Two"].map((name) => (run(bus, { type: "actor.add", actor: { assetId: "m1", name, role: "character" } }).data as { id: string }).id);
  const update = (pointBindings: unknown) => bus.dispatchCommand({ type: "item.update", id, patch: { pointBindings } } as never);
  const item = () => bus.readWorkspace().scene.items.find((i) => i.id === id)!;
  const a = { point: "a", actorId: one, boneName: "Root", offset: [0, 1, 0.5] }, b = { point: "b", actorId: two, boneName: "Hand_R" };
  for (const wrong of [{ a }, [{ ...a, point: "tip" }], [{ point: "a", actorId: one }], [a, a], [{ ...a, mode: "follow" }], [{ ...a, offset: [0, 1] }], [{ ...a, offset: [0, 0, 101] }]])
    expect(update(wrong).ok, JSON.stringify(wrong)).toBe(false);
  expect(update([{ ...a, point: "tip" }]).error).toContain("a, b");
  expect(item().pointBindings).toBeUndefined();
  expect(update([a, b]).ok).toBe(true);
  expect(new WorkspaceBus(storage).readWorkspace().scene.items.find((i) => i.id === id)!.pointBindings).toEqual([a, b]);
  run(bus, { type: "actor.remove", id: one });
  expect(item().pointBindings).toEqual([b]);
  run(bus, { type: "actor.remove", id: two });
  expect(item().pointBindings).toBeUndefined();
  expect(bus.dispatchCommand({ type: "item.update", id, patch: { pointBindings: null } } as never).ok).toBe(true);
});

test("外部模型的绑定：不认识的模型、缺字段、重复和多余字段都报错；删掉角色只去掉它；重开后还在", () => {
  const storage = new MemoryStorage(), bus = new WorkspaceBus(storage);
  const id = (run(bus, placed("on_a_body")).data as { id: string }).id;
  const [one, two] = ["One", "Two"].map((name) => (run(bus, { type: "actor.add", actor: { assetId: "m1", name, role: "prop" } }).data as { id: string }).id);
  const update = (bodyBindings: unknown) => bus.dispatchCommand({ type: "item.update", id, patch: { bodyBindings } } as never);
  const item = () => bus.readWorkspace().scene.items.find((i) => i.id === id)!;
  const a = { body: "a", actorId: one }, b = { body: "b", actorId: two };
  for (const wrong of [{ a }, [{ ...a, body: "tip" }], [{ body: "a" }], [a, a], [{ ...a, boneName: "Root" }]])
    expect(update(wrong).ok, JSON.stringify(wrong)).toBe(false);
  expect(update([{ ...a, body: "tip" }]).error).toContain("a, b");
  expect(item().bodyBindings).toBeUndefined();
  expect(update([a, b]).ok).toBe(true);
  expect(new WorkspaceBus(storage).readWorkspace().scene.items.find((i) => i.id === id)!.bodyBindings).toEqual([a, b]);
  run(bus, { type: "actor.remove", id: one });
  expect(item().bodyBindings).toEqual([b]);
  run(bus, { type: "actor.remove", id: two });
  expect(item().bodyBindings).toBeUndefined();
  expect(bus.dispatchCommand({ type: "item.update", id, patch: { bodyBindings: null } } as never).ok).toBe(true);
});

test("镜头：一次换掉全部，必须盖满片长、只指场景里有的东西；删掉主体、改片长时一起改", () => {
  const storage = new MemoryStorage(), bus = new WorkspaceBus(storage);
  const id = (run(bus, { type: "actor.add", actor: { assetId: "m1", name: "骑士", role: "character" } }).data as { id: string }).id;
  const [first] = blank("").shots, lens = { mm: 50 };
  const shots = [first, { ...first, id: "two", name: "2", from: 90, lens, frame: { ...first.frame!, subjects: [{ actor: id, bone: "Head" }] } }];
  for (const wrong of [[], [{ ...first, from: 5 }], [first, { ...shots[1], from: 0 }], [first, { ...shots[1], from: 5000 }], [first, first], [{ ...first, frame: { ...first.frame!, subjects: ["nobody"] } }], [{ ...first, zoom: 2 }]])
    expect(bus.dispatchCommand({ type: "shots.set", shots: wrong } as never).ok, JSON.stringify(wrong)).toBe(false);
  run(bus, { type: "shots.set", shots } as never);
  expect(new WorkspaceBus(storage).getSnapshot().shots).toEqual(shots);
  // Shortened to where the second shot has not begun yet, it would have no time.
  expect(bus.dispatchCommand({ type: "scene.update", patch: { frames: 90 } }).ok).toBe(false);
  run(bus, { type: "scene.update", patch: { frames: 91, fps: 24, frame: { width: 1080, height: 1080 } } });
  expect(bus.getSnapshot()).toMatchObject({ frames: 91, fps: 24, frame: { width: 1080, height: 1080 } });
  // The second shot was of nothing but this actor. Whoever removes it is told.
  expect(run(bus, { type: "actor.remove", id }).data).toEqual({ shotsOfAll: ["2"] });
  const left = bus.getSnapshot().shots;
  expect(left).toHaveLength(2);
  expect(left[1].frame!.subjects).toBeUndefined();
  run(bus, { type: "history.undo" });
  expect(bus.getSnapshot().shots).toEqual(shots);
});
