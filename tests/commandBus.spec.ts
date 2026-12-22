import { expect, test } from "@playwright/test";
import { DRAFT_KEY, WorkspaceBus, skippedRowsText, type SkippedRow, type WorkspaceCommand } from "../src/commandBus";
import type { VfxGraph } from "../src/vfx";
import { design, fields, type DesignName } from "./fixtures/vfxDesigns";

// A preset is its layered design, and finished presets are cloud presets (src/vfxPresets.ts): tests edit copies of
// synthetic designs and place them the way the workshop places a delivered preset.
const placed = (name: DesignName = "lasting_aura") => ({
  type: "item.add" as const, assetId: "vfx.test_" + name, vfx: design(name),
  preset: { ...fields(name), category: fields(name).category as never, description: "" },
});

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
    expect(bus.readWorkspace().items).toEqual([]);
    const id = (run(bus, placed(name)).data as {id:string}).id;
    const item = bus.readWorkspace().items.find(i => i.id === id)!;
    expect(item.assetId).toBe("vfx.test_" + name);
    expect(item.vfx).toEqual(design(name));
    expect(item.category).toBe(fields(name).category);
    const full = design(name);
    full.layers[1].length = 5;
    run(bus, {type:"item.update", id, patch:{vfx:full, color:"#41aabb"}});
    const restored = new WorkspaceBus(storage).readWorkspace().items.find(i => i.id === id)!;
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
  expect(bus.readWorkspace().items[0].y).toBe(0);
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

test("旧草稿迁移到有父指针的持久分支，可从旧分支重放，冲突整批回退",()=>{
  const storage=new MemoryStorage();
  storage.setItem(DRAFT_KEY,JSON.stringify({version:1,name:"旧项目",selectedId:"v1",
    items:[{id:"v1",assetId:"rune",category:"战斗特效",color:"#443322",x:5,vfx:design("lasting_aura")}]}));
  const bus=new WorkspaceBus(storage);const root=bus.getSnapshot().currentRevision;
  expect(bus.getSnapshot().items[0].y).toBe(0);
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
  run(reloaded,{type:"scene.restore",draft:{name:"快照",items:[item],selectedId:id,customAssets:[custom]}});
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
  run(reloaded,{...placed("shield"),requestId:"request02"});
  expect(bus.dispatchCommand({type:"scene.new"}).code).toBe("STALE_WORKSPACE");
  bus.syncStorage();expect(bus.getSnapshot().items).toHaveLength(2);
  const broken=JSON.parse(storage.getItem(DRAFT_KEY)!);broken.history.head="broken";
  storage.setItem(DRAFT_KEY,JSON.stringify(broken));
  const recovered=new WorkspaceBus(storage);
  expect(recovered.getSnapshot().storageError).toContain("恢复");
  expect(recovered.getSnapshot().items).toHaveLength(2);
});

test("素材标识不在任何目录里的实例仍按自身设计载入，没有设计的命令不能新建", () => {
  const storage = new MemoryStorage(), vfx = design("melee_slash");
  const row = {id:"own-01", assetId:"bonfire_checkpoint", name:"篝火存档点", category:"环境特效", color:"#ff8c2b",
    x:1, y:0, z:0, rotation:0, scale:1, intensity:1, startFrame:0, visible:true, vfx};
  storage.setItem(DRAFT_KEY, JSON.stringify({version:1, name:"场景", items:[row], selectedId:"own-01"}));
  const bus = new WorkspaceBus(storage);
  expect(bus.getSnapshot().storageError).toBeFalsy();
  const [item] = bus.readWorkspace().items;
  expect(item).toMatchObject({assetId:"bonfire_checkpoint", category:"环境特效", color:"#ff8c2b", x:1});
  expect(item.vfx).toEqual(vfx);
  expect(bus.dispatchCommand({type:"item.add", assetId:"flame_wall"}).code).toBe("NOT_FOUND");
});

test("设计不是当前格式的一行被跳过并说明，其余实例照常载入", () => {
  const storage = new MemoryStorage();
  const row = (id: string, vfx: unknown) => ({id, assetId:"a-" + id, name:"特效 " + id, category:"战斗特效", color:"#ff8c2b", vfx});
  storage.setItem(DRAFT_KEY, JSON.stringify({version:1, name:"场景", selectedId:null, items:[
    row("good", design("shield")), row("bad", {version:1, layers:[{id:"form0", nodes:[]}]}), {...row("blank", design("shield")), category:undefined}]}));
  const bus = new WorkspaceBus(storage);
  expect(bus.getSnapshot().items.map((item) => item.id)).toEqual(["good"]);
  expect(skippedRowsText(bus.getSnapshot().skippedRows)).toContain("特效 bad");
  expect(skippedRowsText(bus.getSnapshot().skippedRows)).toContain("特效 blank");
});

test("未填充的音效空位随场景保存、重载、撤销重做，并在填充或重新自动拟音时转为正式音轨", () => {
  const storage = new MemoryStorage();
  // Older scenes without audioCues still open cleanly
  storage.setItem(DRAFT_KEY, JSON.stringify({
    version: 1, name: "旧场景", selectedId: null, items: [], actors: [], audioClips: [],
  }));
  const bus = new WorkspaceBus(storage);
  expect(bus.getSnapshot().storageError).toBeFalsy();
  expect(bus.getSnapshot().audioCues).toEqual([]);

  // Merge two unfilled cues as one undoable revision
  run(bus, {
    type: "audioCue.merge",
    cues: [
      { id: "cue-step-1", startFrame: 12, soundClass: "footstep", material: "stone", name: "骑士·脚步 #1", reason: "脚部接触", unfilledReason: "no_source" },
      { id: "cue-land-1", startFrame: 48, soundClass: "land", material: "grass", name: "骑士·落地", reason: "落地时刻", unfilledReason: "gate_failed" },
    ],
  });
  expect(bus.getSnapshot().audioCues).toHaveLength(2);

  // Reload from storage preserves unfilled cues and revision history
  const reloaded = new WorkspaceBus(storage);
  expect(reloaded.getSnapshot().audioCues.map((c) => [c.id, c.startFrame, c.soundClass])).toEqual([
    ["cue-step-1", 12, "footstep"],
    ["cue-land-1", 48, "land"],
  ]);

  // Filling a cue (e.g. dropping a sound onto the marker) converts it to a clip at that exact frame
  const filled = run(reloaded, {
    type: "audioCue.fill",
    id: "cue-step-1",
    audio: { audioId: "a0123456789ab", name: "石地脚步", url: "/__studio/api/production/sfx/file/a0123456789ab", durationSec: 0.25, category: "sfx" },
  });
  const clipId = (filled.data as { id: string }).id;
  expect(reloaded.getSnapshot().audioCues.map((c) => c.id)).toEqual(["cue-land-1"]);
  expect(reloaded.getSnapshot().audioClips.find((c) => c.id === clipId)?.startFrame).toBe(12);

  // Undo restores the unfilled cue and removes the clip; redo re-applies the fill
  run(reloaded, { type: "history.undo" });
  expect(reloaded.getSnapshot().audioCues.map((c) => c.id)).toEqual(["cue-step-1", "cue-land-1"]);
  expect(reloaded.getSnapshot().audioClips).toHaveLength(0);
  run(reloaded, { type: "history.redo" });
  expect(reloaded.getSnapshot().audioCues.map((c) => c.id)).toEqual(["cue-land-1"]);
  expect(reloaded.getSnapshot().audioClips).toHaveLength(1);

  // Re-running auto-foley once a sound exists clears the matched cue and adds the normal clip atomically
  run(reloaded, {
    type: "audioCue.applyPlan",
    clips: [{ audioId: "b0123456789ab", name: "草地落地", url: "/__studio/api/production/sfx/file/b0123456789ab", startFrame: 48, durationSec: 0.45, category: "sfx" }],
    filledKeys: [{ startFrame: 48, soundClass: "land", material: "grass" }],
    openCues: [],
  });
  expect(reloaded.getSnapshot().audioCues).toEqual([]);
  expect(reloaded.getSnapshot().audioClips).toHaveLength(2);
  expect(reloaded.getSnapshot().audioClips[1].startFrame).toBe(48);

  // Save/reload after filling preserves both clips and empty cues; undo brings cue-land-1 back
  const reopened = new WorkspaceBus(storage);
  expect(reopened.getSnapshot().audioCues).toEqual([]);
  expect(reopened.getSnapshot().audioClips).toHaveLength(2);
  run(reopened, { type: "history.undo" });
  expect(reopened.getSnapshot().audioCues.map((c) => c.id)).toEqual(["cue-land-1"]);
  expect(reopened.getSnapshot().audioClips).toHaveLength(1);
});

test("保存的场景里有读不出的条目：其余照常打开，读不出的逐条说明；命令里的同样条目仍然报错", () => {
  const bus = new WorkspaceBus(new MemoryStorage());
  const good = { id: "a1", assetId: "m1", name: "骑士", role: "character" };
  const scene = {
    name: "港口",
    items: [{ id: "fx-gone", name: "火花" }],
    actors: [good, { id: "a2", assetId: "m2", name: "木箱", role: "bogus" }, { ...good, name: "重复" }],
    audioClips: [{ id: "s1", audioId: "x1", name: "脚步", url: "/x.wav", category: "music" }],
  };
  const loaded = run(bus, { type: "scene.load", name: "港口", scene } as never);
  const view = bus.getSnapshot();
  expect(view.actors.map((a) => a.id)).toEqual(["a1"]);
  expect(view.items).toEqual([]);
  expect(view.audioClips).toEqual([]);
  const skipped = (loaded.data as { skippedRows: SkippedRow[] }).skippedRows;
  expect(skipped.map((r) => [r.list, r.name])).toEqual([
    ["items", "火花"], ["actors", "木箱"], ["actors", "重复"], ["audioClips", "脚步"],
  ]);
  expect(skipped.every((r) => r.reason)).toBe(true);
  expect(view.skippedRows).toEqual(skipped);
  for (const row of skipped) expect(skippedRowsText(skipped)).toContain(row.name);

  // A scene without a bad row reports none, and the notice of the one before is gone.
  run(bus, { type: "scene.load", name: "码头", scene: { name: "码头", items: [], actors: [good] } } as never);
  expect(bus.getSnapshot().skippedRows).toEqual([]);

  // Only opening is lenient: a command that adds such a row is refused.
  expect(bus.dispatchCommand({ type: "actor.add", actor: { assetId: "m2", role: "bogus" } } as never).ok).toBe(false);
  expect(bus.dispatchCommand({ type: "scene.load", name: "坏", scene: { name: "坏", items: "?" } } as never).ok).toBe(false);
});

test("脚步地面、轻重和特效配音能设置、能清除，写错会报错", () => {
  const storage = new MemoryStorage(), bus = new WorkspaceBus(storage);
  const actor = (run(bus, { type: "actor.add", actor: { assetId: "m1", name: "骑士", role: "character" } }).data as { id: string }).id;
  const effect = (run(bus, placed()).data as { id: string }).id;
  const sound = { soundClass: "swing", material: "blade", weight: "heavy" as const };
  run(bus, { type: "actor.update", id: actor, patch: { surface: "stone", footstepWeight: "heavy" } });
  run(bus, { type: "item.update", id: effect, patch: { sound } });
  const reopened = new WorkspaceBus(storage).getSnapshot();
  expect(reopened.actors[0]).toMatchObject({ surface: "stone", footstepWeight: "heavy" });
  expect(reopened.items.find((i) => i.id === effect)?.sound).toEqual(sound);

  expect(bus.dispatchCommand({ type: "actor.update", id: actor, patch: { footstepWeight: "huge" } } as never).ok).toBe(false);
  expect(bus.dispatchCommand({ type: "item.update", id: effect, patch: { sound: { soundClass: "" } } } as never).ok).toBe(false);
  // The moment it plays at is kept, and what this version does not know is refused instead of dropped.
  run(bus, { type: "item.update", id: effect, patch: { sound: { ...sound, marker: "impact" } } });
  expect(bus.getSnapshot().items.find((i) => i.id === effect)?.sound).toEqual({ ...sound, marker: "impact" });
  expect(bus.dispatchCommand({ type: "item.update", id: effect, patch: { sound: { ...sound, marker: "impact", at: 3 } } } as never).ok).toBe(false);
  expect(bus.dispatchCommand({ type: "item.update", id: effect, patch: { sound: { ...sound, delay: 3 } } } as never).error).toContain("delay");

  run(bus, { type: "actor.update", id: actor, patch: { surface: null, footstepWeight: null } });
  run(bus, { type: "item.update", id: effect, patch: { sound: null } });
  expect(bus.getSnapshot().actors[0].surface).toBeUndefined();
  expect(bus.getSnapshot().actors[0].footstepWeight).toBeUndefined();
  expect(bus.getSnapshot().items.find((i) => i.id === effect)?.sound).toBeUndefined();
});

test("读不出来的草稿保持原样，之后的编辑不会覆盖它", () => {
  for (const raw of ["not json", JSON.stringify({version:1, name:"x", items:"?", customAssets:[{id:"a"}]})]) {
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

  // Restoring a composition takes all of it or nothing.
  expect(bus.dispatchCommand({
    type: "scene.restore",
    draft: { name: "bad-actors", items: [], actors: [{ id: "a1", assetId: "m1", role: "bogus" }] },
  } as never).ok).toBe(false);
  expect(bus.dispatchCommand({
    type: "audio.cues.merge",
    cues: [null as never],
  }).ok).toBe(false);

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
  const item = () => bus.readWorkspace().items.find((i) => i.id === id)!;
  const a = { point: "a", actorId: one, boneName: "Root", offset: [0, 1, 0.5] }, b = { point: "b", actorId: two, boneName: "Hand_R" };
  for (const wrong of [{ a }, [{ ...a, point: "tip" }], [{ point: "a", actorId: one }], [a, a], [{ ...a, mode: "follow" }], [{ ...a, offset: [0, 1] }], [{ ...a, offset: [0, 0, 101] }]])
    expect(update(wrong).ok, JSON.stringify(wrong)).toBe(false);
  expect(update([{ ...a, point: "tip" }]).error).toContain("a, b");
  expect(item().pointBindings).toBeUndefined();
  expect(update([a, b]).ok).toBe(true);
  expect(new WorkspaceBus(storage).readWorkspace().items.find((i) => i.id === id)!.pointBindings).toEqual([a, b]);
  run(bus, { type: "actor.remove", id: one });
  expect(item().pointBindings).toEqual([b]);
  run(bus, { type: "actor.remove", id: two });
  expect(item().pointBindings).toBeUndefined();
  expect(bus.dispatchCommand({ type: "item.update", id, patch: { pointBindings: null } } as never).ok).toBe(true);
});
