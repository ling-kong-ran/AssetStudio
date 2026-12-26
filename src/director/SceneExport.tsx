import { useState } from "react";
import { Check, Copy, Loader2, Package, PackageCheck, Save, Square } from "lucide-react";
import { chooseProject, fetchPlaced, type PublishTarget } from "../coreApi";
import { useT } from "../i18n";
import { DeliveryPlace, ENGINE_LABELS, EngineFolder } from "../model/EngineDelivery";
import { useDeliveredVersions } from "../model/deliveredVersions";
import { useDeliveryPrefs } from "../model/deliveryPrefs";
import { Select } from "../shell/Plate";
import WorkflowPicker from "../workflow/WorkflowPicker";
import { Prop, Section } from "./controls";
import { ENGINE_EXPORT_TARGETS, type SceneWay } from "./model";
import { useDirectorContext } from "./useDirector";

/** The scene on its way into an engine: as a project of its own, as a folder to unpack, or straight into a project. */
export default function SceneExport() {
  const t = useT();
  const d = useDirectorContext();
  const { studio } = d;
  const sec = (id: string) => Boolean(d.collapsedSections[id]);
  const unreviewed = !(studio.actors.length || studio.audioClips.length || studio.items.length); // the review looks at these only
  const [target, setTarget] = useState<PublishTarget>("godot");
  const [chosen, setWay] = useState<SceneWay>("project");

  // Blender has no projects: its scene is a file.
  const ways: Array<{ value: SceneWay; label: string }> = target === "blender" ? [{ value: "project", label: t("一个 .blend 文件，打开就能播放") }] : [
    { value: "project", label: t("独立工程，打开就能播放") },
    { value: "package", label: t("文件夹，解压到已有的工程里") },
    { value: "send", label: t("直接发送到工程") },
  ];
  const way = ways.some((one) => one.value === chosen) ? chosen : "project";
  const saved = studio.stored?.id ?? null;
  const { engineFolders, setEngineFolder } = useDeliveryPrefs();
  const folder = engineFolders[target];
  const placed = useDeliveredVersions(
    way === "send" && saved && folder ? { id: saved, ask: (engine, path) => fetchPlaced("scene", saved, engine, path!) } : null, [target], engineFolders);
  const there = placed.list.find((version) => version.engine === target);
  const busy = Boolean(d.exportBusy);

  async function start() {
    try {
      if (way === "send") await d.sendScene(target, folder!, () => placed.resolve(target));
      else await d.exportScene(target, way);
    } finally {
      if (way === "send") placed.reload();
    }
  }
  async function pickFolder() {
    try {
      const path = await chooseProject(target);
      if (path) setEngineFolder(target, path);
    } catch (error) {
      d.onError?.(error instanceof Error ? error.message : t("操作失败，请重试。"));
    }
  }

  const r = d.exportResult;
  return (
    <>
      <Section id="export.scene" title={t("导出场景")} collapsed={sec("export.scene")} onToggle={d.toggleSection}
        actions={<span className="tag num">{`${d.time.fps} FPS`}</span>}>
        <Prop label={t("名称")}>
          <label className="input fill">
            <input type="text" value={d.exportSceneName} onChange={(e) => d.setExportSceneName(e.target.value)} placeholder={t("例如：山谷小径")} aria-label={t("场景包名称")} />
          </label>
        </Prop>
        <Prop label={t("3D 角色")}><span className="val">{studio.actors.length}</span></Prop>
        <Prop label={t("VFX 特效")}><span className="val">{studio.items.length}</span></Prop>
        <Prop label={t("SFX 音轨")}><span className="val">{studio.audioClips.length}</span></Prop>
        <Prop label={t("界面")}><span className="val">{studio.ui.length}</span></Prop>
        <Prop label={t("分镜")}><span className="val">{studio.shots.length}</span></Prop>
        <Prop label={t("画面")}><span className="val">{`${studio.frame.width} × ${studio.frame.height}`}</span></Prop>
        <p className="note">{t("布景、灯光、角色、特效、声音、界面和镜头都是引擎里独立的物体，名称和这里一样，由一条时间轴播放，可以在引擎里继续改。")}</p>
      </Section>
      <Section id="export.targets" title={t("目标引擎")} count={ENGINE_EXPORT_TARGETS.length} collapsed={sec("export.targets")} onToggle={d.toggleSection}>
        <div className="list engines" role="radiogroup" aria-label={t("目标引擎")}>
          {ENGINE_EXPORT_TARGETS.map((eng) => (
            <button key={eng.id} type="button" role="radio" aria-checked={target === eng.id} className={`mode-opt${target === eng.id ? " is-on" : ""}`} onClick={() => setTarget(eng.id)}>
              <span className={`rb${target === eng.id ? " is-on" : ""}`} aria-hidden="true" />
              <span className="mode-text">
                <span className="mode-title">{eng.label}</span>
                <span className="mode-desc">{eng.sub}</span>
              </span>
            </button>
          ))}
        </div>
        <Prop label={t("方式")}>
          <Select className="fill" label={t("导出方式")} value={way} disabled={busy} onChange={(value) => setWay(value as SceneWay)} options={ways} />
        </Prop>
        {way === "send" && (
          <>
            <EngineFolder engine={target} folder={folder} none={t("没有选择工程目录")} noneTitle={t("选好工程目录就能把场景直接发送进去，之后再发送会更新它")}
              clear={t("不再使用这个工程目录")} onPick={() => void pickFolder()} onClear={() => setEngineFolder(target, null)} />
            {there && <DeliveryPlace version={there} disabled={busy} added={t("作为新场景加入")}
              replacing={t("替换工程里的这个场景，对它的引用都会保留。")} adding={t("工程里已有的场景不会改变。")}
              onChoose={(replaces) => placed.choose(target, replaces)} />}
            {there?.delivered && <p className="note">{t("这个场景已经在工程里，发送会更新它，对它的引用都会保留。")}</p>}
            {!!there?.unreadable.length && <p className="note" role="alert">{t("工程里有读不出的发送记录：{names}", { names: there.unreadable.join("; ") })}</p>}
            {!saved && <p className="note">{t("先保存场景，再发送。以后再发送时，才能认出工程里的是同一个场景。")}</p>}
          </>
        )}
        <div className="btn-row">
          {way === "send" && !saved ? (
            <button type="button" className="btn btn-secondary has-icon" disabled={busy} onClick={() => d.setDocDialog("save")}>
              <Save className="i" aria-hidden />{t("保存场景")}
            </button>
          ) : (
            <button type="button" className="btn btn-secondary has-icon" disabled={busy || (way === "send" && !folder)} onClick={() => void start()}>
              {busy ? <Loader2 className="i spin" aria-hidden /> : <Package className="i" aria-hidden />}
              {way === "send" ? t("发送到工程") : t("导出")}
            </button>
          )}
          {busy && (
            <button type="button" className="btn btn-quiet has-icon" disabled={d.exportStopping} onClick={() => void d.stopExport()}>
              <Square className="i sm" aria-hidden />{d.exportStopping ? t("正在停止…") : t("停止")}
            </button>
          )}
          <button type="button" className="btn btn-quiet" disabled={busy || unreviewed}
            title={t("先抽几帧给你看，可以逐帧写意见让 AI 改，确认后再导出")} onClick={() => void d.handleReviewThenExport(target)}>
            {t("先审阅再导出")}
          </button>
        </div>
        <WorkflowPicker domain="scene" starts="action" disabled={busy || unreviewed} />
        {r && (
          <div className="banner success export-result">
            <PackageCheck className="i" aria-hidden />
            <div className="export-text">
              <div className="export-head">
                <strong>{r.reused ? t("{engine} 工程里已经是这个版本", { engine: ENGINE_LABELS[r.target] }) : r.updated ? t("已更新 {engine} 工程里的场景", { engine: ENGINE_LABELS[r.target] })
                  : r.way === "send" ? t("已发送到 {engine} 工程", { engine: ENGINE_LABELS[r.target] }) : t("已导出")}</strong>
                <button type="button" className="btn btn-quiet has-icon" onClick={() => void d.copyExportPath()}>
                  {d.copiedPath ? <Check className="i sm" aria-hidden /> : <Copy className="i sm" aria-hidden />}
                  {d.copiedPath ? t("已复制") : t("复制路径")}
                </button>
              </div>
              <div className="mono path">{r.open ?? r.path}</div>
              <div>{t("模型 {models} · 特效 {vfx} · 音频 {audio} · 界面 {interfaces} · 镜头 {shots}", { ...r.counts })}</div>
              {r.notes.length > 0 && <div className="dim">{t("和这里不一样的地方，README 里也有：")}</div>}
              {r.notes.map((note) => <div key={note}>{note}</div>)}
            </div>
          </div>
        )}
      </Section>
    </>
  );
}
