import { useEffect, useRef, useState } from "react";
import { Download, PackageCheck, X } from "lucide-react";
import { apiJson, chooseProject, fetchPlaced, post } from "../coreApi";
import { useT } from "../i18n";
import { useDeliveredVersions } from "../model/deliveredVersions";
import { useDeliveryPrefs } from "../model/deliveryPrefs";
import { DeliveryPlace, EngineFolder } from "../model/EngineDelivery";
import { Prop, Select } from "../shell/Plate";
import { compileNotes, useVfxFormat } from "../vfxFormat";
import { ENGINES, type UiArtboard, type UiDocument, type UiEngine, type UiExport } from "./model";

interface Said { text: string; notes: string[]; bad?: boolean }
interface Sent { path: string; reused: boolean; updated: boolean; notes: string[] }

function saveFile({ contentBase64, mime, filename }: UiExport) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([Uint8Array.from(atob(contentBase64), (c) => c.charCodeAt(0))], { type: mime }));
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 15000);
}

/** Interfaces in Unreal use the same plugin as effects. */
function PluginNotes() {
  const { format, error } = useVfxFormat();
  return (
    <>
      {format && compileNotes(format, "unreal").map((note) => <p key={note} className="section-note">{note}</p>)}
      {error && <p className="uiv-deliver-bad" role="alert">{error}</p>}
    </>
  );
}

/** An interface for an engine: as a package to download, or straight into a game project, where sending it again updates it. */
export default function DeliverDialog({ doc, artboard, engine, onClose }: { doc: UiDocument; artboard: UiArtboard; engine: UiEngine; onClose: () => void }) {
  const t = useT();
  const label = ENGINES[engine];
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => box.current?.focus(), []);
  const [only, setOnly] = useState("");
  const [busy, setBusy] = useState(false);
  const [said, setSaid] = useState<Said | null>(null);
  const { engineFolders, setEngineFolder } = useDeliveryPrefs();
  const folder = engineFolders[engine];
  // The name under which POST /ui/send files the delivery.
  const ident = only ? `${doc.projectId}/${only}` : doc.projectId;
  const placed = useDeliveredVersions(folder ? { id: ident, ask: (target, path) => fetchPlaced("ui", ident, target, path!) } : null, [engine], engineFolders);
  const there = placed.list.find((version) => version.engine === engine);
  const what = { projectId: doc.projectId, ...(only ? { artboardId: only } : {}) };

  async function attempt(work: () => Promise<Said | null>) {
    setBusy(true);
    setSaid(null);
    try {
      setSaid(await work());
    } catch (e) {
      setSaid({ text: e instanceof Error ? e.message : t("操作失败，请重试。"), notes: [], bad: true });
    } finally {
      setBusy(false);
      // The button that was pressed lost the focus when it was disabled, and with it the keys of the workshop.
      if (!box.current?.contains(document.activeElement)) box.current?.focus();
    }
  }
  async function download() {
    const made = await apiJson<UiExport>("/ui/export", post({ ...what, format: engine }));
    saveFile(made);
    return { text: t("已生成资源包 {name}，安装方法见包内 README。", { name: made.filename }), notes: made.notes };
  }
  async function pickFolder() {
    const chosen = await chooseProject(engine);
    if (chosen) setEngineFolder(engine, chosen);
    return null;
  }
  async function send() {
    const replaces = await placed.resolve(engine);
    try {
      const sent = await apiJson<Sent>("/ui/send/" + engine, post({ ...what, projectPath: folder, ...(replaces ? { replaces } : {}) }));
      return {
        text: sent.reused ? t("{engine} 工程里已经是这个版本：{path}", { engine: label, path: sent.path })
          : sent.updated ? t("已更新 {engine} 工程里的界面，对它的引用保持不变：{path}", { engine: label, path: sent.path })
            : t("已发送到 {engine} 工程：{path}", { engine: label, path: sent.path }),
        notes: sent.notes,
      };
    } finally {
      placed.reload();
    }
  }

  return (
    <div className="modal-layer uiv-modal" onClick={onClose}>
      <div className="scrim" />
      <div ref={box} tabIndex={-1} className="dialog uiv-deliver" role="dialog" aria-modal="true" aria-labelledby="uiv-deliver-title" onClick={(e) => e.stopPropagation()}>
        <div className="d-head">
          <div className="fill"><div id="uiv-deliver-title" className="d-title">{t("交付到 {engine}", { engine: label })}</div></div>
          <button type="button" className="ibtn" aria-label={t("关闭")} onClick={onClose}><X className="i" /></button>
        </div>
        <div className="d-body">
          {doc.artboards.length > 1 && (
            <Prop label={t("内容")}>
              <Select className="fill" label={t("交付的内容")} disabled={busy} value={only} onChange={(value) => { setOnly(value); setSaid(null); }}
                options={[{ value: "", label: t("整份界面（{n} 个画板）", { n: doc.artboards.length }) }, { value: artboard.id, label: t("当前画板：{name}", { name: artboard.name }) }]} />
            </Prop>
          )}
          <EngineFolder engine={engine} folder={folder} none={t("没有选择工程目录")} noneTitle={t("选好工程目录就能把界面直接发送进去，之后再发送会更新它")}
            clear={t("不再使用这个工程目录")} onPick={() => void attempt(pickFolder)} onClear={() => setEngineFolder(engine, null)} />
          {there && <DeliveryPlace version={there} disabled={busy} added={t("作为新界面加入")} replacing={t("替换工程里的这个界面，对它的引用都会保留。")}
            adding={t("工程里已有的界面不会改变。")} onChoose={(replaces) => placed.choose(engine, replaces)} />}
          {there?.delivered && <p className="section-note">{t("这个界面已经在工程里，发送会更新它，对它的引用都会保留。")}</p>}
          {!!there?.unreadable.length && <p className="uiv-deliver-bad" role="alert">{t("工程里有读不出的发送记录：{names}", { names: there.unreadable.join("; ") })}</p>}
          {engine === "unreal" && <PluginNotes />}
          {said && (
            <div className={said.bad ? "uiv-deliver-bad" : "uiv-deliver-said"} role={said.bad ? "alert" : "status"}>
              <p>{said.text}</p>
              {said.notes.length > 0 && <ul>{said.notes.map((note) => <li key={note}>{note}</li>)}</ul>}
            </div>
          )}
        </div>
        <div className="d-foot">
          <button type="button" className="btn btn-secondary has-icon" disabled={busy} onClick={() => void attempt(download)}><Download className="i" />{t("下载资源包")}</button>
          <button type="button" className="btn btn-primary has-icon" disabled={busy || !folder} onClick={() => void attempt(send)}><PackageCheck className="i" />{t("发送到工程")}</button>
        </div>
      </div>
    </div>
  );
}
