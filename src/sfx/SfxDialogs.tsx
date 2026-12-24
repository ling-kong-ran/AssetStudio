import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { Check, Download, PackageCheck, X } from "lucide-react";
import { apiBytes, apiJson, chooseProject, fetchPlaced, post, type PublishTarget } from "../coreApi";
import { tcName, useT } from "../i18n";
import { useDeliveredVersions } from "../model/deliveredVersions";
import { useDeliveryPrefs } from "../model/deliveryPrefs";
import { DeliveryPlace, ENGINE_LABELS, EngineFolder } from "../model/EngineDelivery";
import { CheckRow, Prop, Select } from "../shell/Plate";
import { fileRoute, saveFile, type SfxRecord, type SoundCategory } from "./model";
import { CategorySelect, common } from "./SfxDrawers";

function Dialog({ title, busy, onClose, children, foot }: { title: string; busy: boolean; onClose: () => void; children: ReactNode; foot: ReactNode }) {
  const t = useT();
  const id = useId();
  const close = useRef(() => {});
  close.current = () => { if (!busy) onClose(); };
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.preventDefault();
      close.current();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);
  return (
    <div className="modal-layer sfx-modal" onClick={() => close.current()}>
      <div className="scrim" />
      <div className="dialog" role="dialog" aria-modal="true" aria-labelledby={id} onClick={(e) => e.stopPropagation()}>
        <div className="d-head">
          <div className="fill"><div id={id} className="d-title">{title}</div></div>
          <button type="button" className="ibtn" aria-label={t("关闭")} disabled={busy} onClick={onClose}><X className="i" /></button>
        </div>
        <div className="d-body">{children}</div>
        <div className="d-foot">{foot}</div>
      </div>
    </div>
  );
}

function NameField({ value, most, disabled, onChange, onEnter }: { value: string; most: number; disabled: boolean; onChange: (value: string) => void; onEnter: () => void }) {
  const t = useT();
  const field = useRef<HTMLInputElement>(null);
  useEffect(() => field.current?.select(), []);
  return (
    <Prop label={t("名称")}>
      <label className="input fill">
        <input ref={field} autoFocus type="text" aria-label={t("名称")} maxLength={most} value={value} disabled={disabled} onChange={(e) => onChange(e.target.value)} onKeyDown={(e) => e.key === "Enter" && onEnter()} />
      </label>
    </Prop>
  );
}

/** What a dialog does goes on in it: what went wrong is said in its place, and it stays open to try again. */
function useWork() {
  const t = useT();
  const [busy, setBusy] = useState(false);
  const [wrong, setWrong] = useState("");
  const work = async (job: () => Promise<void>) => {
    setBusy(true);
    setWrong("");
    try {
      await job();
    } catch (e) {
      setWrong(e instanceof Error ? e.message : t("操作失败，请重试。"));
    } finally {
      setBusy(false);
    }
  };
  return { busy, work, forget: () => setWrong(""), said: wrong && <p className="sfx-said is-bad" role="alert">{wrong}</p> };
}

const NAME = 48; // of a sound that is made here; its takes get a number behind it
/** Puts the sound into the library, as one entry or as several takes that belong together. */
export function SaveDialog({ name: first, category: before, takes, why, onSave, onClose }: {
  name: string; category: SoundCategory; takes: number[];
  /** What happens when it is saved. */
  why?: string;
  onSave: (name: string, category: SoundCategory) => Promise<void>; onClose: () => void;
}) {
  const t = useT();
  const [name, setName] = useState(first.slice(0, NAME));
  const [category, setCategory] = useState(before);
  const { busy, work, said } = useWork();
  const save = () => name.trim() && void work(() => onSave(name.trim(), category));
  return (
    <Dialog title={t("存为我的音效")} busy={busy} onClose={onClose} foot={
      <>
        <button type="button" className="btn btn-quiet" disabled={busy} onClick={onClose}>{t("取消")}</button>
        <button type="button" className="btn btn-primary has-icon" disabled={busy || !name.trim()} onClick={save}><Check className="i" />{busy ? t("正在存…") : t("保存")}</button>
      </>}>
      <NameField value={name} most={NAME} disabled={busy} onChange={setName} onEnter={save} />
      <Prop label={t("种类")}><CategorySelect value={category} disabled={busy} onChange={setCategory} /></Prop>
      <p className="section-note">{[why, takes.length > 1 ? t("会存下 {n} 条变体，名称后面带编号。", { n: takes.length }) : t("会存成新的一条，原来的声音不变。")].filter(Boolean).join(" ")}</p>
      {said}
    </Dialog>
  );
}

export function RenameDialog({ item, onRename, onClose }: { item: SfxRecord; onRename: (name: string) => Promise<void>; onClose: () => void }) {
  const t = useT();
  const [name, setName] = useState(item.name);
  const { busy, work, said } = useWork();
  const save = () => name.trim() && void work(() => onRename(name.trim()));
  return (
    <Dialog title={t("重命名")} busy={busy} onClose={onClose} foot={
      <>
        <button type="button" className="btn btn-quiet" disabled={busy} onClick={onClose}>{t("取消")}</button>
        <button type="button" className="btn btn-primary has-icon" disabled={busy || !name.trim()} onClick={save}><Check className="i" />{t("保存")}</button>
      </>}>
      <NameField value={name} most={256} disabled={busy} onChange={setName} onEnter={save} />
      {said}
    </Dialog>
  );
}

interface Usage { scenes: { id: string; name: string }[]; unreadable: number }
/** Deleting cannot be undone, so it says first which scenes would lose the sound. */
export function DeleteDialog({ items, onDelete, onClose }: { items: { id: string; name: string }[]; onDelete: () => Promise<void>; onClose: () => void }) {
  const t = useT();
  const [usage, setUsage] = useState<Usage | null>(null);
  const [unknown, setUnknown] = useState("");
  const { busy, work, said } = useWork();
  const ids = items.map((item) => item.id).join(" ");
  useEffect(() => {
    let alive = true;
    Promise.all(ids.split(" ").map((id) => apiJson<Usage>(`/production/sfx/${encodeURIComponent(id)}/usage`)))
      .then((all) => alive && setUsage({ scenes: [...new Map(all.flatMap((one) => one.scenes).map((scene) => [scene.id, scene])).values()], unreadable: Math.max(...all.map((one) => one.unreadable)) }))
      .catch((e) => alive && setUnknown(e instanceof Error ? e.message : String(e)));
    return () => { alive = false; };
  }, [ids]);
  return (
    <Dialog title={items.length > 1 ? t("删除 {n} 条声音？", { n: items.length }) : t("删除「{name}」？", { name: tcName(items[0].name) })} busy={busy} onClose={onClose} foot={
      <>
        <button type="button" className="btn btn-quiet" disabled={busy} onClick={onClose}>{t("取消")}</button>
        <button type="button" className="btn btn-danger" disabled={busy || (!usage && !unknown)} onClick={() => void work(onDelete)}>{t("删除")}</button>
      </>}>
      <p className="sfx-said">{t("删除后无法恢复。")}</p>
      {!usage && !unknown && <p className="section-note" role="status">{t("正在查看哪些场景在用…")}</p>}
      {!!usage?.scenes.length && <p className="sfx-said is-warn" role="alert">{t("这些场景还在用它，删除后会没有声音：{names}", { names: usage.scenes.map((scene) => scene.name).join("、") })}</p>}
      {usage && !usage.scenes.length && !usage.unreadable && <p className="section-note">{t("没有已保存的场景在用它。")}</p>}
      {!!usage?.unreadable && <p className="sfx-said is-warn" role="alert">{t("有 {n} 个场景读不出来，不知道它们用没用。", { n: usage.unreadable })}</p>}
      {unknown && <p className="sfx-said is-warn" role="alert">{t("查不到哪些场景在用它：{reason}", { reason: unknown })}</p>}
      {said}
    </Dialog>
  );
}

type Target = "files" | Exclude<PublishTarget, "blender">;
const TARGETS: Target[] = ["files", "godot", "unity", "unreal"];
interface Sent { path: string; reused: boolean; updated?: boolean; notes: string[] }

/** Sounds as files, as a package for an engine, or straight into a game project, where sending them again updates them. */
export function DeliverDialog({ item, takes, onClose }: { item: SfxRecord; takes: SfxRecord[]; onClose: () => void }) {
  const t = useT();
  const [target, setTarget] = useState<Target>("files");
  const [format, setFormat] = useState<"wav" | "ogg">("wav");
  const [all, setAll] = useState(takes.length > 1);
  const [done, setDone] = useState<{ text: string; notes: string[] } | null>(null);
  const { busy, work, forget, said } = useWork();
  const { engineFolders, setEngineFolder } = useDeliveryPrefs();
  const engine = target === "files" ? null : target, folder = engine ? engineFolders[engine] : undefined;
  const items = all ? takes : [item], ids = items.map((one) => one.id);
  // Takes of one sound are one thing in the project, whichever of them is sent.
  const ident = item.group || item.id;
  const placed = useDeliveredVersions(folder ? { id: ident, ask: (which, path) => fetchPlaced("sfx", ident, which, path!) } : null, engine ? [engine] : [], engineFolders);
  const there = placed.list.find((version) => version.engine === engine);
  /** What was said about one choice says nothing about another. */
  const choose = (put: () => void) => { put(); setDone(null); forget(); };
  const start = (job: () => Promise<{ text: string; notes: string[] } | null>) => work(async () => {
    setDone(null);
    setDone(await job());
  });
  async function download() {
    const name = common(items.map((one) => tcName(one.name))), one = target === "files" && items.length === 1;
    if (one) saveFile(await apiBytes(fileRoute(ids[0], format)), format === "ogg" ? "audio/ogg" : "audio/wav", `${name}.${format}`);
    else saveFile(await apiBytes("/production/sfx/export", post({ ids, target, ...(target === "files" ? { format } : {}) })), "application/zip", `${name}${engine ? ` (${ENGINE_LABELS[engine]})` : ""}.zip`);
    return { text: engine ? t("已下载资源包，安装方法见包内 README。") : t("已下载。"), notes: [] };
  }
  async function pickFolder() {
    const chosen = await chooseProject(engine!);
    if (chosen) setEngineFolder(engine!, chosen);
    return null;
  }
  async function send() {
    const replaces = await placed.resolve(engine!), label = ENGINE_LABELS[engine!];
    try {
      const sent = await apiJson<Sent>(`/production/sfx/send/${engine}`, post({ ids, projectPath: folder, ...(replaces ? { replaces } : {}) }));
      return {
        text: sent.reused ? t("{engine} 工程里已经是这个版本：{path}", { engine: label, path: sent.path })
          : sent.updated ? t("已更新 {engine} 工程里的声音，对它的引用保持不变：{path}", { engine: label, path: sent.path })
            : t("已发送到 {engine} 工程：{path}", { engine: label, path: sent.path }),
        notes: sent.notes,
      };
    } finally {
      placed.reload();
    }
  }
  return (
    <Dialog title={t("导出与发送")} busy={busy} onClose={onClose} foot={
      <>
        <button type="button" className={"btn has-icon " + (engine ? "btn-secondary" : "btn-primary")} disabled={busy} onClick={() => void start(download)}><Download className="i" />{engine ? t("下载资源包") : t("下载")}</button>
        {engine && <button type="button" className="btn btn-primary has-icon" disabled={busy || !folder} title={folder ? undefined : t("先选工程目录")} onClick={() => void start(send)}><PackageCheck className="i" />{t("发送到工程")}</button>}
      </>}>
      <div className="seg sfx-targets" role="radiogroup" aria-label={t("用在哪里")}>
        {TARGETS.map((one) => <button key={one} type="button" role="radio" aria-checked={target === one} disabled={busy} className={target === one ? "is-active" : ""} onClick={() => choose(() => setTarget(one))}>{one === "files" ? t("音频文件") : ENGINE_LABELS[one]}</button>)}
      </div>
      <Prop label={t("内容")}>
        {takes.length > 1 ? <CheckRow checked={all} disabled={busy} onChange={(on) => choose(() => setAll(on))}>{t("全部 {n} 条变体", { n: takes.length })}</CheckRow> : <span className="sfx-val trunc">{tcName(item.name)}</span>}
      </Prop>
      {!engine && <Prop label={t("格式")}><Select className="fill" label={t("音频格式")} disabled={busy} value={format} onChange={(next) => setFormat(next as "wav" | "ogg")} options={[{ value: "wav", label: t("WAV（不压缩）") }, { value: "ogg", label: t("OGG（文件小）") }]} /></Prop>}
      {engine && (
        <>
          <EngineFolder engine={engine} folder={folder} none={t("没有选择工程目录")} noneTitle={t("选好工程目录就能把声音直接放进去，之后再发送会更新它")} clear={t("不再使用这个工程目录")}
            onPick={() => void start(pickFolder)} onClear={() => setEngineFolder(engine, null)} />
          {there && <DeliveryPlace version={there} disabled={busy} added={t("作为新的声音加入")} replacing={t("替换工程里的这个声音，对它的引用都会保留。")} adding={t("工程里已有的声音不会改变。")} onChoose={(replaces) => placed.choose(engine, replaces)} />}
          {there?.delivered && <p className="section-note">{t("这个声音已经在工程里，发送会更新它，对它的引用都会保留。")}</p>}
          {!!there?.unreadable.length && <p className="sfx-said is-bad" role="alert">{t("工程里有读不出的发送记录：{names}", { names: there.unreadable.join("; ") })}</p>}
          <p className="section-note">{takes.length > 1 && all ? t("引擎里是一个声音，每次播放随机用其中一条。") : t("引擎里是一个可以直接播放的声音。")}</p>
        </>
      )}
      {done && <div className="sfx-said" role="status"><p>{done.text}</p>{done.notes.length > 0 && <ul>{done.notes.map((note) => <li key={note}>{note}</li>)}</ul>}</div>}
      {said}
    </Dialog>
  );
}
