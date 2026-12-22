import { useEffect, useRef, type DragEvent as ReactDragEvent, type MouseEvent as ReactMouseEvent, type ReactNode } from "react";
import {
  AlertCircle, AlertTriangle, ArrowDownToLine, AudioWaveform, Bomb, Check, CloudRain, Coins, Cog, Crosshair, Edit3, FileAudio, Flame, Footprints,
  GlassWater, Hammer, MousePointerClick, RotateCw, Search, Send, Swords, Trash2, Upload, Volume2, X, Zap,
} from "lucide-react";
import { formatFixed, formatNumber, tcName, useT } from "../i18n";
import { ALL_PROJECTS_ID, projectNameById, useProjects } from "../projects";
import { PlateHead, Prop } from "../shell/Plate";
import { WEIGHTS, classLabel, materialAvailable, materialChoiceLabel, weightLabel, type SfxRecord, type SoundClass, type UnreadableSfx } from "./model";

export function ClassIcon({ id, className = "i" }: { id: string; className?: string }) {
  switch (id) {
    case "footstep": return <Footprints className={className} aria-hidden="true" />;
    case "swing": return <Swords className={className} aria-hidden="true" />;
    case "impact": return <Hammer className={className} aria-hidden="true" />;
    case "shot": return <Crosshair className={className} aria-hidden="true" />;
    case "explosion": return <Bomb className={className} aria-hidden="true" />;
    case "cast": return <Flame className={className} aria-hidden="true" />;
    case "charge": return <Zap className={className} aria-hidden="true" />;
    case "land": return <ArrowDownToLine className={className} aria-hidden="true" />;
    case "roll": return <RotateCw className={className} aria-hidden="true" />;
    case "shatter": return <GlassWater className={className} aria-hidden="true" />;
    case "mechanism": return <Cog className={className} aria-hidden="true" />;
    case "ui_click": return <MousePointerClick className={className} aria-hidden="true" />;
    case "pickup": return <Coins className={className} aria-hidden="true" />;
    case "ambience": return <CloudRain className={className} aria-hidden="true" />;
    default: return <Volume2 className={className} aria-hidden="true" />;
  }
}

function SearchField({ value, onChange, placeholder }: { value: string; onChange: (v: string) => void; placeholder: string }) {
  const t = useT();
  return (
    <label className="input">
      <Search className="i" aria-hidden="true" />
      <input type="text" aria-label={t("搜索音效")} placeholder={placeholder} value={value} onChange={(e) => onChange(e.target.value)} />
      {value && (
        <button type="button" className="ibtn cmp" title={t("清空检索")} aria-label={t("清空检索")} onClick={() => onChange("")}>
          <X className="i sm" />
        </button>
      )}
    </label>
  );
}

/** One line on where sounds come from, shown while the recorded library is not delivered yet. */
export function SourceNote({ canGenerate }: { canGenerate: boolean }) {
  const t = useT();
  return (
    <p className="drawer-note">
      {canGenerate ? t("录音音效库正在重建，将由服务器下发；现在按类别生成的声音来自内置配方，也可以导入 WAV 文件。")
        : t("音效库正在重建，将由服务器下发；现在可以导入 WAV 文件。")}
    </p>
  );
}

/** Rail drawer 类别: what the sound is for; a click renders a take of that class with the material and weight set here. */
export function ClassesDrawer({
  classes,
  selected,
  material,
  weight,
  onMaterial,
  onWeight,
  canGenerate,
  libraryReady,
  busy,
  onPick,
  onMenu,
  onImport,
  onClose,
}: {
  classes: SoundClass[];
  selected: string | null;
  material: string;
  weight: string;
  onMaterial: (id: string) => void;
  onWeight: (id: string) => void;
  canGenerate: boolean;
  libraryReady: boolean;
  busy: boolean;
  onPick: (cls: SoundClass) => void;
  onMenu: (e: ReactMouseEvent, cls: SoundClass) => void;
  onImport: () => void;
  onClose: () => void;
}) {
  const t = useT();
  const current = classes.find((c) => c.id === selected) ?? null;
  return (
    <>
      <PlateHead title={t("声音类别")} count={formatNumber(classes.length)} onClose={onClose} closeLabel={t("收起左侧面板")} />
      {canGenerate && current && (current.materials.length > 0 || !current.loop) && (
        <div className="drawer-tools">
          {current.materials.length > 0 && (
            <div className="chips" role="group" aria-label={t("材质")}>
              {current.materials.map((m) => (
                <button key={m} type="button" className={"chip" + (material === m ? " is-active" : "")} aria-pressed={material === m}
                  disabled={!materialAvailable(current, m)} onClick={() => onMaterial(m)}>{materialChoiceLabel(current, m)}</button>
              ))}
            </div>
          )}
          {!current.loop && (
            <div className="chips" role="group" aria-label={t("轻重")}>
              {WEIGHTS.map((w) => (
                <button key={w} type="button" className={"chip" + (weight === w ? " is-active" : "")} aria-pressed={weight === w}
                  onClick={() => onWeight(w)}>{weightLabel(w)}</button>
              ))}
            </div>
          )}
        </div>
      )}
      <div className="drawer-body">
        {!libraryReady && <SourceNote canGenerate={canGenerate} />}
        {canGenerate ? (
          <div className="list">
            {classes.map((cls) => (
              <div key={cls.id} className={"row" + (selected === cls.id ? " is-selected" : "")} onContextMenu={(e) => onMenu(e, cls)}>
                <button type="button" className="row-main" aria-pressed={selected === cls.id} disabled={busy} onClick={() => onPick(cls)}>
                  <ClassIcon id={cls.id} />
                  <span className="name">{classLabel(cls.id)}</span>
                  {cls.loop && <span className="tag">{t("循环")}</span>}
                </button>
              </div>
            ))}
          </div>
        ) : (
          <div className="drawer-row drawer-actions">
            <button type="button" className="btn btn-secondary has-icon" onClick={onImport}>
              <Upload className="i" />{t("导入 WAV")}
            </button>
          </div>
        )}
      </div>
      <div className="drawer-foot">
        <span>{t("{n} 类", { n: classes.length })}</span>
        <span className="spacer" />
        <span>{t("点击生成并试听")}</span>
      </div>
    </>
  );
}

/** Rail drawer 我的音效: every rendered or imported sound, newest first. */
export function LibraryDrawer({
  items,
  total,
  unreadable,
  onDeleteUnreadable,
  search,
  onSearch,
  currentId,
  onPick,
  onRename,
  onSend,
  onDelete,
  onMenu,
  onDrag,
  onDragEnd,
  onClose,
}: {
  items: SfxRecord[];
  total: number;
  unreadable: UnreadableSfx[];
  onDeleteUnreadable: (item: UnreadableSfx) => void;
  search: string;
  onSearch: (v: string) => void;
  currentId?: string;
  onPick: (item: SfxRecord) => void;
  onRename: (item: SfxRecord) => void;
  onSend: (item: SfxRecord) => void;
  onDelete: (item: SfxRecord, e: ReactMouseEvent) => void;
  onMenu: (e: ReactMouseEvent, item: SfxRecord) => void;
  onDrag: (e: ReactDragEvent, item: SfxRecord) => void;
  onDragEnd: () => void;
  onClose: () => void;
}) {
  const t = useT();
  const projectsSnap = useProjects();
  const showProjectName = projectsSnap.selectedProjectId === ALL_PROJECTS_ID;
  return (
    <>
      <PlateHead title={t("我的音效")} count={formatNumber(total)} onClose={onClose} closeLabel={t("收起左侧面板")} />
      <div className="drawer-tools">
        <SearchField value={search} onChange={onSearch} placeholder={t("检索已合成音效…")} />
      </div>
      <div className="drawer-body">
        {items.length === 0 ? (
          <div className="empty sfx-drawer-empty">
            <div className="glyph"><FileAudio className="i" /></div>
            <div className="b">{t("暂无本地音效记录")} · {t("生成、母带处理和导入的声音会出现在这里。")}</div>
          </div>
        ) : (
          <div className="list">
            {items.map((item) => {
              const active = currentId === item.id;
              return (
                <div
                  key={item.id}
                  className={"row sfx-lib-row" + (active ? " is-selected" : "")}
                  draggable
                  onDragStart={(e) => onDrag(e, item)}
                  onDragEnd={onDragEnd}
                  onContextMenu={(e) => onMenu(e, item)}
                  title={t("{name} · Seed #{seed} · 拖拽直接放入「场景合成」", { name: tcName(item.name), seed: String(item.seed ?? 0) })}
                >
                  <button type="button" className="row-main" aria-pressed={active} onClick={() => onPick(item)}>
                    <AudioWaveform className="i" />
                    <span className="name">{tcName(item.name)}</span>
                    {showProjectName && item.projectId && (
                      <span className="proj-row-badge" title={projectNameById(item.projectId)}>
                        {projectNameById(item.projectId)}
                      </span>
                    )}
                    <span className="meta">{formatFixed(Number(item.durationSec || 0), 2)} s</span>
                  </button>
                  <span className="trail">
                    <button type="button" className="ibtn cmp" title={t("重命名音效")} aria-label={t("重命名音效")} onClick={() => onRename(item)}>
                      <Edit3 className="i sm" />
                    </button>
                    <button type="button" className="ibtn cmp" title={t("快速发送到场景")} aria-label={t("快速发送到场景")} onClick={() => onSend(item)}>
                      <Send className="i sm" />
                    </button>
                    <button type="button" className="ibtn cmp is-danger" title={t("删除音效")} aria-label={t("删除音效")} onClick={(e) => onDelete(item, e)}>
                      <Trash2 className="i sm" />
                    </button>
                  </span>
                </div>
              );
            })}
          </div>
        )}
      </div>
      {unreadable.length > 0 && (
        <div className="sfx-unreadable" role="status">
          <p className="drawer-note">{t("以下音效的记录无法读取，没有列出：")}</p>
          {unreadable.map((item) => (
            <div key={item.id} className="drawer-row" title={item.detail}>
              <AlertTriangle className="i sm" />
              <span className="name">{item.name}</span>
              <button type="button" className="ibtn cmp is-danger" title={t("删除音效")} aria-label={t("删除音效")} onClick={() => onDeleteUnreadable(item)}>
                <Trash2 className="i sm" />
              </button>
            </div>
          ))}
        </div>
      )}
      <div className="drawer-foot">
        <span>{t("{n} 项", { n: items.length })}</span>
      </div>
    </>
  );
}

/** Rail drawer 导入: bring an existing WAV in; it lands in 我的音效 and can be previewed, exported and sent. */
export function ImportDrawer({
  busy,
  onFile,
  status,
  onClose,
}: {
  busy: boolean;
  onFile: (file: File) => void;
  status: ReactNode;
  onClose: () => void;
}) {
  const t = useT();
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <PlateHead title={t("导入音频")} onClose={onClose} closeLabel={t("收起左侧面板")} />
      <div className="drawer-body">
        <div
          className="sfx-drop"
          onDragOver={(e) => {
            if (e.dataTransfer.types.includes("Files")) e.preventDefault();
          }}
          onDrop={(e) => {
            const file = e.dataTransfer.files?.[0];
            if (!file) return;
            e.preventDefault();
            onFile(file);
          }}
        >
          <div className="glyph"><Upload className="i" /></div>
          <div className="t">{t("拖入 WAV 文件")}</div>
          <div className="b">{t("或从电脑选择。导入的声音可试听、母带处理、导出和发送到场景。")}</div>
          <button type="button" className="btn btn-secondary has-icon" disabled={busy} onClick={() => input.current?.click()}>
            <FileAudio className="i" />{t("选择 WAV")}
          </button>
          <input ref={input} type="file" accept=".wav,audio/wav,audio/x-wav" hidden onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = "";
            if (file) onFile(file);
          }} />
        </div>
        {status}
      </div>
    </>
  );
}

/** Rename a sound in 我的音效 (matches Darkroom dialog pattern of UiDialogs.tsx). */
export function SfxRenameDialog({
  name,
  error,
  busy,
  onChange,
  onCancel,
  onCommit,
}: {
  name: string;
  error: string;
  busy: boolean;
  onChange: (next: string) => void;
  onCancel: () => void;
  onCommit: () => void;
}) {
  const t = useT();
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.focus();
    el.select();
  }, []);

  useEffect(() => {
    if (error) inputRef.current?.focus();
  }, [error]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !busy) {
        e.preventDefault();
        onCancel();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [busy, onCancel]);

  return (
    <div className="modal-layer sfx-modal" onClick={() => { if (!busy) onCancel(); }}>
      <div className="scrim" />
      <div className="dialog" role="dialog" aria-modal="true" aria-labelledby="sfx-rename-title" onClick={(e) => e.stopPropagation()}>
        <div className="d-head">
          <div className="fill">
            <div id="sfx-rename-title" className="d-title">{t("重命名音效")}</div>
          </div>
          <button type="button" className="ibtn" aria-label={t("关闭")} disabled={busy} onClick={onCancel}>
            <X className="i" />
          </button>
        </div>
        <div className="d-body sfx-rename-body">
          <Prop label={t("名称")}>
            <label className={"input fill" + (error ? " is-invalid" : "")}>
              <input
                ref={inputRef}
                type="text"
                aria-label={t("名称")}
                aria-invalid={Boolean(error)}
                maxLength={64}
                value={name}
                disabled={busy}
                onChange={(e) => onChange(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    onCommit();
                  } else if (e.key === "Escape" && !busy) {
                    e.preventDefault();
                    onCancel();
                  }
                }}
              />
              {error && <AlertCircle className="i sm sfx-invalid-ic" aria-hidden="true" />}
            </label>
          </Prop>
          {error && <p className="sfx-rename-error" role="alert">{error}</p>}
        </div>
        <div className="d-foot">
          <button type="button" className="btn btn-quiet" disabled={busy} onClick={onCancel}>{t("取消")}</button>
          <button type="button" className="btn btn-primary has-icon" disabled={busy} onClick={onCommit}>
            <Check className="i" />{t("保存")}
          </button>
        </div>
      </div>
    </div>
  );
}
