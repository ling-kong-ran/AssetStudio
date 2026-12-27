import type { MouseEvent as ReactMouseEvent } from "react";
import {
  Check, Component, Copy, Edit3, Eye, EyeOff, FolderOpen, Frame, Gauge, Image, Plus, RectangleHorizontal, Repeat, Shapes, SlidersHorizontal, Square,
  TextCursorInput, ToggleLeft, Trash2, Type, type LucideIcon,
} from "lucide-react";
import { formatNumber, useT } from "../i18n";
import NumField from "../shell/NumField";
import type { FieldSpec } from "../shell/FormatFields";
import { ALL_PROJECTS_ID, projectNameById, useProjects } from "../projects";
import { PlateHead, Prop } from "../shell/Plate";
import { countNodes, type UiArtboard, type UiExample, type UiProjectCard } from "./model";

const ICONS: Record<string, LucideIcon> = {
  artboard: Frame, box: Square, text: Type, image: Image, vector: Shapes, use: Component, repeat: Repeat, button: RectangleHorizontal, toggle: ToggleLeft,
  slider: SlidersHorizontal, progress: Gauge, input: TextCursorInput,
};
/** Icon of a node by its kind (layer rows, inspector header). */
export function NodeIcon({ type, className = "i" }: { type: string; className?: string }) {
  const Icon = ICONS[type];
  return <Icon className={className} aria-hidden="true" />;
}

export const close = (t: (s: string) => string) => t("收起左侧面板");

/* ---------- 套件: one UI kit per game ---------- */
export type NewProject = { name: string; gameTag: string; width: number; height: number };
export function ProjectsDrawer({
  projects,
  busy,
  creating,
  onCreating,
  form,
  side,
  onForm,
  onCreate,
  onActivate,
  onRename,
  onDuplicate,
  deleting,
  onDeleting,
  onDelete,
  onMenu,
  onClose,
}: {
  projects: UiProjectCard[];
  busy: boolean;
  creating: boolean;
  onCreating: (v: boolean) => void;
  form: NewProject;
  /** What the side of a screen may be; the format says it, null until it has arrived. */
  side: FieldSpec | null;
  onForm: (patch: Partial<NewProject>) => void;
  onCreate: () => void;
  onActivate: (id: string) => void;
  onRename: (p: UiProjectCard) => void;
  onDuplicate: (id: string) => void;
  /** The one that is deleted with one more click; a deleted document cannot be brought back. */
  deleting: string | null;
  onDeleting: (id: string | null) => void;
  onDelete: (id: string) => void;
  onMenu: (e: ReactMouseEvent, p: UiProjectCard) => void;
  onClose: () => void;
}) {
  const t = useT();
  const projectsSnap = useProjects();
  const showProjectName = projectsSnap.selectedProjectId === ALL_PROJECTS_ID;
  return (
    <>
      <PlateHead
        title={t("界面稿")}
        count={formatNumber(projects.length)}
        actions={
          <button type="button" className={"btn btn-quiet has-icon" + (creating ? " is-on" : "")} aria-expanded={creating} onClick={() => onCreating(!creating)}>
            <Plus className="i sm" />{t("新建")}
          </button>
        }
        onClose={onClose}
        closeLabel={close(t)}
      />
      <div className="drawer-body">
        {creating && (
          <div className="drawer-block uiv-new-kit">
            <div className="drawer-card-title">{t("新建游戏 UI")}</div>
            <Prop label={t("游戏")}>
              <label className="input fill"><input value={form.gameTag} aria-label={t("所属游戏名称 / 标签")} placeholder={t("如：《星穹战纪》 / 暗黑地牢")}
                onChange={(e) => onForm({ gameTag: e.target.value })} /></label>
            </Prop>
            <Prop label={t("名称")}>
              <label className="input fill"><input value={form.name} aria-label={t("UI 套件名称")} placeholder={t("如：赛博战斗 HUD + 背包套件")}
                onChange={(e) => onForm({ name: e.target.value })} /></label>
            </Prop>
            <Prop label={t("屏幕尺寸")}>
              <div className="vec uiv-vec2">
                <NumField label={t("屏幕宽度")} min={side?.min} max={side?.max} value={form.width} onChange={(width) => onForm({ width })} />
                <NumField label={t("屏幕高度")} min={side?.min} max={side?.max} value={form.height} onChange={(height) => onForm({ height })} />
              </div>
            </Prop>
            <div className="drawer-row drawer-actions">
              <button type="button" className="btn btn-quiet" onClick={() => onCreating(false)}>{t("取消")}</button>
              <button type="button" className="btn btn-secondary has-icon" disabled={busy || !form.name.trim()} onClick={onCreate}>
                <Check className="i" />{t("创建并切换至此游戏")}
              </button>
            </div>
          </div>
        )}
        <div className="list">
          {projects.map((p) => (
            <div key={p.projectId} className={"row uiv-two-line" + (p.active ? " is-selected" : "")} onContextMenu={(e) => onMenu(e, p)}>
              <button type="button" className="row-main" aria-pressed={p.active} disabled={busy} onClick={() => !p.active && onActivate(p.projectId)}>
                <span className="uiv-swatch uiv-colors">{p.colors.map((color, i) => <i key={i} style={{ background: color }} />)}</span>
                <span className="uiv-row-text">
                  <span className="name" title={p.name}>
                    {p.name}
                    {showProjectName && p.studioProjectId && (
                      <> · <span className="proj-row-badge" title={projectNameById(p.studioProjectId)}>{projectNameById(p.studioProjectId)}</span></>
                    )}
                  </span>
                  <span className="sub">{p.gameTag && `${p.gameTag} · `}{t("{boards} 画板 · {nodes} 节点 · Rev {rev}", { boards: p.artboardCount, nodes: p.totalNodes, rev: String(p.revision) })}</span>
                </span>
              </button>
              {deleting === p.projectId ? (
                <button type="button" className="btn btn-danger uiv-sure" autoFocus disabled={busy} title={t("再次点击确认永久删除")} onBlur={() => onDeleting(null)} onClick={() => onDelete(p.projectId)}>{t("确认删除")}</button>
              ) : <span className="trail">
                <button type="button" className="ibtn cmp" title={t("重命名 / 修改游戏标签")} aria-label={t("重命名 / 修改游戏标签")} onClick={() => onRename(p)}>
                  <Edit3 className="i sm" />
                </button>
                <button type="button" className="ibtn cmp" title={t("复制为新游戏套件")} aria-label={t("复制为新游戏套件")} onClick={() => onDuplicate(p.projectId)}>
                  <Copy className="i sm" />
                </button>
                {projects.length > 1 && (
                  <button type="button" className="ibtn cmp is-danger" title={t("删除此 UI 套件")} aria-label={t("删除此 UI 套件")} onClick={() => onDeleting(p.projectId)}>
                    <Trash2 className="i sm" />
                  </button>
                )}
              </span>}
            </div>
          ))}
        </div>
      </div>
      <div className="drawer-foot">{t("右键套件可重命名、复制或删除")}</div>
    </>
  );
}

/* ---------- 画板: the pages of the kit ---------- */
export function ArtboardsDrawer({
  artboards,
  selectedId,
  soloId,
  busy,
  onPick,
  onSolo,
  onDuplicate,
  onDelete,
  onMenu,
  onAdd,
  onClose,
}: {
  artboards: UiArtboard[];
  selectedId?: string;
  soloId: string | null;
  busy: boolean;
  onPick: (ab: UiArtboard) => void;
  onSolo: (ab: UiArtboard) => void;
  onDuplicate: (ab: UiArtboard) => void;
  onDelete: (ab: UiArtboard) => void;
  onMenu: (e: ReactMouseEvent, ab: UiArtboard) => void;
  onAdd: () => void;
  onClose: () => void;
}) {
  const t = useT();
  return (
    <>
      <PlateHead
        title={t("画板")}
        count={formatNumber(artboards.length)}
        actions={
          <button type="button" className="ibtn" title={t("新增空白画板")} aria-label={t("新增空白画板")} disabled={busy} onClick={onAdd}>
            <Plus className="i" />
          </button>
        }
        onClose={onClose}
        closeLabel={close(t)}
      />
      <div className="drawer-body">
        {artboards.length === 0 ? (
          <p className="drawer-note uiv-none">{t("暂无画板，点击上方「+」或右键画布新建。")}</p>
        ) : (
          <div className="list">
            {artboards.map((ab) => {
              const sel = selectedId === ab.id;
              const solo = soloId === ab.id;
              return (
                <div key={ab.id} className={"row uiv-two-line uiv-ab-row" + (sel ? " is-selected" : "")} onContextMenu={(e) => onMenu(e, ab)}
                  title={t("单击聚焦 · 双击进入单画板独显模式")}>
                  <button type="button" className="row-main" aria-pressed={sel} onClick={() => onPick(ab)} onDoubleClick={() => onSolo(ab)}>
                    <Frame className="i" />
                    <span className="uiv-row-text">
                      <span className="name uiv-ab-name">{ab.name}</span>
                      <span className="sub"><span className="num">{ab.width}×{ab.height}</span> · {t("{n} 节点", { n: countNodes(ab.root) })}</span>
                    </span>
                  </button>
                  <span className="trail">
                    <button type="button" className={"ibtn cmp" + (solo ? " is-on" : "")} aria-pressed={solo}
                      title={solo ? t("退出单画板，返回全览") : t("单独查看此画板")} aria-label={solo ? t("退出单画板，返回全览") : t("单独查看此画板")}
                      onClick={() => onSolo(ab)}>
                      {solo ? <EyeOff className="i sm" /> : <Eye className="i sm" />}
                    </button>
                    <button type="button" className="ibtn cmp" title={t("复制画板")} aria-label={t("复制画板")} onClick={() => onDuplicate(ab)}>
                      <Copy className="i sm" />
                    </button>
                    <button type="button" className="ibtn cmp is-danger" title={t("删除画板")} aria-label={t("删除画板")} onClick={() => onDelete(ab)}>
                      <Trash2 className="i sm" />
                    </button>
                  </span>
                </div>
              );
            })}
          </div>
        )}
      </div>
      <div className="drawer-foot">{t("双击画板单独查看，Esc 返回全览")}</div>
    </>
  );
}

/* ---------- 示例: finished documents to open or to take artboards from ---------- */
export function ExamplesDrawer({ examples, pictures, busy, canAdd, onOpen, onAdd, onClose }: {
  examples: UiExample[]; pictures: Record<string, string>; busy: boolean; canAdd: boolean; onOpen: (id: string) => void; onAdd: (id: string) => void; onClose: () => void;
}) {
  const t = useT();
  return (
    <>
      <PlateHead title={t("界面示例")} count={formatNumber(examples.length)} onClose={onClose} closeLabel={close(t)} />
      <div className="drawer-body">
        {examples.map((example) => (
          <div key={example.id} className="drawer-block">
            {pictures[example.thumbUrl] && <img className="uiv-example" alt="" src={pictures[example.thumbUrl]} />}
            <div className="drawer-row uiv-tpl-head">
              <span className="drawer-card-title trunc" title={example.name}>{example.name}</span>
              <span className="tag">{t("{n} 页", { n: example.artboardCount })}</span>
            </div>
            <p className="drawer-note">{example.description}</p>
            <div className="drawer-row drawer-actions">
              <button type="button" className="btn btn-quiet has-icon" disabled={busy || !canAdd} onClick={() => onAdd(example.id)}>
                <Plus className="i" />{t("追加为新画板")}
              </button>
              <button type="button" className="btn btn-secondary has-icon" disabled={busy} onClick={() => onOpen(example.id)}>
                <FolderOpen className="i" />{t("打开为新界面稿")}
              </button>
            </div>
          </div>
        ))}
      </div>
    </>
  );
}
