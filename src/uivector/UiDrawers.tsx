import type { MouseEvent as ReactMouseEvent, ReactNode } from "react";
import {
  Check, ChevronDown, Circle, Compass, Copy, Edit3, Eye, EyeOff, Frame, Grid2X2, LayoutTemplate, Plus, SlidersHorizontal,
  Sparkles, Square, Trash2, Type,
} from "lucide-react";
import { formatNumber, tc, useT } from "../i18n";
import { ALL_PROJECTS_ID, projectNameById, useProjects } from "../projects";
import { PlateHead, Prop, Select } from "../shell/Plate";
import { countTreeNodes, type QuickNodeType, type UiArtboard, type UiNode, type UiProjectCard, type UiTemplateMeta, type UiThemeMeta } from "./model";

/** Type icon of a vector node (layer rows, inspector header). */
export function NodeIcon({ type, className = "i" }: { type: UiNode["type"] | "artboard"; className?: string }) {
  if (type === "artboard") return <Frame className={className} aria-hidden="true" />;
  if (type === "frame") return <Square className={className} aria-hidden="true" />;
  if (type === "text") return <Type className={className} aria-hidden="true" />;
  if (type === "progress") return <SlidersHorizontal className={className} aria-hidden="true" />;
  if (type === "radial") return <Compass className={className} aria-hidden="true" />;
  if (type === "slot_grid") return <Grid2X2 className={className} aria-hidden="true" />;
  if (type === "path") return <Sparkles className={className} aria-hidden="true" />;
  return <Circle className={className} aria-hidden="true" />;
}

const close = (t: (s: string) => string) => t("收起左侧面板");

/* ---------- 套件: one UI kit per game ---------- */
export function ProjectsDrawer({
  projects,
  busy,
  creating,
  onCreating,
  form,
  onForm,
  templates,
  themes,
  onCreate,
  onActivate,
  onRename,
  onDuplicate,
  onDelete,
  onMenu,
  onClose,
}: {
  projects: UiProjectCard[];
  busy: boolean;
  creating: boolean;
  onCreating: (v: boolean) => void;
  form: { name: string; gameTag: string; template: string; theme: string };
  onForm: (patch: Partial<{ name: string; gameTag: string; template: string; theme: string }>) => void;
  templates: UiTemplateMeta[];
  themes: UiThemeMeta[];
  onCreate: () => void;
  onActivate: (id: string) => void;
  onRename: (p: UiProjectCard) => void;
  onDuplicate: (id: string) => void;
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
            <Prop label={t("起始模板")}>
              <Select className="fill" label={t("起始模板")} value={form.template} onChange={(v) => onForm({ template: v })}
                options={templates.map((tpl) => ({ value: tpl.id, label: tc(tpl.name) }))} />
            </Prop>
            <Prop label={t("设计主题")}>
              <Select className="fill" label={t("设计主题")} value={form.theme} onChange={(v) => onForm({ theme: v })}
                options={themes.map((th) => ({ value: th.id, label: tc(th.name) }))} />
            </Prop>
            <div className="drawer-row drawer-actions">
              <button type="button" className="btn btn-quiet" onClick={() => onCreating(false)}>{t("取消")}</button>
              <button type="button" className="btn btn-secondary has-icon" disabled={busy} onClick={onCreate}>
                <Check className="i" />{t("创建并切换至此游戏")}
              </button>
            </div>
          </div>
        )}
        <div className="list">
          {projects.map((p) => (
            <div key={p.projectId} className={"row uiv-two-line" + (p.active ? " is-selected" : "")} onContextMenu={(e) => onMenu(e, p)}>
              <button type="button" className="row-main" aria-pressed={p.active} disabled={busy} onClick={() => !p.active && onActivate(p.projectId)}>
                <span className="uiv-swatch" style={{ background: p.bg }}><i style={{ background: p.accent }} /></span>
                <span className="uiv-row-text">
                  <span className="name" title={p.name}>
                    {p.name}
                    {showProjectName && p.studioProjectId && (
                      <> · <span className="proj-row-badge" title={projectNameById(p.studioProjectId)}>{projectNameById(p.studioProjectId)}</span></>
                    )}
                  </span>
                  <span className="sub">{p.gameTag} · {t("{boards} 画板 · {nodes} 节点 · Rev {rev}", { boards: p.artboardCount, nodes: p.totalNodes, rev: String(p.revision) })}</span>
                </span>
              </button>
              <span className="trail">
                <button type="button" className="ibtn cmp" title={t("重命名 / 修改游戏标签")} aria-label={t("重命名 / 修改游戏标签")} onClick={() => onRename(p)}>
                  <Edit3 className="i sm" />
                </button>
                <button type="button" className="ibtn cmp" title={t("复制为新游戏套件")} aria-label={t("复制为新游戏套件")} onClick={() => onDuplicate(p.projectId)}>
                  <Copy className="i sm" />
                </button>
                {projects.length > 1 && (
                  <button type="button" className="ibtn cmp is-danger" title={t("删除此 UI 套件")} aria-label={t("删除此 UI 套件")} onClick={() => onDelete(p.projectId)}>
                    <Trash2 className="i sm" />
                  </button>
                )}
              </span>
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
                      <span className="sub"><span className="num">{ab.width}×{ab.height}</span> · {t("{n} 节点", { n: countTreeNodes(ab.root) })}</span>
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

/* ---------- 图层: the node tree of the selected artboard ---------- */
export function LayersDrawer({
  artboards,
  artboard,
  selectedNodeId,
  collapsed,
  onToggle,
  onSelect,
  onMenu,
  onArtboard,
  onClose,
}: {
  artboards: UiArtboard[];
  artboard: UiArtboard | null;
  selectedNodeId: string | null;
  collapsed: Record<string, boolean>;
  onToggle: (id: string) => void;
  onSelect: (ab: UiArtboard, node: UiNode) => void;
  onMenu: (e: ReactMouseEvent, node: UiNode, ab: UiArtboard) => void;
  onArtboard: (id: string) => void;
  onClose: () => void;
}) {
  const t = useT();
  const rows: ReactNode[] = [];
  const walk = (node: UiNode, ab: UiArtboard, depth: number) => {
    const isSel = selectedNodeId === node.id;
    const hasKids = Boolean(node.children && node.children.length > 0);
    const isCollapsed = Boolean(collapsed[node.id]);
    const isRoot = node.id === ab.root.id;
    rows.push(
      <div key={node.id} className={"row uiv-layer-row" + (isSel ? " is-selected" : "")} data-type={isRoot ? "artboard" : node.type}
        style={{ paddingLeft: depth * 14 }} onContextMenu={(e) => onMenu(e, node, ab)} onClick={() => onSelect(ab, node)}>
        {hasKids ? (
          <button type="button" className="uiv-disc" aria-label={isCollapsed ? t("展开") : t("折叠")} aria-expanded={!isCollapsed}
            onClick={(e) => {
              e.stopPropagation();
              onToggle(node.id);
            }}>
            <ChevronDown className={"i sm" + (isCollapsed ? " is-closed" : "")} />
          </button>
        ) : (
          <span className="uiv-disc" aria-hidden="true" />
        )}
        <button type="button" className="row-main" aria-pressed={isSel}>
          <NodeIcon type={isRoot ? "artboard" : node.type} />
          <span className="name" title={node.name || node.text || node.id}>{isRoot ? ab.name : node.name || node.text || node.id}</span>
        </button>
      </div>,
    );
    if (hasKids && !isCollapsed) for (const ch of node.children ?? []) walk(ch, ab, depth + 1);
  };
  if (artboard) walk(artboard.root, artboard, 0);
  return (
    <>
      <PlateHead title={t("图层")} count={artboard ? formatNumber(countTreeNodes(artboard.root)) : undefined} onClose={onClose} closeLabel={close(t)} />
      {artboards.length > 1 && artboard && (
        <div className="drawer-tools">
          <Select label={t("画板")} value={artboard.id} onChange={onArtboard}
            options={artboards.map((ab) => ({ value: ab.id, label: ab.name }))} />
        </div>
      )}
      <div className="drawer-body uiv-layers">
        {artboard ? <div className="list">{rows}</div> : <p className="drawer-note uiv-none">{t("暂无画板，点击上方「+」或右键画布新建。")}</p>}
      </div>
      <div className="drawer-foot">{t("右键图层可复制、添加子元素或删除；Delete 删除选中")}</div>
    </>
  );
}

/* ---------- 组件: primitives inserted into the selected container ---------- */
export function ComponentsDrawer({
  busy,
  target,
  onAdd,
  onClose,
}: {
  busy: boolean;
  target: string;
  onAdd: (type: QuickNodeType) => void;
  onClose: () => void;
}) {
  const t = useT();
  const items: Array<{ type: QuickNodeType; label: string; hint: string }> = [
    { type: "frame", label: t("毛玻璃面板"), hint: t("纵向自动布局容器") },
    { type: "text", label: t("矢量文本"), hint: t("一行文字，颜色跟随主题") },
    { type: "progress", label: t("状态进度条"), hint: t("血量、护盾、经验") },
    { type: "radial", label: t("6 扇区轮盘"), hint: t("快捷武器 / 道具选择") },
    { type: "slot_grid", label: t("装备网格"), hint: t("背包、快捷栏") },
    { type: "path", label: t("游戏图标"), hint: t("内置矢量图标库") },
  ];
  return (
    <>
      <PlateHead title={t("组件")} count={formatNumber(items.length)} onClose={onClose} closeLabel={close(t)} />
      <div className="drawer-body">
        <p className="drawer-note">{t("插入到「{name}」", { name: target })}</p>
        <div className="cards uiv-prims">
          {items.map((it) => (
            <button key={it.type} type="button" className="card uiv-prim" disabled={busy} onClick={() => onAdd(it.type)}>
              <span className="glyph"><NodeIcon type={it.type} /></span>
              <span className="title">{it.label}</span>
              <span className="meta">{it.hint}</span>
            </button>
          ))}
        </div>
      </div>
      <div className="drawer-foot">{t("选中面板后插入为其子元素，否则插入画板")}</div>
    </>
  );
}

/* ---------- 模板: ready-made pages, appended by default ---------- */
export function TemplatesDrawer({
  templates,
  busy,
  onAppend,
  onReplace,
  onClose,
}: {
  templates: UiTemplateMeta[];
  busy: boolean;
  onAppend: (id: string) => void;
  onReplace: (id: string) => void;
  onClose: () => void;
}) {
  const t = useT();
  return (
    <>
      <PlateHead title={t("模板")} count={formatNumber(templates.length)} onClose={onClose} closeLabel={close(t)} />
      <div className="drawer-body">
        <p className="drawer-note">{t("现成页面模板（默认追加，不覆盖）")}</p>
        {templates.map((tpl) => (
          <div key={tpl.id} className="drawer-block">
            <div className="drawer-row uiv-tpl-head">
              <LayoutTemplate className="i sm" />
              <span className="drawer-card-title trunc" title={tc(tpl.name)}>{tc(tpl.name)}</span>
              <span className="tag">{t("{n} 页", { n: tpl.artboardCount })}</span>
            </div>
            <p className="drawer-note">{tc(tpl.desc)}</p>
            <div className="drawer-row drawer-actions">
              <button type="button" className="btn btn-quiet" disabled={busy} title={t("用该模板清空并替换当前界面稿所有画板")} onClick={() => onReplace(tpl.id)}>
                {t("整套替换")}
              </button>
              <button type="button" className="btn btn-secondary has-icon" disabled={busy} onClick={() => onAppend(tpl.id)}>
                <Plus className="i" />{t("追加为新画板")}
              </button>
            </div>
          </div>
        ))}
      </div>
    </>
  );
}

/* ---------- 样式: the kit's theme and design tokens ---------- */
export function StylesDrawer({
  themes,
  themeId,
  tokens,
  busy,
  onTheme,
  onToken,
  onClose,
}: {
  themes: UiThemeMeta[];
  themeId?: string;
  tokens: Record<string, string | number>;
  busy: boolean;
  onTheme: (id: string) => void;
  onToken: (key: string, value: string) => void;
  onClose: () => void;
}) {
  const t = useT();
  const colorTokenKeys = ["bg", "surface", "accent", "text", "textMuted", "success", "warning", "danger", "info"];
  return (
    <>
      <PlateHead title={t("样式")} onClose={onClose} closeLabel={close(t)} />
      <div className="drawer-body">
        <div className="drawer-block-title">{t("全局设计系统（同步所有画板）")}</div>
        <div className="list">
          {themes.map((th) => {
            const on = themeId === th.id;
            return (
              <div key={th.id} className={"row uiv-two-line" + (on ? " is-selected" : "")}>
                <button type="button" className="row-main" aria-pressed={on} disabled={busy} onClick={() => onTheme(th.id)}>
                  <span className="uiv-swatch" style={{ background: String(th.tokens.bg ?? "#0C1016") }}><i style={{ background: String(th.tokens.accent ?? "#E8DFC8") }} /></span>
                  <span className="uiv-row-text">
                    <span className="name">{tc(th.name)}</span>
                    <span className="sub" title={tc(th.desc)}>{tc(th.desc)}</span>
                  </span>
                </button>
              </div>
            );
          })}
        </div>
        <div className="drawer-block-title">{t("Design Tokens 实时变量")}</div>
        <div className="uiv-tokens">
          {colorTokenKeys.map((k) => {
            const raw = String(tokens[k] ?? "#ffffff");
            const isHex = raw.startsWith("#") && raw.length === 7;
            return (
              <Prop key={k} label={<code className="mono">${k}</code>}>
                {isHex ? (
                  <label className="uiv-color">
                    <input type="color" value={raw} aria-label={`$${k}`} onChange={(e) => onToken(k, e.target.value)} />
                    <span className="uiv-color-chip" style={{ background: raw }} />
                    <span className="num">{raw.toUpperCase()}</span>
                  </label>
                ) : (
                  <span className="num uiv-token-raw trunc" title={raw}>{raw}</span>
                )}
              </Prop>
            );
          })}
        </div>
      </div>
    </>
  );
}
