import type { ReactNode } from "react";
import {
  Copy, Edit3, FolderKanban, PackageCheck, PanelRightOpen, SlidersHorizontal, Trash2, X,
} from "lucide-react";
import { formatNumber, tRich, useT } from "../i18n";
import { Prop, Section, Select } from "../shell/Plate";
import NumField from "../shell/NumField";
import { NodeIcon } from "./UiDrawers";
import type { EngineFormat, UiArtboard, UiDocument, UiNode } from "./model";
import { LicenceNoticeLine } from "../LicenceNoticeLine";

type Sections = { collapsed: (id: string) => boolean; set: (id: string, collapsed: boolean) => void; toggle: (id: string) => void };
type Patch = Record<string, unknown>;

const ENGINE_LABELS: Record<EngineFormat, string> = { ue5: "UE5 UMG", unity: "Unity", godot: "Godot" };

function TextField({ label, value, onChange, autoFocus }: { label: string; value: string; onChange: (v: string) => void; autoFocus?: boolean }) {
  return (
    <label className="input fill">
      <input type="text" aria-label={label} value={value} autoFocus={autoFocus} onChange={(e) => onChange(e.target.value)} />
    </label>
  );
}

/**
 * Docked inspector of the UI vector workshop (SPEC §3, §7): the selected element (kit, artboard or node) with
 * collapsible sections on one 72 px label column, and 交付 to the chosen engine, the screen's one primary action,
 * in the footer. With `strip` it is a 44 px column; its first button opens the full inspector.
 */
export default function UiInspector({
  sections,
  strip,
  forced,
  onExpand,
  onCollapse,
  doc,
  artboard,
  node,
  isRoot,
  icons,
  busy,
  onArtboard,
  onNode,
  onRenameProject,
  onDuplicate,
  onDelete,
  engine,
  onEngine,
  onDeliver,
}: {
  sections: Sections;
  strip: boolean;
  forced: boolean;
  onExpand: (section?: string) => void;
  onCollapse: () => void;
  doc: UiDocument | null;
  artboard: UiArtboard | null;
  node: UiNode | null;
  isRoot: boolean;
  icons: Record<string, string>;
  busy: boolean;
  onArtboard: (patch: Patch) => void;
  onNode: (patch: Patch) => void;
  onRenameProject: () => void;
  onDuplicate: () => void;
  onDelete: () => void;
  engine: EngineFormat;
  onEngine: (e: EngineFormat) => void;
  onDeliver: () => void;
}) {
  const t = useT();
  const typeLabel = (type: UiNode["type"]): string => ({
    frame: t("面板"),
    text: t("文本"),
    progress: t("进度条"),
    radial: t("轮盘"),
    slot_grid: t("网格"),
    path: t("图标"),
    rect: t("矩形"),
    ellipse: t("椭圆"),
  })[type] ?? type;

  if (strip) {
    const icons2: Array<{ id: string; icon: ReactNode; label: string }> = [
      { id: "element", icon: <SlidersHorizontal className="i" />, label: t("属性") },
      { id: "deliver", icon: <PackageCheck className="i" />, label: t("交付") },
    ];
    return (
      <aside className="plate insp is-strip uiv-insp" aria-label={t("检查器")}>
        <button type="button" className="rail-item" title={t("属性面板")} aria-label={t("属性面板")} onClick={() => onExpand()}>
          <PanelRightOpen className="i" />
        </button>
        <span className="rail-sep" aria-hidden="true" />
        {icons2.map((s) => (
          <button key={s.id} type="button" className="rail-item" aria-label={s.label} onClick={() => onExpand(s.id)}>
            {s.icon}
            <span className="tooltip" aria-hidden="true">{s.label}</span>
          </button>
        ))}
      </aside>
    );
  }

  const kind = !node ? "project" : isRoot ? "artboard" : "node";
  const title = kind === "project" ? doc?.name ?? t("UI 矢量工坊") : kind === "artboard" ? artboard?.name ?? "" : node?.name || node?.id || "";
  const sub =
    kind === "project"
      ? t("界面稿概览")
      : kind === "artboard" && artboard
        ? `${t("画板")} · ${artboard.width}×${artboard.height}`
        : node
          ? typeLabel(node.type)
          : "";
  const set = (id: string) => ({ collapsed: sections.collapsed(id), onToggle: () => sections.toggle(id) });

  return (
    <aside className="plate insp uiv-insp" aria-label={t("检查器")}>
      <div className="uiv-insp-obj">
        <span className="glyph">
          {kind === "project" ? <FolderKanban className="i" /> : <NodeIcon type={kind === "artboard" ? "artboard" : node!.type} />}
        </span>
        <span className="uiv-insp-text">
          <span className="t" title={title}>{title}</span>
          <span className="s">{sub}</span>
        </span>
        {kind !== "project" && (
          <span className="btn-group">
            <button type="button" className="ibtn cmp" disabled={busy} title={kind === "artboard" ? t("复制画板") : t("复制节点")}
              aria-label={kind === "artboard" ? t("复制画板") : t("复制节点")} onClick={onDuplicate}>
              <Copy className="i sm" />
            </button>
            <button type="button" className="ibtn cmp is-danger" disabled={busy} title={kind === "artboard" ? t("删除画板") : t("删除节点")}
              aria-label={kind === "artboard" ? t("删除画板") : t("删除节点")} onClick={onDelete}>
              <Trash2 className="i sm" />
            </button>
          </span>
        )}
        {forced && (
          <button type="button" className="ibtn cmp" aria-label={t("关闭属性面板")} title={t("关闭属性面板")} onClick={onCollapse}>
            <X className="i sm" />
          </button>
        )}
      </div>
      <div className="scroll insp-scroll" key={node?.id ?? "none"}>
        {kind === "project" && doc && (
          <>
            <Section id="project" title={t("当前游戏 UI 套件")} {...set("project")}>
              <Prop label={t("名称")}><span className="uiv-val trunc" title={doc.name}>{doc.name}</span></Prop>
              <Prop label={t("游戏")}><span className="uiv-val trunc">{doc.gameTag || t("默认游戏")}</span></Prop>
              <Prop label={t("画板数")}><span className="uiv-val num">{formatNumber(doc.artboards.length)}</span></Prop>
              <Prop label={t("版本")}><span className="uiv-val num">Rev {doc.revision ?? 1}</span></Prop>
              <div className="uiv-row-actions">
                <button type="button" className="btn btn-quiet has-icon" onClick={onRenameProject}>
                  <Edit3 className="i sm" />{t("编辑名称与游戏标签")}
                </button>
              </div>
            </Section>
            <Section id="keys" title={t("快捷操作")} {...set("keys")}>
              <ul className="uiv-keys">
                <li>{tRich("双击画板单独放大查看，双击空白或 <k>{key}</k> 返回", { key: "Esc", k: (s) => <span className="kbd">{s}</span> })}</li>
                <li>{t("拖动画板标题移动位置，双击标题重命名")}</li>
                <li>{tRich("<k>{undo}</k> / <k>{redo}</k> 撤销与重做", { undo: "Ctrl+Z", redo: "Ctrl+Y", k: (s) => <span className="kbd">{s}</span> })}</li>
                <li>{tRich("右键画板或节点唤出菜单，<k>{key}</k> 删除", { key: "Delete", k: (s) => <span className="kbd">{s}</span> })}</li>
              </ul>
            </Section>
          </>
        )}

        {kind === "artboard" && artboard && (
          <Section id="artboard" first title={t("画板尺寸与实景衬底")} {...set("artboard")}>
            <Prop label={t("标题")}>
              <TextField label={t("画板标题")} value={artboard.name} onChange={(v) => onArtboard({ name: v })} />
            </Prop>
            <Prop label={t("尺寸")}>
              <div className="vec uiv-vec2">
                <NumField label={t("宽 (px)")} unit="px" min={200} max={3840} value={artboard.width} onChange={(v) => onArtboard({ width: v })} />
                <NumField label={t("高 (px)")} unit="px" min={120} max={2160} value={artboard.height} onChange={(v) => onArtboard({ height: v })} />
              </div>
            </Prop>
            <Prop label={t("衬底")}>
              <Select className="fill" label={t("预览背景衬底")} value={artboard.backdrop || "dark_scene"} onChange={(v) => onArtboard({ backdrop: v })}
                options={[
                  { value: "factory", label: t("废厂实景渐变（毛玻璃预览）") },
                  { value: "dark_scene", label: t("深蓝战术场景") },
                  { value: "void", label: t("纯黑底") },
                ]} />
            </Prop>
          </Section>
        )}

        {kind === "node" && node && (
          <>
            <Section id="identity" title={t("节点标识")} {...set("identity")}>
              <Prop label={t("名称")}>
                <TextField label={t("名称")} value={node.name ?? ""} onChange={(v) => onNode({ name: v })} />
              </Prop>
              <Prop label="ID"><span className="uiv-val num trunc" title={node.id}>{node.id}</span></Prop>
            </Section>

            {node.type === "frame" && (
              <Section id="frame" title={t("Auto-Layout & 毛玻璃")} {...set("frame")}>
                <Prop label={t("方向")}>
                  <Select className="fill" label={t("排列方向")} value={node.layout ?? "vertical"} onChange={(v) => onNode({ layout: v })}
                    options={[
                      { value: "vertical", label: t("纵向 Vertical") },
                      { value: "horizontal", label: t("横向 Horizontal") },
                      { value: "absolute", label: t("自由 Absolute") },
                    ]} />
                </Prop>
                <Prop label={t("间距")}>
                  <NumField label={t("间距 Gap")} unit="px" min={0} max={256} value={node.gap ?? 0} onChange={(v) => onNode({ gap: v })} />
                </Prop>
                <Prop label={t("模糊")}>
                  <NumField label={t("毛玻璃 Blur")} unit="px" min={0} max={32} value={node.blur ?? 0} onChange={(v) => onNode({ blur: v })} />
                </Prop>
                <Prop label={t("填充")}>
                  <Select className="fill" label={t("填充 Token")} value={node.fill ?? "transparent"} onChange={(v) => onNode({ fill: v })}
                    options={[
                      { value: "transparent", label: t("透明") },
                      { value: "$glass", label: t("$glass 毛玻璃") },
                      { value: "$surface", label: t("$surface 面板") },
                      { value: "$surfaceAlt", label: t("$surfaceAlt 强调面") },
                      { value: "$accent", label: t("$accent 主高亮") },
                      { value: "$accentSoft", label: t("$accentSoft 柔高亮") },
                    ]} />
                </Prop>
              </Section>
            )}

            {node.type === "text" && (
              <Section id="text" title={t("矢量排版")} {...set("text")}>
                <Prop label={t("内容")}>
                  <TextField label={t("文字内容")} value={node.text ?? ""} onChange={(v) => onNode({ text: v })} />
                </Prop>
                <Prop label={t("字号")}>
                  <NumField label={t("字号 (px)")} unit="px" min={8} max={48} value={node.fontSize ?? 12} onChange={(v) => onNode({ fontSize: v })} />
                </Prop>
                <Prop label={t("颜色")}>
                  <Select className="fill" label={t("颜色 Token")} value={node.color ?? "$text"} onChange={(v) => onNode({ color: v })}
                    options={[
                      { value: "$text", label: t("$text 主文字") },
                      { value: "$textMuted", label: t("$textMuted 副文字") },
                      { value: "$accent", label: t("$accent 高亮") },
                      { value: "$accentText", label: t("$accentText 反色") },
                      { value: "$success", label: t("$success 绿色") },
                      { value: "$warning", label: t("$warning 警告") },
                      { value: "$danger", label: t("$danger 危险") },
                    ]} />
                </Prop>
              </Section>
            )}

            {node.type === "progress" && (
              <Section id="progress" title={t("数值进度条")} {...set("progress")}>
                <Prop label={t("标签")}>
                  <TextField label={t("标签")} value={node.label ?? ""} onChange={(v) => onNode({ label: v })} />
                </Prop>
                <Prop label={t("当前值")}>
                  <input type="range" min={0} max={node.max ?? 100} value={node.value ?? 50}
                    aria-label={t("当前值 ({value} / {max})", { value: node.value ?? 0, max: node.max ?? 100 })}
                    style={{ ["--fill" as string]: `${((node.value ?? 50) / Math.max(1, node.max ?? 100)) * 100}%` }}
                    onChange={(e) => onNode({ value: Number(e.target.value) })} />
                  <span className="readval">{node.value ?? 0} / {node.max ?? 100}</span>
                </Prop>
              </Section>
            )}

            {node.type === "radial" && (
              <Section id="radial" title={t("极坐标矢量轮盘")} {...set("radial")}>
                <Prop label={t("中心标题")}>
                  <TextField label={t("中心标题")} value={node.centerTitle ?? ""} onChange={(v) => onNode({ centerTitle: v })} />
                </Prop>
                <Prop label={t("副标题")}>
                  <TextField label={t("中心副标题")} value={node.centerSubtitle ?? ""} onChange={(v) => onNode({ centerSubtitle: v })} />
                </Prop>
                <Prop label={t("激活扇区")}>
                  <Select className="fill" label={t("当前激活扇区")} value={String(node.activeIndex ?? 0)} onChange={(v) => onNode({ activeIndex: Number(v) })}
                    options={(node.slices ?? []).map((sl, i) => ({ value: String(i), label: `#${i + 1} · ${sl.label}` }))} />
                </Prop>
              </Section>
            )}

            {node.type === "slot_grid" && (
              <Section id="grid" title={t("装备/背包网格参数")} {...set("grid")}>
                <Prop label={t("列数")}>
                  <NumField label={t("列数")} min={1} max={12} value={node.columns ?? 4} onChange={(v) => onNode({ columns: v })} />
                </Prop>
                <Prop label={t("行数")}>
                  <NumField label={t("行数")} min={1} max={10} value={node.rows ?? 1} onChange={(v) => onNode({ rows: v })} />
                </Prop>
              </Section>
            )}

            {node.type === "path" && (
              <Section id="icon" title={t("游戏矢量图标")} count={formatNumber(Object.keys(icons).length)} {...set("icon")}>
                <div className="uiv-icons" role="radiogroup" aria-label={t("游戏矢量图标")}>
                  {Object.entries(icons).map(([name, d]) => {
                    const on = node.icon === name;
                    return (
                      <button key={name} type="button" role="radio" aria-checked={on} title={name} aria-label={name}
                        className={"uiv-icon" + (on ? " is-active" : "")} onClick={() => onNode({ icon: name })}>
                        <svg viewBox="0 0 24 24" aria-hidden="true"><path d={d} /></svg>
                      </button>
                    );
                  })}
                </div>
              </Section>
            )}
          </>
        )}

        <Section id="deliver" title={t("交付")} summary={ENGINE_LABELS[engine]} {...set("deliver")}>
          <Prop label={t("引擎")}>
            <div className="seg shrink" role="radiogroup" aria-label={t("交付引擎")}>
              {(Object.keys(ENGINE_LABELS) as EngineFormat[]).map((e) => (
                <button key={e} type="button" role="radio" aria-checked={engine === e} className={engine === e ? "is-active" : undefined}
                  title={ENGINE_LABELS[e]} onClick={() => onEngine(e)}>
                  <span className="lbl">{ENGINE_LABELS[e]}</span>
                </button>
              ))}
            </div>
          </Prop>
          <p className="section-note">
            {engine === "ue5" ? t("导出虚幻引擎 5 UMG Python 自动建树脚本")
              : engine === "unity" ? t("导出 Unity UI Toolkit (UXML + USS)")
              : t("导出 Godot 4 场景 (.tscn)")}
            {artboard ? ` · ${t("当前画板：{name}", { name: artboard.name })}` : ""}
          </p>
          <LicenceNoticeLine />
        </Section>
      </div>
      <div className="plate-foot">
        <button type="button" className="btn btn-primary has-icon" disabled={busy || !doc} onClick={onDeliver}
          title={t("交付到 {engine}", { engine: ENGINE_LABELS[engine] })}>
          <PackageCheck className="i" />{t("交付")}
        </button>
      </div>
    </aside>
  );
}


