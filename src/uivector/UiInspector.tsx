import { type ReactNode } from "react";
import { Boxes, ChevronRight, Component, Copy, Edit3, FolderKanban, Gamepad2, Group, PackageCheck, PanelRightOpen, RotateCcw, SlidersHorizontal, Trash2, Ungroup, X } from "lucide-react";
import { formatNumber, tRich, useT } from "../i18n";
import { Words } from "../shell/FormatFields";
import { Prop, Section } from "../shell/Plate";
import { NodeIcon } from "./UiDrawers";
import UiFields, { FieldProvider, FocusFields, type FieldContext } from "./UiFields";
import { contentOf, differing, InstanceContent, Items, Translations, VectorKind, type Parts } from "./UiContent";
import { fieldLabel, kindLabel, kindOf, placeLabel, stateLabel } from "./labels";
import { ENGINES, fieldsOf, type UiArtboard, type UiComponent, type UiDocument, type UiEngine, type UiFields as Specs, type UiFinding, type UiFormat, type UiNode } from "./model";
import { firstValue } from "./parts";
import { pathTo, type Place, type Subject } from "./places";

type Sections = { collapsed: (id: string) => boolean; set: (id: string, collapsed: boolean) => void; toggle: (id: string) => void };
type Fields = Record<string, unknown>;

/** Where a field stands in the inspector; what is not named here belongs to the content of the node. */
const PLACES = {
  layout: ["layout", "columns", "gap", "padding", "justify", "align", "wrap", "scroll"],
  look: ["fill", "stroke", "radius", "shadow", "blur", "clip", "ink", "opacity", "turn"],
  size: ["width", "height", "share", "min", "max", "place", "hidden"],
  focus: ["focus"],
};
/** Not to be changed on a node that is there, or shown in a way of its own. */
const APART = ["id", "type", "role", "children", "name", "states", "change", "set", "items", "key", "icon", "view", "paths"];
const BOARD = ["width", "height", "also", "backdrop", "safe", "target", "focus"];

/** Fields the format only takes together with another one, so that a person can change them one by one. */
const FOLLOWS: Record<string, (value: any, node: UiNode, measured: FieldContext["measured"]) => Fields> = {
  // As many columns as make it about square, until the person says otherwise.
  layout: (value, node) => (value === "grid" && !node.columns ? { columns: Math.max(1, Math.ceil(Math.sqrt((node.children ?? node.items ?? []).length))) } : {}),
  fit: (value, node) => (value === "slice" ? { slice: node.slice ?? 0 } : { slice: null }),
  wrap: (value, node, measured) => (node.type !== "text" ? {} : value
    ? { ...(node.width === "hug" && !node.max?.[0] ? { width: measured("width") } : {}), ...(node.overflow === "ellipsis" && !node.lines ? { lines: 1 } : {}) } : { lines: null }),
  overflow: (value, node) => (value === "ellipsis" && node.wrap && !node.lines ? { lines: 1 } : {}),
  range: (value: [number, number], node) => ({ value: Math.max(value[0], Math.min(value[1], node.value!)) }),
};

/** Whether a field can say something on this node where it is now. */
function applies(name: string, node: UiNode, parent?: UiNode): boolean {
  const flow = node.layout === "row" || node.layout === "column" || node.layout === "grid";
  if (name === "gap" || name === "justify" || (name === "align" && node.type !== "text")) return flow;
  if (name === "wrap") return node.type === "text" || node.layout === "row";
  if (name === "columns") return node.layout === "grid";
  if (name === "lines") return !!node.wrap;
  if (name === "scroll") return !!node.layout;
  if (name === "place") return parent?.layout === "stack" || parent?.layout === "grid";
  if (name === "share") return node[parent?.layout === "row" ? "width" : "height"] === "fill" && (parent?.layout === "row" || parent?.layout === "column");
  return true;
}
const only = (specs: Specs, names: string[]): Specs => Object.fromEntries(names.filter((name) => specs[name]).map((name) => [name, specs[name]]));
const without = (specs: Specs, names: string[]): Specs => Object.fromEntries(Object.entries(specs).filter(([name]) => !names.includes(name)));

export interface InspectorProps {
  sections: Sections;
  strip: boolean;
  forced: boolean;
  onExpand: (section?: string) => void;
  onCollapse: () => void;
  doc: UiDocument | null;
  artboard: UiArtboard | null;
  /** The thing that is selected; the artboard when it is its root. */
  subject: Subject | null;
  /** Everything that is selected. */
  selected: string[];
  isRoot: boolean;
  busy: boolean;
  fields: FieldContext | null;
  parts: Parts | null;
  /** The component that is edited in place, and where it is used. */
  opened: { component: UiComponent; uses: number } | null;
  /** The control that is shown in a state, and which. */
  state: { control: string; state: string } | null;
  onState: (state: { control: string; state: string } | null) => void;
  item: number | null;
  onItem: (item: number | null) => void;
  onItems: (list: Subject, order: number[], open: number | null) => void;
  locale?: string;
  translate: Omit<Parameters<typeof Translations>[0], "subject" | "document" | "locale" | "said">;
  findings: UiFinding[];
  /** The canvas shows where the focus goes. */
  showsFocus: boolean;
  onFocusView: () => void;
  onChange: (subject: Subject, fields: Fields) => void;
  boardSaid: Record<string, string>;
  onArtboard: (fields: Fields) => void;
  onSelect: (id: string) => void;
  onOpenComponent: (id: string) => void;
  onLeaveComponent: () => void;
  onMake: () => void;
  onDetach: () => void;
  onGroup: () => void;
  onRenameProject: () => void;
  onDuplicate: () => void;
  onDelete: () => void;
  engine: UiEngine;
  onEngine: (e: UiEngine) => void;
  onDeliver: () => void;
}

/**
 * Docked inspector of the UI vector workshop (SPEC §3, §7): the selected element (kit, artboard or node) with
 * collapsible sections on one 72 px label column, and 交付 to the chosen engine, the screen's one primary action,
 * in the footer. With `strip` it is a 44 px column; its first button opens the full inspector.
 */
export default function UiInspector(props: InspectorProps) {
  const {
    sections, strip, forced, onExpand, onCollapse, doc, artboard, subject, selected, isRoot, busy, fields, parts, opened, state, onState, item, onItem, onItems, locale, translate, findings, showsFocus, onFocusView,
    onChange, boardSaid, onArtboard, onSelect, onOpenComponent, onLeaveComponent, onMake, onDetach, onGroup, onRenameProject, onDuplicate, onDelete, engine, onEngine, onDeliver,
  } = props;
  const t = useT();

  if (strip) {
    const icons: Array<{ id: string; icon: ReactNode; label: string }> = [
      { id: "content", icon: <SlidersHorizontal className="i" />, label: t("属性") },
      { id: "deliver", icon: <PackageCheck className="i" />, label: t("交付") },
    ];
    return (
      <aside className="plate insp is-strip uiv-insp" aria-label={t("检查器")}>
        <button type="button" className="rail-item" title={t("属性面板")} aria-label={t("属性面板")} onClick={() => onExpand()}>
          <PanelRightOpen className="i" />
        </button>
        <span className="rail-sep" aria-hidden="true" />
        {icons.map((s) => (
          <button key={s.id} type="button" className="rail-item" aria-label={s.label} onClick={() => onExpand(s.id)}>
            {s.icon}
            <span className="tooltip" aria-hidden="true">{s.label}</span>
          </button>
        ))}
      </aside>
    );
  }

  const several = selected.length > 1;
  const kind = several ? "several" : !subject ? "project" : isRoot ? "artboard" : "node";
  const place = subject?.place, node = subject?.node;
  const title = { several: t("{n} 个节点", { n: selected.length }), project: doc?.name ?? t("UI 矢量工坊"), artboard: artboard?.name ?? "", node: place ? placeLabel(place) : "" }[kind];
  const uses = place && place.kind !== "node" ? place.component : undefined;
  const sub = kind === "project" ? t("界面稿概览") : kind === "artboard" ? `${t("画板")} · ${artboard!.width}×${artboard!.height}` : kind === "several" ? t("一起移动、编组或删除")
    : place!.kind === "repeat" ? kindLabel("repeat") : uses ? `${kindLabel("use")} · ${uses.name}` : kindLabel(kindOf(node!));
  /** A part that has something to say about a refused change is open. */
  const set = (id: string, words: Fields = {}) => ({ collapsed: sections.collapsed(id) && !Object.keys(words).length, onToggle: () => sections.toggle(id) });
  const structural = !!subject?.own;

  const specs = node && fields ? fieldsOf(fields.format, node) : {};
  const parent = place?.parent?.node;
  // Where nothing is written but what an instance has different, taking a field away means going without it.
  const setField = (name: string, value: unknown) => onChange(subject!, { [name]: value ?? null, ...(FOLLOWS[name]?.(value, node!, fields!.measured) ?? {}) });
  const said = subject && parts ? parts.said(subject) : {};
  const differs = subject ? differing(subject, onChange) : undefined, backTo = t("「{name}」改回原来的", { name: t("焦点") });
  const inside = (names: string[]) => Object.fromEntries(Object.entries(said).filter(([path]) => names.includes(path.split(/[.[]/)[0])));
  const part = (id: string, label: string, some: Specs) => {
    const shown = Object.fromEntries(Object.entries(some).filter(([name]) => node![name] !== undefined || applies(name, node!, parent)));
    if (parent?.layout === "grid" && shown.place) shown.place = { ...shown.place, fields: only(shown.place.fields!, ["x", "y"]) };
    return Object.keys(shown).length > 0 && (
      <Section id={id} title={label} {...set(id, inside(Object.keys(shown)))}>
        <UiFields owner={node!.type} specs={shown} values={node!} said={inside(Object.keys(shown))} onChange={setField} addable={(name) => applies(name, node!, parent)} differs={differs} />
      </Section>
    );
  };
  const placed = Object.values(PLACES).flat();
  const content = without(specs, [...placed, ...APART, ...(place?.kind === "repeat" ? ["component"] : uses ? contentOf(node!, true) : [])]);
  const known = [...placed, ...APART, ...Object.keys(content)];
  const loose = Object.entries(said).filter(([path]) => !known.includes(path.split(/[.[]/)[0]) || ["name", "set", "items", "children"].includes(path.split(/[.[]/)[0]));

  // The states of the control that is selected, or of the one around what is selected.
  const control = kind === "node" ? pathTo(place).reverse().find((one) => one.node.type === "control") : undefined;
  const states = control && fields ? fields.format.states[control.node.role!] : [];
  const shownState = state && control?.id === state.control ? state.state : null;

  return (
    <aside className="plate insp uiv-insp" aria-label={t("检查器")}>
      <div className="uiv-insp-obj">
        <span className="glyph">
          {kind === "project" ? <FolderKanban className="i" /> : kind === "several" ? <Boxes className="i" /> : <NodeIcon type={kind === "artboard" ? "artboard" : place!.kind === "node" ? kindOf(node!) : place!.kind === "repeat" ? "repeat" : "use"} />}
        </span>
        <span className="uiv-insp-text">
          <span className="t" title={title}>{title}</span>
          <span className="s">{sub}</span>
        </span>
        {kind !== "project" && (
          <span className="btn-group">
            {kind === "several" && <Tool label={t("编组")} busy={busy} onClick={onGroup}><Group className="i sm" /></Tool>}
            {(kind === "several" || (kind === "node" && structural && place!.kind === "node")) && <Tool label={t("做成组件")} busy={busy} onClick={onMake}><Component className="i sm" /></Tool>}
            {(kind !== "node" || structural || place!.kind === "item") && <>
              <Tool label={kind === "artboard" ? t("复制画板") : t("复制节点")} busy={busy} onClick={onDuplicate}><Copy className="i sm" /></Tool>
              <Tool label={kind === "artboard" ? t("删除画板") : t("删除节点")} busy={busy} danger onClick={onDelete}><Trash2 className="i sm" /></Tool>
            </>}
          </span>
        )}
        {forced && (
          <button type="button" className="ibtn cmp" aria-label={t("关闭属性面板")} title={t("关闭属性面板")} onClick={onCollapse}>
            <X className="i sm" />
          </button>
        )}
      </div>
      {kind === "node" && <Crumbs path={pathTo(place).slice(0, -1)} board={artboard!} onSelect={onSelect} />}
      {opened && (
        <div className="uiv-banner is-open" role="status">
          <span>{t("正在改组件「{name}」，用到它的 {n} 处一起变", { name: opened.component.name, n: opened.uses })}</span>
          <button type="button" className="btn btn-secondary" onClick={onLeaveComponent}>{t("完成")}</button>
        </div>
      )}
      {kind === "node" && !opened && subject!.instance && place!.kind !== "repeat" && (
        <div className="uiv-banner">
          <span>{t("组件「{name}」的一个实例，这里的改动只影响它", { name: subject!.instance.name })}</span>
          <span className="uiv-banner-acts">
            <button type="button" className="btn btn-secondary" onClick={() => onOpenComponent(subject!.id)}>{t("编辑组件")}</button>
            {structural && <button type="button" className="btn btn-quiet has-icon" title={t("变成这张画板自己的节点，以后不再跟着组件变")} onClick={onDetach}><Ungroup className="i sm" />{t("拆开")}</button>}
          </span>
        </div>
      )}
      {states.length > 0 && (
        <div className="uiv-states" role="radiogroup" aria-label={t("显示哪个状态")}>
          {[null, ...states].map((name) => (
            <button key={name ?? ""} type="button" role="radio" aria-checked={shownState === name} className={shownState === name ? "is-active" : undefined}
              onClick={() => onState(name ? { control: control!.id, state: name } : null)}>
              {name ? stateLabel(name) : t("平常")}{name && control!.node.states?.[name] && <i className="uiv-has" aria-label={t("有自己的样子")} />}
            </button>
          ))}
        </div>
      )}
      <div className="scroll insp-scroll" key={`${artboard?.id} ${selected.join(" ")} ${shownState} ${opened?.component.id}`}>
        {kind === "project" && doc && (
          <>
            <Section id="project" title={t("当前游戏 UI 套件")} {...set("project")}>
              <Prop label={t("名称")}><span className="uiv-val trunc" title={doc.name}>{doc.name}</span></Prop>
              <Prop label={t("游戏")}><span className="uiv-val trunc">{doc.gameTag || "—"}</span></Prop>
              <Prop label={t("画板数")}><span className="uiv-val num">{formatNumber(doc.artboards.length)}</span></Prop>
              <Prop label={t("版本")}><span className="uiv-val num">Rev {doc.revision}</span></Prop>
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

        {kind === "several" && <p className="section-note uiv-note">{t("按住 Shift 点选增减；{key} 编组。改属性时只选一个", { key: "Ctrl+G" })}</p>}

        {doc && fields && parts && artboard && subject && !several && (
          <FieldProvider value={fields}>
            {findings.length > 0 && (
              <ul className="uiv-found" aria-label={t("检查发现")}>
                {findings.map((one, i) => <li key={i} className={one.level === "failed" ? "is-bad" : undefined}>{one.message}</li>)}
              </ul>
            )}
            {loose.map(([path, words]) => <p key={path} className="ff-said uiv-note" role="alert">{words}</p>)}
            {isRoot && (
              <Section id="artboard" first title={t("画板")} {...set("artboard")}>
                <Name label={t("画板标题")} value={artboard.name} onChange={(name) => name && onArtboard({ name })} />
                <UiFields owner="artboard" specs={only(fields.format.artboard, BOARD)} values={artboard as unknown as Fields} said={boardSaid}
                  onChange={(name, value) => onArtboard({ [name]: value ?? null })} />
              </Section>
            )}
            {!isRoot && shownState && control ? <StateFields key={shownState} control={control} state={shownState} subject={subject} parts={parts} onChange={onChange} /> : (
              <>
                {!isRoot && uses && place!.kind !== "repeat" && (
                  <Section id="instance" title={opened ? t("组件自带的内容") : t("内容")} {...set("instance")}>
                    {opened && <p className="section-note">{t("没有另外写内容的实例用这里的；画布上看到的是选中这一处自己的")}</p>}
                    <InstanceContent id={subject.id} parts={parts} />
                  </Section>
                )}
                {place!.kind === "repeat" && (
                  <Section id="items" title={t("每一项")} count={formatNumber(node!.items!.length)} {...set("items")}
                    actions={<button type="button" className="btn btn-quiet" onClick={() => onOpenComponent(`${subject.id}/0`)}>{t("编辑组件")}</button>}>
                    <Items list={subject} parts={parts} open={item} onOpen={onItem} onOrder={(order, open) => onItems(subject, order, open)} />
                  </Section>
                )}
                {!isRoot && (
                  <Section id="content" title={kindLabel(kindOf(node!))} {...set("content", inside(Object.keys(content)))}>
                    {structural && <Name label={t("名称")} value={node!.name ?? ""} onChange={(name) => onChange(subject, { name: name || null })} />}
                    <Prop label="ID"><span className="uiv-val num trunc" title={subject.id}>{subject.id}</span></Prop>
                    <UiFields owner={node!.type} specs={content} values={node!} said={inside(Object.keys(content))} onChange={setField} addable={(name) => applies(name, node!, parent)} differs={differs} />
                    {node!.type === "vector" && <VectorKind subject={subject} parts={parts} />}
                    {(node!.text !== undefined || node!.placeholder !== undefined) && <Translations subject={subject} document={doc} locale={locale} said={said.key} {...translate} />}
                  </Section>
                )}
                {part("layout", t("排列"), only(specs, PLACES.layout))}
                {part("look", t("外观"), only(specs, PLACES.look))}
                {!isRoot && part("size", t("大小与位置"), only(specs, PLACES.size))}
                {!isRoot && specs.focus && node!.role !== "progress" && (
                  <Section id="focus" title={t("焦点")} count={node!.focus && formatNumber(Object.keys(node!.focus).length)} {...set("focus", inside(PLACES.focus))} actions={(
                    <>
                      {differs?.has("focus") && <button type="button" className="ibtn cmp ff-back" title={backTo} aria-label={backTo} onClick={() => differs.reset("focus")}><RotateCcw className="i sm" /></button>}
                      <button type="button" className={"ibtn cmp" + (showsFocus ? " is-on" : "")} aria-pressed={showsFocus} title={t("在画布上显示走向")} aria-label={t("在画布上显示走向")} onClick={onFocusView}><Gamepad2 className="i sm" /></button>
                    </>
                  )}>
                    <FocusFields ways={Object.keys(specs.focus.fields!)} value={node!.focus} said={inside(PLACES.focus)} onChange={(focus) => setField("focus", focus)} />
                  </Section>
                )}
                {node!.type === "control" && states.length > 0 && part("change", fieldLabel("control", "change"), only(specs, ["change"]))}
              </>
            )}
          </FieldProvider>
        )}

        <Section id="deliver" title={t("交付")} summary={ENGINES[engine]} {...set("deliver")}>
          <Prop label={t("引擎")}>
            <div className="seg shrink" role="radiogroup" aria-label={t("交付引擎")}>
              {(Object.keys(ENGINES) as UiEngine[]).map((e) => (
                <button key={e} type="button" role="radio" aria-checked={engine === e} className={engine === e ? "is-active" : undefined}
                  title={ENGINES[e]} onClick={() => onEngine(e)}>
                  <span className="lbl">{ENGINES[e]}</span>
                </button>
              ))}
            </div>
          </Prop>
          {artboard && <p className="section-note">{t("当前画板：{name}", { name: artboard.name })}</p>}
        </Section>
      </div>
      <div className="plate-foot">
        <button type="button" className="btn btn-primary has-icon" disabled={busy || !doc} onClick={onDeliver}
          title={t("交付到 {engine}", { engine: ENGINES[engine] })}>
          <PackageCheck className="i" />{t("交付")}
        </button>
      </div>
    </aside>
  );
}

function Tool({ label, busy, danger, onClick, children }: { label: string; busy: boolean; danger?: boolean; onClick: () => void; children: ReactNode }) {
  return <button type="button" className={"ibtn cmp" + (danger ? " is-danger" : "")} disabled={busy} title={label} aria-label={label} onClick={onClick}>{children}</button>;
}

function Name({ label, value, onChange }: { label: string; value: string; onChange: (name: string) => void }) {
  const t = useT();
  return <Prop label={t("名称")}><Words value={value} spec={{ type: "string", most: 80 }} label={label} onChange={(name) => onChange(name as string)} /></Prop>;
}

/** The way from the artboard to what is selected; every step can be clicked. */
function Crumbs({ path, board, onSelect }: { path: Place[]; board: UiArtboard; onSelect: (id: string) => void }) {
  const t = useT();
  return (
    <nav className="uiv-crumbs" aria-label={t("所在位置")}>
      {path.map((one, i) => {
        const label = i ? placeLabel(one) : board.name;
        return <span key={one.id}>{i > 0 && <ChevronRight className="i sm" aria-hidden="true" />}<button type="button" title={`${label} · ${one.id}`} onClick={() => onSelect(one.id)}>{label}</button></span>;
      })}
    </nav>
  );
}

/** What a control, or a node inside of it, has different while the control is in a state. */
function StateFields({ control, state, subject, parts, onChange }: { control: Place; state: string; subject: Subject; parts: Parts; onChange: InspectorProps["onChange"] }) {
  const t = useT();
  const whole = control.id === subject.id, owner = parts.subject(control.id)!;
  // A state reaches what is written beside the control, not what is inside of an instance there.
  const tree = control.kind === "node" ? control.id.slice(0, control.id.lastIndexOf("/") + 1) : `${control.id}/`;
  const name = subject.id.slice(tree.length), reachable = whole || (subject.id.startsWith(tree) && !name.includes("/"));
  const looks = owner.node.states ?? {}, look = (looks[state] ?? {}) as Fields & { parts?: Record<string, Fields> };
  const now = (whole ? look : (look.parts?.[name] ?? {})) as Fields;
  if (!reachable) return <p className="section-note uiv-note">{t("「{state}」的样子改不到另一个组件里面。先编辑那个组件，或选外面的部分", { state: stateLabel(state) })}</p>;
  const drawn = ["text", "vector", "image"].includes(subject.node.type);
  const specs = without(whole ? parts.format.state : parts.format.part, whole ? ["parts"] : drawn ? ["fill", "stroke"] : []);
  const put = (field: string, value: unknown) => {
    const mine = { ...now, [field]: value };
    if (value === undefined) delete mine[field];
    const next: Fields = whole ? mine : { ...look, parts: { ...look.parts, [name]: mine } };
    const inner = next.parts as Record<string, Fields> | undefined;
    if (!whole && !Object.keys(mine).length) delete inner![name];
    if (inner && !Object.keys(inner).length) delete next.parts;
    const { [state]: _, ...others } = looks as Record<string, unknown>;
    const all = Object.keys(next).length ? { ...others, [state]: next } : others;
    onChange(owner, { states: Object.keys(all).length ? all : null });
  };
  const usual = (field: string) => (field === "ink" && subject.node.type === "text" ? subject.node.color : subject.node[field]);
  const front = `states.${state}.${whole ? "" : `parts.${name}.`}`;
  const said = Object.fromEntries(Object.entries(parts.said(owner)).flatMap(([path, words]) => (path.startsWith(front) ? [[path.slice(front.length), words]] : path === "states" ? [["", words]] : [])));
  return (
    <section className="section">
      <div className="section-head"><span className="uiv-state-title">{t("「{state}」时不同的地方", { state: stateLabel(state) })}</span></div>
      <div className="section-body">
        {whole && <p className="section-note">{t("也可以点里面的文字、图标或面板，单独改它在这个状态下的样子")}</p>}
        <UiFields owner="state" specs={specs} values={Object.fromEntries(Object.entries(now).filter(([, value]) => value !== null))} said={said} more={t("添加不同之处")}
          first={(field) => usual(field) ?? firstValue("state", field, specs[field])} differs={{ has: (field) => field in now, reset: (field) => put(field, undefined) }}
          onChange={(field, value) => put(field, value ?? (usual(field) === undefined ? undefined : null))} />
      </div>
    </section>
  );
}
