import { useState } from "react";
import { ArrowDown, ArrowUp, Copy, Languages, Plus, Trash2 } from "lucide-react";
import { useT } from "../i18n";
import FormatFields, { Words } from "../shell/FormatFields";
import { Prop, Select } from "../shell/Plate";
import { FORM } from "./UiFields";
import { fieldLabel, placeLabel } from "./labels";
import { fieldsOf, type UiDocument, type UiFields as Specs, type UiFormat, type UiNode } from "./model";
import type { Place, Places, Subject } from "./places";

export type Change = (subject: Subject, fields: Record<string, unknown>) => void;
/** What the parts of an instance need: to look at one, to change it, and what was refused on it. */
export interface Parts {
  document: UiDocument;
  format: UiFormat;
  places: Places;
  subject: (id: string) => Subject | null;
  change: Change;
  said: (subject: Subject) => Record<string, string>;
}

/** What a node says to a player, which is what differs from one instance to the next. */
function telling(node: UiNode): string[] {
  if (node.type === "text") return ["text"];
  if (node.type === "image") return node.asset ? ["asset"] : ["asset", "shows"];
  if (node.type === "vector") return node.icon ? ["icon"] : [];
  return node.role ? { toggle: ["on"], slider: ["value"], progress: ["value"], input: ["placeholder"], button: [] }[node.role] : [];
}
/** The fields of a node that are shown with the content of an instance; `whole`: it is the instance itself. */
export const contentOf = (node: UiNode, whole: boolean): string[] => [...telling(node), ...(whole && node.type === "control" && node.role !== "progress" ? ["disabled"] : [])];
const under = (places: Places, id: string): Place[] => [...places.values()].filter((place) => place.id === id || place.id.startsWith(`${id}/`));

/** The texts, pictures and values inside an instance, without going into it. */
export function InstanceContent({ id, parts }: { id: string; parts: Parts }) {
  const t = useT();
  const rows = under(parts.places, id).flatMap((place) => {
    const subject = parts.subject(place.id)!, all = fieldsOf(parts.format, subject.node), names = contentOf(subject.node, place.id === id);
    return names.length ? [{ place, subject, specs: Object.fromEntries(names.map((name) => [name, all[name]])) as Specs }] : [];
  });
  const alone = (name: string) => rows.filter(({ specs }) => name in specs).length === 1;
  if (!rows.length) return <p className="section-note">{t("里面没有文字、图片或数值")}</p>;
  return (
    <>
      {rows.map(({ place, subject, specs }) => {
        const own = place.id.slice(id.length + 1), called = place.node.name || own, only = Object.keys(specs).length === 1;
        return (
          <FormatFields key={place.id} form={{ ...FORM, label: (owner, name) => (owner !== subject.node.type || !called || alone(name) ? fieldLabel(owner, name) : only ? called : `${called} · ${fieldLabel(owner, name)}`) }}
            owner={subject.node.type} specs={specs} values={subject.node} said={parts.said(subject)} wide={["icon", "picture"]} differs={differing(subject, parts.change)}
            onChange={(name, value) => parts.change(subject, { [name]: value ?? null })} />
        );
      })}
    </>
  );
}

/** For the fields of an instance or a part of one: which are its own. */
export const differing = (subject: Subject, change: Change) =>
  (subject.instance ? { has: (name: string) => subject.differs.includes(name), reset: (name: string) => change(subject, { [name]: undefined }) } : undefined);

/** The items of a repeat: what is different in each, and their order. */
export function Items({ list, parts, open, onOpen, onOrder }: { list: Subject; parts: Parts; open: number | null; onOpen: (item: number | null) => void; onOrder: (order: number[], open: number | null) => void }) {
  const t = useT();
  const order = list.node.items!.map((_, i) => i);
  const moved = (from: number, to: number) => {
    const next = [...order];
    next.splice(to, 0, ...next.splice(from, 1));
    onOrder(next, to);
  };
  return (
    <div className="ff-rows">
      {order.map((i) => {
        const place = parts.places.get(`${list.id}/${i}`);
        if (!place) return null;
        const n = String(i + 1);
        return (
          <div key={i} className={"ff-part" + (open === i ? " is-open" : "")}>
            <div className="ff-part-head">
              <button type="button" className="ff-part-name" aria-expanded={open === i} onClick={() => onOpen(open === i ? null : i)}><span className="num">{n}</span><span className="trunc">{placeLabel(place)}</span></button>
              <button type="button" className="ibtn cmp" disabled={!i} aria-label={t("上移第 {n} 项", { n })} onClick={() => moved(i, i - 1)}><ArrowUp className="i sm" /></button>
              <button type="button" className="ibtn cmp" disabled={i === order.length - 1} aria-label={t("下移第 {n} 项", { n })} onClick={() => moved(i, i + 1)}><ArrowDown className="i sm" /></button>
              <button type="button" className="ibtn cmp" aria-label={t("复制第 {n} 项", { n })} onClick={() => onOrder([...order.slice(0, i + 1), i, ...order.slice(i + 1)], i + 1)}><Copy className="i sm" /></button>
              <button type="button" className="ibtn cmp is-danger" disabled={order.length < 2} aria-label={t("删除第 {n} 项", { n })} onClick={() => onOrder(order.filter((one) => one !== i), null)}><Trash2 className="i sm" /></button>
            </div>
            {open === i && <div className="uiv-item"><InstanceContent id={place.id} parts={parts} /></div>}
          </div>
        );
      })}
      <button type="button" className="btn btn-quiet has-icon ff-add" onClick={() => onOrder([...order, order.length - 1], order.length)}><Plus className="i sm" />{t("加一项")}</button>
    </div>
  );
}

/** Paths of its own, or one icon of the set that comes with the app. */
export function VectorKind({ subject, parts }: { subject: Subject; parts: Parts }) {
  const t = useT();
  const { icon } = subject.node;
  const [asking, setAsking] = useState(false);
  const library = asking || !!icon;
  const specs = fieldsOf(parts.format, subject.node);
  return (
    <>
      <Prop label={t("画什么")}>
        <Select className="fill" label={t("画什么")} value={library ? "icon" : "paths"} options={[{ value: "icon", label: t("图标库里的图标") }, { value: "paths", label: t("自己的路径") }]} onChange={(next) => {
          setAsking(next === "icon");
          if (next === "paths" && icon) parts.change(subject, { icon: null, ...structuredClone(parts.format.icons[icon]) });
        }} />
      </Prop>
      <FormatFields form={FORM} owner="vector" values={subject.node} wide={["icon"]} said={parts.said(subject)} differs={differing(subject, parts.change)}
        specs={library ? { icon: { ...specs.icon, optional: false } } : { view: { ...specs.view, optional: false }, paths: { ...specs.paths, optional: false } }}
        onChange={(name, value) => {
          setAsking(false);
          parts.change(subject, name === "icon" ? { icon: value, view: null, paths: null } : { [name]: value ?? null });
        }} />
    </>
  );
}

/** A text in the languages of the document. */
export function Translations({ subject, document, locale, said, onText, onRename, onLanguages }: {
  subject: Subject; document: UiDocument;
  /** Language the canvas shows. */
  locale?: string;
  /** Why the last change of the key was not taken. */
  said?: string;
  onText: (subject: Subject, language: string, text: string) => void; onRename: (from: string, to: string) => void; onLanguages: () => void;
}) {
  const t = useT();
  const { key } = subject.node, languages = Object.keys(document.texts);
  if (!languages.length) return <button type="button" className="btn btn-quiet has-icon ff-add" onClick={onLanguages}><Languages className="i sm" />{t("添加语言")}</button>;
  return (
    <div className="uiv-translations">
      {locale && <p className="section-note">{t("画布显示的是 {language}，上面的文字是原文", { language: locale })}</p>}
      {languages.map((name) => (
        <div key={name} data-language={name}><Prop top label={<span className={"mono" + (name === locale ? " is-shown" : "")}>{name}</span>}>
          <Words value={key && document.texts[name][key]} spec={{ type: "string", most: 4000 }} label={t("{language} 的译文", { language: name })} onChange={(text) => onText(subject, name, text as string)} />
        </Prop></div>
      ))}
      {key && <Prop label={fieldLabel("text", "key")}><Words late value={key} spec={{ type: "text", most: 120 }} label={fieldLabel("text", "key")} onChange={(to) => onRename(key, to as string)} /></Prop>}
      {said && <p className="ff-said" role="alert">{said}</p>}
    </div>
  );
}
