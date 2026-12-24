import { useState } from "react";
import { Trash2 } from "lucide-react";
import { formatNumber, useT } from "../i18n";
import { Words } from "../shell/FormatFields";
import { PlateHead } from "../shell/Plate";
import { close } from "./UiDrawers";
import { translated } from "./edits";
import type { UiDocument, UiOperation } from "./model";
import { wordingsOf, type Wording } from "./places";

const LONGEST = { type: "string", most: 4000 };

/** Every text of the document in one list: the original, or one of its languages beside it. */
export function TextsDrawer({ document, locale, refused, onLocale, onAssign, onAdd, onRemove, onSelect, onClose }: {
  document: UiDocument;
  /** Language the canvas shows, undefined for the original. */
  locale?: string;
  refused: Record<string, string>;
  onLocale: (locale?: string) => void;
  onAssign: (operations: UiOperation[]) => void;
  /** Why the language could not be added, null when it was. */
  onAdd: (locale: string) => Promise<string | null>;
  onRemove: (locale: string) => void;
  onSelect: (wording: Wording) => void;
  onClose: () => void;
}) {
  const t = useT();
  const [adding, setAdding] = useState("");
  const [wrong, setWrong] = useState("");
  const wordings = wordingsOf(document), languages = Object.keys(document.texts);
  const missing = (language: string) => wordings.filter((one) => !one.key || !document.texts[language][one.key]).length;
  const add = async () => {
    const wanted = adding.trim();
    if (!wanted) return;
    const said = wanted in document.texts ? t("已经有 {name}", { name: wanted }) : await onAdd(wanted);
    setWrong(said ?? "");
    if (!said) setAdding("");
  };
  let home = "";
  return (
    <>
      <PlateHead title={t("文字")} count={formatNumber(wordings.length)} onClose={onClose} closeLabel={close(t)} />
      <div className="drawer-tools">
        <div className="uiv-languages" role="radiogroup" aria-label={t("语言")}>
          {[undefined, ...languages].map((name) => (
            <button key={name ?? ""} type="button" role="radio" aria-checked={locale === name} className={locale === name ? "is-active" : undefined} onClick={() => onLocale(name)}>
              {name ?? t("原文")}{name && missing(name) > 0 && <span className="num" title={t("还有 {n} 段没有翻译", { n: missing(name) })}>{formatNumber(missing(name))}</span>}
            </button>
          ))}
        </div>
        <form className="uiv-pair" onSubmit={(e) => { e.preventDefault(); void add(); }}>
          <label className="input fill"><input value={adding} aria-label={t("要添加的语言")} placeholder={t("语言代码，如 de、pt-BR")} maxLength={35} onChange={(e) => { setAdding(e.target.value); setWrong(""); }} /></label>
          <button type="submit" className="btn btn-secondary" disabled={!adding.trim()}>{t("添加语言")}</button>
        </form>
        {wrong && <p className="ff-said" role="alert">{wrong}</p>}
      </div>
      <div className="drawer-body">
        {!wordings.length && <p className="drawer-note uiv-none">{t("画板上还没有文字")}</p>}
        {wordings.map((one) => {
          const first = home !== `${one.home.kind} ${one.home.id}`, said = locale && one.key ? refused[`texts.${locale}.${one.key}`] : undefined;
          home = `${one.home.kind} ${one.home.id}`;
          const done = !locale || (one.key && document.texts[locale][one.key]);
          return (
            <div key={`${home} ${one.id}`} className={"uiv-wording" + (done ? "" : " is-missing")} data-wording={one.id}>
              {first && <div className="drawer-block-title">{one.home.kind === "artboard" ? one.home.name : t("组件「{name}」", { name: one.home.name })}</div>}
              {locale && <button type="button" className="uiv-original" title={t("在画布上选中")} onClick={() => onSelect(one)}>{one.text}</button>}
              {locale
                ? <Words key={`${locale} ${one.key}`} late value={one.key && document.texts[locale][one.key]} spec={LONGEST} label={t("「{text}」的 {language} 译文", { text: one.text, language: locale })} onChange={(text) => onAssign(translated(document, one, locale, text as string))} />
                : <Words value={one.text} spec={LONGEST} label={t("{id} 的文字", { id: one.id })} onChange={(text) => onAssign(one.put({ [one.field]: text }))} />}
              {said && <p className="ff-said" role="alert">{said}</p>}
            </div>
          );
        })}
      </div>
      {locale && (
        <div className="drawer-foot">
          <button type="button" className="btn btn-quiet has-icon is-danger" onClick={() => onRemove(locale)}><Trash2 className="i sm" />{t("删除 {language} 的全部译文", { language: locale })}</button>
        </div>
      )}
    </>
  );
}
