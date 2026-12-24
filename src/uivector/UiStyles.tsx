import { useEffect, useRef, useState, type ReactNode } from "react";
import { ChevronDown, Plus, Trash2, Upload } from "lucide-react";
import { apiJson } from "../coreApi";
import { useT } from "../i18n";
import { Amount, ColorField, Words } from "../shell/FormatFields";
import { PlateHead } from "../shell/Plate";
import { familyOf } from "./fonts";
import { close } from "./UiDrawers";
import UiFields, { FieldProvider, type FieldContext } from "./UiFields";
import type { UiFile, UiOperation, UiProblem } from "./model";
import { free } from "./parts";

export type Table = "colors" | "numbers" | "textStyles" | "fonts";
/** Null when it was done, else what stood in the way. */
export type Attempt = (operations: UiOperation[]) => Promise<{ problems: UiProblem[]; message: string } | null>;

const aboutFiles = new Map<string, Promise<UiFile>>();
/** What the font files of the document say about themselves. */
function useFonts(files: string[], failed: (message: string) => void): Record<string, UiFile> {
  const [about, setAbout] = useState<Record<string, UiFile>>({});
  const key = files.join(" ");
  useEffect(() => {
    let live = true;
    for (const id of key ? key.split(" ") : []) {
      if (!aboutFiles.has(id)) aboutFiles.set(id, apiJson<UiFile>(`/ui/files/${id}/about`));
      aboutFiles.get(id)!.then((file) => live && setAbout((cur) => ({ ...cur, [id]: file })), (error) => {
        aboutFiles.delete(id);
        if (live) failed(error instanceof Error ? error.message : String(error));
      });
    }
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return about;
}

/** Colors, numbers, text styles and fonts of the document. A new name is taken over everywhere. */
export function StylesDrawer({ fields, refused, onSet, attempt, onFont, failed, onClose }: {
  fields: FieldContext;
  /** Why the last change of an entry was not taken, by table and name: `colors.go`, `textStyles.body.size`. */
  refused: Record<string, string>;
  onSet: (table: Table, name: string, value: unknown) => void;
  attempt: Attempt;
  onFont: (file: File) => Promise<UiFile | null>;
  failed: (message: string) => void;
  onClose: () => void;
}) {
  const t = useT();
  const { document, format } = fields;
  const [open, setOpen] = useState("");
  const [said, setSaid] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const about = useFonts(Object.values(document.fonts).map((font) => font.file), failed);

  /** An entry stays the same row under another name, so that the field in it that was clicked next keeps the keyboard. */
  const rows = useRef<Record<string, number>>({}), count = useRef(0);
  const rowOf = (path: string) => (rows.current[path] ??= ++count.current);

  const rename = async (table: Table, name: string, to: string) => {
    const [from, next] = [`${table}.${name}`, `${table}.${to}`], taken = to in document[table];
    if (!taken) rows.current[next] = rowOf(from);
    const wrong = await attempt([{ on: table, op: "rename", name, to }]);
    if (!taken) delete rows.current[wrong ? next : from];
    setSaid(wrong ? { [`${table}.${name}`]: wrong.message } : {});
    if (!wrong && open === `${table}.${name}`) setOpen(`${table}.${to}`);
  };
  const remove = async (table: Table, name: string) => {
    const wrong = await attempt([{ on: table, op: "remove", name }]);
    setSaid(!wrong ? {} : { [`${table}.${name}`]: wrong.problems.length ? t("还有 {n} 处在用，先换掉再删除", { n: wrong.problems.length }) : wrong.message });
  };
  const add = async (table: Table, start: string, value: unknown) => {
    const name = free(start, new Set(Object.keys(document[table])));
    const wrong = await attempt([{ on: table, op: "set", name, value }]);
    setSaid(wrong ? { [table]: wrong.message } : {});
    if (!wrong && table === "textStyles") setOpen(`${table}.${name}`);
  };
  const addFont = async (file: File) => {
    setBusy(true);
    const kept = await onFont(file);
    setBusy(false);
    if (!kept) return;
    if (kept.kind !== "font") return setSaid({ fonts: t("只能添加 TTF、OTF 字体") });
    await add("fonts", kept.family!.replace(/[^A-Za-z0-9_-]+/g, "") || "font", { file: kept.id });
  };

  const entry = (table: Table, name: string, edit: ReactNode, below?: ReactNode) => {
    const path = `${table}.${name}`, words = said[path] ?? Object.entries(refused).find(([place]) => place === path || (table !== "textStyles" && place.startsWith(`${path}.`)))?.[1];
    return (
      <div key={rowOf(path)} className="uiv-entry" data-entry={path}>
        <Words late value={name} spec={{ type: "text", most: 64 }} label={t("{name} 的名称", { name })} onChange={(to) => void rename(table, name, to as string)} />
        {edit}
        <button type="button" className="ibtn cmp is-danger ff-off" title={t("删除")} aria-label={t("删除 {name}", { name })} onClick={() => void remove(table, name)}><Trash2 className="i sm" /></button>
        {words && <p className="ff-said" role="alert">{words}</p>}
        {below}
      </div>
    );
  };
  const head = (title: string, label: string, table: Table, onAdd: () => void) => (
    <div className="uiv-table-head"><span className="drawer-block-title">{title}</span><button type="button" className="ibtn cmp" title={label} aria-label={label} onClick={onAdd}><Plus className="i sm" /></button>
      {said[table] && <p className="ff-said" role="alert">{said[table]}</p>}</div>
  );
  return (
    <>
      <PlateHead title={t("样式")} onClose={onClose} closeLabel={close(t)} />
      <div className="drawer-body uiv-tables">
        <p className="drawer-note">{t("改这里，所有用到它的地方一起变；改名也一样")}</p>
        {head(t("颜色"), t("添加颜色"), "colors", () => void add("colors", "color", "#808080"))}
        {Object.entries(document.colors).map(([name, value]) => entry("colors", name, <ColorField alpha label={`$${name}`} value={value} onChange={(color) => onSet("colors", name, color)} />))}
        {head(t("数值"), t("添加数值"), "numbers", () => void add("numbers", "number", 0))}
        {Object.entries(document.numbers).map(([name, value]) => entry("numbers", name, <Amount label={`$${name}`} spec={{ ...format.document.numbers.of!, unit: "px" }} value={value} onChange={(next) => onSet("numbers", name, next)} />))}
        {head(t("文字样式"), t("添加文字样式"), "textStyles", () => void add("textStyles", "text", { size: 18, weight: 400 }))}
        <FieldProvider value={fields}>
          {Object.entries(document.textStyles).map(([name, style]) => {
            const path = `textStyles.${name}`, shown = open === path;
            return entry("textStyles", name, (
              <button type="button" className="uiv-sample" aria-expanded={shown} aria-label={t("编辑文字样式 {name}", { name })} onClick={() => setOpen(shown ? "" : path)}>
                <span className="trunc" style={{ fontFamily: familyOf(document.fonts)(style.font), fontWeight: style.weight, textTransform: style.upper ? "uppercase" : undefined }}>{t("文字")} Aa</span>
                <span className="num dim">{style.size}</span><ChevronDown className={"i sm" + (shown ? "" : " is-closed")} aria-hidden="true" />
              </button>
            ), shown && (
              <div className="uiv-entry-more">
                <UiFields owner="textStyle" specs={format.textStyle} values={style as unknown as Record<string, unknown>}
                  said={Object.fromEntries(Object.entries(refused).flatMap(([place, words]) => (place.startsWith(`${path}.`) ? [[place.slice(path.length + 1), words]] : [])))}
                  onChange={(field, value) => {
                    const next = { ...style, [field]: value } as Record<string, unknown>;
                    if (value === undefined) delete next[field];
                    // A font of the document has only the weight of its file.
                    const file = field === "font" && value ? about[document.fonts[value as string].file] : undefined;
                    onSet("textStyles", name, file ? { ...next, weight: file.weight } : next);
                  }} />
              </div>
            ));
          })}
        </FieldProvider>
        <div className="uiv-table-head"><span className="drawer-block-title">{t("字体")}</span>
          <label className="ibtn cmp uiv-upload" title={t("添加字体文件")}><Upload className="i sm" />
            <input type="file" accept=".ttf,.otf" aria-label={t("添加字体文件")} disabled={busy} onChange={(e) => { const file = e.target.files?.[0]; e.target.value = ""; if (file) void addFont(file); }} />
          </label>
          {said.fonts && <p className="ff-said" role="alert">{said.fonts}</p>}
        </div>
        {!Object.keys(document.fonts).length && <p className="drawer-note">{t("没有添加字体时用自带的字体，它只有拉丁字母；其他文字由玩家系统的字体显示")}</p>}
        {Object.entries(document.fonts).map(([name, { file }]) => {
          const font = about[file];
          return entry("fonts", name, <span className="uiv-font trunc" title={font?.family}>{font ? `${font.family} · ${font.weight}` : "…"}</span>, font && (
            <div className="uiv-entry-more">
              {!font.embeddable && <p className="ff-said">{t("字体的制作者不允许把它随作品分发")}</p>}
              <details className="uiv-licence"><summary>{t("许可")}</summary><p>{font.licence || t("字体文件里没有写许可，请自己确认能不能用")}</p></details>
            </div>
          ));
        })}
      </div>
    </>
  );
}
