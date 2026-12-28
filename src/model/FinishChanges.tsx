import { useState } from "react";
import { formatNumber, useT } from "../i18n";
import { CheckRow } from "../shell/Plate";
import "./inspection.css";

/** One finish that the review of the whole model would change (proposed_finishes, core_daemon/workflow/model3d/inspection.py). */
export interface FinishChange {
  id: string;
  entry: unknown[];
  changes: Record<string, [unknown, unknown]>;
  parts: { id: string; label: string }[];
}

/** What the review would change in the finishes that parts share, and the answer that takes it. */
export default function FinishChanges({ finishes, disabled, onTake }: {
  finishes: FinishChange[];
  disabled: boolean;
  onTake: (palettePatch: Record<string, unknown[]>, parts: string[]) => void;
}) {
  const t = useT();
  const [excluded, setExcluded] = useState<string[]>([]);
  const multiple = finishes.length > 1;
  const selected = finishes.filter(one => !excluded.includes(one.id));
  const select = (id: string, checked: boolean) => setExcluded(ids => checked ? ids.filter(key => key !== id) : [...ids, id]);
  const measured: Record<string, string> = { roughness: t("粗糙度"), metallic: t("金属度"), emission: t("自发光"), opacity: t("不透明度") };
  const number = (v: unknown) => formatNumber(v as number, { maximumSignificantDigits: 17 });
  return (
    <section className="finish-changes" aria-label={t("复核建议改的材质")}>
      <div className="finish-head">
        <strong>{t("复核建议改的材质")} {multiple && <span className="num">{selected.length}/{finishes.length}</span>}</strong>
        <button type="button" className="btn btn-secondary" disabled={disabled || !selected.length} title={t("用到这些材质的部件会重新上材质")}
          onClick={() => onTake(Object.fromEntries(selected.map((one) => [one.id, one.entry])), selected.flatMap((one) => one.parts.map((part) => part.id)))}>{t("按建议改材质")}</button>
      </div>
      {finishes.map(({ id, changes, parts }) => {
        const more = Object.keys(changes).filter(field => field !== "color" && !(field in measured));
        return <div className="finish-row" key={id}>
          {multiple ? <CheckRow checked={!excluded.includes(id)} disabled={disabled} onChange={checked => select(id, checked)}>
            <strong>{id}</strong>
          </CheckRow> : <strong>{id}</strong>}
          {changes.color && <span>{t("颜色")} {changes.color.map((hex, n) => <span key={n} className="num">{n > 0 && " → "}<i style={{ background: "#" + hex }} /> #{String(hex)}</span>)}</span>}
          {Object.keys(measured).filter((field) => changes[field]).map((field) => <span key={field}>{measured[field]} <span className="num">{changes[field].map(number).join(" → ")}</span></span>)}
          {more.length > 0 && <details>
            <summary>{t("表面细节也会变")}</summary>
            {more.map(key => <code key={key}>{key} · {changes[key].map(value => JSON.stringify(value)).join(" → ")}</code>)}
          </details>}
          <span title={parts.map(part => part.id).join(" / ")}>{t("用在 {names}", { names: parts.map((part) => part.label).join(" / ") })}</span>
        </div>;
      })}
    </section>
  );
}
