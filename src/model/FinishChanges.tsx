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
export default function FinishChanges({ finishes, disabled, onTake, shapeRepairs }: {
  finishes: FinishChange[];
  disabled: boolean;
  shapeRepairs?: FinishChange["parts"];
  onTake: (palettePatch: Record<string, unknown[]>, parts: string[], local: boolean, shapeRepairs?: string[]) => void;
}) {
  const t = useT();
  const [excluded, setExcluded] = useState<string[]>([]);
  const [untouched, setUntouched] = useState<string[]>([]);
  const multiple = finishes.length > 1;
  const selected = finishes.filter(one => !excluded.includes(one.id));
  const owners = new Map(selected.flatMap(entry => entry.parts.map(part => [part.id, part.label] as const)));
  const painted = [...owners.keys()].filter(id => !untouched.includes(id));
  const local = painted.length !== owners.size;
  const applied = selected.filter(entry => entry.parts.some(part => painted.includes(part.id)));
  const proposal = Object.fromEntries(applied.map(one => [one.id, one.entry]));
  const select = (id: string, checked: boolean) => setExcluded(ids => checked ? ids.filter(key => key !== id) : [...ids, id]);
  const measured: Record<string, string> = { roughness: t("粗糙度"), metallic: t("金属度"), emission: t("自发光"), opacity: t("不透明度") };
  const number = (v: unknown) => formatNumber(v as number, { maximumSignificantDigits: 17 });
  return (
    <section className="finish-changes" aria-label={t("复核建议改的材质")}>
      <div className="finish-head">
        <strong>{t("复核建议改的材质")} {multiple && <span className="num">{applied.length}/{finishes.length}</span>}</strong>
        <button type="button" className="btn btn-secondary" disabled={disabled || !applied.length}
          title={local ? t("只改选中的部件，共用材质的其他部件保持原样。") : t("用到这些材质的部件会重新上材质")}
          onClick={() => onTake(proposal, painted, local)}>{t("按建议改材质")}</button>
      </div>
      {!!shapeRepairs?.length && !local && applied.length === finishes.length && (
        <div className="finish-head">
          <span>{shapeRepairs.map(part => part.label).join(" / ")}</span>
          <button type="button" className="btn btn-secondary" disabled={disabled}
            onClick={() => onTake(proposal, painted, false, shapeRepairs.map(part => part.id))}>
            {t("改材质并修正 {n} 件造型", { n: shapeRepairs.length })}
          </button>
        </div>
      )}
      {owners.size > 0 && <details className="finish-scope">
        <summary>{t("材质修改范围")} · {t("复查 {n} 个部件", { n: painted.length })} / {owners.size}</summary>
        <div>{[...owners].map(([id, label]) => <CheckRow key={id} checked={!untouched.includes(id)} disabled={disabled}
          onChange={yes => setUntouched(ids => yes ? ids.filter(k => k !== id) : [...ids, id])}>
          <span title={id}>{label}</span>
        </CheckRow>)}</div>
        {local && <small>{t("只改选中的部件，共用材质的其他部件保持原样。")}</small>}
      </details>}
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
