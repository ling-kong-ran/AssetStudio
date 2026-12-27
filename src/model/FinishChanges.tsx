import { formatNumber, useT } from "../i18n";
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
  const measured: Record<string, string> = { roughness: t("粗糙度"), metallic: t("金属度"), emission: t("自发光"), opacity: t("不透明度") };
  const number = (v: unknown) => formatNumber(v as number, { maximumFractionDigits: 2 });
  return (
    <section className="finish-changes" aria-label={t("复核建议改的材质")}>
      <div className="finish-head">
        <strong>{t("复核建议改的材质")}</strong>
        <button type="button" className="btn btn-secondary" disabled={disabled} title={t("用到这些材质的部件会重新上材质")}
          onClick={() => onTake(Object.fromEntries(finishes.map((one) => [one.id, one.entry])), finishes.flatMap((one) => one.parts.map((part) => part.id)))}>{t("按建议改材质")}</button>
      </div>
      {finishes.map(({ id, changes, parts }) => (
        <p key={id}>
          <strong>{id}</strong>
          {changes.color && <span>{t("颜色")} {changes.color.map((hex, n) => <span key={n} className="num">{n > 0 && " → "}<i style={{ background: "#" + hex }} /> #{String(hex)}</span>)}</span>}
          {Object.keys(measured).filter((field) => changes[field]).map((field) => <span key={field}>{measured[field]} <span className="num">{changes[field].map(number).join(" → ")}</span></span>)}
          {Object.keys(changes).some((field) => field !== "color" && !(field in measured)) && <span>{t("表面细节也会变")}</span>}
          <span>{t("用在 {names}", { names: parts.map((part) => part.label).join(" / ") })}</span>
        </p>
      ))}
    </section>
  );
}
