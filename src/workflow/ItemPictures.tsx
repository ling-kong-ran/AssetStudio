import { useState } from "react";
import { TriangleAlert } from "lucide-react";
import { useT } from "../i18n";
import { DaemonImage, runFileUrl } from "./ui";
import type { InterruptItem } from "./types";

interface View { label: string; path: string }
/** `at`: the only sizes and languages it is seen at, when the first picture does not show it. */
interface Issue { what: string; level: string; at?: string[] }

/** An item enlarged: its other pictures to switch to (meta.views: sizes, states, languages) and what was found on it (meta.issues). */
export default function ItemPictures({ item, runId }: { item: InterruptItem; runId: string }) {
  const t = useT();
  const [shown, setShown] = useState(0);
  const views = (item.meta?.views as View[] | undefined) ?? [], issues = (item.meta?.issues as Issue[] | undefined) ?? [];
  return (
    <figure>
      <DaemonImage src={views[shown] ? runFileUrl(runId, views[shown].path) : item.imageUrl} alt={views[shown] ? `${item.label} ${views[shown].label}` : item.label} />
      {views.length > 1 ? (
        <div className="wf-form-views" role="group" aria-label={t("画面")}>
          {views.map((view, i) => <button key={view.path} type="button" className="btn btn-ghost" aria-pressed={i === shown} onClick={() => setShown(i)}>{view.label}</button>)}
        </div>
      ) : typeof item.meta?.size === "string" && <figcaption>{item.meta.size}</figcaption>}
      {issues.length > 0 && (
        <ul className="wf-issues" aria-label={t("检查结果")}>
          {issues.map((issue) => <li key={issue.what} className={"wf-audit" + (issue.level === "failed" ? " warn" : "")}><TriangleAlert className="i" /><span>{issue.what}</span>{issue.at?.map((place) => <span key={place} className="tag num">{place}</span>)}</li>)}
        </ul>
      )}
    </figure>
  );
}
