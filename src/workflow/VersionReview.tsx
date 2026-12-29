import { useRef, useState } from "react";
import { useT } from "../i18n";
import ImageCompare from "../shell/ImageCompare";
import { Modal, runFileUrl } from "./ui";
import { AssessmentNotes, useReviewLabels, type Assessment } from "./ModelReviewDetails";

type Role = "master" | "current";
type Outcome = Role | "equal" | "unclear" | "disagree";
type Vote = { closer: Outcome; note: string; view: string };
type Scores = { score: number; grades: Record<string, number>; assessment: Assessment };
type Round = Record<Role, Scores> & { materials: Vote; overall: Vote; order: Role[] };
type Shot = { src: string };
interface Comparison {
  views: Record<Role, Record<string, Shot>>;
  references: Record<string, Shot>;
  versions: Record<Role, { assetId: string; sha256: string }>;
  rounds: Round[];
  summary: { overall: Outcome; materials: Outcome };
}

interface Props {
  value: unknown;
  runId: string;
  viewedAsset?: string | null;
  preview: (id: string) => void;
}

export function VersionReview({ value, runId, viewedAsset, preview }: Props) {
  const t = useT();
  const { axes, views, status } = useReviewLabels();
  const [open, setOpen] = useState(false);
  const [view, setView] = useState("viewerPbr");
  const [ref, setRef] = useState<string>();
  const [index, setIndex] = useState(0);
  const content = useRef<HTMLDivElement>(null);
  const review = value as Comparison;
  const labels = { master: t("高模母版"), current: t("材质修改版"), equal: t("未见明显差别"),
    unclear: t("证据不足"), disagree: t("两次判断不一致") };
  const round = review.rounds[index];
  const tally = (v: Outcome) => v === "current" || v === "master" ? t("{name}更接近参考图", { name: labels[v] }) : labels[v];
  const summary = [t("整体") + " · " + tally(review.summary.overall), t("材质") + " · " + tally(review.summary.materials)];
  const source = ref ? review.references[ref] : review.views.master[view];
  const changeView = (key: string) => {
    setView(key);
    setRef(undefined);
    content.current?.scrollTo({ top: 0 });
  };
  const versions = ["master", "current"] as const;
  const matches = versions.some(key => review.versions[key].assetId === viewedAsset);
  return <>
    <div className="wf-ver-summary">
      {matches ? summary.map(line => <span key={line}>{line}</span>) :
        <button type="button" className="btn btn-secondary" onClick={() => preview(review.versions.current.assetId)}>
          {t("预览")} · {labels.current}
        </button>}
      <button type="button" className="btn btn-secondary" onClick={() => setOpen(true)}>{t("查看对照")}</button>
    </div>
    {open && <Modal label={t("版本对照")} wide onClose={() => setOpen(false)}>
      <div className="wf-ver-content" ref={content}>
        <section>
          <div className="wf-ver-choices">
            {Object.keys(views).filter(key => key in review.views.current).map(key =>
              <button key={key} type="button" aria-pressed={view === key && !ref} onClick={() => changeView(key)}>{views[key]}</button>)}
            {Object.keys(review.references).map((key, i) => <button key={key} type="button" aria-pressed={ref === key}
              onClick={() => { setRef(key); setView("viewerPbr"); }}>
              {t("参考图")}{Object.keys(review.references).length > 1 ? " " + (i + 1) : ""}
            </button>)}
          </div>
          <ImageCompare key={ref || view} left={runFileUrl(runId, source.src)!} alignable={ref ? true : "linked"}
            right={runFileUrl(runId, review.views.current[view].src)!}
            a={ref ? t("参考图") : labels.master} b={labels.current} />
          <p className="wf-ver-digests">{versions.map(key => <span key={key} title={review.versions[key].sha256}>
            {labels[key]} · {review.versions[key].sha256.slice(0, 10)}</span>)}</p>
        </section>
        <section className="wf-ver-report">
          <b>{summary[0]}</b><b>{summary[1]}</b>
          <p>{t("两轮交换顺序独立评分，请在同一轮内比较。外观复核不改变整机验收结果。")}</p>
          <div className="wf-ver-choices">
            {review.rounds.map((_, n) => <button key={n} type="button" aria-pressed={index === n}
              onClick={() => setIndex(n)}>{t("第 {n} 轮", { n: n + 1 })}</button>)}
          </div>
          <p>{round.order.map((key, n) => (n ? "B" : "A") + " · " + labels[key]).join("　")}</p>
          <table>
            <thead><tr><th>{t("对照项")}</th>{versions.map(key => <th key={key}>{labels[key]}</th>)}</tr></thead>
            <tbody>
              <tr><th>{t("原始需求")}</th>{versions.map(key => <td key={key}>{status[round[key].assessment.brief.status]}</td>)}</tr>
              <tr><th>{t("概念图还原")}</th>{versions.map(key => <td key={key}>{round[key].score}/10</td>)}</tr>
              {Object.entries(axes).map(([axis, label]) => <tr key={axis}><th>{label}</th>
                {versions.map(key => <td key={key}>{round[key].grades[axis]}/10</td>)}</tr>)}
            </tbody>
          </table>
          {(["materials", "overall"] as const).map(key => <div key={key}>
            <button type="button" className="wf-ver-link" onClick={() => changeView(round[key].view)}>
              {key === "materials" ? t("材质") : t("整体")} · {tally(round[key].closer)} · {views[round[key].view]}
            </button>
            <p>{round[key].note}</p>
          </div>)}
          {versions.map(key => <details key={key + index}>
            <summary>{labels[key]} · {t("评分依据")}</summary>
            <AssessmentNotes data={round[key].assessment} onView={changeView} />
          </details>)}
        </section>
      </div>
    </Modal>}
  </>;
}
