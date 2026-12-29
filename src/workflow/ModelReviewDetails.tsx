import { useState } from "react";
import { useT } from "../i18n";
import ImageCompare from "../shell/ImageCompare";
import { LargePicture, Modal, runFileUrl } from "./ui";

type Reason = { view: string; note: string };
type Comparison = Reason & { status: "better" | "equal" | "worse" | "unclear" };
export type Assessment = Record<string, Reason> & {
  brief: Reason & { status: "met" | "change" | "unclear" };
  materialChange?: Comparison;
  overallChange?: Comparison;
};

export function useReviewLabels() {
  const t = useT();
  const axes = { silhouette: t("轮廓与比例"), spatial: t("空间布局"), geometry: t("几何细节"),
    materials: t("材质与贴图"), lighting: t("光影一致性") };
  const views: Record<string, string> = {
    viewerPbr: t("工坊实渲"), conceptCamera: t("概念图机位"), studioLight: t("影棚灯光"),
    front: t("正视"), back: t("背面"), left: t("左侧"), right: t("右视"), top: t("俯视"),
    threeQuarter: t("斜视"), compare: t("参考图对照"), baseline: t("修改前"),
  };
  return { axes, views, status: { met: t("已满足"), change: t("需要修改"), unclear: t("证据不足") } };
}

export function AssessmentNotes({ data, onView }: { data: Assessment; onView?: (key: string) => void }) {
  const t = useT();
  const { axes, views, status } = useReviewLabels();
  const comparison = {
    better: t("{name}更接近参考图", { name: t("当前版本") }),
    worse: t("{name}更接近参考图", { name: t("修改前") }),
    equal: t("未见明显差别"), unclear: t("证据不足"),
  };
  return <div className="wf-assessment">
    {Object.entries({ brief: t("原始需求") + " · " + status[data.brief.status], score: t("概念图还原"), ...axes,
      ...(data.materialChange ? { materialChange: t("材质") + " · " + comparison[data.materialChange.status] } : {}),
      ...(data.overallChange ? { overallChange: t("整体") + " · " + comparison[data.overallChange.status] } : {}),
    })
      .map(([key, label]) => <div key={key}>
        <b>{label}</b>{" · "}{onView
          ? <button type="button" className="wf-ver-link" onClick={() => onView(data[key].view)}>{views[data[key].view]}</button>
          : views[data[key].view]}
        <p>{data[key].note}</p>
      </div>)}
  </div>;
}

interface Review {
  score: number | null;
  threshold: number;
  grades: Record<string, number>;
  assessment?: Assessment;
  finishComparison?: { version: number; layoutUnchanged: boolean };
  views?: Record<string, string>;
  problems: Record<"mat" | "shape" | "placement", number>;
  missing: number;
  meshFailures?: number;
  orbit?: string;
  interfaces?: boolean;
  view: { score?: number; appearance?: number; silhouette?: number; structure?: number;
    meanDeltaL?: number; weights?: Record<string, number> };
}

export function ModelReviewDetails({ value, parts, runId }: { value: unknown; parts?: unknown; runId: string }) {
  const t = useT();
  const [shot, setShot] = useState<string>();
  const labels = useReviewLabels();
  const data = value as Review | undefined;
  if (!data?.grades || !data.problems || !data.view) return null;
  const { score, threshold, grades, view, problems } = data;
  // Only require_complete produces these records. A part unchanged by an edit
  // has no comparison and the assembly's own "passed" field has a different scope.
  const inspected = Array.isArray(parts) ? parts.filter(p => p?.comparisonSha256 && p.modelSha256
    && p.sheetSha256 && Array.isArray(p.angles) && p.angles.length > 0 && !p.sourceUnchanged) : [];
  const assembled = inspected.length > 0 && inspected.every(p => typeof p.passed === "boolean");
  const grade = (v: unknown, scale: number) => typeof v === "number" ? `${v}/${scale}` : t("未评分");
  const status = (v?: boolean) => v === true ? t("通过") : v === false ? t("未通过") : t("待验证");
  const movie = data.orbit === "accept" ? true : data.orbit === "revise" ? false : undefined;
  const axes = Object.entries(labels.axes);
  const checks = [
    [t("形状"), problems.shape], [t("材质"), problems.mat], [t("摆放"), problems.placement], [t("缺件"), data.missing],
  ] as const;
  return <details className="wf-quality wf-master-grade">
    <summary>{data.assessment ? <>{t("原始需求")} · {labels.status[data.assessment.brief.status]} · {t("概念图还原")}</>
      : t("整机复核")} {grade(score, 10)} · {t("最低 {score} 分", { score: threshold })}
      {typeof score === "number" && score < threshold && <strong> · {t("低于门槛")}</strong>}
      {data.interfaces === false && <strong> · {t("装配与接缝")} · {t("未通过")}</strong>}
      {(data.orbit === "revise" || data.orbit === "unavailable") && <strong> · {t("转台审片")} · {status(movie)}</strong>}
      {" · "}{t("查看详情")}</summary>
    {!data.assessment && typeof score === "number" && <p>{t("这份记录没有单独判断是否满足原始需求。")}</p>}
    {inspected.length > 0 && <p>
      {t("单件逐角复核通过")} {inspected.length} · {t("已核对视角")} {inspected.reduce((n, p) => n + p.angles.length, 0)}
      {assembled && <> · {t("装配后综合通过")} {inspected.filter(p => p.passed).length}/{inspected.length}</>}
    </p>}
    <div className="wf-quality-grid">
      <dl aria-label={t("整机复核")}>{axes.map(([key, label]) =>
        <div key={key}><dt>{label}</dt><dd>{grade(grades[key], 10)}</dd></div>)}</dl>
      <dl aria-label={t("待处理")}>
        {checks.map(([label, value]) => <div key={label}><dt>{label}</dt>
          <dd className={value ? "is-missing" : ""}>{value}</dd></div>)}
        {data.meshFailures != null && <div><dt>{t("网格未通过的部件")}</dt>
          <dd className={data.meshFailures ? "is-missing" : ""}>{data.meshFailures}</dd></div>}
        <div><dt>{t("装配与接缝")}</dt><dd>{status(data.interfaces)}</dd></div>
        <div><dt>{t("转台审片")}</dt><dd>{status(movie)}</dd></div>
      </dl>
    </div>
    <p>{t("分项独立评价。整机分达标后，还要通过部件、装配和转台审片。")}</p>
    {data.finishComparison && data.views?.baseline && <p>
      {data.finishComparison.layoutUnchanged
        ? t("已核对两版模型。网格、UV 和摆放未变，外观和可见细节仍需复核。")
        : t("两版模型的网格、UV 或摆放有变化。")}
      {" "}<button type="button" className="btn btn-secondary" onClick={() => setShot("viewerPbr")}>
        {t("对照修改前的实渲")}
      </button>
    </p>}
    {data.assessment && <details>
      <summary>{t("评分依据")}</summary>
      <AssessmentNotes data={data.assessment} onView={data.views ? setShot : undefined} />
    </details>}
    {shot && data.views?.[shot] && <Modal wide label={labels.views[shot]} onClose={() => setShot(undefined)}>
      {shot === "viewerPbr" && data.views.baseline
        ? <div className="wf-ver-content single"><ImageCompare alignable="linked" left={runFileUrl(runId, data.views.baseline)!}
            right={runFileUrl(runId, data.views[shot])!} a={t("修改前")} b={t("当前版本")} /></div>
        : <LargePicture src={runFileUrl(runId, data.views[shot])} label={labels.views[shot]} />}
    </Modal>}
    {typeof view.score === "number" && <>
      <b>{t("概念视角还原度")} {grade(view.score, 100)}</b>
      <p>{t("轮廓与比例")} {grade(view.silhouette, 100)} · {t("外观")} {grade(view.appearance, 100)} · {t("结构")} {grade(view.structure, 100)}</p>
      {view.weights && <p>{t("单图只测量同一镜头下的相似度。轮廓占 {geometry}%，外观占 {appearance}%，结构占 {structure}%。", {
        geometry: view.weights.geometry * 100, appearance: view.weights.appearance * 100, structure: view.weights.structure * 100,
      })}</p>}
      {typeof view.meanDeltaL === "number" && <p>{t("平均明度差 {delta}，受灯光影响，不计入单图分。", { delta: view.meanDeltaL })}</p>}
    </>}
  </details>;
}
