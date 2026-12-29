import { useT } from "../i18n";

interface Review {
  score: number | null;
  threshold: number;
  grades: Record<string, number>;
  problems: Record<"mat" | "shape" | "placement", number>;
  missing: number;
  meshFailures?: number;
  orbit?: string;
  interfaces?: boolean;
  view: { score?: number; appearance?: number; silhouette?: number; structure?: number;
    meanDeltaL?: number; weights?: Record<string, number> };
}

export function ModelReviewDetails({ value, parts }: { value: unknown; parts?: unknown }) {
  const t = useT();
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
  const axes = [
    ["silhouette", t("轮廓与比例")], ["spatial", t("空间布局")], ["geometry", t("几何细节")],
    ["materials", t("材质与贴图")], ["lighting", t("光影一致性")],
  ];
  const checks = [
    [t("形状"), problems.shape], [t("材质"), problems.mat], [t("摆放"), problems.placement], [t("缺件"), data.missing],
  ] as const;
  return <details className="wf-quality wf-master-grade">
    <summary>{t("整机复核")} {grade(score, 10)} · {t("最低 {score} 分", { score: threshold })}
      {typeof score === "number" && score < threshold && <strong> · {t("低于门槛")}</strong>}
      {" · "}{t("查看详情")}</summary>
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
