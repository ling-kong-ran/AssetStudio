import { ReviewSuggestions } from "./ModelReviewDetails";
import { useT } from "../i18n";
import ModelInspection from "../model/ModelInspection";
import { GateBar } from "./StageApprovalBar";
import { clock } from "./ui";

type ScoreCard = {
  version: number;
  score: number | null;
  axes: Record<string, { points: number | null; weight: number }>;
  hardChecks: Record<string, boolean>;
};

export default function ModelQuality({ target, runId, review, confirmed }: {
  confirmed?: boolean;
  target: Record<string, unknown>; runId: string; review?: unknown;
}) {
  const t = useT();
  const card = target.card as ScoreCard | undefined;
  const ready = card?.version === 1 && card.axes && card.hardChecks;
  const axes = [
    ["silhouette", t("轮廓与比例")], ["spatial", t("空间布局")], ["geometry", t("几何细节")],
    ["materials", t("材质与贴图")], ["lighting", t("光影一致性")], ["topology", t("拓扑、UV 与烘焙")],
    ["game", t("关节与游戏交付")],
  ];
  // Older cards used a single gate for physical fit and all review issues.
  const separateReview = typeof card?.hardChecks?.review === "boolean";
  const gates = [
    ["sameDesign", t("版本一致性")], ["masters", t("高模母版")],
    ...(separateReview ? [["review", t("整机复核")], ["structure", t("装配与接缝")]]
      : [["structure", `${t("整机复核")} / ${t("装配与接缝")}`]]),
    ["delivery", t("交付检查")], ["textures", t("材质与贴图")], ["budget", t("三角面预算")],
    ["lodContinuity", t("LOD 视觉连续性")],
  ];
  const firstFailure = ready ? gates.find(([key]) => card.hardChecks[key] === false) : undefined;
  const grade = (value: unknown, weight: number) => typeof value === "number" ? `${value}/${weight}` : t("未评分");
  const suggestions = (review as { suggestions?: { componentId: string; what: string }[] } | undefined)?.suggestions;
  const details = [
    typeof target.qualityMet === "boolean" && t("质量验收") + " " + (target.qualityMet ? t("通过") : t("未通过")),
    typeof target.timeMet === "boolean" && t("用时目标") + " " + (target.timeMet ? t("达标") : t("未达标")),
    ready && `${t("综合评分")} ${grade(card.score, 100)}`,
    `${t("概念视角还原度")} ${grade(target.visualScore, 100)}`,
    [t("整机复核"), grade(target.reviewScore, 10), firstFailure?.[0] === "review" && t("未通过")].filter(Boolean).join(" "),
    firstFailure && !["review", "delivery"].includes(firstFailure[0]) && `${firstFailure[1]} ${t("未通过")}`,
    typeof card?.hardChecks?.delivery === "boolean" &&
      `${t("交付检查")} ${card.hardChecks.delivery ? t("通过") : t("未通过")}`,
    typeof target.wallSeconds === "number" ? `${t("已用时")} ${clock(target.wallSeconds)}` : "",
  ].filter(Boolean).join(" · ");
  const title = confirmed ? t("已人工定版") + " · " + t("已入库")
    : `${t("建模目标")} · ${target.met ? t("达标") : t("未达标")}`;
  return <GateBar title={title} sub={ready ? (
    <details className="wf-quality">
      <summary>{details}</summary>
      <p>{t("评分仅供参考。验收依据实际画面、部件检查、装配和转台审片。")}</p>
      <div className="wf-quality-grid">
        <dl aria-label={t("综合评分")}>{axes.map(([key, label]) => {
          const row = card.axes[key];
          return <div key={key}><dt>{label}</dt><dd>{row ? grade(row.points, row.weight) : t("未评分")}</dd></div>;
        })}</dl>
        <dl aria-label={t("建模目标")}>{gates.map(([key, label]) => (
          <div key={key}><dt>{label}</dt><dd className={card.hardChecks[key] === true ? "" : "is-missing"}>
            {card.hardChecks[key] === true ? t("通过") : card.hardChecks[key] === false ? t("未通过") : t("待验证")}
          </dd></div>
        ))}</dl>
      </div>
    </details>
  ) : <span title={details}>{details}</span>}>
    <ReviewSuggestions value={suggestions} />
    <ModelInspection runId={runId} target={target} />
  </GateBar>;
}
