import { useEffect, useState } from "react";
import { Workflow } from "lucide-react";
import { useT } from "../i18n";
import { MenuButton, type MenuEntry } from "../shell/Menu";
import { workflowApi } from "./api";
import { isActiveStatus } from "./useWorkflow";
import { loadDefinitions, offersOf } from "./definitions";
import type { RunStatus, WorkflowDefinition, WorkflowDomain, WorkflowRunSummary } from "./types";
import { WORKSHOPS, workshopName } from "./workshops";

const POLL_MS = 5000;
const RECENT_S = 24 * 3600;

/**
 * Every workflow of the open project in one place, in the top bar: the ones going on (several can run at once, a
 * workshop shows one of them) and the ones that finished today. Picking one opens its workshop on that run. Below them
 * the workflows each workshop has, whether or not one runs: picking a workshop opens its flow chart.
 */
export default function WorkflowTasks({ onOpen, onChart }: { onOpen: (run: WorkflowRunSummary) => void; onChart: (domain: WorkflowDomain) => void }) {
  const t = useT();
  const [runs, setRuns] = useState<WorkflowRunSummary[] | null>(null);
  const [defs, setDefs] = useState<WorkflowDefinition[]>([]);
  const [loadError, setLoadError] = useState<string>("");

  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const load = async () => {
      try {
        const [got, known] = await Promise.all([workflowApi.allRuns(150), loadDefinitions()]);
        if (alive) {
          setDefs(known);
          setRuns(got);
          setLoadError("");
        }
      } catch (err) {
        if (alive) setLoadError(err instanceof Error ? err.message : String(err));
      }
      if (alive) timer = setTimeout(load, POLL_MS);
    };
    void load();
    return () => { alive = false; if (timer) clearTimeout(timer); };
  }, []);

  const status = (s: RunStatus): string => ({
    queued: t("排队中"), running: t("进行中"), waiting_children: t("等待子任务"), waiting_human: t("等你确认"),
    interrupted: t("已中断"), completed: t("已完成"), failed: t("失败"), cancelled: t("已停止"),
  } as Record<RunStatus, string>)[s] ?? s;

  const all = [...(runs ?? [])].sort((a, b) => b.updatedAt - a.updatedAt);
  const active = all.filter((r) => isActiveStatus(r.status));
  const now = Date.now() / 1000;
  const recent = all.filter((r) => !isActiveStatus(r.status) && now - r.updatedAt < RECENT_S);
  const waiting = active.filter((r) => r.pending > 0 || r.status === "waiting_human" || r.status === "interrupted");

  // In a workshop with one workflow its name says nothing the workshop's does not.
  const several = (r: WorkflowRunSummary) => defs.filter((d) => d.domain === r.domain).length > 1 || !defs.some((d) => d.id === r.workflow);
  const row = (r: WorkflowRunSummary): MenuEntry => ({
    label: r.title || workshopName(r.domain),
    meta: [workshopName(r.domain), several(r) ? r.workflowLabel ?? r.workflow : null, r.currentLabel,
      r.status === "queued" && r.workers && r.workers.active >= r.workers.limit && r.workers.pending > 0 ? t("并发已满") : null,
      r.status === "completed" && r.passed === false ? t("未达标") : status(r.pending > 0 ? "waiting_human" : r.status)]
      .filter(Boolean).join(" · "),
    onSelect: () => onOpen(r),
  });
  const entries: MenuEntry[] = [];
  if (loadError) entries.push({ type: "label", label: loadError });
  const load = active.find((r) => r.workers)?.workers;
  if (load) {
    const memory = load.availableGiB === null ? "?" : load.availableGiB.toFixed(2) + " GiB";
    entries.push({ type: "label", label: t("运行 {busy}/{max} · 排队 {count} · 可用内存 {free}", {
      busy: String(load.active), max: String(load.limit), count: String(load.pending), free: load.lowMemory ? "⚠ " + memory : memory,
    }) });
  }
  if (active.length) entries.push({ type: "label", label: t("进行中") }, ...active.map(row));
  if (recent.length) {
    if (entries.length) entries.push({ type: "separator" });
    entries.push({ type: "label", label: t("最近结束") }, ...recent.map(row));
  }
  if (!entries.length) entries.push({ type: "label", label: runs === null ? t("检测中") : t("现在没有在运行的工作流") });
  const shops = WORKSHOPS.map(([domain, Icon]) => ({ domain, Icon, own: offersOf(defs, [], domain) })).filter((s) => s.own.length > 0);
  if (shops.length) {
    entries.push({ type: "separator" }, { type: "label", label: t("各工坊的工作流") }, ...shops.map(({ domain, Icon, own }): MenuEntry => ({
      label: workshopName(domain), icon: <Icon className="i" />, meta: own.map((d) => d.label).join(t("、")), onSelect: () => onChart(domain),
    })));
  }

  return (
    <MenuButton
      className="cell shell-cell-workflow"
      label={t("工作流任务")}
      title={loadError || t("工作流任务")}
      align="start"
      entries={entries}
    >
      <span className={"dot " + (loadError ? "bad" : waiting.length ? "warn" : active.length ? "ok" : "")} />
      <Workflow className="i xs" />
      <span className="shell-cell-workflow-text">{t("工作流")}</span>
      {active.length > 0 && <span className="num">{active.length}</span>}
    </MenuButton>
  );
}
