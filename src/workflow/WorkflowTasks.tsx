import { useEffect, useState } from "react";
import { Workflow } from "lucide-react";
import { useT } from "../i18n";
import { MenuButton, type MenuEntry } from "../shell/Menu";
import { workflowApi } from "./api";
import { goesOn, isActiveStatus } from "./useWorkflow";
import { loadDefinitions } from "./definitions";
import type { RunStatus, WorkflowDefinition, WorkflowDomain, WorkflowRunSummary } from "./types";
import { WORKSHOPS, workshopName } from "./workshops";

const POLL_MS = 5000;
const RECENT_S = 24 * 3600;

interface Rows {
  waiting: WorkflowRunSummary[];
  active: WorkflowRunSummary[];
  recent: WorkflowRunSummary[];
  /** Runs that came after the rows were put in order. */
  later: WorkflowRunSummary[];
  load?: WorkflowRunSummary["workers"];
}

const awaitingReview = (r: WorkflowRunSummary) => r.pending > 0 || r.status === "waiting_human";

/** Newest first, what goes on before what has ended. One that cannot go on here stays among those until a person ends it. */
function arranged(runs: WorkflowRunSummary[]): Rows {
  const all = [...runs].sort((a, b) => b.updatedAt - a.updatedAt);
  const active = all.filter(goesOn);
  const now = Date.now() / 1000;
  return {
    waiting: active.filter(awaitingReview), active: active.filter(r => !awaitingReview(r)), later: [],
    recent: all.filter((r) => !goesOn(r) && (isActiveStatus(r.status) || now - r.updatedAt < RECENT_S)),
    load: active.find((r) => r.workers)?.workers,
  };
}

/** The same rows in the same places, with what is known of them now. New runs come last, so that no row moves under the pointer. */
function held(rows: Rows, runs: WorkflowRunSummary[]): Rows {
  const known = new Map(runs.map((r) => [r.id, r]));
  const same = (list: WorkflowRunSummary[]) => list.map((r) => known.get(r.id) ?? r);
  const there = new Set([...rows.waiting, ...rows.active, ...rows.recent, ...rows.later].map((r) => r.id));
  const fresh = arranged(runs);
  return {
    waiting: same(rows.waiting), active: same(rows.active), recent: same(rows.recent),
    later: [...same(rows.later), ...[...fresh.waiting, ...fresh.active, ...fresh.recent].filter((r) => !there.has(r.id))],
    load: rows.load && (fresh.load ?? rows.load),
  };
}

/**
 * Every workflow of the open project in one place, in the top bar: the ones going on (several can run at once, a
 * workshop shows one of them) and the ones that finished today. Picking one opens its workshop on that run. Below them
 * the workflows each workshop has, whether or not one runs: picking a workshop opens its flow chart.
 */
export default function WorkflowTasks({ onOpen, onChart }: { onOpen: (run: WorkflowRunSummary) => void; onChart: (domain: WorkflowDomain) => void }) {
  const t = useT();
  const [runs, setRuns] = useState<WorkflowRunSummary[] | null>(null);
  const [rows, setRows] = useState<Rows | null>(null);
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
          setRows((now) => (now ? held(now, got) : arranged(got)));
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

  const active = (runs ?? []).filter(goesOn);
  const waiting = active.filter(awaitingReview);
  const attention = waiting.length || active.some(r => r.status === "interrupted");

  // The name of the app's own workflow says nothing the workshop's does not.
  const other = (r: WorkflowRunSummary) => !defs.some((d) => d.id === r.workflow);
  const row = (r: WorkflowRunSummary): MenuEntry => ({
    label: r.requestText || r.title || workshopName(r.domain),
    meta: [workshopName(r.domain), other(r) ? r.workflowLabel ?? r.workflow : null, r.currentLabel,
      r.status === "queued" && r.workers && r.workers.active >= r.workers.limit && r.workers.pending > 0 ? t("并发已满") : null,
      r.userApproved ? t("已人工定版") : null,
      r.status === "completed" && r.passed === false ? (r.userApproved ? t("整机复核") + " · " : "") + t("未达标")
        : isActiveStatus(r.status) && !r.fits ? t("不能接着做") : status(r.pending > 0 ? "waiting_human" : r.status)]
      .filter(Boolean).join(" · "),
    onSelect: () => onOpen(r),
  });
  const entries: MenuEntry[] = [];
  const load = rows?.load;
  if (load) {
    const memory = load.availableGiB === null ? "?" : load.availableGiB.toFixed(2) + " GiB";
    entries.push({ type: "label", label: t("运行 {busy}/{max} · 排队 {count} · 可用内存 {free}", {
      busy: String(load.active), max: String(load.limit), count: String(load.pending), free: load.lowMemory ? "⚠ " + memory : memory,
    }) });
  }
  if (rows?.waiting.length) entries.push({ type: "label", label: t("待确认") + " · " + rows.waiting.length }, ...rows.waiting.map(row));
  if (rows?.active.length) entries.push({ type: "label", label: t("进行中") }, ...rows.active.map(row));
  if (rows?.recent.length) {
    if (entries.length) entries.push({ type: "separator" });
    entries.push({ type: "label", label: t("最近结束") }, ...rows.recent.map(row));
  }
  if (!entries.length) entries.push({ type: "label", label: !rows ? loadError || t("检测中") : rows.later.length ? t("打开列表时没有在运行的工作流") : t("现在没有在运行的工作流") });
  const shops = WORKSHOPS.filter(([domain]) => defs.some((d) => d.domain === domain));
  if (shops.length) {
    entries.push({ type: "separator" }, { type: "label", label: t("各工坊的工作流") }, ...shops.map(([domain, Icon]): MenuEntry => ({
      label: workshopName(domain), icon: <Icon className="i" />, onSelect: () => onChart(domain),
    })));
  }
  if (rows?.later.length) entries.push({ type: "separator" }, { type: "label", label: t("打开列表后新增的") }, ...rows.later.map(row));
  if (rows && loadError) entries.push({ type: "separator" }, { type: "label", label: loadError });

  return (
    <MenuButton
      className="cell shell-cell-workflow"
      label={t("工作流任务")}
      title={loadError || t("工作流任务")}
      align="start"
      entries={entries}
      onOpen={() => setRows(runs && arranged(runs))}
    >
      <span className={"dot " + (loadError ? "bad" : attention ? "warn" : active.length ? "ok" : "")} />
      <Workflow className="i xs" />
      <span className="shell-cell-workflow-text">{t("工作流")}</span>
      {active.length > 0 && <span className="num">{active.length}</span>}
      {waiting.length > 0 && <span className="shell-cell-workflow-text num">{t("待确认")} {waiting.length}</span>}
    </MenuButton>
  );
}
