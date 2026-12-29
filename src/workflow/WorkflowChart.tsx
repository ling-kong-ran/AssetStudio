import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Cpu, Globe, Hand, Sparkles } from "lucide-react";
import { apiJson } from "../coreApi";
import { useT } from "../i18n";
import { presetName, type PresetEntry } from "../presets";
import { messageOf } from "../useProduction";
import type { WorkflowDefinition, WorkflowNode, WorkflowStage } from "./types";

interface Box { l: number; r: number; t: number; b: number; x: number; y: number }
type Step = Pick<WorkflowNode, "id" | "label" | "stage" | "by">;

export function whoOf(by: WorkflowNode["by"], t: (s: string) => string) {
  if (by === "ai") return { Icon: Sparkles, label: t("AI") };
  if (by === "paid") return { Icon: Globe, label: t("外部服务") };
  if (by === "person") return { Icon: Hand, label: t("你") };
  return { Icon: Cpu, label: t("程序") };
}

/**
 * The picture of a workflow: a column per stage, its steps below each other, the way on between them and, dashed, the
 * ways back. The same for a run and for a workflow that is only looked at; `look` says how one step appears.
 */
export function WorkflowChart<S extends Step>({ stages, steps, links, picked, onPick, look, went, stamp, head, trace }: {
  stages: WorkflowStage[];
  steps: S[];
  /** Where each step goes on to and back to. Without them the steps follow one another. */
  links: WorkflowDefinition["nodes"] | undefined;
  picked: string | undefined;
  onPick: (id: string) => void;
  look: (step: S) => { className?: string; title: string; mark: ReactNode; tail?: ReactNode };
  /** Whether a run has gone from one step to the other. */
  went?: (from: S, to: S) => boolean;
  /** Changes when what is drawn does: the picture is laid out again. */
  stamp: string;
  /** Read before the steps; it scrolls with them, and the chart begins at it until a step is picked. */
  head?: ReactNode;
  /** Live return paths scroll with the graph but do not override the current selection. */
  trace?: ReactNode;
}) {
  const canvas = useRef<HTMLDivElement>(null);
  const [paths, setPaths] = useState<Array<{ d: string; kind: "e" | "on" | "b" }>>([]);
  const returns = useMemo(() => (links ?? []).flatMap((n) => n.returnsTo.map((to) => [n.id, to] as const)), [links]);

  useLayoutEffect(() => {
    const c = canvas.current;
    if (!c) return;
    const draw = () => {
      const b = c.getBoundingClientRect();
      const box = (id: string): Box | null => {
        const el = c.querySelector(`[data-node="${CSS.escape(id)}"]`);
        if (!el) return null;
        const q = el.getBoundingClientRect();
        return { l: q.left - b.left, r: q.right - b.left, t: q.top - b.top, b: q.bottom - b.top, x: (q.left + q.right) / 2 - b.left, y: (q.top + q.bottom) / 2 - b.top };
      };
      const out: typeof paths = [];
      const forward = new Map(links?.map((n) => [n.id, n.nextNodes]));
      for (const [i, p] of steps.entries()) {
        const next = steps[i + 1];
        for (const id of forward.get(p.id) ?? (next ? [next.id] : [])) {
          const n = steps.find((item) => item.id === id);
          const A = box(p.id), B = box(id);
          if (!n || !A || !B) continue;
          const kind = went?.(p, n) ? "on" : "e";
          if (p.stage === n.stage || A.l === B.l) {
            const x = A.l - 10;
            out.push({ d: p.stage === n.stage && next === n ? 'M' + A.x + ' ' + A.b + 'V' + B.t
              : 'M' + A.l + ' ' + A.y + 'H' + x + 'V' + B.y + 'H' + B.l, kind });
            continue;
          }
          if (B.l - A.r > A.r - A.l) {
            out.push({ d: 'M' + A.r + ' ' + A.y + 'h10V-5H' + (B.l - 10) + 'V' + B.y + 'H' + B.l, kind });
            continue;
          }
          const m = (A.r + B.l) / 2, k = Math.min(6, Math.abs(A.y - B.y) / 2), up = B.y < A.y ? -1 : 1;
          out.push({ d: `M${A.r} ${A.y}H${m - k}Q${m} ${A.y} ${m} ${A.y + up * k}V${B.y - up * k}Q${m} ${B.y} ${m + k} ${B.y}H${B.l}`, kind });
        }
      }
      returns.forEach(([from, to], j) => {
        const f = box(from), tt = box(to);
        if (!f || !tt) return;
        const same = steps.find((n) => n.id === from)?.stage === steps.find((n) => n.id === to)?.stage;
        if (same || f.r === tt.r) {
          const x = f.r + 8 + (j % 2) * 4;
          out.push({ d: `M${f.r} ${f.y}H${x - 4}Q${x} ${f.y} ${x} ${f.y - 4}V${tt.y + 4}Q${x} ${tt.y} ${x - 4} ${tt.y}H${tt.r}`, kind: "b" });
        } else {
          const x = f.l - 8, y = tt.y - 6;
          out.push({ d: `M${f.l} ${f.y}H${x + 4}Q${x} ${f.y} ${x} ${f.y - 4}V${y + 4}Q${x} ${y} ${x - 4} ${y}H${tt.r}`, kind: "b" });
        }
      });
      setPaths(out);
    };
    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(c);
    return () => ro.disconnect();
  }, [links, returns, steps, stages, stamp]);

  // Keep the running step in view even in the short workshop layout.
  // Scroll just the chart, never the page, and respect explicit selections.
  const first = useRef(picked);
  const atHead = !!head && picked === first.current;
  useLayoutEffect(() => {
    if (atHead) return;
    const pane = canvas.current?.parentElement;
    const selected = canvas.current?.querySelector<HTMLElement>(".is-picked");
    if (!pane || !selected) return;
    const reveal = () => {
      const view = pane.getBoundingClientRect(), node = selected.getBoundingClientRect();
      const shift = (start: number, stop: number) => Math.min(0, start - 5) + Math.max(0, stop + 5);
      pane.scrollBy(shift(node.left - view.left, node.right - view.right),
        shift(node.top - view.top, node.bottom - view.bottom));
    };
    reveal();
    const resize = new ResizeObserver(reveal);
    resize.observe(pane);
    return () => resize.disconnect();
  }, [picked, atHead]);

  return (
    <div className="wf-gscroll">
      {head}
      {trace}
      <div className="wf-gcanvas" ref={canvas} style={{ gridTemplateColumns: `var(--wf-columns, repeat(${Math.max(1, stages.length)}, minmax(var(--wf-node-min, 148px), 1fr)))` }}>
        <svg className="wf-gedges" aria-hidden="true">
          {paths.map((p, i) => <path key={i} className={p.kind === "b" ? "b" : "e" + (p.kind === "on" ? " on" : "")} d={p.d} />)}
        </svg>
        {stages.map((s) => (
          <div key={s.id} className="wf-gcol">
            <div className="wf-gstage" title={s.label}>{s.label}</div>
            {steps.filter((n) => n.stage === s.id).map((n) => {
              const { className, title, mark, tail } = look(n);
              return (
                <button key={n.id} type="button" className={`wf-gnode${className ? " " + className : ""}${picked === n.id ? " is-picked" : ""}`}
                  data-node={n.id} aria-pressed={picked === n.id} onClick={() => onPick(n.id)} title={title}>
                  <span className="wf-mark">{mark}</span>
                  <span className="trunc">{n.label}</span>
                  <span className="spacer" />
                  {tail}
                </button>
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}

let skills: Promise<Map<string, PresetEntry>> | null = null;
function loadSkills(): Promise<Map<string, PresetEntry>> {
  skills ??= apiJson<{ presets: PresetEntry[] }>("/production/presets?family=skill")
    .then((got) => new Map(got.presets.map((p) => [p.id, p])))
    .catch((err) => { skills = null; throw err; });
  return skills;
}

/** What a step keeps, where work goes on after a stop, and the skills it hands to its model: as much of it as the workflow says. */
export function StepFacts({ saves, redo, uses, onSkill }: { saves: string; redo: string; uses: string[] | undefined; onSkill: () => void }) {
  const t = useT();
  const [known, setKnown] = useState<Map<string, PresetEntry>>(new Map());
  const [error, setError] = useState("");
  const wanted = (uses?.length ?? 0) > 0;
  useEffect(() => {
    if (!wanted) return;
    let alive = true;
    void loadSkills().then((got) => { if (alive) { setKnown(got); setError(""); } })
      .catch((err) => { if (alive) setError(messageOf(err)); });
    return () => { alive = false; };
  }, [wanted]);
  if (!saves && !redo && !wanted) return null;
  return (
    <dl>
      {saves && <><dt>{t("保存")}</dt><dd>{saves}</dd></>}
      {redo && <><dt>{t("中断后")}</dt><dd>{redo}</dd></>}
      {uses && wanted && <><dt>{t("用到的技能")}</dt><dd className="wf-skills">{uses.map((ref) => {
        const [skill, chapter] = ref.split("#")[0].split("/");
        const named = known.get(skill);
        return (
          <button key={ref} type="button" className="tag" title={t("{skill}：在设置里查看", { skill: ref })} onClick={onSkill}>
            {[named ? presetName(named) : skill, chapter].filter(Boolean).join(" · ")}
          </button>
        );
      })}{error && <span className="wf-fine" role="alert">{t("技能名称没有读到：{message}", { message: error })}</span>}</dd></>}
    </dl>
  );
}
