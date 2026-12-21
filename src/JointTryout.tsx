import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { AlertTriangle, ChevronDown, GripVertical, Pause, Play, RotateCcw } from "lucide-react";
import { apiJson } from "./coreApi";
import { formatList, formatNumber, useT } from "./i18n";
import type { ViewerJointApi } from "./ModelViewer";
import {
  clampJointValue, formatJointValue, hitsAt, jointKindLabel, jointLimits, jointStep, sweepPhase, sweepValue,
  trackSegments, type CheckedJoint, type JointValues,
} from "./modelJoints";

// One back-and-forth (or one wheel turn) per period for every joint, so a screen recording loops.
const DEMO_PERIOD_S = 4.5;

/** Drop the prefix all part names share ("treasure_chest_lid" -> "lid"), keeping the full name in titles. */
export function shortNames(names: string[]): (name: string) => string {
  const unique = [...new Set(names)];
  if (unique.length < 2) return (name) => name;
  let prefix = unique[0];
  for (const name of unique) while (!name.startsWith(prefix)) prefix = prefix.slice(0, -1);
  const cut = Math.max(...[..."_- ."].map((sep) => prefix.lastIndexOf(sep))) + 1;
  return (name) => (cut > 0 && name.length > cut ? name.slice(cut) : name);
}

/** The number a joint shows (degrees, or centimetres for a slide) and its unit, kept apart for the number field. */
export function jointReadout(joint: CheckedJoint, value: number): { number: string; unit: string } {
  const shown = joint.type === "slide" ? value * 100 : value;
  return {
    number: formatNumber(Math.abs(shown) < 0.05 ? 0 : shown, { minimumFractionDigits: 1, maximumFractionDigits: 1 }),
    unit: joint.type === "slide" ? "cm" : "°",
  };
}

/** A limit label under a track end: "0°", "-40°", "2.0 cm". */
function limitLabel(joint: CheckedJoint, value: number): string {
  if (joint.type === "slide") return `${formatNumber(value * 100, { maximumFractionDigits: 1, minimumFractionDigits: value === 0 ? 0 : 1 })} cm`;
  return `${formatNumber(value, { maximumFractionDigits: 1 })}°`;
}

export type JointTryoutState = ReturnType<typeof useJointTryout>;

/**
 * Joint try-out state for one asset: loads the checked joints, poses the viewer, tints colliding parts, and runs
 * the demo sweep. The dock, the stage callout, the parts list and the status line all read it.
 */
export function useJointTryout(
  assetId: string | null,
  api: ViewerJointApi | null,
  onError?: (message: string) => void,
) {
  const [joints, setJoints] = useState<CheckedJoint[]>([]);
  const [error, setError] = useState<string>("");
  const [values, setValues] = useState<JointValues>({});
  const [demo, setDemo] = useState(false);
  const [focus, setFocus] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const valuesRef = useRef(values);
  valuesRef.current = values;
  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;

  useEffect(() => {
    setJoints([]);
    setError("");
    setValues({});
    setDemo(false);
    setSelected(null);
    if (!assetId) return;
    const ctrl = new AbortController();
    apiJson<{ joints?: CheckedJoint[] }>("/assets/" + encodeURIComponent(assetId) + "/joints", { signal: ctrl.signal })
      .then((res) => {
        if (!ctrl.signal.aborted) {
          setJoints(Array.isArray(res.joints) ? res.joints : []);
          setError("");
        }
      })
      .catch((err) => {
        if (ctrl.signal.aborted) return;
        const msg = err instanceof Error ? err.message : String(err);
        setError(msg);
        onErrorRef.current?.(msg);
      });
    return () => ctrl.abort();
  }, [assetId]);

  useEffect(() => {
    if (!api) return;
    api.pose(joints, values);
  }, [api, joints, values]);
  useEffect(() => () => { api?.pose([], {}); api?.tint([], []); }, [api]);

  // Browser tests read part positions through this; it is only set under automation.
  useEffect(() => {
    if (!api || typeof navigator === "undefined" || !navigator.webdriver) return;
    const w = window as Window & { __assetStudioJoints?: ViewerJointApi };
    w.__assetStudioJoints = api;
    return () => { if (w.__assetStudioJoints === api) delete w.__assetStudioJoints; };
  }, [api]);

  const moving = useMemo(() => joints.filter((j) => j.type !== "fixed"), [joints]);
  const short = useMemo(() => shortNames(joints.flatMap((j) => [j.name, ...(j.hits ?? []).map((h) => h.with)])), [joints]);
  const valueOf = (j: CheckedJoint) => values[j.name] ?? 0;

  const colliding = moving.flatMap((j) => {
    const hits = hitsAt(j, valueOf(j));
    return hits.length ? [j.name, ...hits.map((h) => h.with)] : [];
  });
  const tintKey = JSON.stringify([[...new Set(colliding)].sort(), focus]);
  useEffect(() => {
    if (!api) return;
    const [red, hovered] = JSON.parse(tintKey) as [string[], string | null];
    api.tint(red, hovered ? [hovered] : []);
  }, [api, tintKey]);

  useEffect(() => {
    if (!demo || !moving.length) return;
    const phases = new Map(moving.map((j) => [j.name, sweepPhase(j, valuesRef.current[j.name] ?? 0)]));
    let raf = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const turn = ((now - start) / 1000 / DEMO_PERIOD_S) * 2 * Math.PI;
      setValues(Object.fromEntries(moving.map((j) => [j.name, sweepValue(j, phases.get(j.name)! + turn)])));
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [demo, moving]);

  const set = (j: CheckedJoint, v: number) => {
    setDemo(false);
    setValues((prev) => ({ ...prev, [j.name]: clampJointValue(j, v) }));
  };
  const byName = (name: string | null) => (name ? moving.find((j) => j.name === name) ?? null : null);
  return {
    moving,
    error,
    values,
    valueOf,
    set,
    short,
    demo,
    toggleDemo: () => setDemo((d) => !d),
    resetAll: () => { setDemo(false); setValues({}); },
    atRest: moving.every((j) => valueOf(j) === 0),
    setFocus,
    selected: byName(selected),
    select: setSelected,
    jointOf: byName,
  };
}

/** Number field of a joint row: grip to scrub, typed value, unit. */
function JointValueField({ joint, value, label, onChange }: {
  joint: CheckedJoint; value: number; label: string; onChange: (v: number) => void;
}) {
  const { number, unit } = jointReadout(joint, value);
  const [draft, setDraft] = useState<string | null>(null);
  const [scrubbing, setScrubbing] = useState(false);
  const drag = useRef<{ x: number; start: number } | null>(null);
  const [lo, hi] = jointLimits(joint);
  const perPx = (hi - lo) / 240;
  const scale = joint.type === "slide" ? 100 : 1;
  const commit = () => {
    if (draft === null) return;
    const parsed = Number(draft.replace(/\s/g, "").replace(",", "."));
    if (Number.isFinite(parsed)) onChange(parsed / scale);
    setDraft(null);
  };
  const down = (e: ReactPointerEvent<HTMLSpanElement>) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { x: e.clientX, start: value };
    setScrubbing(true);
  };
  const move = (e: ReactPointerEvent<HTMLSpanElement>) => {
    if (!drag.current) return;
    onChange(drag.current.start + (e.clientX - drag.current.x) * perPx);
  };
  const up = () => {
    drag.current = null;
    setScrubbing(false);
  };
  return (
    <span className={"nf cmp" + (scrubbing ? " is-scrub" : "")}>
      <span className="scrub" aria-hidden="true" onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up}>
        <GripVertical className="i" />
      </span>
      <input
        className="v"
        type="text"
        inputMode="decimal"
        aria-label={label}
        value={draft ?? number}
        onFocus={(e) => { setDraft(number); requestAnimationFrame(() => e.target.select()); }}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === "Enter") { commit(); (e.target as HTMLInputElement).blur(); }
          if (e.key === "Escape") { setDraft(null); (e.target as HTMLInputElement).blur(); }
        }}
      />
      <span className={"u" + (unit === "°" ? " deg" : "")}>{unit}</span>
    </span>
  );
}

/**
 * Try-motion dock under the stage (SPEC §7): a 36 px header with the legend, demo and reset; one 38 px row per
 * moving joint with the value on the name line, the limits under the track ends, the colliding stretch hatched red
 * with its onset value, and a dotted track plus tag while the joint is unverified. Scrolls beyond four rows.
 */
export default function TryMotionDock({
  tryout,
  collapsed,
  onCollapse,
}: {
  tryout: JointTryoutState;
  collapsed: boolean;
  onCollapse: (next: boolean) => void;
}) {
  const t = useT();
  const { moving, valueOf, set, short, demo, toggleDemo, resetAll, atRest, setFocus, selected, select } = tryout;
  if (!moving.length) return null;
  const unverified = moving.filter((j) => j.verified === false).length;
  const summary = [
    selected ? `${short(selected.name)} ${formatJointValue(selected, valueOf(selected))}` : "",
    unverified ? t("{n} 项未校验", { n: unverified }) : "",
  ].filter(Boolean).join(" · ");

  return (
    <section className={"plate dock" + (collapsed ? " is-collapsed" : "")} aria-label={t("试动")}>
      <div className="dock-head">
        <button type="button" className="ibtn cmp" aria-expanded={!collapsed}
          aria-label={collapsed ? t("展开试动") : t("收起试动")} title={collapsed ? t("展开试动") : t("收起试动")}
          onClick={() => onCollapse(!collapsed)}>
          <ChevronDown className="i disc" style={collapsed ? { transform: "rotate(-90deg)" } : undefined} />
        </button>
        <span className="plate-title">{t("试动")}</span>
        <span className="plate-sub">{t("{n} 个活动部件", { n: moving.length })}</span>
        {collapsed ? (
          summary && <span className="summary">{summary}</span>
        ) : (
          <>
            <span className="sep-v" aria-hidden="true" />
            <div className="legend" aria-hidden="true">
              <span><i className="swatch ok" />{t("不碰撞")}</span>
              <span><i className="swatch hit" />{t("会碰撞")}</span>
              <span><i className="swatch unk" />{t("未校验")}</span>
            </div>
          </>
        )}
        <span className="spacer" />
        <button type="button" className="btn btn-quiet has-icon" aria-pressed={demo} onClick={toggleDemo}
          title={t("在不碰撞的范围内来回活动所有部件")}>
          {demo ? <Pause className="i" /> : <Play className="i" />}{t("演示")}
        </button>
        <button type="button" className="btn btn-quiet has-icon" disabled={atRest && !demo} onClick={resetAll}>
          <RotateCcw className="i" />{t("全部复位")}
        </button>
      </div>
      {!collapsed && (
        <div className={"joints" + (moving.length > 4 ? " is-scroll" : "")}>
          {moving.map((j) => {
            const value = valueOf(j);
            const [lo, hi] = jointLimits(j);
            const span = hi - lo || 1;
            const pct = (v: number) => ((v - lo) / span) * 100;
            const hits = hitsAt(j, value);
            const name = short(j.name);
            const kind = jointKindLabel[j.type];
            const segments = trackSegments(j);
            const isSelected = selected?.name === j.name;
            return (
              <div
                key={j.name}
                className={"joint" + (isSelected ? " is-selected" : "") + (hits.length ? " is-hit" : "")}
                data-joint={j.name}
                onPointerDown={() => select(j.name)}
                onPointerEnter={() => setFocus(j.name)}
                onPointerLeave={() => setFocus((f) => (f === j.name ? null : f))}
                onFocus={() => { setFocus(j.name); select(j.name); }}
                onBlur={(e) => { if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setFocus(null); }}
              >
                <span className="name">
                  <b title={j.name}>{name}</b>
                  <span className="tag">{kind}</span>
                  {value !== 0 && (
                    <button type="button" className="ibtn cmp" aria-label={t("复位 {name}", { name })} title={t("复位")}
                      onClick={() => set(j, 0)}>
                      <RotateCcw className="i sm" />
                    </button>
                  )}
                </span>
                <div className="rail-t">
                  <input type="range" min={lo} max={hi} step={jointStep(j)} value={value}
                    aria-label={t("{name}（{kind}）", { name, kind })} aria-valuetext={formatJointValue(j, value)}
                    onChange={(e) => set(j, Number(e.target.value))} />
                  <div className={"track" + (j.verified === false ? " unverified" : "")}>
                    {lo < 0 && hi > 0 && <span className="zero" style={{ left: pct(0) + "%" }} />}
                    {segments.filter((s) => s.state === "hit").map((s) => (
                      <div key={s.from} className="collide" style={{ left: pct(s.from) + "%", width: pct(s.to) - pct(s.from) + "%" }} />
                    ))}
                    {segments.filter((s) => s.state === "hit" && s.from > lo).map((s) => (
                      <i key={"o" + s.from} className="onset" style={{ left: pct(s.from) + "%" }} />
                    ))}
                    <div className={"knob" + (isSelected ? " sel" : "")} style={{ left: pct(value) + "%" }} />
                  </div>
                  <div className="lims">
                    <span className="lo">{limitLabel(j, lo)}</span>
                    {segments.filter((s) => s.state === "hit" && s.from > lo).map((s) => (
                      <span key={s.from} className="on" style={{ left: pct(s.from) + "%" }}>{limitLabel(j, s.from)}</span>
                    ))}
                    {hits.length > 0 ? (
                      <span className="mid">
                        <span className="tag bad joint-hit">
                          <AlertTriangle className="i" />
                          {t("撞到 {parts}", { parts: formatList(hits.map((h) => short(h.with))), n: hits.length })}
                        </span>
                      </span>
                    ) : j.verified === false && (
                      <span className="mid">
                        <span className="tag warn" title={t("运动检查没有完成，碰撞情况未知")}>
                          <AlertTriangle className="i" />{t("未校验 · 尚未做碰撞检测")}
                        </span>
                      </span>
                    )}
                    <span className="hi">{limitLabel(j, hi)}</span>
                  </div>
                </div>
                <JointValueField joint={j} value={value} label={t("{name} 的数值", { name })} onChange={(v) => set(j, v)} />
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
