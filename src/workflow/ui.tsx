import { useEffect, useRef, useState, type ReactNode, type RefObject } from "react";
import { createPortal } from "react-dom";
import { ChevronDown, X } from "lucide-react";
import { useT } from "../i18n";
import { loadWorkflowFile } from "./api";
import type { NodeStatus, PolicyMode, RunStatus } from "./types";
import "./workflow.css";

export const clock = (seconds: number) => {
  const s = Math.max(0, Math.floor(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
};

const blobs = new Map<string, Promise<string>>();
/** An image or a sound the daemon serves behind the app's authorised request; data and blob URLs pass through. */
export function useDaemonImageState(path: string | undefined | null): { url: string | null; failed: boolean } {
  const [state, setState] = useState<{ path: string | null; url: string | null; failed: boolean }>(() => ({
    path: path ?? null,
    url: path && /^(data|blob):/.test(path) ? path : null,
    failed: false,
  }));
  useEffect(() => {
    if (!path) { setState({ path: null, url: null, failed: false }); return; }
    if (/^(data|blob):/.test(path)) { setState({ path, url: path, failed: false }); return; }
    let alive = true;
    setState({ path, url: null, failed: false });
    let job = blobs.get(path);
    if (!job) {
      job = loadWorkflowFile(path.replace(/^\/__studio\/api/, "")).then((buf) => URL.createObjectURL(new Blob([buf])));
      blobs.set(path, job);
      job.catch(() => blobs.delete(path));
      if (blobs.size > 80) blobs.delete(blobs.keys().next().value as string);
    }
    job
      .then((u) => { if (alive) setState({ path, url: u, failed: false }); })
      .catch(() => { if (alive) setState({ path, url: null, failed: true }); });
    return () => { alive = false; };
  }, [path]);
  if (!path || state.path !== path) return { url: null, failed: false };
  return { url: state.url, failed: state.failed };
}

export function useDaemonImage(path: string | undefined | null): string | null {
  return useDaemonImageState(path).url;
}

/**
 * A picture or sound of a review request as a daemon address. The daemon gives paths relative to the run's folder
 * (`draw/wall/1/crop.png`); those are served below the run's file route. Routes and data/blob/http URLs pass through.
 */
export function runFileUrl(runId: string, ref: string | undefined | null): string | undefined {
  if (!ref) return undefined;
  if (/^(data|blob|https?):/.test(ref) || ref.startsWith("/")) return ref;
  return `/workflow/runs/${encodeURIComponent(runId)}/files/${ref.split("/").map(encodeURIComponent).join("/")}`;
}

/** Whether an element has come into view, for pictures of long lists that are loaded only then. */
export function useSeen<T extends Element>(): [RefObject<T | null>, boolean] {
  const ref = useRef<T>(null);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    if (seen || !ref.current) return;
    const observer = new IntersectionObserver((entries) => { if (entries.some((entry) => entry.isIntersecting)) setSeen(true); });
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, [seen]);
  return [ref, seen];
}

export function DaemonImage({ src, alt, className }: { src?: string | null; alt: string; className?: string }) {
  const t = useT();
  const { url, failed } = useDaemonImageState(src);
  if (failed) return <span role="alert" className={className}>{t("图像读取失败")}</span>;
  return url ? <img src={url} alt={alt} className={className} /> : null;
}

export function modeLabel(mode: PolicyMode, t: (s: string) => string): string {
  return mode === "auto" ? t("无人托管") : mode === "key" ? t("关键处确认") : mode === "every" ? t("每步确认") : t("自定义");
}

export function ModePicker({ value, onChange, label, width, extra, disabled }: {
  value: string;
  onChange: (v: string) => void;
  label: string;
  width?: number;
  extra?: Array<[string, string]>;
  disabled?: boolean;
}) {
  const t = useT();
  const opts: Array<[string, string]> = [
    ...(extra ?? []),
    ["auto", t("无人托管")], ["key", t("关键处确认")], ["every", t("每步确认")],
  ];
  const shown = opts.find((o) => o[0] === value) ?? (value === "custom" ? ["custom", t("自定义")] : opts[0]);
  const all = value === "custom" && !opts.some((o) => o[0] === "custom") ? [["custom", t("自定义")] as [string, string], ...opts] : opts;
  return (
    <label className={"input select" + (disabled ? " is-disabled" : "")} style={width ? { width } : undefined}>
      <span className="sel-val">{shown[1]}</span>
      <ChevronDown className="i chev" aria-hidden="true" />
      <select aria-label={label} value={value} disabled={disabled} onChange={(e) => onChange(e.target.value)}>
        {all.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
      </select>
    </label>
  );
}

/** What lies over the whole page: Escape or a click beside it closes it. */
export function Layer({ onClose, children }: { onClose: () => void; children: ReactNode }) {
  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") { e.stopPropagation(); onClose(); } };
    window.addEventListener("keydown", key, true);
    return () => window.removeEventListener("keydown", key, true);
  }, [onClose]);
  return createPortal(
    <div className="dr"><div className="modal-layer" style={{ zIndex: 85 }}>
      <div className="scrim" onClick={onClose} aria-hidden="true" />
      {children}
    </div></div>,
    document.body,
  );
}

export function Modal({ label, onClose, children, wide }: { label: string; onClose: () => void; children: ReactNode; wide?: boolean }) {
  const t = useT();
  return (
    <Layer onClose={onClose}>
      <div className="wf-lightbox" role="dialog" aria-modal="true" aria-label={label} style={wide ? undefined : { width: "min(720px, 94vw)" }}>
        <div className="lb-head">{label}<span className="spacer" />
          <button type="button" className="ibtn" aria-label={t("关闭")} onClick={onClose} autoFocus><X className="i" /></button>
        </div>
        {children}
      </div>
    </Layer>
  );
}

/** An enlarged picture: it fits the window, and a click shows it in its own size. `children` stand below it. */
export function LargePicture({ src, label, children }: { src?: string | null; label: string; children?: ReactNode }) {
  const t = useT();
  const [whole, setWhole] = useState(true);
  return (
    <figure className={whole ? undefined : "is-own-size"}>
      <button type="button" aria-pressed={!whole} aria-label={t("放大 {name}", { name: label })} onClick={() => setWhole(!whole)}>
        <DaemonImage src={src} alt={label} />
      </button>
      {children}
    </figure>
  );
}

export const stageStatus = (s: NodeStatus): NodeStatus => s;
export const isTerminal = (s: RunStatus) => s === "completed" || s === "failed" || s === "cancelled";
