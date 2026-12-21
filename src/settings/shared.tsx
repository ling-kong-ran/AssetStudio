import { useState, type ReactNode } from "react";
import { Check, Copy, X } from "lucide-react";
import { useT } from "../i18n";

export type NoticeTone = "info" | "success" | "warning" | "error";

export function PaneHead({
  title,
  state,
  actions,
}: {
  title: ReactNode;
  state?: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <div className="sw-pane-head">
      <div className="sw-pane-titles">
        <h2 className="sw-pane-title">{title}</h2>
        {state && <div className="sw-pane-state trunc">{state}</div>}
      </div>
      {actions && <div className="sw-pane-actions">{actions}</div>}
    </div>
  );
}

export function SettingsSection({
  title,
  count,
  meta,
  actions,
  children,
}: {
  title: ReactNode;
  count?: ReactNode;
  meta?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="sw-sec">
      <div className="sw-sec-head">
        <h3 className="sw-sec-title">{title}</h3>
        {count !== undefined && count !== null && <span className="sw-sec-count num">{count}</span>}
        {meta && <span className="sw-sec-meta">{meta}</span>}
        {actions && <div className="sw-sec-actions">{actions}</div>}
      </div>
      <div className="sw-rows">{children}</div>
    </section>
  );
}

export function SettingsRow({
  label,
  htmlFor,
  help,
  top,
  children,
  className = "",
}: {
  label: ReactNode;
  htmlFor?: string;
  help?: ReactNode;
  top?: boolean;
  children: ReactNode;
  className?: string;
}) {
  return (
    <div className={"sw-row" + (top ? " is-top" : "") + (className ? " " + className : "")}>
      {htmlFor ? <label className="sw-row-label" htmlFor={htmlFor}>{label}</label> : <span className="sw-row-label">{label}</span>}
      <div className="sw-row-val">
        <div className="sw-row-ctrl">{children}</div>
        {help && <div className="sw-row-help">{help}</div>}
      </div>
    </div>
  );
}

/**
 * Monospace readout that truncates in the middle so both the root/host and filename/suffix remain readable.
 * Full value is always in the tooltip; optional copy button sits on the right.
 */
export function MiddleTruncate({
  value,
  copyLabel,
  onCopied,
  onCopyError,
  className = "",
}: {
  value: string;
  copyLabel?: string;
  onCopied?: () => void;
  onCopyError?: () => void;
  className?: string;
}) {
  const t = useT();
  const [copied, setCopied] = useState(false);

  // Keep tail compact so the head (root/host) stays visible alongside the filename/suffix in narrow columns.
  const splitAt = value.length > 18 ? Math.max(8, value.length - Math.min(13, Math.floor(value.length * 0.35))) : value.length;
  const head = value.slice(0, splitAt);
  const tail = value.slice(splitAt);

  function copy() {
    if (!navigator.clipboard?.writeText) {
      onCopyError?.();
      return;
    }
    void navigator.clipboard.writeText(value).then(
      () => {
        setCopied(true);
        onCopied?.();
        window.setTimeout(() => setCopied(false), 1600);
      },
      () => onCopyError?.(),
    );
  }

  return (
    <span className={"sw-mtrunc-wrap" + (className ? " " + className : "")}>
      <span className="sw-mtrunc mono" title={value}>
        <span className="sw-mtrunc-head">{head}</span>
        {tail && <span className="sw-mtrunc-tail">{tail}</span>}
      </span>
      {copyLabel && (
        <button
          type="button"
          className="ibtn cmp"
          aria-label={copied ? t("已复制") : copyLabel}
          title={copied ? t("已复制") : copyLabel}
          onClick={copy}
        >
          {copied ? <Check className="i sm" /> : <Copy className="i sm" />}
        </button>
      )}
    </span>
  );
}

/** In-row destructive / spend confirmation: consequence sentence + confirm + cancel, never a modal. */
export function InlineConfirm({
  message,
  confirmLabel,
  danger = true,
  busy = false,
  onConfirm,
  onCancel,
}: {
  message: string;
  confirmLabel?: string;
  danger?: boolean;
  busy?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  const t = useT();
  return (
    <div className="sw-confirm" role="group" aria-label={message}>
      <span className="sw-confirm-msg">{message}</span>
      <button
        type="button"
        className={danger ? "btn sw-btn-danger-quiet" : "btn btn-secondary"}
        disabled={busy}
        onClick={onConfirm}
      >
        {busy && <span className="spinner sm is-spinning" aria-hidden="true" />}
        {confirmLabel ?? t("确认")}
      </button>
      <button type="button" className="btn btn-quiet" disabled={busy} onClick={onCancel}>
        {t("取消")}
      </button>
    </div>
  );
}

export function SettingsNotice({
  tone,
  text,
  action,
  onClose,
}: {
  tone: NoticeTone;
  text: string;
  action?: ReactNode;
  onClose?: () => void;
}) {
  const t = useT();
  const cls =
    tone === "error" ? "banner error"
      : tone === "warning" ? "banner warning"
        : tone === "success" ? "banner success"
          : "banner";
  return (
    <div className={cls + " sw-notice"} role={tone === "error" ? "alert" : "status"} aria-live="polite">
      <span className="sw-notice-text">{text}</span>
      {action}
      {onClose && (
        <button type="button" className="ibtn cmp act" aria-label={t("关闭提示")} onClick={onClose}>
          <X className="i sm" />
        </button>
      )}
    </div>
  );
}
