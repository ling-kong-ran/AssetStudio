import { useEffect, useState } from "react";
import { CheckCircle2, ShieldAlert, Sparkles, X, ZoomIn } from "lucide-react";
import { apiBytes, apiJson, post } from "./coreApi";
import { t, tc, useT } from "./i18n";

export type ReviewDecision = "approve" | "reject" | "option";

function decisionOf(review: McpPendingReview, idx: number): ReviewDecision {
  return review.optionKinds?.[idx] ?? (idx === 0 ? "approve" : "option");
}

/** The daemon's default options (mcp_review.DEFAULT_OPTIONS) are stored in Chinese; an agent's own text passes through. */
function optionLabel(option: string): string {
  return tc(option);
}

export interface McpPendingReview {
  id: string;
  status: string;
  title: string;
  description: string;
  images: Array<{ label: string; dims?: string; url: string }>;
  options: string[];
  /** Decision of each option, from the daemon; the text is the agent's and is never parsed here. */
  optionKinds?: ReviewDecision[];
  targetTab?: string | null;
  createdAt: number;
  clientIp?: string;
  source?: string;
}

function ReviewImage({
  url,
  alt,
  onZoom,
}: {
  url: string;
  alt: string;
  onZoom: (src: string, title: string) => void;
}) {
  const t = useT();
  const [src, setSrc] = useState<string>("");
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let alive = true;
    let objUrl = "";
    setSrc("");
    setFailed(false);
    apiBytes(url)
      .then((buf) => {
        if (!alive) return;
        const lower = url.toLowerCase();
        const mime = lower.endsWith(".jpg") || lower.endsWith(".jpeg")
          ? "image/jpeg"
          : lower.endsWith(".webp")
            ? "image/webp"
            : "image/png";
        objUrl = URL.createObjectURL(new Blob([buf], { type: mime }));
        setSrc(objUrl);
      })
      .catch(() => {
        if (alive) {
          setSrc("");
          setFailed(true);
        }
      });
    return () => {
      alive = false;
      if (objUrl) URL.revokeObjectURL(objUrl);
    };
  }, [url]);

  if (failed) {
    return <div className="mcp-rev-img-loading" role="alert">{t("图像读取失败")}</div>;
  }

  if (!src) {
    return <div className="mcp-rev-img-loading">{t("正在加载高清预览图…")}</div>;
  }

  return (
    <button
      type="button"
      className="mcp-rev-img-btn"
      title={t("点击放大全屏核对细节")}
      onClick={() => onZoom(src, alt)}
    >
      <img src={src} alt={alt} />
      <span className="mcp-rev-zoom-badge">
        <ZoomIn size={12} /> {t("放大查看")}
      </span>
    </button>
  );
}

export default function McpReviewModal({
  review,
  onResponded,
}: {
  review: McpPendingReview;
  onResponded: (optionLabel: string) => void;
}) {
  const t = useT();
  const [note, setNote] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [zoomed, setZoomed] = useState<{ src: string; title: string } | null>(null);

  const submitDecision = async (option: string, idx: number) => {
    if (submitting) return;
    setSubmitting(true);
    try {
      const decision = decisionOf(review, idx);
      await apiJson(
        `/mcp/review/${encodeURIComponent(review.id)}/respond`,
        post({
          decision,
          selectedOption: option,
          note: note.trim(),
        }),
      );
      onResponded(optionLabel(option));
    } finally {
      setSubmitting(false);
    }
  };

  const sourceText =
    review.source === "tailscale"
      ? `Tailscale · ${review.clientIp || ""}`
      : review.source === "lan"
        ? t("局域网 · {ip}", { ip: review.clientIp || "" })
        : t("本机 AI Agent");

  return (
    <div
      className="mcp-rev-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={review.title}
    >
      <div className={`mcp-rev-modal ${review.images.length >= 3 ? "is-multi" : ""}`}>
        <header className="mcp-rev-head">
          <div className="mcp-rev-head-left">
            <span className="mcp-rev-pill">
              <Sparkles size={12} />
              {t("MCP 应用内审核确认")}
            </span>
            <span className="mcp-rev-src">{sourceText}</span>
          </div>
          <h3>{review.title}</h3>
          <p>{review.description}</p>
        </header>

        {review.images.length > 0 && (
          <div
            className={`mcp-rev-grid ${review.images.length === 1 ? "is-single" : review.images.length >= 3 ? "is-multi" : ""}`}
          >
            {review.images.map((img, i) => (
              <div key={img.url} className={`mcp-rev-card ${i === 0 ? "is-primary" : ""}`}>
                <div className="mcp-rev-card-head">
                  <strong>{img.label}</strong>
                  {img.dims && <span className="mcp-rev-dims">{img.dims}</span>}
                </div>
                <ReviewImage
                  url={img.url}
                  alt={img.label}
                  onZoom={(src, title) => setZoomed({ src, title })}
                />
              </div>
            ))}
          </div>
        )}

        <div className="mcp-rev-note-row">
          <input
            type="text"
            value={note}
            onChange={(e) => setNote(e.target.value)}
            placeholder={t("补充修改意见或逐组件批注（可选，例如：3号引擎排气管再粗一些 / 5号机炮增加双侧弹链，确认后将自动开始逐组件精雕）…")}
            disabled={submitting}
          />
        </div>

        <footer className="mcp-rev-actions">
          {review.options.map((opt, idx) => {
            const isPrimary = decisionOf(review, idx) === "approve";
            const isDanger = decisionOf(review, idx) === "reject";
            return (
              <button
                key={opt}
                type="button"
                disabled={submitting}
                className={`mcp-rev-btn ${isPrimary ? "is-primary" : isDanger ? "is-danger" : ""}`}
                onClick={() => void submitDecision(opt, idx)}
              >
                {isPrimary ? (
                  <CheckCircle2 size={14} />
                ) : isDanger ? (
                  <ShieldAlert size={14} />
                ) : null}
                <span>{submitting ? t("正在回传给 MCP Agent…") : optionLabel(opt)}</span>
              </button>
            );
          })}
        </footer>
      </div>

      {zoomed && (
        <div
          className="mcp-rev-lightbox"
          role="dialog"
          aria-label={zoomed.title}
          onClick={() => setZoomed(null)}
        >
          <div className="mcp-rev-lightbox-inner" onClick={(e) => e.stopPropagation()}>
            <div className="mcp-rev-lightbox-bar">
              <span>{zoomed.title}</span>
              <button
                type="button"
                aria-label={t("关闭大图")}
                onClick={() => setZoomed(null)}
              >
                <X size={16} />
              </button>
            </div>
            <img src={zoomed.src} alt={zoomed.title} />
          </div>
        </div>
      )}
    </div>
  );
}
