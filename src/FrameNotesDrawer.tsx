import { useState } from "react";
import {
  Check,
  GitCompareArrows,
  MessageSquarePlus,
  RotateCcw,
  Send,
  Sparkles,
  Target,
  Trash2,
  X,
} from "lucide-react";
import type { SceneItem } from "./types";
import type {
  CreateFrameNoteInput,
  FrameNote,
  FrameNoteStatus,
  UpdateFrameNoteInput,
} from "./useFrameNotes";
import { emptyGraph } from "./vfx";
import { t, useT } from "./i18n";

interface Props {
  open: boolean;
  frame: number;
  selectedItem: SceneItem | null;
  focusedLayerId: string | null;
  currentRevision: string;
  notes: FrameNote[];
  onClose: () => void;
  onAddNote: (input: CreateFrameNoteInput) => Promise<FrameNote | null>;
  onUpdateNote: (
    id: string,
    patch: UpdateFrameNoteInput,
  ) => Promise<FrameNote | null>;
  onDeleteNote: (id: string) => Promise<void>;
  onJumpToNote: (note: FrameNote) => void;
  onCheckoutRevision: (revisionId: string) => void;
}

const STATUS_META: Record<FrameNoteStatus, { label: string; cls: string }> = {
  open: { get label() { return t("待 AI 处理"); }, cls: "is-open" },
  in_progress: { get label() { return t("AI 修改中"); }, cls: "is-progress" },
  resolved: { get label() { return t("已修改 · 待验收"); }, cls: "is-resolved" },
  accepted: { get label() { return t("已采纳"); }, cls: "is-accepted" },
  reverted: { get label() { return t("已退回"); }, cls: "is-reverted" },
};

export default function FrameNotesDrawer({
  open,
  frame,
  selectedItem,
  focusedLayerId,
  currentRevision,
  notes,
  onClose,
  onAddNote,
  onUpdateNote,
  onDeleteNote,
  onJumpToNote,
  onCheckoutRevision,
}: Props) {
  const t = useT();
  const [comment, setComment] = useState("");
  const [filter, setFilter] = useState<"all" | "open" | "resolved">("all");
  const [submitting, setSubmitting] = useState(false);

  if (!open) return null;

  const selectedGraph = selectedItem
    ? (selectedItem.vfx ?? emptyGraph())
    : null;
  const focusedLayer =
    selectedGraph && focusedLayerId
      ? (selectedGraph.layers.find((l) => l.id === focusedLayerId) ?? null)
      : null;

  const filtered = notes.filter((n) => {
    if (filter === "open") return n.status === "open" || n.status === "in_progress";
    if (filter === "resolved")
      return n.status === "resolved" || n.status === "accepted";
    return true;
  });

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const clean = comment.trim();
    if (!clean || submitting) return;
    setSubmitting(true);
    try {
      const saved = await onAddNote({
        frame,
        comment: clean,
        itemId: selectedItem?.id ?? null,
        itemName: selectedItem?.name ?? null,
        layerId: focusedLayer?.id ?? null,
        layerName: focusedLayer?.name ?? null,
        beforeRevision: currentRevision,
      });
      if (saved) setComment("");   // the error is already shown; keep what was typed so it can be sent again
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <section
      className="frame-notes-drawer"
      aria-label={t("逐帧 AI 审片与批注面板")}
    >
      <header className="fnd-head">
        <div className="fnd-title">
          <MessageSquarePlus size={14} />
          <span>{t("逐帧批注与 AI 协作")}</span>
          <span className="fnd-count">{notes.length}</span>
        </div>
        <button
          type="button"
          className="fnd-close"
          aria-label={t("关闭逐帧批注面板")}
          onClick={onClose}
        >
          <X size={14} />
        </button>
      </header>

      <form className="fnd-form" onSubmit={(e) => void handleSubmit(e)}>
        <div className="fnd-context">
          <span className="fnd-frame-tag">F{String(frame).padStart(3, "0")}</span>
          {selectedItem ? (
            <span className="fnd-target-tag">
              {selectedItem.name}
              {focusedLayer
                ? ` · ${focusedLayer.name}`
                : ` · ${t("全部图层")}`}
            </span>
          ) : (
            <span className="fnd-target-tag">{t("整个场景")}</span>
          )}
        </div>
        <textarea
          className="fnd-input"
          aria-label={t("逐帧修改留言")}
          rows={2}
          placeholder={t("写下这一帧要让 AI 改什么（如：第 24 帧冰锥压低，地表换哥特血纹贴图）…")}
          value={comment}
          onChange={(e) => setComment(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
              e.preventDefault();
              void handleSubmit(e);
            }
          }}
        />
        <div className="fnd-form-foot">
          <span className="fnd-hint">{t("MCP 接入后 AI 将自动读取并实时直播修改")}</span>
          <button
            type="submit"
            className="fnd-submit"
            disabled={submitting || !comment.trim()}
          >
            <Send size={11} />
            {submitting ? t("提交中") : t("添加帧批注")}
          </button>
        </div>
      </form>

      <div className="fnd-tabs" role="tablist" aria-label={t("批注状态筛选")}>
        {(
          [
            ["all", t("全部 ({count})", { count: notes.length })],
            [
              "open",
              t("待处理 ({count})", { count: notes.filter((n) => n.status === "open" || n.status === "in_progress").length }),
            ],
            [
              "resolved",
              t("已修改 ({count})", { count: notes.filter((n) => n.status === "resolved" || n.status === "accepted").length }),
            ],
          ] as const
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            role="tab"
            aria-selected={filter === key}
            className={filter === key ? "active" : ""}
            onClick={() => setFilter(key)}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="fnd-list">
        {filtered.length === 0 && (
          <div className="fnd-empty">
            {t("拖动时间轴到任意帧，在这里标记修改意见；接入 MCP 的 AI 会逐条处理并实时在 3D 视口演示修改过程。")}
          </div>
        )}
        {filtered.map((note) => {
          const meta = STATUS_META[note.status] ?? STATUS_META.open;
          const canCompare = Boolean(
            note.beforeRevision &&
              note.afterRevision &&
              note.beforeRevision !== note.afterRevision,
          );
          const viewingBefore =
            canCompare && currentRevision === note.beforeRevision;

          return (
            <article
              key={note.id}
              className={`fnd-card ${meta.cls}`}
              aria-label={t("第 {frame} 帧批注", { frame: String(note.frame) })}
            >
              <div className="fnd-card-head">
                <button
                  type="button"
                  className="fnd-jump-btn"
                  title={t("跳转到该帧并高亮对应图层")}
                  onClick={() => onJumpToNote(note)}
                >
                  <Target size={11} />
                  F{String(note.frame).padStart(3, "0")}
                </button>
                <span className="fnd-card-target">
                  {note.itemName || t("场景")}
                  {note.layerName ? ` · ${note.layerName}` : ""}
                </span>
                <span className={`fnd-status ${meta.cls}`}>{meta.label}</span>
              </div>

              <p className="fnd-comment">{note.comment}</p>

              {note.progress && note.status === "in_progress" && (
                <div className="fnd-live-line">
                  <Sparkles size={11} />
                  <span>{note.progress}</span>
                </div>
              )}

              {note.steps.length > 0 && (
                <ul className="fnd-steps" aria-label={t("AI 修改步骤记录")}>
                  {note.steps.slice(-4).map((st, idx) => (
                    <li key={`${note.id}-st-${idx}`}>• {st.message}</li>
                  ))}
                </ul>
              )}

              {note.reply && (
                <div className="fnd-reply">
                  <strong>{t("AI 回复：")}</strong>
                  {note.reply}
                </div>
              )}

              <div className="fnd-card-actions">
                {canCompare && (
                  <button
                    type="button"
                    className={`fnd-act-btn ${viewingBefore ? "is-before" : ""}`}
                    aria-label={
                      viewingBefore
                        ? t("查看第 {frame} 帧改后效果", { frame: String(note.frame) })
                        : t("对比第 {frame} 帧改前效果", { frame: String(note.frame) })
                    }
                    onClick={() => {
                      onJumpToNote(note);
                      onCheckoutRevision(
                        viewingBefore
                          ? note.afterRevision!
                          : note.beforeRevision!,
                      );
                    }}
                  >
                    <GitCompareArrows size={11} />
                    {viewingBefore ? t("切回改后") : t("对比改前")}
                  </button>
                )}
                {note.status === "resolved" && (
                  <button
                    type="button"
                    className="fnd-act-btn is-accept"
                    aria-label={t("采纳第 {frame} 帧修改", { frame: String(note.frame) })}
                    onClick={() => {
                      if (note.afterRevision) {
                        onCheckoutRevision(note.afterRevision);
                      }
                      void onUpdateNote(note.id, { status: "accepted" });
                    }}
                  >
                    <Check size={11} /> {t("采纳")}
                  </button>
                )}
                {note.beforeRevision &&
                  (note.status === "resolved" || note.status === "accepted") && (
                    <button
                      type="button"
                      className="fnd-act-btn is-revert"
                      aria-label={t("退回第 {frame} 帧改前版本", { frame: String(note.frame) })}
                      onClick={() => {
                        onCheckoutRevision(note.beforeRevision!);
                        void onUpdateNote(note.id, { status: "reverted" });
                      }}
                    >
                      <RotateCcw size={11} /> {t("退回")}
                    </button>
                  )}
                <button
                  type="button"
                  className="fnd-del-btn"
                  title={t("删除该批注")}
                  aria-label={t("删除第 {frame} 帧批注", { frame: String(note.frame) })}
                  onClick={() => void onDeleteNote(note.id)}
                >
                  <Trash2 size={11} />
                </button>
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
