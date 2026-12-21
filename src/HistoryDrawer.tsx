import { useState } from "react";
import { GitBranch, History, Play, RotateCcw, X } from "lucide-react";
import type { RevisionInfo } from "./commandBus";
import { formatDate, useT } from "./i18n";

interface Props {
  revisions: RevisionInfo[];
  currentRevision: string;
  onCheckout: (revisionId: string) => void;
  onBranch: (name: string) => void;
  onReplay: (revisionIds: string[]) => void;
  onClose: () => void;
}

export default function HistoryDrawer({
  revisions,
  currentRevision,
  onCheckout,
  onBranch,
  onReplay,
  onClose,
}: Props) {
  const t = useT();
  const [branchName, setBranchName] = useState("");
  const ordered = [...revisions].sort((a, b) => b.timestamp - a.timestamp);

  return (
    <div className="studio-modal-backdrop" role="presentation" onClick={onClose}>
      <section
        className="studio-modal"
        role="dialog"
        aria-label={t("资产历史与分支追溯")}
        onClick={(e) => e.stopPropagation()}
      >
        <header className="studio-modal-head">
          <h2>
            <History size={16} /> {t("场景与特效历史追溯 ({n})", { n: revisions.length })}
          </h2>
          <button type="button" aria-label={t("关闭历史面板")} onClick={onClose}>
            <X size={16} />
          </button>
        </header>

        <form
          className="studio-inline-form"
          onSubmit={(e) => {
            e.preventDefault();
            if (!branchName.trim()) return;
            onBranch(branchName.trim());
            setBranchName("");
          }}
        >
          <input
            aria-label={t("新建分支名称")}
            placeholder={t("输入分支名（如：冰霜变体 / 爆发加速版）")}
            value={branchName}
            onChange={(e) => setBranchName(e.target.value)}
            maxLength={60}
          />
          <button type="submit" className="primary" disabled={!branchName.trim()}>
            <GitBranch size={14} /> {t("创建分支")}
          </button>
        </form>

        <ul className="studio-rev-list">
          {ordered.map((rev) => {
            const isHead = rev.id === currentRevision;
            return (
              <li key={rev.id} className={isHead ? "is-head" : ""}>
                <div className="rev-main">
                  <strong>
                    {rev.label}
                    {isHead && <span className="rev-badge">{t("当前")}</span>}
                  </strong>
                  <small>
                    {rev.type} · {rev.id.slice(0, 8)}
                    {rev.parentId ? ` ← ${rev.parentId.slice(0, 8)}` : ` · ${t("根版本")}`}
                    {" · "}
                    {formatDate(rev.timestamp, { timeStyle: "medium" })}
                  </small>
                </div>
                <div className="rev-actions">
                  {!isHead && (
                    <>
                      <button
                        type="button"
                        title={t("回溯切换到此历史版本")}
                        onClick={() => onCheckout(rev.id)}
                      >
                        <RotateCcw size={13} /> {t("切换")}
                      </button>
                      {rev.parentId && (
                        <button
                          type="button"
                          title={t("将此步修改重放到当前分支")}
                          onClick={() => onReplay([rev.id])}
                        >
                          <Play size={13} /> {t("重放")}
                        </button>
                      )}
                    </>
                  )}
                </div>
              </li>
            );
          })}
        </ul>
      </section>
    </div>
  );
}
