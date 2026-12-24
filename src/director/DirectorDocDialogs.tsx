import { createPortal } from "react-dom";
import HistoryDrawer from "../HistoryDrawer";
import { SceneDocumentDialog } from "../SceneDialog";
import { useT } from "../i18n";
import { useDirectorContext } from "./useDirector";

/** The scene's document dialogs (save, scene list, revision history), opened from the stage header and the rail.
    Rendered into <body> so the older dialog styles stay outside the design-system scope (.dr). */
export default function DirectorDocDialogs() {
  const t = useT();
  const d = useDirectorContext();
  const { studio } = d;
  const close = () => d.setDocDialog(null);
  const afterSceneChange = () => {
    d.setFrame(0);
    d.setSelectedActorId(null);
    d.setSelectedAudioId(null);
    d.setSelectedShotId(null);
    studio.select(null);
  };
  if (!d.docDialog) return null;
  return createPortal(
    d.docDialog === "history" ? (
      <HistoryDrawer
        revisions={studio.revisions}
        currentRevision={studio.currentRevision}
        onCheckout={(id) => {
          studio.checkoutRevision(id);
          d.onNotice?.(t("已回溯到历史修订"));
        }}
        onBranch={(name) => {
          studio.branch(name);
          d.onNotice?.(t("已创建分支：{name}", { name }));
        }}
        onReplay={(ids) => {
          const res = studio.replayRevisions(ids);
          if (res.ok) d.onNotice?.(t("已重放所选修订"));
          else d.onError?.(res.error || t("重放冲突"));
        }}
        onClose={close}
      />
    ) : (
      <SceneDocumentDialog
        studio={studio}
        mode={d.docDialog}
        close={close}
        notify={d.onNotice}
        reportError={d.onError}
        onSceneChanged={afterSceneChange}
      />
    ),
    document.body,
  );
}
