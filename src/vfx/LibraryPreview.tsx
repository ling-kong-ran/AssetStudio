import { useEffect, useState } from "react";
import { Layers3, Pencil } from "lucide-react";
import type { Asset } from "../types";
import { useT } from "../i18n";
import { presetErrorText } from "../presets";
import { loadPresetPreview, type LoadedPreset } from "../vfxPresets";
import { Modal } from "../workflow/ui";
import { ReviewLayers, ReviewPlayer, ReviewStage, ReviewTimeline } from "./ReviewStage";

export type LibrarySelection = { asset: Asset; label: string; description: string; presetId?: string };
export type OpenLibraryItem = (id: string, source: LoadedPreset | undefined, edit: boolean) => boolean;

type Ready = { player: ReviewPlayer; source?: LoadedPreset };

/** This viewer has its own clock and stage. No command is sent until the person chooses an action. */
export function LibraryPreview({ choice, close, open }: {
  choice: LibrarySelection; close: () => void; open: OpenLibraryItem;
}) {
  const t = useT();
  const { asset, label, description, presetId } = choice;
  const [ready, setReady] = useState<Ready>();
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [layers, setLayers] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    setReady(undefined);
    setError("");
    async function load() {
      if (controller.signal.aborted) return;
      const source = presetId ? await loadPresetPreview(presetId, controller.signal) : undefined;
      if (controller.signal.aborted) return;
      if (presetId && source?.preset.assetId !== presetId) throw new Error(t("素材与所选特效不符"));
      const graph = source ? source.graph : asset.vfx;
      if (!graph?.design || !graph.layers.length) throw new Error(t("无法读取这个特效的源文件"));
      const { color, category, tags } = source ? source.preset : asset;
      const player = new ReviewPlayer({ name: label, description, color, category, tags, graph }, { assetId: asset.id });
      setReady({ player, source });
    }
    // A mount discarded before the next microtask never starts a large design download.
    void Promise.resolve().then(load).catch(reason => {
      if (!controller.signal.aborted) setError(presetErrorText(reason));
    });
    return () => controller.abort();
  }, [choice, attempt, t]);

  function choose(edit: boolean) {
    if (!ready) return;
    if (open(asset.id, ready.source, edit)) close();
    else setError(t("已生成源文件，加入场景失败"));
  }

  return <Modal wide label={label} onClose={close}>
    <div className="fx-library-viewer" onKeyDown={e => e.stopPropagation()}>
      {ready && <>
        <div className="fx-library-body" data-layers={layers}>
          <div className="fx-library-stage">
            <ReviewStage player={ready.player} gap={false}/>
          </div>
          {layers && <ReviewLayers player={ready.player} close={() => setLayers(false)}/>}
        </div>
        <ReviewTimeline player={ready.player}/>
        <div className="fx-library-actions">
          <button type="button" className="btn btn-secondary" aria-pressed={layers} onClick={() => setLayers(!layers)}>
            <Layers3 size={14}/>{t("图层")} · {ready.player.effect.graph.layers.length}
          </button>
          <span>{description}</span>
          <button type="button" className="btn btn-secondary" onClick={() => choose(false)}>{t("添加到当前特效预览")}</button>
          {!ready.source?.previewOnly && <button type="button" className="btn btn-primary" onClick={() => choose(true)}>
            <Pencil size={14}/>{t("编辑副本")}
          </button>}
        </div>
      </>}
      {error ? <div className="fx-library-message" role="alert">{error}
        <button className="btn btn-secondary" type="button" onClick={() => setAttempt(n => n + 1)}>{t("重试")}</button>
      </div> : !ready && <div className="fx-library-message" role="status">{t("读取中…")}</div>}
    </div>
  </Modal>;
}
