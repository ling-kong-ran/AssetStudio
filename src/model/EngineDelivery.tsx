import { FolderOpen, X } from "lucide-react";
import type { PublishTarget } from "../coreApi";
import { useT } from "../i18n";
import { Prop, Select } from "../shell/Plate";
import type { EngineVersions } from "./deliveredVersions";
import "./engineDelivery.css";

export const ENGINE_LABELS: Record<PublishTarget, string> = {
  blender: "Blender",
  godot: "Godot",
  unity: "Unity",
  unreal: "Unreal",
};

/** The project folder something is sent to. `none`, `noneTitle`: what it means that none is chosen; `clear`: what clearing does. */
export function EngineFolder({ engine, folder, none, noneTitle, clear, onPick, onClear }: {
  engine: PublishTarget; folder: string | undefined; none: string; noneTitle: string; clear: string; onPick: () => void; onClear: () => void;
}) {
  const t = useT();
  return (
    <div className="engine-dir">
      <span className="engine-dir-name">{ENGINE_LABELS[engine]}</span>
      <span className="engine-dir-path trunc" title={folder ?? noneTitle}>{folder ?? none}</span>
      {folder && <button type="button" className="ibtn cmp" title={clear} aria-label={clear} onClick={onClear}><X className="i" /></button>}
      <button type="button" className="ibtn cmp"
        title={folder ?? t("绑定 {engine} 工程目录", { engine: ENGINE_LABELS[engine] })}
        aria-label={t("选择 {engine} 工程目录", { engine: ENGINE_LABELS[engine] })}
        onClick={onPick}>
        <FolderOpen className="i" />
      </button>
    </div>
  );
}

/** Whether a delivery takes the place of something that is in the project, or is added. Nothing when there is no choice.
 * `added`: the name of that choice; `replacing`, `adding`: what the choice means for the project. */
export function DeliveryPlace({ version, added, replacing, adding, disabled, onChoose }: {
  version: EngineVersions; added: string; replacing: string; adding: string; disabled?: boolean; onChoose: (replaces: string | null) => void;
}) {
  const t = useT();
  const engine = ENGINE_LABELS[version.engine], { options, error, replaces } = version;
  if (error != null) {
    return (
      <p className="section-note">
        {t("无法读取 {engine} 工程里已交付的版本：{reason}", { engine, reason: error instanceof Error ? error.message : String(error) })}
      </p>
    );
  }
  if (!options.length) return null;
  return (
    <Prop label={t("{engine} 工程", { engine })} top>
      <div className="engine-update">
        <Select
          className="fill"
          label={t("交付到 {engine} 的方式", { engine })}
          disabled={disabled}
          value={replaces ?? ""}
          onChange={(v) => onChoose(v || null)}
          options={[...options.map((o) => ({ value: o.id, label: t("更新 {name}", { name: o.name }) })), { value: "", label: added }]}
        />
        <p className="section-note">{replaces ? replacing : adding}</p>
      </div>
    </Prop>
  );
}
