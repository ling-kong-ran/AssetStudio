import { Film, FileUp, Plus } from "lucide-react";
import { formatFixed, useT } from "../i18n";
import { CheckRow, Select } from "../shell/Plate";
import { motionTitle, type MotionPreset } from "./model";
import {
  PresetMeter,
  presetBlockLabel,
  presetDescription,
  presetDiscounted,
  presetName,
  presetSecondaryCreditPrice,
  presetStateHint,
  presetYourPrice,
  type PresetStoreStatus,
} from "../presets";

export type MotionDrawerId = "library" | "template" | "video" | "import";

/** 模板: add a built-in motion preset to the library. */
/** 动作模板: catalogue motion presets (login required), with their access and download state. */
export function TemplatePane({
  presets,
  store,
  value,
  onChange,
  busy,
  fraction,
  onAdd,
}: {
  presets: MotionPreset[];
  store: PresetStoreStatus | null;
  value: string;
  onChange: (id: string) => void;
  busy: boolean;
  fraction: number | null;
  onAdd: (preset: MotionPreset) => void;
}) {
  const t = useT();
  const current = presets.find((p) => p.id === value) ?? presets[0];
  const secondaryPrice = current ? presetSecondaryCreditPrice(current) : null;
  const hint = current ? presetStateHint(current) : "";
  return (
    <div className="mo-pane">
      <div className="mo-field">
        <span className="mo-field-label">{t("动作模板")}</span>
        <Select
          className="fill"
          label={t("选择动作模板")}
          value={current?.id ?? ""}
          onChange={onChange}
          options={presets.map((p) => {
            const mark = presetBlockLabel(p);
            return { value: p.id, label: `${motionTitle(presetName(p))} · ${formatFixed(p.duration, 1)} s${mark ? " · " + mark : ""}` };
          })}
        />
      </div>
      {current && presetDescription(current) && <p className="mo-hint">{presetDescription(current)}</p>}
      {fraction !== null && <PresetMeter fraction={fraction} />}
      {current && (current.state === "offline" || current.state === "online_required" || current.state === "expired") && hint && (
        <p className="mo-hint is-bad">{hint}</p>
      )}
      {!presets.length && store?.online === false && <p className="mo-hint is-bad">{t("当前离线：仅已下载的免费预设可用，付费内容需要联网。")}</p>}
      <button
        type="button"
        className="btn btn-secondary has-icon block"
        disabled={busy || !current || current.state === "offline"}
        title={hint || (current?.state === "locked" && current.access === "credits" && presetDiscounted(current) ? t("商业授权折扣已生效") : undefined)}
        onClick={() => current && onAdd(current)}
      >
        <Plus className="i" />
        {current?.state === "login"
          ? t("登录后使用")
          : current?.state === "online_required"
            ? t("需要联网 · 重试")
            : current?.state === "expired"
              ? t("订阅已到期 · 续费商业授权")
              : current?.state === "locked"
                ? current.access === "credits"
                  ? (
                    <>
                      {t("用 {price} 点解锁", { price: presetYourPrice(current) })}
                      {presetDiscounted(current) && <s className="preset-price-base num">{current.price}</s>}
                    </>
                  )
                  : secondaryPrice !== null
                    ? t("需要商业授权 · {price} 点", { price: secondaryPrice })
                    : t("需要商业授权")
                : current?.state === "download" ? t("下载并添加到动作库") : t("添加到动作库")}
      </button>
    </div>
  );
}

/** A file picker drawn as a secondary block button with a format line. */
function FileButton({ icon, title, formats, accept, onFile }: {
  icon: React.ReactNode;
  title: string;
  formats: string;
  accept: string;
  onFile: (e: React.ChangeEvent<HTMLInputElement>) => void;
}) {
  return (
    <label className="btn btn-secondary has-icon block mo-file" title={`${title} · ${formats}`}>
      {icon}
      <span className="trunc">{title}</span>
      <span className="mo-file-formats">{formats}</span>
      <input type="file" accept={accept} onChange={onFile} />
    </label>
  );
}

/** 视频动捕: extract a motion from a video, with foot-lock smoothing. */
export function VideoPane({
  footLock,
  onFootLock,
  gvhmr,
  onVideo,
}: {
  footLock: boolean;
  onFootLock: (on: boolean) => void;
  gvhmr: boolean | null;
  onVideo: (e: React.ChangeEvent<HTMLInputElement>) => void;
}) {
  const t = useT();
  return (
    <div className="mo-pane">
      <FileButton icon={<Film className="i" />} title={t("从视频提取动作")} formats="MP4 / MOV" accept="video/*" onFile={onVideo} />
      <CheckRow checked={footLock} onChange={onFootLock}>{t("平滑抖动并防止脚底打滑")}</CheckRow>
      {gvhmr !== null && (
        <p className="mo-status-line">
          <span className={"dot" + (gvhmr ? " ok" : "")} />
          <span>{gvhmr ? t("已检测到本地 GVHMR 动捕引擎") : t("使用内置 MediaPipe 3D 动捕与平滑滤波")}</span>
        </p>
      )}
    </div>
  );
}

/** 导入: bring in an external motion-capture file. */
export function ImportPane({ onMocap }: { onMocap: (e: React.ChangeEvent<HTMLInputElement>) => void }) {
  const t = useT();
  return (
    <div className="mo-pane">
      <FileButton icon={<FileUp className="i" />} title={t("导入动捕文件")} formats="FBX / BVH / GLB" accept=".fbx,.bvh,.glb,.gltf" onFile={onMocap} />
    </div>
  );
}
