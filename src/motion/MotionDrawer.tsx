import { Film, FileUp } from "lucide-react";
import { useT } from "../i18n";
import { CheckRow } from "../shell/Plate";

export type MotionDrawerId = "library" | "video" | "import";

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
