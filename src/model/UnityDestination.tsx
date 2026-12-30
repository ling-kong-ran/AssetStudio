import { useEffect, useRef, useState } from "react";
import { Box, Monitor } from "lucide-react";
import { apiJson, post } from "../coreApi";
import { useT } from "../i18n";
import { Modal } from "../workflow/ui";

interface Editor { pid: number; session: string; projectPath: string }
interface Running { editors: Editor[]; unavailable: number[] }
interface Scene { sceneName: string; sceneKey: string; placed: boolean }
type Target = Editor | "folder" | null;
type Pick = { running: Running; folder?: string; finish: (value: Target) => void };
type Placement = { editor: Editor; scene: Scene; finish: (value: boolean) => void };

/** A running editor belongs to this particular export. It never changes the saved folder. */
export function useUnityDestination() {
  const t = useT();
  const [pick, setPick] = useState<Pick>();
  const [place, setPlace] = useState<Placement>();
  const cancel = useRef<() => void>(undefined);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => { alive.current = false; cancel.current?.(); };
  }, []);

  async function choose(folder?: string): Promise<Target> {
    const running = await apiJson<Running>("/production/editors/unity/running");
    if (!alive.current) return null;
    if (!running.editors.length && !running.unavailable.length) return "folder";
    return new Promise((resolve) => {
      const finish = (value: Target) => {
        cancel.current = undefined;
        setPick(undefined);
        resolve(value);
      };
      cancel.current = () => finish(null);
      setPick({ running, folder, finish });
    });
  }

  async function offer(asset: string, editor: Editor) {
    if (!alive.current) return false;
    const path = "/assets/" + encodeURIComponent(asset) + "/unity-scene";
    const request = { editorSession: editor.session, projectPath: editor.projectPath };
    const scene = await apiJson<Scene>(path, post(request));
    if (!alive.current) return false;
    const confirmed = await new Promise<boolean>((resolve) => {
      const finish = (value: boolean) => {
        cancel.current = undefined;
        setPlace(undefined);
        resolve(value);
      };
      cancel.current = () => finish(false);
      setPlace({ editor, scene, finish });
    });
    if (!confirmed) return false;
    const result = await apiJson<Scene>(path, post({ ...request, sceneKey: scene.sceneKey }));
    if (!result.placed || result.sceneKey !== scene.sceneKey) throw new Error(t("放入场景失败"));
    return true;
  }
  const dialog = pick ? (
    <Modal label={t("选择 Unity 工程")} onClose={() => pick.finish(null)}>
      <div className="ms-unity-target">
        {pick.running.editors.map((editor) => (
          <button type="button" key={editor.session} onClick={() => pick.finish(editor)} className="btn btn-secondary">
            <Monitor className="i" /><span><strong>Unity · PID {editor.pid}</strong><small>{editor.projectPath}</small></span>
          </button>
        ))}
        {!!pick.running.unavailable.length && <small role="alert">{t("无法核实工程路径")} · PID {pick.running.unavailable.join(", ")}</small>}
        <button type="button" className="btn btn-secondary" onClick={() => pick.finish("folder")}>
          <Box className="i" /><span>{t("导出文件")}<small>{pick.folder || t("应用的导出文件夹")}</small></span>
        </button>
      </div>
    </Modal>
  ) : place ? (
    <Modal label={t("已导入 Unity 工程")} onClose={() => place.finish(false)}>
      <div className="ms-unity-target">
        <strong>{place.scene.sceneName || t("未命名")} · PID {place.editor.pid}</strong>
        <small>{place.editor.projectPath}</small>
        <small>{t("添加一个可撤销的实例，不自动保存场景。")}</small>
        <div>
          <button type="button" className="btn btn-secondary" onClick={() => place.finish(false)}>{t("仅导入工程")}</button>
          <button type="button" className="btn btn-primary" onClick={() => place.finish(true)}>{t("放入当前场景")}</button>
        </div>
      </div>
    </Modal>
  ) : null;
  return { choose, offer, dialog };
}
