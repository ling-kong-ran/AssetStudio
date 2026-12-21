import { Crosshair, RotateCcw, X } from "lucide-react";
import { useT } from "../i18n";
import { CAMERA_PRESETS, ENVIRONMENT_PRESETS } from "./model";
import { Prop, Switch } from "./controls";
import { useDirectorContext } from "./useDirector";

function DrawerHead({ title }: { title: string }) {
  const t = useT();
  const d = useDirectorContext();
  return (
    <div className="plate-head">
      <span className="plate-title">{title}</span>
      <span className="spacer" />
      <button type="button" className="ibtn" onClick={() => d.setDrawer(null)} title={t("关闭")} aria-label={t("关闭")}>
        <X className="i" aria-hidden />
      </button>
    </div>
  );
}

/** Environment drawer: the stage presets with a render and a description, the ground grid, quality and finish. */
export function DirectorEnvironmentDrawer() {
  const t = useT();
  const d = useDirectorContext();
  return (
    <section className="plate drawer presets" aria-label={t("环境")}>
      <DrawerHead title={t("环境")} />
      <div className="drawer-body">
        <div className="list" role="listbox" aria-label={t("3D 物理舞台环境切换")}>
          {ENVIRONMENT_PRESETS.map((env) => (
            <button
              key={env.id}
              type="button"
              role="option"
              aria-selected={d.environment === env.id}
              className={`row preset-row${d.environment === env.id ? " is-selected" : ""}`}
              onClick={() => d.setEnvironment(env.id)}
            >
              <img className="env-thumb" src={env.thumb} alt="" aria-hidden="true" />
              <span className="preset-text">
                <span className="name">{env.label}</span>
                <span className="desc">{env.desc}</span>
              </span>
            </button>
          ))}
        </div>
        <div className="section">
          <Prop label={t("地面网格")} end>
            <Switch on={d.grid} onChange={d.setGrid} label={t("显示/隐藏地面参考网格")} />
          </Prop>
          <Prop label={t("电影后期")} end>
            <Switch on={d.stageCinematic} onChange={d.setStageCinematic} label={t("实景舞台的辉光与暗角（不影响特效导出）")} />
          </Prop>
          <Prop label={t("画质")} end>
            <div className="seg" role="radiogroup" aria-label={t("实景舞台画质")}>
              {(["high", "balanced"] as const).map((q) => (
                <button
                  key={q}
                  type="button"
                  role="radio"
                  aria-checked={d.stageQuality === q}
                  className={d.stageQuality === q ? "is-active" : ""}
                  title={q === "high" ? t("完整倒影、辉光与粒子") : t("倒影、辉光和粒子减半，适合核显笔记本")}
                  onClick={() => d.setStageQuality(q)}
                >
                  {q === "high" ? t("高") : t("均衡")}
                </button>
              ))}
            </div>
          </Prop>
        </div>
      </div>
    </section>
  );
}

/** Camera drawer: the four director camera presets, the frame guide and the view actions. */
export function DirectorCameraDrawer() {
  const t = useT();
  const d = useDirectorContext();
  return (
    <section className="plate drawer presets" aria-label={t("镜头")}>
      <DrawerHead title={t("镜头")} />
      <div className="drawer-body">
        <div className="list" role="listbox" aria-label={t("导演机位预设")}>
          {CAMERA_PRESETS.map((cam) => (
            <button
              key={cam.id}
              type="button"
              role="option"
              aria-selected={d.cameraPreset === cam.id}
              className={`row preset-row${d.cameraPreset === cam.id ? " is-selected" : ""}`}
              onClick={() => d.switchCameraPreset(cam.id)}
            >
              <span className="preset-text">
                <span className="name">{cam.label}</span>
                <span className="desc">{cam.title}</span>
              </span>
              <span className="meta">{cam.readout}</span>
            </button>
          ))}
        </div>
        <div className="section">
          <Prop label={t("取景框")} end>
            <Switch on={d.cinemaMask} onChange={d.setCinemaMask} label={t("切换 {ratio} 宽银幕导演遮幅与取景器 HUD", { ratio: "2.39:1" })} />
          </Prop>
          <div className="btn-row">
            <button type="button" className="btn btn-secondary has-icon" onClick={() => d.setFrameAllKey((k) => k + 1)}>
              <Crosshair className="i" aria-hidden />
              {t("框选全部场景对象")}
            </button>
            <button type="button" className="btn btn-secondary has-icon" onClick={d.resetCamera}>
              <RotateCcw className="i" aria-hidden />
              {t("重置导演机位")}
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}
