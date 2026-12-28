import limits from "../../core_daemon/data/const.json" with { type: "json" };
import { useT } from "../i18n";
import NumField from "../shell/NumField";
import { Select } from "../shell/Plate";
import type { Inspection } from "./output";

const { exposure_down, exposure_up } = limits.format.limits;

/** View-only. The caller keeps its camera settings out of the editable design. */
export function InspectionControls({view, onChange}: {view: Inspection; onChange: (v: Inspection) => void}) {
  const t = useT();
  return <div className="section vfx-look">
    <div className="prop"><span className="k">{t("显示")}</span><div className="v">
      <Select label={t("显示")} value={view.channel}
        onChange={channel => onChange({ ...view, channel: channel as Inspection["channel"] })}
        options={[
          { value: "final", label: t("预览") },
          { value: "rgb", label: "RGB" },
          { value: "alpha", label: t("不透明度") },
          { value: "depth", label: t("不透明物体深度") },
        ]} />
    </div></div>
    {(view.channel === "rgb" || view.channel === "final") && <div className="prop">
      <span className="k">{t("曝光")}</span><div className="v">
        <NumField compact trim digits={4} step={0.1} label={t("曝光")} value={view.ev} unit="EV"
          min={-exposure_down.value} max={exposure_up.value} onChange={ev => onChange({ ...view, ev })} />
      </div>
    </div>}
  </div>;
}
