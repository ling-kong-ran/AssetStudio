import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, Bone, Loader2, ScanLine } from "lucide-react";
import { apiJson } from "../coreApi";
import { t, useT } from "../i18n";
import type { JointSource, RigJoints } from "../rigMarkers";
import { CheckRow, Prop, Section, Select } from "../shell/Plate";
import { jsonPost, messageOf } from "../useProduction";

type Front = "+Z" | "-Z" | "+X" | "-X";
type Point = [number, number, number];

interface Proposal {
  assetId: string;
  front: Front;
  joints: Record<string, Point>;
  parents: Record<string, string | null>;
  sources: Record<string, JointSource>;
  warnings: string[];
  availableStandards: string[];
}

const JOINT_LABELS: Record<string, () => string> = {
  hips: () => t("骨盆"),
  spine: () => t("脊柱"),
  chest: () => t("胸腔"),
  upper_chest: () => t("上胸"),
  neck: () => t("颈部"),
  head: () => t("头部"),
  left_shoulder: () => t("左锁骨"),
  left_upper_arm: () => t("左肩"),
  left_lower_arm: () => t("左肘"),
  left_hand: () => t("左手腕"),
  left_upper_leg: () => t("左髋"),
  left_lower_leg: () => t("左膝"),
  left_foot: () => t("左脚踝"),
  left_toes: () => t("左脚掌"),
  right_shoulder: () => t("右锁骨"),
  right_upper_arm: () => t("右肩"),
  right_lower_arm: () => t("右肘"),
  right_hand: () => t("右手腕"),
  right_upper_leg: () => t("右髋"),
  right_lower_leg: () => t("右膝"),
  right_foot: () => t("右脚踝"),
  right_toes: () => t("右脚掌"),
};

/** The same joint on the other side of the body, null for the joints in the middle. */
const OTHER_SIDE: Record<string, string> = Object.fromEntries(
  ["shoulder", "upper_arm", "lower_arm", "hand", "upper_leg", "lower_leg", "foot", "toes"].flatMap((name) => [
    [`left_${name}`, `right_${name}`],
    [`right_${name}`, `left_${name}`],
  ]),
);

export type AutoRigState = ReturnType<typeof useAutoRig>;

/**
 * Automatic rigging of one static model: the service reads the joints from the shape, the user checks and moves them
 * on the model, and only then the skeleton is built.
 */
export function useAutoRig(
  assetId: string | null,
  start: (label: string, path: string, init: RequestInit) => Promise<void>,
  onError: (message: string) => void,
) {
  const [front, setFrontState] = useState<Front>("+Z");
  const [standard, setStandard] = useState("");
  const [symmetric, setSymmetric] = useState(true);
  const [proposal, setProposal] = useState<Proposal | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [detecting, setDetecting] = useState(false);
  const request = useRef<AbortController | null>(null);

  const cancel = useCallback(() => {
    request.current?.abort();
    request.current = null;
    setDetecting(false);
    setProposal(null);
    setSelected(null);
  }, []);
  useEffect(() => cancel, [assetId, cancel]);

  const detect = async () => {
    if (!assetId) return;
    cancel();
    const controller = new AbortController();
    request.current = controller;
    setDetecting(true);
    try {
      const found = await apiJson<Proposal>("/production/rig/propose/" + encodeURIComponent(assetId), {
        ...jsonPost({ front }),
        signal: controller.signal,
      });
      if (!controller.signal.aborted) setProposal(found);
    } catch (error) {
      if (!controller.signal.aborted) onError(messageOf(error));
    } finally {
      if (request.current === controller) setDetecting(false);
    }
  };

  const move = (joint: string, position: Point) => {
    setProposal((old) => {
      if (!old) return old;
      const joints = { ...old.joints, [joint]: position };
      const sources = { ...old.sources, [joint]: "placed" as const };
      const other = OTHER_SIDE[joint];
      if (symmetric && other) {
        const side = old.front.endsWith("Z") ? 0 : 2;
        const mirrored: Point = [...position];
        mirrored[side] = 2 * old.joints.hips[side] - position[side];
        joints[other] = mirrored;
        sources[other] = "placed";
      }
      return { ...old, joints, sources };
    });
  };

  const bind = () => {
    if (!proposal || !standard) return;
    void start(t("自动绑骨"), "/production/rig/bind/" + encodeURIComponent(proposal.assetId), jsonPost({
      joints: proposal.joints, skeletonStandard: standard, front: proposal.front,
    }));
  };

  const overlay = useMemo<RigJoints | null>(
    () => proposal && { joints: proposal.joints, parents: proposal.parents, sources: proposal.sources, selected },
    [proposal, selected],
  );
  return {
    front,
    // The joints were read for one front, so another front needs another look.
    setFront: (next: Front) => { cancel(); setFrontState(next); },
    standard, setStandard, symmetric, setSymmetric, proposal, selected, select: setSelected, detecting, detect, move, bind, cancel, overlay,
  };
}

/** Inspector section of the model workshop, shown for models without a skeleton. */
export function AutoRigSection({ rig, busy, collapsed, onToggle }: {
  rig: AutoRigState;
  busy: boolean;
  collapsed: boolean;
  onToggle: () => void;
}) {
  const t = useT();
  const { proposal } = rig;
  const sourceLabels: Record<JointSource, string> = {
    measured: t("量出"),
    mirrored: t("镜像"),
    estimated: t("估计"),
    placed: t("手动"),
  };
  const fronts: Array<{ value: Front; label: string }> = [
    { value: "+Z", label: t("+Z（glTF 标准）") },
    { value: "-Z", label: "-Z" },
    { value: "+X", label: "+X" },
    { value: "-X", label: "-X" },
  ];
  return (
    <Section id="autorig" title={t("自动绑骨")} collapsed={collapsed} onToggle={onToggle}
      count={proposal ? Object.keys(proposal.joints).length : undefined}>
      <p className="section-note">
        {proposal
          ? t("在模型上点选关节并拖动到正确位置，确认后再绑定。粉色关节是按比例估计的，请重点核对。")
          : t("给站立的人形模型加上骨架和蒙皮，绑好后可以套用动作。最好是 T 形或 A 形站姿；不含手指、表情、衣物和四足动物。")}
      </p>
      <Prop label={t("模型正面")}>
        <Select label={t("模型正面")} value={rig.front} disabled={busy || rig.detecting}
          onChange={(value) => rig.setFront(value as Front)} options={fronts} />
      </Prop>
      {!proposal && (
        <button type="button" className="btn btn-secondary has-icon" disabled={busy || rig.detecting} onClick={() => void rig.detect()}>
          {rig.detecting ? <Loader2 className="i spin" /> : <ScanLine className="i" />}
          {rig.detecting ? t("正在识别关节…") : t("识别关节")}
        </button>
      )}
      {proposal && (
        <>
          {proposal.warnings.map((warning) => (
            <div key={warning} className="banner warning" role="status"><AlertTriangle className="i" /><span>{warning}</span></div>
          ))}
          <div className="list ms-rig-joints" role="listbox" aria-label={t("关节")}>
            {Object.keys(proposal.parents).filter((joint) => joint in proposal.joints).map((joint) => (
              <button key={joint} type="button" role="option" aria-selected={rig.selected === joint}
                className={"row" + (rig.selected === joint ? " is-selected" : "")}
                onClick={() => rig.select(rig.selected === joint ? null : joint)}>
                <span className={"ms-rig-dot is-" + proposal.sources[joint]} aria-hidden="true" />
                <span className="name">{JOINT_LABELS[joint]?.() ?? joint}</span>
                <span className="trail"><span className="meta">{sourceLabels[proposal.sources[joint]]}</span></span>
              </button>
            ))}
          </div>
          <CheckRow checked={rig.symmetric} onChange={rig.setSymmetric}>{t("左右同步移动")}</CheckRow>
          <Prop label={t("骨架标准")}>
            <Select label={t("骨架标准")} value={rig.standard} disabled={busy} onChange={rig.setStandard}
              options={[{ value: "", label: t("请选择") }, ...proposal.availableStandards.map((name) => ({ value: name, label: name }))]} />
          </Prop>
          <div className="btn-group">
            <button type="button" className="btn btn-secondary" disabled={busy} onClick={rig.cancel}>{t("取消")}</button>
            <button type="button" className="btn btn-primary has-icon" disabled={busy || !rig.standard} onClick={rig.bind}
              title={rig.standard ? undefined : t("先选择骨架标准，它决定骨骼的名字")}>
              {busy ? <Loader2 className="i spin" /> : <Bone className="i" />}{t("绑定骨骼")}
            </button>
          </div>
        </>
      )}
    </Section>
  );
}
