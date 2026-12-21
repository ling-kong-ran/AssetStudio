import { useState } from "react";
import { Activity, RotateCcw, Sword, X } from "lucide-react";
import { formatPercent, tcName, useT } from "../i18n";
import type { WeaponPreviewSpec } from "../ModelViewer";
import type { ProductionAsset } from "../useProduction";
import { CheckRow, Prop, Select } from "../shell/Plate";
import { SubDisclosure } from "./ModelInspector";

export interface TryOnProps {
  bones: string[];
  morphs: string[];
  /** Outfits that can be layered over the character. */
  outfits: ProductionAsset[];
  outfitId: string;
  onOutfit: (id: string) => void;
  motions: ProductionAsset[];
  motionId: string;
  onMotion: (id: string) => void;
  onBindMotion: () => void;
  weapons: ProductionAsset[];
  weapon: {
    grip: WeaponPreviewSpec["gripPreset"];
    bone: string;
    assetId: string;
    scale: number;
    live: boolean;
    fingers: boolean;
  };
  onWeapon: (patch: Partial<TryOnProps["weapon"]>) => void;
  onBakeWeapon: () => void;
  morphWeights: Record<string, number>;
  onMorph: (name: string, value: number) => void;
  onResetMorphs: () => void;
  busy: boolean;
  hasSelection: boolean;
}

/** 试穿与挂件: outfit overlay, motion binding, weapon mount and expression sliders of a rigged character. */
export default function TryOnSection(p: TryOnProps) {
  const t = useT();
  const [weaponOpen, setWeaponOpen] = useState(false);
  const rigged = p.bones.length > 0;
  return (
    <div className="tryon">
      {rigged && (
        <>
          <Prop label={t("服装试穿")}>
            <Select
              className="fill"
              label={t("选择要叠穿的独立服装")}
              value={p.outfitId}
              onChange={p.onOutfit}
              options={[{ value: "", label: t("不叠穿") }, ...p.outfits.map((o) => ({ value: o.id, label: o.name }))]}
            />
            {p.outfitId && (
              <button type="button" className="ibtn cmp" aria-label={t("脱下服装")} title={t("脱下服装")} onClick={() => p.onOutfit("")}>
                <X className="i" />
              </button>
            )}
          </Prop>
          <Prop label={t("绑定动作")} top>
            <div className="tryon-stack">
              <Select
                className="fill"
                label={t("选择动作库中的动作")}
                value={p.motionId}
                onChange={p.onMotion}
                options={[{ value: "", label: t("选择动作…") }, ...p.motions.map((m) => ({ value: m.id, label: tcName(m.name) }))]}
              />
              <button type="button" className="btn btn-secondary has-icon" disabled={!p.hasSelection || !p.motionId || p.busy} onClick={p.onBindMotion}
                title={t("从动作工坊选择动作，自动重定向到当前角色")}>
                <Activity className="i" />{t("绑定并预览")}
              </button>
            </div>
          </Prop>
          <SubDisclosure title={t("武器挂载")} icon={<Sword className="i sm" />} open={weaponOpen} onToggle={() => setWeaponOpen((v) => !v)}>
            <Prop label={t("握持方式")}>
              <Select
                className="fill"
                label={t("握持方式")}
                value={p.weapon.grip}
                onChange={(v) => p.onWeapon({ grip: v as WeaponPreviewSpec["gripPreset"] })}
                options={[
                  { value: "staff_vertical", label: t("竖握长杖") },
                  { value: "sword_blade_up", label: t("正握单手剑") },
                  { value: "dagger_reverse", label: t("反手匕首") },
                  { value: "wand_point", label: t("法杖前指") },
                ]}
              />
            </Prop>
            <Prop label={t("挂点骨骼")}>
              <Select className="fill" label={t("挂点骨骼")} value={p.weapon.bone} onChange={(v) => p.onWeapon({ bone: v })}
                options={p.bones.map((b) => ({ value: b, label: b }))} />
            </Prop>
            <Prop label={t("武器模型")}>
              <Select
                className="fill"
                label={t("武器模型")}
                value={p.weapon.assetId}
                onChange={(v) => p.onWeapon({ assetId: v })}
                options={[{ value: "", label: t("内置紫晶符文法杖") }, ...p.weapons.map((a) => ({ value: a.id, label: tcName(a.name) }))]}
              />
            </Prop>
            <Prop label={t("缩放")}>
              <span className="nf fill">
                <span className="scrub" aria-hidden="true" />
                <input className="v" type="number" min={0.1} max={4} step={0.05} aria-label={t("缩放")} value={p.weapon.scale}
                  onChange={(e) => p.onWeapon({ scale: Number(e.target.value) })} />
                <span className="u deg">×</span>
              </span>
            </Prop>
            <div className="tryon-checks">
              <CheckRow checked={p.weapon.live} onChange={(v) => p.onWeapon({ live: v })}>{t("实时预览")}</CheckRow>
              <CheckRow checked={p.weapon.fingers} onChange={(v) => p.onWeapon({ fingers: v })}>{t("自动握拳")}</CheckRow>
            </div>
            <button type="button" className="btn btn-secondary block" disabled={!p.hasSelection || p.busy} onClick={p.onBakeWeapon}>
              {t("烘焙武器到角色")}
            </button>
          </SubDisclosure>
        </>
      )}
      {p.morphs.length > 0 && (
        <div className="tryon-morphs">
          <div className="tryon-morphs-head">
            <span className="tryon-label">{t("表情")}</span>
            <span className="spacer" />
            <button type="button" className="btn btn-quiet has-icon" onClick={p.onResetMorphs}>
              <RotateCcw className="i sm" />{t("重置")}
            </button>
          </div>
          {p.morphs.slice(0, 20).map((name) => {
            const val = p.morphWeights[name] ?? 0;
            return (
              <label key={name} className="prop tryon-morph">
                <span className="k trunc" title={name}>{name}</span>
                <span className="v">
                  <input type="range" min={0} max={1} step={0.02} value={val} aria-label={name}
                    style={{ ["--fill" as string]: `${val * 100}%` }}
                    onChange={(e) => p.onMorph(name, Number(e.target.value))} />
                  <span className="readval">{formatPercent(val * 100)}</span>
                </span>
              </label>
            );
          })}
        </div>
      )}
    </div>
  );
}
