import { useState } from "react";
import { useT } from "../i18n";
import { WEIGHTS, classLabel, materialAvailable, materialChoiceLabel, weightLabel, type SoundClass } from "../sfx/model";
import type { RowSoundSpec, SceneActor } from "../types";
import { LAST_FRAME } from "../sceneLimits";
import type { ActorPatch } from "../commandBus";
import { NumField, Prop } from "./controls";

/* The sounds auto-foley places for a row of the scene. Nothing is guessed: a row without a choice stays silent, and a
   choice takes effect once it is complete. */

function MaterialOptions({ cls }: { cls: SoundClass }) {
  return cls.materials.map((id) => (
    <option key={id} value={id} disabled={!materialAvailable(cls, id)}>{materialChoiceLabel(cls, id)}</option>
  ));
}

function WeightOptions() {
  return WEIGHTS.map((id) => <option key={id} value={id}>{weightLabel(id)}</option>);
}

/** What an actor walks on and how heavily. */
export function FootstepFields({ actor, classes, onChange }: {
  actor: SceneActor;
  classes: SoundClass[];
  onChange: (patch: ActorPatch) => void;
}) {
  const t = useT();
  const footstep = classes.find((c) => c.id === "footstep");
  if (!footstep) return null;
  return (
    <>
      <Prop label={t("脚步地面")}>
        <select className="fill" aria-label={t("脚步地面")} value={actor.surface ?? ""} onChange={(e) => onChange({ surface: e.target.value || null })}>
          <option value="">{t("未选择")}</option>
          <MaterialOptions cls={footstep} />
        </select>
      </Prop>
      <Prop label={t("脚步轻重")}>
        <select className="fill" aria-label={t("脚步轻重")} value={actor.footstepWeight ?? ""}
          onChange={(e) => onChange({ footstepWeight: WEIGHTS.find((w) => w === e.target.value) ?? null })}>
          <option value="">{t("未选择")}</option>
          <WeightOptions />
        </select>
      </Prop>
    </>
  );
}

/** One sound for the row. `withDelay` also asks how many frames after the row's start it plays. */
export function SoundFields({ value, classes, withDelay, onChange }: {
  value: RowSoundSpec | undefined;
  classes: SoundClass[];
  withDelay?: boolean;
  onChange: (sound: RowSoundSpec | null) => void;
}) {
  const t = useT();
  const [draft, setDraft] = useState({ soundClass: "", material: "", weight: "" });
  const shown = value ?? draft;
  const cls = classes.find((c) => c.id === shown.soundClass);
  const choose = (next: { soundClass: string; material: string; weight: string }) => {
    setDraft(next);
    const chosen = classes.find((c) => c.id === next.soundClass);
    const weight = WEIGHTS.find((w) => w === next.weight);
    const complete = chosen && weight && (chosen.materials.length === 0 || next.material);
    onChange(complete ? { ...(value?.at === undefined ? {} : { at: value.at }), soundClass: chosen.id, material: next.material, weight } : null);
  };
  return (
    <>
      <Prop label={t("声音")}>
        <select className="fill" aria-label={t("声音类别")} value={shown.soundClass}
          onChange={(e) => choose({ soundClass: e.target.value, material: "", weight: "" })}>
          <option value="">{t("不加声音")}</option>
          {classes.map((c) => <option key={c.id} value={c.id}>{classLabel(c.id)}</option>)}
        </select>
      </Prop>
      {cls && cls.materials.length > 0 && (
        <Prop label={t("材质")}>
          <select className="fill" aria-label={t("材质")} value={shown.material}
            onChange={(e) => choose({ soundClass: cls.id, material: e.target.value, weight: shown.weight })}>
            <option value="">{t("未选择")}</option>
            <MaterialOptions cls={cls} />
          </select>
        </Prop>
      )}
      {cls && (
        <Prop label={t("轻重")}>
          <select className="fill" aria-label={t("轻重")} value={shown.weight}
            onChange={(e) => choose({ soundClass: cls.id, material: shown.material, weight: e.target.value })}>
            <option value="">{t("未选择")}</option>
            <WeightOptions />
          </select>
        </Prop>
      )}
      {cls && !value && <p className="section-note">{t("选齐后才会生效。")}</p>}
      {withDelay && value && (
        <Prop label={t("延后")}>
          <NumField label={t("延后")} value={value.at ?? 0} digits={0} step={1} min={0} max={LAST_FRAME} unit={t("帧")}
            onChange={(at) => onChange({ ...value, at: Math.round(at) })} />
        </Prop>
      )}
    </>
  );
}
