import { useState, type ReactNode } from "react";
import { tcName, useT } from "../i18n";
import type { SocketBinding } from "../types";
import { Prop } from "./controls";
import { useDirectorContext } from "./useDirector";

type Target = Pick<SocketBinding, "actorId" | "boneName">;

/** Use the current asset's own list. The first entry represents the whole actor and is also an explicit choice. */
export function BoneChoice({ actorId, label, value, choose }: {
  actorId: string; label: string; value: string; choose: (bone: string) => void;
}) {
  const t = useT();
  const { studio, actorMeta } = useDirectorContext();
  const actor = studio.actors.find((a) => a.id === actorId);
  const meta = actor && actorMeta[actorId]?.assetId === actor.assetId ? actorMeta[actorId] : undefined;
  const bones = meta?.bones ?? [];
  const loaded = bones.includes(value);
  return (
    <>
      <select className="fill" aria-label={label} value={loaded ? value : ""} disabled={!bones.length}
        onChange={(e) => { if (bones.includes(e.target.value)) choose(e.target.value); }}>
        <option value="" disabled>{bones.length ? t("请选择已加载骨骼…") : t("角色骨骼未加载")}</option>
        {bones.map((name) => <option key={name} value={name}>{name}</option>)}
      </select>
      {!actor && <span className="section-note" role="alert">{t("绑定的角色不在场景里")}</span>}
      {meta?.unavailable && (
        <span className="section-note" role="alert">
          {meta.unavailable.detail || meta.unavailable.label}
          {meta.retry && <button type="button" className="btn btn-quiet" onClick={meta.retry}>{t("重试")}</button>}
        </span>
      )}
      {bones.length > 0 && value && !loaded && (
        <span className="section-note" role="alert">{t("当前角色不含骨骼「{bone}」，请重新选择已加载骨骼", { bone: value })}</span>
      )}
    </>
  );
}

/** An actor choice is a draft until the user chooses its bone. Cancelling leaves the whole binding intact. */
export function BoneBinding({ current, title, actorLabel, empty, boneLabel, boneTitle, change, children, missing }: {
  current?: Target;
  title: string; actorLabel: string; empty: string; boneTitle: string; boneLabel: string;
  change: (target: Target | null) => boolean;
  children?: ReactNode; missing?: boolean;
}) {
  const t = useT();
  const { studio } = useDirectorContext();
  const [pending, setPending] = useState<string | null>(null);
  const actorId = pending ?? current?.actorId ?? "";
  const actors = missing ? [] : studio.actors;
  const cancel = () => setPending(null);
  const choose = (id: string) => {
    if (id) setPending(id === current?.actorId ? null : id);
    else if (!current || change(null)) cancel();
  };
  return (
    <>
      <Prop label={title}>
        <select className="fill" aria-label={actorLabel} value={actorId} onChange={(e) => choose(e.target.value)}>
          <option value="">{empty}</option>
          {actors.map((actor) => <option key={actor.id} value={actor.id}>{tcName(actor.name)}</option>)}
          {actorId && actors.every((a) => a.id !== actorId) && <option value={actorId}>{actorId}</option>}
        </select>
      </Prop>
      {pending && (
        <div className="section-note">
          {t("选好骨骼后才会更改绑定")}
          <button type="button" className="btn btn-quiet" onClick={cancel}>{t("取消")}</button>
        </div>
      )}
      {actorId && !missing && (
        <Prop label={boneTitle}>
          <div className="fill">
            <BoneChoice actorId={actorId} label={boneLabel} value={pending ? "" : current?.boneName ?? ""}
              choose={(boneName) => { if (change({ actorId, boneName })) cancel(); }} />
          </div>
        </Prop>
      )}
      {!!current && !pending && !missing && children}
    </>
  );
}
