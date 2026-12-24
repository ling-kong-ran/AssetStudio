import { Fragment, type KeyboardEvent, type MouseEvent, type ReactNode } from "react";
import { AudioWaveform, Box, ChevronDown, Eye, EyeOff, Link2, Plus, Sparkles, Volume2, VolumeX } from "lucide-react";
import { tcName, useT } from "../i18n";
import type { SceneAudioClip } from "../types";
import { useDirectorContext } from "./useDirector";

function OutlineRow({
  selected,
  hidden,
  indent,
  icon,
  name,
  tag,
  trail,
  onSelect,
  onContextMenu,
}: {
  selected: boolean;
  hidden: boolean;
  indent?: boolean;
  icon: ReactNode;
  name: string;
  tag?: ReactNode;
  trail: ReactNode;
  onSelect: () => void;
  onContextMenu: (e: MouseEvent) => void;
}) {
  return (
    <div
      className={`row${indent ? " indent" : ""}${selected ? " is-selected" : ""}${hidden ? " is-hidden" : ""}`}
      role="option"
      aria-selected={selected}
      tabIndex={0}
      onClick={onSelect}
      onKeyDown={(e: KeyboardEvent) => {
        if (e.key === "Enter") onSelect();
      }}
      onContextMenu={onContextMenu}
    >
      {icon}
      <span className="name" title={name}>{name}</span>
      {tag}
      <span className="trail" onClick={(e) => e.stopPropagation()}>{trail}</span>
    </div>
  );
}

function Group({
  title,
  count,
  open,
  onToggle,
  empty,
  children,
}: {
  title: string;
  count: number;
  open: boolean;
  onToggle: () => void;
  empty: string;
  children: ReactNode;
}) {
  return (
    <div className={`grp${open ? "" : " is-collapsed"}`}>
      <button type="button" className="grp-head" aria-expanded={open} onClick={onToggle}>
        <ChevronDown className="i disc" aria-hidden="true" />
        <span className="grp-title">{title}</span>
        <span className="count">{count}</span>
      </button>
      {open && (
        <div className="list" role="listbox" aria-label={title}>
          {count === 0 ? <div className="grp-empty">{empty}</div> : children}
        </div>
      )}
    </div>
  );
}

/** Outline drawer: the scene's actors (with their attached effects), standalone effects and sounds. */
export default function DirectorOutline() {
  const t = useT();
  const d = useDirectorContext();
  const { studio } = d;
  const eye = (visible: boolean, toggle: () => void) => (
    <button
      type="button"
      className="ibtn cmp"
      onClick={toggle}
      title={t("显示/隐藏")}
      aria-label={t("显示/隐藏")}
      aria-pressed={!visible}
    >
      {visible ? <Eye className="i sm" aria-hidden /> : <EyeOff className="i sm" aria-hidden />}
    </button>
  );
  const mute = (clips: SceneAudioClip[]) => {
    const quiet = clips.every((clip) => clip.muted), label = quiet ? t("取消静音") : t("静音");
    return (
      <button type="button" className="ibtn cmp" title={label} aria-label={label} aria-pressed={quiet} onClick={() => clips.forEach((clip) => studio.updateAudio(clip.id, { muted: !quiet }))}>
        {quiet ? <VolumeX className="i sm" aria-hidden /> : <Volume2 className="i sm" aria-hidden />}
      </button>
    );
  };
  const dealt = [...studio.actors, ...studio.items].flatMap((row) => (row.sounds ?? []).flatMap((sound) => {
    const clips = studio.audioClips.filter(({ by }) => by?.row === row.id && by.sound === sound.id);
    return clips.length ? [{ row, sound, clips }] : [];
  }));
  return (
    <section className="plate drawer outline" aria-label={t("大纲")}>
      <div className="plate-head">
        <span className="plate-title">{t("大纲")}</span>
        <span className="spacer" />
        <button type="button" className="btn btn-quiet has-icon" onClick={() => d.openAssets()} title={t("打开内容浏览器添加 3D 角色、特效与音效")}>
          <Plus className="i" aria-hidden />
          {t("添加资产")}
        </button>
      </div>
      <div className="outline-body">
        <Group
          title={t("角色与模型")}
          count={studio.actors.length}
          open={d.outlinerOpen.actors}
          onToggle={() => d.setOutlinerOpen((p) => ({ ...p, actors: !p.actors }))}
          empty={t("暂无角色 · 点击上方「+ 添加资产」")}
        >
          {studio.actors.map((actor) => {
            const attached = studio.items.filter((it) => it.socketBinding?.actorId === actor.id);
            return (
              <Fragment key={actor.id}>
                <OutlineRow
                  selected={d.selectedActorId === actor.id}
                  hidden={!actor.visible}
                  icon={<Box className="i g-motion" aria-hidden />}
                  name={tcName(actor.name)}
                  onSelect={() => d.selectActor(actor.id)}
                  onContextMenu={(e) => d.openActorContextMenu(e, actor)}
                  trail={eye(actor.visible, () => studio.updateActor(actor.id, { visible: !actor.visible }))}
                />
                {attached.map((item) => (
                  <OutlineRow
                    key={item.id}
                    indent
                    selected={studio.selectedId === item.id}
                    hidden={!item.visible}
                    icon={<Link2 className="i g-vfx" aria-hidden />}
                    name={tcName(item.name)}
                    tag={<span className="tag" title={item.socketBinding?.boneName}>{item.socketBinding?.boneName}</span>}
                    onSelect={() => d.selectVfx(item.id)}
                    onContextMenu={(e) => d.openVfxContextMenu(e, item)}
                    trail={eye(item.visible, () => studio.update(item.id, { visible: !item.visible }))}
                  />
                ))}
              </Fragment>
            );
          })}
        </Group>
        <Group
          title={t("特效")}
          count={d.unboundItems.length}
          open={d.outlinerOpen.vfx}
          onToggle={() => d.setOutlinerOpen((p) => ({ ...p, vfx: !p.vfx }))}
          empty={t("暂无独立特效")}
        >
          {d.unboundItems.map((item) => (
            <OutlineRow
              key={item.id}
              selected={studio.selectedId === item.id}
              hidden={!item.visible}
              icon={<Sparkles className="i g-vfx" aria-hidden />}
              name={tcName(item.name)}
              onSelect={() => d.selectVfx(item.id)}
              onContextMenu={(e) => d.openVfxContextMenu(e, item)}
              trail={eye(item.visible, () => studio.update(item.id, { visible: !item.visible }))}
            />
          ))}
        </Group>
        <Group
          title={t("音效")}
          count={studio.audioClips.length}
          open={d.outlinerOpen.audio}
          onToggle={() => d.setOutlinerOpen((p) => ({ ...p, audio: !p.audio }))}
          empty={t("暂无同步音效")}
        >
          {studio.audioClips.filter((clip) => !clip.by).map((clip) => (
            <OutlineRow
              key={clip.id}
              selected={d.selectedAudioId === clip.id}
              hidden={clip.muted}
              icon={<AudioWaveform className="i g-sfx" aria-hidden />}
              name={tcName(clip.name)}
              onSelect={() => d.selectAudio(clip.id)}
              onContextMenu={(e) => d.openAudioContextMenu(e, clip)}
              trail={mute([clip])}
            />
          ))}
          {/* Many clips can come from one sound of an actor or effect: they are one line. */}
          {dealt.map(({ row, sound, clips }) => (
            <OutlineRow
              key={`${row.id} ${sound.id}`}
              selected={clips.some((clip) => clip.id === d.selectedAudioId)}
              hidden={clips.every((clip) => clip.muted)}
              icon={<Link2 className="i g-sfx" aria-hidden />}
              name={`${tcName(row.name)} · ${tcName(sound.name ?? clips[0].name)}`}
              tag={clips.length > 1 ? <span className="tag num">×{clips.length}</span> : undefined}
              onSelect={() => d.showSound(row.id, sound.id)}
              onContextMenu={(e) => d.openAudioContextMenu(e, clips[0])}
              trail={mute(clips)}
            />
          ))}
        </Group>
      </div>
      <div className="outline-foot">
        <div className="kv">
          <span>{t("片长")}</span>
          <b className="num">{d.time.clock(d.time.last)}</b>
        </div>
        <div className="kv">
          <span>{t("镜头")}</span>
          <b className="num">{studio.shots.length}</b>
        </div>
      </div>
    </section>
  );
}
