import { useEffect, useRef, useState } from "react";
import { Camera, Copy, Crosshair, Plus, Scissors, SlidersHorizontal, Trash2, TriangleAlert } from "lucide-react";
import { openContextMenu } from "../ContextMenu";
import { useT } from "../i18n";
import { spansOf, startShot } from "../scene/shots";
import type { Shot } from "../types";
import { TrackHead } from "./TrackHead";
import { fNum } from "./model";
import { useDirectorContext } from "./useDirector";

const HEIGHT = 34;

/** The shots of the scene, one after the other. Dragging the beginning of one gives its time to its neighbour. */
export function ShotTrack() {
  const t = useT();
  const d = useDirectorContext();
  const { studio, time } = d;
  const lane = useRef<HTMLDivElement | null>(null);
  const [trim, setTrim] = useState<{ id: string; from: number } | null>(null);
  const shots = trim ? startShot(studio.shots, studio.frames, trim.id, trim.from) : studio.shots;
  const spans = spansOf(shots, studio.frames);
  const trimRef = useRef(trim);
  trimRef.current = trim;

  const { trimShot } = d;
  const trimming = trim !== null;
  useEffect(() => {
    if (!trimming) return;
    const move = (e: PointerEvent) => {
      const rect = lane.current?.getBoundingClientRect();
      if (rect?.width) setTrim((now) => now && { ...now, from: Math.round(((e.clientX - rect.left) / rect.width) * time.span) });
    };
    const up = () => {
      const now = trimRef.current;
      setTrim(null);
      if (now) trimShot(now.id, now.from);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    return () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
  }, [trimming, time.span, trimShot]);

  const menu = (e: React.MouseEvent, shot: Shot | null) => {
    const frame = d.laneFrameAt(e as React.MouseEvent<HTMLElement>, lane.current);
    openContextMenu(e, [
      { type: "header", label: shot ? t("镜头 · {name}", { name: shot.name }) : t("镜头轨") },
      ...(shot ? [{ label: t("选中并检视属性"), icon: <SlidersHorizontal size={13} />, onClick: () => d.selectShot(shot.id) }] : []),
      { label: t("跳转播放头到 F{frame}", { frame: fNum(frame) }), icon: <Crosshair size={13} />, onClick: () => d.seek(frame) },
      { label: t("在 F{frame} 切开镜头", { frame: fNum(frame) }), icon: <Scissors size={13} />, onClick: () => { d.seek(frame); d.cutShot(frame); } },
      { label: t("从 F{frame} 起新建镜头", { frame: fNum(frame) }), icon: <Plus size={13} />, onClick: () => { d.seek(frame); d.addShot(frame); } },
      ...(shot ? [
        { label: t("复制到 F{frame}", { frame: fNum(frame) }), icon: <Copy size={13} />, onClick: () => { d.seek(frame); d.addShot(frame, shot); } },
        { type: "divider" as const },
        { label: t("删除镜头"), icon: <Trash2 size={13} />, danger: true, disabled: studio.shots.length < 2, onClick: () => d.dropShot(shot.id) },
      ] : []),
    ]);
  };

  return (
    <>
      <TrackHead
        icon={<Camera className="i sm" aria-hidden />}
        tone="shot"
        title={t("分镜")}
        sub={t("{n} 个镜头", { n: studio.shots.length })}
        height={HEIGHT}
        onContextMenu={(e) => menu(e, null)}
        trail={
          <>
            <button type="button" className="ibtn cmp" title={t("在播放头切开镜头")} aria-label={t("在播放头切开镜头")} onClick={() => d.cutShot()}>
              <Scissors className="i sm" aria-hidden />
            </button>
            <button type="button" className="ibtn cmp" title={t("从播放头起新建镜头")} aria-label={t("从播放头起新建镜头")} onClick={() => d.addShot()}>
              <Plus className="i sm" aria-hidden />
            </button>
          </>
        }
      />
      <div ref={lane} className="tl-lane shots" style={{ height: HEIGHT }} data-testid="shot-lane" onContextMenu={(e) => e.target === e.currentTarget && menu(e, null)}>
        {shots.map((shot, i) => {
          const { from, to } = spans[i], left = time.x(from), selected = d.selectedShotId === shot.id;
          const found = d.track?.findings.filter((one) => one.shotId === shot.id) ?? [];
          const seconds = `F${fNum(from)}–F${fNum(to)}`;
          return (
            <div
              key={shot.id}
              role="button"
              tabIndex={0}
              aria-pressed={selected}
              aria-label={t("镜头 {name}，{span}", { name: shot.name, span: seconds })}
              data-shot={shot.id}
              className={`clip shot${selected ? " is-selected" : ""}${trim?.id === shot.id ? " is-trim" : ""}`}
              style={{ left: `${left}%`, width: `${time.x(to + 1) - left}%` }}
              title={[`${shot.name} · ${seconds}`, ...found.map((one) => one.what)].join("\n")}
              onClick={() => d.selectShot(shot.id)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  d.selectShot(shot.id);
                }
                if (e.key === "Delete" && studio.shots.length > 1) {
                  e.stopPropagation();
                  d.dropShot(shot.id);
                }
              }}
              onContextMenu={(e) => {
                e.stopPropagation();
                menu(e, shot);
              }}
            >
              {i > 0 && (
                <span
                  className="shot-edge"
                  title={t("拖动，改变从哪一帧开始")}
                  onClick={(e) => e.stopPropagation()}
                  onPointerDown={(e) => {
                    if (e.button !== 0) return;
                    e.stopPropagation();
                    setTrim({ id: shot.id, from: shot.from });
                  }}
                />
              )}
              {shot.blend !== undefined && <span className="shot-blend" style={{ width: `${(shot.blend / (to + 1 - from)) * 100}%` }} aria-hidden="true" />}
              <span className="ct">{shot.name}</span>
              <span className="cs">{`${Number(shot.lens.mm.toFixed(1))} mm`}</span>
              {found.length > 0 && <TriangleAlert className="i shot-warn" aria-hidden />}
            </div>
          );
        })}
      </div>
    </>
  );
}
