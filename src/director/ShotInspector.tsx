import { Camera, Plus, Scissors, TriangleAlert } from "lucide-react";
import { formatFixed, useT } from "../i18n";
import { Fields, type Values } from "../scene/Fields";
import { blank, rowFields, useSceneFormat, type SceneField, type SceneFields } from "../scene/format";
import { READY, isReady, withReady } from "../scene/framings";
import { optionLabel } from "../scene/labels";
import { reframed, spansOf } from "../scene/shots";
import type { Shot } from "../types";
import NumField from "../shell/NumField";
import { Prop, Section } from "./controls";
import { fNum } from "./model";
import SetFields from "./SetFields";
import { useDirectorContext } from "./useDirector";

const inside = (specs: SceneFields, name: string) => (specs[name] as SceneField & { type: "group" }).fields;
const standards = (specs: SceneFields): Values => Object.fromEntries(Object.entries(specs).flatMap(([name, spec]) => (spec.standard === undefined ? [] : [[name, spec.standard]])));
const PARTS = ["lens", "frame", "pose"] as const;
type Part = (typeof PARTS)[number];

/** What is wrong with the shots, or with one of them. */
export function ShotFindings({ shotId }: { shotId: string }) {
  const d = useDirectorContext();
  const found = d.track?.findings.filter((one) => one.shotId === shotId) ?? [];
  if (!found.length) return null;
  return (
    <div className="shot-findings" role="status">
      {found.map((one, i) => (
        <button key={i} type="button" className="shot-finding" onClick={() => d.seek(one.frame)}>
          <TriangleAlert className="i sm" aria-hidden />
          <span><span className="num">F{fNum(one.frame)}</span> {one.what}</span>
        </button>
      ))}
    </div>
  );
}

/** The fields of a shot, as the format has them. */
export function ShotInspector({ shot }: { shot: Shot }) {
  const t = useT();
  const d = useDirectorContext();
  const { studio, time } = d;
  const { error } = useSceneFormat();
  const specs = rowFields("shots");
  const at = studio.shots.indexOf(shot), span = spansOf(studio.shots, studio.frames)[at];
  const sec = (id: string) => Boolean(d.collapsedSections[id]);
  if (!specs) return error ? <div className="banner error">{error}</div> : null;

  const put = (next: Shot) => d.putShots(studio.shots.map((row) => (row.id === shot.id ? next : row)));
  const lens = inside(specs, "lens"), framing = inside(specs, "frame"), pose = inside(specs, "pose");
  const to = inside(inside(specs, "move"), "to"), rest = standards(framing);
  const things = {
    actors: studio.actors.map((a) => ({ id: a.id, name: a.name, bones: d.actorMeta[a.id]?.bones ?? [] })),
    items: studio.items.map((i) => ({ id: i.id, name: i.name })),
    away: d.track ? Number(d.track.focus[time.clamp(d.frame)].toFixed(2)) : null,
  };
  const everything = [...studio.actors, ...studio.items][0]?.id;
  /** What an optional field begins with: what leaving it out means, or the value nearest to that. */
  const begin = (name: string, spec: SceneField) =>
    spec.standard ?? (spec.type === "subjects" ? (everything ? [everything] : undefined) : spec.type === "number" ? spec.max : undefined);
  const change = (part: Part, next: Values) => put({ ...shot, [part]: next });
  /** A move is there as long as something changes. */
  const goTo = (part: Part, next: Values) => {
    const { [part]: _old, ...others } = shot.move?.to ?? {}, ends = Object.keys(next).length ? { ...others, [part]: next } : others;
    const { move, ...still } = shot;
    put(Object.keys(ends).length ? { ...still, move: { to: ends, ease: move?.ease ?? "smooth" } } : still);
  };
  const free = d.stageView !== "shots";

  return (
    <>
      <div className="insp-obj">
        <span className="glyph g-shot"><Camera className="i" aria-hidden /></span>
        <span className="insp-obj-text">
          <span className="t" title={shot.name}>{shot.name}</span>
          <span className="s">{`F${fNum(span.from)}–F${fNum(span.to)} · ${t("{n} 秒", { n: formatFixed((span.to + 1 - span.from) / time.fps, 1) })}`}</span>
        </span>
      </div>
      <ShotFindings shotId={shot.id} />
      <Section id="shot.time" title={t("时间")} collapsed={sec("shot.time")} onToggle={d.toggleSection} summary={`F${fNum(span.from)}`}>
        <Prop label={t("名称")}>
          <label className="input fill">
            <input type="text" value={shot.name} aria-label={t("镜头名称")} onChange={(e) => e.target.value.trim() && put({ ...shot, name: e.target.value })} />
          </label>
        </Prop>
        {at > 0 && (
          <>
            <Prop label={t("起始帧")}>
              <NumField label={t("镜头起始帧")} value={shot.from} late digits={0} step={1} min={studio.shots[at - 1].from + 1} max={span.to}
                onChange={(from) => d.trimShot(shot.id, from)} />
            </Prop>
            <Prop label={t("接上一个")}>
              <select className="fill" aria-label={t("怎样接上一个镜头")} value={shot.blend ? "blend" : "cut"} onChange={(e) => {
                const { blend: _blend, ...cut } = shot;
                put(e.target.value === "cut" ? cut : { ...cut, blend: Math.min(span.to + 1 - span.from, time.length(0.5)) });
              }}>
                <option value="cut">{t("直接切换")}</option>
                <option value="blend">{t("相机移过来")}</option>
              </select>
              {shot.blend !== undefined && (
                <NumField label={t("移过来用多少帧")} value={shot.blend} digits={0} step={1} min={1} max={span.to + 1 - span.from} unit={t("帧")}
                  onChange={(blend) => put({ ...shot, blend: Math.round(blend) })} />
              )}
            </Prop>
          </>
        )}
        <button type="button" className="btn btn-secondary has-icon block" disabled={d.frame <= span.from || d.frame > span.to} onClick={() => d.cutShot()}>
          <Scissors className="i" aria-hidden />
          {t("在 F{frame} 切开", { frame: fNum(d.frame) })}
        </button>
      </Section>

      <Section id="shot.frame" title={t("取景")} collapsed={sec("shot.frame")} onToggle={d.toggleSection}>
        <div className="seg shot-kind" role="radiogroup" aria-label={t("怎样取景")}>
          <button type="button" role="radio" aria-checked={!!shot.frame} className={shot.frame ? "is-active" : ""}
            onClick={() => shot.frame || put(reframed(shot, { frame: blank(shot.name).shots[0].frame }))}>
            {t("对着主体")}
          </button>
          <button type="button" role="radio" aria-checked={!!shot.pose} className={shot.pose ? "is-active" : ""} disabled={!shot.pose && !d.poseNow}
            onClick={() => !shot.pose && d.poseNow && put(reframed(shot, { pose: { ...d.poseNow, ...(shot.frame?.roll ? { roll: shot.frame.roll } : {}) } }))}>
            {t("固定机位")}
          </button>
        </div>
        {shot.frame && READY.map((group) => (
          <Prop key={group.id} label={group.label}>
            <div className="seg shrink ready" role="group" aria-label={group.label}>
              {group.options.map((one) => {
                const on = isReady(shot.frame!, one, rest);
                return (
                  <button key={one.id} type="button" aria-pressed={on} className={on ? "is-active" : ""} onClick={() => put({ ...shot, frame: withReady(shot.frame!, one, rest) })}>
                    {one.label}
                  </button>
                );
              })}
            </div>
          </Prop>
        ))}
        {shot.frame && <Fields owner="frame" specs={framing} value={shot.frame as unknown as Values} things={things} begin={begin} onChange={(next) => change("frame", next)} />}
        {shot.pose && <Fields owner="pose" specs={pose} value={shot.pose as unknown as Values} things={things} begin={begin} onChange={(next) => change("pose", next)} />}
      </Section>

      <Section id="shot.lens" title={t("镜头参数")} collapsed={sec("shot.lens")} onToggle={d.toggleSection} summary={`${formatFixed(shot.lens.mm, 0)} mm`}>
        <Fields owner="lens" specs={lens} value={shot.lens as unknown as Values} things={things} begin={begin} onChange={(next) => change("lens", next)} />
      </Section>

      <Section id="shot.move" title={t("运动")} collapsed={sec("shot.move")} onToggle={d.toggleSection} summary={shot.move ? optionLabel(shot.move.ease) : t("不动")}>
        <p className="section-note">{t("镜头结束时哪些数值变成多少，相机在整个镜头里走过去。")}</p>
        {shot.move && (
          <Prop label={t("节奏")}>
            <select className="fill" aria-label={t("运动节奏")} value={shot.move.ease} onChange={(e) => put({ ...shot, move: { ...shot.move!, ease: e.target.value } })}>
              {(inside(specs, "move").ease as SceneField & { type: "choice" }).options.map((one) => <option key={one} value={one}>{optionLabel(one)}</option>)}
            </select>
          </Prop>
        )}
        {(["lens", shot.frame ? "frame" : "pose"] as const).map((part) => (
          <Fields key={part} owner={part} specs={inside(to, part)} value={(shot.move?.to[part] ?? {}) as Values} things={things}
            more={part === "lens" ? t("改变镜头参数") : t("改变取景")}
            begin={(name, spec) => (shot[part] as unknown as Values | undefined)?.[name] ?? begin(name, spec)}
            onChange={(next) => goTo(part, next)} />
        ))}
        {shot.pose && free && (
          <button type="button" className="btn btn-secondary has-icon block" onClick={() => {
            const view = d.cameraNow();
            if (view) goTo("pose", { position: view.position, target: view.target });
          }}>
            <Plus className="i" aria-hidden />
            {t("用当前视角作为终点")}
          </button>
        )}
      </Section>
    </>
  );
}

/** The fields of the scene itself. */
export function SceneInspector() {
  const t = useT();
  const d = useDirectorContext();
  const { studio, time } = d;
  const { format, error } = useSceneFormat();
  if (!format) return error ? <div className="banner error">{error}</div> : null;
  const limits = (spec: SceneField) => spec as SceneField & { type: "integer" };
  const size = inside(format.scene, "frame");
  return (
    <>
      <Section id="scene.time" title={t("片长")} collapsed={Boolean(d.collapsedSections["scene.time"])} onToggle={d.toggleSection} summary={time.clock(time.last)}>
        <Prop label={t("总帧数")}>
          <NumField label={t("总帧数")} value={studio.frames} late digits={0} step={time.fps} min={limits(format.scene.frames).min} max={limits(format.scene.frames).max} unit={t("帧")}
            onChange={(frames) => d.changeScene({ frames: Math.round(frames) })} />
        </Prop>
        <Prop label={t("时长")}>
          <NumField label={t("时长（秒）")} value={studio.frames / time.fps} late digits={2} step={0.5} min={1 / time.fps} max={limits(format.scene.frames).max / time.fps} unit={t("秒")}
            onChange={(seconds) => d.changeScene({ frames: time.length(seconds) })} />
        </Prop>
        <Prop label={t("帧率")}>
          <NumField label={t("帧率")} value={studio.fps} late digits={0} step={1} min={limits(format.scene.fps).min} max={limits(format.scene.fps).max} unit="FPS"
            onChange={(fps) => d.changeScene({ fps: Math.round(fps) })} />
        </Prop>
      </Section>
      <Section id="scene.picture" title={t("画面")} collapsed={Boolean(d.collapsedSections["scene.picture"])} onToggle={d.toggleSection}
        summary={`${studio.frame.width} × ${studio.frame.height}`}>
        {(["width", "height"] as const).map((side) => (
          <Prop key={side} label={side === "width" ? t("画面宽") : t("画面高")}>
            <NumField label={side === "width" ? t("画面宽") : t("画面高")} value={studio.frame[side]} late digits={0} step={10} min={limits(size[side]).min} max={limits(size[side]).max} unit="px"
              onChange={(next) => d.changeScene({ frame: { ...studio.frame, [side]: Math.round(next) } })} />
          </Prop>
        ))}
      </Section>
      <SetFields specs={inside(format.scene, "set")} />
      <div className="section">
        <p className="note">{t("点选角色、特效、音轨或镜头，就能修改它们。")}</p>
      </div>
    </>
  );
}
