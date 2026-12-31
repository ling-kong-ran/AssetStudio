import { useEffect, useMemo, useRef, useState } from "react";
import { Gamepad2, Keyboard, Plus, Trash2, X } from "lucide-react";
import { anotherView } from "../scene/picture/set";
import { sceneAudioEngine } from "../audioEngine";
import { useT } from "../i18n";
import type { PlayerAction, Scene, SceneControls, ScenePlayer } from "../types";
import Viewport, { type ViewportScene } from "../Viewport";
import { useDirectorContext } from "./useDirector";
import { bindingProblem, buttons, defaultKeys, initialPlayer, keyboard, newAction, rehearsal } from "./playback";
import "./controls.css";

function useKeyName() {
  const t = useT();
  const names: Record<string, string> = {
    MouseLeft: t("鼠标左键"), MouseRight: t("鼠标右键"), MouseMiddle: t("鼠标中键"), Space: t("空格"),
    ArrowUp: "↑", ArrowDown: "↓", ArrowLeft: "←", ArrowRight: "→",
  };
  return (key: string) => names[key] ?? key.replace(/^(Key|Digit)/, "");
}

type Session = { file: Scene; controls: SceneControls; play: boolean };

export function DirectorControls({ scene }: { scene: ViewportScene }) {
  const d = useDirectorContext(), t = useT();
  const [session, setSession] = useState<Session | null>(null);
  function open(play: boolean) {
    d.setPlaying(false);
    const file = d.studio.sceneFile();
    const id = file.actors.find(a => a.id === d.selectedActorId && a.visible)?.id ?? file.controls?.actorId ?? "";
    const controls = structuredClone(file.controls ?? { keys: defaultKeys, actorId: id, players: [], hudIds: [] });
    if (id && !controls.players.some(p => p.actorId === id)) controls.players.push(initialPlayer(id));
    controls.actorId = id;
    setSession({ file, controls, play: play && !bindingProblem(file, controls) });
  }
  return <>
    <button type="button" className="ibtn" title={t("导演台键位绑定")} aria-label={t("导演台键位绑定")} onClick={() => open(false)}>
      <Keyboard className="i" />
    </button>
    <button type="button" className="btn btn-quiet has-icon" title={t("试玩")} disabled={!d.studio.actors.some(a => a.visible)}
      onClick={() => open(true)}><Gamepad2 className="i" /><span>{t("试玩")}</span></button>
    {session && <ControlDialog session={session} scene={scene} close={() => setSession(null)} />}
  </>;
}

function ControlDialog({ session, scene, close }: { session: Session; scene: ViewportScene; close: () => void }) {
  const d = useDirectorContext(), t = useT(), keyName = useKeyName();
  const ref = useRef<HTMLDialogElement>(null);
  const { file } = session;
  const [controls, change] = useState(session.controls);
  const [play, setPlay] = useState(session.play);
  const [error, setError] = useState("");
  const player = controls.players.find(p => p.actorId === controls.actorId);
  const clips = player ? d.actorMeta[player.actorId]?.clips ?? [] : [];
  const visible = file.actors.filter(a => a.visible);
  const problems: Record<string, string> = {
    keys: t("按键重复，请为每个操作选择不同的按键。"), actor: t("请选择要操控的模型。"),
    action: t("请选择动作或要触发的内容。"), range: t("检查动作的起止帧与播放速度。"),
    speed: t("移动速度必须大于零。"), reference: t("检查绑定对象，常驻界面不能重复绑定。"),
  };
  const problem = problems[bindingProblem(file, controls) ?? ""];
  useEffect(() => {
    const el = ref.current!;
    el.showModal();
    return () => el.close();
  }, []);
  const choose = (id: string) => {
    if (!id) return;
    const players = controls.players.some(p => p.actorId === id) ? controls.players : [...controls.players, initialPlayer(id)];
    change({ ...controls, actorId: id, players });
  };
  const update = (patch: Partial<ScenePlayer>) => change({ ...controls,
    players: controls.players.map(p => p === player ? { ...p, ...patch } : p) });
  const action = (at: number, patch: Partial<PlayerAction>) =>
    update({ actions: player!.actions.map((a, i) => i === at ? { ...a, ...patch } : a) });
  const save = (start: boolean) => {
    const result = d.studio.updateScene({ controls: JSON.parse(JSON.stringify(controls)) });
    if (!result.ok) { setError(result.error ?? t("场景载入失败。")); return; }
    if (start) setPlay(true);
    else close();
  };
  const clip = (title: string, index: number | undefined, set: (id?: number) => void) =>
    <label>{title}<select value={index ?? ""} onChange={e => set(e.target.value === "" ? undefined : Number(e.target.value))}>
      <option value="">{t("无")}</option>
      {clips.map((name, i) => <option key={i} value={i}>{name}</option>)}
    </select></label>;
  const choices = (title: string, rows: { id: string; name: string }[], ids: string[], set: (ids: string[]) => void) =>
    rows.length > 0 && <div className="control-options"><span>{title}</span>{rows.map(row =>
      <label key={row.id}><input type="checkbox" checked={ids.includes(row.id)}
        onChange={e => set(e.target.checked ? [...ids, row.id] : ids.filter(id => id !== row.id))} />{row.name}</label>)}</div>;
  const ui = file.ui.map(r => ({ id: r.id, name: r.artboardId }));
  const directions = { forward: t("前进"), backward: t("后退"), left: t("向左"), right: t("向右") };
  const available = [...buttons, ...keyboard].filter(k => !Object.values(controls.keys).includes(k) && !player?.actions.some(a => a.key === k));
  return <dialog ref={ref} className={`director-controls ${play ? "is-playing" : ""}`} aria-label={t("导演台键位绑定")}
    onCancel={close} onKeyDown={e => e.stopPropagation()}>
    <header><Keyboard size={17} /><strong>{play ? t("试玩") : t("导演台键位绑定")}</strong>
      {play && <button type="button" onClick={() => setPlay(false)}>{t("修改键位")}</button>}
      <button type="button" aria-label={t("关闭")} onClick={close}><X size={17} /></button></header>
    {play ? <Play controls={controls} file={file} scene={scene} /> : <>
      <div className="control-scroll">
        <div className="control-fields">
          {(Object.keys(directions) as (keyof typeof directions)[]).map(dir => <label key={dir}>{directions[dir]}
            <select value={controls.keys[dir]} onChange={e => change({ ...controls, keys: { ...controls.keys, [dir]: e.target.value } })}>
              {keyboard.map(k => <option key={k} value={k}>{keyName(k)}</option>)}
            </select></label>)}
        </div>
        {choices(t("常驻界面"), ui, controls.hudIds, hudIds => change({ ...controls, hudIds }))}
        <div className="control-fields">
          <label>{t("操控模型")}<select value={controls.actorId} onChange={e => choose(e.target.value)}>
            <option value="" disabled>{t("选择模型")}</option>
            {visible.map(a => <option key={a.id} value={a.id}>{a.name}</option>)}</select></label>
          {player && <>
            <label>{t("移动速度")} (m/s)<input type="number" step="any" value={player.metresPerSecond}
              onChange={e => update({ metresPerSecond: Number(e.target.value) })} /></label>
            {clip(t("待机"), player.idleClip, idleClip => update({ idleClip }))}
            {clip(t("移动"), player.moveClip, moveClip => update({ moveClip }))}
          </>}
        </div>
        {player && player.actions.map((a, i) => <div className="control-action" key={i}>
          <div className="control-fields">
            <label>{t("触发键")}<select value={a.key} onChange={e => action(i, { key: e.target.value })}>
              {[...buttons, ...keyboard].map(k => <option key={k} value={k}>{keyName(k)}</option>)}
            </select></label>
            {clip(t("动作"), a.clipIndex, clipIndex => action(i, { clipIndex }))}
            <label>{t("起始帧")}<input type="number" value={a.actionFrom} onChange={e => action(i, { actionFrom: Number(e.target.value) })} /></label>
            <label>{t("结束帧")}<input type="number" value={a.actionTo} onChange={e => action(i, { actionTo: Number(e.target.value) })} /></label>
            <label>{t("播放速度")}<input type="number" step="any" value={a.actionSpeed} onChange={e => action(i, { actionSpeed: Number(e.target.value) })} /></label>
            <button type="button" title={t("移除绑定")} onClick={() => update({ actions: player.actions.filter(row => row !== a) })}><Trash2 size={15} /></button>
          </div>
          {choices(t("特效"), file.items, a.itemIds, itemIds => action(i, { itemIds }))}
          {choices(t("界面"), ui.filter(r => !controls.hudIds.includes(r.id) || a.interfaceIds.includes(r.id)), a.interfaceIds, interfaceIds => action(i, { interfaceIds }))}
          {choices(t("音效"), file.audioClips, a.audioIds, audioIds => action(i, { audioIds }))}
        </div>)}
        {player && <button type="button" disabled={!available.length} onClick={() => update({ actions: [...player.actions, newAction(file, available[0])] })}>
          <Plus size={15}/>{t("添加动作绑定")}</button>}
        <p>{t("切换模型可分别设置动作。试玩时按 Tab 切换已绑定的模型。键位随场景保存。")}</p>
      </div>
      <footer>{(problem || error) && <span role="alert">{problem || error}</span>}
        <button type="button" disabled={!!problem} onClick={() => save(false)}>{t("应用")}</button>
        <button type="button" className="primary" disabled={!!problem} onClick={() => save(true)}>{t("应用并试玩")}</button>
      </footer>
    </>}
  </dialog>;
}

function Play({ controls, file, scene }: { controls: SceneControls; file: Scene; scene: ViewportScene }) {
  const keyName = useKeyName(), t = useT();
  const set = useMemo(() => scene.set && anotherView(scene.set), [scene.set]);
  useEffect(() => () => set?.dispose(), [set]);
  const [game] = useState(() => rehearsal(file, controls));
  const [view, setView] = useState(() => game.step(0));
  const [error, setError] = useState("");
  const choose = (id: string) => { sceneAudioEngine.stopTimeline(); game.select(id); };
  const trigger = (key: string) => {
    const a = game.press(key);
    if (a) sceneAudioEngine.scheduleFromFrame(a.actionFrom, file.fps, file.audioClips.filter(c => a.audioIds.includes(c.id)),
      err => setError(err.message), a.actionSpeed);
  };
  useEffect(() => {
    let request = 0, last = performance.now();
    const tick = (now: number) => {
      setView(game.step(Math.max(0, now - last) / 1000));
      last = now;
      request = requestAnimationFrame(tick);
    };
    const blur = () => { game.held.clear(); last = performance.now(); };
    const down = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.altKey || e.metaKey || e.code === "Escape") return;
      if (e.target instanceof HTMLSelectElement && e.code !== "Tab") return;
      if (e.code !== "Tab" && !keyboard.includes(e.code)) return;
      e.preventDefault();
      e.stopPropagation();
      if (e.repeat) return;
      if (e.code === "Tab") {
        const i = controls.players.findIndex(p => p.actorId === game.step(0).actorId);
        choose(controls.players[(i + 1) % controls.players.length].actorId);
      } else trigger(e.code);
    };
    const up = (e: KeyboardEvent) => game.held.delete(e.code);
    window.addEventListener("keydown", down, true);
    window.addEventListener("keyup", up);
    window.addEventListener("blur", blur);
    request = requestAnimationFrame(tick);
    return () => {
      window.removeEventListener("keydown", down, true);
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", blur);
      cancelAnimationFrame(request);
      sceneAudioEngine.stopTimeline();
    };
  }, [game, controls, file]);
  const player = view.player;
  return <>
    <div className="control-stage" data-actor={view.actorId} data-state={view.action?.key ?? (view.running ? "moving" : "idle")}
      onContextMenu={e => e.preventDefault()} onPointerDown={e => {
        if (buttons[e.button]) { e.preventDefault(); trigger(buttons[e.button]); game.held.delete(buttons[e.button]); }
      }}>
      <Viewport items={view.items} actors={view.actors} frame={view.frame} fps={file.fps} playing selectedId={null}
        grid={false} anchorEnabled={false} view="perspective" resetKey={0} replay={null} onSelect={() => {}} onDropAsset={() => {}}
        scene={{ ...scene, set, through: true, playCamera: view.playCamera, ui: view.ui }} />
    </div>
    <footer>{error && <span role="alert">{error}</span>}
      <select value={view.actorId} aria-label={t("操控模型")} onChange={e => { choose(e.target.value); e.target.blur(); }}>
        {controls.players.map(p => <option key={p.actorId} value={p.actorId}>{file.actors.find(a => a.id === p.actorId)?.name}</option>)}
      </select>
      {controls.players.length > 1 && <kbd>Tab</kbd>}
      <kbd>{Object.values(controls.keys).map(keyName).join(" ")}</kbd>{t("移动")}
      {player.actions.map(a => <kbd key={a.key}>{keyName(a.key)}</kbd>)}
      <kbd>Esc</kbd>{t("退出")}
    </footer>
  </>;
}
