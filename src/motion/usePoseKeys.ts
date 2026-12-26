import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Euler, MathUtils, Quaternion } from "three";
import { apiJson, errorCode, errorPayload } from "../coreApi";
import { t } from "../i18n";
import type { JointPose } from "../poseGizmo";
import { projectDraftKey } from "../projects";
import { jsonPost } from "../useProduction";
import { keyedPose, keyedTracks, momentOf, product, REACH, sameBody, type ClipSpan, type MotionAt, type PoseKey, type Quat, type StageBody, type Vec3 } from "./poseKeys";

/** The motion on the stage: one of the library, a built-in one, or the sample of an empty library. */
export type StageClip = { assetId: string } | { presetId: string } | { sample: "walk" };

/** A saved document of changes (`MotionDocumentModel` in `core_daemon/motion_doc.py`). */
interface MotionDocument {
  assetId: string;
  baseAssetId: string | null;
  keysInClip: boolean;
  clipIndex: number;
  fps: number;
  rootMotionMode: "in_place" | "root_motion";
  overrides: PoseKey[];
  contacts: unknown[];
  socketConstraints: unknown[];
  autoPhysics: boolean;
  physicsBlend: number;
  replaceSource: boolean;
}

export interface KeyRef {
  bone: string;
  frame: number;
}

/** What can be changed on a clip. `keys` is the only list of them: the stage, the time line and saving go by it. */
interface Changes {
  keys: PoseKey[];
  physics: { on: boolean; blend: number };
}

/** The changes on one clip, with the steps that led there. */
interface Draft {
  doc: MotionDocument | null;
  saved: Changes;
  now: Changes;
  past: Changes[];
  future: Changes[];
  /** The job that saves them; empty until it has started. */
  saving: string | null;
  /** Set while one field is being changed: its steps are undone as one. */
  step: string | null;
}

/** The body, and what it and the clip have in common. */
interface Stage {
  clip: StageClip;
  body: StageBody;
  joints: string[];
  loop: boolean;
  lastFrame: number;
}

type OnBody = Omit<Stage, "clip" | "body"> & { keys: Array<PoseKey | null> };

const FPS = 30;
const HISTORY = 50;
const NOTHING: Changes = { keys: [], physics: { on: false, blend: 0.65 } };
const EMPTY: Draft = { doc: null, saved: NOTHING, now: NOTHING, past: [], future: [], saving: null, step: null };

/** The drafts of each project. They outlive the workshop, which goes when the person looks into another one. */
const DRAFTS = new Map<string, Map<string, Draft>>();
function draftsOf(project: string): Map<string, Draft> {
  const drafts = DRAFTS.get(project) ?? new Map<string, Draft>();
  DRAFTS.set(project, drafts);
  return drafts;
}

/** What outlives the page: the changes on every clip of a project that are not saved, without the steps that led there. */
type Kept = Record<string, Pick<Draft, "now" | "saving">>;

export const clipId = (clip: StageClip) => JSON.stringify(clip);
const bodyId = (body: StageBody) => body.modelId ?? `mannequin ${body.mannequin}`;
/** Physics and sockets are worked out when a motion is saved, on top of its keys. */
const worksOnSaving = (doc: MotionDocument | null) => Boolean(doc?.baseAssetId && ((doc.autoPhysics && doc.physicsBlend) || doc.socketConstraints.length));
const written = new WeakMap<Changes, string>();
/** Changes as text, to tell whether two of them are the same. */
function inWords(changes: Changes): string {
  if (!written.has(changes)) {
    const keys = changes.keys.map((key) => JSON.stringify([key.frame, key.bone, key.ease, key.rotation, key.translation, key.reach ?? [null, null], key.body?.modelId ?? null, key.body?.mannequin ?? null]));
    written.set(changes, JSON.stringify([keys.sort(), changes.physics.on && changes.physics.blend]));
  }
  return written.get(changes)!;
}
const isDirty = (draft: Draft) => inWords(draft.now) !== inWords(draft.saved);

/** Drafts without a change are read anew: their document may be another one by now. */
function forgetSaved(drafts: Map<string, Draft>) {
  for (const [id, kept] of drafts) if (!isDirty(kept)) drafts.delete(id);
}

/** The turn of a pose against the motion under it, in degrees around the joint's own axes. */
export function anglesOf(motion: Quat, pose: Quat): Vec3 {
  const turn = new Quaternion(...motion).normalize().invert().multiply(new Quaternion(...pose).normalize());
  const { x, y, z } = new Euler().setFromQuaternion(turn, "XYZ");
  return [x, y, z].map((v) => Math.round(MathUtils.radToDeg(v) * 10) / 10 + 0) as Vec3;
}
export const turnedBy = (motion: Quat, degrees: Vec3): Quat =>
  product(motion, new Quaternion().setFromEuler(new Euler(...degrees.map(MathUtils.degToRad) as Vec3, "XYZ")).toArray() as Quat);

/** Pose keys of the motion on the stage. `reload` counts up when a rig map or a document may have changed behind them. `resume` is
 * given the job of a page that is gone, which saves keys of a clip; `settle` is to be called when it is over. It does nothing while
 * the page watches another job: `takeUpGone` is to be called when that one is settled. */
export function usePoseKeys(reload: number, onError: (message: string) => void, resume: (job: string) => void) {
  const [project] = useState(() => projectDraftKey("asset-studio.v1.motion-keys"));
  const drafts = useRef<Map<string, Draft>>(null!);
  if (!drafts.current) {
    drafts.current = draftsOf(project);
    forgetSaved(drafts.current);
  }
  const stages = useRef(new Map<string, Omit<OnBody, "keys">>());
  const carried = useRef(new WeakMap<PoseKey, Map<string, PoseKey | null>>());
  const [stage, setStage] = useState<Stage | null>(null);
  const [draft, setDraftState] = useState<Draft>(EMPTY);
  const [, setArrived] = useState(0);
  /** The clip on the stage, also for what is called after a wait. */
  const shownId = useRef("");

  const seen = useRef(reload);
  if (seen.current !== reload) {
    seen.current = reload;
    stages.current.clear();
    carried.current = new WeakMap();
    forgetSaved(drafts.current);
  }

  const onBody = (key: PoseKey, body: StageBody): PoseKey | null | undefined =>
    sameBody(key.body, body) ? key : carried.current.get(key)?.get(bodyId(body));

  /** Asks the daemon for the keys that were set on another body, and for what `clip` and `body` have in common. */
  const carry = useCallback(async (clip: StageClip, body: StageBody, keys: PoseKey[]) => {
    const id = `${clipId(clip)} ${bodyId(body)}`;
    const missing = keys.filter((key) => onBody(key, body) === undefined);
    const known = stages.current.get(id);
    if (known && !missing.length) return known;
    const { keys: there, ...found } = await apiJson<OnBody>("/production/motion/keys", jsonPost({ clip, body, clipIndex: 0, fps: FPS, keys: missing }));
    stages.current.set(id, found);
    missing.forEach((key, i) => carried.current.set(key, (carried.current.get(key) ?? new Map()).set(bodyId(body), there[i])));
    return found;
  }, []);

  const unkept = useRef(false);
  const readKept = useCallback((): Kept => {
    let text: string | null = null;
    try {
      text = localStorage.getItem(project);
      return JSON.parse(text ?? "{}");
    } catch {
      if (text !== null) { // without storage there is nothing to read, and the next change says that it cannot be kept
        localStorage.removeItem(project);
        onError(t("上次没保存的关键帧，记录已经损坏，读不出来，只能重新摆"));
      }
      return {};
    }
  }, []);
  const rewriteKept = useCallback((next: (all: Kept) => void) => {
    try {
      const all = readKept();
      next(all);
      if (Object.keys(all).length) localStorage.setItem(project, JSON.stringify(all));
      else localStorage.removeItem(project);
      unkept.current = false;
    } catch (err) {
      if (!unkept.current) onError(t("没保存的关键帧没能存在这台电脑上，关掉窗口就会丢失，请先应用：{reason}", { reason: err instanceof Error ? err.message : String(err) }));
      unkept.current = true;
    }
  }, []);
  /** Every change of a draft goes through here: it is kept as it is made. */
  const keep = useCallback((id: string, draft: Draft) => {
    drafts.current.set(id, draft);
    rewriteKept((all) => {
      if (isDirty(draft)) all[id] = { now: draft.now, saving: draft.saving };
      else delete all[id];
    });
  }, []);

  const put = useCallback((id: string, changed: Draft) => {
    keep(id, changed);
    if (id === shownId.current) setDraftState(changed);
  }, []);

  /** A job that saved the keys of a clip is over: they are done with, or open again. */
  const settleKept = useCallback((job: string, done: boolean) => rewriteKept((all) => {
    for (const [id, one] of Object.entries(all)) {
      if (one.saving !== job) continue;
      if (done) delete all[id];
      else one.saving = null;
    }
  }), []);

  const settle = useCallback((job: string, done: boolean): string | null => {
    settleKept(job, done);
    const [id, current] = [...drafts.current].find(([, one]) => one.saving === job) ?? [];
    if (!id || !current) return null;
    if (done) drafts.current.delete(id);
    else put(id, { ...current, saving: null });
    return id;
  }, []);

  /** Jobs that a page which is gone started. The clip they save keys of may never be on the stage again: its saved version takes its place. */
  const settleGone = useCallback(async () => {
    for (const [id, { saving: job }] of Object.entries(readKept())) {
      if (!job) continue;
      const status = await apiJson<{ status: string }>("/production/jobs/" + encodeURIComponent(job)).then((found) => found.status, (err) => {
        if (err.status === 404) return "gone";
        throw err;
      });
      if (readKept()[id]?.saving !== job) continue; // it was settled in the meantime
      if (status === "gone") settle(job, false);
      // The stage hears from `resume` when a clip that is open here has been saved.
      else if ((status === "succeeded" || status === "failed") && !drafts.current.has(id)) settleKept(job, status === "succeeded");
      else resume(job);
    }
  }, []);
  const takeUpGone = useCallback(() => void settleGone().catch((err) => onError(err instanceof Error ? err.message : String(err))), []);

  const load = useCallback(async (clip: StageClip): Promise<Draft> => {
    const id = clipId(clip), known = drafts.current.get(id);
    if (known) return known;
    await settleGone();
    const doc = "assetId" in clip ? await apiJson<MotionDocument>("/production/motion/doc/" + encodeURIComponent(clip.assetId) + "?clipIndex=0") : null;
    const saved: Changes = doc ? { keys: doc.overrides, physics: { on: doc.autoPhysics, blend: doc.physicsBlend } } : NOTHING;
    const kept = readKept()[id];
    // An empty job is one that had not started when the page went.
    const opened: Draft = { ...EMPTY, doc, saved, now: kept?.now ?? saved, saving: kept?.saving || null };
    drafts.current.set(id, opened);
    return opened;
  }, []);

  /** Whether the stage lays the keys on the motion itself. What is worked out on saving can only be seen in the saved motion,
   * which is shown until something is changed. */
  const layered = useCallback(async (clip: StageClip) => {
    const found = await load(clip);
    return !worksOnSaving(found.doc) || isDirty(found);
  }, [load]);

  /** Loads a clip with its keys for `body`. The result puts it on the stage, together with the picture it belongs to. */
  const open = useCallback(async (clip: StageClip, body: StageBody): Promise<() => void> => {
    const id = clipId(clip), opened = await load(clip);
    let found: Omit<OnBody, "keys">;
    try {
      found = await carry(clip, body, opened.now.keys);
    } catch (err) {
      const gone = errorCode(err) === "KEY_BODY_GONE" ? errorPayload(err)?.modelId : null;
      const keys = opened.now.keys.filter((key) => key.body?.modelId !== gone);
      if (!gone || keys.length === opened.now.keys.length) throw err;
      onError(t("有 {n} 个没保存的关键帧是在一个已经删除的角色身上摆的，不能再用，已经去掉", { n: opened.now.keys.length - keys.length }));
      keep(id, { ...opened, now: { ...opened.now, keys }, past: [], future: [] });
      return open(clip, body);
    }
    return () => {
      const current = drafts.current.get(id) ?? opened;
      drafts.current.set(id, current);
      shownId.current = id;
      setStage({ clip, body, ...found });
      setDraftState(current);
    };
  }, [load, carry]);

  const update = (next: (draft: Draft) => Draft) => {
    if (!stage) return;
    const id = clipId(stage.clip), current = drafts.current.get(id) ?? draft;
    if (current.saving === null) put(id, next(current));
  };

  // A key set on the last body while this one was loading.
  useEffect(() => {
    if (!stage || draft.now.keys.every((key) => onBody(key, stage.body) !== undefined)) return;
    carry(stage.clip, stage.body, draft.now.keys).then(() => setArrived((n) => n + 1), (err) => onError(err instanceof Error ? err.message : String(err)));
  }, [stage, draft.now.keys, carry]);

  const rows = stage ? draft.now.keys.map((key) => ({ key, shown: onBody(key, stage.body) })) : [];
  const waiting = rows.filter((row) => row.shown === undefined).length;
  // The same array while nothing in it changes: the viewer works its keys out anew for a new one.
  const keys = useMemo(() => rows.flatMap((row) => row.shown ?? []), [stage, draft.now.keys, waiting]);

  /** The next step: `next` makes the new state out of the one now. Steps of the same name are undone as one. */
  const go = (next: (now: Changes) => Changes, step: string | null = null) => update((current) => ({
    ...current, step, now: next(current.now), future: [],
    past: step !== null && step === current.step ? current.past : [...current.past.slice(1 - HISTORY), current.now],
  }));
  /** A joint has one key at a moment: on a loop, the first and the last frame are the same one. */
  const at = (ref: KeyRef) => `${ref.bone} ${stage ? momentOf(ref.frame, stage) : ref.frame}`;
  /** Replaces the keys at `gone` with `added`; every change of the list goes through here. */
  const change = (gone: KeyRef[], added: PoseKey[], step: string | null = null) => {
    const out = new Set([...gone, ...added].map(at));
    go((now) => {
      const rest = now.keys.filter((key) => {
        const shown = onBody(key, stage!.body);
        return !shown || !out.has(at(shown));
      });
      return { ...now, keys: [...rest, ...added].sort((a, b) => a.frame - b.frame) };
    }, step);
  };
  const find = (ref: KeyRef) => keys.find((key) => key.bone === ref.bone && key.frame === ref.frame) ?? keys.find((key) => at(key) === at(ref));
  const chosen = (refs: KeyRef[]) => refs.flatMap((ref) => find(ref) ?? []);
  const turn = (from: "past" | "future", to: "past" | "future") => update((current) => (current[from].length ? {
    ...current, step: null, now: current[from][current[from].length - 1], [from]: current[from].slice(0, -1), [to]: [...current[to], current.now],
  } : current));

  return {
    stage,
    keys,
    doc: draft.doc,
    physics: draft.now.physics,
    /** Keys of joints that the body on the stage does not have. */
    absent: rows.filter((row) => row.shown === null).length,
    /** Keys that were set on another body are still being worked out for this one. */
    waiting: waiting > 0,
    dirty: isDirty(draft),
    /** The keys of the motion on the stage are being saved, and cannot be changed until that is over. */
    saving: draft.saving !== null,
    /** The saved motion has more than its keys in it, which goes out of the picture once something is changed. */
    savedWithMore: worksOnSaving(draft.doc),
    canUndo: draft.past.length > 0,
    canRedo: draft.future.length > 0,
    open,
    layered,
    undo: () => turn("past", "future"),
    redo: () => turn("future", "past"),
    /** Sets keys at a frame. What a pose leaves out stays as the key there has it. */
    set: (frame: number, poses: JointPose[], step: string | null = null) => {
      if (!stage) return;
      change([], poses.map((pose) => {
        const had = find({ bone: pose.bone, frame });
        return {
          ease: "smooth", reach: [REACH, REACH], ...had, frame, bone: pose.bone, body: stage.body,
          rotation: pose.rotation ?? had?.rotation ?? null, translation: pose.translation ?? had?.translation ?? null,
        };
      }), step);
    },
    move: (refs: KeyRef[], frame: number) => change(refs, chosen(refs).map((key) => ({ ...key, frame }))),
    copy: (refs: KeyRef[], frame: number) => change([], chosen(refs).map((key) => ({ ...key, frame }))),
    remove: (refs: KeyRef[]) => change(refs, []),
    /** What follows is undone on its own, even when it changes the same thing. */
    endStep: () => update((current) => (current.step === null ? current : { ...current, step: null })),
    /** How many frames the keys have an effect before (0) or after them (1). */
    reach: (refs: KeyRef[], side: 0 | 1, frames: number) => change([], chosen(refs).map((key) => ({
      ...key, reach: side ? [key.reach?.[0] ?? null, frames] : [frames, key.reach?.[1] ?? null],
    }))),
    /** Back to what is saved; can be undone. */
    discard: () => go(() => draft.saved),
    setPhysics: (physics: Partial<Changes["physics"]>) =>
      go((now) => ({ ...now, physics: { ...now.physics, ...physics } }), physics.on === undefined ? "blend" : null),
    /** The request that saves the keys. A motion that is not in the library is saved as a new one. */
    request: (rootMotionMode: MotionDocument["rootMotionMode"], replaceSource: boolean): [path: string, init: RequestInit] | null => {
      if (!stage) return null;
      const { keys: overrides, physics } = draft.now;
      const changes = { overrides, rootMotionMode, autoPhysics: physics.on, physicsBlend: physics.blend };
      return "assetId" in stage.clip
        ? ["/production/motion/doc/" + encodeURIComponent(stage.clip.assetId) + "/commit", jsonPost({ ...draft.doc, ...changes, replaceSource })]
        : ["/production/motion/keys/commit", jsonPost({ clip: stage.clip, ...changes })];
    },
    /** Notes the job that saves the changes on a clip: empty before it has started, null when it did not. */
    saves: (clip: StageClip, job: string | null) => {
      const id = clipId(clip), current = drafts.current.get(id);
      if (current) put(id, { ...current, saving: job });
    },
    /** A job is over. When it saved keys, their draft is done with, or open again when it failed; gives the clip they were on. */
    settle,
    takeUpGone,
  };
}

/** The pose of a joint at a frame with its keys, and the motion under it. */
export function poseAt(bone: string, frame: number, keys: readonly PoseKey[], motionAt: MotionAt, span: ClipSpan) {
  const motion = motionAt(bone, "rotation", frame) as Quat | null, place = motionAt(bone, "translation", frame) as Vec3 | null;
  if (!motion || !place) return null;
  const pose = { motion, rotation: motion, translation: place };
  for (const track of keyedTracks(keys.filter((key) => key.bone === bone), motionAt)) {
    Object.assign(pose, { [track.path]: keyedPose(track, motionAt(bone, track.path, frame)!, span, frame) });
  }
  return pose;
}
