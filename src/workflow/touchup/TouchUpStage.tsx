import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Brush, Check, Download, Eraser, Eye, EyeOff, FlipHorizontal2, Loader2, Magnet, Maximize2, MousePointerClick, Move3d, Pipette,
  Redo2, Rotate3d, RotateCcw, Scaling, Sparkles, Stamp, Undo2, Upload, X,
} from "lucide-react";
import { Vector3 } from "three";
import { apiJson, nativeStudio } from "../../coreApi";
import { useT } from "../../i18n";
import type { CheckedJoint, JointValues } from "../../modelJoints";
import type { BendFix, BendJoint, EditOp, EditStroke, SoftEdge } from "../types";
import { editsApi, type TouchUpTarget } from "./api";
import { restState, stateOf, type Contacts, type PartState } from "./geometry";
import { commit, fresh, redo, undo, uid, type History } from "./history";
import LayoutPane from "./LayoutPane";
import { layerPlan, live, partStates, same, withBend, withJoint, withLayer, withPart, withShape, withStroke } from "./ops";
import { TouchUpViewer, type JointDraft, type Pen, type ShapePick, type Tool } from "./viewer";
import "./touchup.css";

export interface TouchUpProps {
  target: TouchUpTarget;
  tool?: Tool;
  part?: string | null;
  partLabel?: (name: string) => string;
  onClose: () => void;
  /** After "应用": a library model has a new version, a run has been sent back to rebuild. */
  onApplied: (result: { assetId: string | null; run: boolean }) => void;
}

const PENS: Array<{ pen: Pen; key: string }> = [
  { pen: "pick", key: "V" }, { pen: "brush", key: "B" }, { pen: "eraser", key: "E" }, { pen: "clone", key: "S" }, { pen: "drop", key: "I" },
];

const rgbHex = (c: [number, number, number]) => "#" + c.map((v) => v.toString(16).padStart(2, "0")).join("");
const hexRgb = (h: string): [number, number, number] => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)) as [number, number, number];

declare global {
  interface Window { __touchup?: { viewer: TouchUpViewer; ops: () => EditOp[]; layerSize: () => { w: number; h: number } | null } }
}

export default function TouchUpStage({ target, tool: startTool = "part", part: startPart = null, partLabel = (n) => n, onClose, onApplied }: TouchUpProps) {
  const t = useT();
  const host = useRef<HTMLDivElement>(null);
  const [viewer, setViewer] = useState<TouchUpViewer | null>(null);
  const [loadError, setLoadError] = useState("");
  const [loadTry, setLoadTry] = useState(0);
  const [hasApplied, setHasApplied] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const hist = useRef<History>(fresh());
  const [, bump] = useState(0);
  const [tool, setToolState] = useState<Tool>(startTool);
  const [pen, setPenState] = useState<Pen>("pick");
  const [move, setMoveState] = useState<"translate" | "rotate" | "scale">("translate");
  const [selected, setSelected] = useState<string | null>(null);
  const [contacts, setContacts] = useState<Contacts>({ floating: [], intersecting: [] });
  const [brush, setBrushState] = useState({ color: [201, 160, 78] as [number, number, number], size: 0.04, hardness: 0.6, opacity: 1 });
  const [probe, setProbe] = useState<[number, number] | null>(null);
  const [material, setMaterial] = useState<string | null>(null);
  const [original, setOriginal] = useState(false);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState<"" | "apply" | "agent">("");
  const [ask, setAsk] = useState("");
  const [cloneSet, setCloneSet] = useState(false);
  const [checked, setChecked] = useState<CheckedJoint[]>([]);
  const [draft, setDraft] = useState<JointDraft | null>(null);
  const [trial, setTrial] = useState(0);
  const [pickKind, setPickKind] = useState<ShapePick>("region");
  const [region, setRegion] = useState<{ part: string; center: [number, number, number] } | null>(null);
  const [radius, setRadius] = useState(0.15);
  const [shapeMode, setShapeMode] = useState<"inflate" | "deflate" | "smooth" | "thicken" | "thin">("inflate");
  const [amount, setAmount] = useState(0.5);
  const [edges, setEdges] = useState<SoftEdge[]>([]);
  const [edgeId, setEdgeId] = useState<string | null>(null);
  const [edgeStyle, setEdgeStyle] = useState<"sharp" | "bevel" | "round">("bevel");
  const [joints, setJoints] = useState<BendJoint[] | null>(null);
  const [bendJoint, setBendJoint] = useState<string | null>(null);
  const [fixes, setFixes] = useState<BendFix[]>([]);
  const [fixId, setFixId] = useState<string | null>(null);
  const [bendAmount, setBendAmount] = useState(1);
  const [bendMirror, setBendMirror] = useState(false);
  const images = useRef(new Map<string, CanvasImageSource>());
  const [imageTick, setImageTick] = useState(0);
  const exported = useRef<ImageData | null>(null);
  const editor = nativeStudio()?.textureEditor;
  const [watching, setWatching] = useState(false);
  const stopWatching = useRef<(() => void) | null>(null);
  useEffect(() => {
    exported.current = null;
    setWatching(false);
    return () => { stopWatching.current?.(); stopWatching.current = null; };
  }, [target.assetId, material, tool]);
  const saveTimer = useRef(0);
  const loadedOps = useRef(false);
  const savedOps = useRef<EditOp[]>([]);
  const saving = useRef<Promise<unknown>>(Promise.resolve());
  const closeFailed = useRef(false);

  const ops = hist.current.present;
  const opsRef = useRef(ops);
  opsRef.current = ops;

  const set = useCallback((next: History) => { hist.current = next; bump((n) => n + 1); }, []);
  const push = useCallback((next: EditOp[]) => { if (!same(next, hist.current.present)) set(commit(hist.current, next)); }, [set]);
  /** Replaces the records without a new undo step: the middle of a drag. */
  const live_ = useCallback((next: EditOp[]) => set({ ...hist.current, present: next }), [set]);

  const unsaved = useCallback(() => loadedOps.current && !same(savedOps.current, opsRef.current), []);
  /** Saves go out one after another, so an older list can never land last. */
  const persist = useCallback((next: EditOp[]) => {
    const run = saving.current.catch(() => {}).then(() => editsApi.save(target, next)).then(() => { savedOps.current = next; closeFailed.current = false; });
    saving.current = run;
    return run;
  }, [target]);
  const close = useCallback(async () => {
    window.clearTimeout(saveTimer.current);
    if (unsaved()) {
      try { await persist(opsRef.current); } catch {
        // Say it once and stay open; a second close leaves anyway.
        if (!closeFailed.current) { closeFailed.current = true; setNote(t("没能保存修改，请稍后再试。")); return; }
      }
    }
    onClose();
  }, [onClose, persist, unsaved, t]);

  /* ---------- the model and the records ---------- */

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    let gone = false;
    const v = new TouchUpViewer(el.querySelector(".tu-3d") as HTMLElement, {
      onSelect: (name) => setSelected(name),
      onPartChange: (name, state, phase) => {
        const label = t("调整 {name}", { name: partLabel(name) });
        if (phase === "start") { set(commit(hist.current, hist.current.present)); return; }
        const next = withPart(hist.current.present, name, state, label);
        live_(next);
        if (phase === "end") {
          const h = hist.current;
          if (h.past.length && same(h.past[h.past.length - 1], h.present)) set({ ...h, past: h.past.slice(0, -1) });
        }
      },
      onStroke: (mat, stroke: EditStroke) => {
        const next = withStroke(hist.current.present, mat, stroke);
        v.expectSig(mat, layerPlan(next, images.current).get(mat)?.sig ?? "");
        push(next);
      },
      onPick: (c) => { v.brush.color = c; setBrushState((b) => ({ ...b, color: c })); setPenState("brush"); v.setTool("texture", "brush"); },
      onCloneSource: () => setCloneSet(true),
      onContacts: setContacts,
      onJointChange: (name, d, phase) => {
        setDraft({ ...d });
        if (phase === "end") push(withJoint(hist.current.present, name, { type: d.type, axis: d.axis, origin: d.origin, range: d.range }, t("活动关节 · {name}", { name: partLabel(name) })));
      },
      onProbe: (mat, uv) => { setProbe(uv); if (mat) setMaterial(mat); },
      onBlock: (mat) => { if (mat) setMaterial(mat); },
      onNoTexture: () => setNote(t("这个零件没有贴图，不能画。")),
      onRegion: (part, center) => setRegion({ part, center }),
      onEdgePick: (id) => setEdgeId(id),
    });
    (async () => {
      try {
        // Without the saved records there is nothing to edit: an empty list here would be saved over them.
        const state = await editsApi.load(target);
        const bytes = await editsApi.model(target, state);
        if (gone) return;
        await v.load(bytes);
        if (gone) return;
        hist.current = fresh(state.edits);
        savedOps.current = state.edits;
        loadedOps.current = true;
        setHasApplied(Boolean(state.applied));
        setViewer(v);
        setLoaded(true);
        if (startPart) v.select(startPart);
        setMaterial(v.targets[0]?.material ?? null);
      } catch (e) {
        if (!gone) setLoadError(e instanceof Error ? e.message : t("这个模型打不开。"));
      }
    })();
    return () => { gone = true; v.dispose(); setViewer(null); };
    // The session is bound to one model.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [target.assetId, loadTry]);

  // Joints of the model, to start an edit from what is declared.
  useEffect(() => {
    apiJson<{ joints?: CheckedJoint[] }>(`/assets/${encodeURIComponent(target.assetId)}/joints`)
      .then((r) => setChecked(Array.isArray(r.joints) ? r.joints : []))
      .catch((err) => {
        setChecked([]);
        setNote(err instanceof Error ? err.message : String(err));
      });
  }, [target.assetId]);

  // Layers that come from a file need their picture before they can be drawn.
  useEffect(() => {
    for (const op of ops) {
      if (!op.layerPath || images.current.has(op.id)) continue;
      const path = op.layerPath;
      editsApi.file(editsApi.layerUrl(path))
        .then((b) => createImageBitmap(new Blob([b], { type: "image/png" })))
        .then((img) => { images.current.set(op.id, img); setImageTick((n) => n + 1); })
        .catch((err) => { setNote(err instanceof Error ? err.message : String(err)); });
    }
  }, [ops]);

  useEffect(() => {
    if (!viewer || !loaded) return;
    viewer.setStates(partStates(ops));
    viewer.syncLayers(layerPlan(ops, images.current));
  }, [viewer, loaded, ops, imageTick]);

  // Records go to the daemon a moment after the last change.
  useEffect(() => {
    if (!unsaved()) return;
    window.clearTimeout(saveTimer.current);
    saveTimer.current = window.setTimeout(() => { void persist(opsRef.current).catch(() => setNote(t("没能保存修改，请稍后再试。"))); }, 500);
    return () => window.clearTimeout(saveTimer.current);
  }, [ops, persist, unsaved, t]);

  // The stage can also be taken away without its close button.
  useEffect(() => () => { if (unsaved()) void persist(opsRef.current).catch(() => {}); }, [persist, unsaved]);

  useEffect(() => { if (viewer) { viewer.brush = { ...brush }; } }, [viewer, brush]);

  useEffect(() => { viewer?.setTool(tool, tool === "texture" ? pen : "pick"); }, [viewer, tool, pen]);

  /* ---------- shape and bend ---------- */

  useEffect(() => { viewer?.setShapePick(pickKind); }, [viewer, pickKind]);
  useEffect(() => { viewer?.setRegion(tool === "shape" && pickKind === "region" && region ? region.center : null, radius * (viewer?.diag ?? 1)); }, [viewer, tool, pickKind, region, radius]);
  useEffect(() => { setRegion((r) => (r && r.part === selected ? r : null)); setEdgeId(null); }, [selected]);
  useEffect(() => {
    if (!viewer || tool !== "shape" || pickKind !== "edge" || !selected) { setEdges([]); return; }
    let gone = false;
    editsApi.edges(target, selected)
      .then((r) => { if (!gone) setEdges(r); })
      .catch((err) => { if (!gone) { setEdges([]); setNote(err instanceof Error ? err.message : String(err)); } });
    return () => { gone = true; };
  }, [viewer, tool, pickKind, selected, target]);
  useEffect(() => { viewer?.setEdges(tool === "shape" && pickKind === "edge" ? edges : [], edgeId); }, [viewer, tool, pickKind, edges, edgeId]);
  useEffect(() => { const e = edges.find((q) => q.id === edgeId); if (e) setEdgeStyle(e.recommended); }, [edgeId, edges]);
  useEffect(() => {
    let gone = false;
    editsApi.bend(target)
      .then((r) => { if (!gone) setJoints(r); })
      .catch((err) => { if (!gone) { setJoints([]); setNote(err instanceof Error ? err.message : String(err)); } });
    return () => { gone = true; };
  }, [target]);
  useEffect(() => {
    setFixes([]); setFixId(null);
    if (tool !== "bend" || !bendJoint) return;
    let gone = false;
    editsApi.bendFixes(target, bendJoint).then((r) => {
      if (gone) return;
      setFixes(r);
      setFixId((r.find((f) => f.recommended) ?? r[0])?.id ?? null);
    }).catch(() => { if (!gone) setNote(t("这个关节暂时给不出办法。")); });
    return () => { gone = true; };
  }, [tool, bendJoint, target, t]);

  const recordShape = () => {
    if (pickKind === "edge") {
      if (!selected || !edgeId) return;
      push(withShape(opsRef.current, selected, { part: selected }, { mode: "edge", edge: edgeId, style: edgeStyle }, t("棱角 · {name}", { name: partLabel(selected) })));
    } else if (region && viewer) {
      push(withShape(opsRef.current, region.part, { part: region.part, region: { center: region.center, radius: Number((radius * viewer.diag).toFixed(5)) } }, { mode: shapeMode, amount }, t("形状 · {name}", { name: partLabel(region.part) })));
    }
  };
  const recordBend = () => {
    if (!bendJoint || !fixId) return;
    push(withBend(opsRef.current, bendJoint, { fix: fixId, amount: bendAmount, mirror: bendMirror }, t("弯曲 · {name}", { name: bendJoint })));
  };
  useEffect(() => { viewer?.setMode(move); }, [viewer, move]);
  useEffect(() => { viewer?.setShowOriginal(original); }, [viewer, original]);

  /* ---------- joints ---------- */

  const jointOp = ops.find((o) => o.tool === "joint" && o.target.part === selected && live(o));
  useEffect(() => {
    if (!viewer || tool !== "joint" || !selected) { setDraft(null); viewer?.setJointDraft(null, null); return; }
    const sanitized = (n: string) => n.replace(/\s/g, "_");
    const known = checked.find((j) => j.name === selected || sanitized(j.name) === sanitized(selected));
    const p = viewer.parts.find((q) => q.name === selected);
    const centre = p ? p.node.getWorldPosition(new Vector3()) : null;
    const d: JointDraft = jointOp
      ? { type: String(jointOp.params.type ?? "hinge"), axis: jointOp.params.axis ?? [0, 1, 0], origin: jointOp.params.origin ?? [0, 0, 0], range: jointOp.params.range ?? [0, 90] }
      : known
        ? { type: known.type, axis: known.axis ?? [0, 1, 0], origin: known.origin ?? [0, 0, 0], range: known.declaredRange ?? known.range ?? [0, 90] }
        : { type: "hinge", axis: [0, 1, 0], origin: centre ? (centre.toArray() as [number, number, number]) : [0, 0, 0], range: [0, 90] };
    setDraft(d);
    viewer.setJointDraft(selected, d);
    // The draft follows the record, not every drag step.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [viewer, tool, selected, checked, jointOp?.id, jointOp && JSON.stringify(jointOp.params)]);

  useEffect(() => {
    if (!viewer) return;
    if (tool !== "joint" || !selected || !draft || trial === 0) { viewer.setJointPreview([], {}); return; }
    const merged: CheckedJoint[] = checked.filter((j) => j.name !== selected);
    merged.push({ name: selected, type: draft.type as CheckedJoint["type"], axis: draft.axis, origin: draft.origin, declaredRange: draft.range, range: draft.range });
    const values: JointValues = { [selected]: trial };
    viewer.setJointPreview(merged, values);
  }, [viewer, tool, selected, draft, trial, checked]);

  const changeDraft = (patch: Partial<JointDraft>) => {
    if (!selected || !draft) return;
    const d = { ...draft, ...patch };
    setDraft(d);
    viewer?.setJointDraft(selected, d);
    push(withJoint(opsRef.current, selected, { type: d.type, axis: d.axis, origin: d.origin, range: d.range }, t("活动关节 · {name}", { name: partLabel(selected) })));
  };

  /* ---------- actions ---------- */

  const label = (n: string) => partLabel(n);
  const partState = (n: string): PartState => stateOf(ops.find((o) => o.tool === "part" && o.target.part === n && live(o))?.params);

  const setPart = (n: string, s: PartState) => push(withPart(opsRef.current, n, s, t("调整 {name}", { name: label(n) })));

  const snap = () => {
    if (!viewer || !selected) return;
    const s = viewer.snapPart(selected);
    if (!s) { setNote(t("已经贴着别的零件了，或者周围没有可贴的表面。")); return; }
    setNote("");
    setPart(selected, s);
  };
  const upright = () => { const s = viewer && selected ? viewer.uprightPart(selected) : null; if (s && selected) setPart(selected, s); };
  const reset = () => { if (selected) setPart(selected, restState()); };
  const mirror = () => { if (selected) setPart(selected, { ...partState(selected), mirrorCopy: !partState(selected).mirrorCopy }); };

  const toggle = (id: string) => push(opsRef.current.map((o) => (o.id === id ? { ...o, enabled: !o.enabled } : o)));
  const remove = (id: string) => push(opsRef.current.filter((o) => o.id !== id));
  const open = (op: EditOp) => {
    setToolState(op.tool === "part" ? "part" : op.tool === "texture" ? "texture" : op.tool === "shape" ? "shape" : op.tool === "bend" ? "bend" : "joint");
    if (op.tool === "bend" && op.target.joint) setBendJoint(op.target.joint);
    if (op.tool === "shape") setPickKind(op.params.mode === "edge" ? "edge" : "region");
    if (op.target.part) viewer?.select(op.target.part);
    if (op.target.material) setMaterial(op.target.material);
  };

  const doUndo = () => set(undo(hist.current));
  const doRedo = () => set(redo(hist.current));

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (el.closest?.("input:not([type=range]):not([type=color]),textarea,select")) return;
      const k = e.key.toLowerCase();
      if ((e.ctrlKey || e.metaKey) && k === "z") { e.preventDefault(); if (e.shiftKey) doRedo(); else doUndo(); return; }
      if ((e.ctrlKey || e.metaKey) && k === "y") { e.preventDefault(); doRedo(); return; }
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (k === "escape") { void close(); return; }
      if (viewer?.stroking) return;
      if (tool === "part") {
        const m = { w: "translate", e: "rotate", r: "scale" }[k] as typeof move | undefined;
        if (m) setMoveState(m);
      } else if (tool === "texture") {
        const p = { v: "pick", b: "brush", e: "eraser", s: "clone", i: "drop" }[k] as Pen | undefined;
        if (p) setPenState(p);
        if (k === "[" || k === "]") setBrushState((b) => ({ ...b, size: Math.min(0.3, Math.max(0.005, b.size * (k === "]" ? 1.2 : 1 / 1.2))) }));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const exportPng = () => {
    const tg = viewer?.targetOf(material ?? "");
    if (!tg) return;
    const c = document.createElement("canvas");
    c.width = tg.width; c.height = tg.height;
    c.getContext("2d")!.drawImage(tg.display, 0, 0);
    exported.current = c.getContext("2d")!.getImageData(0, 0, tg.width, tg.height);
    c.toBlob((b) => {
      if (!b) return;
      const a = document.createElement("a");
      a.href = URL.createObjectURL(b);
      a.download = `${material ?? "texture"}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
      setNote(t("已导出，在别的软件里改完后点「导入改好的」。"));
    }, "image/png");
  };

  const importPng = async (file: Blob, baseline?: ImageData, active = () => true) => {
    const tg = viewer?.targetOf(material ?? "");
    if (!tg || !material) return;
    let bmp: ImageBitmap;
    try { bmp = await createImageBitmap(file); } catch { setNote(t("这个文件打不开，请用 PNG、JPG 或 WebP。")); return; }
    const c = document.createElement("canvas");
    c.width = tg.width; c.height = tg.height;
    const g = c.getContext("2d")!;
    g.drawImage(bmp, 0, 0, tg.width, tg.height);
    bmp.close();
    if (!active()) return;
    const edited = g.getImageData(0, 0, tg.width, tg.height);
    let was = baseline ?? exported.current;
    if (!was) {
      const w = document.createElement("canvas");
      w.width = tg.width; w.height = tg.height;
      w.getContext("2d")!.drawImage(tg.display, 0, 0);
      was = w.getContext("2d")!.getImageData(0, 0, tg.width, tg.height);
    }
    const { canvas, changed } = tg.diffLayer(edited, was, 3);
    if (!changed) { setNote(t("和导出时一样，没有改动。")); return edited; }
    try {
      const { layerPath } = await editsApi.layer(canvas.toDataURL("image/png"));
      if (!active()) return;
      const next = withLayer(opsRef.current, material, layerPath);
      images.current.set(next[next.length - 1].id, canvas);
      push(next);
      if (!baseline) exported.current = null;
      setNote(t("已带回改过的地方。"));
      return edited;
    } catch { setNote(t("没能带回改动，请稍后再试。")); }
  };

  const toggleEditor = async () => {
    if (stopWatching.current) {
      stopWatching.current();
      stopWatching.current = null;
      setWatching(false);
      return;
    }
    const surface = viewer?.targetOf(material ?? "");
    if (!editor || !surface || !material) return;
    const canvas = document.createElement("canvas");
    canvas.width = surface.width; canvas.height = surface.height;
    const ctx = canvas.getContext("2d")!;
    ctx.drawImage(surface.display, 0, 0);
    let baseline = ctx.getImageData(0, 0, canvas.width, canvas.height);
    let alive = true, timer = 0;
    let session: string | null = null;
    stopWatching.current = () => {
      alive = false;
      window.clearTimeout(timer);
      if (session) void editor.stop(session).catch(() => {});
    };
    setWatching(true);
    try {
      const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
      if (!alive) return;
      if (!blob) throw Error();
      session = await editor.start(new Uint8Array(await blob.arrayBuffer()));
      if (!alive) { if (session) await editor.stop(session); return; }
      if (!session) { stopWatching.current = null; setWatching(false); return; }
      const id = session;
      const poll = async () => {
        try {
          const result = await editor.read(id);
          if (!alive || !result) return;
          const next = await importPng(new Blob([new Uint8Array(result.bytes)], { type: "image/png" }), baseline, () => alive);
          if (next && alive) { baseline = next; await editor.accept(id, result.stamp); }
        } catch { if (alive) setNote(t("没能带回改动，请稍后再试。")); }
        finally { if (alive) timer = window.setTimeout(poll, 1200); }
      };
      void poll();
    } catch {
      if (alive) { stopWatching.current = null; setWatching(false); setNote(t("没能带回改动，请稍后再试。")); }
    }
  };

  const apply = async () => {
    stopWatching.current?.();
    stopWatching.current = null;
    setWatching(false);
    setBusy("apply");
    try {
      window.clearTimeout(saveTimer.current);
      await persist(opsRef.current);
      const res = await editsApi.apply(target);
      onApplied({ assetId: res.assetId ?? null, run: target.kind === "run" });
    } catch (e) {
      setNote(e instanceof Error && e.message ? e.message : t("没能应用，请稍后再试。"));
    } finally { setBusy(""); }
  };

  const askAi = async () => {
    if (!ask.trim() || !viewer) return;
    setBusy("agent");
    try {
      const res = await editsApi.agent(target, ask.trim(), selected ? [selected] : [], viewer.picture());
      const add = res.ops.map((o) => ({ ...o, id: uid(), by: "agent" as const, enabled: true }));
      push([...opsRef.current, ...add]);
      setAsk("");
      setNote(add.length ? t("AI 给了 {n} 处修改，可以逐条关掉或删除。", { n: add.length }) : t("AI 没有找到要改的地方。"));
    } catch { setNote(t("AI 暂时没能给出修改。")); } finally { setBusy(""); }
  };

  useEffect(() => {
    if (!viewer || typeof navigator === "undefined" || !navigator.webdriver) return;
    window.__touchup = { viewer, ops: () => opsRef.current, layerSize: () => { const g = viewer.targetOf(material ?? ""); return g ? { w: g.width, h: g.height } : null; } };
    return () => { delete window.__touchup; };
  }, [viewer, material]);

  /* ---------- view ---------- */

  const tg = viewer && material ? viewer.targetOf(material) : null;
  const h = hist.current;
  const changedCount = useMemo(() => ops.filter((o) => o.enabled).length, [ops]);
  const hint = tool === "part"
    ? (selected ? { translate: t("拖箭头移动"), rotate: t("拖圆环旋转，按住 Shift 每次 15°"), scale: t("拖方块改大小") }[move] : t("先点一个零件"))
    : tool === "joint" ? (selected ? t("拖轴线移动位置，拖两端的点改开合范围") : t("先点一个会动的零件")) : "";

  const rangeLabel = draft?.type === "slide" ? t("厘米") : t("度");

  return (
    <div className="tu-host" ref={host} role="region" aria-label={t("手工微调")}>
      <div className="tu-top">
        <div className="seg" role="tablist" aria-label={t("微调工具")}>
          {([["part", t("零件")], ["texture", t("贴图")], ["joint", t("活动关节")], ["shape", t("形状")], ...(joints && joints.length > 0 ? [["bend", t("弯曲")] as const] : [])] as ReadonlyArray<readonly [Tool, string]>).map(([k, name]) => (
            <button key={k} type="button" role="tab" aria-selected={tool === k} className={tool === k ? "is-active" : ""} onClick={() => setToolState(k)}>{name}</button>
          ))}
        </div>
        <ul className="tu-recs" aria-label={t("修改记录")}>
          {ops.length === 0 && <li className="tu-empty">{t("还没有修改。点一个零件，或在模型上画几笔。")}</li>}
          {ops.map((op) => (
            <li key={op.id} className={`tu-rec${op.enabled ? "" : " is-off"}${op.status === "reconfirm" ? " is-warn" : ""}`}>
              <button type="button" className="tu-rec-main" onClick={() => open(op)} title={op.status === "reconfirm" ? t("需要重新确认") : op.label}>
                {op.by === "agent" && <Sparkles className="i" aria-hidden="true" />}
                <span>{op.label}</span>{op.status === "reconfirm" && <em>{t("需要重新确认")}</em>}
              </button>
              <button type="button" aria-label={op.enabled ? t("暂时关掉") : t("重新打开")} title={op.enabled ? t("暂时关掉") : t("重新打开")} aria-pressed={op.enabled} onClick={() => toggle(op.id)}>
                {op.enabled ? <Eye className="i" /> : <EyeOff className="i" />}
              </button>
              <button type="button" aria-label={t("删除这条修改")} title={t("删除这条修改")} onClick={() => remove(op.id)}><X className="i" /></button>
            </li>
          ))}
        </ul>
        <button type="button" className="ibtn" aria-label={t("撤销")} title={t("撤销")} disabled={!h.past.length} onClick={doUndo}><Undo2 className="i" /></button>
        <button type="button" className="ibtn" aria-label={t("重做")} title={t("重做")} disabled={!h.future.length} onClick={doRedo}><Redo2 className="i" /></button>
        <button type="button" className={`btn btn-quiet has-icon${original ? " is-on" : ""}`} aria-pressed={original} onClick={() => setOriginal((v) => !v)}><Eye className="i" />{t("看原来")}</button>
        <button type="button" className="btn btn-primary has-icon" disabled={busy !== "" || !loaded || (changedCount === 0 && !hasApplied)} onClick={apply}>
          {busy === "apply" ? <Loader2 className="i is-spinning" /> : <Check className="i" />}{t("应用")}
        </button>
        <button type="button" className="ibtn" aria-label={t("关闭微调")} title={t("关闭微调")} onClick={() => void close()}><X className="i" /></button>
      </div>

      <div className={`tu-body${tool === "texture" && tg ? " is-uv" : ""}`}>
        <div className="tu-3d" data-testid="tu-3d">
          {!loaded && !loadError && <div className="tu-state"><Loader2 className="i is-spinning" />{t("正在打开模型…")}</div>}
          {loadError && <div className="tu-state is-bad">{loadError}<button type="button" className="btn btn-secondary" onClick={() => { setLoadError(""); setLoadTry((n) => n + 1); }}>{t("重试")}</button></div>}
          {original && <div className="tu-badge">{t("正在看原来的样子")}</div>}
        </div>
        {tool === "texture" && tg && viewer && <LayoutPane viewer={viewer} target={tg} probe={probe} painting={pen !== "pick"} onMessage={setNote} />}
      </div>

      <div className="tu-opts">
        {tool === "part" && (
          <>
            <div className="seg" aria-label={t("怎么调")}>
              {([["translate", t("移动"), "W", Move3d], ["rotate", t("旋转"), "E", Rotate3d], ["scale", t("大小"), "R", Scaling]] as const).map(([k, name, key, Icon]) => (
                <button key={k} type="button" className={move === k ? "is-active" : ""} aria-pressed={move === k} title={`${name} (${key})`} onClick={() => setMoveState(k)}><Icon className="i" />{name}</button>
              ))}
            </div>
            <button type="button" className="btn btn-secondary has-icon" disabled={!selected} onClick={snap}><Magnet className="i" />{t("贴到最近的表面")}</button>
            <button type="button" className="btn btn-secondary has-icon" disabled={!selected} onClick={upright}><Maximize2 className="i" />{t("转正")}</button>
            <button type="button" className="btn btn-secondary has-icon" disabled={!selected} onClick={reset}><RotateCcw className="i" />{t("放回原处")}</button>
            <button type="button" className={`btn btn-secondary has-icon${selected && partState(selected).mirrorCopy ? " is-on" : ""}`} disabled={!selected} aria-pressed={Boolean(selected && partState(selected).mirrorCopy)} onClick={mirror}><FlipHorizontal2 className="i" />{t("镜像到另一侧")}</button>
            <span className="tu-say">{selected ? `${label(selected)} · ` : ""}{hint}</span>
            <span className="tu-count" role="status" aria-live="polite" data-testid="tu-contacts">
              <button type="button" className="tu-chip" disabled={!contacts.floating.length} title={contacts.floating.map(label).join("、")} onClick={() => viewer?.select(contacts.floating[0])}>{t("悬空 {n} 个", { n: contacts.floating.length })}</button>
              <button type="button" className="tu-chip is-bad" disabled={!contacts.intersecting.length} title={contacts.intersecting.map(label).join("、")} onClick={() => viewer?.select(contacts.intersecting[0])}>{t("穿插 {n} 个", { n: contacts.intersecting.length })}</button>
            </span>
          </>
        )}
        {tool === "texture" && (
          <>
            <div className="seg" aria-label={t("画笔")}>
              {PENS.map(({ pen: k, key }) => {
                const name = k === "pick" ? t("选块") : k === "brush" ? t("画笔") : k === "eraser" ? t("橡皮") : k === "clone" ? t("仿制") : t("吸管");
                const Icon = k === "pick" ? MousePointerClick : k === "brush" ? Brush : k === "eraser" ? Eraser : k === "clone" ? Stamp : Pipette;
                return <button key={k} type="button" className={pen === k ? "is-active" : ""} aria-pressed={pen === k} title={`${name} (${key})`} onClick={() => setPenState(k)}><Icon className="i" />{name}</button>;
              })}
            </div>
            {viewer && viewer.targets.length > 1 && (
              <label className="input select"><span className="sel-val">{material}</span><select aria-label={t("画哪一张贴图")} value={material ?? ""} onChange={(e) => setMaterial(e.target.value)}>{viewer.targets.map((x) => <option key={x.material} value={x.material}>{x.material}</option>)}</select></label>
            )}
            {(pen === "brush") && <input type="color" className="tu-color" aria-label={t("选颜色")} value={rgbHex(brush.color)} onChange={(e) => setBrushState((b) => ({ ...b, color: hexRgb(e.target.value) }))} />}
            {pen !== "pick" && pen !== "drop" && (
              <>
                <Range label={t("粗细")} lo={t("细")} hi={t("粗")} min={0.005} max={0.3} step={0.005} value={brush.size} onChange={(v) => setBrushState((b) => ({ ...b, size: v }))} />
                <Range label={t("边缘")} lo={t("柔和")} hi={t("清晰")} min={0} max={1} step={0.05} value={brush.hardness} onChange={(v) => setBrushState((b) => ({ ...b, hardness: v }))} />
                <Range label={t("浓淡")} lo={t("淡")} hi={t("浓")} min={0.05} max={1} step={0.05} value={brush.opacity} onChange={(v) => setBrushState((b) => ({ ...b, opacity: v }))} />
              </>
            )}
            <button type="button" className="btn btn-secondary has-icon" disabled={!tg} onClick={exportPng}><Download className="i" />{t("导出 PNG")}</button>
            {editor && <button type="button" className="btn btn-secondary" disabled={!tg} aria-pressed={watching} onClick={() => void toggleEditor()}>
              {watching ? t("停止同步") : t("外部编辑 PNG")}
            </button>}
            <label className="btn btn-secondary has-icon tu-file"><Upload className="i" />{t("导入改好的 PNG")}
              <input type="file" accept="image/png,image/jpeg,image/webp" aria-label={t("导入改好的 PNG")} disabled={!tg} onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) void importPng(f); }} />
            </label>
            <span className="tu-say">
              {pen === "pick" ? t("点模型上的一块，右边的平铺图会标出它。")
                : pen === "drop" ? t("点一下贴图，用那里的颜色来画。")
                  : pen === "eraser" ? t("只擦掉手绘和导入的部分，露出原来的贴图。")
                    : pen === "clone" ? (cloneSet ? t("已取样，涂在要盖住的地方。按住 Alt 点别处可以重新取样。") : t("先点一块干净的地方取样，再涂到接缝或脏的地方。"))
                      : t("在模型或平铺图上画。右键拖动转视角，按住 Alt 点一下取色。")}
            </span>
          </>
        )}
        {tool === "joint" && (
          <>
            <div className="seg" aria-label={t("怎么动")}>
              {draft && ([["hinge", t("转动")], ["spin", t("旋转")], ["slide", t("滑动")], ["fixed", t("固定")]] as const).map(([k, name]) => (
                <button key={k} type="button" className={draft.type === k ? "is-active" : ""} aria-pressed={draft.type === k} onClick={() => changeDraft({ type: k })}>{name}</button>
              ))}
            </div>
            {draft && (draft.type === "hinge" || draft.type === "slide") && (
              <>
                <label className="tu-num"><span>{t("最小")}</span><input type="number" value={draft.range[0]} aria-label={t("最小")} onChange={(e) => changeDraft({ range: [Number(e.target.value), draft.range[1]] })} /><span>{rangeLabel}</span></label>
                <label className="tu-num"><span>{t("最大")}</span><input type="number" value={draft.range[1]} aria-label={t("最大")} onChange={(e) => changeDraft({ range: [draft.range[0], Number(e.target.value)] })} /><span>{rangeLabel}</span></label>
                <Range label={t("试转")} lo={String(draft.range[0])} hi={String(draft.range[1])} min={draft.range[0]} max={draft.range[1]} step={1} value={trial} onChange={setTrial} />
                <span className={"tu-chip" + (contacts.intersecting.length ? " is-bad" : "")} role="status" title={contacts.intersecting.map(label).join("、")}>
                  {t("穿插 {n} 个", { n: contacts.intersecting.length })}
                </span>
              </>
            )}
            <span className="tu-say">
              {hint}
              {selected && !jointOp && checked.some((j) => j.name === selected) ? ` ${t("改过之后，点「应用」会重新检查会不会撞到别的零件。")}` : ""}
            </span>
          </>
        )}
        {tool === "shape" && (
          <>
            <div className="seg" aria-label={t("改哪里")}>
              <button type="button" className={pickKind === "region" ? "is-active" : ""} aria-pressed={pickKind === "region"} onClick={() => setPickKind("region")}>{t("一块区域")}</button>
              <button type="button" className={pickKind === "edge" ? "is-active" : ""} aria-pressed={pickKind === "edge"} onClick={() => setPickKind("edge")}>{t("棱角")}</button>
            </div>
            {pickKind === "region" ? (
              <>
                <Range label={t("范围")} lo={t("小")} hi={t("大")} min={0.02} max={0.6} step={0.01} value={radius} onChange={setRadius} />
                <div className="seg" aria-label={t("怎么改")}>
                  {([["inflate", t("鼓出")], ["deflate", t("瘪进")], ["smooth", t("抹平")], ["thicken", t("加粗")], ["thin", t("减细")]] as const).map(([k, name]) => (
                    <button key={k} type="button" className={shapeMode === k ? "is-active" : ""} aria-pressed={shapeMode === k} onClick={() => setShapeMode(k)}>{name}</button>
                  ))}
                </div>
                <Range label={t("力度")} lo={t("轻")} hi={t("重")} min={0.05} max={1} step={0.05} value={amount} onChange={setAmount} />
                <button type="button" className="btn btn-secondary has-icon" disabled={!region} onClick={recordShape}><Check className="i" />{t("记下这处修改")}</button>
              </>
            ) : (
              <>
                <div className="seg" aria-label={t("棱角样式")}>
                  {([["sharp", t("锋利")], ["bevel", t("小倒角")], ["round", t("圆滑")]] as const).map(([k, name]) => {
                    const rec = edges.find((q) => q.id === edgeId)?.recommended === k;
                    return <button key={k} type="button" disabled={!edgeId} className={edgeStyle === k ? "is-active" : ""} aria-pressed={edgeStyle === k} onClick={() => setEdgeStyle(k)}>{name}{rec ? ` · ${t("推荐")}` : ""}</button>;
                  })}
                </div>
                <button type="button" className="btn btn-secondary has-icon" disabled={!edgeId} onClick={recordShape}><Check className="i" />{t("记下这处修改")}</button>
              </>
            )}
            <span className="tu-say">
              {pickKind === "region"
                ? (region ? t("改完点「记下」，点「应用」之后才能看到新形状。") : t("先在模型上点一下，选出要改的地方。"))
                : (!selected ? t("先点一个零件。") : edges.length === 0 ? t("这个零件上没有发软的棱角。") : edgeId ? t("点「应用」之后才能看到新形状。") : t("点一条亮线，选出要改的棱角。"))}
            </span>
          </>
        )}
        {tool === "bend" && (
          <>
            <ul className="tu-joints" aria-label={t("关节")}>
              {(joints ?? []).map((j) => (
                <li key={j.joint}>
                  <button type="button" className={`tu-chip${j.flagged ? " is-bad" : ""}${bendJoint === j.joint ? " is-on" : ""}`} aria-pressed={bendJoint === j.joint} title={j.flagged ? t("弯到 {n}° 时会拉得很难看", { n: Math.round(j.worstAngle) }) : t("弯起来没问题")} onClick={() => setBendJoint(j.joint)}>
                    {j.joint}{j.flagged ? ` · ${t("需要修")}` : ""}
                  </button>
                </li>
              ))}
            </ul>
            {fixes.length > 0 && (
              <ul className="tu-fixes" aria-label={t("修复办法")}>
                {fixes.map((f) => (
                  <li key={f.id}>
                    <button type="button" className={`tu-fix${fixId === f.id ? " is-on" : ""}`} aria-pressed={fixId === f.id} onClick={() => setFixId(f.id)}>
                      <img src={f.previewDataUrl} alt={f.label} />
                      <span>{f.label}{f.recommended ? ` · ${t("推荐")}` : ""}</span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
            {fixId && (
              <>
                <Range label={t("修的程度")} lo={t("轻")} hi={t("满")} min={0} max={1} step={0.05} value={bendAmount} onChange={setBendAmount} />
                <button type="button" className={`btn btn-secondary has-icon${bendMirror ? " is-on" : ""}`} aria-pressed={bendMirror} onClick={() => setBendMirror((v) => !v)}><FlipHorizontal2 className="i" />{t("另一侧也改")}</button>
                <button type="button" className="btn btn-secondary has-icon" onClick={recordBend}><Check className="i" />{t("记下这处修改")}</button>
              </>
            )}
            <span className="tu-say">{bendJoint ? t("点「应用」之后才能看到修好的样子。") : t("选一个关节，红色的是弯起来会拉坏的。")}</span>
          </>
        )}
        {note && <span className="tu-note" role="status">{note}</span>}
      </div>

      <form className="tu-ask" onSubmit={(e) => { e.preventDefault(); void askAi(); }}>
        <Sparkles className="i" aria-hidden="true" />
        <input type="text" className="input" value={ask} disabled={busy !== ""} aria-label={t("说一句话让 AI 改")}
          placeholder={selected ? t("说一句话让 AI 改「{name}」", { name: label(selected) }) : t("说一句话让 AI 改，没选中就由 AI 自己找")}
          onChange={(e) => setAsk(e.target.value)} />
        <button type="submit" className="btn btn-secondary" disabled={busy !== "" || !ask.trim() || !viewer}>
          {busy === "agent" ? <Loader2 className="i is-spinning" /> : null}{t("交给 AI")}
        </button>
      </form>
    </div>
  );
}

function Range({ label, lo, hi, min, max, step, value, onChange }: { label: string; lo: string; hi: string; min: number; max: number; step: number; value: number; onChange: (v: number) => void }) {
  return (
    <label className="tu-range">
      <span className="k">{label}</span>
      <span className="tu-ends">{lo}</span>
      <input type="range" min={min} max={max} step={step} value={value} aria-label={label} onChange={(e) => onChange(Number(e.target.value))} />
      <span className="tu-ends">{hi}</span>
    </label>
  );
}
