import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent as ReactMouseEvent, type MutableRefObject, type PointerEvent as ReactPointerEvent, type SyntheticEvent } from "react";
import {
  ArrowDownToLine, ArrowUpToLine, ClipboardPaste, Component, Copy, Crosshair, Download, Edit3, Eye, FolderKanban, FolderOpen, Frame, Group, Languages, Layers, LayoutTemplate, ListChecks, Maximize2,
  Moon, Palette, PenLine, Plus, Shapes, Sun, Trash2, Ungroup,
} from "lucide-react";
import { openContextMenu, type ContextMenuEntry } from "./ContextMenu";
import { projectDraftKey, reportOpenItemProject } from "./projects";
import { buildMoveToProjectEntry } from "./projectMenu";
import { apiBytes, apiJson, errorCode, errorPayload, post } from "./coreApi";
import { formatPercent, useT } from "./i18n";
import { useUiDraft, type About, type Refusal } from "./useUiDraft";
import Rail, { type RailEntry } from "./shell/Rail";
import { Select, useSections } from "./shell/Plate";
import { runNotice, WorkshopComposer } from "./WorkshopComposer";
import { useMark } from "./workflow/Marks";
import { readChoice } from "./workflow/tabChoice";
import WorkflowLayer from "./workflow/WorkflowLayer";
import type { WorkflowRunDetail } from "./workflow/types";
import { StatusSlot } from "./shell/StatusLine";
import { useWorkshopLayout } from "./shell/useWorkshopLayout";
import ArtboardContent from "./uivector/ArtboardContent";
import CanvasOverlay from "./uivector/CanvasOverlay";
import type { Parts } from "./uivector/UiContent";
import { keyRenamed, translated } from "./uivector/edits";
import { foundFrom, isControl, usable } from "./uivector/focus";
import { loadFonts } from "./uivector/fonts";
import { kindLabel, kindOf, placeLabel } from "./uivector/labels";
import {
  countNodes, ENGINES, fieldsOf, useUiFormat, type UiArtboard, type UiDocument, type UiEngine, type UiExample, type UiExport, type UiExportFormat, type UiFile, type UiFinding, type UiOperation,
  type UiProblem, type UiProjectCard, type UiReply, type UiState,
} from "./uivector/model";
import { backdropCss } from "./uivector/NodeView";
import { emptyArtboard, holds, type PartKind } from "./uivector/parts";
import { fileRoute, usePictures } from "./uivector/pictures";
import { meant, pathTo, type Place, type Subject, type Wording } from "./uivector/places";
import { findNode, walk } from "./uivector/tree";
import { hasCopy, useActions } from "./uivector/useActions";
import { nudged, rectOf, reveal, useCanvasEdit } from "./uivector/useCanvasEdit";
import { useCanvasView } from "./uivector/useCanvasView";
import { useSelection, type Selection } from "./uivector/useSelection";
import UiStage, { type ArtboardView } from "./uivector/UiStage";
import UiInspector from "./uivector/UiInspector";
import { ArtboardsDrawer, ExamplesDrawer, NodeIcon, ProjectsDrawer, type NewProject } from "./uivector/UiDrawers";
import { ComponentsDrawer } from "./uivector/UiComponents";
import { FindingsDrawer, type Checked } from "./uivector/UiFindings";
import { LayersDrawer } from "./uivector/UiLayers";
import { StylesDrawer, type Attempt } from "./uivector/UiStyles";
import { TextsDrawer } from "./uivector/UiTexts";
import type { FieldContext } from "./uivector/UiFields";
import DeliverDialog from "./uivector/DeliverDialog";
import { ExportDialog, RenameDialog, type RenameState } from "./uivector/UiDialogs";
import "./uivector/uivector.css";

export interface UiVectorControlHandle {
  reload: () => Promise<void>;
}

const DRAWERS = ["projects", "artboards", "layers", "components", "styles", "texts", "findings", "examples"] as const;
type DrawerId = (typeof DRAWERS)[number];
const DRAWER_KEY = "asset-studio.uiv.drawer";
const ENGINE_KEY = "asset-studio.uiv.engine";
const NEW_PROJECT: NewProject = { name: "", gameTag: "", width: 1920, height: 1080 };
/** What can be added from the context menus; the drawer has all parts. */
const MENU_PARTS: PartKind[] = ["box", "text", "button"];
/** Stands for the artboard itself where something is named by its id on the canvas. */
const BOARD = "";
const TABLES = ["colors", "numbers", "textStyles", "fonts", "texts"];
/** A pause after the last change before everything is checked again. */
const CHECK_AFTER = 1200;

/** Whether keys belong to the text that is typed there. */
function isTyping(target: HTMLElement): boolean {
  if (target.isContentEditable || ["TEXTAREA", "SELECT"].includes(target.tagName)) return true;
  return target instanceof HTMLInputElement && !["checkbox", "radio", "color", "range", "file", "button"].includes(target.type);
}

/* ============================================================================
   UI vector workshop · Darkroom (docs/design/darkroom/SPEC.md §3): a design tool in miniature. Rail and drawer for
   kits, artboards, layers, components, examples and styles; the canvas is the stage with the document header and a
   quiet tool strip; the docked inspector edits the selection. Primary action: 交付 (to the chosen engine).
   ============================================================================ */
export default function UiVectorStudio({ onNotice, onError, controlRef }: {
  onNotice?: (msg: string) => void;
  onError?: (msg: string) => void;
  controlRef?: MutableRefObject<UiVectorControlHandle | null>;
}) {
  const t = useT();
  const [drawer, setDrawerState] = useState<DrawerId | null>(() => {
    try {
      const saved = localStorage.getItem(DRAWER_KEY);
      return saved === "none" ? null : DRAWERS.find((id) => id === saved) ?? "layers";
    } catch {
      return "layers";
    }
  });
  const setDrawer = useCallback((next: DrawerId | null) => {
    setDrawerState(next);
    try { localStorage.setItem(DRAWER_KEY, next ?? "none"); } catch { /* private mode */ }
  }, []);
  const layout = useWorkshopLayout({ drawerOpen: !!drawer, closeDrawer: () => setDrawer(null) });
  const [engine, setEngineState] = useState<UiEngine>(() => {
    try {
      const saved = localStorage.getItem(projectDraftKey(ENGINE_KEY));
      return saved && saved in ENGINES ? (saved as UiEngine) : "unity";
    } catch {
      return "unity";
    }
  });
  const setEngine = (next: UiEngine) => {
    setEngineState(next);
    try { localStorage.setItem(projectDraftKey(ENGINE_KEY), next); } catch { /* private mode */ }
  };

  const { format, error: formatError } = useUiFormat();
  const [doc, setDoc] = useState<UiDocument | null>(null);
  const [projects, setProjects] = useState<UiProjectCard[]>([]);
  const [examples, setExamples] = useState<UiExample[]>([]);
  const [loading, setLoading] = useState(true);
  /** It is known which document is open, or that none is. Until then a request could not say where its screens go. */
  const [read, setRead] = useState(false);
  const [running, setRunning] = useState(0);
  /** Something is being saved, and nothing else can be done on top of what is seen until it is. Writing goes on. */
  const busy = running > 0;
  const setBusy = useCallback((on: boolean) => setRunning((n) => n + (on ? 1 : -1)), []);
  /** Another document is being opened: what is typed now would belong to neither. */
  const [opening, setOpening] = useState(false);
  const rootRef = useRef<HTMLDivElement | null>(null);

  const picks = useSelection(doc);
  // Artboards of different documents can have the same id.
  const markScope = projectDraftKey("asset-studio.mark.ui"), markOf = (ab: { id: string }, of = doc!.projectId) => `${of}/${ab.id}`;
  const mark = useMark(markScope, picks.board && markOf(picks.board));
  // What the person selects is on a marked artboard; the one the canvas falls back to is not marked.
  const selection: Selection = {
    ...picks,
    select: (ab, next) => { mark.set(markOf(ab)); picks.select(ab, next); },
    open: (ab, instance, id) => { mark.set(markOf(ab)); picks.open(ab, instance, id); },
  };
  const { board: selectedArtboard, setBoardId, placed, places, ids: chosen, subjects, subject, isRoot, inside, state: shownState, setState, item, setItem, subjectFor, select, clear: clearSelection, open: openInstance, leave: leaveComponent } = selection;
  /** What a request to the model may change: an instance or a repeat is the smallest thing the artboard itself has. */
  const changeable = [...new Set(chosen.map((id) => id.split("/")[0]))].filter((id) => id !== selectedArtboard?.root.id);
  /** Takes picks back; an artboard without any is selected as a whole. */
  const dropNodes = (outer: string[]) => {
    const left = chosen.filter((id) => !outer.includes(id.split("/")[0]));
    if (selectedArtboard) picks.select(selectedArtboard, left.length ? left : [selectedArtboard.root.id]);
  };
  const [locale, setLocale] = useState<string>();
  const [sizes, setSizes] = useState<Record<string, [number, number]>>({});
  const [showsFocus, setShowsFocus] = useState(false);
  const [picking, setPicking] = useState<{ done: (control: string) => void } | null>(null);
  const [hovered, setHovered] = useState<{ board: string; id: string } | null>(null);
  const [refused, setRefused] = useState<Refusal | null>(null);
  const [checked, setChecked] = useState<Checked | null>(null);
  const [checking, setChecking] = useState(false);
  const [soloAbId, setSoloAbId] = useState<string | null>(null);
  const [history, setHistory] = useState({ canUndo: false, canRedo: false, undoCount: 0 });
  const [darkBoard, setDarkBoard] = useState(false);

  const [creating, setCreating] = useState(false);
  /** The document that is about to be deleted for good. */
  const [deleting, setDeleting] = useState<string | null>(null);
  const [newProject, setNewProject] = useState(NEW_PROJECT);
  const [aiPrompt, setAiPrompt] = useState("");
  const [renameDialog, setRenameDialog] = useState<RenameState | null>(null);
  const [exportModal, setExportModal] = useState<UiExport | null>(null);
  const [delivering, setDelivering] = useState(false);
  const [draggingAb, setDraggingAb] = useState<{ id: string; x: number; y: number; startClientX: number; startClientY: number; origX: number; origY: number } | null>(null);

  const { stageRef, zoom, pan, panning, fit, focus, zoomAt, startPan, stopPan, place } = useCanvasView();

  const onNoticeRef = useRef(onNotice);
  onNoticeRef.current = onNotice;
  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;
  const failed = useCallback((message: string) => onErrorRef.current?.(message), []);
  const soloAbIdRef = useRef(soloAbId);
  soloAbIdRef.current = soloAbId;
  const docRef = useRef(doc);
  docRef.current = doc;

  useEffect(() => { if (formatError) failed(formatError); }, [formatError, failed]);

  const enterSoloArtboard = (ab: UiArtboard) => {
    stopPan();
    if (ab.id !== selectedArtboard?.id) select(ab, [ab.root.id]);
    setSoloAbId(ab.id);
    focus(ab, true);
    requestAnimationFrame(() => focus(ab, true));
  };
  const exitSoloArtboard = useCallback(() => {
    stopPan();
    setSoloAbId(null);
    requestAnimationFrame(() => fit(docRef.current));
  }, [fit, stopPan]);

  /** What a reply says beside the document itself. */
  const told = useCallback((reply: Omit<UiReply, "document">) => {
    if (reply.projects) setProjects(reply.projects);
    if (reply.canUndo !== undefined) setHistory({ canUndo: reply.canUndo, canRedo: !!reply.canRedo, undoCount: reply.undoCount ?? 0 });
    if (reply.notes?.length) onNoticeRef.current?.(reply.notes.join("\n"));
  }, []);
  const refusedRef = useRef<(refusal: Refusal) => void>(() => {});
  const goneRef = useRef<(message: string) => void>(() => {});
  /** A scene that is open beside the workshop shows the interfaces as they are now. */
  const telling = useRef(false);
  const tellScene = useCallback(() => {
    telling.current = true;
    window.dispatchEvent(new CustomEvent("studio-ui-changed"));
    telling.current = false;
  }, []);
  const saved = useCallback((reply: Omit<UiReply, "document">) => { told(reply); tellScene(); }, [told, tellScene]);
  const { flush, alone, enqueue, nextStep, status: saveStatus, version, restore } = useUiDraft(doc, setDoc, saved, onError,
    useCallback((refusal: Refusal) => refusedRef.current(refusal), []), useCallback((message: string) => goneRef.current(message), []));
  const projectId = doc?.projectId;

  const stillThere = useCallback((next: UiDocument | null) => setSoloAbId((cur) => (cur && next?.artboards.some((ab) => ab.id === cur) ? cur : null)), []);

  /** Shows a document, at first with its marked artboard. What was selected, shown or found in another one means nothing here. */
  const show = useCallback((next: UiDocument | null) => {
    if (next?.projectId !== docRef.current?.projectId) {
      clearSelection();
      setBoardId(next?.artboards.find((ab) => `${next.projectId}/${ab.id}` === readChoice(markScope, ""))?.id ?? null);
      setPicking(null);
      setLocale(undefined);
      setChecked(null);
      setSoloAbId(null);
    }
    setDoc(next);
  }, [clearSelection, markScope, setBoardId]);

  /** What had the keyboard when the request that runs began, as long as nothing else was pressed since. */
  const parked = useRef<HTMLElement | null>(null);

  /** Saves what is still open, then runs a request that answers with a document. `done`: the operations it carries out. */
  const send = useCallback(async (route: string, options: RequestInit, done?: UiOperation[]): Promise<UiReply | null> => {
    parked.current = window.document.activeElement as HTMLElement | null;
    setBusy(true);
    try {
      return await alone(async () => {
        const reply = await apiJson<UiReply>(route, options), next = restore(reply.document, done);
        show(next);
        setRefused(null);
        saved(reply);
        stillThere(next);
        return reply;
      });
    } finally {
      setBusy(false);
    }
  }, [alone, restore, saved, setBusy, show, stillThere]);
  // A button cannot have the keyboard while a request runs; it goes back to where it was as soon as the page can take it again.
  useEffect(() => {
    const at = parked.current, now = window.document.activeElement;
    if (!busy && !opening && at?.isConnected && (now === window.document.body || now === rootRef.current)) at.focus({ preventScroll: true });
  }, [busy, opening]);
  /** Shows what the daemon has. */
  const reload = useRef(() => {});
  const request = useCallback(async (route: string, options: RequestInit, otherwise: string, done?: UiOperation[]): Promise<UiReply | null> => {
    try {
      return await send(route, options, done);
    } catch (e) {
      failed(e instanceof Error ? e.message : otherwise);
      if (errorCode(e) === "UI_PROJECT") reload.current();
      return null;
    }
  }, [failed, send]);
  /** Another document takes the place of this one. */
  const openWith = async (route: string, options: RequestInit, otherwise: string) => {
    setOpening(true);
    try {
      return (await request(route, options, otherwise))?.document;
    } finally {
      setOpening(false);
    }
  };

  const loadState = useCallback(async () => {
    try {
      if (!(await flush())) return;
      const loadingVersion = ++version.current;
      const state = await apiJson<UiState>("/ui/state");
      if (loadingVersion !== version.current) return;
      const next = state.document && restore(state.document);
      show(next);
      setRead(true);
      setExamples(state.examples);
      told(state);
      stillThere(next);
      return next;
    } catch (e) {
      failed(e instanceof Error ? e.message : t("加载 UI 矢量工程失败"));
      return null;
    } finally {
      setLoading(false);
    }
  }, [failed, flush, restore, show, stillThere, told, version, t]);

  reload.current = () => void loadState();
  goneRef.current = (message) => {
    failed(message);
    if (!busy) reload.current();  // otherwise the request that waited for this shows what comes next
  };

  const initialLoadedRef = useRef(false);
  useEffect(() => {
    if (initialLoadedRef.current) return;
    initialLoadedRef.current = true;
    void loadState();
  }, [loadState]);

  useEffect(() => {
    reportOpenItemProject(projects.find((p) => p.projectId === projectId)?.studioProjectId ?? null);
  }, [projectId, projects]);

  useEffect(() => {
    const changed = () => { if (!telling.current) void loadState(); };
    const events = ["studio-ui-changed", "studio-project-changed", "studio-project-items-changed"];
    for (const name of events) window.addEventListener(name, changed);
    return () => { for (const name of events) window.removeEventListener(name, changed); };
  }, [loadState]);

  // Show all of a document when it is opened, and again when the canvas changes its size, but not on edits.
  useEffect(() => {
    const timer = setTimeout(() => { if (!soloAbIdRef.current) fit(docRef.current); }, 60);
    return () => clearTimeout(timer);
  }, [projectId, fit]);
  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;
    let frame = 0;
    const resize = new ResizeObserver(() => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        const solo = docRef.current?.artboards.find((ab) => ab.id === soloAbIdRef.current);
        if (solo) focus(solo, true);
        else fit(docRef.current);
      });
    });
    resize.observe(stage);
    return () => { resize.disconnect(); cancelAnimationFrame(frame); };
  }, [fit, focus, stageRef]);

  // ------------------------------------------------------------------------------------------------ changes
  const mutate = useCallback(async (operations: UiOperation[], toast?: string) => {
    const reply = await request("/ui/operations", post({ operations, projectId: docRef.current?.projectId }), t("UI 节点更新失败"), operations);
    if (reply && toast) onNoticeRef.current?.(toast);
    return reply;
  }, [request, t]);
  /** Shows changes at once and saves them a moment later. */
  const assign = useCallback((operations: UiOperation[], about?: About) => {
    if (!operations.length) return;
    // Why a field was refused stays there while other fields of the same thing are changed.
    setRefused((one) => (one?.about && one.about.id === about?.id && !one.about.names.some((name) => about.names.includes(name)) ? one : null));
    enqueue(operations, about);
  }, [enqueue]);
  /** For a place that says itself what went wrong. */
  const attempt: Attempt = useCallback(async (operations) => {
    // A field that is left hands the keyboard to the next one first; that one gets it back afterwards.
    await new Promise((done) => setTimeout(done));
    try {
      const reply = await send("/ui/operations", post({ operations, projectId: docRef.current?.projectId }), operations);
      return reply ? null : { problems: [], message: t("还有改动没有保存") };
    } catch (e) {
      const problems = errorCode(e) === "UI_FORMAT" ? ((errorPayload(e)?.problems as UiProblem[] | undefined) ?? []) : [];
      return { problems, message: problems[0]?.message ?? (e instanceof Error ? e.message : t("UI 节点更新失败")) };
    }
  }, [send, t]);

  const handleUndo = useCallback(async () => {
    if ((!history.canUndo && saveStatus === "saved") || busy) return;
    await request("/ui/undo", post({ projectId }), t("无法撤销"));
  }, [projectId, busy, history.canUndo, saveStatus, request, t]);
  const handleRedo = useCallback(async () => {
    if (!history.canRedo || busy) return;
    await request("/ui/redo", post({ projectId }), t("无法重做"));
  }, [projectId, busy, history.canRedo, request, t]);

  const createNewProject = async () => {
    const made = await openWith("/ui/projects", post({ ...newProject, name: newProject.name.trim(), gameTag: newProject.gameTag.trim() }), t("创建界面稿失败"));
    if (!made) return;
    setCreating(false);
    setNewProject(NEW_PROJECT);
    onNotice?.(t("已新建界面稿「{name}」", { name: made.name }));
  };
  const openExample = async (id: string) => {
    const made = await openWith(`/ui/examples/${encodeURIComponent(id)}/open`, post({}), t("示例操作失败"));
    if (made) onNotice?.(t("已新建界面稿「{name}」", { name: made.name }));
  };
  const addExample = async (id: string) => {
    const reply = await request(`/ui/examples/${encodeURIComponent(id)}/add`, post({ projectId }), t("示例操作失败"));
    const first = reply?.document.artboards.find((ab) => ab.id === reply.addedArtboardIds?.[0]);
    if (!first) return;
    onNotice?.(t("已向当前界面稿追加 {n} 个画板", { n: reply!.addedArtboardIds!.length }));
    showBoard(first);
  };
  /** An artboard that was just made. */
  const showBoard = (ab: UiArtboard) => {
    if (writes()) return;
    setSoloAbId(null);
    select(ab, [ab.root.id]);
    setTimeout(() => focus(ab), 40);
  };
  const activateProject = async (id: string) => {
    const opened = await openWith(`/ui/projects/${encodeURIComponent(id)}/activate`, post({}), t("切换 UI 套件失败"));
    if (opened) onNotice?.(t("已切换至「{name}」", { name: opened.name }));
  };
  const duplicateProject = async (id: string) => {
    const made = await openWith(`/ui/projects/${encodeURIComponent(id)}/duplicate`, post({}), t("复制 UI 套件失败"));
    if (made) onNotice?.(t("已复制 UI 套件：{name}", { name: made.name }));
  };
  const deleteProject = async (id: string) => {
    setDeleting(null);
    if (await openWith(`/ui/projects/${encodeURIComponent(id)}`, { method: "DELETE" }, t("删除失败"))) onNotice?.(t("已删除 UI 套件"));
  };

  const commitRenameDialog = async () => {
    if (!renameDialog?.name.trim()) return;
    if (renameDialog.kind === "artboard") {
      await mutate([{ on: "artboard", op: "set", artboardId: renameDialog.id, fields: { name: renameDialog.name.trim() } }], t("已重命名画板"));
    } else {
      setBusy(true);
      try {
        const reply = await alone(async () => {
          const reply = await apiJson<UiReply>(`/ui/projects/${encodeURIComponent(renameDialog.id)}`,
            { ...post({ name: renameDialog.name.trim(), gameTag: renameDialog.gameTag.trim() }), method: "PATCH" });
          // Renaming a document that is not open does not open it.
          if (renameDialog.id === projectId) setDoc(restore(reply.document));
          told(renameDialog.id === projectId ? reply : { projects: reply.projects });
          return reply;
        });
        if (!reply) return;
        onNotice?.(t("已更新界面稿名称与游戏标签"));
      } catch (e) {
        failed(e instanceof Error ? e.message : t("重命名失败"));
      } finally {
        setBusy(false);
      }
    }
    setRenameDialog(null);
  };

  /** A picture of an artboard is the one that is seen, in its size and language. */
  const runExport = async (wanted: UiExportFormat, ab = selectedArtboard) => {
    setBusy(true);
    try {
      if (!(await flush())) return;
      const made = await apiJson<UiExport>("/ui/export", post({ format: wanted, projectId, ...(wanted === "json" ? {} : { artboardId: ab?.id }), ...(ab && (wanted === "svg" || wanted === "png") ? { size: sizeOf(ab), locale: language } : {}) }));
      setExportModal(made);
      onNotice?.(t("已导出 {name}", { name: made.filename }));
    } catch (e) {
      failed(e instanceof Error ? e.message : t("导出失败"));
    } finally {
      setBusy(false);
    }
  };

  /** What is delivered is what is saved. */
  const deliver = async () => {
    setBusy(true);
    try {
      if (await flush()) setDelivering(true);
    } finally {
      setBusy(false);
    }
  };

  // Live reload after a change through MCP.
  useEffect(() => {
    if (!controlRef) return;
    controlRef.current = { reload: async () => { await loadState(); } };
    return () => { controlRef.current = null; };
  }, [controlRef, loadState]);

  // ------------------------------------------------------------------------------------------------ changing what is selected
  const writing = (one: Subject, names: string[], operations: UiOperation[]) => assign(operations, { id: one.id, names });
  const change = (one: Subject, fields: Record<string, unknown>) => writing(one, Object.keys(fields), one.write(fields));
  const setArtboard = (fields: Record<string, unknown>) => {
    if (selectedArtboard) assign([{ on: "artboard", op: "set", artboardId: selectedArtboard.id, fields }], { id: BOARD, names: Object.keys(fields) });
  };
  const because = ({ problems, message }: Refusal) => problems[0]?.message ?? message;
  refusedRef.current = (refusal) => {
    setRefused(refusal);
    const { operations, about } = refusal, atTable = operations.some(({ on }) => TABLES.includes(on)) && (drawer === "styles" || drawer === "texts");
    // Where no field can show it, it is said aloud.
    if (!atTable && (layout.inspStrip || !about || about.id !== (isRoot && about.id === BOARD ? BOARD : subject?.id))) failed(because(refusal));
  };
  const reason = refused && because(refused);
  /** Why something of a place was not taken; what cannot be matched with a field stands at the one that was changed. */
  const saidOf = (one: Subject): Record<string, string> => {
    const found = refused ? one.said(refused.problems) : {}, about = refused?.about;
    return !reason || Object.keys(found).length || about?.id !== one.id ? found : { [about.names[0]]: reason };
  };
  const boardSaid = useMemo((): Record<string, string> => {
    const front = `artboards.${selectedArtboard?.id}.`;
    const found = (refused?.problems ?? []).filter(({ path }) => path.startsWith(front) && !findNode(selectedArtboard!.root, path.slice(front.length).split(/[.[]/)[0]));
    if (!reason || found.length || refused?.about?.id !== BOARD) return Object.fromEntries(found.map(({ path, message }) => [path.slice(front.length), message]));
    return { [refused.about.names[0]]: reason };
  }, [reason, refused, selectedArtboard]);
  const tableSaid = useMemo((): Record<string, string> => {
    const found = (refused?.problems ?? []).filter(({ path }) => TABLES.includes(path.split(".")[0]));
    // An entry can also be refused because of what uses it.
    if (found.length || !reason) return Object.fromEntries(found.map(({ path, message }) => [path, message]));
    return Object.fromEntries(refused!.operations.filter(({ on }) => TABLES.includes(on)).map(({ on, name }) => [`${on}.${name}`, reason]));
  }, [reason, refused]);

  const notice = (message: string) => onNoticeRef.current?.(message);
  /** The row or button that was used may be gone with what it stood for; the next key still belongs to the workshop. */
  const holdFocus = () => {
    const at = window.document.activeElement;
    // What is inert or disabled while a change is saved loses the keyboard a moment later.
    if (at === window.document.body || (at?.closest(":disabled,[inert]") && rootRef.current?.contains(at))) rootRef.current?.focus({ preventScroll: true });
  };
  const keepFocus = () => requestAnimationFrame(holdFocus);
  /** Whether the last click or focus was in the workshop. */
  const used = useRef(false);
  useEffect(() => { if (used.current) holdFocus(); });
  useEffect(() => {
    const away = () => { used.current = false; };
    window.addEventListener("pointerdown", away, true);
    window.addEventListener("focusin", away, true);
    return () => {
      window.removeEventListener("pointerdown", away, true);
      window.removeEventListener("focusin", away, true);
    };
  }, []);
  const deleteArtboard = (ab: UiArtboard) => {
    if (ab.id === selectedArtboard?.id) clearSelection();
    void mutate([{ on: "artboard", op: "remove", artboardId: ab.id }], t("已删除画板「{name}」", { name: ab.name })).then(keepFocus);
  };
  const duplicateArtboard = (ab: UiArtboard) => void mutate([{ on: "artboard", op: "duplicate", artboardId: ab.id }], t("已复制画板「{name}」", { name: ab.name }));
  /** Somebody writes in the workshop: what was made is not selected then, which would take the field away. */
  const writes = () => {
    const at = window.document.activeElement as HTMLElement | null;
    return !!at && isTyping(at) && !!rootRef.current?.contains(at) && !at.closest(".uiv-composer");
  };
  const actions = useActions({ document: doc, selection, stageRef, mutate, onMade: (ab, ids) => { if (!writes()) select(ab, ids); }, onWrite: writing, notice, onGone: keepFocus, onRemoveBoard: deleteArtboard, onDuplicateBoard: duplicateArtboard });

  /** An instance of a component on the artboards, the selected one first. */
  const instanceOf = (component: string): { ab: UiArtboard; id: string } | null => {
    for (const ab of doc ? [...(selectedArtboard ? [selectedArtboard] : []), ...doc.artboards] : []) {
      for (const place of placed(ab).values()) if ((place.kind === "use" || place.kind === "item") && place.component!.id === component) return { ab, id: place.id };
    }
    return null;
  };
  const goTo = (ab: UiArtboard) => { if (ab.id !== selectedArtboard?.id) focus(ab, !!soloAbId); };
  const openComponent = (component: string, inner?: string) => {
    const found = instanceOf(component);
    if (!found) return notice(t("组件「{name}」还没有用在画板上", { name: doc!.components.find((one) => one.id === component)!.name }));
    openInstance(found.ab, found.id, inner && `${found.id}/${inner}`);
    goTo(found.ab);
  };
  const usesOf = (component: string) =>
    (doc?.artboards ?? []).reduce((sum, ab) => sum + [...placed(ab).values()].filter((place) => (place.kind === "use" || place.kind === "item") && place.component!.id === component).length, 0);

  /** An empty artboard for the same screen as the selected one: its sizes, edges, ground and color of letters. */
  const addArtboard = async (at?: [number, number]) => {
    if (!doc) return;
    const artboard = emptyArtboard(doc, t("画板 {index}", { index: String(doc.artboards.length + 1) }), selectedArtboard ?? NEW_PROJECT, at);
    if (!(await mutate([{ on: "artboard", op: "add", artboard }], t("已新建空白画板")))) return;
    showBoard(artboard);
  };

  // ------------------------------------------------------------------------------------------------ texts and languages
  const language = locale && doc?.texts[locale] ? locale : undefined;
  const renameKey = (from: string, to: string) => {
    if (!doc || !subject) return;
    // The key of another text means that its translations are the ones of this text too.
    const shared = Object.values(doc.texts).some((table) => to in table);
    assign(shared ? subject.write({ key: to }) : keyRenamed(doc, from, to), { id: subject.id, names: ["key"] });
  };
  const openWording = ({ home, id }: Wording) => {
    if (home.kind === "component") return openComponent(home.id, id === home.root.id ? undefined : id);
    const ab = doc!.artboards.find((one) => one.id === home.id)!;
    // The root of an instance has the id of the instance.
    select(ab, [placed(ab).has(id) ? id : id.slice(0, id.lastIndexOf("/"))]);
    goTo(ab);
  };

  // ------------------------------------------------------------------------------------------------ findings
  const sizeOf = (ab: UiArtboard): [number, number] => ab.also?.find((size) => size.join() === sizes[ab.id]?.join()) ?? [ab.width, ab.height];
  const checkRun = useRef(0);
  const runCheck = useCallback(async () => {
    const { projectId, revision = 0 } = docRef.current ?? {}, run = ++checkRun.current;
    if (!projectId) return;
    setChecking(true);
    const done = (next: Checked) => {
      if (run !== checkRun.current) return;
      setChecking(false);
      if (docRef.current?.projectId === projectId) setChecked(next);
    };
    try {
      done({ findings: (await apiJson<{ findings: UiFinding[] }>("/ui/check", post({ projectId }))).findings, revision });
    } catch (e) {
      done({ findings: [], revision, error: e instanceof Error ? e.message : t("检查没有完成") });
    }
  }, [t]);
  const revision = doc?.revision;
  useEffect(() => {
    if (drawer !== "findings" || !projectId || saveStatus !== "saved") return;
    const timer = setTimeout(() => void runCheck(), checkRun.current ? CHECK_AFTER : 0);
    return () => clearTimeout(timer);
  }, [drawer, projectId, revision, runCheck, saveStatus]);
  const showFinding = (finding: UiFinding, where = finding.where[0]) => {
    const ab = doc?.artboards.find((one) => one.id === finding.artboardId);
    if (!ab) return;
    select(ab, [finding.nodes.find((id) => placed(ab).has(id)) ?? ab.root.id]);
    setSizes((cur) => ({ ...cur, [ab.id]: where.size }));
    setLocale(where.locale ?? undefined);
    goTo(ab);
  };
  /** Those of an artboard in the size and language it is shown in. */
  const findingsOn = (ab: UiArtboard) => (checked?.findings ?? []).filter((one) => one.artboardId === ab.id
    && one.where.some((where) => where.size.join() === sizeOf(ab).join() && (where.locale ?? undefined) === language));

  // The handler is that of the last render, so that it knows what is selected.
  const keys = useRef<(e: KeyboardEvent) => void>(() => {});
  /** Shortcuts pressed while the change before them was being saved; they follow it. */
  const early = useRef<KeyboardEvent[]>([]);
  const [turn, setTurn] = useState(0);
  /** Something in the workshop is held with the pointer. */
  const held = useRef(false);
  keys.current = (e) => {
    const at = e.target as HTMLElement | null;
    if (!at || !rootRef.current?.contains(at) || e.isComposing) return;
    const taken = () => { e.preventDefault(); e.stopPropagation(); };
    if (e.key === "Escape" && (exportModal || delivering || renameDialog || deleting)) {
      taken();
      if (exportModal) setExportModal(null);
      else if (delivering) setDelivering(false);
      else if (renameDialog) setRenameDialog(null);
      else setDeleting(null);
      return;
    }
    if (exportModal || delivering || renameDialog) return;
    const key = e.key.toLowerCase(), words = key === "c" && !!window.getSelection()?.toString(); // copied by the browser
    if (busy) {
      const shortcut = e.ctrlKey || e.metaKey ? "zydgkxcv".includes(key) : ["delete", "backspace", "escape"].includes(key) || key.startsWith("arrow");
      if (isTyping(at) || words || !(shortcut || ["enter", " ", "home", "end", "pageup", "pagedown"].includes(key))) return;
      taken();
      // Keys meant for a field that had the keyboard, or that was clicked meanwhile, are not shortcuts.
      if (shortcut && !e.repeat && parked.current && rootRef.current.contains(parked.current) && !isTyping(parked.current)) early.current.push(e);
      return;
    }
    if (e.key === "Enter") nextStep();
    const run = (work: () => unknown) => {
      taken();
      nextStep();
      void work();
    };
    if (e.ctrlKey || e.metaKey) {
      // A number is taken over at once, so undo in its field is that of the document.
      if ((key === "z" || key === "y") && (!isTyping(at) || (at as HTMLInputElement).inputMode === "decimal")) {
        if (isTyping(at)) rootRef.current.focus({ preventScroll: true });
        return run(key === "y" || e.shiftKey ? handleRedo : handleUndo);
      }
      if (isTyping(at)) return;
      if (key === "d") run(actions.duplicate);
      else if (key === "g") run(e.shiftKey ? actions.ungroup : actions.group);
      else if (key === "k" && e.altKey) run(actions.makeComponent);
      else if (key === "c" && !words) run(actions.copy);
      else if (key === "x") run(actions.cut);
      else if (key === "v") run(actions.paste);
      return;
    }
    if (isTyping(at)) return;
    if (e.key === "Escape") {
      const above = subjects[0]?.place.parent;
      if (picking) run(() => setPicking(null));
      else if (shownState) run(() => setState(null));
      else if (inside && chosen[0] === inside) run(leaveComponent);
      else if (above) run(() => select(selectedArtboard!, [above.id]));
      else if (soloAbId) run(exitSoloArtboard);
      else if (layout.inspForced) run(layout.collapseInspector);
    } else if ((e.key === "Delete" || e.key === "Backspace") && subjects.length) run(actions.remove);
    else if (e.key.startsWith("Arrow") && doc && !at.closest(".uiv-insp,[role=radiogroup],[role=menu],[role=listbox]")) {
      const next = nudged(doc, subjects, e.key, e.shiftKey);
      if (!next) return;
      taken();
      if (!e.repeat) nextStep();
      if (next.assign) assign(next.assign);
      else if (next.items) actions.arrange(subjectFor(selectedArtboard!, next.items.list)!, next.items.order, next.items.open);
      else if (next.operations) void mutate(next.operations);
    }
  };
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented) return;
      if (!held.current) return keys.current(e);
      // The keys belong to what is dragged: Escape takes it back, the others do nothing.
      if (e.key === "Escape" || isTyping(e.target as HTMLElement)) return;
      e.preventDefault();
      e.stopPropagation();
    };
    // Of the window itself: what loses the keyboard inside of it is still held.
    const letGo = (e: Event) => { if (e.type !== "blur" || e.target === window) held.current = false; };
    const ends = ["pointerup", "pointercancel", "blur"];
    window.addEventListener("keydown", onKeyDown, true);
    for (const name of ends) window.addEventListener(name, letGo, true);
    return () => {
      window.removeEventListener("keydown", onKeyDown, true);
      for (const name of ends) window.removeEventListener(name, letGo, true);
    };
  }, []);
  useEffect(() => {
    const next = busy ? undefined : early.current.shift();
    if (!next) return;
    keys.current(next);
    if (early.current.length) setTurn((n) => n + 1);
  }, [busy, turn]);

  // ------------------------------------------------------------------------------------------------ canvas
  const startDragArtboard = (e: ReactPointerEvent, ab: UiArtboard) => {
    if (e.button !== 0) return;
    e.stopPropagation();
    select(ab, [ab.root.id]);
    setDraggingAb({ id: ab.id, x: ab.x, y: ab.y, startClientX: e.clientX, startClientY: e.clientY, origX: ab.x, origY: ab.y });
  };
  useEffect(() => {
    if (!draggingAb) return;
    const { id, origX, origY, startClientX, startClientY } = draggingAb;
    let [x, y] = [origX, origY];
    const onMove = (e: PointerEvent) => {
      x = Math.round(origX + (e.clientX - startClientX) / zoom);
      y = Math.round(origY + (e.clientY - startClientY) / zoom);
      setDraggingAb((cur) => (cur ? { ...cur, x, y } : null));
    };
    const onUp = () => {
      setDraggingAb(null);
      if (Math.abs(x - origX) > 2 || Math.abs(y - origY) > 2) void mutate([{ on: "artboard", op: "set", artboardId: id, fields: { x, y } }]);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draggingAb?.id, mutate, zoom]);

  const edit = useCanvasEdit({
    document: doc, zoom, stageRef, board: selectedArtboard?.id ?? null, selected: chosen, opened: inside, placesOf: placed, subjectOf: subjectFor, onSelect: select, onAssign: assign,
    onOperations: (operations) => void mutate(operations), onItems: actions.arrange,
  });
  const hitOf = (e: { target: EventTarget }) => (e.target as HTMLElement).closest<HTMLElement>("[data-node]")?.dataset.node;
  /** What the pointer means on an artboard; with Ctrl what lies right under it. */
  const meantAt = (ab: UiArtboard, hit: string, deepest: boolean, deeper = false) => {
    const here = ab.id === selectedArtboard?.id;
    return deepest ? placed(ab).get(hit)! : meant(placed(ab), hit, here ? (chosen[0] ?? null) : null, here ? inside : null, deeper);
  };
  const controlAt = (ab: UiArtboard, hit?: string) => (ab.id === selectedArtboard?.id ? pathTo(placed(ab).get(hit ?? "")).reverse().find(isControl) : undefined);
  const clickFrame = (e: ReactMouseEvent, ab: UiArtboard) => {
    if (edit.dragged.current) return void (edit.dragged.current = false);
    const hit = hitOf(e);
    if (picking) {
      const control = controlAt(ab, hit);
      if (!control) return;
      setPicking(null);
      return picking.done(control.id);
    }
    if (!hit) return select(ab, [ab.root.id]);
    const { id } = meantAt(ab, hit, e.ctrlKey || e.metaKey), some = chosen.filter((one) => one !== ab.root.id);
    if (!e.shiftKey || ab.id !== selectedArtboard?.id || id === ab.root.id) return select(ab, [id]);
    select(ab, some.includes(id) ? some.filter((one) => one !== id) : [...some, id]);
  };
  /** Goes one deeper; a text can be typed at once. */
  const doubleFrame = (e: ReactMouseEvent, ab: UiArtboard) => {
    const hit = hitOf(e);
    if (picking || !hit) return;
    const place = meantAt(ab, hit, false, true);
    if (place.id === ab.root.id) return soloAbId ? undefined : enterSoloArtboard(ab);
    select(ab, [place.id]);
    if (place.node.type !== "text") return;
    if (layout.inspStrip) layout.expandInspector();
    // The words that are seen: the original, or those of the language that is shown.
    const field = language ? `[data-language="${language}"]` : "[data-field='text.text']";
    setTimeout(() => rootRef.current?.querySelector<HTMLTextAreaElement>(`.uiv-insp ${field} :is(textarea,input)`)?.select(), 60);
  };
  const hoverFrame = (e: ReactPointerEvent | null, ab: UiArtboard) => {
    const hit = e && !e.buttons ? hitOf(e) : undefined, id = !hit ? undefined : picking ? controlAt(ab, hit)?.id : meantAt(ab, hit, !!e && (e.ctrlKey || e.metaKey)).id;
    setHovered((cur) => (!id || (!picking && id === ab.root.id) ? null : cur?.board === ab.id && cur.id === id ? cur : { board: ab.id, id }));
  };

  const partEntries = (from: () => Subject): ContextMenuEntry[] => MENU_PARTS.map((kind) => (
    { label: t("添加{name}", { name: kindLabel(kind) }), icon: <NodeIcon type={kind} className="i sm" />, onClick: () => void actions.latest.current.addPart(kind, from()) }));

  const openArtboardMenu = (e: ReactMouseEvent, ab: UiArtboard) => {
    select(ab, [ab.root.id]);
    openContextMenu(e, [
      { type: "header", label: t("画板 · {name}", { name: ab.name }) },
      soloAbId === ab.id
        ? { label: t("退出单画板，返回全览"), icon: <Maximize2 size={13} />, shortcut: "Esc", onClick: exitSoloArtboard }
        : { label: t("单独查看此画板"), icon: <Eye size={13} />, onClick: () => enterSoloArtboard(ab) },
      { label: t("居中聚焦此画板"), icon: <Crosshair size={13} />, onClick: () => focus(ab) },
      { label: t("重命名画板"), icon: <Edit3 size={13} />, onClick: () => setRenameDialog({ kind: "artboard", id: ab.id, name: ab.name }) },
      { label: t("复制画板"), icon: <Copy size={13} />, onClick: () => duplicateArtboard(ab) },
      { type: "divider" },
      ...partEntries(() => subjectFor(ab, ab.root.id)!),
      { type: "divider" },
      { label: t("导出此画板 SVG"), icon: <Download size={13} />, onClick: () => void runExport("svg", ab) },
      { label: t("导出此画板 PNG"), icon: <Download size={13} />, onClick: () => void runExport("png", ab) },
      { type: "divider" },
      { label: t("删除画板"), icon: <Trash2 size={13} />, shortcut: "Del", danger: true, onClick: () => deleteArtboard(ab) },
    ]);
  };
  const openNodeMenu = (e: ReactMouseEvent, ab: UiArtboard, id: string) => {
    if (id === ab.root.id) return openArtboardMenu(e, ab);
    const already = ab.id === selectedArtboard?.id && chosen.includes(id);
    if (!already) select(ab, [id]);
    const run = (what: keyof typeof actions.latest.current, ...given: never[]) => () => {
      nextStep();
      void (actions.latest.current[what] as (...values: never[]) => unknown)(...given);
    };
    const one = subjectFor(ab, id)!, { place } = one, own = !!one.own && one.own !== one.home.root.id, isItem = place.kind === "item", many = already && chosen.length > 1, alone = own && !many;
    openContextMenu(e, [
      { type: "header", label: many ? t("{n} 个节点", { n: chosen.length }) : placeLabel(place) },
      ...(place.component && place.kind !== "repeat" && !many ? [{ label: t("编辑组件"), icon: <PenLine size={13} />, onClick: () => openInstance(ab, id) }] : []),
      ...(place.component && alone ? [{ label: t("拆开"), icon: <Ungroup size={13} />, onClick: run("detach") }] : []),
      ...(own && (many || place.kind === "node") ? [
        { label: t("做成组件"), icon: <Component size={13} />, shortcut: "Ctrl+Alt+K", onClick: run("makeComponent") },
        { label: t("编组"), icon: <Group size={13} />, shortcut: "Ctrl+G", onClick: run("group") },
      ] : []),
      ...(alone && place.kind === "node" && place.node.type === "box" && place.node.children?.length ? [{ label: t("拆开编组"), icon: <Ungroup size={13} />, shortcut: "Ctrl+Shift+G", onClick: run("ungroup") }] : []),
      { type: "divider" },
      ...(own || isItem ? [{ label: t("复制节点"), icon: <Copy size={13} />, shortcut: "Ctrl+D", onClick: run("duplicate") }] : []),
      ...(own ? [{ label: t("拷贝"), icon: <Copy size={13} />, shortcut: "Ctrl+C", onClick: run("copy") }] : []),
      ...(hasCopy() ? [{ label: t("粘贴"), icon: <ClipboardPaste size={13} />, shortcut: "Ctrl+V", onClick: run("paste") }] : []),
      ...(alone ? [
        { label: t("移到同级的最前面"), icon: <ArrowUpToLine size={13} />, onClick: run("toEnd", false as never) },
        { label: t("移到同级的最后面"), icon: <ArrowDownToLine size={13} />, onClick: run("toEnd", true as never) },
      ] : []),
      ...(alone && place.kind === "node" && holds(place.node) ? [{ type: "divider" as const }, ...partEntries(() => subjectFor(ab, id)!)] : []),
      ...(own || isItem ? [{ type: "divider" as const }, { label: t("删除节点"), icon: <Trash2 size={13} />, shortcut: "Del", danger: true, onClick: run("remove") }] : []),
    ]);
  };
  const openCanvasMenu = (e: ReactMouseEvent) => {
    const at = place(e.clientX, e.clientY);
    openContextMenu(e, [
      { type: "header", label: t("无限矢量画布") },
      { label: t("在此处新建空白画板"), icon: <Plus size={13} />, disabled: !doc, onClick: () => void addArtboard(at) },
      { label: t("缩放适配全部画板"), icon: <Maximize2 size={13} />, onClick: () => fit(doc) },
      { label: darkBoard ? t("切换浅灰矢量画布") : t("切换深黑矢量画布"), icon: darkBoard ? <Sun size={13} /> : <Moon size={13} />, onClick: () => setDarkBoard((v) => !v) },
    ]);
  };
  const openProjectMenu = (e: ReactMouseEvent, proj: UiProjectCard) => {
    const moveEntry = buildMoveToProjectEntry("ui_doc", [proj.projectId], proj.studioProjectId, {
      onMoved: (projName, count) => {
        void loadState();
        onNotice?.(t("已将 {n} 项移动到「{project}」", { n: count, project: projName }));
      },
      onError,
    });
    openContextMenu(e, [
      { type: "header", label: [proj.gameTag, proj.name].filter(Boolean).join(" · ") },
      { label: t("切换到此界面稿"), icon: <FolderKanban size={13} />, disabled: proj.active, onClick: () => void activateProject(proj.projectId) },
      { label: t("重命名 / 修改游戏标签"), icon: <Edit3 size={13} />, onClick: () => setRenameDialog({ kind: "project", id: proj.projectId, name: proj.name, gameTag: proj.gameTag }) },
      { label: t("复制为新游戏套件"), icon: <Copy size={13} />, onClick: () => void duplicateProject(proj.projectId) },
      ...(moveEntry ? [{ type: "divider" as const }, moveEntry] : []),
      { type: "divider" },
      { label: t("删除此界面稿"), icon: <Trash2 size={13} />, danger: true, disabled: projects.length <= 1, onClick: () => setDeleting(proj.projectId) },
    ]);
  };
  const handleStagePointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.button === 2) return;
    // The middle button pans from anywhere.
    if (e.button !== 1 && (e.target as HTMLElement).closest(".uiv-ab-frame, .uiv-ab-head")) return;
    startPan(e);
  };

  // Pictures and fonts of the document, and the pictures of the examples while they are shown.
  const pictureIds = useMemo(() => {
    if (!doc) return [];
    const nodes = [...doc.artboards, ...doc.components].flatMap((one) => walk(one.root));
    const changes = nodes.flatMap((node) => [node.set ?? {}, ...(node.items ?? [])].flatMap((one) => Object.values(one)));
    const backs = doc.artboards.flatMap((ab) => (typeof ab.backdrop === "object" && ab.backdrop.type === "picture" ? [ab.backdrop.asset] : []));
    return [...new Set([...[...nodes, ...changes].flatMap((one) => (typeof one.asset === "string" ? [one.asset] : [])), ...backs])];
  }, [doc]);
  const pictures = usePictures([...pictureIds.map(fileRoute), ...(drawer === "examples" ? examples.map((one) => one.thumbUrl) : [])], failed);
  const picture = useCallback((id: string): string | undefined => pictures[fileRoute(id)], [pictures]);
  const fontKey = Object.values(doc?.fonts ?? {}).map((font) => font.file).join(" ");
  // Texts that shrink measure themselves, so the canvas is drawn anew when their letters have arrived.
  const [lettered, setLettered] = useState("");
  useEffect(() => {
    if (!format) return;
    loadFonts(format.faces, fontKey ? fontKey.split(" ") : [], (file) => apiBytes(fileRoute(file)))
      .catch((e) => failed(t("字体没有载入，画布上的文字用系统字体显示：{reason}", { reason: e instanceof Error ? e.message : String(e) })))
      .finally(() => setLettered(`fonts ${fontKey}`));
  }, [format, fontKey, failed, t]);

  const addFile = async (file: File): Promise<UiFile | null> => {
    try {
      return await apiJson<UiFile>("/ui/files", { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: await file.arrayBuffer() });
    } catch (e) {
      failed(e instanceof Error ? e.message : t("文件没有添加成功"));
      return null;
    }
  };
  const addPicture = async (file: File): Promise<string | null> => {
    const kept = await addFile(file);
    if (kept && kept.kind !== "picture") failed(t("这是字体，请到「样式」里添加"));
    return kept?.kind === "picture" ? kept.id : null;
  };
  // Links are written as they are named beside the thing that has them.
  const local = subject?.local ?? ((id: string) => id);
  const controls = places ? usable(places) : [], called = controls.map(placeLabel);
  /** Those with the same words are told apart by their id. */
  const controlName = (place: Place) => (called.indexOf(placeLabel(place)) === called.lastIndexOf(placeLabel(place)) ? placeLabel(place) : `${placeLabel(place)} (${place.id})`);
  const fields: FieldContext | null = doc && format && places ? {
    document: doc, format, picture, pictures: pictureIds, onPicture: addPicture,
    controls: controls.flatMap((place) => { const value = place.id === subject?.id ? null : local(place.id); return value === null ? [] : [{ value, label: controlName(place) }]; }),
    leads: () => {
      const rect = (id: string) => rectOf(stageRef.current, selectedArtboard!.id, id);
      const rects = new Map(controls.flatMap((place) => { const at = rect(place.id); return at ? [[place.id, at] as const] : []; }));
      return Object.fromEntries(Object.entries(foundFrom(rects, subject?.id ?? "")).flatMap(([way, to]) => (to && to !== subject!.id ? [[way, controlName(places.get(to)!)]] : [])));
    },
    measured: (side) => (subject ? rectOf(stageRef.current, selectedArtboard!.id, subject.id)?.[side as "width" | "height"] : undefined),
    onPick: (done) => setPicking({
      done: (control) => {
        const to = local(control);
        if (to === null) notice(t("组件里面的控件只能走到同一个组件里。要走出去，选中实例再设"));
        else done(to);
      },
    }),
  } : null;
  const parts: Parts | null = doc && format && places && selectedArtboard ? { document: doc, format, places, subject: (id) => subjectFor(selectedArtboard, id), change, said: saidOf } : null;

  const handles = (ab: UiArtboard) => {
    if (ab.id !== selectedArtboard?.id || !subject || isRoot || shownState || picking || !format) return null;
    const { place } = subject.node, stacked = subject.place.parent?.node.layout === "stack";
    return fieldsOf(format, subject.node).width ? { x: stacked && place?.x === "end" ? -1 as const : 1 as const, y: stacked && place?.y === "end" ? -1 as const : 1 as const } : null;
  };
  // Only a new state may draw the artboard again, not every render.
  const stateKey = shownState && `${shownState.control} ${shownState.state}`;
  const states = useMemo(() => (stateKey ? { [stateKey.split(" ")[0]]: [stateKey.split(" ")[1]] } : undefined), [stateKey]);
  /** What is worked on: the item that is unfolded, else what was selected last. */
  const lead = subject && item !== null ? `${subject.id}/${item}` : chosen.at(-1);
  const views: ArtboardView[] = !doc || !format || !lettered
    ? []
    : (soloAbId ? doc.artboards.filter((ab) => ab.id === soloAbId) : doc.artboards).map((ab) => {
        const solo = soloAbId === ab.id, here = selectedArtboard?.id === ab.id;
        const [x, y] = solo ? [0, 0] : draggingAb?.id === ab.id ? [draggingAb.x, draggingAb.y] : [ab.x, ab.y];
        return {
          ab, x, y, solo, selected: here, size: sizeOf(ab), backdrop: backdropCss({ document: doc, picture }, ab),
          content: <ArtboardContent key={lettered} document={doc} artboard={ab} icons={format.icons} picture={picture} locale={language} states={here ? states : undefined} />,
          overlay: (
            <CanvasOverlay board={ab.id} places={placed(ab)} zoom={zoom} stageRef={stageRef} selected={here ? chosen : []} hovered={hovered?.board === ab.id ? hovered.id : here && item !== null ? lead! : null} opened={here ? inside : null}
              handles={handles(ab)} gesture={here ? edit.gesture : null} focus={showsFocus ? { start: ab.focus } : null} picking={here && !!picking} safe={here && isRoot ? ab.safe : undefined}
              findings={drawer === "findings" ? findingsOn(ab) : []} onHandle={(e, dx, dy) => edit.onHandle(e, ab, subject!.id, dx, dy)} onFinding={(_, node) => select(ab, [node])} />
          ),
        };
      });

  // What is selected in a list that scrolls comes into view, also after the list became another one.
  useEffect(() => { if (selectedArtboard) reveal(stageRef.current, selectedArtboard.id, lead); }, [doc, lead, selectedArtboard, stageRef]);

  /* ---------- layout and derived values ---------- */
  const sections = useSections("uivector", { keys: true, focus: true, change: true });
  const toggleDrawer = (id: DrawerId) => setDrawer(drawer === id ? null : id);
  const into = actions.target();
  const insertTarget = !selectedArtboard ? t("未选画板") : into && into.id !== selectedArtboard.root.id ? placeLabel(into.place) : selectedArtboard.name;
  const pickArtboard = (ab: UiArtboard) => {
    select(ab, [ab.root.id]);
    if (soloAbId) setSoloAbId(ab.id);
    focus(ab, !!soloAbId);
  };
  const soloStep = (dir: 1 | -1) => {
    if (!doc?.artboards.length) return;
    const at = doc.artboards.findIndex((ab) => ab.id === soloAbId);
    enterSoloArtboard(doc.artboards[(at + dir + doc.artboards.length) % doc.artboards.length]);
  };
  const soloIndex = soloAbId && doc ? doc.artboards.findIndex((ab) => ab.id === soloAbId) : -1;
  const totalNodes = doc ? doc.artboards.reduce((sum, ab) => sum + countNodes(ab.root), 0) : 0;

  const showFinishedRun = async (run: WorkflowRunDetail) => {
    const next = await loadState();
    tellScene();
    // Made in another document than the one that is open, or while somebody writes or drags in this one: leave them where they are.
    const made = next && !held.current && !writes() && next.projectId === run.digest?.projectId ? next.artboards.find((ab) => ab.id === run.digest?.artboardId) : undefined;
    if (next && made) {
      // What stands here now is of the document that was shown before the run ended, if there was one.
      if (next.projectId !== projectId || made.id !== selectedArtboard?.id) {
        picks.select(made, [made.root.id]);
        setTimeout(() => focus(made), 50);
      }
      mark.set(markOf(made, next.projectId));
    }
    onNotice?.(runNotice(run, t("UI 设计已更新")));
  };

  const railItems: RailEntry[] = [
    { id: "projects", icon: <FolderKanban className="i" />, label: t("界面稿"), tip: t("管理或切换多份界面稿"), active: drawer === "projects", drawer: true, onClick: () => toggleDrawer("projects") },
    { id: "artboards", icon: <Frame className="i" />, label: t("画板"), tip: t("当前套件的全部画板"), active: drawer === "artboards", drawer: true, separated: true, onClick: () => toggleDrawer("artboards") },
    { id: "layers", icon: <Layers className="i" />, label: t("图层"), tip: t("选中画板的图层树"), active: drawer === "layers", drawer: true, onClick: () => toggleDrawer("layers") },
    { id: "components", icon: <Shapes className="i" />, label: t("组件"), tip: t("这份界面稿的组件和基础部件"), active: drawer === "components", drawer: true, onClick: () => toggleDrawer("components") },
    { id: "styles", icon: <Palette className="i" />, label: t("样式"), tip: t("界面稿的颜色、数值、文字样式和字体"), active: drawer === "styles", drawer: true, onClick: () => toggleDrawer("styles") },
    { id: "texts", icon: <Languages className="i" />, label: t("文字"), tip: t("全部文字和各种语言的译文"), active: drawer === "texts", drawer: true, onClick: () => toggleDrawer("texts") },
    { id: "findings", icon: <ListChecks className="i" />, label: t("检查"), tip: t("在每种屏幕尺寸和语言下，找出看不清、点不到和走不到的地方"), active: drawer === "findings", drawer: true, onClick: () => toggleDrawer("findings") },
    { id: "examples", icon: <LayoutTemplate className="i" />, label: t("示例"), tip: t("做好的界面，可以打开或追加到当前界面稿"), active: drawer === "examples", drawer: true, separated: true, onClick: () => toggleDrawer("examples") },
  ];

  const columns = [`${layout.railW}px`, drawer ? "var(--drawer-w)" : null, "minmax(0, 1fr)", layout.inspStrip ? "44px" : "var(--insp-w)"].filter(Boolean);
  const areas = [
    `"rail ${drawer ? "drawer " : ""}stage insp"`,
    `"rail ${drawer ? "drawer " : ""}composer insp"`,
  ].join(" ");

  const save = doc && (
    saveStatus === "error" ? (
      <button type="button" className="btn btn-danger uiv-save-retry" onClick={() => void flush()}>{t("保存失败 · 重试")}</button>
    ) : (
      <span className={"uiv-save" + (saveStatus === "saved" ? "" : " is-saving")} role="status">
        {saveStatus === "saved" ? t("已保存") : t("保存中…")}
      </span>
    )
  );

  /** For everything in the workshop but the fields somebody can write in. */
  const wait = busy ? (e: SyntheticEvent) => {
    if (isTyping(e.target as HTMLElement)) return;
    e.preventDefault();
    e.stopPropagation();
  } : undefined;

  return (
    <div className="dr uiv-root" ref={rootRef} tabIndex={-1}
      onFocusCapture={() => {
        used.current = true;
        nextStep();
      }}
      onPointerDownCapture={(e) => {
        used.current = true;
        held.current = e.button === 0;
        parked.current = null;
        nextStep();
        if (!(e.target as Element).closest("input,button,select,textarea,[contenteditable=true]")) {
          rootRef.current?.focus({ preventScroll: true });
        }
      }}
      onKeyDown={(e) => {
        // Shortcuts must never leak into the adjacent scene timeline.
        if (["Delete", "ArrowLeft", "ArrowRight", " "].includes(e.key)) e.stopPropagation();
      }}
      onBlurCapture={(e) => {
        if ((e.target as Element).matches("input,textarea")) void flush(false);
      }}
    >
      <div
        ref={layout.ref}
        className="work uiv-work"
        inert={opening}
        aria-busy={busy}
        onPointerDownCapture={wait} onMouseDownCapture={wait} onClickCapture={wait} onDoubleClickCapture={wait} onContextMenuCapture={wait}
        style={{ gridTemplateColumns: columns.join(" "), gridTemplateRows: "minmax(0, 1fr) auto", gridTemplateAreas: areas }}
      >
        <Rail
          className="uiv-rail"
          label={t("UI 矢量导航")}
          items={railItems}
          collapsed={layout.railCollapsed}
          forced={layout.railForced}
          onCollapse={layout.setRailPref}
        />

        {drawer && (
          <section className="plate drawer uiv-drawer" aria-label={t("左侧面板")}>
            {drawer === "projects" && (
              <ProjectsDrawer
                projects={projects}
                busy={busy}
                creating={creating}
                onCreating={setCreating}
                form={newProject}
                side={format?.artboard.width ?? null}
                onForm={(patch) => setNewProject((cur) => ({ ...cur, ...patch }))}
                onCreate={() => void createNewProject()}
                onActivate={(id) => void activateProject(id)}
                onRename={(p) => setRenameDialog({ kind: "project", id: p.projectId, name: p.name, gameTag: p.gameTag })}
                onDuplicate={(id) => void duplicateProject(id)}
                deleting={deleting}
                onDeleting={setDeleting}
                onDelete={(id) => void deleteProject(id)}
                onMenu={openProjectMenu}
                onClose={() => setDrawer(null)}
              />
            )}
            {drawer === "artboards" && (
              <ArtboardsDrawer
                artboards={doc?.artboards ?? []}
                selectedId={selectedArtboard?.id}
                soloId={soloAbId}
                busy={busy}
                onPick={pickArtboard}
                onSolo={(ab) => (soloAbId === ab.id ? exitSoloArtboard() : enterSoloArtboard(ab))}
                onDuplicate={duplicateArtboard}
                onDelete={deleteArtboard}
                onMenu={openArtboardMenu}
                onAdd={() => void addArtboard()}
                onClose={() => setDrawer(null)}
              />
            )}
            {drawer === "layers" && (
              <LayersDrawer
                artboards={doc?.artboards ?? []}
                artboard={selectedArtboard}
                places={places ?? new Map()}
                selected={chosen}
                opened={inside}
                onSelect={(id, more) => selectedArtboard && select(selectedArtboard, !more ? [id] : chosen.includes(id) ? chosen.filter((one) => one !== id) : [...chosen.filter((one) => one !== selectedArtboard.root.id), id])}
                onDrop={actions.drop}
                onRename={(id, name) => change(subjectFor(selectedArtboard!, id)!, { name: name.trim() || null })}
                onHide={(id, hidden) => change(subjectFor(selectedArtboard!, id)!, { hidden: hidden || null })}
                onMenu={(e, id) => openNodeMenu(e, selectedArtboard!, id)}
                onArtboard={(id) => {
                  const ab = doc?.artboards.find((a) => a.id === id);
                  if (ab) pickArtboard(ab);
                }}
                onClose={() => setDrawer(null)}
              />
            )}
            {drawer === "components" && (
              <ComponentsDrawer document={doc} icons={format?.icons ?? {}} picture={picture} sample={(id) => { const found = instanceOf(id); return found ? placed(found.ab).get(found.id)!.node : undefined; }} uses={usesOf} opened={inside ? places?.get(inside)?.component?.id : undefined} busy={busy || !into} target={insertTarget}
                onAdd={(kind) => void actions.addPart(kind)} onUse={(id) => void actions.placeComponent(id)} onOpen={openComponent} onRename={(id, name) => assign([{ on: "component", op: "set", componentId: id, fields: { name } }])}
                onDuplicate={(id) => void mutate([{ on: "component", op: "duplicate", componentId: id }])} onRemove={async (id) => {
                  const wrong = await attempt([{ on: "component", op: "remove", componentId: id }]);
                  return !wrong ? null : wrong.problems.length ? t("还有 {n} 处在用，先换掉再删除", { n: wrong.problems.length }) : wrong.message;
                }} onClose={() => setDrawer(null)} />
            )}
            {drawer === "texts" && doc && (
              <TextsDrawer document={doc} locale={language} refused={tableSaid} onLocale={setLocale} onAssign={assign}
                onAdd={async (name) => {
                  const wrong = await attempt([{ on: "texts", op: "set", name, value: {} }]);
                  if (!wrong) setLocale(name);
                  return wrong?.message ?? null;
                }}
                onRemove={(name) => void mutate([{ on: "texts", op: "remove", name }], t("已删除 {name}，可以撤销", { name }))} onSelect={openWording} onClose={() => setDrawer(null)} />
            )}
            {drawer === "findings" && (
              <FindingsDrawer checked={checked} running={checking} stale={!!checked && checked.revision !== doc?.revision} artboards={doc?.artboards ?? []} onRun={() => void flush().then((ok) => { if (ok) void runCheck(); })}
                onOpen={showFinding} onClose={() => setDrawer(null)} />
            )}
            {drawer === "examples" && (
              <ExamplesDrawer examples={examples} pictures={pictures} busy={busy} canAdd={!!doc} onOpen={(id) => void openExample(id)} onAdd={(id) => void addExample(id)} onClose={() => setDrawer(null)} />
            )}
            {drawer === "styles" && fields && (
              <StylesDrawer fields={fields} refused={tableSaid} onSet={(table, name, value) => assign([{ on: table, op: "set", name, value }])} attempt={attempt} onFont={addFile} failed={failed} onClose={() => setDrawer(null)} />
            )}
          </section>
        )}

        <WorkflowLayer domain="ui" onFinished={(run) => void showFinishedRun(run)}>
        <UiStage
          title={doc?.name ?? t("UI 矢量工坊")}
          meta={doc ? <>{doc.gameTag && `${doc.gameTag} · `}{t("{n} 画板", { n: doc.artboards.length })} · <span className="num">Rev {doc.revision}</span></> : null}
          save={save}
          canUndo={history.canUndo || saveStatus !== "saved"}
          canRedo={history.canRedo}
          undoTitle={history.canUndo ? t("撤销上一步 ({shortcut} · 剩余 {n} 步)", { shortcut: "Ctrl+Z", n: history.undoCount }) : t("撤销 ({shortcut})", { shortcut: "Ctrl+Z" })}
          onUndo={() => void handleUndo()}
          onRedo={() => void handleRedo()}
          onRefresh={() => void loadState()}
          onExport={(wanted) => void runExport(wanted)}
          onOpenProjects={() => setDrawer("projects")}
          busy={busy}
          onAddArtboard={() => void addArtboard()}
          onInsert={(kind) => void actions.addPart(kind)}
          canInsert={!!into}
          insertTarget={insertTarget}
          solo={soloAbId && doc ? { index: Math.max(1, soloIndex + 1), count: doc.artboards.length } : null}
          onSoloPrev={() => soloStep(-1)}
          onSoloNext={() => soloStep(1)}
          onSoloExit={exitSoloArtboard}
          onSoloEnter={() => selectedArtboard && enterSoloArtboard(selectedArtboard)}
          canSolo={!!selectedArtboard}
          zoom={zoom}
          onZoom={(next) => zoomAt(next)}
          onFit={() => {
            if (soloAbId && selectedArtboard) focus(selectedArtboard, true);
            else fit(doc);
          }}
          darkBoard={darkBoard}
          onDarkBoard={() => setDarkBoard((v) => !v)}
          stageRef={stageRef}
          panning={panning}
          loading={loading || !format}
          empty={!doc && (
            <>
              <div className="t">{t("还没有界面稿")}</div>
              <div className="uiv-row-actions">
                <button type="button" className="btn btn-secondary has-icon" onClick={() => { setCreating(true); setDrawer("projects"); }}><Plus className="i" />{t("新建")}</button>
                <button type="button" className="btn btn-quiet has-icon" onClick={() => setDrawer("examples")}><FolderOpen className="i" />{t("查看示例")}</button>
              </div>
            </>
          )}
          onStagePointerDown={handleStagePointerDown}
          onStageClick={() => { if (!edit.dragged.current) { clearSelection(); mark.set(null); } }}
          onStageDoubleClick={() => {
            if (soloAbId) exitSoloArtboard();
          }}
          onStageMenu={openCanvasMenu}
          worldTransform={`translate(${pan.x}px, ${pan.y}px) scale(${zoom})`}
          artboards={views}
          onArtboardLabelDown={startDragArtboard}
          onArtboardLabelDouble={(ab) => setRenameDialog({ kind: "artboard", id: ab.id, name: ab.name })}
          onArtboardMenu={openArtboardMenu}
          onFramePointer={(e, ab) => { if (!picking) edit.onPointerDown(e, ab); }}
          onFrameHover={hoverFrame}
          onFrameClick={clickFrame}
          onFrameDouble={doubleFrame}
          onFrameMenu={(e, ab) => {
            const hit = hitOf(e);
            openNodeMenu(e, ab, hit ? pathTo(placed(ab).get(hit)).find((place) => ab.id === selectedArtboard?.id && chosen.includes(place.id) && place.id !== ab.root.id)?.id ?? meantAt(ab, hit, e.ctrlKey || e.metaKey).id : ab.root.id);
          }}
          view={doc && selectedArtboard && (
            <>
              {Object.keys(doc.texts).length > 0 && (
                <Select className="uiv-view" label={t("画布显示的语言")} value={language ?? ""} onChange={(next) => setLocale(next || undefined)}
                  options={[{ value: "", label: t("原文") }, ...Object.keys(doc.texts).map((name) => ({ value: name, label: name }))]} />
              )}
              {!!selectedArtboard.also?.length && (
                <Select className="uiv-view" label={t("画布显示的屏幕尺寸")} value={sizeOf(selectedArtboard).join("×")} onChange={(next) => setSizes((cur) => ({ ...cur, [selectedArtboard.id]: next.split("×").map(Number) as [number, number] }))}
                  options={[[selectedArtboard.width, selectedArtboard.height], ...selectedArtboard.also].map((size) => ({ value: size.join("×"), label: size.join("×") }))} />
              )}
            </>
          )}
          showsFocus={showsFocus}
          onFocusView={() => setShowsFocus((on) => !on)}
          hint={picking ? t("点画布上的一个控件，按 {key} 取消", { key: "Esc" })
            : edit.gesture && edit.gesture.kind !== "size" && subjects.every((one) => one.own) && t("按住 {key} 拖进别的面板，按 {esc} 取消", { key: "Ctrl", esc: "Esc" })}
          onArtboardSolo={(ab) => (soloAbId === ab.id ? exitSoloArtboard() : enterSoloArtboard(ab))}
          onArtboardFocus={(ab) => focus(ab)}
          onArtboardDuplicate={duplicateArtboard}
          onArtboardDelete={deleteArtboard}
        />

        <WorkshopComposer
          className="uiv-composer"
          workshop="ui"
          ariaLabel={t("UI 矢量 AI 指令栏")}
          placeholder={t("说明这个画板要改什么，选中图层就只改那一部分…")}
          placeholderNew={t("说明需要哪些界面、玩家在上面做什么、看起来是什么感觉，也可以附上参考图…")}
          prompt={aiPrompt}
          onPrompt={setAiPrompt}
          disabled={!(doc || read)}
          waits={busy}
          context={{ projectId: doc?.projectId }}
          markContext={{
            artboardId: selectedArtboard?.id,
            artboardName: selectedArtboard?.name,
            nodeIds: changeable.length ? changeable : undefined,
          }}
          mark={mark}
          item={selectedArtboard && { id: markOf(selectedArtboard), label: selectedArtboard.name, badge: `${selectedArtboard.width}×${selectedArtboard.height}` }}
          things={changeable.map((id) => ({ key: id, label: placeLabel(places!.get(id)!), onClear: () => dropNodes([id]) }))}
          onClearThings={() => dropNodes(changeable)}
          menuGroups={[
            ...(mark.on
              ? [{
                  label: t("快捷修改当前界面"),
                  items: [
                    { label: t("理顺间距和字号"), text: t("统一当前画板的间距、对齐和字号层级，让主要信息先被看到，内容不变") },
                    { label: t("补齐控件状态"), text: t("给当前画板的控件补齐悬停、按下、获得焦点和不可用时的样子，排列不变") },
                    { label: t("适应不同屏幕"), text: t("让当前画板在更窄和更宽的屏幕上也能完整显示，外观不变") },
                  ],
                }]
              : []),
            {
              label: t("新建界面示例"),
              items: [
                { label: t("设置界面"), text: t("新增一张 1920×1080 的设置界面：上方分类，下面每行是名称加开关、滑块或选项，底部是返回和恢复默认") },
                { label: t("对话框"), text: t("新增一张对话界面：说话人的名字和头像、一段文字、两到四个可以选择的回答") },
                { label: t("物品清单"), text: t("新增一张物品清单：可以滚动的列表，每项有图标、名称和数量，右边显示选中项的详情") },
              ],
            },
          ]}
        />
        </WorkflowLayer>

        <UiInspector
          sections={sections}
          strip={layout.inspStrip}
          forced={layout.inspForced}
          onExpand={(id) => {
            if (id) sections.set(id, false);
            layout.expandInspector();
          }}
          onCollapse={layout.collapseInspector}
          doc={doc}
          artboard={selectedArtboard}
          subject={subject}
          selected={chosen}
          isRoot={isRoot}
          busy={busy}
          fields={fields}
          parts={parts}
          opened={inside ? { component: places!.get(inside)!.component!, uses: usesOf(places!.get(inside)!.component!.id) } : null}
          state={shownState}
          onState={setState}
          item={item}
          onItem={setItem}
          onItems={actions.arrange}
          locale={language}
          translate={{
            onText: (one, name, text) => assign(translated(doc!, { id: one.id, key: one.node.key, put: one.write }, name, text), { id: one.id, names: ["key"] }),
            onRename: renameKey,
            onLanguages: () => setDrawer("texts"),
          }}
          findings={subject && selectedArtboard && checked && checked.revision === doc?.revision ? findingsOn(selectedArtboard).filter((one) => one.nodes[0] === subject.id) : []}
          showsFocus={showsFocus}
          onFocusView={() => setShowsFocus((on) => !on)}
          onChange={change}
          boardSaid={boardSaid}
          onArtboard={setArtboard}
          onSelect={(id) => select(selectedArtboard!, [id])}
          onOpenComponent={(id) => openInstance(selectedArtboard!, id)}
          onLeaveComponent={leaveComponent}
          onMake={() => void actions.makeComponent()}
          onDetach={() => void actions.detach()}
          onGroup={() => void actions.group()}
          onRenameProject={() => doc && setRenameDialog({ kind: "project", id: doc.projectId, name: doc.name, gameTag: doc.gameTag })}
          onDuplicate={actions.duplicate}
          onDelete={actions.remove}
          engine={engine}
          onEngine={setEngine}
          onDeliver={() => void deliver()}
        />

        <StatusSlot slot="selection">
          {subject && selectedArtboard && (
            <span className="uiv-status">
              {t("已选 {name}", { name: isRoot ? selectedArtboard.name : placeLabel(subject.place) })}
              {" · "}{isRoot ? <span className="num">{selectedArtboard.width}×{selectedArtboard.height}</span> : kindLabel(kindOf(subject.node))}
            </span>
          )}
        </StatusSlot>
        <StatusSlot slot="counts">
          <span className="uiv-status">
            <Frame className="i" />
            {t("{n} 画板", { n: doc?.artboards.length ?? 0 })} · {t("{n} 节点", { n: totalNodes })} · <span className="num">{formatPercent(zoom * 100)}</span>
          </span>
        </StatusSlot>
      </div>

      {renameDialog && (
        <RenameDialog
          state={renameDialog}
          busy={busy}
          onChange={setRenameDialog}
          onCancel={() => setRenameDialog(null)}
          onCommit={() => void commitRenameDialog()}
        />
      )}
      {exportModal && <ExportDialog result={exportModal} onClose={() => setExportModal(null)} onError={onError} />}
      {delivering && doc && selectedArtboard && <DeliverDialog doc={doc} artboard={selectedArtboard} engine={engine} onClose={() => setDelivering(false)} />}
    </div>
  );
}
