import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
  type MutableRefObject,
  type PointerEvent as ReactPointerEvent,
} from "react";
import {
  Code2, Compass, Copy, Crosshair, Download, Edit3, Eye, FolderKanban, Frame, Layers, LayoutTemplate, Maximize2, Moon, Palette,
  Plus, Shapes, SlidersHorizontal, Sun, Trash2, Type,
} from "lucide-react";
import { openContextMenu, type ContextMenuEntry } from "./ContextMenu";
import { projectDraftKey, reportOpenItemProject } from "./projects";
import { buildMoveToProjectEntry } from "./projectMenu";
import { apiJson, post } from "./coreApi";
import { formatPercent, tc, useT } from "./i18n";
import { useUiDraft } from "./useUiDraft";
import Rail, { type RailEntry } from "./shell/Rail";
import { useSections } from "./shell/Plate";
import { useWorkshopAgent, WorkshopComposer } from "./WorkshopAgent";
import WorkflowLayer from "./workflow/WorkflowLayer";
import { StatusSlot } from "./shell/StatusLine";
import { useWorkshopLayout } from "./shell/useWorkshopLayout";
import {
  countTreeNodes, findNodeInTree, svgStringToPngDataUrl,
  type EngineFormat, type ExportFormat, type ExportResult, type QuickNodeType, type UiArtboard, type UiDocument, type UiNode,
  type UiProjectCard, type UiProjectMutationPayload, type UiStatePayload, type UiTemplateMeta, type UiThemeMeta,
} from "./uivector/model";
import VectorNode, { type VectorNodeEnv } from "./uivector/VectorNode";
import UiStage, { type ArtboardView } from "./uivector/UiStage";
import UiInspector from "./uivector/UiInspector";
import { ArtboardsDrawer, ComponentsDrawer, LayersDrawer, ProjectsDrawer, StylesDrawer, TemplatesDrawer } from "./uivector/UiDrawers";
import { ExportDialog, RenameDialog, type RenameState } from "./uivector/UiDialogs";
import "./uivector/uivector.css";

export type { UiArtboard, UiDocument, UiNode } from "./uivector/model";

export interface UiVectorControlHandle {
  reload: () => Promise<void>;
  capture: (artboardId?: string) => Promise<{
    ok: boolean;
    artboardId?: string;
    width?: number;
    height?: number;
    dataUrl?: string;
    error?: string;
  }>;
}

type DrawerId = "projects" | "artboards" | "layers" | "components" | "templates" | "styles";
const DRAWER_KEY = "asset-studio.uiv.drawer";
const ENGINE_KEY = "asset-studio.uiv.engine";

/* ============================================================================
   UI vector workshop · Darkroom (docs/design/darkroom/SPEC.md §3): a design tool in miniature. Rail and drawer for
   kits, artboards, layers, components, templates and styles; the canvas is the stage with the document header and a
   quiet tool strip; the docked inspector edits the selection. Primary action: 交付 (to the chosen engine).
   ============================================================================ */
export default function UiVectorStudio({
  onNotice,
  onError,
  controlRef,
}: {
  onNotice?: (msg: string) => void;
  onError?: (msg: string) => void;
  controlRef?: MutableRefObject<UiVectorControlHandle | null>;
}) {
  const [drawer, setDrawerState] = useState<DrawerId | null>(() => {
    try {
      const saved = localStorage.getItem(DRAWER_KEY);
      if (saved === "none") return null;
      return saved === "projects" || saved === "artboards" || saved === "layers" || saved === "components" || saved === "templates" || saved === "styles"
        ? saved
        : "layers";
    } catch {
      return "layers";
    }
  });
  const setDrawer = useCallback((next: DrawerId | null) => {
    setDrawerState(next);
    try { localStorage.setItem(DRAWER_KEY, next ?? "none"); } catch { /* private mode */ }
  }, []);
  const layout = useWorkshopLayout({ drawerOpen: !!drawer, closeDrawer: () => setDrawer(null) });
  const [engine, setEngineState] = useState<EngineFormat>(() => {
    try {
      const saved = localStorage.getItem(projectDraftKey(ENGINE_KEY));
      return saved === "unity" || saved === "godot" ? saved : "ue5";
    } catch {
      return "ue5";
    }
  });
  const setEngine = (next: EngineFormat) => {
    setEngineState(next);
    try { localStorage.setItem(projectDraftKey(ENGINE_KEY), next); } catch { /* private mode */ }
  };
  const [creating, setCreating] = useState(false);

  const t = useT();
  const [doc, setDoc] = useState<UiDocument | null>(null);
  const [projects, setProjects] = useState<UiProjectCard[]>([]);
  const [templates, setTemplates] = useState<UiTemplateMeta[]>([]);
  const [themes, setThemes] = useState<UiThemeMeta[]>([]);
  const [icons, setIcons] = useState<Record<string, string>>({});
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const rootRef = useRef<HTMLDivElement | null>(null);

  const [selectedAbId, setSelectedAbId] = useState<string | null>(null);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [soloAbId, setSoloAbId] = useState<string | null>(null);
  const [canUndo, setCanUndo] = useState(false);
  const [canRedo, setCanRedo] = useState(false);
  const [undoCount, setUndoCount] = useState(0);
  const [collapsedNodes, setCollapsedNodes] = useState<Record<string, boolean>>({});
  const [darkBoard, setDarkBoard] = useState(false);

  // New-kit form and rename dialog
  const [newProjName, setNewProjName] = useState("");
  const [newProjGameTag, setNewProjGameTag] = useState("");
  const [newProjTemplate, setNewProjTemplate] = useState("apocalypse_suite");
  const [newProjTheme, setNewProjTheme] = useState("tactical_slate");
  const [aiPrompt, setAiPrompt] = useState("");

  const [renameDialog, setRenameDialog] = useState<RenameState | null>(null);

  // Pan, Zoom & Draggable Artboard state
  const stageRef = useRef<HTMLDivElement | null>(null);
  const [zoom, setZoom] = useState(0.55);
  const [pan, setPan] = useState({ x: 40, y: 36 });
  const panDragRef = useRef<{ startX: number; startY: number; origX: number; origY: number } | null>(null);
  const [panning, setPanning] = useState(false);

  const [draggingAb, setDraggingAb] = useState<{
    id: string;
    x: number;
    y: number;
    startClientX: number;
    startClientY: number;
    origX: number;
    origY: number;
  } | null>(null);

  // Export preview
  const [exportModal, setExportModal] = useState<ExportResult | null>(null);

  const fitCanvasToDocument = useCallback((targetDoc: UiDocument | null) => {
    const el = stageRef.current;
    if (!el || !targetDoc || !targetDoc.artboards.length) return;
    const rect = el.getBoundingClientRect();
    if (rect.width < 80 || rect.height < 80) return;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const ab of targetDoc.artboards) {
      minX = Math.min(minX, ab.x);
      minY = Math.min(minY, ab.y - 30);
      maxX = Math.max(maxX, ab.x + ab.width);
      maxY = Math.max(maxY, ab.y + ab.height);
    }
    const worldW = Math.max(200, maxX - minX);
    const worldH = Math.max(200, maxY - minY);
    const pad = 48;
    const nextZoom = Math.max(
      0.22,
      Math.min(1.1, Math.min((rect.width - pad * 2) / worldW, (rect.height - pad * 2) / worldH)),
    );
    const offsetX = (rect.width - worldW * nextZoom) / 2 - minX * nextZoom;
    const offsetY = (rect.height - worldH * nextZoom) / 2 - minY * nextZoom;
    setZoom(Number(nextZoom.toFixed(3)));
    setPan({ x: Math.round(offsetX), y: Math.round(offsetY) });
  }, []);

  const focusArtboard = useCallback((ab: UiArtboard, forSolo = false) => {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width < 80 || rect.height < 80) return;
    const padX = forSolo ? 36 : 48;
    const padY = forSolo ? 68 : 56;
    const maxScale = forSolo ? 1.85 : 1.35;
    const nextZoom = Math.max(
      0.35,
      Math.min(maxScale, Math.min((rect.width - padX * 2) / ab.width, (rect.height - padY * 2) / (ab.height + 34))),
    );
    const drawX = forSolo ? 0 : ab.x;
    const drawY = forSolo ? 0 : ab.y;
    const offsetX = (rect.width - ab.width * nextZoom) / 2 - drawX * nextZoom;
    const offsetY = (rect.height - (ab.height + 28) * nextZoom) / 2 - (drawY - 12) * nextZoom - (forSolo ? 12 : 0);
    setZoom(Number(nextZoom.toFixed(3)));
    setPan({ x: Math.round(offsetX), y: Math.round(offsetY) });
  }, []);

  const zoomRef = useRef(zoom);
  zoomRef.current = zoom;
  const panRef = useRef(pan);
  panRef.current = pan;

  const zoomAtPoint = useCallback((nextZoomRaw: number, clientX?: number, clientY?: number) => {
    const el = stageRef.current;
    const prevZoom = zoomRef.current;
    const prevPan = panRef.current;
    const nextZoom = Number(Math.max(0.2, Math.min(2.2, nextZoomRaw)).toFixed(3));
    if (!el || Math.abs(nextZoom - prevZoom) < 0.0005) {
      setZoom(nextZoom);
      return;
    }
    const rect = el.getBoundingClientRect();
    const anchorX = clientX !== undefined ? clientX - rect.left : rect.width / 2;
    const anchorY = clientY !== undefined ? clientY - rect.top : rect.height / 2;
    const worldX = (anchorX - prevPan.x) / prevZoom;
    const worldY = (anchorY - prevPan.y) / prevZoom;
    const nextPanX = Math.round(anchorX - worldX * nextZoom);
    const nextPanY = Math.round(anchorY - worldY * nextZoom);
    setZoom(nextZoom);
    setPan({ x: nextPanX, y: nextPanY });
  }, []);

  // Native non-passive wheel zoom listener anchored to mouse cursor (Figma-style, never flings artboards off-screen!)
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.09 : 0.92;
      zoomAtPoint(zoomRef.current * factor, e.clientX, e.clientY);
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [zoomAtPoint]);

  const syncHist = useCallback((res: { canUndo?: boolean; canRedo?: boolean; undoCount?: number }) => {
    if (typeof res.canUndo === "boolean") setCanUndo(res.canUndo);
    if (typeof res.canRedo === "boolean") setCanRedo(res.canRedo);
    if (typeof res.undoCount === "number") setUndoCount(res.undoCount);
  }, []);

  const enterSoloArtboard = useCallback(
    (ab: UiArtboard) => {
      panDragRef.current = null;
      setPanning(false);
      setSelectedAbId(ab.id);
      setSelectedNodeId(ab.root.id);
      setSoloAbId(ab.id);
      focusArtboard(ab, true);
      requestAnimationFrame(() => focusArtboard(ab, true));
    },
    [focusArtboard],
  );

  const exitSoloArtboard = useCallback(() => {
    panDragRef.current = null;
    setPanning(false);
    setSoloAbId(null);
    fitCanvasToDocument(doc);
    requestAnimationFrame(() => fitCanvasToDocument(doc));
  }, [doc, fitCanvasToDocument]);

  const onNoticeRef = useRef(onNotice);
  onNoticeRef.current = onNotice;
  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;
  const soloAbIdRef = useRef(soloAbId);
  soloAbIdRef.current = soloAbId;

  const { flush, enqueue, status: saveStatus, version, restore } = useUiDraft<UiProjectMutationPayload>(
    doc, setDoc, (res) => {
      if (res.projects) setProjects(res.projects);
      syncHist(res);
    }, onError,
  );
  const projectId = doc?.projectId;
  const loadState = useCallback(
    async (shouldFit = false) => {
      try {
        if (!(await flush())) return;
        const loadingVersion = ++version.current;
        const res = await apiJson<UiStatePayload>("/ui/state");
        if (loadingVersion !== version.current) return;
        const nextDoc = res.document ? restore(res.document) : null;
        setDoc(nextDoc);
        setProjects(res.projects ?? []);
        syncHist(res);
        setTemplates(res.templates ?? []);
        setThemes(res.themes ?? []);
        setIcons(res.icons ?? {});
        if (nextDoc && nextDoc.artboards.length > 0) {
          setSelectedAbId((cur) =>
            cur && nextDoc.artboards.some((a) => a.id === cur)
              ? cur
              : nextDoc.artboards[0].id,
          );
          setSoloAbId((cur) =>
            cur && nextDoc.artboards.some((a) => a.id === cur) ? cur : null,
          );
        } else {
          setSelectedAbId(null);
          setSoloAbId(null);
        }
        if (shouldFit && nextDoc && !soloAbIdRef.current) {
          setTimeout(() => {
            if (!soloAbIdRef.current) fitCanvasToDocument(nextDoc);
          }, 40);
        }
        return nextDoc;
      } catch (e) {
        onErrorRef.current?.(e instanceof Error ? e.message : t("加载 UI 矢量工程失败"));
        return null;
      } finally {
        setLoading(false);
      }
    },
    [fitCanvasToDocument, syncHist, flush, version, restore, t],
  );

  const initialLoadedRef = useRef(false);
  useEffect(() => {
    if (initialLoadedRef.current) return;
    initialLoadedRef.current = true;
    void loadState(true);
  }, [loadState]);

  useEffect(() => {
    const activeCard = projects.find((p) => p.projectId === doc?.projectId);
    reportOpenItemProject(activeCard?.studioProjectId ?? null);
  }, [doc?.projectId, projects]);

  useEffect(() => {
    const onExternalUi = () => {
      void loadState(false);
    };
    window.addEventListener("studio-ui-changed", onExternalUi);
    window.addEventListener("studio-project-changed", onExternalUi);
    window.addEventListener("studio-project-items-changed", onExternalUi);
    return () => {
      window.removeEventListener("studio-ui-changed", onExternalUi);
      window.removeEventListener("studio-project-changed", onExternalUi);
      window.removeEventListener("studio-project-items-changed", onExternalUi);
    };
  }, [loadState]);

  const lastFittedProjectIdRef = useRef<string | null>(null);
  useEffect(() => {
    if (!doc?.projectId || lastFittedProjectIdRef.current === doc.projectId) return;
    lastFittedProjectIdRef.current = doc.projectId;
    const timer = setTimeout(() => {
      if (!soloAbIdRef.current) fitCanvasToDocument(doc);
    }, 100);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [doc?.projectId]);

  const mutate = useCallback(
    async (operations: Array<Record<string, unknown>>, toast?: string) => {
      if (!toast && operations.length === 1 && enqueue(operations[0])) return doc;
      setBusy(true);
      try {
        if (!(await flush())) return null;
        version.current++;
        const res = await apiJson<UiProjectMutationPayload>(
          "/ui/mutate",
          post({ operations, projectId: doc?.projectId }),
        );
        setDoc(res.document);
        if (res.projects) setProjects(res.projects);
        syncHist(res);
        setSelectedAbId((cur) =>
          cur && res.document.artboards.some((a) => a.id === cur)
            ? cur
            : res.document.artboards[0]?.id ?? null,
        );
        setSoloAbId((cur) =>
          cur && res.document.artboards.some((a) => a.id === cur) ? cur : null,
        );
        if (toast) onNotice?.(toast);
        return res.document;
      } catch (e) {
        onError?.(e instanceof Error ? e.message : t("UI 节点更新失败"));
        return null;
      } finally {
        setBusy(false);
      }
    },
    [doc?.projectId, enqueue, flush, version, onError, onNotice, syncHist, t],
  );

  const handleUndo = useCallback(async () => {
    if ((!canUndo && saveStatus === "saved") || busy) return;
    setBusy(true);
    try {
      if (!(await flush())) return;
      version.current++;
      const res = await apiJson<UiProjectMutationPayload>("/ui/undo", post({ projectId }));
      setDoc(res.document);
      if (res.projects) setProjects(res.projects);
      syncHist(res);
      setSoloAbId((cur) =>
        cur && res.document.artboards.some((a) => a.id === cur) ? cur : null,
      );
      onNotice?.(t("已撤销上一步 UI 修改"));
    } catch (e) {
      onError?.(e instanceof Error ? e.message : t("无法撤销"));
    } finally {
      setBusy(false);
    }
  }, [projectId, busy, canUndo, saveStatus, onError, onNotice, syncHist, t]);

  const handleRedo = useCallback(async () => {
    if (!canRedo || busy) return;
    setBusy(true);
    try {
      if (!(await flush())) return;
      version.current++;
      const res = await apiJson<UiProjectMutationPayload>("/ui/redo", post({ projectId }));
      setDoc(res.document);
      if (res.projects) setProjects(res.projects);
      syncHist(res);
      setSoloAbId((cur) =>
        cur && res.document.artboards.some((a) => a.id === cur) ? cur : null,
      );
      onNotice?.(t("已重做 UI 修改"));
    } catch (e) {
      onError?.(e instanceof Error ? e.message : t("无法重做"));
    } finally {
      setBusy(false);
    }
  }, [projectId, busy, canRedo, onError, onNotice, syncHist, t]);

  /* ---------- Multi-Game UI Project CRUD ---------- */
  const createNewProject = useCallback(async () => {
    const name = newProjName.trim() || t("新游戏 UI 套件");
    const gameTag = newProjGameTag.trim() || t("未分类游戏");
    setBusy(true);
    try {
      if (!(await flush())) return;
      version.current++;
      const res = await apiJson<UiProjectMutationPayload>(
        "/ui/projects",
        post({
          name,
          gameTag,
          templateId: newProjTemplate,
          themeId: newProjTheme,
        }),
      );
      setDoc(res.document);
      setProjects(res.projects ?? []);
      setSelectedNodeId(null);
      setSoloAbId(null);
      setSelectedAbId(res.document.artboards[0]?.id ?? null);
      setCreating(false);
      setNewProjName("");
      setNewProjGameTag("");
      setTimeout(() => fitCanvasToDocument(res.document), 40);
      onNotice?.(t("已新建并收纳 UI 套件「{name}」({tag})", { name: res.document.name, tag: gameTag }));
    } catch (e) {
      onError?.(e instanceof Error ? e.message : t("创建界面稿失败"));
    } finally {
      setBusy(false);
    }
  }, [fitCanvasToDocument, newProjGameTag, newProjName, newProjTemplate, newProjTheme, onError, onNotice, t]);

  const activateProject = useCallback(
    async (projectId: string) => {
      setBusy(true);
      try {
        if (!(await flush())) return;
        version.current++;
        const res = await apiJson<UiProjectMutationPayload>(
          `/ui/projects/${encodeURIComponent(projectId)}/activate`,
          post({}),
        );
        setDoc(restore(res.document));
        setProjects(res.projects ?? []);
        syncHist(res);
        setSelectedNodeId(null);
        setSoloAbId(null);
        setSelectedAbId(res.document.artboards[0]?.id ?? null);
        setTimeout(() => fitCanvasToDocument(res.document), 40);
        onNotice?.(t("已切换至「{name}」", { name: res.document.name }));
      } catch (e) {
        onError?.(e instanceof Error ? e.message : t("切换 UI 套件失败"));
      } finally {
        setBusy(false);
      }
    },
    [fitCanvasToDocument, onError, onNotice, restore, t],
  );

  const duplicateProject = useCallback(
    async (projectId: string) => {
      setBusy(true);
      try {
        if (!(await flush())) return;
        version.current++;
        const res = await apiJson<UiProjectMutationPayload>(
          `/ui/projects/${encodeURIComponent(projectId)}/duplicate`,
          post({}),
        );
        setDoc(res.document);
        setProjects(res.projects ?? []);
        setSelectedNodeId(null);
        setSoloAbId(null);
        setSelectedAbId(res.document.artboards[0]?.id ?? null);
        onNotice?.(t("已复制 UI 套件：{name}", { name: res.document.name }));
      } catch (e) {
        onError?.(e instanceof Error ? e.message : t("复制 UI 套件失败"));
      } finally {
        setBusy(false);
      }
    },
    [onError, onNotice, t],
  );

  const deleteProject = useCallback(
    async (projectId: string) => {
      setBusy(true);
      try {
        if (!(await flush())) return;
        version.current++;
        const res = await apiJson<UiProjectMutationPayload>(
          `/ui/projects/${encodeURIComponent(projectId)}`,
          { method: "DELETE" },
        );
        setDoc(restore(res.document));
        setProjects(res.projects ?? []);
        setSelectedNodeId(null);
        setSoloAbId(null);
        setSelectedAbId(res.document.artboards[0]?.id ?? null);
        setTimeout(() => fitCanvasToDocument(res.document), 40);
        onNotice?.(t("已删除 UI 套件"));
      } catch (e) {
        onError?.(e instanceof Error ? e.message : t("删除失败"));
      } finally {
        setBusy(false);
      }
    },
    [fitCanvasToDocument, onError, onNotice, restore, t],
  );

  const commitRenameDialog = useCallback(async () => {
    if (!renameDialog) return;
    if (renameDialog.kind === "project") {
      setBusy(true);
      try {
        if (!(await flush())) return;
        version.current++;
        const res = await apiJson<UiProjectMutationPayload>(
          `/ui/projects/${encodeURIComponent(renameDialog.id)}`,
          {
            method: "PATCH",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({
              name: renameDialog.name.trim(),
              gameTag: renameDialog.gameTag.trim(),
            }),
          },
        );
        if (doc?.projectId === renameDialog.id) setDoc(res.document);
        setProjects(res.projects ?? []);
        onNotice?.(t("已更新界面稿名称与游戏标签"));
      } catch (e) {
        onError?.(e instanceof Error ? e.message : t("重命名失败"));
      } finally {
        setBusy(false);
        setRenameDialog(null);
      }
    } else {
      await mutate(
        [{ op: "update_artboard", artboardId: renameDialog.id, name: renameDialog.name.trim() || t("未命名画板") }],
        t("已重命名画板"),
      );
      setRenameDialog(null);
    }
  }, [doc?.projectId, mutate, onError, onNotice, renameDialog, t]);

  const insertOrReplaceTemplate = useCallback(
    async (templateId: string, mode: "append" | "replace") => {
      setBusy(true);
      try {
        if (!(await flush())) return;
        version.current++;
        const res = await apiJson<UiProjectMutationPayload>(
          "/ui/template",
          post({ templateId, themeId: doc?.themeId, mode }),
        );
        setDoc(res.document);
        setProjects(res.projects ?? []);
        syncHist(res);
        setSelectedNodeId(null);
        setSoloAbId(null);
        const tplName = tc(templates.find((t) => t.id === templateId)?.name) || templateId;
        if (mode === "append" && res.addedArtboardIds?.length) {
          const newAb = res.document.artboards.find((a) => a.id === res.addedArtboardIds?.[0]);
          if (newAb) {
            setSelectedAbId(newAb.id);
            setTimeout(() => focusArtboard(newAb), 40);
          }
          onNotice?.(t("已向当前界面稿追加画板：{name}", { name: tplName }));
        } else {
          setSelectedAbId(res.document.artboards[0]?.id ?? null);
          setTimeout(() => fitCanvasToDocument(res.document), 40);
          onNotice?.(t("已整套替换为模板：{name}", { name: tplName }));
        }
      } catch (e) {
        onError?.(e instanceof Error ? e.message : t("模板操作失败"));
      } finally {
        setBusy(false);
      }
    },
    [doc?.themeId, fitCanvasToDocument, focusArtboard, onError, onNotice, templates, t],
  );

  const applyTheme = useCallback(
    async (themeId: string) => {
      setBusy(true);
      try {
        if (!(await flush())) return;
        version.current++;
        const res = await apiJson<UiProjectMutationPayload>(
          "/ui/theme",
          post({ themeId }),
        );
        setDoc(res.document);
        setProjects(res.projects ?? []);
        syncHist(res);
        onNotice?.(t("已同步全部画板 Design Tokens 主题"));
      } catch (e) {
        onError?.(e instanceof Error ? e.message : t("主题切换失败"));
      } finally {
        setBusy(false);
      }
    },
    [onError, onNotice, t],
  );

  const runExport = useCallback(
    async (format: ExportFormat, targetAbId?: string) => {
      setBusy(true);
      try {
        if (!(await flush())) return;
        version.current++;
        const res = await apiJson<ExportResult>(
          "/ui/export",
          post({ format, projectId: doc?.projectId, artboardId: targetAbId ?? selectedAbId ?? undefined }),
        );
        setExportModal(res);
        onNotice?.(res.files ? t("已打包 {n} 个文件，解压后请保留同一目录", { n: res.files.length }) : t("已导出 {name}", { name: res.filename }));
      } catch (e) {
        onError?.(e instanceof Error ? e.message : t("导出失败"));
      } finally {
        setBusy(false);
      }
    },
    [doc?.projectId, onError, onNotice, selectedAbId, t],
  );

  // Expose MCP live reload & screenshot capture handle
  useEffect(() => {
    if (!controlRef) return;
    controlRef.current = {
      reload: async () => {
        await loadState(false);
      },
      capture: async (artboardId?: string) => {
        try {
          if (!(await flush())) throw new Error(t("请先重试保存当前修改"));
          const targetAbId = artboardId || selectedAbId || doc?.artboards[0]?.id;
          const res = await apiJson<ExportResult>(
            "/ui/export",
            post({ format: "svg", projectId: doc?.projectId, artboardId: targetAbId }),
          );
          const ab =
            doc?.artboards.find((a) => a.id === targetAbId) ?? doc?.artboards[0];
          const w = ab?.width ?? 960;
          const h = ab?.height ?? 540;
          const dataUrl = await svgStringToPngDataUrl(res.content, w, h);
          return { ok: true, artboardId: targetAbId, width: w, height: h, dataUrl };
        } catch (e) {
          return {
            ok: false,
            error: e instanceof Error ? e.message : t("UI 截图失败"),
          };
        }
      },
    };
    return () => {
      controlRef.current = null;
    };
  }, [controlRef, doc, flush, loadState, selectedAbId, t]);

  const selectedArtboard = useMemo(() => {
    if (!doc) return null;
    return doc.artboards.find((a) => a.id === selectedAbId) ?? doc.artboards[0] ?? null;
  }, [doc, selectedAbId]);

  const selectedNode = useMemo(() =>
    selectedArtboard && selectedNodeId ? findNodeInTree(selectedArtboard.root, selectedNodeId) : null,
    [selectedArtboard, selectedNodeId],
  );

  useEffect(() => {
    if (selectedNodeId && !selectedNode) setSelectedNodeId(null);
  }, [selectedNodeId, selectedNode]);

  // Refit when opening or resizing the scene split, without resetting a manual zoom on edits.
  const docRef = useRef(doc);
  docRef.current = doc;
  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;
    let frame = 0;
    const resize = new ResizeObserver(() => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        const solo = docRef.current?.artboards.find((ab) => ab.id === soloAbIdRef.current);
        if (solo) focusArtboard(solo, true);
        else fitCanvasToDocument(docRef.current);
      });
    });
    resize.observe(stage);
    return () => { resize.disconnect(); cancelAnimationFrame(frame); };
  }, [fitCanvasToDocument, focusArtboard]);

  const deleteArtboard = useCallback(
    (ab: UiArtboard) => {
      if (selectedNodeId && findNodeInTree(ab.root, selectedNodeId)) {
        setSelectedNodeId(null);
      }
      void mutate([{ op: "delete_artboard", artboardId: ab.id }], t("已删除画板「{name}」", { name: ab.name }));
    },
    [mutate, selectedNodeId, t],
  );

  // Keyboard shortcuts: Ctrl/Cmd+Z (Undo), Ctrl/Cmd+Shift+Z / Ctrl+Y (Redo), Esc (Exit Solo), Delete (Remove)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (!target || !rootRef.current?.contains(target) || e.defaultPrevented || e.isComposing) return;
      if (e.key === "Escape" && (exportModal || renameDialog || layout.inspForced)) {
        e.preventDefault();
        e.stopPropagation();
        if (exportModal) setExportModal(null);
        else if (renameDialog) setRenameDialog(null);
        else layout.collapseInspector();
        return;
      }
      if (exportModal || renameDialog || busy) return;
      const inInput = Boolean(
        target &&
          (target.tagName === "INPUT" ||
            target.tagName === "TEXTAREA" ||
            target.tagName === "SELECT" ||
            target.isContentEditable),
      );

      if ((e.ctrlKey || e.metaKey) && !inInput) {
        const k = e.key.toLowerCase();
        if (k === "z") {
          e.preventDefault();
          e.stopPropagation();
          if (e.shiftKey) void handleRedo();
          else void handleUndo();
          return;
        }
        if (k === "y") {
          e.preventDefault();
          e.stopPropagation();
          void handleRedo();
          return;
        }
      }

      if (e.key === "Escape" && !inInput) {
        if (soloAbId) {
          exitSoloArtboard();
          return;
        }
      }

      if ((e.key !== "Delete" && e.key !== "Backspace") || inInput) return;
      if (!doc || !selectedNodeId || !selectedNode) return;
      e.stopPropagation();
      const owningAb = doc.artboards.find((a) => a.root.id === selectedNodeId);
      if (owningAb) {
        e.preventDefault();
        deleteArtboard(owningAb);
      } else {
        e.preventDefault();
        const delId = selectedNodeId;
        setSelectedNodeId(null);
        void mutate([{ op: "delete_node", nodeId: delId }], t("已删除选中节点"));
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [busy, exportModal, renameDialog, layout, selectedNode, deleteArtboard, doc, exitSoloArtboard, handleRedo, handleUndo, mutate, selectedNodeId, soloAbId, t]);

  // Quick Add Element Helper
  const quickAddNode = useCallback(
    (
      nodeType: QuickNodeType,
      explicitParentId?: string,
    ) => {
      const parentId =
        explicitParentId ||
        (selectedNode && selectedNode.type === "frame"
          ? selectedNode.id
          : selectedArtboard?.root.id);
      if (!parentId) return;
      let node: Record<string, unknown>;
      if (nodeType === "text") {
        node = { type: "text", name: t("新文本"), text: t("战术提示文本"), fontSize: 13, fontWeight: 600, color: "$text" };
      } else if (nodeType === "progress") {
        node = { type: "progress", name: t("护盾条"), label: t("护盾"), value: 75, max: 100, fill: "$info", height: 10, showText: true, width: 180 };
      } else if (nodeType === "radial") {
        node = {
          type: "radial",
          name: t("快捷轮盘"),
          size: 220,
          innerRadius: 42,
          outerRadius: 98,
          centerTitle: t("轮盘"),
          centerSubtitle: t("6 扇区"),
          activeIndex: 0,
          slices: [
            { label: t("武器"), icon: "rifle" },
            { label: t("手雷"), icon: "grenade" },
            { label: t("医疗"), icon: "medkit" },
            { label: t("工具"), icon: "hammer" },
            { label: t("蓝图"), icon: "blueprint" },
            { label: t("护盾"), icon: "shield" },
          ],
        };
      } else if (nodeType === "slot_grid") {
        node = {
          type: "slot_grid",
          name: t("快捷槽网格"),
          columns: 4,
          rows: 1,
          slotSize: 54,
          gap: 6,
          cells: [
            { index: 0, label: t("步枪"), icon: "rifle", active: true },
            { index: 1, label: t("医疗"), icon: "medkit", qty: 2 },
          ],
        };
      } else if (nodeType === "path") {
        node = { type: "path", name: t("矢量图标"), icon: "shield", size: 24, fill: "$accent" };
      } else {
        node = {
          type: "frame",
          name: t("毛玻璃卡片"),
          layout: "vertical",
          padding: 12,
          gap: 6,
          fill: "$surface",
          stroke: "$border",
          strokeWidth: 1,
          radius: "$radiusMd",
          children: [{ type: "text", name: t("标题"), text: t("新面板容器"), fontSize: 12, fontWeight: 700, color: "$accent" }],
        };
      }
      void mutate([{ op: "add_node", parentId, node }], t("已添加 {name}", { name: String(node.name) }));
    },
    [mutate, selectedArtboard?.root.id, selectedNode, t],
  );

  /* ---------- Artboard Dragging on Infinite Canvas ---------- */
  const startDragArtboard = (e: ReactPointerEvent, ab: UiArtboard) => {
    if (e.button !== 0) return;
    e.stopPropagation();
    setSelectedAbId(ab.id);
    setSelectedNodeId(ab.root.id);
    setDraggingAb({
      id: ab.id,
      x: ab.x,
      y: ab.y,
      startClientX: e.clientX,
      startClientY: e.clientY,
      origX: ab.x,
      origY: ab.y,
    });
  };

  useEffect(() => {
    if (!draggingAb) return;
    let latestX = draggingAb.x;
    let latestY = draggingAb.y;
    const onMove = (e: PointerEvent) => {
      const dx = (e.clientX - draggingAb.startClientX) / zoom;
      const dy = (e.clientY - draggingAb.startClientY) / zoom;
      latestX = Math.round(draggingAb.origX + dx);
      latestY = Math.round(draggingAb.origY + dy);
      setDraggingAb((cur) => (cur ? { ...cur, x: latestX, y: latestY } : null));
    };
    const onUp = () => {
      const moved = Math.abs(latestX - draggingAb.origX) > 2 || Math.abs(latestY - draggingAb.origY) > 2;
      const abId = draggingAb.id;
      setDraggingAb(null);
      if (moved) {
        void mutate([{ op: "update_artboard", artboardId: abId, x: latestX, y: latestY }]);
      }
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [draggingAb?.id, draggingAb?.startClientX, draggingAb?.startClientY, draggingAb?.origX, draggingAb?.origY, mutate, zoom]);

  /* ---------- Native Right-Click Context Menus ---------- */
  const openArtboardMenu = (e: ReactMouseEvent, ab: UiArtboard) => {
    setSelectedAbId(ab.id);
    setSelectedNodeId(ab.root.id);
    openContextMenu(e, [
      { type: "header", label: t("画板 · {name}", { name: ab.name }) },
      soloAbId === ab.id
        ? { label: t("退出单画板，返回全览"), icon: <Maximize2 size={13} />, shortcut: "Esc", onClick: exitSoloArtboard }
        : { label: t("单独查看此画板"), icon: <Eye size={13} />, onClick: () => enterSoloArtboard(ab) },
      { label: t("居中聚焦此画板"), icon: <Crosshair size={13} />, onClick: () => focusArtboard(ab) },
      { label: t("重命名画板"), icon: <Edit3 size={13} />, onClick: () => setRenameDialog({ kind: "artboard", id: ab.id, name: ab.name }) },
      { label: t("复制画板"), icon: <Copy size={13} />, onClick: () => void mutate([{ op: "duplicate_artboard", artboardId: ab.id }], t("已复制画板「{name}」", { name: ab.name })) },
      { type: "divider" },
      { label: t("添加毛玻璃面板"), icon: <Frame size={13} />, onClick: () => quickAddNode("frame", ab.root.id) },
      { label: t("添加矢量文本"), icon: <Type size={13} />, onClick: () => quickAddNode("text", ab.root.id) },
      { label: t("添加 6 扇区轮盘"), icon: <Compass size={13} />, onClick: () => quickAddNode("radial", ab.root.id) },
      { type: "divider" },
      { label: t("导出此画板 SVG"), icon: <Download size={13} />, onClick: () => void runExport("svg", ab.id) },
      { label: t("导出 UE5 UMG 脚本"), icon: <Code2 size={13} />, onClick: () => void runExport("ue5", ab.id) },
      { label: t("导出 Unity UXML"), icon: <Code2 size={13} />, onClick: () => void runExport("unity", ab.id) },
      { type: "divider" },
      { label: t("删除画板"), icon: <Trash2 size={13} />, shortcut: "Del", danger: true, onClick: () => deleteArtboard(ab) },
    ]);
  };

  const openNodeMenu = (e: ReactMouseEvent, node: UiNode, ab: UiArtboard) => {
    if (node.id === ab.root.id) {
      openArtboardMenu(e, ab);
      return;
    }
    setSelectedAbId(ab.id);
    setSelectedNodeId(node.id);
    const items: ContextMenuEntry[] = [
      { type: "header", label: `${node.type.toUpperCase()} · ${node.name || node.id}` },
      { label: t("复制节点"), icon: <Copy size={13} />, onClick: () => void mutate([{ op: "duplicate_node", nodeId: node.id }], t("已复制节点")) },
      ...(node.type === "frame"
        ? ([
            { type: "divider" },
            { label: t("向内添加文本"), icon: <Type size={13} />, onClick: () => quickAddNode("text", node.id) },
            { label: t("向内添加面板"), icon: <Frame size={13} />, onClick: () => quickAddNode("frame", node.id) },
            { label: t("向内添加进度条"), icon: <SlidersHorizontal size={13} />, onClick: () => quickAddNode("progress", node.id) },
          ] as ContextMenuEntry[])
        : []),
      { type: "divider" },
      {
        label: t("删除此节点"),
        icon: <Trash2 size={13} />,
        shortcut: "Del",
        danger: true,
        onClick: () => {
          setSelectedNodeId(null);
          void mutate([{ op: "delete_node", nodeId: node.id }], t("已删除节点"));
        },
      },
      { label: t("删除所属画板「{name}」", { name: ab.name }), icon: <Trash2 size={13} />, danger: true, onClick: () => deleteArtboard(ab) },
    ];
    openContextMenu(e, items);
  };

  const openCanvasMenu = (e: ReactMouseEvent) => {
    const rect = stageRef.current?.getBoundingClientRect();
    const wx = rect ? Math.round((e.clientX - rect.left - pan.x) / zoom) : 0;
    const wy = rect ? Math.round((e.clientY - rect.top - pan.y) / zoom) : 0;
    openContextMenu(e, [
      { type: "header", label: t("无限矢量画布") },
      {
        label: t("在此处新建 16:9 空白画板"),
        icon: <Plus size={13} />,
        onClick: () =>
          void mutate(
            [{ op: "create_artboard", name: t("画板 {index}", { index: String((doc?.artboards.length ?? 0) + 1) }), x: wx, y: wy, width: 960, height: 540 }],
            t("已在光标处新建 16:9 画板"),
          ),
      },
      { label: t("缩放适配全部画板"), icon: <Maximize2 size={13} />, onClick: () => fitCanvasToDocument(doc) },
      { label: darkBoard ? t("切换浅灰矢量画布") : t("切换深黑矢量画布"), icon: darkBoard ? <Sun size={13} /> : <Moon size={13} />, onClick: () => setDarkBoard((v) => !v) },
    ]);
  };

  const openProjectMenu = (e: ReactMouseEvent, proj: UiProjectCard) => {
    const moveEntry = buildMoveToProjectEntry("ui_doc", [proj.projectId], proj.studioProjectId, {
      onMoved: (projName, count) => {
        void loadState(false);
        onNotice?.(t("已将 {n} 项移动到「{project}」", { n: count, project: projName }));
      },
      onError,
    });
    openContextMenu(e, [
      { type: "header", label: `${proj.gameTag} · ${proj.name}` },
      { label: t("切换到此界面稿"), icon: <FolderKanban size={13} />, disabled: proj.active, onClick: () => void activateProject(proj.projectId) },
      { label: t("重命名 / 修改游戏标签"), icon: <Edit3 size={13} />, onClick: () => setRenameDialog({ kind: "project", id: proj.projectId, name: proj.name, gameTag: proj.gameTag }) },
      { label: t("复制为新游戏套件"), icon: <Copy size={13} />, onClick: () => void duplicateProject(proj.projectId) },
      ...(moveEntry ? [{ type: "divider" as const }, moveEntry] : []),
      { type: "divider" },
      { label: t("删除此界面稿"), icon: <Trash2 size={13} />, danger: true, disabled: projects.length <= 1, onClick: () => void deleteProject(proj.projectId) },
    ]);
  };

  // Canvas Panning
  const handleStagePointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.button === 2) return;
    const target = e.target as HTMLElement;
    if (
      target.closest(".uiv-ab-frame") ||
      target.closest(".uiv-node") ||
      target.closest(".uiv-ab-head")
    ) {
      if (e.button !== 1) return;
    }
    e.preventDefault();
    panDragRef.current = { startX: e.clientX, startY: e.clientY, origX: pan.x, origY: pan.y };
    setPanning(true);
  };

  useEffect(() => {
    if (!panning) return;
    const onMove = (e: PointerEvent) => {
      const d = panDragRef.current;
      if (!d) return;
      setPan({ x: d.origX + (e.clientX - d.startX), y: d.origY + (e.clientY - d.startY) });
    };
    const onUp = () => {
      panDragRef.current = null;
      setPanning(false);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [panning]);

  /* ---------- layout and derived values ---------- */
  const sections = useSections("uivector", { keys: true });
  const isSelectedRoot = Boolean(selectedArtboard && selectedNode && selectedNode.id === selectedArtboard.root.id);
  const toggleDrawer = (id: DrawerId) => setDrawer(drawer === id ? null : id);
  const insertTarget = selectedNode && selectedNode.type === "frame"
    ? (isSelectedRoot ? selectedArtboard?.name : selectedNode.name || selectedNode.id) ?? ""
    : selectedArtboard?.name ?? t("未选画板");
  const addBlankArtboard = async () => {
    const nextDoc = await mutate(
      [{ op: "create_artboard", name: t("画板 {index}", { index: String((doc?.artboards.length ?? 0) + 1) }), width: 960, height: 540 }],
      t("已新建 16:9 空白画板"),
    );
    const newest = nextDoc?.artboards[nextDoc.artboards.length - 1];
    if (newest) {
      setSoloAbId(null);
      setSelectedAbId(newest.id);
      setSelectedNodeId(newest.root.id);
      setTimeout(() => focusArtboard(newest), 40);
    }
  };
  const pickArtboard = (ab: UiArtboard) => {
    setSelectedAbId(ab.id);
    setSelectedNodeId(ab.root.id);
    if (soloAbId) {
      setSoloAbId(ab.id);
      focusArtboard(ab, true);
    } else {
      focusArtboard(ab, false);
    }
  };
  const soloStep = (dir: 1 | -1) => {
    if (!doc || !doc.artboards.length) return;
    const idx = doc.artboards.findIndex((a) => a.id === soloAbId);
    const next = doc.artboards[(idx + dir + doc.artboards.length) % doc.artboards.length];
    if (next) enterSoloArtboard(next);
  };

  const env = (ab: UiArtboard): VectorNodeEnv => ({
    ab,
    tokens: doc?.tokens ?? {},
    icons,
    selectedNodeId,
    onSelect: (owner, node) => {
      setSelectedAbId(owner.id);
      setSelectedNodeId(node.id);
    },
    onMenu: openNodeMenu,
    onPickSlice: (owner, node, idx) => {
      setSelectedAbId(owner.id);
      setSelectedNodeId(node.id);
      void mutate([{ op: "update_node", nodeId: node.id, patch: { activeIndex: idx } }]);
    },
  });
  const views: ArtboardView[] = !doc
    ? []
    : (soloAbId ? doc.artboards.filter((a) => a.id === soloAbId) : doc.artboards).map((ab) => {
        const isSolo = soloAbId === ab.id;
        return {
          ab,
          x: isSolo ? 0 : draggingAb?.id === ab.id ? draggingAb.x : ab.x,
          y: isSolo ? 0 : draggingAb?.id === ab.id ? draggingAb.y : ab.y,
          selected: selectedAbId === ab.id,
          solo: isSolo,
          content: <VectorNode node={ab.root} env={env(ab)} />,
        };
      });
  const soloIndex = soloAbId && doc ? doc.artboards.findIndex((a) => a.id === soloAbId) : -1;
  const totalNodes = doc ? doc.artboards.reduce((sum, ab) => sum + countTreeNodes(ab.root), 0) : 0;

  const uiBeforeTurnRef = useRef<{ projectId: string | null; artboardIds: Set<string> }>({
    projectId: null,
    artboardIds: new Set(),
  });

  useEffect(() => {
    const onUiChanged = () => void loadState(false);
    window.addEventListener("studio-ui-changed", onUiChanged);
    return () => window.removeEventListener("studio-ui-changed", onUiChanged);
  }, [loadState]);

  const uiAgent = useWorkshopAgent({
    scope: "ui",
    onCompleted: async (turn) => {
      const nextDoc = await loadState(false);
      if (nextDoc && nextDoc.artboards.length > 0) {
        const before = uiBeforeTurnRef.current;
        const added = nextDoc.artboards.find((a) => !before.artboardIds.has(a.id));
        if (added) {
          setSelectedAbId(added.id);
          setSelectedNodeId(added.root.id);
          setTimeout(() => focusArtboard(added), 50);
        } else if (before.projectId && nextDoc.projectId !== before.projectId) {
          setSelectedAbId(nextDoc.artboards[0].id);
          setSelectedNodeId(nextDoc.artboards[0].root.id);
          setTimeout(() => fitCanvasToDocument(nextDoc), 50);
        }
      }
      const firstLine = (turn.reply || "").replace(/[#*`]/g, "").split(/\r?\n/).find((l) => l.trim())?.trim() || "";
      onNotice?.(firstLine ? firstLine.slice(0, 72) : t("UI 设计已更新"));
    },
    onError,
  });

  const railItems: RailEntry[] = [
    { id: "projects", icon: <FolderKanban className="i" />, label: t("界面稿"), tip: t("管理或切换多份界面稿"), active: drawer === "projects", drawer: true, onClick: () => toggleDrawer("projects") },
    { id: "artboards", icon: <Frame className="i" />, label: t("画板"), tip: t("当前套件的全部画板"), active: drawer === "artboards", drawer: true, separated: true, onClick: () => toggleDrawer("artboards") },
    { id: "layers", icon: <Layers className="i" />, label: t("图层"), tip: t("选中画板的图层树"), active: drawer === "layers", drawer: true, onClick: () => toggleDrawer("layers") },
    { id: "components", icon: <Shapes className="i" />, label: t("组件"), tip: t("基础矢量组件（插入当前容器）"), active: drawer === "components", drawer: true, onClick: () => toggleDrawer("components") },
    { id: "templates", icon: <LayoutTemplate className="i" />, label: t("模板"), tip: t("现成页面模板（默认追加，不覆盖）"), active: drawer === "templates", drawer: true, onClick: () => toggleDrawer("templates") },
    { id: "styles", icon: <Palette className="i" />, label: t("样式"), tip: t("全局设计系统（同步所有画板）"), active: drawer === "styles", drawer: true, onClick: () => toggleDrawer("styles") },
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

  return (
    <div className="dr uiv-root" ref={rootRef} tabIndex={-1}
      onPointerDownCapture={(e) => {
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
        inert={busy}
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
                form={{ name: newProjName, gameTag: newProjGameTag, template: newProjTemplate, theme: newProjTheme }}
                onForm={(p) => {
                  if (p.name !== undefined) setNewProjName(p.name);
                  if (p.gameTag !== undefined) setNewProjGameTag(p.gameTag);
                  if (p.template !== undefined) setNewProjTemplate(p.template);
                  if (p.theme !== undefined) setNewProjTheme(p.theme);
                }}
                templates={templates}
                themes={themes}
                onCreate={() => void createNewProject()}
                onActivate={(id) => void activateProject(id)}
                onRename={(p) => setRenameDialog({ kind: "project", id: p.projectId, name: p.name, gameTag: p.gameTag })}
                onDuplicate={(id) => void duplicateProject(id)}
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
                onDuplicate={(ab) => void mutate([{ op: "duplicate_artboard", artboardId: ab.id }], t("已复制「{name}」", { name: ab.name }))}
                onDelete={deleteArtboard}
                onMenu={openArtboardMenu}
                onAdd={() =>
                  void mutate(
                    [{ op: "create_artboard", name: t("画板 {index}", { index: String((doc?.artboards.length ?? 0) + 1) }), width: 960, height: 540 }],
                    t("已新增空白画板"),
                  )
                }
                onClose={() => setDrawer(null)}
              />
            )}
            {drawer === "layers" && (
              <LayersDrawer
                artboards={doc?.artboards ?? []}
                artboard={selectedArtboard}
                selectedNodeId={selectedNodeId}
                collapsed={collapsedNodes}
                onToggle={(id) => setCollapsedNodes((prev) => ({ ...prev, [id]: !prev[id] }))}
                onSelect={(ab, node) => {
                  setSelectedAbId(ab.id);
                  setSelectedNodeId(node.id);
                }}
                onMenu={openNodeMenu}
                onArtboard={(id) => {
                  const ab = doc?.artboards.find((a) => a.id === id);
                  if (ab) pickArtboard(ab);
                }}
                onClose={() => setDrawer(null)}
              />
            )}
            {drawer === "components" && (
              <ComponentsDrawer busy={busy} target={insertTarget} onAdd={(type) => quickAddNode(type)} onClose={() => setDrawer(null)} />
            )}
            {drawer === "templates" && (
              <TemplatesDrawer
                templates={templates}
                busy={busy}
                onAppend={(id) => void insertOrReplaceTemplate(id, "append")}
                onReplace={(id) => void insertOrReplaceTemplate(id, "replace")}
                onClose={() => setDrawer(null)}
              />
            )}
            {drawer === "styles" && (
              <StylesDrawer
                themes={themes}
                themeId={doc?.themeId}
                tokens={doc?.tokens ?? {}}
                busy={busy}
                onTheme={(id) => void applyTheme(id)}
                onToken={(k, v) => void mutate([{ op: "set_tokens", tokens: { [k]: v } }])}
                onClose={() => setDrawer(null)}
              />
            )}
          </section>
        )}

        <WorkflowLayer domain="ui" onFinished={() => void loadState(false)}>
        <UiStage
          title={doc?.name ?? t("UI 矢量工坊")}
          meta={doc ? <>{doc.gameTag || t("游戏")} · {t("{n} 画板", { n: doc.artboards.length })} · <span className="num">Rev {doc.revision}</span></> : null}
          save={save}
          canUndo={canUndo || saveStatus !== "saved"}
          canRedo={canRedo}
          undoTitle={canUndo ? t("撤销上一步 ({shortcut} · 剩余 {n} 步)", { shortcut: "Ctrl+Z", n: undoCount }) : t("撤销 ({shortcut})", { shortcut: "Ctrl+Z" })}
          onUndo={() => void handleUndo()}
          onRedo={() => void handleRedo()}
          onRefresh={() => void loadState(false)}
          onExport={(format) => void runExport(format)}
          onOpenProjects={() => setDrawer("projects")}
          busy={busy}
          onAddArtboard={() => void addBlankArtboard()}
          onInsert={(type) => quickAddNode(type)}
          insertTarget={insertTarget}
          solo={soloAbId && doc ? { index: Math.max(1, soloIndex + 1), count: doc.artboards.length } : null}
          onSoloPrev={() => soloStep(-1)}
          onSoloNext={() => soloStep(1)}
          onSoloExit={exitSoloArtboard}
          onSoloEnter={() => selectedArtboard && enterSoloArtboard(selectedArtboard)}
          canSolo={!!selectedArtboard}
          zoom={zoom}
          onZoom={(next) => zoomAtPoint(next)}
          onFit={() => {
            if (soloAbId && selectedArtboard) focusArtboard(selectedArtboard, true);
            else fitCanvasToDocument(doc);
          }}
          darkBoard={darkBoard}
          onDarkBoard={() => setDarkBoard((v) => !v)}
          stageRef={stageRef}
          panning={panning}
          loading={loading}
          onStagePointerDown={handleStagePointerDown}
          onStageClick={() => setSelectedNodeId(null)}
          onStageDoubleClick={() => {
            if (soloAbId) exitSoloArtboard();
          }}
          onStageMenu={openCanvasMenu}
          worldTransform={`translate(${pan.x}px, ${pan.y}px) scale(${zoom})`}
          artboards={views}
          onArtboardLabelDown={startDragArtboard}
          onArtboardLabelDouble={(ab) => setRenameDialog({ kind: "artboard", id: ab.id, name: ab.name })}
          onArtboardMenu={openArtboardMenu}
          onArtboardDouble={(ab) => {
            if (!soloAbId) enterSoloArtboard(ab);
          }}
          onArtboardSolo={(ab) => (soloAbId === ab.id ? exitSoloArtboard() : enterSoloArtboard(ab))}
          onArtboardFocus={(ab) => focusArtboard(ab)}
          onArtboardDuplicate={(ab) => void mutate([{ op: "duplicate_artboard", artboardId: ab.id }], t("已复制「{name}」", { name: ab.name }))}
          onArtboardDelete={deleteArtboard}
        />

        <WorkshopComposer
          className="uiv-composer"
          workshop="ui"
          ariaLabel={t("UI 矢量 AI 指令栏")}
          placeholder={t("描述新建画板/界面，或说明要修改当前画板哪里（如换配色、调布局）…")}
          placeholderNew={t("描述要全新设计的游戏 UI 画板或套件（不覆盖当前画板）…")}
          prompt={aiPrompt}
          onPrompt={setAiPrompt}
          disabled={busy}
          agent={uiAgent}
          activeTarget={
            selectedArtboard
              ? { key: selectedArtboard.id, label: selectedArtboard.name, title: selectedArtboard.name }
              : null
          }
          tags={
            selectedNode && !isSelectedRoot
              ? [{ key: "node", label: selectedNode.name || selectedNode.id, onClear: () => setSelectedNodeId(null), clearLabel: t("取消节点选择") }]
              : []
          }
          menuGroups={[
            ...(selectedArtboard
              ? [{
                  label: t("快捷修改当前界面"),
                  items: [
                    { label: t("切换暗金科幻配色"), text: t("把当前界面的 Design Tokens 与配色统一调整为暗黑鎏金科幻风格，提高主信息对比度") },
                    { label: t("优化排版与间距层次"), text: t("优化当前画板的 Auto-Layout 间距、对齐与字号层级，让信息主次更清晰") },
                    { label: t("补齐状态与交互细节"), text: t("为当前画板补齐按钮高亮、冷却遮罩和数值标签等交互细节") },
                  ],
                }]
              : []),
            {
              label: t("新建界面示例"),
              items: [
                { label: t("科幻战术 HUD"), text: t("新增一块 1920x1080 科幻战术 HUD 画板，含血条护盾、右上角小地图和底部 4 槽技能栏") },
                { label: t("RPG 背包属性面板"), text: t("新增一块 RPG 装备背包与角色属性面板，左侧装备槽与数值、右侧物品网格与详情卡片") },
                { label: t("胜利结算弹窗"), text: t("设计一张竞技场胜利结算弹窗，含战绩评分、掉落奖励图标与再来一局按钮") },
              ],
            },
          ]}
          onSubmit={(detached) => {
            const text = aiPrompt.trim();
            if ((!text && uiAgent.attachments.length === 0) || busy || uiAgent.busy) return;
            setAiPrompt("");
            uiBeforeTurnRef.current = {
              projectId: doc?.projectId ?? null,
              artboardIds: new Set((doc?.artboards ?? []).map((a) => a.id)),
            };
            void uiAgent.start(
              text,
              detached
                ? { createNew: true, projectId: doc?.projectId }
                : {
                    projectId: doc?.projectId,
                    artboardId: selectedArtboard?.id,
                    artboardName: selectedArtboard?.name,
                    nodeId: selectedNodeId || undefined,
                    nodeName: selectedNode && !isSelectedRoot ? selectedNode.name || selectedNode.id : undefined,
                  },
            );
          }}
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
          node={selectedNode}
          isRoot={isSelectedRoot}
          icons={icons}
          busy={busy}
          onArtboard={(patch) => selectedArtboard && void mutate([{ op: "update_artboard", artboardId: selectedArtboard.id, ...patch }])}
          onNode={(patch) => selectedNode && void mutate([{ op: "update_node", nodeId: selectedNode.id, patch }])}
          onRenameProject={() => doc && setRenameDialog({ kind: "project", id: doc.projectId, name: doc.name, gameTag: doc.gameTag || t("默认游戏") })}
          onDuplicate={() => {
            if (!selectedNode) return;
            if (isSelectedRoot && selectedArtboard) void mutate([{ op: "duplicate_artboard", artboardId: selectedArtboard.id }], t("已复制「{name}」", { name: selectedArtboard.name }));
            else void mutate([{ op: "duplicate_node", nodeId: selectedNode.id }], t("已复制节点"));
          }}
          onDelete={() => {
            if (!selectedNode) return;
            if (isSelectedRoot && selectedArtboard) {
              deleteArtboard(selectedArtboard);
            } else {
              const delId = selectedNode.id;
              setSelectedNodeId(null);
              void mutate([{ op: "delete_node", nodeId: delId }], t("已删除节点"));
            }
          }}
          engine={engine}
          onEngine={setEngine}
          onDeliver={() => void runExport(engine)}
        />

        <StatusSlot slot="selection">
          {selectedNode && selectedArtboard && (
            <span className="uiv-status">
              {t("已选 {name}", { name: isSelectedRoot ? selectedArtboard.name : selectedNode.name || selectedNode.id })}
              {" · "}{isSelectedRoot ? <span className="num">{selectedArtboard.width}×{selectedArtboard.height}</span> : selectedNode.type}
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
    </div>
  );
}
