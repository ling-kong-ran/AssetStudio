import type { CSSProperties, MouseEvent as ReactMouseEvent, PointerEvent as ReactPointerEvent, ReactNode, RefObject } from "react";
import {
  ChevronDown, ChevronLeft, ChevronRight, Copy, Crosshair, Download, Eye, EyeOff, Gamepad2, Maximize2, Moon, Plus, Redo2, RefreshCw, Shapes, Sun,
  Trash2, Undo2, ZoomIn, ZoomOut,
} from "lucide-react";
import { formatPercent, useT } from "../i18n";
import { MenuButton } from "../shell/Menu";
import { WorkflowSlot } from "../workflow/WorkflowLayer";
import { NodeIcon } from "./UiDrawers";
import { kindLabel } from "./labels";
import type { UiArtboard } from "./model";
import { PARTS, type PartKind } from "./parts";

export interface ArtboardView {
  ab: UiArtboard;
  x: number;
  y: number;
  selected: boolean;
  solo: boolean;
  /** Size of the screen it is shown on now. */
  size: [number, number];
  /** What lies behind it; without one the interface is shown over a checkerboard. */
  backdrop?: CSSProperties;
  content: ReactNode;
  /** Selection, guides and marks, over the artboard and past its edges. */
  overlay: ReactNode;
}

/**
 * Stage plate of the UI vector workshop (SPEC §3): header 40 with the kit's name (opens the kit list), its meta,
 * save state, undo/redo and the secondary 导出; a 36 px quiet tool strip (insert, view, zoom); then the canvas,
 * a neutral studio on which the user's artboards keep their own colours.
 */
export default function UiStage({
  title,
  meta,
  save,
  canUndo,
  canRedo,
  undoTitle,
  onUndo,
  onRedo,
  onRefresh,
  onExport,
  onOpenProjects,
  busy,
  onAddArtboard,
  onInsert,
  canInsert,
  insertTarget,
  solo,
  onSoloPrev,
  onSoloNext,
  onSoloExit,
  onSoloEnter,
  canSolo,
  zoom,
  onZoom,
  onFit,
  darkBoard,
  onDarkBoard,
  stageRef,
  panning,
  loading,
  empty,
  onStagePointerDown,
  onStageClick,
  onStageDoubleClick,
  onStageMenu,
  worldTransform,
  artboards,
  onArtboardLabelDown,
  onArtboardLabelDouble,
  onArtboardMenu,
  onFramePointer,
  onFrameHover,
  onFrameClick,
  onFrameDouble,
  onFrameMenu,
  view,
  showsFocus,
  onFocusView,
  hint,
  onArtboardSolo,
  onArtboardFocus,
  onArtboardDuplicate,
  onArtboardDelete,
}: {
  title: string;
  meta: ReactNode;
  save: ReactNode;
  canUndo: boolean;
  canRedo: boolean;
  undoTitle: string;
  onUndo: () => void;
  onRedo: () => void;
  onRefresh: () => void;
  onExport: (format: "svg" | "png" | "json") => void;
  onOpenProjects: () => void;
  busy: boolean;
  onAddArtboard: () => void;
  onInsert: (kind: PartKind) => void;
  canInsert: boolean;
  insertTarget: string;
  solo: { index: number; count: number } | null;
  onSoloPrev: () => void;
  onSoloNext: () => void;
  onSoloExit: () => void;
  onSoloEnter: () => void;
  canSolo: boolean;
  zoom: number;
  onZoom: (next: number) => void;
  onFit: () => void;
  darkBoard: boolean;
  onDarkBoard: () => void;
  stageRef: RefObject<HTMLDivElement | null>;
  panning: boolean;
  loading: boolean;
  /** Stands in the canvas while there is no document. */
  empty?: ReactNode;
  onStagePointerDown: (e: ReactPointerEvent<HTMLDivElement>) => void;
  onStageClick: () => void;
  onStageDoubleClick: () => void;
  onStageMenu: (e: ReactMouseEvent) => void;
  worldTransform: string;
  artboards: ArtboardView[];
  onArtboardLabelDown: (e: ReactPointerEvent, ab: UiArtboard) => void;
  onArtboardLabelDouble: (ab: UiArtboard) => void;
  onArtboardMenu: (e: ReactMouseEvent, ab: UiArtboard) => void;
  onFramePointer: (e: ReactPointerEvent, ab: UiArtboard) => void;
  /** The pointer is over something of an artboard, or null over nothing. */
  onFrameHover: (e: ReactPointerEvent | null, ab: UiArtboard) => void;
  onFrameClick: (e: ReactMouseEvent, ab: UiArtboard) => void;
  onFrameDouble: (e: ReactMouseEvent, ab: UiArtboard) => void;
  onFrameMenu: (e: ReactMouseEvent, ab: UiArtboard) => void;
  /** Language and screen size the artboards are shown in. */
  view: ReactNode;
  showsFocus: boolean;
  onFocusView: () => void;
  /** What the person is asked to do on the canvas now. */
  hint?: ReactNode;
  onArtboardSolo: (ab: UiArtboard) => void;
  onArtboardFocus: (ab: UiArtboard) => void;
  onArtboardDuplicate: (ab: UiArtboard) => void;
  onArtboardDelete: (ab: UiArtboard) => void;
}) {
  const t = useT();
  return (
    <section className="plate stage-plate uiv-stage-plate" aria-label={t("UI 矢量画布")}>
      <div className="stage-head">
        <button type="button" className="uiv-doc-btn" title={t("管理或切换多份界面稿")} onClick={onOpenProjects}>
          <span className="title">{title}</span>
          <ChevronDown className="i sm" aria-hidden="true" />
        </button>
        <span className="meta">{meta}</span>
        {save}
        <span className="spacer" />
        <div className="btn-group" role="group" aria-label={t("撤销与重做")}>
          <button type="button" className="ibtn" disabled={!canUndo || busy} title={undoTitle} aria-label={t("撤销")} onClick={onUndo}>
            <Undo2 className="i" />
          </button>
          <button type="button" className="ibtn" disabled={!canRedo || busy} title={t("重做 ({shortcut})", { shortcut: "Ctrl+Shift+Z / Ctrl+Y" })}
            aria-label={t("重做")} onClick={onRedo}>
            <Redo2 className="i" />
          </button>
          <button type="button" className="ibtn" title={t("刷新同步后端最新 MCP 修改")} aria-label={t("刷新同步后端最新 MCP 修改")} onClick={onRefresh}>
            <RefreshCw className="i" />
          </button>
        </div>
        <MenuButton
          className="btn btn-secondary has-icon uiv-export"
          label={t("导出")}
          title={t("导出当前画板的文件")}
          entries={[
            { label: "SVG", meta: t("当前画板"), onSelect: () => onExport("svg") },
            { label: "PNG", meta: t("当前画板"), onSelect: () => onExport("png") },
            { label: "JSON", meta: t("整份文档"), onSelect: () => onExport("json") },
          ]}
        >
          <Download className="i" />{t("导出")}<ChevronDown className="i sm" />
        </MenuButton>
      </div>
      <WorkflowSlot name="stepper" />
      <div className="stage-head sub uiv-tools" role="toolbar" aria-label={t("画布工具")}>
        <button type="button" className="ibtn" disabled={busy || !!empty} title={t("空白画板")} aria-label={t("空白画板")} onClick={onAddArtboard}>
          <Plus className="i" />
        </button>
        <span className="sep-v" />
        <div className="btn-group uiv-inserts" role="group" aria-label={t("插入到「{name}」", { name: insertTarget })}>
          {PARTS.map((kind) => {
            const label = t("添加{name}", { name: kindLabel(kind) });
            return (
              <button key={kind} type="button" className="ibtn" disabled={busy || !canInsert} title={label} aria-label={label} onClick={() => onInsert(kind)}>
                <NodeIcon type={kind} />
              </button>
            );
          })}
        </div>
        <span className="uiv-insert"><MenuButton align="start" className="btn btn-quiet has-icon" label={t("插入到「{name}」", { name: insertTarget })}
          entries={PARTS.map((kind) => ({ label: kindLabel(kind), icon: <NodeIcon type={kind} className="i sm" />, disabled: busy || !canInsert, onSelect: () => onInsert(kind) }))}>
          <Shapes className="i" />{t("插入")}<ChevronDown className="i sm" />
        </MenuButton></span>
        <span className="spacer" />
        {view}
        <button type="button" className={"ibtn" + (showsFocus ? " is-on" : "")} aria-pressed={showsFocus} disabled={!canSolo} title={t("显示键盘和手柄的焦点走向")} aria-label={t("显示键盘和手柄的焦点走向")} onClick={onFocusView}>
          <Gamepad2 className="i" />
        </button>
        {solo ? (
          <div className="btn-group uiv-pager" role="group" aria-label={t("单画板查看")}>
            <button type="button" className="ibtn" title={t("上一张画板")} aria-label={t("上一张画板")} disabled={solo.count <= 1} onClick={onSoloPrev}>
              <ChevronLeft className="i" />
            </button>
            <span className="num uiv-pager-count">{solo.index} / {solo.count}</span>
            <button type="button" className="ibtn" title={t("下一张画板")} aria-label={t("下一张画板")} disabled={solo.count <= 1} onClick={onSoloNext}>
              <ChevronRight className="i" />
            </button>
            <button type="button" className="btn btn-quiet has-icon" title={t("退出单画板模式，查看全部画板 ({shortcut})", { shortcut: "Esc" })} onClick={onSoloExit}>
              <Maximize2 className="i" />{t("返回全览")}
            </button>
          </div>
        ) : (
          <button type="button" className="ibtn" disabled={!canSolo} title={t("只显示当前选中画板，隐藏其余画板")} aria-label={t("单画板查看")} onClick={onSoloEnter}>
            <Eye className="i" />
          </button>
        )}
        <span className="sep-v" />
        <div className="zoom">
          <button type="button" className="ibtn cmp" title={t("缩小")} aria-label={t("缩小")} onClick={() => onZoom(zoom * 0.85)}>
            <ZoomOut className="i" />
          </button>
          <button type="button" className="uiv-pct num" title={t("重置为 100% 原始尺寸")} onClick={() => onZoom(1)}>{formatPercent(zoom * 100)}</button>
          <button type="button" className="ibtn cmp" title={t("放大")} aria-label={t("放大")} onClick={() => onZoom(zoom * 1.18)}>
            <ZoomIn className="i" />
          </button>
        </div>
        <button type="button" className="ibtn" title={t("缩放适配当前视图")} aria-label={t("缩放适配当前视图")} onClick={onFit}>
          <Maximize2 className="i" />
        </button>
        <button type="button" className={"ibtn" + (darkBoard ? " is-on" : "")} aria-pressed={darkBoard}
          title={darkBoard ? t("切换浅灰画布底色") : t("切换深黑画布底色")} aria-label={darkBoard ? t("切换浅灰画布底色") : t("切换深黑画布底色")}
          onClick={onDarkBoard}>
          {darkBoard ? <Sun className="i" /> : <Moon className="i" />}
        </button>
      </div>
      <div
        ref={stageRef}
        className={"stage uiv-canvas" + (darkBoard ? " is-dark-board" : "") + (panning ? " is-panning" : "")}
        onPointerDown={onStagePointerDown}
        onClick={onStageClick}
        onDoubleClick={onStageDoubleClick}
        onContextMenu={onStageMenu}
      >
        {loading ? (
          <div className="empty uiv-loading" role="status">
            <span className="spinner is-spinning" aria-hidden="true" />
            <div className="b">{t("正在加载 UI 矢量场景图...")}</div>
          </div>
        ) : empty ? <div className="empty uiv-loading">{empty}</div> : (
          <div className="uiv-world" style={{ transform: worldTransform, ["--z" as string]: zoom }}>
            {artboards.map(({ ab, x, y, selected, solo: isSolo, size, backdrop, content, overlay }) => (
              <div key={ab.id} className={"uiv-ab" + (selected ? " is-selected" : "")} style={{ left: x, top: y }}>
                <div className="uiv-ab-head" onClick={(e) => e.stopPropagation()}>
                  <div
                    className="uiv-ab-label"
                    title={t("拖动可移动画板位置 · 双击重命名 · 右键更多操作")}
                    onPointerDown={(e) => onArtboardLabelDown(e, ab)}
                    onDoubleClick={(e) => {
                      e.stopPropagation();
                      onArtboardLabelDouble(ab);
                    }}
                    onContextMenu={(e) => onArtboardMenu(e, ab)}
                  >
                    <span className="trunc uiv-ab-title" title={ab.name}>{ab.name}</span>
                    <span className="num dim">{size[0]} × {size[1]}</span>
                  </div>
                  <div className="uiv-ab-ops">
                    <button type="button" className={"stage-btn" + (isSolo ? " is-on" : "")} aria-pressed={isSolo}
                      title={isSolo ? t("退出单画板，返回全览 ({shortcut})", { shortcut: "Esc" }) : t("单独查看此画板")}
                      aria-label={isSolo ? t("退出单画板，返回全览") : t("单独查看此画板")} onClick={() => onArtboardSolo(ab)}>
                      {isSolo ? <EyeOff className="i sm" /> : <Eye className="i sm" />}
                    </button>
                    <button type="button" className="stage-btn" title={t("居中聚焦此画板")} aria-label={t("居中聚焦此画板")} onClick={() => onArtboardFocus(ab)}>
                      <Crosshair className="i sm" />
                    </button>
                    <button type="button" className="stage-btn" title={t("复制画板")} aria-label={t("复制画板")} onClick={() => onArtboardDuplicate(ab)}>
                      <Copy className="i sm" />
                    </button>
                    <button type="button" className="stage-btn is-danger" title={t("删除画板")} aria-label={t("删除画板")} onClick={() => onArtboardDelete(ab)}>
                      <Trash2 className="i sm" />
                    </button>
                  </div>
                </div>
                <div
                  className={"uiv-ab-frame" + (selected ? " is-selected" : "") + (backdrop ? "" : " is-clear")} data-artboard={ab.id}
                  style={{ width: size[0], height: size[1], ...backdrop }}
                  onPointerDown={(e) => onFramePointer(e, ab)}
                  onPointerMove={(e) => onFrameHover(e, ab)}
                  onPointerLeave={() => onFrameHover(null, ab)}
                  onClick={(e) => {
                    e.stopPropagation();
                    onFrameClick(e, ab);
                  }}
                  onDoubleClick={(e) => {
                    e.stopPropagation();
                    onFrameDouble(e, ab);
                  }}
                  onContextMenu={(e) => onFrameMenu(e, ab)}
                >
                  {content}
                </div>
                {overlay}
              </div>
            ))}
          </div>
        )}
        {hint && <div className="uiv-hint" role="status">{hint}</div>}
        {/* A review over the canvas must not pan, zoom or deselect what is under it. */}
        <div style={{ display: "contents" }} onPointerDown={(e) => e.stopPropagation()} onClick={(e) => e.stopPropagation()}
          onDoubleClick={(e) => e.stopPropagation()} onContextMenu={(e) => e.stopPropagation()}>
          <WorkflowSlot name="overlay" />
        </div>
      </div>
    </section>
  );
}
