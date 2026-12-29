import type { DragEvent, ReactNode } from "react";
import {
  Activity,
  Bot,
  Box,
  ChevronDown,
  Clapperboard,
  Columns2,
  KeyRound,
  Languages,
  Moon,
  PenTool,
  Settings,
  Sparkles,
  Sun,
  Terminal,
  Volume2,
} from "lucide-react";
import BrandMark from "./BrandMark";
import { LOCALES, formatNumber, useT, type Locale } from "../i18n";
import type { SettingsPaneId } from "../settings/SettingsWindow";
import { MenuButton, type MenuEntry } from "./Menu";
import ProjectSwitcher from "./ProjectSwitcher";
import WorkflowTasks from "../workflow/WorkflowTasks";
import MaterialButton from "../materials/MaterialButton";
import type { WorkflowDomain, WorkflowRunSummary } from "../workflow/types";

export type WorkshopId = "model" | "motion" | "vfx" | "sfx" | "ui";
export type ShellDialog = SettingsPaneId;

export interface DirectorDrop {
  /** Something is being dragged and the director accepts it. */
  ready: boolean;
  /** The drag is over the director entry. */
  over: boolean;
  onDragOver: (e: DragEvent) => void;
  onDragLeave: () => void;
  onDrop: (e: DragEvent) => void;
}

export interface AgentCliOption {
  id: string;
  label: string;
  installed: boolean;
  configured?: boolean;
  mediaTransport?: string;
  negotiatedMedia?: string[];
}

export interface SystemState {
  /** Local core service: the MCP endpoint is served by it. */
  core: "ok" | "checking" | "down";
  mcpCalls: number;
  blender: { available: boolean; version?: string | null } | null;
  credits: number | null;
  subscriptionOpen: boolean;
  llmLabel: string | null;
  agentCliLabel: string | null;
  agentPreferredCli: string;
  agentCliOptions: AgentCliOption[];
  agentOpen: boolean;
}

/**
 * Global top bar (SPEC §3): product mark, workshop switcher with the director entry, and one system cluster.
 * Document controls never live here. Narrow windows collapse it in this order (shell.css): language name, credit
 * cell, Blender cell, workshop labels. Everything a collapsed cell did stays reachable from the settings menu.
 */
export default function AppBar({
  workshop,
  directorMode,
  sceneCount,
  onWorkshop,
  onDirector,
  onToggleSplit,
  drop,
  system,
  onOpen,
  onSelectAgentCli,
  onToggleAgent,
  locale,
  onLocale,
  theme,
  onToggleTheme,
  onOpenWorkflowRun,
  onOpenWorkflowChart,
}: {
  workshop: WorkshopId;
  directorMode: "closed" | "split" | "fullscreen";
  sceneCount: number;
  onWorkshop: (id: WorkshopId) => void;
  onDirector: () => void;
  onToggleSplit: () => void;
  drop: DirectorDrop;
  system: SystemState;
  onOpen: (pane?: SettingsPaneId) => void;
  onSelectAgentCli: (cliId: string) => void;
  onToggleAgent: () => void;
  locale: Locale;
  onLocale: (next: Locale) => void;
  theme: "dark" | "light";
  onToggleTheme: () => void;
  /** A workflow picked in the top bar's task list: open its workshop on that run. */
  onOpenWorkflowRun: (run: WorkflowRunSummary) => void;
  onOpenWorkflowChart: (domain: WorkflowDomain) => void;
}) {
  const t = useT();
  const directorActive = directorMode === "fullscreen";
  const workshops: Array<{ id: WorkshopId; icon: ReactNode; label: string; full: string; title?: string }> = [
    { id: "model", icon: <Box className="i" />, label: t("3D 模型"), full: t("3D 模型") },
    { id: "motion", icon: <Activity className="i" />, label: t("动作"), full: t("动作工坊") },
    { id: "vfx", icon: <Sparkles className="i" />, label: t("特效"), full: t("特效工坊") },
    { id: "sfx", icon: <Volume2 className="i" />, label: t("音效"), full: t("音效工坊") },
    {
      id: "ui", icon: <PenTool className="i" />, label: t("UI 矢量"), full: t("UI 矢量"),
      title: t("游戏 UI 矢量工坊（Auto-Layout + Design Tokens + UE5 UMG / Unity / Godot 导出）"),
    },
  ];
  const localeName = LOCALES.find((l) => l.id === locale)?.name ?? locale;
  const installedClis = system.agentCliOptions.filter(
    (c) => (c.id === "custom" ? Boolean(c.configured) : c.installed),
  );
  const agentCliMenu: MenuEntry[] = [
    { type: "label", label: t("切换本地 Agent") },
    {
      label: t("自动检测"),
      checked: system.agentPreferredCli === "auto",
      meta: system.agentPreferredCli === "auto" && system.agentCliLabel ? system.agentCliLabel : undefined,
      onSelect: () => onSelectAgentCli("auto"),
    },
    ...(installedClis.length > 0
      ? installedClis.map((c): MenuEntry => ({
          label: c.label,
          meta: c.mediaTransport && [c.mediaTransport, c.negotiatedMedia?.length
            ? t("会话协商 {formats}", { formats: c.negotiatedMedia.join(", ") }) : t("音视频未验证")].join(" · "),
          checked: system.agentPreferredCli === c.id,
          onSelect: () => onSelectAgentCli(c.id),
        }))
      : [{ label: t("未检测到已安装的本地 Agent CLI"), disabled: true, onSelect: () => {} }]),
    { type: "separator" },
    {
      label: t("管理与自定义 Agent…"),
      icon: <KeyRound className="i" />,
      onSelect: () => onOpen("ai"),
    },
  ];

  return (
    <div className="dr shell-bar">
    <header className="topbar">
      <div className="brand">
        <span className="brand-mark" aria-hidden="true"><BrandMark /></span>
        <span className="brand-name" translate="no">AssetStudio</span>
      </div>
      <ProjectSwitcher onManage={() => onOpen("projects")} />
      <nav className="wsnav" aria-label={t("五大资产生产工坊")}>
        {workshops.map((w) => {
          const active = !directorActive && workshop === w.id;
          return (
            <button
              key={w.id}
              type="button"
              className={active ? "is-active" : undefined}
              aria-current={active ? "page" : undefined}
              aria-label={w.full}
              title={w.title ?? w.full}
              onClick={() => onWorkshop(w.id)}
            >
              {w.icon}<span className="wsnav-label">{w.label}</span>
            </button>
          );
        })}
        <span className="sep-v" aria-hidden="true" />
        <button
          type="button"
          className={
            (directorActive ? "is-active" : "") +
            (drop.ready ? " is-drop-ready" : "") +
            (drop.over ? " is-drop-over" : "")
          }
          aria-current={directorActive ? "page" : undefined}
          aria-label={t("场景导演台")}
          title={t("进入沉浸式全屏「场景导演室」（组合 3D 角色、动作、特效与同步音效）")}
          onClick={onDirector}
          onDragOver={drop.onDragOver}
          onDragLeave={drop.onDragLeave}
          onDrop={drop.onDrop}
        >
          <Clapperboard className="i" />
          <span className="wsnav-label">{drop.ready ? t("松手入舞台") : t("导演台")}</span>
          {sceneCount > 0 && <span className="count">{formatNumber(sceneCount)}</span>}
        </button>
        <button
          type="button"
          className={"ibtn shell-split" + (directorMode === "split" ? " is-on" : "")}
          aria-pressed={directorMode === "split"}
          aria-label={directorMode === "split" ? t("分屏中") : t("分屏")}
          title={
            directorMode === "split"
              ? t("关闭右侧分屏 3D 舞台 ({shortcut})", { shortcut: "Ctrl+\\" })
              : t("开启「左工坊 + 右实时 3D 舞台」边挑边拖装台 ({shortcut})", { shortcut: "Ctrl+\\" })
          }
          onClick={onToggleSplit}
        >
          <Columns2 className="i" />
        </button>
      </nav>
      <div className="spacer" />
      <div className="syscluster" role="group" aria-label={t("系统状态")}>
        <WorkflowTasks onOpen={onOpenWorkflowRun} onChart={onOpenWorkflowChart} />
        <MaterialButton iconOnly />
        <MenuButton
          className="cell shell-cell-agent"
          label={t("切换本地 Agent")}
          title={t("当前本地 Agent（点击切换或配置）")}
          align="start"
          entries={agentCliMenu}
        >
          {!system.agentCliLabel && <span className="dot warn" />}
          <Terminal className="i xs" />
          {system.agentCliLabel
            ? <b className="shell-cell-agent-text" translate="no">{system.agentCliLabel}</b>
            : <span className="shell-cell-agent-text">{t("未配置 Agent")}</span>}
          <ChevronDown className="i xs" />
        </MenuButton>
        <button
          type="button"
          className="cell"
          title={t("MCP Streamable HTTP 接入中心（让 Claude Code / Cursor / Antigravity 直接操作 AssetStudio）")}
          onClick={() => onOpen("mcp")}
        >
          <span className={"dot " + (system.core === "ok" ? "ok" : system.core === "down" ? "bad" : "")} />
          <b>MCP</b>
          <span>{system.core === "ok" ? t("已连接") : system.core === "down" ? t("未连接") : t("检测中")}</span>
        </button>
        {system.blender && !system.blender.available && (
          <button type="button" className="cell shell-cell-blender" title={t("运行环境")} onClick={() => onOpen("env")}>
            <span className="dot warn" />
            <span>{t("缺少 Blender")}</span>
          </button>
        )}
        {system.subscriptionOpen && (
          <button
            type="button"
            className="cell shell-cell-credits"
            title={t("方案与点数")}
            onClick={() => onOpen("plans")}
          >
            {system.credits === null ? <span>{t("方案与点数")}</span> : <>
              <span>{t("点数")}</span><span className="num">{formatNumber(system.credits)}</span>
            </>}
          </button>
        )}
      </div>
      <div className="btn-group">
        <MenuButton
          className="btn btn-quiet has-icon shell-lang"
          label={t("界面语言")}
          title={t("界面语言")}
          entries={LOCALES.map((l) => ({ label: l.name, lang: l.id, checked: l.id === locale, onSelect: () => onLocale(l.id) }))}
        >
          <Languages className="i" /><span className="shell-lang-name">{localeName}</span>
        </MenuButton>
        <button
          type="button"
          className={"ibtn" + (system.agentOpen ? " is-on" : "")}
          aria-pressed={system.agentOpen}
          aria-label={t("AI 助手")}
          title={t("AI 助手 {shortcut}", { shortcut: "Ctrl+K" })}
          onClick={onToggleAgent}
        >
          <Bot className="i" />
        </button>
        <button
          type="button"
          className="ibtn"
          aria-label={theme === "dark" ? t("切换至浅色外观") : t("切换至深色外观")}
          title={theme === "dark" ? t("切换至浅色外观") : t("切换至深色外观")}
          onClick={onToggleTheme}
        >
          {theme === "dark" ? <Moon className="i" /> : <Sun className="i" />}
        </button>
        <button
          type="button"
          className="ibtn"
          aria-label={t("设置")}
          title={t("设置")}
          onClick={() => onOpen()}
        >
          <Settings className="i" />
        </button>
      </div>
    </header>
    </div>
  );
}
