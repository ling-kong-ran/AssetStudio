import { useCallback, useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type ReactNode } from "react";
import {
  BellRing,
  BookOpen,
  Coins,
  FolderKanban,
  Gauge,
  HardDrive,
  History,
  KeyRound,
  Plug,
  RefreshCw,
  SlidersHorizontal,
  Sparkles,
  UserRound,
  Wrench,
  X,
} from "lucide-react";
import type { AiKeysResponse } from "../AiKeyModal";
import { apiJson, nativeStudio, type ProductionStatus, type UpdateState } from "../coreApi";
import { formatNumber, useT, type Locale } from "../i18n";
import AccountPane from "./AccountPane";
import AgentHistoryPane from "./AgentHistoryPane";
import AgentSkillsPane from "./AgentSkillsPane";
import AiPane from "./AiPane";
import ChannelSettings from "../workflow/ChannelSettings";
import AppearancePane from "./AppearancePane";
import type { CommercialStatus, DropKind } from "./commercialTypes";
import DropsPane from "./DropsPane";
import EnvironmentPane from "./EnvironmentPane";
import LimitsPane from "./LimitsPane";
import McpPane from "./McpPane";
import PlansPane from "./PlansPane";
import ProjectsPane from "./ProjectsPane";
import type { NoticeTone } from "./shared";
import StoragePane from "./StoragePane";
import UpdatesPane from "./UpdatesPane";
import "./settings.css";

export type SettingsPaneId =
  | "projects"
  | "account"
  | "plans"
  | "drops"
  | "ai"
  | "approvals"
  | "mcp"
  | "agent_skills"
  | "agent_history"
  | "env"
  | "storage"
  | "limits"
  | "updates"
  | "appearance";

const VALID_PANES = new Set<SettingsPaneId>([
  "projects",
  "account",
  "plans",
  "drops",
  "ai",
  "approvals",
  "mcp",
  "agent_skills",
  "agent_history",
  "env",
  "storage",
  "limits",
  "updates",
  "appearance",
]);

/** Listed in the window only once subscriptions are open; a paid asset can still open them. */
const PRICING_PANES = new Set<SettingsPaneId>(["plans", "drops"]);

const STORAGE_KEY = "asset-studio.settings-pane";

export function readLastSettingsPane(subscriptionOpen: boolean): SettingsPaneId {
  try {
    const raw = localStorage.getItem(STORAGE_KEY) as SettingsPaneId | null;
    if (raw && VALID_PANES.has(raw) && (subscriptionOpen || !PRICING_PANES.has(raw))) return raw;
  } catch {
    // ignore private mode
  }
  return "account";
}

export function saveLastSettingsPane(pane: SettingsPaneId): void {
  try {
    localStorage.setItem(STORAGE_KEY, pane);
  } catch {
    // ignore private mode
  }
}

/** Open the settings window from anywhere, optionally jumping to a named pane. */
export function openSettings(pane?: SettingsPaneId): void {
  window.dispatchEvent(new CustomEvent("studio-open-settings", { detail: { pane } }));
}

interface NavItem {
  id: SettingsPaneId;
  label: string;
  icon: ReactNode;
  mark?: ReactNode;
}

interface NavGroup {
  label: string;
  items: NavItem[];
}

const FOCUSABLE_SEL =
  'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

export default function SettingsWindow({
  open,
  pane,
  onSelectPane,
  onClose,
  commercialStatus,
  onCommercialStatusChange,
  onOpenWorkshop,
  envStatus,
  envLoading,
  onRefreshEnv,
  coreState,
  mcpCalls,
  activeLlmLabel,
  activeCliLabel,
  onAiKeysChanged,
  onOpenAgentAsset,
  onNotice,
  onError,
  locale,
  onLocale,
  theme,
  onTheme,
}: {
  open: boolean;
  pane: SettingsPaneId;
  onSelectPane: (next: SettingsPaneId) => void;
  onClose: () => void;
  commercialStatus: CommercialStatus | null;
  onCommercialStatusChange: (s: CommercialStatus) => void;
  onOpenWorkshop?: (kind: DropKind, presetId?: string) => void;
  envStatus: ProductionStatus | null;
  envLoading: boolean;
  onRefreshEnv: () => Promise<void>;
  coreState: "ok" | "checking" | "down";
  mcpCalls: number;
  activeLlmLabel: string | null;
  activeCliLabel?: string | null;
  onAiKeysChanged?: (res: AiKeysResponse) => void;
  onOpenAgentAsset?: (assetId: string) => void;
  onNotice?: (msg: string) => void;
  onError?: (msg: string) => void;
  locale: Locale;
  onLocale: (next: Locale) => void;
  theme: "dark" | "light";
  onTheme: (next: "dark" | "light") => void;
}) {
  const t = useT();
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const navRefs = useRef<Partial<Record<SettingsPaneId, HTMLButtonElement | null>>>({});
  const prevFocusRef = useRef<HTMLElement | null>(null);
  const statusSeqRef = useRef(0);

  const [status, setStatus] = useState<CommercialStatus | null>(commercialStatus);
  const [accountNotice, setAccountNotice] = useState<{ tone: NoticeTone; text: string } | null>(null);
  const [updateState, setUpdateState] = useState<UpdateState | null>(null);
  const [closeBlocked, setCloseBlocked] = useState(false);

  useEffect(() => {
    if (commercialStatus) setStatus(commercialStatus);
  }, [commercialStatus]);

  const applyStatus = useCallback(
    (next: CommercialStatus) => {
      statusSeqRef.current += 1;
      setStatus(next);
      onCommercialStatusChange(next);
    },
    [onCommercialStatusChange],
  );

  // Refresh commercial status when window opens
  useEffect(() => {
    if (!open) return;
    const seq = ++statusSeqRef.current;
    void (async () => {
      try {
        const s = await apiJson<CommercialStatus>("/production/commercial/status");
        if (seq !== statusSeqRef.current) return;
        setStatus(s);
        onCommercialStatusChange(s);
        try {
          const fresh = await apiJson<CommercialStatus>("/production/commercial/account/me");
          if (seq !== statusSeqRef.current) return;
          setStatus(fresh);
          onCommercialStatusChange(fresh);
        } catch (err) {
          if (seq !== statusSeqRef.current) return;
          const msg = err instanceof Error ? err.message : String(err);
          setAccountNotice({ tone: "error", text: msg });
          onError?.(msg);
        }
      } catch (err) {
        if (seq !== statusSeqRef.current) return;
        const msg = err instanceof Error ? err.message : String(err);
        setAccountNotice({ tone: "error", text: msg });
        onError?.(msg);
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  // Subscribe to desktop updater state while open
  useEffect(() => {
    if (!open) return;
    const updates = nativeStudio()?.updates;
    if (!updates) return;
    updates.getState().then(setUpdateState).catch((err) => {
      const msg = err instanceof Error ? err.message : String(err);
      setUpdateState((prev) => ({
        status: "error",
        supported: prev?.supported ?? false,
        installedVersion: prev?.installedVersion ?? "",
        version: prev?.version ?? null,
        percent: null,
        url: prev?.url ?? null,
        autoInstallOnQuit: prev?.autoInstallOnQuit ?? false,
        lastCheckedAt: prev?.lastCheckedAt ?? null,
        error: msg,
      }));
      onError?.(msg);
    });
    return updates.onChange(setUpdateState);
  }, [open]);

  // Save last visited pane
  useEffect(() => {
    if (open) saveLastSettingsPane(pane);
  }, [open, pane]);

  const onCloseRef = useRef(onClose);
  const closeBlockedRef = useRef(closeBlocked);
  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);
  useEffect(() => {
    closeBlockedRef.current = closeBlocked;
  }, [closeBlocked]);

  // Focus trap & Escape to close (depend only on `open` so parent re-renders never steal focus).
  useEffect(() => {
    if (!open) return;
    prevFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    // Focus the dialog shell (not a nav button) so opening via mouse doesn't draw a keyboard focus ring.
    dialogRef.current?.focus();

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        const activeEl = document.activeElement;
        if (activeEl instanceof HTMLElement && activeEl.dataset.escapeScope === "inline") {
          return;
        }
        e.preventDefault();
        e.stopPropagation();
        if (!closeBlockedRef.current) onCloseRef.current();
        return;
      }
      if (e.key === "Tab" && dialogRef.current) {
        const nodes = Array.from(dialogRef.current.querySelectorAll<HTMLElement>(FOCUSABLE_SEL)).filter(
          (el) => el.offsetParent !== null,
        );
        if (nodes.length === 0) return;
        const first = nodes[0];
        const last = nodes[nodes.length - 1];
        const active = document.activeElement;
        if (e.shiftKey) {
          if (active === first || !dialogRef.current.contains(active)) {
            e.preventDefault();
            last.focus();
          }
        } else if (active === last || !dialogRef.current.contains(active)) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => {
      window.removeEventListener("keydown", onKeyDown, true);
      prevFocusRef.current?.focus();
    };
  }, [open]);

  if (!open) return null;

  const signedIn = Boolean(status?.account.signedIn);
  const blenderMissing = Boolean(envStatus && !envStatus.editors?.blender?.available);
  const updateAvailable = updateState?.status === "available" || updateState?.status === "ready";

  const groups: NavGroup[] = [
    {
      label: t("项目"),
      items: [
        {
          id: "projects",
          label: t("项目"),
          icon: <FolderKanban className="i sm" />,
        },
      ],
    },
    {
      label: t("账号"),
      items: [
        {
          id: "account",
          label: t("账号"),
          icon: <UserRound className="i sm" />,
          mark: signedIn ? (
            <span
              className={"dot " + (status?.cloud?.licence && !status.cloud.licence.valid ? "warn" : "ok")}
              aria-hidden="true"
            />
          ) : undefined,
        },
        ...(status?.subscriptionOpen ? [{
          id: "plans" as const,
          label: t("方案与点数"),
          icon: <Coins className="i sm" />,
          mark:
            signedIn && status ? (
              <span className="sw-nav-count num">{formatNumber(status.credits)}</span>
            ) : undefined,
        },
        {
          id: "drops" as const,
          label: t("官方上新"),
          icon: <Sparkles className="i sm" />,
        }] : []),
      ],
    },
    {
      label: t("连接"),
      items: [
        {
          id: "ai",
          label: t("AI 模型与密钥"),
          icon: <KeyRound className="i sm" />,
        },
        {
          id: "mcp",
          label: t("MCP 接入"),
          icon: <Plug className="i sm" />,
          mark:
            mcpCalls > 0 ? (
              <span className="sw-nav-count num">{formatNumber(mcpCalls)}</span>
            ) : (
              <span
                className={"dot " + (coreState === "ok" ? "ok" : coreState === "down" ? "bad" : "")}
                aria-hidden="true"
              />
            ),
        },
        {
          id: "agent_skills",
          label: t("Agent 技能"),
          icon: <BookOpen className="i sm" />,
        },
        {
          id: "agent_history",
          label: t("Agent 会话历史"),
          icon: <History className="i sm" />,
        },
      ],
    },
    {
      label: t("工作流"),
      items: [{ id: "approvals", label: t("审批与通知"), icon: <BellRing className="i sm" /> }],
    },
    {
      label: t("本机"),
      items: [
        {
          id: "env",
          label: t("运行环境"),
          icon: <Wrench className="i sm" />,
          mark: blenderMissing ? <span className="dot warn" aria-hidden="true" /> : undefined,
        },
        {
          id: "storage",
          label: t("存储"),
          icon: <HardDrive className="i sm" />,
        },
        {
          id: "limits",
          label: t("运行限制"),
          icon: <Gauge className="i sm" />,
        },
        {
          id: "updates",
          label: t("更新"),
          icon: <RefreshCw className="i sm" />,
          mark: updateAvailable ? <span className="dot tally" aria-hidden="true" /> : undefined,
        },
      ],
    },
    {
      label: t("界面"),
      items: [
        {
          id: "appearance",
          label: t("语言与外观"),
          icon: <SlidersHorizontal className="i sm" />,
        },
      ],
    },
  ];

  const orderedIds: SettingsPaneId[] = groups.flatMap((g) => g.items.map((it) => it.id));

  function handleNavKeyDown(e: ReactKeyboardEvent<HTMLButtonElement>, currentId: SettingsPaneId) {
    const idx = orderedIds.indexOf(currentId);
    if (idx < 0) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      const next = orderedIds[(idx + 1) % orderedIds.length];
      navRefs.current[next]?.focus();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      const prev = orderedIds[(idx - 1 + orderedIds.length) % orderedIds.length];
      navRefs.current[prev]?.focus();
    } else if (e.key === "Home") {
      e.preventDefault();
      navRefs.current[orderedIds[0]]?.focus();
    } else if (e.key === "End") {
      e.preventDefault();
      navRefs.current[orderedIds[orderedIds.length - 1]]?.focus();
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onSelectPane(currentId);
    }
  }

  return (
    <div className="dr">
    <div
      className="modal-layer sw-layer"
      role="presentation"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget && !closeBlocked) onClose();
      }}
    >
      <div className="scrim" aria-hidden="true" onClick={() => { if (!closeBlocked) onClose(); }} />
      <div
        ref={dialogRef}
        className="sw-window"
        role="dialog"
        aria-modal="true"
        aria-label={t("设置")}
        tabIndex={-1}
        data-pane={pane}
      >
        <header className="sw-head">
          <h1 className="sw-title">{t("设置")}</h1>
          <button
            type="button"
            className="ibtn"
            aria-label={t("关闭")}
            title={t("关闭")}
            disabled={closeBlocked}
            onClick={() => { if (!closeBlocked) onClose(); }}
          >
            <X className="i" />
          </button>
        </header>

        <div className="sw-body">
          <nav className="sw-nav" aria-label={t("设置导航")}>
            {groups.map((grp) => (
              <div key={grp.label} className="sw-nav-group">
                <div className="sw-nav-group-label">{grp.label}</div>
                {grp.items.map((item) => {
                  const selected = pane === item.id;
                  return (
                    <button
                      key={item.id}
                      ref={(el) => {
                        navRefs.current[item.id] = el;
                      }}
                      type="button"
                      className={"sw-nav-item" + (selected ? " is-selected" : "")}
                      aria-current={selected ? "page" : undefined}
                      data-nav-pane={item.id}
                      onClick={() => onSelectPane(item.id)}
                      onKeyDown={(e) => handleNavKeyDown(e, item.id)}
                    >
                      {item.icon}
                      <span className="sw-nav-label trunc" title={item.label}>
                        {item.label}
                      </span>
                      {item.mark && <span className="sw-nav-mark">{item.mark}</span>}
                    </button>
                  );
                })}
              </div>
            ))}
          </nav>

          <main className="sw-content">
            {pane === "projects" && <ProjectsPane />}
            {pane === "account" && (
              <AccountPane
                status={status}
                onStatus={applyStatus}
                initialNotice={accountNotice}
                onClearInitialNotice={() => setAccountNotice(null)}
              />
            )}
            {pane === "plans" && (
              <PlansPane
                status={status}
                onStatus={applyStatus}
                onRequireLogin={(msg) => {
                  setAccountNotice({ tone: "info", text: msg });
                  onSelectPane("account");
                }}
              />
            )}
            {pane === "drops" && (
              <DropsPane
                status={status}
                onStatus={applyStatus}
                onGoAccount={() => onSelectPane("account")}
                onOpenWorkshop={onOpenWorkshop}
                onClose={onClose}
              />
            )}
            {pane === "ai" && (
              <AiPane
                activeLlmLabel={activeLlmLabel}
                activeCliLabel={activeCliLabel}
                onClose={onClose}
                onChanged={onAiKeysChanged}
              />
            )}
            {pane === "approvals" && <ChannelSettings />}
            {pane === "mcp" && <McpPane onNotice={onNotice} onError={onError} />}
            {pane === "agent_skills" && (
              <AgentSkillsPane status={status} onGoAccount={() => onSelectPane("account")} />
            )}
            {pane === "agent_history" && (
              <AgentHistoryPane onOpenAsset={onOpenAgentAsset} onClose={onClose} />
            )}
            {pane === "env" && (
              <EnvironmentPane
                status={envStatus}
                loading={envLoading}
                onRefresh={onRefreshEnv}
              />
            )}
            {pane === "storage" && <StoragePane onBlockingChange={setCloseBlocked} />}
            {pane === "limits" && <LimitsPane />}
            {pane === "updates" && (
              <UpdatesPane updateState={updateState} onUpdateState={setUpdateState} />
            )}
            {pane === "appearance" && (
              <AppearancePane
                locale={locale}
                onLocale={onLocale}
                theme={theme}
                onTheme={onTheme}
              />
            )}
          </main>
        </div>
      </div>
    </div>
    </div>
  );
}
