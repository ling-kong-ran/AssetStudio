import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  Box,
  Check,
  CheckCircle2,
  Eye,
  EyeOff,
  KeyRound,
  Layers,
  Loader2,
  MessageSquareCode,
  PlugZap,
  Plus,
  RefreshCw,
  Search,
  ShieldCheck,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import { apiJson, post } from "./coreApi";
import { t, tc, useT } from "./i18n";
import EngineFoldersSection from "./settings/EngineFoldersSection";

export type AiCapability = "dialogue" | "image" | "model3d" | "multimodal";

export interface AiCapabilityGroup {
  id: AiCapability;
  label: string;
  desc: string;
}

export interface AiChannelTemplate {
  templateId: string;
  label: string;
  capability: AiCapability;
  protocol: string;
  baseUrl: string;
  model: string;
  requiresKey: boolean;
  placeholder: string;
}

export interface AiProviderItem {
  id: string;
  name: string;
  shortName: string;
  capability: AiCapability;
  kind: "llm" | "image" | "3d" | "multimodal";
  protocol: string;
  requiresKey: boolean;
  configured: boolean;
  enabled: boolean;
  maskedKey: string | null;
  baseUrl: string;
  defaultBaseUrl: string;
  model: string;
  defaultModel: string;
  /** What an image channel draws at, "" for the default. */
  imageSize: string;
  cachedModels: string[];
  placeholder: string;
  hint: string;
  builtin: boolean;
  isActive: boolean;
}

export interface AiKeysResponse {
  byokUnlimited: boolean;
  activeLlm: string | null;
  groups: AiCapabilityGroup[];
  templates: AiChannelTemplate[];
  imageSizes: string[];
  providers: AiProviderItem[];
}

function defaultGroups(): AiCapabilityGroup[] {
  return [
    {
      id: "dialogue",
      label: t("智能对话与导演"),
      desc: t("驱动全局 AI 助手、特效与动作规划（未配 Key 时默认走本地 Agent 命令行）"),
    },
    {
      id: "image",
      label: t("图像与四视图生成"),
      desc: t("只有文字描述时先绘制白底四视图、概念图与参考素材"),
    },
    {
      id: "model3d",
      label: t("3D 资产生成"),
      desc: t("直连文生/图生 3D 模型生成与绑骨贴图引擎"),
    },
    {
      id: "multimodal",
      label: t("视觉与多模态扩展"),
      desc: t("视觉审图、外部动作生成或音频合成扩展接口"),
    },
  ];
}

function protocolOptions(): Record<AiCapability, Array<{ value: string; label: string }>> {
  return {
    dialogue: [
      { value: "openai", label: t("通用兼容协议（OpenAI 兼容规范）") },
      { value: "anthropic", label: t("Anthropic Messages 原生协议") },
      { value: "gemini", label: t("Google AI Studio 原生协议") },
      { value: "ollama", label: t("本机离线推理（Ollama / LM Studio）") },
    ],
    image: [
      { value: "openai_image", label: t("OpenAI 图像接口（/images/generations）") },
      { value: "gemini_image", label: t("Google Gemini 图像模型") },
      { value: "mcp_image", label: t("自定义生图 MCP 扩展（HTTP / stdio）") },
    ],
    model3d: [
      { value: "tripo", label: t("Tripo3D 开放接口") },
      { value: "meshy", label: t("Meshy 开放接口") },
      { value: "openai", label: t("自定义兼容接口") },
    ],
    multimodal: [
      { value: "openai", label: t("通用视觉多模态兼容协议") },
      { value: "gemini", label: t("Google 多模态原生协议") },
      { value: "anthropic", label: t("Anthropic 视觉原生协议") },
      { value: "ollama", label: t("本机多模态服务（Ollama）") },
    ],
  };
}

function protocolShortBadge(protocol: string): string {
  if (protocol === "openai") return t("通用兼容");
  if (protocol === "openai_image") return t("OpenAI 生图");
  if (protocol === "gemini_image") return t("Gemini 生图");
  if (protocol === "mcp_image") return t("生图 MCP");
  if (protocol === "anthropic") return "Anthropic";
  if (protocol === "gemini") return "Gemini";
  if (protocol === "ollama") return t("本机离线");
  if (protocol === "tripo") return "Tripo3D";
  if (protocol === "meshy") return "Meshy";
  return protocol;
}

function groupIcon(cap: AiCapability) {
  if (cap === "dialogue") return <MessageSquareCode size={14} />;
  if (cap === "image") return <Sparkles size={14} />;
  if (cap === "model3d") return <Box size={14} />;
  return <Layers size={14} />;
}

export default function AiKeyModal({
  open,
  onClose,
  onChanged,
  focusProviderId,
  embedded = false,
}: {
  open: boolean;
  onClose: () => void;
  onChanged?: (res: AiKeysResponse) => void;
  /** open on this channel (e.g. "tripo_api") instead of the active chat model */
  focusProviderId?: string;
  /** render inside the settings window without its own modal frame, scrim, or header */
  embedded?: boolean;
}) {
  const t = useT();
  const [loading, setLoading] = useState(false);
  const [capability, setCapability] = useState<AiCapability>("dialogue");
  const [serverGroups, setServerGroups] = useState<AiCapabilityGroup[] | null>(null);
  const groups = serverGroups ?? defaultGroups();
  const [templates, setTemplates] = useState<AiChannelTemplate[]>([]);
  const [imageSizes, setImageSizes] = useState<string[]>([]);
  const [providers, setProviders] = useState<AiProviderItem[]>([]);

  const [selectedId, setSelectedId] = useState<string>("openai_compatible");
  const [isCreating, setIsCreating] = useState(false);

  // Live form state
  const [nameInput, setNameInput] = useState("");
  const [protocolInput, setProtocolInput] = useState("openai");
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [showKey, setShowKey] = useState(false);
  const [baseUrlInput, setBaseUrlInput] = useState("");
  const [modelInput, setModelInput] = useState("");
  const [imageSizeInput, setImageSizeInput] = useState("");

  // Live model discovery picker state
  const [fetchedModels, setFetchedModels] = useState<string[]>([]);
  const [modelSearch, setModelSearch] = useState("");
  const [fetchingModels, setFetchingModels] = useState(false);
  const [lastLatencyMs, setLastLatencyMs] = useState<number | null>(null);
  const [agentCliCaps, setAgentCliCaps] = useState<{
    preferredCli: string;
    activeCli?: string | null;
    activeCliLabel?: string | null;
    cliOrder?: string[];
    clis?: Record<string, { id?: string; label?: string; binary?: string; installed: boolean; configured?: boolean; path?: string | null; sandbox?: "restricted" | "unrestricted"; sandboxReason?: string; unrestrictedAllowed?: boolean }>;
    customCli?: { name: string; command: string; args: string };
    timeoutMinutes?: number;
    componentParallelMode?: "auto" | "off";
    componentParallelConcurrency?: number;
  } | null>(null);
  const [savingCli, setSavingCli] = useState(false);
  const [timeoutMinutesInput, setTimeoutMinutesInput] = useState("60");
  const [parallelConcurrencyInput, setParallelConcurrencyInput] = useState("3");
  const [showCustomCliForm, setShowCustomCliForm] = useState(false);
  const [customCliName, setCustomCliName] = useState("");
  const [customCliCommand, setCustomCliCommand] = useState("");
  const [customCliArgs, setCustomCliArgs] = useState("");

  const loadAgentCliCaps = useCallback(() => {
    void apiJson<{
      preferredCli: string;
      activeCli?: string | null;
      activeCliLabel?: string | null;
      cliOrder?: string[];
      clis?: Record<string, { id?: string; label?: string; binary?: string; installed: boolean; configured?: boolean; path?: string | null; sandbox?: "restricted" | "unrestricted"; sandboxReason?: string; unrestrictedAllowed?: boolean }>;
      customCli?: { name: string; command: string; args: string };
      timeoutMinutes?: number;
      componentParallelMode?: "auto" | "off";
      componentParallelConcurrency?: number;
    }>("/production/agent-model/capabilities")
      .then((res) => {
        setAgentCliCaps(res);
        setCustomCliName(res.customCli?.name ?? "");
        setCustomCliCommand(res.customCli?.command ?? "");
        setCustomCliArgs(res.customCli?.args ?? "");
        if (typeof res.timeoutMinutes === "number" && Number.isFinite(res.timeoutMinutes)) {
          setTimeoutMinutesInput(String(res.timeoutMinutes));
        }
        if (typeof res.componentParallelConcurrency === "number" && Number.isFinite(res.componentParallelConcurrency)) {
          setParallelConcurrencyInput(String(res.componentParallelConcurrency));
        }
        if (res.preferredCli === "custom") {
          setShowCustomCliForm(true);
        }
      })
      .catch((err) => {
        setStatusMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
      });
  }, []);

  useEffect(() => {
    loadAgentCliCaps();
  }, [loadAgentCliCaps]);

  async function handleSaveAgentCli(nextCli: string) {
    if (nextCli === "custom" && !customCliCommand.trim()) {
      setShowCustomCliForm(true);
      setAgentCliCaps((prev) => (prev ? { ...prev, preferredCli: "custom" } : { preferredCli: "custom" }));
      return;
    }
    setSavingCli(true);
    try {
      await apiJson("/production/agent-model/settings", {
        method: "PUT",
        body: JSON.stringify({
          preferredCli: nextCli,
          ...(nextCli === "custom"
            ? {
                customCliName: customCliName.trim(),
                customCliCommand: customCliCommand.trim(),
                customCliArgs: customCliArgs.trim(),
              }
            : {}),
        }),
      });
      loadAgentCliCaps();
      window.dispatchEvent(new CustomEvent("studio-agent-cli-updated"));
      const label = nextCli === "auto"
        ? t("自动探测")
        : agentCliCaps?.clis?.[nextCli]?.label || nextCli;
      setStatusMsg({ ok: true, text: t("已保存本地 Agent 命令行设置（{cli}）", { cli: label }) });
    } catch (err) {
      setStatusMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setSavingCli(false);
    }
  }

  async function handleAllowUnrestricted(cliId: string, allowed: boolean) {
    setSavingCli(true);
    try {
      await apiJson("/production/agent-model/settings", {
        method: "PUT",
        body: JSON.stringify({ allowUnrestricted: { [cliId]: allowed } }),
      });
      loadAgentCliCaps();
      window.dispatchEvent(new CustomEvent("studio-agent-cli-updated"));
    } catch (err) {
      setStatusMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setSavingCli(false);
    }
  }

  async function handleSaveTimeoutMinutes(rawVal: string) {
    const parsed = Math.max(1, Math.min(240, Math.round(Number(rawVal) || 60)));
    setTimeoutMinutesInput(String(parsed));
    if (agentCliCaps?.timeoutMinutes === parsed) return;
    setSavingCli(true);
    try {
      await apiJson("/production/agent-model/settings", {
        method: "PUT",
        body: JSON.stringify({ timeoutMinutes: parsed }),
      });
      loadAgentCliCaps();
      window.dispatchEvent(new CustomEvent("studio-agent-cli-updated"));
      setStatusMsg({ ok: true, text: t("已保存 Agent 超时时间（{minutes} 分钟）", { minutes: parsed }) });
    } catch (err) {
      setStatusMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setSavingCli(false);
    }
  }

  async function handleSaveParallelMode(mode: "auto" | "off") {
    if ((agentCliCaps?.componentParallelMode ?? "off") === mode) return;
    setSavingCli(true);
    try {
      await apiJson("/production/agent-model/settings", {
        method: "PUT",
        body: JSON.stringify({ componentParallelMode: mode }),
      });
      loadAgentCliCaps();
      window.dispatchEvent(new CustomEvent("studio-agent-cli-updated"));
      setStatusMsg({
        ok: true,
        text: mode === "auto" ? t("组件并行建模已设为自动") : t("组件并行建模已关闭"),
      });
    } catch (err) {
      setStatusMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setSavingCli(false);
    }
  }

  async function handleSaveParallelConcurrency(rawVal: string) {
    const parsed = Math.max(1, Math.min(8, Math.round(Number(rawVal) || 3)));
    setParallelConcurrencyInput(String(parsed));
    if ((agentCliCaps?.componentParallelConcurrency ?? 3) === parsed) return;
    setSavingCli(true);
    try {
      await apiJson("/production/agent-model/settings", {
        method: "PUT",
        body: JSON.stringify({ componentParallelConcurrency: parsed }),
      });
      loadAgentCliCaps();
      window.dispatchEvent(new CustomEvent("studio-agent-cli-updated"));
      setStatusMsg({ ok: true, text: t("组件并行并发数已设为 {n}", { n: parsed }) });
    } catch (err) {
      setStatusMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setSavingCli(false);
    }
  }

  async function handleSaveCustomCli() {
    if (!customCliCommand.trim()) {
      setStatusMsg({ ok: false, text: t("请先填写自定义 Agent 可执行命令或路径") });
      return;
    }
    setSavingCli(true);
    try {
      await apiJson("/production/agent-model/settings", {
        method: "PUT",
        body: JSON.stringify({
          preferredCli: "custom",
          customCliName: customCliName.trim(),
          customCliCommand: customCliCommand.trim(),
          customCliArgs: customCliArgs.trim(),
        }),
      });
      loadAgentCliCaps();
      window.dispatchEvent(new CustomEvent("studio-agent-cli-updated"));
      setStatusMsg({
        ok: true,
        text: t("已保存本地 Agent 命令行设置（{cli}）", {
          cli: customCliName.trim() || customCliCommand.trim(),
        }),
      });
    } catch (err) {
      setStatusMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setSavingCli(false);
    }
  }

  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [statusMsg, setStatusMsg] = useState<{ ok: boolean; text: string } | null>(null);

  function syncFormFromProvider(p: AiProviderItem) {
    setIsCreating(false);
    setSelectedId(p.id);
    setNameInput(tc(p.name));
    setProtocolInput(p.protocol);
    setApiKeyInput("");
    setShowKey(false);
    setBaseUrlInput(p.baseUrl);
    setModelInput(p.model);
    setImageSizeInput(p.imageSize);
    setFetchedModels(p.cachedModels ?? []);
    setModelSearch("");
    setLastLatencyMs(null);
    setStatusMsg(null);
  }

  function startCreateChannel(cap: AiCapability) {
    setIsCreating(true);
    setSelectedId("");
    setCapability(cap);
    const defaultProto = cap === "model3d" ? "tripo" : cap === "image" ? "openai_image" : "openai";
    const defaultUrl =
      cap === "model3d"
        ? "https://openapi.tripo3d.ai/v3"
        : cap === "image"
          ? "https://api.openai.com/v1"
          : "https://api.deepseek.com/v1";
    setNameInput("");
    setProtocolInput(defaultProto);
    setApiKeyInput("");
    setShowKey(false);
    setBaseUrlInput(defaultUrl);
    setModelInput("");
    setImageSizeInput("");
    setFetchedModels([]);
    setModelSearch("");
    setLastLatencyMs(null);
    setStatusMsg(null);
  }

  async function loadProviders(preserveSelected = true, forceSelectId?: string) {
    setLoading(true);
    try {
      const res = await apiJson<AiKeysResponse>("/production/ai/keys");
      const list = res.providers ?? [];
      setProviders(list);
      if (res.groups?.length) setServerGroups(res.groups);
      if (res.templates?.length) setTemplates(res.templates);
      setImageSizes(res.imageSizes ?? []);
      onChanged?.(res);

      if (forceSelectId) {
        const found = list.find((p) => p.id === forceSelectId);
        if (found) {
          setCapability(found.capability);
          syncFormFromProvider(found);
          return;
        }
      }

      if (!preserveSelected) {
        const firstActive = list.find((p) => p.isActive) ?? list[0];
        if (firstActive) {
          setCapability(firstActive.capability);
          syncFormFromProvider(firstActive);
        }
      } else {
        const cur = list.find((p) => p.id === selectedId);
        if (cur) {
          setNameInput(tc(cur.name));
          setProtocolInput(cur.protocol);
          setBaseUrlInput(cur.baseUrl);
          setModelInput(cur.model);
          setImageSizeInput(cur.imageSize);
          if (cur.cachedModels?.length && fetchedModels.length === 0) {
            setFetchedModels(cur.cachedModels);
          }
        }
      }
    } catch (err) {
      setStatusMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    if (!open) return;
    void loadProviders(false, focusProviderId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  const filteredProviders = useMemo(
    () => providers.filter((p) => p.capability === capability),
    [providers, capability],
  );

  const currentProvider = useMemo(
    () => (isCreating ? null : providers.find((p) => p.id === selectedId) ?? filteredProviders[0] ?? null),
    [isCreating, providers, selectedId, filteredProviders],
  );

  const visibleTemplates = useMemo(
    () => templates.filter((t) => t.capability === capability),
    [templates, capability],
  );

  const filteredModels = useMemo(() => {
    const q = modelSearch.trim().toLowerCase();
    if (!q) return fetchedModels;
    return fetchedModels.filter((m) => m.toLowerCase().includes(q));
  }, [fetchedModels, modelSearch]);

  if (!open) return null;

  const activeGroup = groups.find((g) => g.id === capability) ?? defaultGroups()[0];
  const requiresKey = protocolInput !== "ollama";

  function applyTemplate(tpl: AiChannelTemplate) {
    if (isCreating || !nameInput.trim()) {
      setNameInput(tc(tpl.label));
    }
    setProtocolInput(tpl.protocol);
    setBaseUrlInput(tpl.baseUrl);
    setModelInput(tpl.model);
    setStatusMsg({ ok: true, text: t("已套用「{name}」连接模板，填入密钥后可一键拉取模型列表", { name: tc(tpl.label) }) });
  }

  async function handleFetchModels() {
    setFetchingModels(true);
    setStatusMsg(null);
    try {
      const res = await apiJson<{
        ok: boolean;
        models: string[];
        count: number;
        latencyMs?: number;
        message: string;
      }>(
        "/production/ai/keys/models",
        post({
          providerId: currentProvider?.id || undefined,
          apiKey: apiKeyInput.trim() || undefined,
          baseUrl: baseUrlInput.trim() || undefined,
          protocol: protocolInput,
        }),
      );
      setLastLatencyMs(typeof res.latencyMs === "number" ? res.latencyMs : null);
      if (res.ok) {
        setFetchedModels(res.models ?? []);
        setModelSearch("");
        if (!modelInput.trim() && res.models?.length) {
          setModelInput(res.models[0]);
        }
        setStatusMsg({ ok: true, text: res.message });
      } else {
        setStatusMsg({ ok: false, text: res.message });
      }
    } catch (err) {
      setStatusMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setFetchingModels(false);
    }
  }

  async function handleSave(setAsActive: boolean) {
    // The field shows a built-in channel or template name in the interface language; an unchanged
    // name is saved as its stored (canonical) text, never as the translation.
    const typed = nameInput.trim();
    const cleanName =
      [currentProvider?.name, ...templates.map((tpl) => tpl.label)].find((c) => c && tc(c) === typed && c !== typed) ?? typed;
    if (isCreating && !cleanName) {
      setStatusMsg({ ok: false, text: t("请先为新渠道填写一个名称（如：DeepSeek 主力 / 自建服务）") });
      return;
    }
    setSaving(true);
    setStatusMsg(null);
    try {
      const targetId = isCreating
        ? `ch_${Date.now().toString(36)}`
        : currentProvider?.id || `ch_${Date.now().toString(36)}`;

      const res = await apiJson<AiKeysResponse>(
        "/production/ai/keys",
        post({
          providerId: targetId,
          name: cleanName || currentProvider?.name,
          capability,
          protocol: protocolInput,
          apiKey: apiKeyInput.trim() || undefined,
          baseUrl: baseUrlInput.trim() || currentProvider?.defaultBaseUrl,
          model: modelInput.trim() || currentProvider?.defaultModel,
          cachedModels: fetchedModels.length ? fetchedModels : undefined,
          imageSize: capability === "image" ? imageSizeInput : undefined,
          enabled: true,
          setActive: setAsActive,
        }),
      );
      setProviders(res.providers ?? []);
      onChanged?.(res);
      setApiKeyInput("");
      const savedEntry = (res.providers ?? []).find((p) => p.id === targetId);
      if (savedEntry) {
        syncFormFromProvider(savedEntry);
      }
      const savedName = tc(cleanName || savedEntry?.shortName) || targetId;
      setStatusMsg({
        ok: true,
        text: setAsActive
          ? t("已加密保存「{name}」配置并设为当前默认引擎", { name: savedName })
          : t("已加密保存「{name}」配置", { name: savedName }),
      });
    } catch (err) {
      setStatusMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setSaving(false);
    }
  }

  async function handleTest() {
    if (!currentProvider && isCreating) {
      await handleFetchModels();
      return;
    }
    if (!currentProvider) return;
    setTesting(true);
    setStatusMsg(null);
    try {
      const res = await apiJson<{
        ok: boolean;
        message: string;
        models?: string[];
        latencyMs?: number;
      }>(
        "/production/ai/keys/test",
        post({
          providerId: currentProvider.id,
          apiKey: apiKeyInput.trim() || undefined,
          baseUrl: baseUrlInput.trim() || undefined,
          protocol: protocolInput,
        }),
      );
      if (typeof res.latencyMs === "number") setLastLatencyMs(res.latencyMs);
      if (res.models?.length) setFetchedModels(res.models);
      setStatusMsg({ ok: res.ok, text: res.message });
    } catch (err) {
      setStatusMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setTesting(false);
    }
  }

  async function handleClearKey() {
    if (!currentProvider) return;
    setSaving(true);
    setStatusMsg(null);
    try {
      const res = await apiJson<AiKeysResponse>(
        "/production/ai/keys",
        post({ providerId: currentProvider.id, clearKey: true }),
      );
      setProviders(res.providers ?? []);
      onChanged?.(res);
      setApiKeyInput("");
      setStatusMsg({ ok: true, text: t("已清除「{name}」本地密钥", { name: tc(currentProvider.shortName) }) });
    } catch (err) {
      setStatusMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setSaving(false);
    }
  }

  async function handleDeleteChannel() {
    if (!currentProvider || currentProvider.builtin) return;
    setSaving(true);
    setStatusMsg(null);
    try {
      const res = await apiJson<AiKeysResponse>(
        `/production/ai/keys/${encodeURIComponent(currentProvider.id)}`,
        { method: "DELETE" },
      );
      const nextList = res.providers ?? [];
      setProviders(nextList);
      onChanged?.(res);
      const fallback = nextList.find((p) => p.capability === capability) ?? nextList[0];
      if (fallback) syncFormFromProvider(fallback);
      else startCreateChannel(capability);
      setStatusMsg({ ok: true, text: t("已删除自定义渠道「{name}」", { name: tc(currentProvider.shortName) }) });
    } catch (err) {
      setStatusMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setSaving(false);
    }
  }

  const body = (
    <>
        <div className="as-byok-banner">
          <ShieldCheck size={15} />
          <span>{t("接入自有 API Key、本机模型或 MCP 扩展将直连对应服务，本地密钥经系统级加密保存。")}</span>
        </div>

        {agentCliCaps && (() => {
          const order = agentCliCaps.cliOrder ?? ["antigravity", "claude", "codex", "gemini", "cursor", "opencode", "qwen", "copilot", "custom"];
          const installedLabels = order
            .map((id) => agentCliCaps.clis?.[id])
            .filter((item): item is NonNullable<typeof item> => Boolean(item?.installed))
            .map((item) => item.label || item.id || "");
          const chosenId = agentCliCaps.preferredCli === "auto" ? agentCliCaps.activeCli ?? "" : agentCliCaps.preferredCli;
          const chosen = agentCliCaps.clis?.[chosenId];
          const unrestricted = chosen?.sandbox === "unrestricted" ? chosen : null;
          return (
            <div
              style={{
                display: "flex",
                flexDirection: "column",
                gap: 8,
                padding: "8px 14px",
                margin: "0 16px 8px",
                borderRadius: 8,
                background: "var(--bg-raised)",
                border: "1px solid var(--line)",
                fontSize: 12,
              }}
            >
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10, flexWrap: "wrap" }}>
                <div style={{ minWidth: 0 }}>
                  <strong>{t("本地 Agent 命令行（全局助手与全模块共用）")}</strong>
                  <span style={{ marginLeft: 8, opacity: 0.78 }}>
                    {installedLabels.length > 0
                      ? t("已检测到：{list}", { list: installedLabels.join(" · ") })
                      : t("未检测到已安装的主流 Agent CLI")}
                  </span>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  <select
                    aria-label={t("指定本地 Agent 命令行")}
                    value={agentCliCaps.preferredCli}
                    disabled={savingCli}
                    onChange={(e) => {
                      const val = e.target.value;
                      if (val === "custom") setShowCustomCliForm(true);
                      void handleSaveAgentCli(val);
                    }}
                    style={{
                      background: "var(--bg-raised)",
                      color: "var(--text-1)",
                      border: "1px solid var(--line-strong)",
                      borderRadius: 6,
                      padding: "4px 8px",
                      fontSize: 12,
                    }}
                  >
                    <option value="auto">{t("自动探测（优先已安装的 Agent）")}</option>
                    {order.filter((id) => id !== "custom").map((id) => {
                      const info = agentCliCaps.clis?.[id];
                      const label = info?.label || id;
                      const bin = info?.binary || id;
                      const tag = info?.installed ? t("已安装") : t("未安装");
                      return (
                        <option key={id} value={id}>
                          {`${label} (${bin}) · ${tag}`}
                        </option>
                      );
                    })}
                    <option value="custom">
                      {agentCliCaps.clis?.custom?.configured
                        ? t("自定义：{name}", { name: agentCliCaps.clis.custom.label || customCliCommand || t("自定义 Agent") })
                        : t("自定义 Agent 命令行…")}
                    </option>
                  </select>
                  <label
                    style={{ display: "inline-flex", alignItems: "center", gap: 4, color: "var(--text-2)", whiteSpace: "nowrap" }}
                    title={t("单次 Agent 命令行最长运行时间（1–240 分钟）")}
                  >
                    <span>{t("超时")}</span>
                    <input
                      type="number"
                      min={1}
                      max={240}
                      step={5}
                      aria-label={t("Agent 超时时间（分钟）")}
                      value={timeoutMinutesInput}
                      disabled={savingCli}
                      onChange={(e) => setTimeoutMinutesInput(e.target.value)}
                      onBlur={(e) => void handleSaveTimeoutMinutes(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") {
                          e.preventDefault();
                          void handleSaveTimeoutMinutes((e.target as HTMLInputElement).value);
                        }
                      }}
                      style={{
                        width: 56,
                        background: "var(--bg-base)",
                        color: "var(--text-1)",
                        border: "1px solid var(--line-strong)",
                        borderRadius: 6,
                        padding: "3px 6px",
                        fontSize: 12,
                        textAlign: "right",
                      }}
                    />
                    <span>{t("分钟")}</span>
                  </label>
                  <label
                    style={{ display: "inline-flex", alignItems: "center", gap: 4, color: "var(--text-2)", whiteSpace: "nowrap" }}
                    title={t("仅适用于旧版组件任务。建模工作流自动并行，可在运行进度中查看并发上限。")}
                  >
                    <span>{t("旧版组件并行")}</span>
                    <select
                      aria-label={t("旧版组件并行")}
                      value={agentCliCaps?.componentParallelMode ?? "off"}
                      disabled={savingCli}
                      onChange={(e) => void handleSaveParallelMode(e.target.value as "auto" | "off")}
                      style={{
                        background: "var(--bg-base)",
                        color: "var(--text-1)",
                        border: "1px solid var(--line-strong)",
                        borderRadius: 6,
                        padding: "3px 6px",
                        fontSize: 12,
                      }}
                    >
                      <option value="auto">{t("自动")}</option>
                      <option value="off">{t("关闭")}</option>
                    </select>
                  </label>
                  {(agentCliCaps?.componentParallelMode ?? "off") !== "off" && (
                    <label
                      style={{ display: "inline-flex", alignItems: "center", gap: 4, color: "var(--text-2)", whiteSpace: "nowrap" }}
                      title={t("同时运行的组件建模进程上限（1–8，1 表示顺序执行）")}
                    >
                      <span>{t("并发上限")}</span>
                      <input
                        type="number"
                        min={1}
                        max={8}
                        step={1}
                        aria-label={t("组件并行并发上限")}
                        value={parallelConcurrencyInput}
                        disabled={savingCli}
                        onChange={(e) => setParallelConcurrencyInput(e.target.value)}
                        onBlur={(e) => void handleSaveParallelConcurrency(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") {
                            e.preventDefault();
                            void handleSaveParallelConcurrency((e.target as HTMLInputElement).value);
                          }
                        }}
                        style={{
                          width: 48,
                          background: "var(--bg-base)",
                          color: "var(--text-1)",
                          border: "1px solid var(--line-strong)",
                          borderRadius: 6,
                          padding: "3px 6px",
                          fontSize: 12,
                          textAlign: "right",
                        }}
                      />
                    </label>
                  )}
                  <button
                    type="button"
                    className="btn btn-quiet"
                    style={{ padding: "4px 8px", fontSize: 12 }}
                    onClick={() => setShowCustomCliForm((v) => !v)}
                  >
                    {showCustomCliForm ? t("收起自定义") : t("自定义 CLI")}
                  </button>
                </div>
              </div>
              {unrestricted && (
                <label style={{ display: "flex", alignItems: "flex-start", gap: 6, color: "var(--warning)" }}>
                  <input
                    type="checkbox"
                    checked={Boolean(unrestricted.unrestrictedAllowed)}
                    disabled={savingCli}
                    onChange={(e) => void handleAllowUnrestricted(chosenId, e.target.checked)}
                  />
                  <span>
                    <strong>{t("允许 {label} 无限制运行", { label: unrestricted.label || chosenId })}</strong>
                    {" "}
                    {t("它无法限制权限，运行时可以执行任意命令、读写你电脑上的任何文件；参考图或文件里的恶意指令也可能被执行。原因：{reason}", { reason: unrestricted.sandboxReason ?? "" })}
                  </span>
                </label>
              )}
              {showCustomCliForm && (
                <div style={{ display: "flex", flexDirection: "column", gap: 6, paddingTop: 6, borderTop: "1px solid var(--line)" }}>
                  <div style={{ display: "grid", gridTemplateColumns: "140px 1fr 1.4fr auto", gap: 6, alignItems: "center" }}>
                    <input
                      type="text"
                      value={customCliName}
                      onChange={(e) => setCustomCliName(e.target.value)}
                      placeholder={t("显示名称（可选）")}
                      aria-label={t("自定义 Agent 显示名称")}
                      style={{
                        background: "var(--bg-base)",
                        color: "var(--text-1)",
                        border: "1px solid var(--line-strong)",
                        borderRadius: 6,
                        padding: "5px 8px",
                        fontSize: 12,
                      }}
                    />
                    <input
                      type="text"
                      value={customCliCommand}
                      onChange={(e) => setCustomCliCommand(e.target.value)}
                      placeholder={t("可执行命令或路径（如 my-agent）")}
                      aria-label={t("自定义 Agent 可执行命令")}
                      style={{
                        background: "var(--bg-base)",
                        color: "var(--text-1)",
                        border: "1px solid var(--line-strong)",
                        borderRadius: 6,
                        padding: "5px 8px",
                        fontSize: 12,
                      }}
                    />
                    <input
                      type="text"
                      value={customCliArgs}
                      onChange={(e) => setCustomCliArgs(e.target.value)}
                      placeholder={t("参数模板（默认：{tpl}）", { tpl: "-p {prompt}" })}
                      aria-label={t("自定义 Agent 参数模板")}
                      style={{
                        background: "var(--bg-base)",
                        color: "var(--text-1)",
                        border: "1px solid var(--line-strong)",
                        borderRadius: 6,
                        padding: "5px 8px",
                        fontSize: 12,
                      }}
                    />
                    <button
                      type="button"
                      className="btn btn-secondary"
                      disabled={savingCli}
                      style={{ padding: "5px 10px", fontSize: 12 }}
                      onClick={() => void handleSaveCustomCli()}
                    >
                      {t("保存并启用")}
                    </button>
                  </div>
                  <div style={{ opacity: 0.72, fontSize: 11 }}>
                    {t("支持占位符：{vars}；同时自动注入环境变量 ASSETSTUDIO_MCP_URL / ASSETSTUDIO_MCP_TOKEN / ASSETSTUDIO_MCP_CONFIG。", {
                      vars: "{prompt} {prompt_file} {mcp_url} {mcp_token} {mcp_config} {job_dir}",
                    })}
                  </div>
                </div>
              )}
            </div>
          );
        })()}
        {embedded && (
          <div
            style={{
              padding: "8px 14px",
              margin: "0 16px 8px",
              borderRadius: 8,
              background: "var(--bg-raised)",
              border: "1px solid var(--line)",
            }}
          >
            <EngineFoldersSection />
          </div>
        )}

        <div className="as-cap-tabs" role="tablist" aria-label={t("AI 能力场景分类")}>
          {groups.map((grp) => {
            const count = providers.filter((p) => p.capability === grp.id && p.configured).length;
            const total = providers.filter((p) => p.capability === grp.id).length;
            const active = capability === grp.id;
            return (
              <button
                key={grp.id}
                type="button"
                role="tab"
                aria-selected={active}
                className={`as-cap-tab ${active ? "active" : ""}`}
                onClick={() => {
                  setCapability(grp.id);
                  const list = providers.filter((p) => p.capability === grp.id);
                  const pick = list.find((p) => p.isActive) ?? list[0];
                  if (pick) syncFormFromProvider(pick);
                  else startCreateChannel(grp.id);
                }}
              >
                <span className="as-cap-tab-top">
                  {groupIcon(grp.id)}
                  <strong>{tc(grp.label)}</strong>
                  <span className="as-cap-count">
                    {count}/{total}
                  </span>
                </span>
                <small>{tc(grp.desc)}</small>
              </button>
            );
          })}
        </div>

        <div className="as-key-layout as-key-layout-v2">
          <div className="as-key-sidebar">
            <button
              type="button"
              className={`as-add-channel-btn ${isCreating ? "active" : ""}`}
              onClick={() => startCreateChannel(capability)}
            >
              <Plus size={14} /> {t("新增自定义渠道")}
            </button>

            <div className="as-key-list">
              {loading && providers.length === 0 ? (
                <div className="as-empty-mini">{t("加载能力渠道中…")}</div>
              ) : (
                filteredProviders.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    className={`as-key-provider-item ${!isCreating && currentProvider?.id === p.id ? "active" : ""}`}
                    onClick={() => syncFormFromProvider(p)}
                  >
                    <div className="as-key-provider-top">
                      <strong>{tc(p.shortName)}</strong>
                      {p.isActive && <span className="as-badge-accent">{t("当前默认")}</span>}
                      {!p.isActive && p.configured && <span className="as-badge-ok">{t("已就绪")}</span>}
                    </div>
                    <div className="as-key-provider-subrow">
                      <span className="as-proto-tag">{protocolShortBadge(p.protocol)}</span>
                      <span className="as-key-provider-model" title={p.model || p.baseUrl}>
                        {p.model || t("未指定模型")}
                      </span>
                    </div>
                  </button>
                ))
              )}
            </div>
          </div>

          <div className="as-key-editor as-key-editor-v2">
            <div className="as-key-editor-head">
              <div className="as-key-editor-title">
                <h4>{isCreating ? t("新增「{name}」渠道", { name: tc(activeGroup.label) }) : tc(currentProvider?.name)}</h4>
                {lastLatencyMs !== null && (
                  <span className="as-latency-badge">{lastLatencyMs} ms</span>
                )}
              </div>
              <p>
                {isCreating
                  ? t("支持任意第三方聚合站、官方接口或本地推理服务，填入地址与密钥后点击一键拉取模型列表。")
                  : tc(currentProvider?.hint)}
              </p>
            </div>

            {visibleTemplates.length > 0 && (
              <div className="as-compat-presets">
                <span>{t("快捷模板：")}</span>
                {visibleTemplates.map((tpl) => (
                  <button
                    key={tpl.templateId}
                    type="button"
                    className="as-chip-btn"
                    onClick={() => applyTemplate(tpl)}
                  >
                    {tc(tpl.label)}
                  </button>
                ))}
              </div>
            )}

            <div className="as-field-grid-2">
              <label className="as-field">
                <span>{t("渠道名称")}</span>
                <input
                  type="text"
                  value={nameInput}
                  onChange={(e) => setNameInput(e.target.value)}
                  placeholder={t("例如：主力云端对话 / 自建服务 / 本机算力")}
                />
              </label>

              <label className="as-field">
                <span>{t("接口协议规范")}</span>
                <select
                  value={protocolInput}
                  onChange={(e) => setProtocolInput(e.target.value)}
                >
                  {(protocolOptions()[capability] ?? protocolOptions().dialogue).map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {requiresKey && (
              <label className="as-field">
                <span>
                  API Key{" "}
                  {!isCreating && currentProvider?.maskedKey ? (
                    <em>{t("（已本地加密保存：{key}）", { key: currentProvider.maskedKey })}</em>
                  ) : null}
                </span>
                <div className="as-input-with-action">
                  <input
                    type={showKey ? "text" : "password"}
                    value={apiKeyInput}
                    onChange={(e) => setApiKeyInput(e.target.value)}
                    placeholder={
                      !isCreating && currentProvider?.maskedKey
                        ? t("留空保持现有密钥不变，或粘贴新密钥覆盖")
                        : tc(currentProvider?.placeholder) || "sk-..."
                    }
                    autoComplete="off"
                  />
                  <button
                    type="button"
                    className="as-input-icon-btn"
                    title={showKey ? t("隐藏密钥") : t("显示密钥")}
                    onClick={() => setShowKey((v) => !v)}
                  >
                    {showKey ? <EyeOff size={14} /> : <Eye size={14} />}
                  </button>
                </div>
              </label>
            )}

            <label className="as-field">
              <span>{t("接口地址（Base URL）")}</span>
              <input
                type="text"
                value={baseUrlInput}
                onChange={(e) => setBaseUrlInput(e.target.value)}
                placeholder={currentProvider?.defaultBaseUrl || "https://api.example.com/v1"}
              />
            </label>

            <div className="as-field">
              <span>{t("模型名称（Model ID）")}</span>
              <div className="as-model-input-row">
                <input
                  type="text"
                  value={modelInput}
                  onChange={(e) => setModelInput(e.target.value)}
                  placeholder={currentProvider?.defaultModel || t("输入模型名或点击右侧一键获取")}
                />
                <button
                  type="button"
                  className="btn-secondary as-fetch-models-btn"
                  disabled={fetchingModels}
                  onClick={() => void handleFetchModels()}
                >
                  {fetchingModels ? (
                    <Loader2 size={13} className="spin" />
                  ) : (
                    <RefreshCw size={13} />
                  )}
                  <span>{fetchingModels ? t("拉取中…") : t("一键获取模型列表")}</span>
                </button>
              </div>
            </div>

            {capability === "image" && (
              <label className="as-field">
                <span>{t("图片尺寸")}</span>
                <select value={imageSizeInput} onChange={(e) => setImageSizeInput(e.target.value)}>
                  <option value="">{t("自动")}</option>
                  {imageSizes.map((size) => (
                    <option key={size} value={size}>
                      {size.replace("x", " × ")}
                    </option>
                  ))}
                </select>
              </label>
            )}

            {fetchedModels.length > 0 && (
              <div className="as-model-picker" aria-label={t("远端可用模型列表")}>
                <div className="as-model-picker-head">
                  <div className="as-model-picker-search">
                    <Search size={12} />
                    <input
                      type="text"
                      value={modelSearch}
                      onChange={(e) => setModelSearch(e.target.value)}
                      placeholder={t("筛选可用模型（共 {n} 个）…", { n: fetchedModels.length })}
                    />
                    {modelSearch && (
                      <button type="button" onClick={() => setModelSearch("")} aria-label={t("清空模型搜索")}>
                        <X size={11} />
                      </button>
                    )}
                  </div>
                  <span className="as-model-picker-count">
                    {t("显示 {shown} / {total}", { shown: filteredModels.length, total: fetchedModels.length })}
                  </span>
                </div>
                <div className="as-model-picker-list">
                  {filteredModels.slice(0, 120).map((m) => {
                    const selected = modelInput.trim() === m;
                    return (
                      <button
                        key={m}
                        type="button"
                        className={`as-model-chip ${selected ? "selected" : ""}`}
                        onClick={() => setModelInput(m)}
                        title={m}
                      >
                        {selected && <Check size={11} />}
                        <span>{m}</span>
                      </button>
                    );
                  })}
                  {filteredModels.length === 0 && (
                    <div className="as-empty-mini">{t("未找到匹配「{query}」的模型", { query: modelSearch })}</div>
                  )}
                </div>
              </div>
            )}

            {statusMsg && (
              <div className={`as-status-box ${statusMsg.ok ? "ok" : "err"}`}>
                {statusMsg.ok ? <CheckCircle2 size={15} /> : <AlertCircle size={15} />}
                <span>{statusMsg.text}</span>
              </div>
            )}

            <div className="as-key-actions">
              {capability === "dialogue" ? (
                <button
                  type="button"
                  className="btn-primary"
                  disabled={saving}
                  onClick={() => void handleSave(true)}
                >
                  {saving ? <Loader2 size={14} className="spin" /> : <Sparkles size={14} />}
                  {t("保存并设为默认对话引擎")}
                </button>
              ) : (
                <button
                  type="button"
                  className="btn-primary"
                  disabled={saving}
                  onClick={() => void handleSave(false)}
                >
                  {saving ? <Loader2 size={14} className="spin" /> : <CheckCircle2 size={14} />}
                  {t("保存渠道配置")}
                </button>
              )}

              {capability === "dialogue" && (
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={saving}
                  onClick={() => void handleSave(false)}
                >
                  {t("仅保存")}
                </button>
              )}

              <button
                type="button"
                className="btn-secondary"
                disabled={testing || fetchingModels}
                onClick={() => void handleTest()}
              >
                {testing ? <Loader2 size={14} className="spin" /> : <PlugZap size={14} />}
                {t("测试连通性")}
              </button>

              {!isCreating && currentProvider?.maskedKey && (
                <button
                  type="button"
                  className="btn-ghost danger"
                  disabled={saving}
                  onClick={() => void handleClearKey()}
                >
                  <Trash2 size={13} /> {t("清除密钥")}
                </button>
              )}

              {!isCreating && currentProvider && !currentProvider.builtin && (
                <button
                  type="button"
                  className="btn-ghost danger"
                  disabled={saving}
                  onClick={() => void handleDeleteChannel()}
                >
                  <Trash2 size={13} /> {t("删除渠道")}
                </button>
              )}
            </div>
          </div>
        </div>
    </>
  );

  if (embedded) {
    return <div className="sw-ai-embed">{body}</div>;
  }

  return (
    <div className="as-modal-backdrop" onClick={onClose}>
      <div className="as-modal-card as-modal-xl" onClick={(e) => e.stopPropagation()}>
        <div className="as-modal-header">
          <div className="as-modal-title-row">
            <KeyRound size={18} />
            <div>
              <h3>{t("AI 能力与 API Key 中心")}</h3>
              <p className="as-modal-sub">{t("按业务场景自由接入任意云端或本机接口，支持一键拉取远端可用模型列表")}</p>
            </div>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} title={t("关闭")}>
            <X size={16} />
          </button>
        </div>
        {body}
      </div>
    </div>
  );
}
