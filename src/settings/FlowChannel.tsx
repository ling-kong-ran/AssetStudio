import { useCallback, useEffect, useRef, useState } from "react";
import { ExternalLink, LoaderCircle, RefreshCw } from "lucide-react";
import { apiJson, post } from "../coreApi";
import { useT } from "../i18n";
import { SettingsSection, SettingsRow } from "./shared";

export const flowPath = "/workflow/media/google-flow";
export interface FlowSettings {
  imageSource: string;
  videoSource: string;
  imageModel: string;
  videoModel: string;
}
export interface FlowStatus {
  settings: FlowSettings;
  configured: boolean;
  flowConnected: boolean;
  imageChoices: { id:string; name:string }[];
  state: string;
  checking: boolean;
  checkedAt: number | null;
}

export default function FlowChannel({ revision }: { revision?: number }) {
  const t = useT();
  const [channel, setChannel] = useState<FlowStatus>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const sequence = useRef(0);
  const request = useCallback(async (path = "", body?: FlowSettings) => {
    const ticket = ++sequence.current;
    if (body || path) setBusy(true);
    try {
      const next = await apiJson<FlowStatus>(flowPath+path, body
        ? { method:"PUT", body:JSON.stringify(body) } : path ? post({}) : undefined);
      if (sequence.current !== ticket) return;
      setChannel(next);
      setError("");
      if (body || path || !next.checking) window.dispatchEvent(new Event("studio-flow-updated"));
    } catch (exc) {
      if (sequence.current === ticket) setError(exc instanceof Error ? exc.message : String(exc));
    } finally {
      if (sequence.current === ticket) setBusy(false);
    }
  }, []);
  useEffect(() => { void request(); return () => { sequence.current++; }; }, [request, revision]);
  useEffect(() => {
    if (!channel?.checking || busy) return;
    const timer = window.setTimeout(() => void request(), error ? 5000 : 1800);
    return () => window.clearTimeout(timer);
  }, [channel, busy, error, request]);
  const cfg = channel?.settings;
  const code = channel?.state;
  const pending = busy || !!channel?.checking;
  const ready = code === "ready";
  const label = ready ? t("已连接") : code === "login_required" ? t("请在专用浏览器中登录")
    : code === "login_window" ? t("等待登录窗口关闭")
    : code === "profile_busy" ? t("专用浏览器正在使用中")
    : code === "browser_missing" ? t("未找到 Chromium 或 Chrome")
    : code === "reopening" ? t("正在验证重启后的登录状态")
    : pending ? t("连接中…") : code === "unchecked" || !code ? t("未检测")
    : t("连接未完成") + " · " + code;
  const update = (fields: Partial<FlowSettings>) => {
    if (cfg) void request("", {...cfg, ...fields});
  };
  const auto = t("自动") + (channel?.flowConnected ? " · Google Flow" : "");
  const flowImages = cfg?.imageSource === "auto" || cfg?.imageSource === "google_flow";
  const choices = channel?.imageChoices ?? [];
  return (
    <SettingsSection title={t("全局生图")+" / "+t("全局视频")} meta={<span role="status">Google Flow · {label}</span>}
      actions={<>
        <button className="btn btn-ghost has-icon" type="button" disabled={pending} onClick={() => void request("/check")}>
          {pending ? <LoaderCircle size={13} className="spin" /> : <RefreshCw size={13} />}{t("检测连接")}
        </button>
        <button className="btn has-icon" type="button" disabled={pending} onClick={() => void request("/login")}>
          <ExternalLink size={13} />{ready ? t("重新登录") : channel && !channel.configured ? t("登录并启用 Google Flow") : t("登录 Google Flow")}
        </button>
      </>}>
      <p className="muted">{[t("3D 模型"), t("动作"), t("特效"), t("UI 矢量"), t("导演台")].join(" · ")}</p>
      {code === "login_window" && <p role="status">{t("请在新打开的系统浏览器里登录。看到 Flow 项目页后，关闭该专用窗口，工作室会自动验证登录状态。")}</p>}
      {error && <div role="alert">{error}</div>}
      {channel && !channel.configured && <p className="muted">{t("首次登录后自动启用全局生图和视频。每次提交一个结果，积分按 Flow 当次报价计。")}</p>}
      {cfg && <>
        <SettingsRow label={t("全局生图")} help={flowImages
          ? t("优先使用 Google Flow。未登录或提交前连接异常时，由当前 Agent 选择生图工具。")
          : t("用于概念图、参考图与特效贴图。浏览器保留登录，生成和下载由工作流完成。")}>
          <select aria-label={t("全局生图")} value={cfg.imageSource} disabled={pending}
            onChange={e=>update({imageSource:e.target.value})}>
            <option value="auto">{t("自动")} · Google Flow → Agent</option>
            <option value="google_flow">Google Flow</option>
            {choices.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}
            <option value="agent">Agent</option>
            {cfg.imageSource==="configured" && <option value="configured">{t("图像渠道")} / Agent</option>}
            {!["auto","configured","google_flow","agent"].includes(cfg.imageSource)
              && !choices.some(p=>p.id===cfg.imageSource) &&
              <option disabled value={cfg.imageSource}>{cfg.imageSource} · {t("未配置")}</option>}
          </select>
          {(cfg.imageSource==="google_flow" || (cfg.imageSource==="auto" && ready)) &&
          <select aria-label={t("图像模型")} value={cfg.imageModel} disabled={pending} onChange={e=>update({imageModel:e.target.value})}>
            <option value="auto">{t("可用的图片模型")}</option>
            <option value="nano-banana-3">Nano Banana 3</option>
            <option value="nano-banana-2.1">Nano Banana 2.1</option>
            <option value="nano-banana-2-lite">Nano Banana 2 Lite</option>
          </select>}
        </SettingsRow>
        <SettingsRow label={t("全局视频")} help={t("用于生成动捕参考视频。按 Flow 当次报价使用积分，生成失败时不切换其他渠道。")}>
          <select aria-label={t("全局视频")} value={cfg.videoSource} disabled={pending}
            onChange={e=>update({videoSource:e.target.value})}>
            <option value="auto">{auto}</option>
            <option value="google_flow">Google Flow</option>
            <option value="off">{t("关闭")}</option>
          </select>
          {cfg.videoSource==="google_flow" &&
          <select aria-label={t("视频模型")} value={cfg.videoModel} disabled={pending} onChange={e=>update({videoModel:e.target.value})}>
            <option value="veo-3.1-lite">Veo 3.1 Lite</option>
            <option value="omni">Omni 1.2 Flash</option>
          </select>}
        </SettingsRow>
      </>}
    </SettingsSection>
  );
}
