import { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, ExternalLink, ImagePlus, Sparkles, Square, X } from "lucide-react";
import { t, useT } from "../i18n";
import {
  nativeStudio,
  openProvider,
  type AutomateProviderRequest,
  type AutomationProgress,
  type ProviderSessionStatus,
} from "../coreApi";
import { jsonPost, messageOf, type useProduction } from "../useProduction";
import { CheckRow, PlateHead, Prop, Select } from "../shell/Plate";

type Production = ReturnType<typeof useProduction>;
type GenProvider = "tripo_web" | "meshy_web" | "meshy_api";

const STAGE_LABELS: Record<string, string> = {
  get starting() { return t("启动任务"); },
  get launching() { return t("启动浏览器"); },
  get opening() { return t("打开网页"); },
  get checking_auth() { return t("检查登录状态"); },
  get navigating() { return t("进入生成页面"); },
  get awaiting_auth() { return t("等待登录"); },
  get needs_attention() { return t("需要人工处理"); },
  get preparing() { return t("选择生成模式"); },
  get filling_prompt() { return t("填写提示词"); },
  get uploading() { return t("上传参考图"); },
  get uploading_image() { return t("上传参考图"); },
  get submitting() { return t("提交生成任务"); },
  get generating() { return t("AI 正在生成 3D"); },
  get polling() { return t("等待生成完成"); },
  get downloading() { return t("导出 GLB"); },
  get exporting() { return t("导出 GLB"); },
  get exporting_glb() { return t("导出 GLB 模型"); },
  get capturing_download() { return t("捕获并入库 GLB"); },
  get importing() { return t("归档入库"); },
  get succeeded() { return t("生成完成"); },
  get failed() { return t("生成失败"); },
  get error() { return t("生成失败"); },
  get cancelled() { return t("已取消"); },
  get canceled() { return t("已取消"); },
};

export function stageLabel(stage: string): string {
  return STAGE_LABELS[stage] ?? stage;
}

export function isTerminalStage(stage: string): boolean {
  return (
    stage === "succeeded" ||
    stage === "failed" ||
    stage === "error" ||
    stage === "cancelled" ||
    stage === "canceled"
  );
}

function isAttentionStage(stage: string): boolean {
  return stage === "awaiting_auth" || stage === "needs_attention";
}

/**
 * State of the advanced generation engines (Tripo / Meshy web automation, Meshy API). Lives in the
 * workshop, not the drawer, so a running browser automation keeps reporting while the drawer is closed.
 */
export function useEngineGenerate(prod: Production) {
  const [prompt, setPrompt] = useState("");
  const [genProvider, setGenProvider] = useState<GenProvider>(() =>
    nativeStudio()?.automateProvider ? "tripo_web" : "meshy_api",
  );
  const [refImage, setRefImage] = useState<File | null>(null);
  const [showWindow, setShowWindow] = useState(false);
  const [automation, setAutomation] = useState<AutomationProgress | null>(null);
  const [automateSubmitting, setAutomateSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [sessionStatus, setSessionStatus] = useState<ProviderSessionStatus | null>(null);
  const [clearingSession, setClearingSession] = useState(false);
  const refImageInputRef = useRef<HTMLInputElement | null>(null);
  const handledCompletionRef = useRef<string>("");
  const autoUnsubRef = useRef<(() => void) | null>(null);
  const refreshRef = useRef(prod.refresh);
  const setNoticeRef = useRef(prod.setNotice);
  const setErrorRef = useRef(prod.setError);
  refreshRef.current = prod.refresh;
  setNoticeRef.current = prod.setNotice;
  setErrorRef.current = prod.setError;

  const handleAutomationSuccess = useCallback(
    (
      jobId: string,
      targetProvider: "tripo" | "meshy",
      asset?: { id: string; name: string; source: string },
      fallbackMessage?: string,
    ) => {
      const key = `${jobId}:${asset?.id || "done"}`;
      if (handledCompletionRef.current === key) return;
      handledCompletionRef.current = key;
      const label = targetProvider === "meshy" ? t("Meshy 网页版") : t("Tripo 网页版");
      if (asset?.id) {
        setNoticeRef.current(t("已通过 {label} 生成并入库：{name}", { label, name: asset.name }));
        void refreshRef.current(asset.id);
      } else {
        setNoticeRef.current(fallbackMessage || t("{label} 生成完成", { label }));
        void refreshRef.current();
      }
    },
    [],
  );

  const applyAutomationEvent = useCallback(
    (event: AutomationProgress) => {
      setAutomation(event);
      if (event.stage === "succeeded") {
        setAutomateSubmitting(false);
        setCancelling(false);
        handleAutomationSuccess(event.jobId, event.provider, event.asset, event.message);
      } else if (event.stage === "failed" || event.stage === "error") {
        setAutomateSubmitting(false);
        setCancelling(false);
        setErrorRef.current(event.error || event.message || t("网页自动化生成失败"));
      } else if (event.stage === "cancelled" || event.stage === "canceled") {
        setAutomateSubmitting(false);
        setCancelling(false);
        setNoticeRef.current(event.message || t("已取消网页自动化任务"));
      }
    },
    [handleAutomationSuccess],
  );

  const ensureAutomationSubscription = useCallback(() => {
    if (autoUnsubRef.current) return;
    const subscribe = nativeStudio()?.onAutomationProgress;
    if (typeof subscribe === "function") {
      autoUnsubRef.current = subscribe((event) => {
        applyAutomationEvent(event);
      });
    }
  }, [applyAutomationEvent]);

  useEffect(() => {
    let alive = true;
    ensureAutomationSubscription();
    nativeStudio()
      ?.getAutomationState?.()
      .then((state) => {
        if (alive && state) {
          setAutomation(state);
        }
      })
      .catch(() => {
        // Tolerate unavailable automation state endpoint
      });
    return () => {
      alive = false;
      autoUnsubRef.current?.();
      autoUnsubRef.current = null;
    };
  }, [ensureAutomationSubscription]);

  const isWebAutomation = genProvider === "tripo_web" || genProvider === "meshy_web";
  const webTargetProvider: "tripo" | "meshy" = genProvider === "meshy_web" ? "meshy" : "tripo";
  const automationActive = automateSubmitting || Boolean(automation && !isTerminalStage(automation.stage));
  const canGenerate = isWebAutomation
    ? Boolean(prompt.trim() || refImage)
    : Boolean(prompt.trim());

  const refreshSessionStatus = useCallback((target: "tripo" | "meshy") => {
    const getter = nativeStudio()?.getProviderSession;
    if (typeof getter !== "function") {
      setSessionStatus(null);
      return;
    }
    getter(target)
      .then((info) => setSessionStatus(info))
      .catch(() => setSessionStatus(null));
  }, []);

  useEffect(() => {
    if (!isWebAutomation) {
      setSessionStatus(null);
      return;
    }
    refreshSessionStatus(webTargetProvider);
    const onFocus = () => refreshSessionStatus(webTargetProvider);
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
  }, [isWebAutomation, webTargetProvider, automation?.stage, refreshSessionStatus]);

  async function handleClearProviderSession() {
    const clearFn = nativeStudio()?.clearProviderSession;
    if (typeof clearFn !== "function") return;
    setClearingSession(true);
    prod.setError("");
    try {
      const updated = await clearFn(webTargetProvider);
      setSessionStatus(updated);
      prod.setNotice(t("已清除 {provider} 本地登录 Cookie，下次使用需重新登录", { provider: webTargetProvider === "meshy" ? "Meshy" : "Tripo" }));
    } catch (err) {
      prod.setError(messageOf(err));
    } finally {
      setClearingSession(false);
    }
  }

  async function handleGenerate(e: React.FormEvent) {
    e.preventDefault();
    const trimmedPrompt = prompt.trim();
    if (!isWebAutomation) {
      if (!trimmedPrompt) return;
      void prod.start(
        t("生成 3D 模型"),
        "/production/model",
        jsonPost({ prompt: trimmedPrompt, provider: genProvider }),
      );
      return;
    }

    if (!trimmedPrompt && !refImage) return;
    const targetProvider: "tripo" | "meshy" = genProvider === "meshy_web" ? "meshy" : "tripo";
    const native = nativeStudio();
    if (!native?.automateProvider) {
      const targetName = targetProvider === "meshy" ? "Meshy" : "Tripo";
      prod.setError(
        t("网页自动化驱动需在桌面客户端中运行，或点击下方「打开 {provider} 网页版」手动导出 GLB", { provider: targetName }),
      );
      return;
    }

    ensureAutomationSubscription();
    prod.setError("");
    prod.setNotice("");
    setAutomateSubmitting(true);
    setCancelling(false);
    handledCompletionRef.current = "";
    setAutomation({
      jobId: "",
      provider: targetProvider,
      stage: "starting",
      percent: null,
      message: t("正在启动 {provider} 网页自动化…", { provider: targetProvider === "meshy" ? "Meshy" : "Tripo" }),
    });

    try {
      let imageBytes: ArrayBuffer | undefined;
      let imageName: string | undefined;
      if (refImage) {
        imageBytes = await refImage.arrayBuffer();
        imageName = refImage.name;
      }
      const req: AutomateProviderRequest = {
        provider: targetProvider,
        prompt: trimmedPrompt,
        showWindow,
        ...(imageBytes ? { imageBytes, imageName } : {}),
      };
      const res = await native.automateProvider(req);
      if (res?.ok === false || (res?.error && !res?.asset)) {
        const errMsg = res.error || t("网页自动化生成失败");
        prod.setError(errMsg);
        setAutomation((prev) =>
          prev && isTerminalStage(prev.stage)
            ? prev
            : {
                jobId: res?.jobId || prev?.jobId || "",
                provider: targetProvider,
                stage: "failed",
                percent: prev?.percent ?? null,
                message: errMsg,
                error: errMsg,
              },
        );
      } else if (res?.asset?.id) {
        setAutomation((prev) => ({
          jobId: res.jobId || prev?.jobId || "",
          provider: targetProvider,
          stage: "succeeded",
          percent: 100,
          message: prev?.stage === "succeeded" ? prev.message : t("已完成生成并入库：{name}", { name: res.asset!.name }),
          asset: res.asset,
        }));
        handleAutomationSuccess(res.jobId || "", targetProvider, res.asset);
      } else if (res?.jobId) {
        setAutomation((prev) => (prev ? { ...prev, jobId: prev.jobId || res.jobId! } : prev));
      }
    } catch (err) {
      const errMsg = messageOf(err);
      prod.setError(errMsg);
      setAutomation((prev) => ({
        jobId: prev?.jobId || "",
        provider: targetProvider,
        stage: "failed",
        percent: prev?.percent ?? null,
        message: errMsg,
        error: errMsg,
      }));
    } finally {
      setAutomateSubmitting(false);
    }
  }

  async function handleCancelAutomation() {
    if (!automation) return;
    const cancel = nativeStudio()?.cancelAutomation;
    if (!cancel) return;
    setCancelling(true);
    try {
      await cancel(automation.jobId);
      setAutomation((prev) =>
        prev && !isTerminalStage(prev.stage)
          ? { ...prev, stage: "cancelled", message: t("已请求取消任务") }
          : prev,
      );
      prod.setNotice(t("已取消网页自动化任务"));
    } catch (err) {
      prod.setError(messageOf(err));
    } finally {
      setCancelling(false);
    }
  }

  return {
    prod,
    prompt, setPrompt, genProvider, setGenProvider, refImage, setRefImage, showWindow, setShowWindow,
    automation, setAutomation, cancelling, sessionStatus, clearingSession,
    refImageInputRef,
    isWebAutomation, webTargetProvider, automationActive, canGenerate,
    handleGenerate, handleCancelAutomation, handleClearProviderSession, refreshSessionStatus,
  };
}

/** The 引擎 drawer: generation base, its options, the generate action and a running automation's progress. */
export default function EngineDrawer({ engine, onClose }: { engine: ReturnType<typeof useEngineGenerate>; onClose: () => void }) {
  const t = useT();
  const e = engine;
  const { prod, automation } = e;
  return (
    <>
      <PlateHead title={t("高级生成引擎")} onClose={onClose} closeLabel={t("收起左侧面板")} />
      <form className="drawer-body drawer-form" onSubmit={(ev) => void e.handleGenerate(ev)}>
        <Prop label={t("生成底座")}>
          <Select
            className="fill"
            label={t("模型生成底座")}
            value={e.genProvider}
            onChange={(v) => e.setGenProvider(v as GenProvider)}
            options={[
              { value: "tripo_web", label: t("Tripo 网页版 (AI 浏览器自动生成)") },
              { value: "meshy_web", label: t("Meshy 网页版 (AI 浏览器自动生成)") },
              { value: "meshy_api", label: t("Meshy API (云端)") },
            ]}
          />
        </Prop>
        <label className="input textarea">
          <textarea rows={3} aria-label={t("3D 模型描述")} placeholder={t("输入模型描述：外形、材质与风格")}
            value={e.prompt} onChange={(ev) => e.setPrompt(ev.target.value)} />
        </label>
        {e.isWebAutomation && (
          <>
            <div className="drawer-row">
              <label className="btn btn-secondary has-icon drawer-file" title={e.refImage?.name}>
                <ImagePlus className="i" />
                <span className="trunc">{e.refImage ? e.refImage.name : t("参考图（图生 3D 可选）")}</span>
                <input
                  ref={e.refImageInputRef}
                  type="file"
                  aria-label={t("参考图（图生 3D 可选）")}
                  accept="image/png,image/jpeg,image/webp"
                  onChange={(ev) => e.setRefImage(ev.target.files?.[0] ?? null)}
                />
              </label>
              {e.refImage && (
                <button type="button" className="btn btn-quiet has-icon" aria-label={t("清除参考图")} title={t("清除参考图")}
                  onClick={() => {
                    e.setRefImage(null);
                    if (e.refImageInputRef.current) e.refImageInputRef.current.value = "";
                  }}>
                  <X className="i" />{t("清除")}
                </button>
              )}
            </div>
            <CheckRow checked={e.showWindow} onChange={e.setShowWindow}>{t("显示浏览器自动操作过程")}</CheckRow>
            <div className="drawer-row">
              <button
                type="button"
                className="btn btn-secondary has-icon fill"
                onClick={() => {
                  void openProvider(e.webTargetProvider);
                  e.refreshSessionStatus(e.webTargetProvider);
                }}
              >
                <ExternalLink className="i" />
                {t("打开 {provider} 网页登录", { provider: e.webTargetProvider === "meshy" ? "Meshy" : "Tripo" })}
              </button>
              {e.sessionStatus?.hasSession && nativeStudio()?.clearProviderSession && (
                <button
                  type="button"
                  className="btn btn-quiet"
                  disabled={e.clearingSession || e.automationActive}
                  onClick={() => void e.handleClearProviderSession()}
                >
                  {e.clearingSession ? t("清除中…") : t("清除登录")}
                </button>
              )}
            </div>
            {e.sessionStatus ? (
              <div className="drawer-row drawer-note" title={e.sessionStatus.storageDir || e.sessionStatus.partition}>
                <span className={"dot " + (e.sessionStatus.hasSession ? "ok" : "")} />
                <span className="fill">
                  {e.sessionStatus.hasSession
                    ? t("Cookie 已持久化（重启保留 · {count} 项）", { count: e.sessionStatus.cookieCount })
                    : t("点击上方登录按钮后自动持久化 Cookie（重启保留）")}
                </span>
              </div>
            ) : !nativeStudio()?.automateProvider ? (
              <p className="drawer-note">
                {t("当前在浏览器中运行：点上方按钮可打开官网手动导出 GLB；AI 自动驱动与持久化 Cookie 需在桌面客户端运行。")}
              </p>
            ) : null}
          </>
        )}
        <button type="submit" className="btn btn-secondary has-icon block" disabled={prod.busy || e.automationActive || !e.canGenerate}>
          <Sparkles className="i" />{t("生成 3D 模型")}
        </button>

        {automation && (
          <div
            role="status"
            aria-label={t("网页自动化任务状态")}
            aria-live="polite"
            className={"drawer-card" + (isAttentionStage(automation.stage) ? " is-attention" : "")}
          >
            <div className="drawer-row">
              {isAttentionStage(automation.stage) && <AlertTriangle className="i sm drawer-warn" />}
              <span className="drawer-card-title">
                {automation.provider === "meshy" ? "Meshy" : "Tripo"} · {stageLabel(automation.stage)}
              </span>
              <span className="spacer" />
              {typeof automation.percent === "number" && Number.isFinite(automation.percent) && (
                <span className="num drawer-note">{Math.max(0, Math.min(100, Math.round(automation.percent)))}%</span>
              )}
              {isTerminalStage(automation.stage) && (
                <button type="button" className="ibtn cmp" aria-label={t("关闭自动化进度")} onClick={() => e.setAutomation(null)}>
                  <X className="i sm" />
                </button>
              )}
            </div>
            {typeof automation.percent === "number" && Number.isFinite(automation.percent) && (
              <div className="progress" aria-hidden="true">
                <i style={{ width: `${Math.max(0, Math.min(100, automation.percent))}%` }} />
              </div>
            )}
            <p className="drawer-note">{automation.message}</p>
            {automation.error && automation.error !== automation.message && (
              <p className="drawer-note drawer-error">{automation.error}</p>
            )}
            {(!isTerminalStage(automation.stage) || isAttentionStage(automation.stage)) && (
              <div className="drawer-row">
                <button type="button" className="btn btn-quiet has-icon" onClick={() => void openProvider(automation.provider)}>
                  <ExternalLink className="i" />{t("查看浏览器窗口")}
                </button>
                <button type="button" className="btn btn-danger has-icon" disabled={e.cancelling} onClick={() => void e.handleCancelAutomation()}>
                  <Square className="i sm" />{e.cancelling ? t("取消中…") : t("取消任务")}
                </button>
              </div>
            )}
          </div>
        )}
      </form>
    </>
  );
}
