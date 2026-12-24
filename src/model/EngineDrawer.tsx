import { useCallback, useEffect, useRef, useState } from "react";
import { ExternalLink, ImagePlus, Sparkles, X } from "lucide-react";
import { readDataUrl } from "../agentAttachments";
import { useT } from "../i18n";
import { nativeStudio, openProvider, SITES, type ProviderId, type ProviderSessionStatus } from "../coreApi";
import { messageOf, type useProduction } from "../useProduction";
import { PlateHead, Prop, Select } from "../shell/Plate";
import { clearSiteLogin } from "../workflow/api";
import { startStudioRun } from "../workflow/start";

type Production = ReturnType<typeof useProduction>;
const nameOf = (site: ProviderId) => SITES.find((s) => s.id === site)!.label;

/** What is filled in for a model from a website. Lives in the workshop, not the drawer, so it is still there when the
 *  drawer is opened again. The run itself is shown where every workflow of the workshop is shown. */
export function useEngineGenerate(prod: Production) {
  const t = useT();
  const [prompt, setPrompt] = useState("");
  const [site, setSite] = useState<ProviderId>(SITES[0].id);
  const [refImage, setRefImage] = useState<File | null>(null);
  const [starting, setStarting] = useState(false);
  const [session, setSession] = useState<ProviderSessionStatus | null>(null);
  const [clearing, setClearing] = useState(false);
  const refImageInputRef = useRef<HTMLInputElement | null>(null);
  const setErrorRef = useRef(prod.setError);
  setErrorRef.current = prod.setError;

  // Only the desktop app can work on the websites; elsewhere the drawer says so and offers to open them.
  const canGenerate = Boolean(nativeStudio()?.openProvider && (prompt.trim() || refImage)) && !starting;

  const refreshSession = useCallback((target: ProviderId) => {
    nativeStudio()?.getProviderSession?.(target).then(setSession).catch((err) => { setSession(null); setErrorRef.current(messageOf(err)); });
  }, []);

  useEffect(() => {
    refreshSession(site);
    const onFocus = () => refreshSession(site);
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
  }, [site, refreshSession]);

  async function openSite() {
    try {
      await openProvider(site);
      refreshSession(site);
    } catch (err) {
      prod.setError(messageOf(err));
    }
  }

  async function clearLogin() {
    setClearing(true);
    prod.setError("");
    try {
      setSession(await clearSiteLogin(site));
      prod.setNotice(t("已清除 {provider} 的登录，下次使用要重新登录", { provider: nameOf(site) }));
    } catch (err) {
      prod.setError(messageOf(err));
      refreshSession(site); // the sign-in may be gone and only the look at the website have failed
    } finally {
      setClearing(false);
    }
  }

  async function generate(e: React.FormEvent) {
    e.preventDefault();
    if (!canGenerate) return; // the button is disabled then
    prod.setError("");
    prod.setNotice("");
    setStarting(true);
    try {
      const said = prompt.trim();
      await startStudioRun(
        "model_3d.website",
        { site, prompt: said, ...(refImage ? { imageBase64: await readDataUrl(refImage) } : {}) },
        said.slice(0, 40) || refImage?.name,
      );
    } catch (err) {
      prod.setError(messageOf(err));
    } finally {
      setStarting(false);
    }
  }

  return {
    prod, prompt, setPrompt, site, setSite, refImage, setRefImage, refImageInputRef,
    session, openSite, clearing, clearLogin, starting, canGenerate, generate,
  };
}

/** The 引擎 drawer: a model from a website, made there by an agent with the person's own account. */
export default function EngineDrawer({ engine, onClose }: { engine: ReturnType<typeof useEngineGenerate>; onClose: () => void }) {
  const t = useT();
  const e = engine;
  const name = nameOf(e.site);
  return (
    <>
      <PlateHead title={t("高级生成引擎")} onClose={onClose} closeLabel={t("收起左侧面板")} />
      <form className="drawer-body drawer-form" onSubmit={(ev) => void e.generate(ev)}>
        <Prop label={t("生成底座")}>
          <Select className="fill" label={t("模型生成底座")} value={e.site} onChange={(v) => e.setSite(v as ProviderId)} options={SITES.map((s) => ({ value: s.id, label: s.label }))} />
        </Prop>
        <label className="input textarea">
          <textarea rows={3} aria-label={t("3D 模型描述")} placeholder={t("输入模型描述：外形、材质与风格")}
            value={e.prompt} onChange={(ev) => e.setPrompt(ev.target.value)} />
        </label>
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
        <div className="drawer-row">
          <button
            type="button"
            className="btn btn-secondary has-icon fill"
            onClick={() => void e.openSite()}
          >
            <ExternalLink className="i" />
            {t("打开 {provider} 网页登录", { provider: name })}
          </button>
          {e.session?.hasSession && nativeStudio()?.clearProviderSession && (
            <button type="button" className="btn btn-quiet" disabled={e.clearing} onClick={() => void e.clearLogin()}>
              {e.clearing ? t("清除中…") : t("清除登录")}
            </button>
          )}
        </div>
        <p className="drawer-note">
          {nativeStudio()?.openProvider
            ? t("Agent 会用你在 {provider} 上的账号操作网页，做好后自动下载并入库。登录一次，重启后还在。", { provider: name })
            : t("只有桌面版能让 Agent 操作网页。在这里可以点上方按钮打开官网，自己做好并下载 GLB，再从「导入」放进来。")}
        </p>
        <button type="submit" className="btn btn-secondary has-icon block" disabled={e.prod.busy || !e.canGenerate}>
          <Sparkles className="i" />{e.starting ? t("正在开始…") : t("生成 3D 模型")}
        </button>
      </form>
    </>
  );
}
