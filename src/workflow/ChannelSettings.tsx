import { useEffect, useState } from "react";
import { Check, Monitor, PanelTopOpen, Webhook, Box, Footprints, Sparkles, AudioWaveform, Clapperboard, PenTool } from "lucide-react";
import { useT } from "../i18n";
import { PaneHead, SettingsNotice } from "../settings/shared";
import { presetDescription, presetName } from "../presets";
import { messageOf } from "../useProduction";
import { workflowApi, type TestableChannel } from "./api";
import { loadPaid, paidBlock } from "./definitions";
import { ModelSites } from "./ModelSites";
import { ModePicker } from "./ui";
import type { ChannelSettings as Channels, WorkflowDefaults, WorkflowDomain } from "./types";

type Mode = WorkflowDefaults["mode"];
const WORKSHOPS: Array<[WorkflowDomain, typeof Box]> = [
  ["model_3d", Box], ["motion", Footprints], ["vfx", Sparkles], ["sfx", AudioWaveform], ["scene", Clapperboard], ["ui", PenTool],
];
function workshopName(id: WorkflowDomain, t: (s: string) => string): string {
  switch (id) {
    case "model_3d": return t("3D 模型");
    case "motion": return t("动作");
    case "vfx": return t("特效");
    case "sfx": return t("音效");
    case "scene": return t("导演台");
    default: return t("UI 矢量");
  }
}

interface Form {
  mode: Mode;
  workflows: WorkflowDefaults["workflows"];
  tokenLimit: string;
  desktopOn: boolean;
  delay: string;
  hookOn: boolean;
  url: string;
  secret: string;
  secretCleared: boolean;
  includePaths: boolean;
}

function toForm(d: WorkflowDefaults, c: Channels): Form {
  return {
    mode: d.mode, workflows: d.workflows,
    tokenLimit: String(d.spendCap.tokens ?? ""),
    desktopOn: c.desktop.enabled, delay: String(c.desktop.delaySeconds),
    hookOn: c.webhook.enabled, url: c.webhook.url, secret: "", secretCleared: false, includePaths: c.webhook.includePaths,
  };
}

export default function ChannelSettings() {
  const t = useT();
  const [form, setForm] = useState<Form | null>(null);
  const [channels, setChannels] = useState<Channels | null>(null);
  const [defs, setDefs] = useState<Array<{ id: string; domain: WorkflowDomain; label: string; summary: string }>>([]);
  const [dirty, setDirty] = useState(false);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<{ tone: "error" | "success"; text: string } | null>(null);
  const [tested, setTested] = useState<Partial<Record<TestableChannel, boolean>>>({});

  useEffect(() => {
    let alive = true;
    void Promise.all([workflowApi.defaults(), workflowApi.channels(), workflowApi.definitions()])
      .then(([d, c, all]) => {
        if (!alive) return;
        setForm(toForm(d, c));
        setChannels(c);
        setDefs(all);
        // Of the paid ones, those this account can run. The settings of the others do not wait for them.
        return loadPaid().then((paid) => {
          if (alive) setDefs([...all, ...paid.workflows.filter((w) => !paidBlock(w))
            .map((w) => ({ id: w.id, domain: w.domain, label: presetName(w), summary: presetDescription(w) }))]);
        });
      })
      .catch((err) => { if (alive) setNotice({ tone: "error", text: messageOf(err) }); });
    return () => { alive = false; };
  }, []);

  const set = (p: Partial<Form>) => { setForm((f) => (f ? { ...f, ...p } : f)); setDirty(true); setTested({}); };

  const save = async (): Promise<boolean> => {
    if (!form) return false;
    setBusy(true);
    setNotice(null);
    try {
      const spendCap = form.tokenLimit === "" ? {} : { tokens: Number(form.tokenLimit) };
      const [d, c] = await Promise.all([
        workflowApi.saveDefaults({ mode: form.mode, spendCap, workflows: form.workflows }),
        workflowApi.saveChannels({
          desktop: { enabled: form.desktopOn, delaySeconds: Math.max(0, Math.round(Number(form.delay) || 0)) },
          webhook: {
            enabled: form.hookOn, url: form.url.trim(), includePaths: form.includePaths,
            ...(form.secret ? { secret: form.secret } : form.secretCleared ? { secret: "" } : {}),
          },
        }),
      ]);
      setForm(toForm(d, c));
      setChannels(c);
      setDirty(false);
      setNotice({ tone: "success", text: t("已保存") });
      return true;
    } catch (err) {
      setNotice({ tone: "error", text: messageOf(err) });
      return false;
    } finally {
      setBusy(false);
    }
  };

  const test = async (channel: TestableChannel) => {
    if (dirty && !(await save())) return;
    try { await workflowApi.testChannel(channel); setTested({ [channel]: true }); }
    catch (err) { setNotice({ tone: "error", text: messageOf(err) }); }
  };

  if (!form || !channels) {
    return <div className="sw-pane"><PaneHead title={t("审批与通知")} /><div className="sw-pane-body">{notice ? <SettingsNotice tone="error" text={notice.text} /> : <p className="sw-muted">{t("正在读取设置…")}</p>}</div></div>;
  }
  const modes: Array<[Mode, string, string]> = [
    ["auto", t("无人托管（推荐）"), t("从头跑到交付。AI 自己审核、自己返工，没把握的地方最后列给你")],
    ["key", t("关键处确认"), t("只在关键确认点停")],
    ["every", t("每步确认"), t("工作流里的每个确认点都停")],
  ];

  return (
    <div className="sw-pane">
      <PaneHead title={t("审批与通知")} state={t("所有工坊的工作流共用这些设置")}
        actions={<button type="button" className="btn btn-primary" disabled={!dirty || busy} onClick={() => void save()}>{t("保存")}</button>} />
      <div className="sw-pane-body">
        {notice && <SettingsNotice tone={notice.tone} text={notice.text} onClose={() => setNotice(null)} />}
        <section className="sw-sec">
          <div className="sw-sec-head"><h3 className="sw-sec-title">{t("花费上限")}</h3></div>
          <div className="wf-cfg" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <div className="wf-cfg-row"><span>Token</span>
              <span><label className="nf" style={{ width: 140 }}>
                <input className="v" inputMode="numeric" aria-label={t("{name} 上限", { name: "Token" })} placeholder={t("不限")}
                  value={form.tokenLimit} onChange={(e) => {
                    const tokenLimit = e.target.value.trim();
                    if (/^\d*$/.test(tokenLimit) && Number.isSafeInteger(Number(tokenLimit))) set({ tokenLimit });
                  }} />
              </label></span>
            </div>
            <div className="section-note">{t("到上限会停下来等你，不管用哪种审批方式。")}</div>
          </div>
        </section>
        <section className="sw-sec">
          <div className="sw-sec-head"><h3 className="sw-sec-title">{t("默认审批方式")}</h3></div>
          <div role="radiogroup" aria-label={t("默认审批方式")} className="wf-modes">
            {modes.map(([id, name, desc]) => (
              <button key={id} type="button" role="radio" aria-checked={form.mode === id} className="wf-mode" onClick={() => set({ mode: id })}>
                <span className={"rb" + (form.mode === id ? " is-on" : "")} /><span><b>{name}</b><small>{desc}</small></span>
              </button>
            ))}
          </div>
        </section>
        <section className="sw-sec">
          <div className="sw-sec-head"><h3 className="sw-sec-title">{t("单独设置某个工作流")}</h3></div>
          <div>
            {WORKSHOPS.flatMap(([domain, Icon]) => {
              const workshop = workshopName(domain, t);
              const own = defs.filter((d) => d.domain === domain);
              if (!own.length) return [<div key={domain} className="wf-ws-row"><Icon className="i" /><span>{workshop}</span><span className="dim">{t("还没接入工作流")}</span></div>];
              return own.map((d) => {
                const name = own.length > 1 ? `${workshop} · ${d.label}` : workshop;
                return (
                  <div key={d.id} className="wf-ws-row"><Icon className="i" /><span title={d.summary || undefined}>{name}</span>
                    <ModePicker width={200} label={t("{name} 的审批方式", { name })} value={form.workflows[d.id] ?? ""} extra={[["", t("跟随默认")]]}
                      onChange={(v) => set({ workflows: { ...form.workflows, [d.id]: (v || null) as Mode | null } })} />
                  </div>
                );
              });
            })}
          </div>
          <div className="section-note" style={{ margin: "6px 0 0" }}>{t("具体停在哪几步，在各工坊的进度条右侧设置。")}</div>
        </section>
        <ModelSites />
        <section className="sw-sec">
          <div className="sw-sec-head"><h3 className="sw-sec-title">{t("怎么通知你")}</h3></div>
          <div>
            <div className="wf-chan"><PanelTopOpen className="i" /><div><div className="t">{t("应用内")}</div><div className="d">{t("在进度条和视口里提示")}</div></div><span className="tag">{t("始终开启")}</span></div>
            <div className="wf-chan"><Monitor className="i" /><div><div className="t">{t("系统通知")}</div><div className="d">{channels.desktop.available ? t("窗口在后台时弹出，点击回到对应步骤") : t("只在桌面版可用")}</div></div>
              <label className="check-row"><input type="checkbox" aria-label={t("系统通知")} checked={form.desktopOn} disabled={!channels.desktop.available} onChange={(e) => set({ desktopOn: e.target.checked })} /><span className="sw" aria-hidden="true" /></label>
              {form.desktopOn && (
                <div className="wf-cfg"><div className="wf-cfg-row"><span>{t("等待时间")}</span><span>
                  <label className="nf" style={{ width: 96 }}><input className="v" inputMode="numeric" aria-label={t("等待秒数")} value={form.delay} onChange={(e) => set({ delay: e.target.value.replace(/\D/g, "") })} /><span className="u">{t("秒")}</span></label>
                  <button type="button" className="btn btn-secondary" disabled={busy} onClick={() => void test("desktop_os")}>{t("发送测试通知")}</button>
                  {tested.desktop_os && <span className="tag ok"><Check className="i" />{t("已发送")}</span>}
                </span></div></div>
              )}
            </div>
            <div className="wf-chan"><Webhook className="i" /><div><div className="t">Webhook</div><div className="d">{t("把等待事件发给你自己的服务，也可以由它回传审批")}</div></div>
              <label className="check-row"><input type="checkbox" aria-label="Webhook" checked={form.hookOn} onChange={(e) => set({ hookOn: e.target.checked })} /><span className="sw" aria-hidden="true" /></label>
              {form.hookOn && (
                <div className="wf-cfg">
                  <div className="wf-cfg-row"><span>{t("地址")}</span><span><label className="input fill"><input aria-label={t("Webhook 地址")} placeholder="https://example.com/hooks/assetstudio" value={form.url} onChange={(e) => set({ url: e.target.value })} /></label></span></div>
                  <div className="wf-cfg-row"><span>{t("签名密钥")}</span><span><label className="input fill"><input type="password" autoComplete="off" aria-label={t("签名密钥")}
                    placeholder={channels.webhook.secretMasked ? channels.webhook.secretMasked : t("用于校验请求来源")} value={form.secret}
                    onChange={(e) => set({ secret: e.target.value, secretCleared: e.target.value === "" && !!channels.webhook.secretMasked })} /></label>
                    {channels.webhook.secretMasked && !form.secretCleared && !form.secret && <button type="button" className="btn btn-quiet" onClick={() => set({ secretCleared: true })}>{t("清除密钥")}</button>}</span></div>
                  <div className="wf-cfg-row"><span>{t("文件路径")}</span><span><label className="check-row"><input type="checkbox" aria-label={t("在通知里附带文件路径")} checked={form.includePaths} onChange={(e) => set({ includePaths: e.target.checked })} /><span className="cb" aria-hidden="true"><Check className="i" /></span><span>{t("在通知里附带本机文件路径")}</span></label></span></div>
                  <div className="wf-cfg-row"><span /><span>
                    <button type="button" className="btn btn-secondary" disabled={busy || !form.url.trim()} onClick={() => void test("webhook")}>{t("发送测试请求")}</button>
                    {tested.webhook && <span className="tag ok"><Check className="i" />{t("已发送")}</span>}
                  </span></div>
                </div>
              )}
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
