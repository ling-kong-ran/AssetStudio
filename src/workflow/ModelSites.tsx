import { useCallback, useEffect, useState } from "react";
import { LogIn, RotateCw } from "lucide-react";
import { openProvider } from "../coreApi";
import { useT } from "../i18n";
import { messageOf } from "../useProduction";
import { workflowApi } from "./api";
import type { ModelSite } from "./types";

/** Which model websites the workflow can use. There is nothing to switch: being signed in is what counts. */
export function ModelSites() {
  const t = useT();
  const [sites, setSites] = useState<ModelSite[] | null>(null);
  const [checking, setChecking] = useState<ModelSite["id"] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const look = useCallback(async (id: ModelSite["id"]) => {
    setChecking(id);
    setError(null);
    try { setSites(await workflowApi.checkModelSite(id)); }
    catch (err) { setError(messageOf(err)); }
    finally { setChecking(null); }
  }, []);

  useEffect(() => {
    let alive = true;
    void workflowApi.modelSites().then((s) => { if (alive) setSites(s); }).catch((err) => { if (alive) setError(messageOf(err)); });
    return () => { alive = false; };
  }, []);

  const state = (s: ModelSite): [string, string] => {
    if (checking === s.id) return ["", t("正在检查…")];
    if (!s.desktopOnline) return ["", t("只在桌面版可用")];
    if (s.loggedIn === false) return ["warn", t("没有登录，工作流不会用它")];
    if (s.resting) return ["warn", t("最近几次都没生成成功，先不用它")];
    if (s.loggedIn) return ["ok", t("已登录，工作流可以用它")];
    return ["", t("还没检查，用到时会先检查")];
  };

  return (
    <section className="sw-sec" aria-label={t("在线建模网站")}>
      <div className="sw-sec-head"><h3 className="sw-sec-title">{t("在线建模网站")}</h3></div>
      <div className="wf-cfg" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
        {(sites ?? []).map((s) => {
          const [tone, text] = state(s);
          return (
            <div key={s.id} className="wf-cfg-row" data-site={s.id}><span>{s.label}</span>
              <span>
                <span className={"tag " + tone}>{text}</span>
                <button type="button" className="btn btn-quiet has-icon" disabled={!s.desktopOnline || checking !== null} aria-label={t("检查 {name} 的登录", { name: s.label })} onClick={() => void look(s.id)}>
                  <RotateCw className="i" />{t("检查")}</button>
                {s.desktopOnline && s.loggedIn !== true && (
                  <button type="button" className="btn btn-secondary has-icon" aria-label={t("登录 {name}", { name: s.label })} onClick={() => { openProvider(s.id).catch((err) => setError(messageOf(err))); }}><LogIn className="i" />{t("去登录")}</button>
                )}
              </span>
            </div>
          );
        })}
        {error && <div className="section-note">{error}</div>}
        <div className="section-note">{t("登录了哪家就能用哪家，都没登录就用 Blender 建。")}</div>
      </div>
    </section>
  );
}
