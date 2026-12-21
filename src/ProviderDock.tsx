import { useEffect, useState } from "react";
import { nativeStudio, openProvider, type ProviderWindowState } from "./coreApi";
import { useT } from "./i18n";
import "./providerDock.css";

const ATTENTION = new Set(["awaiting_auth", "needs_attention"]);

/** Model websites that are open but put away: one small icon each, above the foot of the left rail. */
export function ProviderDock() {
  const t = useT();
  const [windows, setWindows] = useState<ProviderWindowState[]>([]);
  const [error, setError] = useState<string>("");

  useEffect(() => {
    const native = nativeStudio()?.providerWindows;
    if (!native) return;
    let alive = true, heard = false;
    const off = native.onChange((next) => { heard = true; setError(""); setWindows(next); });
    void native.getState()
      .then((now) => { if (alive && !heard) { setError(""); setWindows(now); } })
      .catch((err) => { if (alive && !heard) setError(err instanceof Error ? err.message : String(err)); });
    return () => { alive = false; off(); };
  }, []);

  const away = windows.filter((w) => !w.visible);
  if (!away.length && !error) return null;
  return (
    <div className="provider-dock" role="group" aria-label={t("在线建模网站")}>
      {error && <span className="provider-dock-item is-attention" role="alert" title={error}>!</span>}
      {away.map((w) => {
        const tone = w.stage && ATTENTION.has(w.stage) ? "is-attention" : w.stage ? "is-working" : "";
        const text = w.message ? `${w.name} · ${w.message}` : t("{name} 已收起，点击展开", { name: w.name });
        return (
          <button key={w.provider} type="button" className={`provider-dock-item ${tone}`} aria-label={text}
            style={{ "--done": `${w.percent ?? 0}%` } as React.CSSProperties} onClick={() => void openProvider(w.provider)}>
            <b aria-hidden="true" translate="no">{w.name.slice(0, 1)}</b>
            <span className="provider-dock-tip" aria-hidden="true">{text}</span>
          </button>
        );
      })}
    </div>
  );
}
