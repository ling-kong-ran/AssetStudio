import { useState } from "react";
import { useT } from "../i18n";
import { openAccountDialog, openPlansDialog, presetErrorText, PresetPrice, unlockPreset } from "../presets";
import { loadPaid } from "./definitions";
import type { PaidWorkflow } from "./types";

/** Why this account cannot use a workflow now, and what to do about it. */
export default function GetWorkflow({ paid, hint }: { paid: PaidWorkflow; hint: string }) {
  const t = useT();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const run = (work: () => Promise<unknown>) => {
    setBusy(true);
    setError("");
    void work().catch((err) => setError(presetErrorText(err))).finally(() => setBusy(false));
  };
  const act = paid.fits !== "ok" || paid.access === "per_use" ? null
    : paid.access === "login" ? <button type="button" className="btn btn-primary" onClick={() => openAccountDialog()}>{t("登录")}</button>
    : paid.state === "locked" && paid.access === "credits"
      ? <button type="button" className="btn btn-primary" disabled={busy} onClick={() => run(() => unlockPreset({ ...paid, access: "credits" }))}>{t("解锁")}</button>
    : paid.state === "locked" || paid.state === "expired" ? <button type="button" className="btn btn-primary" onClick={() => openPlansDialog()}>{t("查看方案")}</button>
    : <button type="button" className="btn btn-secondary" disabled={busy} onClick={() => run(async () => {
        await loadPaid(true);
        window.dispatchEvent(new CustomEvent("studio-presets-changed"));
      })}>{t("重试")}</button>;
  return (
    <div className="wf-get">
      <p>{hint}</p>
      {paid.access === "credits" && <PresetPrice price={paid.price} />}
      {act}
      {error && <p className="wf-raw-msg" role="alert">{error}</p>}
    </div>
  );
}
