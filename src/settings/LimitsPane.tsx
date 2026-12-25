import { useCallback, useEffect, useState } from "react";
import { RotateCcw } from "lucide-react";
import { apiJson } from "../coreApi";
import { formatNumber, tc, useT } from "../i18n";
import NumField from "../shell/NumField";
import { PaneHead, SettingsNotice, SettingsRow, SettingsSection } from "./shared";

/** One entry of `core_daemon/data/const.json`, with the value that counts now and ours. */
type Limit = {
  id: string;
  name: string;
  value: number;
  standard: number;
  unit: string;
  why: string;
  whole: boolean;
  /** Given by a file format or the graphics card: shown, not changed. */
  fixed: boolean;
};
type Limits = { groups: { id: string; name: string; limits: Limit[] }[]; unreadable: string | null };

const text = (err: unknown) => (err instanceof Error ? err.message : String(err));

export default function LimitsPane() {
  const t = useT();
  const [limits, setLimits] = useState<Limits | null>(null);
  const [failed, setFailed] = useState("");
  const load = useCallback(() => {
    setFailed("");
    apiJson<Limits>("/production/limits").then(setLimits, (err) => setFailed(text(err)));
  }, []);
  useEffect(load, [load]);

  const changed = limits?.groups.flatMap((g) => g.limits).filter((l) => l.value !== l.standard).length ?? 0;
  return (
    <div className="sw-pane sw-limits">
      <PaneHead title={t("运行限制")} state={limits && (changed ? t("改过 {n} 项", { n: changed }) : t("全部是默认值"))} />
      <div className="sw-pane-body">
        {failed && (
          <SettingsNotice tone="error" text={failed}
            action={<button type="button" className="btn btn-secondary" onClick={load}>{t("重试")}</button>} />
        )}
        {limits?.unreadable && <SettingsNotice tone="warning" text={limits.unreadable} />}
        {limits?.groups.map((group) => (
          <SettingsSection key={group.id} title={tc(group.name)}>
            {group.limits.map((limit) => <LimitRow key={limit.id} limit={limit} onSaved={setLimits} />)}
          </SettingsSection>
        ))}
      </div>
    </div>
  );
}

function LimitRow({ limit, onSaved }: { limit: Limit; onSaved: (next: Limits) => void }) {
  const t = useT();
  const [typed, setTyped] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState("");
  const name = tc(limit.name), unit = tc(limit.unit);
  const digits = limit.whole ? 0 : 2;
  const said = (value: number) => `${formatNumber(value, { maximumFractionDigits: digits, useGrouping: false })} ${unit}`;

  async function save(value: number | null) {
    setBusy(true);
    setFailed("");
    try {
      onSaved(await apiJson<Limits>(`/production/limits/${limit.id}`, { method: "PUT", body: JSON.stringify({ value }) }));
      setTyped(null);
    } catch (err) {
      setFailed(text(err)); // what was typed stays, so that it can be put right
    } finally {
      setBusy(false);
    }
  }

  return (
    <SettingsRow label={name} top help={tc(limit.why)}>
      {limit.fixed ? <span className="num">{said(limit.value)}</span> : (
        <>
          <NumField label={name} value={typed ?? limit.value} unit={unit} digits={digits} trim disabled={busy}
            onChange={setTyped} onDone={() => { if (typed !== null && typed !== limit.value) void save(typed); }} />
          {limit.value !== limit.standard && (
            <button type="button" className="btn btn-quiet has-icon" disabled={busy} onClick={() => void save(null)}>
              <RotateCcw className="i" />{t("恢复默认（{value}）", { value: said(limit.standard) })}
            </button>
          )}
        </>
      )}
      {failed && <span className="sw-row-bad" role="alert">{failed}</span>}
    </SettingsRow>
  );
}
