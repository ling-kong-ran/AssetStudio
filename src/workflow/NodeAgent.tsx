import { useEffect, useState } from "react";
import { apiJson } from "../coreApi";
import { useT } from "../i18n";
import { messageOf } from "../useProduction";
import { savePlanChange, workflowApi } from "./api";
import { saveDefaults } from "./flow";
import type { NodeAgentOptions, WorkflowRunDetail } from "./types";

interface Capabilities {
  activeCli?: string;
  clis?: Record<string, { label: string; efforts?: string[] | null; listsModels?: boolean }>;
}

interface Choice {id: string; label: string}
const pending = new Map<string, Promise<Choice[]>>();
function modelsOf(cli: string) {
  const existing = pending.get(cli);
  if (existing) return existing;
  const query = apiJson<{models: Choice[]}>(`/production/agent-model/models?cli=${encodeURIComponent(cli)}`)
    .then(result => result.models).finally(() => pending.delete(cli));
  pending.set(cli, query);
  return query;
}

/** A node of the next run, scoped to the CLI selected in the workshop. */
export function NodeAgent({ workflow, node, run }: {
  workflow: string; node: string; run: WorkflowRunDetail | null;
}) {
  const t = useT();
  const [caps, setCaps] = useState<Capabilities>();
  const [saved, setSaved] = useState<NodeAgentOptions>({});
  const [draft, setDraft] = useState<NodeAgentOptions>({});
  const [models, setModels] = useState<Choice[]>([]);
  const [custom, setCustom] = useState(false);
  const [loading, setLoading] = useState(false);
  const [listError, setListError] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [refresh, load] = useState(0);
  const cli = caps?.activeCli;
  const adapter = cli && caps?.clis?.[cli];
  const pinned = run?.selection;
  const override = pinned?.nodeAgents?.[node];
  useEffect(() => {
    let live = true;
    const reload = () => load(i => i + 1);
    window.addEventListener("studio-agent-cli-updated", reload);
    setProblem("");
    setCaps(undefined);
    setModels([]);
    setCustom(false);
    setLoading(false);
    setListError("");
    void Promise.all([apiJson<Capabilities>("/production/agent-model/capabilities"), workflowApi.defaults()])
      .then(([programs, defaults]) => {
        if (!live) return;
        const choice = defaults.nodeAgents?.[workflow]?.[node]?.[programs.activeCli ?? ""] ?? {};
        setCaps(programs);
        setSaved(choice);
        setDraft(choice);
        const id = programs.activeCli;
        if (id && programs.clis?.[id]?.listsModels) {
          setLoading(true);
          void modelsOf(id).then(items => { if (live) setModels(items); })
            .catch(error => { if (live) setListError(messageOf(error)); })
            .finally(() => { if (live) setLoading(false); });
        }
      }).catch(error => { if (live) setProblem(messageOf(error)); });
    return () => { live = false; window.removeEventListener("studio-agent-cli-updated", reload); };
  }, [workflow, node, refresh]);

  const model = draft.model?.trim() ?? "", effort = draft.effort?.trim() ?? "";
  const dirty = model !== (saved.model ?? "") || effort !== (saved.effort ?? "");
  async function submit(clear: boolean) {
    if (!cli || busy) return;
    setBusy(true);
    setProblem("");
    const values = clear || (!model && !effort) ? null : { ...(model && {model}), ...(effort && {effort}) };
    try {
      await savePlanChange(workflow, async () => {
        const next = await saveDefaults({ nodeAgents: { [workflow]: { [node]: { [cli]: values } } } });
        const actual = next.nodeAgents?.[workflow]?.[node]?.[cli] ?? {};
        setSaved(actual);
        setDraft(actual);
        setCustom(false);
      });
    } catch (error) {
      setProblem(messageOf(error));
    } finally {
      setBusy(false);
    }
  }

  const inherit = t("CLI 默认");
  const choices = new Map(models.map(item => [item.id, item.label]));
  for (const id of [saved.model, ...(cli === pinned?.cli ? [override?.model, pinned?.model] : [])]) {
    if (id && !choices.has(id)) choices.set(id, id);
  }
  const manual = custom || (!!model && !choices.has(model));
  return <section className="wf-node-agent" aria-label={t("节点模型")}>
    {pinned?.cli && <span className="dim wf-agent-current">
      {t("本次使用")} · {pinned.cli} · {override?.model || pinned.model || inherit} · {t("思考等级")} {override?.effort || inherit}
    </span>}
    {cli && adapter && (adapter.efforts != null ? <>
      <span className="wf-agent-next">{t("下次运行")} · {adapter.label}</span>
      <label>{t("模型")}
        <select disabled={busy} value={manual ? "custom" : model ? "id:" + model : ""}
          onChange={e => {
            const value = e.target.value;
            setCustom(value === "custom");
            setDraft({...draft, model: value === "custom" ? model : value.slice(3)});
          }}>
          <option value="">{inherit}</option>
          {loading && <option disabled>{t("加载中")}…</option>}
          {Array.from(choices, ([id, label]) => <option key={id} value={"id:" + id} title={id}>{label}</option>)}
          <option value="custom">{t("自定义")}</option>
        </select>
      </label>
      {manual && <label>{t("模型 ID")}
        <input className="input" disabled={busy} value={draft.model ?? ""} placeholder={inherit} spellCheck={false}
          onChange={e => setDraft({...draft, model: e.target.value})} />
      </label>}
      <label>{t("思考等级")}
        {adapter.efforts.length ? <select disabled={busy} value={draft.effort ?? ""}
          onChange={e => setDraft({...draft, effort: e.target.value})}>
          <option value="">{inherit}</option>
          {adapter.efforts.map(level => <option key={level} value={level}>{level}</option>)}
        </select> : <input className="input" disabled={busy} value={draft.effort ?? ""} placeholder={inherit}
          onChange={e => setDraft({...draft, effort: e.target.value})} />}
      </label>
      <button type="button" className="btn btn-secondary" disabled={busy || !dirty || (manual && !model)} onClick={() => void submit(false)}>
        {t("保存")}
      </button>
      <button type="button" className="btn btn-quiet" disabled={busy || (!dirty && !saved.model && !saved.effort)}
        onClick={() => void submit(true)}>{t("恢复 CLI 默认")}</button>
      <small className="dim wf-agent-hint">{t("仅影响此节点调用的 CLI，独立渠道不变。")}</small>
    </> : <span className="dim">{adapter.label} · {t("此 CLI 不支持节点模型参数")}</span>)}
    {listError && <span className="bad" role="alert">{listError}
      <button className="btn btn-quiet" type="button" onClick={() => load(n => n + 1)}>{t("重试")}</button>
    </span>}
    {problem && <span className="bad" role="alert">{problem}
      {!caps && <button className="btn btn-quiet" type="button" onClick={() => load(n => n + 1)}>{t("重试")}</button>}
    </span>}
  </section>;
}
