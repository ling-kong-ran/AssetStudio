import { useMemo, useState } from "react";
import { Color } from "three";
import { useT } from "../i18n";
import NumField from "../shell/NumField";

type Socket = string | number;
type Value = number | number[];
type Pair = [Socket, Value];
type Node = { id: string; type: string; inputs?: Pair[]; constants?: Pair[]; ramp?: [number, number[]][] };
type Ref = [string, Socket];
type Graph = { nodes: Node[]; links: [Ref, Ref][]; outputs: Record<string, Ref>; alpha?: Ref };

const pair = (row: unknown) => Array.isArray(row) && row.length === 2;
const numeric = (v: unknown): v is Value => Number.isFinite(v) || (Array.isArray(v) && v.length > 0 && v.every(Number.isFinite));

// Only expose fields already authored. Structural and socket validation stays in Blender and the shared backend.
function read(source: string): Graph | string {
  let graph: Graph;
  try { graph = JSON.parse(source); }
  catch (e) { return String(e); }
  if (!Array.isArray(graph?.nodes) || !graph.nodes.every(n => n && typeof n.id === "string" && typeof n.type === "string"
      && [n.inputs, n.constants, n.ramp].every(rows => rows === undefined || (Array.isArray(rows) && rows.every(pair))))
      || new Set(graph.nodes.map(n => n.id)).size !== graph.nodes.length
      || !Array.isArray(graph.links) || !graph.links.every(v => pair(v) && v.every(pair))
      || !graph.outputs || !Object.values(graph.outputs).every(pair)
      || ("alpha" in graph && !pair(graph.alpha))) return "";
  return graph;
}

export default function NodeControls({ source, labels, onChange }: {
  source: string; labels: Record<string, string>; onChange: (graph: Graph) => void;
}) {
  const t = useT();
  const data = useMemo(() => read(source), [source]);
  const [id, select] = useState("");
  if (!source.trim()) return null;
  if (typeof data === "string") return <p role="alert">{t("请检查节点 JSON")}{data && " · " + data}</p>;
  const at = data.nodes.findIndex(n => n.id === id);
  const node = data.nodes[at];
  const update = (action: (node: Node) => void) => {
    const next = structuredClone(data);
    action(next.nodes[at]);
    onChange(next);
  };
  const fields = (label: string, value: Value, set: (v: Value) => void) => {
    if (!numeric(value)) return null;
    const values = Array.isArray(value) ? value : [value];
    return <div className="mc-params"><small>{label}</small><div>{values.map((v, i) =>
      <NumField key={i} label={values.length === 1 ? label : label + " [" + i + "]"}
        value={v} digits={6} trim step={.01} compact
        onChange={n => set(Array.isArray(value) ? values.map((x, j) => i === j ? n : x) : n)} />)}</div></div>;
  };
  return <details className="mc-nodes">
    <summary>{t("节点参数")} · {data.nodes.length}</summary>
    <select aria-label={t("节点参数")} value={node?.id ?? ""} onChange={e => select(e.target.value)}>
      <option value="">{t("选择节点")}</option>
      {data.nodes.map(n => <option value={n.id} key={n.id}>{n.id} · {n.type}</option>)}
    </select>
    {node && <section key={id}>
      <small>{node.type}</small>
      {(["inputs", "constants"] as const).map(group => node[group]?.map(([socket, value], i) =>
        <div key={group + i}>{fields(group + " · " + String(socket), value,
          v => update(n => { n[group]![i][1] = v; }))}</div>))}
      {node.ramp?.map(([pos, rgba], i) => Number.isFinite(pos) && Array.isArray(rgba) && numeric(rgba) && rgba.length === 4 &&
        <div key={i} className="mc-stop">
          <div className="mc-line">
            <input type="color" aria-label={t("颜色") + " " + (i + 1)} value={"#" + new Color().fromArray(rgba).getHexString()}
              onChange={e => update(n => { n.ramp![i][1] = [...new Color(e.target.value).toArray(), rgba[3]]; })} />
            <small>{t("位置")}</small>
            <NumField label={t("位置") + " " + (i + 1)} value={pos} step={.01} digits={6} min={0} max={1} trim compact
              onChange={v => update(n => { n.ramp![i][0] = v; })} />
          </div>
          {fields("RGBA", rgba, v => update(n => { n.ramp![i][1] = v as number[]; }))}
        </div>)}
      {data.links.map(([a, b], i) => (a[0] === id || b[0] === id) && <button type="button" className="btn btn-quiet" key={i}
        onClick={() => select(a[0] === id ? b[0] : a[0])}>{a.join(".")} → {b.join(".")}</button>)}
      {Object.entries(data.outputs).map(([slot, ref]) => ref[0] === id &&
        <small key={slot}>{ref.join(".")} → {labels[slot] ?? slot}</small>)}
      {data.alpha?.[0] === id && <small>{data.alpha.join(".")} → {t("不透明度")}</small>}
    </section>}
  </details>;
}
