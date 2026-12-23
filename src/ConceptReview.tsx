import { useEffect, useRef, useState } from "react";
import { Download, Scan, ArrowUpRight } from "lucide-react";
import { apiBytes, apiJson } from "./coreApi";
import { formatFixed, formatList, formatNumber, formatPercent, t, useT } from "./i18n";
import "./conceptReview.css";

type ViewName = "front" | "side" | "back" | "top";
type Revision = {
  revision: number; asset: string; triangles: number; meshCount: number; buildSeconds: number | null;
  views: Record<ViewName, {match: number; iou: number}>; meanMatch: number;
  ready: boolean; stale: boolean; trusted: ViewName[];
  blockers: string[]; warnings: string[]; parts: string[];
  review: {available: boolean; reason: string | null; shape: number | null; surface: number | null;
    clean: number | null; defects: string[] | null; pass: boolean | null; bar: number | null};
  mesh?: {
    rotation?: {status:string; stepDegrees:number; tested:number; total:number; axes: Record<string,string>;
      pairs:{nodes:string[]; kind:string; hits:number; peakPct:number; peakDegrees:number}[]} | null;
    status: string; seconds: number | null; groups:number;
    count:number; overlaps:number; pairs:{nodes:string[]; state:string; distance:number;
    smallerVolumePct:number|null; volumeUnknown:boolean|null}[]} | null;
  joints?: {ready:boolean; status:"ready"|"partial"; moving:number; colliding:string[]} | null;
};
type Job = {
  id: string; name: string; stage: string; busy: boolean; elapsedSeconds: number;
  remainingSeconds: number; overBudget: boolean; timeBudget: number; maxImageCalls: number;
  usage: {imageCalls: number; cacheHits: number}; selectedRevision: number | null; accepted: number | null;
  acceptedBelow: ("outline" | "review" | "motion")[];
  maxPreviews: number; revisions: Revision[]; downloads: string[]; waitingFor: string | null;
  turnaround: {
    status: "needed" | "ready"; source: string | null;
    dimensions: {width:number; depth:number; height:number} | null;
    consistency: {consistent:boolean; trusted:ViewName[]; repairs:string[]} | null;
    warning?: string | null;
  };
};
const viewNames: Record<ViewName,string> = {
  get front() {return t("正视");}, get side() {return t("右视");}, get back() {return t("背视");}, get top() {return t("顶视");},
};
const sources: Record<string,string> = {
  get provided() {return t("Agent 提供");}, get generated_channel() {return t("图像渠道");},
};
const links: Record<string,string> = {"model.glb": "GLB", "godot.zip": "Godot", "engines.zip": "Unity / UE"};
const contactStates: Record<string,string> = {
  get contained() {return t("包埋");}, get crossing() {return t("表面交叉");}, get penetrating() {return t("实体重叠");},
  get touching() {return t("贴合");}, get clear() {return t("分离");}, get uncertain() {return t("待核对");},
};
const time = (s: number) => t("{m}分{s}秒", {m: String(Math.floor(s/60)), s: String(Math.floor(s%60)).padStart(2,"0")});

function Media({path, label}: {path: string; label: string}) {
  const t = useT();
  const zoom = useRef<HTMLDialogElement>(null);
  const [url, setUrl] = useState("");
  const [error, setError] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    let src = "";
    setUrl("");
    setError(false);
    apiBytes(path,{signal:controller.signal}).then(data => {
      if (controller.signal.aborted) return;
      src = URL.createObjectURL(new Blob([data], {type:/\/(check|poses)/.test(path) ? "image/jpeg" : "image/png"}));
      setUrl(src);
    }).catch(() => { if (!controller.signal.aborted) setError(true); });
    return () => {controller.abort(); if (src) URL.revokeObjectURL(src);};
  }, [path]);
  return <figure>
    {url ? <>
      <button className="cw-zoom" type="button" aria-label={t("放大{label}", {label})} onClick={()=>zoom.current?.showModal()}>
        <img src={url} alt={label}/>
      </button>
      <dialog ref={zoom} aria-label={label} onClick={e=>{if(e.target===zoom.current) zoom.current.close();}}>
        <header>{label}<button type="button" onClick={()=>zoom.current?.close()}>{t("关闭")}</button></header>
        <img src={url} alt={label}/>
      </dialog>
    </> : <span>{error ? t("文件不可用") : t("载入中…")}</span>}
    <figcaption>{label}</figcaption>
  </figure>;
}

export default function ConceptReview({visible,onSelect,onError,onHasJobs}:{
  visible:boolean; onSelect:(id:string)=>void; onError:(msg:string)=>void; onHasJobs?:(hasJobs:boolean)=>void
}) {
  const t = useT();
  const [jobs,setJobs] = useState<Job[]>([]);
  const [key,setKey] = useState("");
  const [selection,setSelection] = useState<{id:string; rev:number}>();
  const [offline,setOffline] = useState(false);
  const [sending,setSending] = useState(false);
  const confirm = useRef<HTMLDialogElement>(null);
  const onHasJobsRef = useRef(onHasJobs);
  onHasJobsRef.current = onHasJobs;
  useEffect(() => {
    const ctrl = new AbortController();
    let timer = 0;
    const refresh = async () => {
      try {
        const data = await apiJson<{jobs:Job[]}>("/mcp/concepts",{signal:ctrl.signal});
        if (!ctrl.signal.aborted) {
          setJobs(data.jobs);
          setOffline(false);
          onHasJobsRef.current?.(data.jobs.length > 0);
        }
      } catch {
        if (!ctrl.signal.aborted && visible) setOffline(true);
      }
      if (!ctrl.signal.aborted && visible) timer = window.setTimeout(refresh, 3500);
    };
    void refresh();
    const onUpdated = () => { void refresh(); };
    window.addEventListener("studio-agent-model-updated", onUpdated);
    return () => {
      ctrl.abort();
      window.clearTimeout(timer);
      window.removeEventListener("studio-agent-model-updated", onUpdated);
    };
  },[visible]);
  const job = jobs.find(j=>j.id===key) || jobs[0];
  if (!visible) return null;
  if (offline) return <p className="concept-watch">{t("单图任务暂时无法同步，正在重连…")}</p>;
  if (!job) return null;
  const base = "/mcp/concepts/" + job.id + "/";
  const v = job.revisions.find(r=>r.revision === (selection?.id === job.id ? selection.rev : job.selectedRevision));
  const done = job.stage==="completed";
  const failsReview = (r: Revision) => r.review.available && !r.review.pass;
  // A revision is only reviewed once its outlines match, so one that misses them is not waiting for a review.
  const lacksReview = (r: Revision) => r.ready && !r.review.available && !r.blockers.length;
  const failsJoints = (r: Revision) => r.joints?.ready===false;
  const stuck = !done && job.revisions.length>=job.maxPreviews
    && job.revisions.every(r=>!r.ready || failsReview(r) || failsJoints(r) || r.stale || r.blockers.length>0);
  const prev = v && job.revisions[v.revision-2];
  const short = v ? v.trusted.filter(name=>v.views[name].match<90) : [];
  const acceptable = !!v && !done && !job.busy && (!v.ready || failsReview(v) || lacksReview(v) || failsJoints(v)) && !v.stale && !v.blockers.length;
  const bars = {outline:t("可信视图的重合率低于 90%"),
    review:v && lacksReview(v) ? t("没有做模型评审：{reason}", {reason: v.review.reason ?? ""}) : t("模型评审的造型分低于及格线"),
    motion:t("活动范围会碰撞")};
  async function accept(revision:number) {
    setSending(true);
    try {
      await apiJson(base+"accept?revision="+revision,{method:"POST"});
      confirm.current?.close();
    } catch {onError(t("没有交付成功。请查看这一版的检查提示后重试。"));}
    setSending(false);
  }
  const sheet = job.turnaround;
  const untrusted = (["back","top"] as ViewName[]).filter(n=>sheet.consistency && !sheet.consistency.trusted.includes(n)).map(n=>viewNames[n]);
  async function download(file:string) {
    try {
      const bytes = await apiBytes(base+file);
      const url = URL.createObjectURL(new Blob([bytes]));
      const a = document.createElement("a");
      a.href=url; a.download=job.name+"-"+file; a.click();
      window.setTimeout(()=>URL.revokeObjectURL(url),15000);
    } catch {onError(t("下载失败，请检查交付包是否仍在工作区。"));}
  }

  return <section className="concept-watch" aria-label={t("单图交付检查")}>
    <header><strong><Scan size={14}/>{t("单图进度")}</strong>
      <span>{done ? t("已交付") : job.busy ? t("处理中") : stuck ? t("未达标，未交付") : v ? t("等待核对") : sheet.status==="needed" ? t("等待四视图") : t("规划结构")}</span>
    </header>
    <select aria-label={t("单图任务")} value={job.id} onChange={e=>{setKey(e.target.value);setSelection(undefined);}}>
      {jobs.map(j=><option key={j.id} value={j.id}>{j.name} · {j.id.slice(-4)}</option>)}
    </select>
    <div className="cw-budget">
      <span>{done ? t("用时 {time}", {time: time(job.elapsedSeconds)}) : job.overBudget ? t("已超出目标时间") : t("剩余 {time}", {time: time(job.remainingSeconds)})}</span>
      <span>{t("出图 {images}/{maxImages}　预览 {previews}/{maxPreviews}", {images: job.usage.imageCalls, maxImages: job.maxImageCalls, previews: job.revisions.length, maxPreviews: job.maxPreviews})}</span>
    </div>
    <progress aria-label={t("时间预算使用率")} max={job.timeBudget} value={Math.min(job.elapsedSeconds,job.timeBudget)}/>
    {job.waitingFor && <p role="status">{job.waitingFor}</p>}
    {sheet.status==="ready" && sheet.dimensions && <details>
      <summary>{t("四视图 · {source} · {width} × {depth} × {height} 米", {source: sources[sheet.source||""] || t("已就绪"), width: formatFixed(sheet.dimensions.width, 2), depth: formatFixed(sheet.dimensions.depth, 2), height: formatFixed(sheet.dimensions.height, 2)})}</summary>
      <Media path={base+"rulers"} label={t("带标尺的四视图")}/>
      {sheet.warning && <small>{sheet.warning}</small>}
      <small>{t("四张图由图像模型根据原图推断，用来量尺寸和投影贴图，与原图矛盾时以原图为准。")}</small>
      {sheet.consistency && sheet.consistency.trusted.length<4 && <small>
        {untrusted.length > 0 && t("{views}图与正视、右视对不上，不作为建模目标。", {views: formatList(untrusted), n: untrusted.length})}
      </small>}
      {sheet.consistency?.repairs.includes("side_mirrored") && <small>{t("右视图和顶视图的前后方向相反，已把右视图左右镜像。")}</small>}
      {sheet.consistency?.repairs.includes("front_rear_swapped") && <small>{t("Agent 核对原图后调换了右视图和顶视图的前后方向。")}</small>}
    </details>}
    {v && <div className="cw-tabs">
      {job.revisions.map(r=><button type="button" key={r.revision} aria-pressed={v===r}
        onClick={()=>setSelection({id:job.id,rev:r.revision})}>{done && r.revision===job.selectedRevision ? t("V{rev} 交付", {rev: String(r.revision)}) : "V"+r.revision}</button>)}
      <button type="button" onClick={()=>onSelect(v.asset)}>{t("打开模型")} <ArrowUpRight size={13}/></button>
    </div>}
    <div className="cw-pair">
      <Media path={base+"concept"} label={t("唯一原图")}/>
      {v && <Media path={base+"check?revision="+v.revision} label={t("V{rev} · 逐视图比对", {rev: String(v.revision)})}/>}
    </div>
    {v && <>
      <div className="cw-key"><b>{t("红色 · 缺失")}</b><b>{t("青色 · 多出")}</b></div>
      <table><thead><tr><th>{t("视图")}</th><th>{t("重合率")}</th><th>{t("严格重叠")}</th></tr></thead>
        <tbody>{(Object.keys(viewNames) as ViewName[]).map(name=><tr key={name}>
          <td>{v.trusted.includes(name) ? viewNames[name] : t("{view}（图纸不一致，不作为目标）", {view: viewNames[name]})}</td>
          <td>{formatPercent(v.views[name].match, 1)}</td><td>{formatPercent(v.views[name].iou, 1)}</td>
        </tr>)}</tbody></table>
      {!(done && job.accepted===v.revision) && <small>{v.stale ? t("这一版按更换前的四视图制作，不能交付。") : v.ready ? t("可信视图的重合率都已达到 90%。") : t("仍有可信视图的重合率低于 90%，这一版不能交付。")}</small>}
      <small>{t("重合率忽略几个像素以内的偏移。它说明模型是否忠实于四视图，四视图本身是推断，不代表独立验收。")}</small>
      {v.review.available ? <div className="cw-review">
        <div><b>{t("模型评审")}</b>　{t("造型 {shape}　表面 {surface}　干净 {clean}（满分 10）", {shape: v.review.shape ?? "–", surface: v.review.surface ?? "–", clean: v.review.clean ?? "–"})}</div>
        {!!v.review.defects?.length && <ol>{v.review.defects.map(d=><li key={d}>{d}</li>)}</ol>}
        {!(done && job.accepted===v.revision) && <small>{v.review.pass
          ? t("造型分达到 {bar} 分。评审由另一个模型对照原图和两张斜视角渲染给出，可能看错。", {bar: v.review.bar ?? "–"})
          : t("造型分低于 {bar} 分，这一版不能交付。评审由另一个模型对照原图和两张斜视角渲染给出，可能看错。", {bar: v.review.bar ?? "–"})}</small>}
      </div> : <small>{t("没有做模型评审：{reason}", {reason: v.review.reason ?? ""})}</small>}
      {acceptable && <>
        <div className="cw-tabs"><button type="button" onClick={()=>confirm.current?.showModal()}>{t("仍按 V{rev} 交付…", {rev: String(v.revision)})}</button></div>
        <dialog ref={confirm} aria-label={t("确认交付未达标的版本")}>
          <header>{t("按 V{rev} 交付", {rev: String(v.revision)})}</header>
          {!v.ready && <p>{t("{views}，低于 90%。重合率只说明模型的轮廓是否贴合四视图，不代表造型好坏。", {views: formatList(short.map(name=>t("{view}图 {match}", {view: viewNames[name], match: formatPercent(v.views[name].match, 1)})))})}</p>}
          {failsJoints(v) && v.joints!.colliding.length>0 && <p>{t("{parts} 在声明的范围内会撞到其他部件。交付包只保留不碰撞的范围，并记录原来声明的范围。", {parts: formatList(v.joints!.colliding)})}</p>}
          {failsReview(v) && <p>{t("模型评审的造型分 {shape}，低于 {bar} 分。评审是另一个模型的看法，可能看错，请自己对照原图确认。", {shape: v.review.shape ?? "–", bar: v.review.bar ?? "–"})}</p>}
          {lacksReview(v) && <p>{t("没有做模型评审：{reason}", {reason: v.review.reason ?? ""})}<br/>{t("造型没有经过独立检查，请自己对照原图确认。")}</p>}
          <p>{t("确认后按这一版生成交付包，任务随即结束，不能再修改。")}</p>
          <div className="cw-tabs">
            <button type="button" onClick={()=>confirm.current?.close()}>{t("取消")}</button>
            <button type="button" disabled={sending} onClick={()=>void accept(v.revision)}>{sending ? t("正在生成交付包…") : t("确认交付")}</button>
          </div>
        </dialog>
      </>}
      {done && job.accepted===v.revision && <small>{t("这一版由用户确认后交付，交付时{reasons}。", {reasons: formatList(job.acceptedBelow.map(b=>bars[b]))})}</small>}
      {v.joints && <details className="cw-mesh">
        <summary>{[t("活动部件 · {n} 个", {n: v.joints.moving}),
          ...(v.joints.colliding.length ? [t("{parts} 会碰撞", {parts: formatList(v.joints.colliding)})] : []),
          ...(v.joints.status==="partial" ? [t("部分未校验")] : [])].join(t("，"))}</summary>
        {v.joints.moving>0 && <Media path={base+"poses?revision="+v.revision} label={t("V{rev} · 活动姿态", {rev: String(v.revision)})}/>}
        {v.joints.colliding.length>0 && !v.joints.ready && <small>{t("声明的范围内会撞到其他部件，Agent 不能交付这一版。仍按这一版交付时，只保留不碰撞的范围。")}</small>}
        {!v.joints.colliding.length && !v.joints.ready && v.joints.moving===0 && <small>{t("这一版没有声明活动部件，不能由 Agent 交付。")}</small>}
        {v.joints.status==="partial" && <small>{t("部分部件的运动检查没有完成，碰撞情况未知。")}</small>}
        {v.joints.moving>0 && <small>{t("打开模型后可以拖动部件试试。")}</small>}
      </details>}
      {v.mesh && v.mesh.status==="ready" && <details className="cw-mesh">
        <summary>{t("装配检查 · {overlaps} 对相交，{groups} 组连通", {overlaps: v.mesh.overlaps, groups: v.mesh.groups})}</summary>
        <small>{t("按风险列出 {shown} / {count} 对邻近部件。重叠按较小实体的体积计算，嵌装时可能符合设计意图。", {shown: v.mesh.pairs.length, count: v.mesh.count})}</small>
        <table><thead><tr><th>{t("部件对")}</th><th>{t("状态")}</th><th>{t("重叠或间距")}</th></tr></thead>
          <tbody>{v.mesh.pairs.map(p=><tr key={JSON.stringify(p.nodes)}>
            <td>{p.nodes.join(" · ")}</td>
            <td>{contactStates[p.state]}{p.volumeUnknown?"*":""}</td>
            <td>{p.smallerVolumePct!=null && p.smallerVolumePct>0 ? formatPercent(p.smallerVolumePct, 2)
              : formatNumber(1000*p.distance, {style: "unit", unit: "millimeter", minimumFractionDigits: 2, maximumFractionDigits: 2})}</td>
          </tr>)}</tbody></table>
        {v.mesh.pairs.some(p=>p.volumeUnknown) && <small>{t("* 只能确认表面关系，无法判定内部体积。")}</small>}
      </details>}
      {v.mesh?.rotation && <details className="cw-mesh" open={v.mesh.rotation.pairs.some(p=>p.kind!=="persistent")}>
        <summary>{t("旋转间隙 · 已测 {tested} / {total} 对", {tested: v.mesh.rotation.tested, total: v.mesh.rotation.total})}</summary>
        <small>{t("每次仅转动一个部件，每隔 {step}° 取样。轴向按 glTF 世界坐标。采样间隙仍可能穿插。", {step: v.mesh.rotation.stepDegrees})}</small>
        {v.mesh.rotation.status!=="ready" && <p>{t("部分实体不闭合或检测未完成，结果不完整。")}</p>}
        {v.mesh.rotation.pairs.length>0 && <table>
          <thead><tr><th>{t("转动件 / 邻件")}</th><th>{t("重叠变化")}</th><th>{t("峰值")}</th><th>{t("角度")}</th></tr></thead>
          <tbody>{v.mesh.rotation.pairs.map(p=><tr key={JSON.stringify(p.nodes)}>
            <td>{p.nodes.join(" / ")}</td><td>{p.kind==="new"?t("新增"):p.kind==="variable"?t("变化"):t("持续")}</td>
            <td>{formatPercent(p.peakPct, 3)}</td><td>{p.peakDegrees}°</td>
          </tr>)}</tbody>
        </table>}
        <small>{t("重叠比例按较小实体的体积计算。持续嵌合可能是轴座设计。")}</small>
      </details>}
      {v.mesh && !["ready","single"].includes(v.mesh.status) && <small>{t("网格距离检查未完成。")}</small>}
      <div>{t("{meshes} 个网格　{triangles} 三角面", {meshes: v.meshCount, triangles: v.triangles})}{v.buildSeconds!=null ? "　"+t("构建 {seconds} 秒", {seconds: Math.round(v.buildSeconds)}) : ""}</div>
      {prev && <small>
        {t("对比 V{rev}　平均重合率 {delta} 个百分点　{faces} 面", {rev: String(prev.revision),
          delta: formatNumber(v.meanMatch-prev.meanMatch, {minimumFractionDigits: 1, maximumFractionDigits: 1, signDisplay: "exceptZero"}),
          faces: formatNumber(v.triangles-prev.triangles, {signDisplay: "exceptZero"})})}
      </small>}
      {v.blockers.map(b=><p role="alert" key={b}>{b}</p>)}
      {!!v.warnings.length && <details><summary>{t("检查提示 · {n}", {n: v.warnings.length})}</summary>{v.warnings.map(w=><p key={w}>{w}</p>)}</details>}
    </>}
    {done && <div className="cw-tabs">{job.downloads.map(file=>
      <button type="button" key={file} onClick={()=>void download(file)}><Download size={12}/>{links[file]}</button>)}</div>}
  </section>;
}
