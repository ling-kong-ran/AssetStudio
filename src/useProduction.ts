import {useCallback,useEffect,useRef,useState} from "react";
import {apiJson} from "./coreApi";
import {t} from "./i18n";
import {projectDraftKey,reportOpenItemProject} from "./projects";

export interface ProductionAsset {
  id: string;
  name: string;
  source: string;
  size?: number;
  createdAt?: number;
  revisionId?: string;
  parentAssetId?: string | null;
  category?: string;
  motionCategory?: string | null;
  skeletonStandard?: string | null;
  tags?: string[];
  /** The checks that the model does not pass. A person decided to keep it all the same. */
  unmet?: string[];
  operation?: Record<string, unknown> | string | null;
  projectId?: string;
  /** Explicit workflow round number when written by a producer. */
  round?: number | null;
  /** Explicit quality/review score when written by a producer. */
  score?: number | null;
  /** Explicit GLB skin count when provided by the asset record. */
  skinCount?: number;
  /** Explicit GLB animation count when provided by the asset record. */
  animationCount?: number;
  /** Set by the model library on an entry that stands for several rounds of one model. */
  versionCount?: number;
}
/** The optional operation belongs to this exact job. Treat it as untrusted when it comes back from storage. */
interface PendingJob {id:string;label:string;after?:unknown}
interface WatchedJob extends PendingJob {key:string}
interface JobResult {status:string;asset?:ProductionAsset&{warnings?:string[]};error?:string}

export const jsonPost=(data:unknown):RequestInit=>({method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
export function messageOf(error:unknown) {return error instanceof Error ? error.message : String(error)}

/**
 * Collapse explicit parent->child revision chains so libraries (3D Model Library & Motion Library)
 * show ONLY the latest version per lineage, while the Inspector receives the full version history.
 */
export function collapseAssetLineages(
  items: ProductionAsset[],
  selectedId: string,
  options: {
    canonicalName?: (raw: string) => string;
    preferRootName?: boolean;
    cleanTags?: (tags: string[]) => string[];
    tieBreak?: (a: ProductionAsset, b: ProductionAsset) => number;
  } = {},
): {
  heads: ProductionAsset[];
  historyById: Map<string, ProductionAsset[]>;
  selectedCanonicalId: string;
} {
  const byId = new Map(items.map((a) => [a.id, a]));
  const uf = new Map<string, string>(items.map((a) => [a.id, a.id]));
  const find = (x: string): string => {
    let cur = x;
    while (uf.get(cur) !== cur) cur = uf.get(cur)!;
    let node = x;
    while (uf.get(node) !== cur) {
      const next = uf.get(node)!;
      uf.set(node, cur);
      node = next;
    }
    return cur;
  };
  const unite = (a: string, b: string) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) uf.set(ra, rb);
  };

  // Unite explicit parent -> child revision lineage only (never join by name similarity)
  for (const a of items) {
    const parentId =
      a.parentAssetId ||
      (a.operation && typeof a.operation === "object" && typeof (a.operation as Record<string, unknown>).parentId === "string"
        ? String((a.operation as Record<string, unknown>).parentId)
        : null);
    if (parentId && byId.has(parentId)) {
      unite(a.id, parentId);
    }
  }

  const groups = new Map<string, ProductionAsset[]>();
  for (const a of items) {
    const root = find(a.id);
    const list = groups.get(root);
    if (list) list.push(a);
    else groups.set(root, [a]);
  }

  const historyById = new Map<string, ProductionAsset[]>();
  const heads: ProductionAsset[] = [];
  let selectedCanonicalId = selectedId;

  for (const list of groups.values()) {
    const sorted = [...list].sort((a, b) => {
      const ta = a.createdAt ?? 0;
      const tb = b.createdAt ?? 0;
      if (tb !== ta) return tb - ta;
      return options.tieBreak ? options.tieBreak(a, b) : 0;
    });
    const head = sorted[0];
    const nameSource = options.preferRootName ? sorted[sorted.length - 1] : head;
    const displayName = options.canonicalName ? options.canonicalName(nameSource.name) : nameSource.name;
    const nextTags = options.cleanTags ? options.cleanTags(head.tags ?? []) : head.tags;
    heads.push({
      ...head,
      name: displayName,
      tags: nextTags,
      ...(sorted.length > 1 ? { versionCount: sorted.length } : {}),
    });
    for (const item of sorted) {
      historyById.set(item.id, sorted);
      if (item.id === selectedId) {
        selectedCanonicalId = head.id;
      }
    }
  }

  heads.sort((a, b) => (b.createdAt ?? 0) - (a.createdAt ?? 0));
  return { heads, historyById, selectedCanonicalId };
}

function storedJob(key:string):{job:WatchedJob|null;error:string} {
  try {
    const raw=sessionStorage.getItem(key);
    if(raw===null)return {job:null,error:""};
    const item=JSON.parse(raw);
    if(typeof item?.id!=="string" || !item.id || typeof item?.label!=="string")throw Error(t("缺少任务标识或名称"));
    return {job:{...item,key},error:""};
  } catch (error) {return {job:null,error:t("无法恢复上次任务：{reason}",{reason:messageOf(error)})}}
}
function persistJob(key:string,job:PendingJob|null):string|null {
  try {if(job)sessionStorage.setItem(key,JSON.stringify(job));else sessionStorage.removeItem(key);return null}
  catch (error) {return messageOf(error)}
}

/** The asset a workshop shows when it opens next. */
export function rememberSelection(mode: "model" | "motion", assetId: string) {
  try { sessionStorage.setItem(projectDraftKey("asset-studio.selection." + mode), assetId); } catch { /* no storage */ }
}
const MODEL_CATEGORIES = new Set(["rigged_char", "character_anim", "weapon_prop", "scene_prop", "draft", "uncategorized"]);
const MOTION_CATEGORIES = new Set(["motion_clip"]);

export function belongsToMode(asset: ProductionAsset, mode: "model" | "motion"): boolean {
  const cat = asset.category || "uncategorized";
  if (mode === "motion") return MOTION_CATEGORIES.has(cat);
  return MODEL_CATEGORIES.has(cat);
}

/** `onMade` hears of an asset that a job started here has just made. */
export function useProduction(mode:"model"|"motion", onMade?:(assetId:string)=>void){
  const made=useRef(onMade);made.current=onMade;
  const key=projectDraftKey("asset-studio.pending."+mode);
  const [loaded,setLoaded]=useState(false);
  const selectionKey=projectDraftKey("asset-studio.selection."+mode);
  const [allAssets,setAllAssets]=useState<ProductionAsset[]>([]);
  const [assets,setAssets]=useState<ProductionAsset[]>([]),[selected,setSelected]=useState("");
  const [saved]=useState(()=>storedJob(key));
  const [job,setJob]=useState<WatchedJob|null>(saved.job),[submitting,setSubmitting]=useState(false);
  const [progress,setProgress]=useState(""),[error,setError]=useState(saved.error),[notice,setNotice]=useState("");
  const [ended,setEnded]=useState<{id:string;assetId:string|null;after?:unknown}|null>(null);
  const alive=useRef(false),requestNo=useRef(0),busy=useRef(false);
  // A review target or a below-target result is available by id, but is
  // deliberately absent from /assets. Keep it in the viewport only.
  const workflowPreview=useRef<{id:string; projectKey:string}|null>(null);
  const refresh=useCallback(async (focus?:string)=>{
    const ticket=++requestNo.current;
    try {
      const data=await apiJson<{assets:ProductionAsset[]}>("/assets");
      if(!alive.current || ticket!==requestNo.current) return;
      const scoped=data.assets.filter(a=>belongsToMode(a,mode));
      setAllAssets(data.assets);
      setAssets(scoped);
      const preferred =
        mode === "model"
          ? scoped.find(a => a.category === "scene_prop" && a.source !== "builtin")
            ?? scoped.find(a => a.category === "scene_prop")
            ?? scoped.find(a => a.category === "weapon_prop")
            ?? scoped[0]
          : scoped.find(a => a.category === "character_anim") ?? scoped[0];
      let remembered="";
      try{remembered=sessionStorage.getItem(selectionKey)||""}catch{/* no storage */}
      const preview=workflowPreview.current;
      setSelected(old=>{
        if(focus && scoped.some(a=>a.id===focus)) return focus;
        if(preview?.projectKey===selectionKey && old===preview.id) return old;
        return [old,remembered].find(id=>id && scoped.some(a=>a.id===id))||preferred?.id||"";
      });
      setLoaded(true);
    } catch(err){if(alive.current&&ticket===requestNo.current)setError(messageOf(err))}
  },[mode,selectionKey]);
  const previewWorkflowAsset=useCallback((id:string)=>{
    if(mode!=="model" || !id) return;
    workflowPreview.current={id,projectKey:selectionKey};
    setSelected(id);
    void refresh();
  },[mode,selectionKey,refresh]);
  useEffect(()=>{
    const active = assets.find((a) => a.id === selected);
    if(active || selected!==workflowPreview.current?.id) workflowPreview.current=null;
    if(active)try{sessionStorage.setItem(selectionKey,selected)}catch{/* no storage */}
    reportOpenItemProject(active?.projectId ?? null);
  },[selected,selectionKey,assets]);
  useEffect(()=>{
    alive.current=true;void refresh();
    const changed=(ev:Event)=>{
      const focus=(ev as CustomEvent<{selectAssetId?:string}>)?.detail?.selectAssetId;
      void refresh(focus);
    };
    const projectChanged=()=>{ workflowPreview.current=null; void refresh(); };
    const itemsChanged=()=>{ void refresh(); };
    window.addEventListener("studio-assets-changed",changed);
    window.addEventListener("studio-project-changed",projectChanged);
    window.addEventListener("studio-project-items-changed",itemsChanged);
    return ()=>{
      alive.current=false;
      window.removeEventListener("studio-assets-changed",changed);
      window.removeEventListener("studio-project-changed",projectChanged);
      window.removeEventListener("studio-project-items-changed",itemsChanged);
    };
  },[refresh]);
  useEffect(()=>{
    if(!job) return;
    let canceled=false,timer:ReturnType<typeof setTimeout>;
    async function poll(){
      try{
        const data=await apiJson<JobResult>("/production/jobs/"+encodeURIComponent(job!.id));
        if(canceled)return;
        if(data.status==="succeeded"||data.status==="failed"){
          const problem=persistJob(job!.key,null);
          setJob(null);setProgress("");
          // A stored operation that cannot be cleared would run again on the next visit.
          setEnded({id:job!.id,assetId:data.status==="succeeded"?data.asset?.id??null:null,after:problem?undefined:job!.after});
          if(data.status==="succeeded"&&data.asset?.id){
            if(problem)setError(t("成品已保存在库中，但无法清除任务记录，未执行后续操作：{reason}",{reason:problem}));
            setNotice([t("{label}完成",{label:job!.label}),...(data.asset.warnings??[])].join(" · "));
            window.dispatchEvent(new Event("studio-assets-changed"));
            made.current?.(data.asset.id);
            void refresh(data.asset.id);
          } else setError(data.error||t("任务结束，未收到资产结果"));
          return;
        }
        setProgress(data.status==="queued"?t("{label} · 排队中",{label:job!.label}):t("{label} · 处理中",{label:job!.label}));
        timer=setTimeout(poll,850);
      }catch(err){
        if(canceled)return;
        setProgress(t("正在重新连接任务 · {error}",{error:messageOf(err)}));
        timer=setTimeout(poll,3500);
      }
    }
    void poll();
    return ()=>{canceled=true;clearTimeout(timer)};
  },[job,key,refresh]);
  /** Starts a job and gives its id; null, with the reason in `error`, when it did not start. */
  async function start(label:string,path:string,init:RequestInit,after?:Record<string,unknown>):Promise<string|null> {
    if(busy.current||job){setError(t("上一个任务还没有结束，这一步没有开始，请稍后再试"));return null}
    busy.current=true;setSubmitting(true);setProgress(t("{label} · 提交中",{label}));setError("");setNotice("");
    try {
      const result=await apiJson<{jobId:string}>(path,init);
      if(!result.jobId) throw Error(t("创建任务时未返回任务标识"));
      const next={id:result.jobId,label,after}, problem=persistJob(key,next);
      if(alive.current){
        if(problem)setError(t("任务已开始，但无法保存进度。离开后不能自动恢复：{reason}",{reason:problem}));
        setJob({...next,key});
      }
      return next.id;
    }catch(err){if(alive.current){setError(messageOf(err));setProgress("")}return null}
    finally{busy.current=false;if(alive.current)setSubmitting(false)}
  }
  /** Goes on with a job that a window started which is closed by now. */
  const resume=useCallback((id:string,label:string)=>setJob(running=>{
    if(!running)persistJob(key,{id,label});
    return running??{id,label,key};
  }),[key]);
  return {assets,allAssets,selected,setSelected,previewWorkflowAsset,loaded,refresh,start,resume,/** The last job that came to its end, with the asset it made. */ended,busy:!!job||submitting,progress,error,setError,notice,setNotice};
}
