import { useEffect, useRef, useState } from "react";
import { Play, Sparkles } from "lucide-react";
import { useT } from "./i18n";
import { apiJson } from "./coreApi";
import { loadWorkflowFile } from "./workflow/api";
import { runFileUrl } from "./workflow/ui";
import { STUDIO_RUN_EVENT } from "./workflow/start";
import type { EffectSource } from "./types";

/** A finished run of the effect workflow. `file` and `preview` are paths in the folder of the run, `itemId` is the id a new
 *  effect gets on the stage: what a later request names it by. */
export type FinishedEffect = {
  id: string; runId: string; itemId?: string | null; projectId: string; name: string; brief: string;
  referenceStatus?: "passed" | "manual" | "failed" | "unverified";
  hasReferenceChecks?: boolean;
  mediaDecision?: "accept" | "revise" | "skipped" | "unavailable" | null;
  category: string; file: string; preview: string; updatedAt: number;
};
export const FINISHED_VFX_EVENT = "studio-finished-vfx";

/** The effect a run made, as a file with its pictures. */
export async function readFinishedEffect({ runId, file }: Pick<FinishedEffect, "runId" | "file">, signal?: AbortSignal) {
  return JSON.parse(new TextDecoder().decode(await loadWorkflowFile(runFileUrl(runId, file)!, signal))) as EffectSource;
}

export function useFinishedVfx(project:string|undefined){
  const [current,setCurrent]=useState<{key:string; items:FinishedEffect[]; missing:number}|null>(null);
  const [error,setError]=useState("");
  useEffect(()=>{
    if(project===undefined){setError("");return;}
    let alive=true, pending=false;
    const load=async ()=>{
      if(pending||document.hidden)return;
      pending=true;
      try{
        const {items,missing}=await apiJson<{items:FinishedEffect[];missing:number}>("/workflow/vfx/finished");
        if(alive){setCurrent({key:project,items,missing});setError("");}
      }catch(err){
        if(alive)setError(err instanceof Error ? err.message : String(err));
      }
      finally{pending=false;}
    };
    void load();
    const timer=window.setInterval(load,15000);
    document.addEventListener("visibilitychange",load);
    window.addEventListener(FINISHED_VFX_EVENT,load);
    return ()=>{
      alive=false;
      clearInterval(timer);
      document.removeEventListener("visibilitychange",load);
      window.removeEventListener(FINISHED_VFX_EVENT,load);
    };
  },[project]);
  return {
    items: current && current.key===project?current.items:[],
    /** Finished runs whose files are gone. */
    missing: current && current.key===project?current.missing:0,
    error: project===undefined ? "" : error,
  };
}

/** Bound decoded images to the visible rows. Start animation only on intent. */
function useLocalPreview(path?:string){
  const [photo,setPhoto]=useState<{path:string;src?:string;failed?:boolean}>();
  useEffect(()=>{
    if(!path){setPhoto(undefined);return;}
    let dead=false,url="";
    let retry=0,timer=0;
    const load=()=>void loadWorkflowFile(path).then(bytes=>{
      if(dead)return;
      url=URL.createObjectURL(new Blob([bytes],{type:path.endsWith(".webp")?"image/webp":"image/png"}));
      setPhoto({path,src:url,failed:false});
    }).catch(()=>{
      if(dead)return;
      if(retry<3)timer=window.setTimeout(load,900*2**retry++);
      else setPhoto({path,failed:true});
    });
    load();
    return ()=>{dead=true;window.clearTimeout(timer);if(url)URL.revokeObjectURL(url);};
  },[path]);
  if(!photo || photo.path!==path)return {src:undefined,failed:false};
  return {src:photo.src,failed:Boolean(photo.failed)};
}

export function FinishedTile({effect,eager,onOpen}:{effect:FinishedEffect;eager:boolean;onOpen:(effect:FinishedEffect)=>void}){
  const t=useT();
  const ref=useRef<HTMLButtonElement>(null);
  const [visible,setVisible]=useState(false);
  const [moving,setMoving]=useState(false);
  useEffect(()=>{
    const el=ref.current;
    if(!el || eager)return;
    const observer=new IntersectionObserver(([entry])=>setVisible(entry.isIntersecting),{
      root:el.closest(".asset-library-scroll"),rootMargin:"200px 0px"
    });
    observer.observe(el);
    return ()=>observer.disconnect();
  },[eager]);
  const file=(name:string)=>(eager||visible) ? runFileUrl(effect.runId,effect.preview+"/"+name):undefined;
  const poster=useLocalPreview(file("stage.png"));
  const motion=useLocalPreview(moving?file("sequence.webp"):undefined);
  const previewSrc=motion.src||poster.src;
  const previewFailed=!previewSrc && (motion.failed||poster.failed);
  const play=()=>setMoving(!window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const label=t("打开特效 {name}",{name:effect.name});
  const status = effect.referenceStatus === "passed" ? t("通过") : effect.referenceStatus === "failed" ? t("未通过")
    : effect.referenceStatus === "manual" ? t("待确认") : t("未验证");
  const review = effect.mediaDecision === "accept" ? t("实片复核通过")
    : effect.mediaDecision === "revise" ? t("实片复核建议修改")
    : effect.mediaDecision === "unavailable" ? t("未能复核实片")
    : effect.mediaDecision === "skipped" ? t("未进行实片复核") : "";
  const stills = effect.hasReferenceChecks || (effect.referenceStatus && effect.referenceStatus !== "unverified")
    ? t("参考图") + " · " + status : "";
  const checked = [review, stills].filter(Boolean).join(" · ") || t("已入库");
  return (
    <div className="as-vfx-tile-wrap">
      <button type="button" className="asset-tile finished-vfx-tile" ref={ref} aria-label={label}
        title={checked + " · " + effect.brief} onMouseEnter={play} onMouseLeave={()=>setMoving(false)} onFocus={play} onBlur={()=>setMoving(false)}
        onClick={()=>{
          window.dispatchEvent(new CustomEvent(STUDIO_RUN_EVENT,{detail:{domain:"vfx",runId:effect.runId}}));
          onOpen(effect);
        }}>
        <span className="asset-tile-cover">
          {previewSrc?<img src={previewSrc} alt="" />:previewFailed?<span role="alert">{t("图像读取失败")}</span>:<Sparkles size={18} aria-hidden="true" />}
          <span className="asset-tile-add"><Play size={12}/></span>
        </span>
        <span className="asset-tile-caption">
          <strong>{effect.name}</strong>
          <span className="asset-tile-meta">{checked} · {effect.brief}</span>
        </span>
      </button>
    </div>
  );
}
