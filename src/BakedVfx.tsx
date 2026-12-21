import { useEffect, useRef, useState } from "react";
import { Play, Sparkles } from "lucide-react";
import { useT } from "./i18n";
import { apiJson } from "./coreApi";
import { loadWorkflowFile } from "./workflow/api";
import { runFileUrl } from "./workflow/ui";
import { STUDIO_RUN_EVENT } from "./workflow/start";

export type BakedEffect = {
  id:string; runId:string; name:string; brief:string;
  projectId:string; preview:string|null;
  variants?: Array<{name:string}>;
};

export function useBakedVfx(project:string|undefined){
  const [current,setCurrent]=useState<{key:string; items:BakedEffect[]}|null>(null);
  const [error,setError]=useState("");
  useEffect(()=>{
    if(project===undefined){setError("");return;}
    let alive=true, pending=false;
    const load=async ()=>{
      if(pending||document.hidden)return;
      pending=true;
      try{
        const {items}=await apiJson<{items:BakedEffect[]}>("/workflow/vfx/baked");
        if(alive){setCurrent({key:project,items});setError("");}
      }catch(err){
        if(alive)setError(err instanceof Error ? err.message : String(err));
      }
      finally{pending=false;}
    };
    void load();
    const timer=window.setInterval(load,15000);
    document.addEventListener("visibilitychange",load);
    window.addEventListener("studio-baked-vfx",load);
    return ()=>{
      alive=false;
      clearInterval(timer);
      document.removeEventListener("visibilitychange",load);
      window.removeEventListener("studio-baked-vfx",load);
    };
  },[project]);
  return {
    items: current && current.key===project?current.items:[],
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

export function BakedTile({effect,eager,onOpen}:{effect:BakedEffect;eager:boolean;onOpen:(id:string)=>void}){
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
  const file=(name:string)=>(eager||visible) && effect.preview ? runFileUrl(effect.runId,effect.preview+"/"+name):undefined;
  const poster=useLocalPreview(file("stage.png"));
  const motion=useLocalPreview(moving?file("sequence.webp"):undefined);
  const previewSrc=motion.src||poster.src;
  const previewFailed=!previewSrc && (motion.failed||poster.failed);
  const play=()=>setMoving(!window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const label=t("打开特效 {name}",{name:effect.name});
  const similar=effect.variants?.length ? "\n"+t("已归组的相似版本：{names}",{names:effect.variants.map(v=>v.name).join(t("、"))}) : "";
  return (
    <div className="as-vfx-tile-wrap">
      <button type="button" className="asset-tile baked-vfx-tile" ref={ref} aria-label={label}
        title={effect.brief+similar} onMouseEnter={play} onMouseLeave={()=>setMoving(false)} onFocus={play} onBlur={()=>setMoving(false)}
        onClick={()=>{
          window.dispatchEvent(new CustomEvent(STUDIO_RUN_EVENT,{detail:{domain:"vfx",runId:effect.runId}}));
          onOpen(effect.id);
        }}>
        <span className="asset-tile-cover">
          {previewSrc?<img src={previewSrc} alt="" />:previewFailed?<span role="alert">{t("图像读取失败")}</span>:<Sparkles size={18} aria-hidden="true" />}
          <span className="asset-tile-add"><Play size={12}/></span>
        </span>
        <span className="asset-tile-caption">
          <strong>{effect.name}</strong>
          <span className="asset-tile-meta">{effect.brief}</span>
        </span>
      </button>
    </div>
  );
}
