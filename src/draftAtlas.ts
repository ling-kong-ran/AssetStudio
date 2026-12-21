import type { VfxGraph } from "./vfx";

/**
 * The bus is synchronous. Only persist a compact reference after IndexedDB
 * committed the PNG. Commands, exports, MCP snapshots and scene interchange
 * still receive self-contained graphs. No data URI is sent to a remote host.
 */
type Atlas = NonNullable<VfxGraph["materialAtlas"]>;
const prefix = "data:image/png;base64,";
const scheme = "draft-atlas:";
const ready = new Map<string,string>();
const ref = /"url":"draft-atlas:([a-f0-9]{64})"/g;
const dbName = "asset-studio-draft-materials";

function openStore():Promise<IDBDatabase> {
  return new Promise((resolve,reject)=>{
    const request = indexedDB.open(dbName,1);
    request.onupgradeneeded = () => {request.result.createObjectStore("png");};
    request.onblocked = request.onerror = () => reject(new Error("ATLAS_CACHE_UNAVAILABLE"));
    request.onsuccess = () => resolve(request.result);
  });
}

async function verify(id:string, url:unknown):Promise<boolean> {
  if(typeof url!=="string" || !url.startsWith(prefix) || url.length>1_500_000 || !/^[a-f0-9]{64}$/.test(id))return false;
  const data = Uint8Array.from(atob(url.slice(prefix.length)), ch=>ch.charCodeAt(0));
  const digest = await crypto.subtle.digest("SHA-256",data);
  const actual = Array.from(new Uint8Array(digest),b=>b.toString(16).padStart(2,"0")).join("");
  return actual===id;
}

export async function rememberAtlas(atlas?:Atlas){
  if(!atlas || ready.get(atlas.id)===atlas.url)return;
  try{
    const {id,url}=atlas;
    if(!await verify(id,url))return;
    const db = await openStore();
    try{
      await new Promise<void>((resolve,reject)=>{
        const tx=db.transaction("png","readwrite");
        tx.oncomplete=()=>resolve();
        tx.onabort=tx.onerror=()=>reject(tx.error);
        tx.objectStore("png").put(url,id);
      });
      ready.set(id,url);
    }finally{db.close();}
  }catch{
    // Private browsing and exhausted disk quotas retain the normal inline format.
  }
}

/** Load referenced tiles before decoding a local draft or another window's change. */
export async function warmDrafts(changed?:string){
  try{
    const ids=new Set<string>();
    const scan=(text:string)=>{
      for(const [,id] of text.matchAll(ref))if(!ready.has(id))ids.add(id);
    };
    if(changed!==undefined)scan(changed);
    else for(let i=0;i<localStorage.length;i++){
      const key=localStorage.key(i);
      if(key && /^asset-studio\.v1\.(?:(?:vfx-lab-)?draft(?:::|$)|(?:p\.[^.]+\.)?composition\.)/.test(key))
        scan(localStorage.getItem(key)??"");
    }
    if(!ids.size)return;
    const db=await openStore();
    try{
      const tx=db.transaction("png","readonly"), table=tx.objectStore("png");
      await Promise.all([...ids].map(async id=>{
        const url = await new Promise<string>((resolve,reject)=>{
          const get=table.get(id);
          get.onsuccess=()=>resolve(get.result);
          get.onerror=()=>reject(get.error);
        });
        if(await verify(id,url))ready.set(id,url);
      }));
    }finally{db.close();}
  }catch{
    // The bus reports missing references and must not replace the damaged draft.
  }
}

export function serializeDraft(value:unknown):string {
  return JSON.stringify(value,(key,item)=>{
    if(key==="materialAtlas" && item?.layout==="material-grid-v1" && ready.has(item.id) && ready.get(item.id)===item.url)
      return {...item,url:scheme+item.id};
    return item;
  });
}

export function parseDraft(text:string):unknown {
  if(!text.includes(scheme))return JSON.parse(text);
  return JSON.parse(text,(key,item)=>{
    if(key==="materialAtlas" && item?.layout==="material-grid-v1" && typeof item.url==="string" && item.url.startsWith(scheme)){
      const url=ready.get(item.id);
      if(!url || item.url!==scheme+item.id)throw new Error("ATLAS_CACHE_MISSING");
      return {...item,url};
    }
    return item;
  });
}
