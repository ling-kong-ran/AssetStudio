/** March the ink boundary of a registered metal die. The contour is fitted
 * once per material. The front and base are then posed independently for
 * each endpoint by the same function that moves the face of the engraving. */
const segments=2034;
export const maxWalls = 2*segments;
export type DieEdge = {x:number;y:number;r:number;arc:number;layer:number;dx?:number;dy?:number};
type Spot = {x:number;y:number;value:number};
const {min,max,floor,hypot,atan2} = Math;
const outlines = new WeakMap<Uint8ClampedArray,DieEdge[]>();

function luminance(tile:Uint8ClampedArray, x:number, y:number) {
  const i=min(190,max(1,Math.round(95.5*(x+1))));
  const j=min(190,max(1,Math.round(95.5*(1-y))));
  let sum=0;
  for(let dx=-1;dx<=1;dx++)for(let dy=-1;dy<=1;dy++){
    const a=4*((j+dy)*192+i+dx);
    sum+=max(tile[a],tile[a+1],tile[a+2])*(dx===0?2:1)*(dy===0?2:1);
  }
  return sum/(16*255);
}

function march(tile:Uint8ClampedArray,layer:number,steps:number):DieEdge[]{
  const corners:Spot[]=[];
  const result:DieEdge[]=[];
  const inset=layer===1?.5:layer===2?.4:.0;
  // Constrain to the part's annulus. Even an interrupted, asymmetric
  // decoration has a thickness of its own, including its internal holes.
  for(let i=0;i<=steps;i++)for(let j=0;j<=steps;j++){
    const x=2*j/steps-1,y=2*i/steps-1;
    const r=hypot(x,y);
    const val=r<inset||r>.979 ? 0 : luminance(tile,x,y);
    corners.push({x,y,value:val-(layer===3?.167:.193)});
  }
  const stride=steps+1;
  for(let j=0;j<steps;j++)for(let i=0;i<steps;i++){
    const k=j*stride+i;
    const box=[corners[k],corners[k+1],corners[k+stride+1],corners[k+stride]];
    const hits:DieEdge[]=[];
    for(let a=0;a<4;a++){
      const p=box[a],q=box[(a+1)%4];
      if((p.value>=0)===(q.value>=0))continue;
      const s=p.value/(p.value-q.value);
      const x=p.x+(q.x-p.x)*s,y=p.y+(q.y-p.y)*s;
      hits.push({x,y,arc:atan2(x,y),r:hypot(x,y),layer});
    }
    if(hits.length===4){
      const positive=box.reduce((n,s)=>n+s.value,0)>0;
      if(positive!==(box[0].value>0))hits.unshift(hits.pop()!);
    }
    result.push(...hits);
  }
  return result;
}

/** A milling bevel is continuous across marching cells. Join shared
 * endpoints before fairing so adjacent strips agree exactly at the rim.
 * Skip isolated pinholes, which otherwise produce vertical needles. */
type Joint=DieEdge & {near:Joint[];keep?:boolean;nx:number;ny:number};
function fairContours(source:DieEdge[],tile:Uint8ClampedArray){
  const pool=new Map<string,Joint>();
  const refs:Joint[]=source.map(p=>{
    const uid=Math.round(p.x*1e5)+"/"+Math.round(p.y*1e5);
    let q=pool.get(uid);
    if(!q){q={...p,near:[],nx:0,ny:0};pool.set(uid,q);}
    return q;
  });
  for(let i=0;i<refs.length;i+=2){
    refs[i].near.push(refs[i+1]);
    refs[i+1].near.push(refs[i]);
  }
  for(const initial of pool.values()){
    if(initial.keep!==undefined)continue;
    const queue=[initial];initial.keep=false;
    for(let at=0;at<queue.length;at++){
      for(const q of queue[at].near)if(q.keep===undefined){q.keep=false;queue.push(q);}
    }
    if(queue.length>=9)for(const p of queue)p.keep=true;
  }
  const vertices=Array.from(pool.values());
  for(let step=0;step<3;step++){
    for(const p of vertices){
      const [a,b]=p.near;
      const f=step===1?-.13:.219;
      p.nx=p.x+f*((a?.x??p.x)+(b?.x??p.x)-2*p.x);
      p.ny=p.y+f*((a?.y??p.y)+(b?.y??p.y)-2*p.y);
    }
    for(const p of vertices){p.x=p.nx;p.y=p.ny;}
  }
  for(const p of vertices){
    const e=.027;
    const dx=luminance(tile,p.x+e,p.y)-luminance(tile,p.x-e,p.y);
    const dy=luminance(tile,p.x,p.y+e)-luminance(tile,p.x,p.y-e);
    const w=max(.101,hypot(dx,dy));
    p.nx=dx/w;p.ny=dy/w;
  }
  const result:DieEdge[]=[];
  for(let i=0;i<refs.length;i+=2){
    if(!refs[i].keep)continue;
    for(const p of [refs[i],refs[i+1]]){
      const x=p.x+.006*p.nx,y=p.y+.006*p.ny;
      result.push({x,y,arc:atan2(x,y),r:hypot(x,y),layer:p.layer,dx:p.nx,dy:p.ny});
    }
  }
  return result;
}

export function dieEdges(tiles:readonly Uint8ClampedArray[]){
  const key=tiles[1];
  const previous=outlines.get(key);
  if(previous)return previous;
  const cells=[tiles[0],tiles[2],tiles[1]];
  const edges:DieEdge[]=[];
  for(let i=0;i<3;i++){
    let resolution=i===2?96:72;
    const limit=floor(segments*[.37,.244,.386][i])*2;
    let points=march(cells[i],i+1,resolution);
    // Reduce detail uniformly if a high-frequency pattern would exceed
    // the mesh budget. Never cut off an arbitrary half of the silhouette.
    while(points.length>limit){
      resolution=max(8,floor(resolution*.82));
      points=march(cells[i],i+1,resolution);
    }
    edges.push(...fairContours(points,cells[i]));
  }
  outlines.set(key,edges);
  return edges;
}
