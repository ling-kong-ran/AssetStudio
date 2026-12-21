import * as T from "three";
import {sweepBlade, swordMist, swordSpray} from "./vfxSword";
import { actionPhase, spiritPose, scatterSpirit, contactWave } from "./vfxSpirit";
import { maxWalls } from "./vfxDie";
import { assembleSeal, scatterSeal, markUV, sealParts } from "./vfxSeal";
import { fractureLimit, fractureSite, openFault } from "./vfxFracture";
import { evaluateParam, integratedRate, type VfxGraph, type VfxLayer } from "./vfx";
import { boundSource, type Medium, type MaterialMotion } from "./vfxMedium";

/** One topology per material layer. Position, UV and four surface attributes
 * are enough to replay these meshes without a camera, scene or JS runtime. */
const tau = Math.PI * 2, rad = Math.PI/180;
const {sin, cos, max, min, exp, abs} = Math;
const clamp = (v:number)=> min(1,max(0,v));
const ease = (a:number,b:number,f:number) => {const t=clamp((f-a)/(b-a));return t*t*(3-2*t);};
const frac = (x:number) => x-Math.floor(x);


export function meshGrid(mode:MaterialMotion): [number,number] {
  switch(mode){
    case "seal":return [16,22];
    case "fault": return [1,16];
    case "print": return [108,108];
    case "light": return [2,2];
    case "crest": case "wall": case "jet": return [16,14];
    case "vapor": return [12,8];
    case "apparition": return [32,20];
    case "surge": return [16,20];
    case "bolt": return [1,1]; // dynamically tessellated into linked channels below
    case "crystal": return [9,6];
    case "stone": return [6,4];
    case "spall": return [8,4];
    case "spark": return [1,1];
    case "scatter":return [20,6];
    case "cut": case "wake": return [42,10];
    case "draw":return [38,4];
    default: return [28,5];
  }
}

const reliefCache=Array.from({length:4},()=>new WeakMap<T.Texture,Uint8ClampedArray>());

/** Decode only the original surface cell. Cached per project texture, never a sample
 * of the screen. The same cell drives displacement at every camera angle. */
export function reliefField(texture:T.Texture,cell=0){
  const cache=reliefCache[cell];
  const cached=cache.get(texture);
  if(cached)return cached;
  const canvas=document.createElement("canvas");
  canvas.width=canvas.height=192;
  const ctx=canvas.getContext("2d",{willReadFrequently:true})!;
  ctx.imageSmoothingQuality="high";
  ctx.drawImage(texture.image as CanvasImageSource,(cell%2)*512,Math.floor(cell/2)*512,512,512,0,0,192,192);
  const texels=ctx.getImageData(0,0,192,192).data;
  cache.set(texture,texels);
  return texels;
}

export type SurfaceData = ReturnType<typeof surfaceBuffers>;
export function surfaceBuffers(mode:MaterialMotion,capacity:number,casting=false,liquid=false) {
  const [nx,ny] = meshGrid(mode);
  const copies = mode==="seal" ? sealParts(casting) : mode==="fault" ? fractureLimit : mode==="surge" ? 5 : mode==="cut" || mode==="wake" ? 3 : mode==="bolt" ? 816 : mode==="spark" ? (liquid?22:12) : mode==="crystal" ? 12 : mode==="vapor" ? 2 :
      mode==="crest" || mode==="jet" || mode==="wall" ? 3 : 1;
  if(mode==="fault"||mode==="seal")capacity=1;
  const baseVertices = (nx+1)*(ny+1)*capacity*copies;
  const sideCount=mode==="seal" && casting?maxWalls:0;
  const maxVertices = baseVertices+4*sideCount;
  const geometry = new T.BufferGeometry();
  const pos = new Float32Array(maxVertices*3);
  const uv = new Float32Array(maxVertices*2);
  const data = new Float32Array(maxVertices*4);
  const tri = new (maxVertices>65535 ? Uint32Array : Uint16Array)((nx*ny*capacity*copies+sideCount)*6);
  let v=0,k=0;
  for(let i=0; i<capacity*copies; i++) {
    for(let j=0;j<=ny;j++) for(let l=0;l<=nx;l++) {
      if(mode==="seal"){
        const coord=markUV(i,l/nx,j/ny,casting);
        uv[v*2]=coord[0];
        uv[v*2+1]=coord[1];
      }else{
        uv[v*2] = l/nx;
        uv[v*2+1] = j/ny;
      }
      if(j<ny && l<nx) {
        tri.set([v,v+1,v+nx+1,v+1,v+nx+2,v+nx+1],k);
        k+=6;
      }
      v++;
    }
  }
  const baseIndices=k;
  for(let i=0;i<sideCount;i++,v+=4,k+=6)tri.set([v,v+1,v+2,v+1,v+3,v+2],k);
  geometry.setIndex(new T.BufferAttribute(tri,1));
  geometry.setAttribute("position",new T.BufferAttribute(pos,3).setUsage(T.DynamicDrawUsage));
  geometry.setAttribute("uv",new T.BufferAttribute(uv,2));
  geometry.setAttribute("state",new T.BufferAttribute(data,4).setUsage(T.DynamicDrawUsage));
  geometry.setDrawRange(0,0);
  return {mode,capacity,casting,liquid,geometry,nx,ny,pos,uv,data,baseVertices,baseIndices,stride:(nx+1)*(ny+1),faces:nx*ny*6};
}

function random(seed:number){
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed/4294967296;
  };
}

/** A ribbon section has two crossed lobes for a flying ember. Bolt segments use
 * tightly overlapped tapered elliptical end caps; no twisting triangle fans. */
type Vertex = (x:number,y:number,z:number,life?:number,gain?:number,detail?:number,scale?:number)=>void;

function lightning(put:Vertex,m:Medium,turn:number,life:number,seed:number,stroke:number,energy:number) {
  const rnd=random(seed), rr=()=>2*rnd()-1;
  const x = m.x + m.reach * cos(turn), z = m.z + m.reach * sin(turn);
  const height=m.height, w=min(.035,.016+.26*m.width), ground=new T.Vector3(m.x,.026,m.z);
  const start=new T.Vector3(x,height,z);
  const section=(a:T.Vector3,b:T.Vector3,width:number,glow:number)=>{
    const dir=b.clone().sub(a).normalize();
    const normal=new T.Vector3(-dir.y,dir.x,0);
    if(normal.lengthSq()<.01) normal.set(1,0,0);
    normal.normalize();
    const l=a.distanceTo(b);
    // A small cap overlap closes acute corners; the falloff is analytic in the shader.
    const half=max(.004,width);
    const base=a.clone().addScaledVector(dir,-half*.23);
    const tip=b.clone().addScaledVector(dir,half*.23);
    const axis=new T.Vector3().crossVectors(dir,normal).normalize();
    for(const side of [normal,axis]) for(const p of [base,tip])for(const s of [-half,half]){
      put(p.x+side.x*s,p.y+side.y*s,p.z+side.z*s,life,glow*energy*(side===axis?.78:1),half/(l+.46*half),s);
    }
  };
  const channel=(from:T.Vector3,to:T.Vector3,steps:number,power:number,depth:number)=>{
    let line=[from,to];
    const span=from.distanceTo(to);
    let spread=span*(depth===0?.155+.023*abs(m.bend):.194);
    for(let n=0;n<steps;n++){
      const split:T.Vector3[]=[];
      for(let j=1;j<line.length;j++) {
        const a=line[j-1],b=line[j];
        const mid=a.clone().lerp(b,.4+.2*rnd());
        mid.x+=spread*rr();mid.z+=spread*rr();mid.y=max(.022,mid.y+spread*.44*rr());
        split.push(a,mid);
      }
      split.push(to);line=split;spread*=.55;
    }
    for(let i=1;i<line.length;i++){
      const s=i/(line.length-1);
      const wd=power*(.85+.25*rnd())*(depth ? (1-s*.88) : (.18+.82*ease(0,.155,s))*(1-.16*s));
      section(line[i-1],line[i],wd,depth?.46+.65*(1-s):.18+.91*ease(0,.13,s));
    }
    if(depth===0) {
      for(let i=0;i<13;i++){
        const p=line[2+Math.floor((i+rnd())*(line.length-5)/13)];
        const a=turn+tau*(i*.618+rnd()*.24);
        const reach=span*(.084+.23*rnd());
        const tip=p.clone().add(new T.Vector3(reach*cos(a),-reach*(.16+1.28*rnd()),reach*sin(a)));
        tip.y=max(.028,tip.y);
        channel(p,tip,4,power*(.28+.27*rnd()),1);
      }
      for(let i=0;i<7;i++){
        const a=turn+tau*i*.38;
        const reach=span*(.061+.19*rnd());
        channel(ground,new T.Vector3(m.x+cos(a)*reach,.021,m.z+sin(a)*reach),4,power*.31,1);
      }
    }
  };
  channel(start,ground,6,w*(.94+.1*sin(stroke)),0);
}

// Eight-neighbor distance to the hot veins in the print. Cache one small
// field per source image rather than sampling a screen or each mesh vertex.
const banks=new WeakMap<Uint8ClampedArray,Float32Array>();
export function incisionField(texels:Uint8ClampedArray) {
  const cached=banks.get(texels);
  if(cached)return cached;
  const side=192;
  const d=new Float32Array(side*side);
  const luminance=d.map((_,i)=>max(texels[i*4],texels[i*4+1],texels[i*4+2])/255);
  // Adapt the center-line threshold to dark art. A dark cell with no useful
  // signal remains flat instead of opening a solid rectangle.
  const threshold=max(.32,min(.75,luminance.slice().sort()[Math.floor(.965*d.length)]*.89));
  for(let i=0;i<d.length;i++)d[i]=luminance[i]>=threshold?0:512;
  for(const step of [1,-1]){
    for(let i=step>0?0:d.length-1; i>=0&&i<d.length;i+=step) {
      const x=i%side, back=i-step*side;
      const left=x>=step && x<side+step;
      if(left)d[i]=min(d[i],d[i-step]+1);
      if(back>=0 && back<d.length) {
        d[i]=min(d[i],d[back]+1);
        if(left)d[i]=min(d[i],d[back-step]+Math.SQRT2);
        if(x>=-step && x<side-step)d[i]=min(d[i],d[back+step]+Math.SQRT2);
      }
    }
  }
  banks.set(texels,d);
  return d;
}

/**
 * Sample emitting material in the same local frame as the print's UV transform.
 * A weighted reservoir follows the actual bent seams. A single low-discrepancy
 * sequence drives loose plates, dust and cinders regardless of camera or frame.
 */
function faultSite(art:Uint8ClampedArray,base:Medium,key:number,ca:number,sa:number) {
  const rand=random(350015+key*137);
  const dir=base.heading*rad,c=cos(dir),s=sin(dir);
  const breadth=max(base.width,min(.77*base.reach,base.width*2.45));
  const center=frac(key*.61803398875)*1.38-.69;
  let best=-1,dx=0,dz=0,heat=0;
  for(let j=0;j<29;j++){
    const x=center+(rand()-.5)*.17,z=(rand()-.5)*1.49;
    const u=.5+.5*(ca*x-sa*z),v=.5-.5*(sa*x+ca*z);
    const i=(Math.floor(clamp(u)*191)*4+Math.floor(clamp(v)*191)*768);
    const energy=max(art[i],art[i+1],art[i+2])/255;
    const weight=energy*(.45+.55*rand())*(1.-.12*z*z);
    if(weight>best) {
      dx=x; dz=z; best=weight; heat=energy;
    }
  }
  const d=base.reach*dx;
  const w=dz*breadth+.17*base.bend*base.reach*(dx*dx-.23);
  return {x:base.x+c*d-s*w,z:base.z+s*d+c*w,heat,r:max(abs(dx),abs(dz))};
}

function spall(put:Vertex,origin:{x:number;z:number;heat:number;r:number},key:number,t:number,
               turn:number,size:number,reach:number,rise:number){
  // A broken crust is pulled up by the shock, flips about a jagged edge, then
  // lands on its own broad face. Keep matching upper and lower perimeter sites.
  const rand=random(key+6121);
  const mass=.37+rand()**2*.91;
  const side=rand()>.5?1:-1;
  const delay=origin.r*.084+rand()*.047;
  const age=clamp((t-delay)/(.54+.29*rand()));
  const arc=4.*age*(1.-age);
  const radius=size*(mass+.085)*min(1.,.4+1.43*origin.heat)*1.13;
  const cross=.34+.57*rand();
  const roll=side*((.48+rand()*.78)*arc+.17*age);
  const axis=turn+rand()*1.56;
  const cx=cos(axis),cz=sin(axis);
  const el=.35+.65*rand();
  const amount=reach*(.29+.74*rand())*(1.-exp(-3.74*age));
  const x=origin.x+cos(turn)*amount,z=origin.z+sin(turn)*amount;
  const y=.006+rise*el*arc+radius*(.26+.37*arc);
  const visible=ease(.0,.06,t-delay)*(1.-ease(.63,.995,t))*(.42+.58*ease(.03,.34,origin.heat));
  const split=Array.from({length:8},()=>.58+.67*rand());
  const edge=rand();
  for(let j=0;j<=4;j++) for(let k=0;k<=8;k++){
    const a=tau*k/8;
    const shape=split[k%8];
    const r=radius*shape*[0,.81,1.,.89,0][j];
    const u=cos(a)*r,w=sin(a)*r*cross;
    const h=radius*[-.23,-.14,.09,.16,.28][j]*(.67+.41*shape);
    const dx=u*cos(roll)-h*sin(roll);
    put(x+dx*cx-w*cz,y+u*sin(roll)+h*cos(roll),z+dx*cz+w*cx,t,visible,edge*23.,origin.heat);
  }
}

export function deform(surface:SurfaceData,layer:VfxLayer,graph:VfxGraph,frame:number,index:number,terrain?:Uint8ClampedArray,sealArt?:Uint8ClampedArray[],thickness?:Uint8Array) {
  const m=layer.medium!,mode=m.mode,d=graph.design!,node=layer.nodes[0];
  const {geometry,nx,ny,pos,data}=surface;
  const n=min(surface.capacity,Math.floor(evaluateParam(node,"count",frame)));
  const alpha=evaluateParam(node,"opacity",frame);
  const time=d.loop ? frac(frame/d.frames) : (frame-m.start+.5)/(m.end-m.start);
  const linked = boundSource(graph.layers, layer);
  const parent = linked?.medium;
  if (!layer.visible || (m.bind && !parent) || !n || alpha<=0 || time<0 || time>=1){
    geometry.setDrawRange(0,0);
    return 0;
  }
  let v=0;
  const length=evaluateParam(node,"size",frame);
  const speed=evaluateParam(node,"speed",frame);
  const spin=integratedRate(node,"spin",frame);
  const spinPhase=tau*spin;
  let jiggle=0,fade=1,t=0;
  const put:Vertex=(x,y,z,life=t,gain=fade,detail=jiggle,scale=1)=>{
    pos[v*3]=m.x+(x-m.x)*length;
    pos[v*3+1]=mode==="apparition" ? y*length : max(.003,y*length);
    pos[v*3+2]=m.z+(z-m.z)*length;
    data[v*4]=life;
    data[v*4+1]=gain;
    data[v*4+2]=detail;
    data[v*4+3]=scale;
    v++;
  };
  const slot=Number(layer.id.slice(4));
  const seed=d.seed*517+slot*541;
  const gap=parent?.mode==="fault"?parent:undefined;
  const print=parent?.mode==="print"?parent:gap;
  const seal=parent?.mode==="seal"?parent:undefined;
  const impact=d.event??m.start;
  if(mode==="fault"||mode==="seal"||(seal&&sealArt)){
    if(mode==="seal" && sealArt){
      assembleSeal(put,m,d.seed,time,d.loop,nx,ny,sealArt,impact,surface.uv);
      geometry.getAttribute("uv").needsUpdate=true;
    }
    else if(seal && sealArt)scatterSeal(put,seal,m,d.seed,seed,impact,time,n,sealArt);
    else if(mode==="fault")openFault(put,m,d.seed,time,d.loop);
    const count=v>surface.baseVertices ?
      surface.baseIndices+(v-surface.baseVertices)/4*6 : v/surface.stride*surface.faces;
    geometry.setDrawRange(0,count);
    geometry.getAttribute("position").needsUpdate=true;
    geometry.getAttribute("state").needsUpdate=true;
    return alpha;
  }
  const fault=mode==="print"&&terrain?incisionField(terrain):null;
  const axis=graph.materialAtlas?.features?.angle??0;
  const stretch=1+.06*(graph.materialAtlas?.features?.elongation??0);
  const ca=cos(axis)*stretch,sa=sin(axis)*stretch;
  const charge=m.bind?.relation==="charge";
  const periodic=d.loop;
  const form=parent?.mode==="apparition"?parent:undefined;
  const emitter=linked ? Number(linked.id.slice(4)) : 0;
  const wave=mode==="print" && thickness && form?.follow && !periodic ?
    contactWave(form,impact,frame,d.seed*517+emitter*541,thickness,m.bind?.relation==="splash") : null;
  const shedding=m.bind?.relation==="shed";
  if(shedding && form && terrain){
    scatterSpirit(put,m,form,time,n,seed,d.seed*517+emitter*541,terrain,impact,thickness);
    geometry.setDrawRange(0,v/surface.stride*surface.faces);
    geometry.getAttribute("position").needsUpdate=true;
    geometry.getAttribute("state").needsUpdate=true;
    return alpha;
  }
  const blade=parent?.mode==="cut"?parent:undefined;
  if((mode==="cut" && m.rig && !periodic) || blade) {
    if(blade){
      if(mode==="vapor")swordMist(put,blade,m,time,n,seed,nx,ny);
      else swordSpray(put,blade,m,time,impact,n,seed);
    }else{
      sweepBlade(put,m,time,impact,nx,ny,terrain);
    }
    geometry.setDrawRange(0,v/surface.stride*surface.faces);
    geometry.getAttribute("position").needsUpdate=true;
    geometry.getAttribute("state").needsUpdate=true;
    return alpha;
  }
  if(shedding && parent?.mode==="crystal"){
    for(let i=0;i<n*4;i++){
      const next=random(seed+991*i);
      const angle=next()*tau;
      const r1=next(),r2=next(),r3=next();
      const blade=parent;
      const p=.45+.55*r2, turn=blade.heading*rad;
      const r=p*min(blade.height*.63,blade.reach*.83+.065);
      const ox=blade.x+cos(turn)*r;
      const oz=blade.z+sin(turn)*r;
      const oy=blade.height*p;
      const delay=.46*(1.-p)+.39*r1;
      const age=clamp((time-delay)/(.45+.14*r2));
      const drag=1-exp(-2.16*age), lateral=angle+age*r2;
      const velocity=.031+.28*r3*r3;
      const wind=m.heading*rad+.3*m.bend*(age-.5);
      const wx=cos(wind)*m.reach*.44, wz=sin(wind)*m.reach*.44;
      const dx=cos(lateral)*velocity+wx, dz=sin(lateral)*velocity+wz;
      const x=ox+dx*drag,y=oy+.64*age*m.height*r2-1.37*age*age*(oy+.12),z=oz+dz*drag;
      const gain=ease(0,.09,age)*(1.-ease(.42,.94,age))*ease(.0,.056,y)*(.52+.61*next());
      const width=(.004+.011*r3**4)*(1-.51*age);
      const duration=.034+.076*next();
      for(let side=0;side<2;side++) for(let j=0;j<2;j++) for(const k of [-1,1]){
        const half=width*k*(j?1:.61);
        const d=(1-j)*duration;
        put(x-d*dx+(side?0:half),y-d*(.38*r2-.91*age)+(side?half:0),z-d*dz+(side?0:half*.56),
          age,gain,r3*13.);
      }
    }
    geometry.setDrawRange(0,v/surface.stride*surface.faces);
    geometry.getAttribute("position").needsUpdate=true;
    geometry.getAttribute("state").needsUpdate=true;
    return alpha;
  }

  for(let i=0;i<n;i++) {
    const key=seed+i*1777;
    const rnd=random(key);
    const a=rnd(), b=rnd(), c=rnd(), h=rnd(), s=rnd(), noise=rnd();
    const rank=n===1 ? .5 : (i+.26+.48*b)/n;
    // Strata for composed silhouettes, scrambled emission for showers.
    const wide=mode==="spark" || mode==="stone" || mode==="scatter" || mode==="vapor";
    const fd=wide ? frac(i*.618034+noise*.31) : rank;
    const delay=n===1 ? 0 : m.stagger*(wide ? h : (.5*rank+.5*h));
    t=periodic ? frac(time*max(1,Math.round(speed))+fd) : clamp((time-delay)/max(.01,1-delay)*speed);
    jiggle=noise*17;
    const theta=(m.heading+(fd-.5)*m.spread)*rad+spinPhase;
    const turn=theta+(n>1 ? .06*(2*a-1):0);
    const fx=cos(turn),fz=sin(turn);
    const height=m.height*(n>1?.46+.67*c:1);
    const reach=m.reach*(n>1?.57+.54*s:1);
    const width=m.width*(n>1?.74+.48*a:1);
    const twist=m.bend*(.7+.54*b);

    const canBind=m.bind?.relation==="surface";
    const site=gap && canBind ? fractureSite(gap,d.seed,i+slot*197) : null;
    const bound=site??(canBind && print && terrain ? faultSite(terrain,print,i+d.seed+slot*197,ca,sa) : null);
    const moving=site && gap?.front && !periodic;
    if(moving){
      const lag=mode==="vapor"?1.5+2.1*b:mode==="spark"?.58*a:.67*c;
      const born=max(m.start,gap.start+site.arrival*(gap.end-gap.start)+lag);
      // Clip to the authored lifetime. Fragments cannot precede a distant
      // fracture, even when the artist gave the layer an earlier start.
      const window=max(1,min(m.end-born,(m.end-m.start)*(mode==="vapor"?.62:.55)));
      t=clamp((frame+.5-born)/window*speed);
    }
    if(mode==="spall"){
      const launch=moving ? gap.heading*rad+(i%2?1:-1)*(1.14+.72*h) : turn;
      spall(put,bound??{x:m.x,z:m.z,r:0,heat:.65},key,t,launch,width,reach,height);
      continue;
    }
    const gate=periodic?1:ease(0,.055,t)*(1-ease(.63,1,t));
    fade=gate;
    if(mode==="bolt"){
      lightning(put,m,turn,t,key+Math.floor(frame/2)*101,frame,1-.34*t);
      continue;
    }
    if(mode==="apparition"){
      if(!periodic)t=actionPhase(m,impact,t);
      // Bounding ellipsoid for an emissive medium. The material's three
      // axes rotate as one volume, including in side and overhead views.
      const {az,sx,sz,rx,ry,rz,dx,cy,tilt,upright}=spiritPose(m,t,periodic,turn,twist);
      const g=periodic?.96:ease(.0,.044,t)*(1-ease(.61,1,t));
      for(let j=0;j<=ny;j++) for(let k=0;k<=nx;k++){
        const a=k/nx*tau, b=(j/ny-.5)*Math.PI;
        const x=rx*cos(a)*cos(b),y=ry*sin(b),z=-rz*sin(a)*cos(b);
        const along=dx-tilt*y+upright*z;
        put(m.x+sz*along+sx*x,cy+upright*y+tilt*z,m.z+sx*along-sz*x,
          periodic?.36:t,g,az,rx/ry);
      }
      continue;
    }
    if(mode==="surge"){
      // Each pressurized flow is a swept, corrugated 3D surface. Young material
      // leaves the root as the head slows and folds over; two drops pinch off.
      const mouth=min(.55,width);
      for(let l=0;l<5;l++){
        const main=l===0, drop=l>2;
        const sign=l%2?1:-1;
        const drift=.39+.55*rnd(), roll=rnd(), offset=17*rnd();
        const line=turn+(main?0:sign*(.32+.29*drift));
        const fx=cos(line),fz=sin(line);
        const breadth=main?1:drop?.21+.16*drift:.34+.28*drift;
        const thrust=main?1:drop?.76+.21*roll:.43+.31*roll;
        const localT=periodic?t:clamp((t-.047*l)/(1-.047*l));
        const rise=periodic?.89+.12*sin(time*tau+offset):1-exp(-7.6*localT);
        const loss=periodic?0:ease(.55+roll*.22,.99,localT);
        const launch=drop?ease(.11,.32,localT):ease(0,.058,localT);
        const volume=mouth*breadth*(.42+.58*rise)*(1.-.86*loss);
        const sub=periodic?1:launch*(1.-loss);
        for(let j=0;j<=ny;j++){
          const sec=j/ny;
          const p=drop?.93+.21*localT+.13*(sec-.5):sec;
          const phase=periodic?tau*time:localT*6.8;
          const bend=twist*(.56*p*p-.21*p)+.08*sin(p*5.+offset+phase);
          const wave=offset+5.2*p-phase;
          const arch=drop?sin(Math.PI*sec):sin(Math.PI*(.11+.89*sec));
          const mass=volume*max(0,arch)**.64*(drop?.36:main?.39:.32)*
            (.85+.147*cos(wave*2)+.084*sin(wave*3));
          const radius=reach*thrust*(.37*p+.77*p*p)*rise+
            (drop?localT*.29:0.)+.024*sin(wave*2.1)*p;
          const tip=drop?height*(sec-.5)*.096:0;
          const lift=height*thrust*(1.69*p-.76*p*p)*rise*(1.-.63*loss)+tip-
            (drop?1.45*localT*localT:.11*p*p*localT);
          const sideways=(main?0:sign*mouth*p*(drop?.41:.31))+
            p*(.36*reach*bend+.17*mouth*sin(wave));
          for(let k=0;k<=nx;k++){
            const angle=tau*k/nx+bend+.32*sin(wave);
            const facet=1+.23*sin(3*angle+wave)+.113*sin(5*angle-2.74*wave)+.07*cos(7*angle+wave);
            const dx=mass*facet*cos(angle);
            const dz=mass*facet*sin(angle)*(.57+.23*roll);
            const r=radius+dz*(1.-.5*p);
            const lip=-(.3+.52*p)*dz+.25*dx*sin(wave);
            put(m.x+r*fx-(sideways+dx)*fz,.008+lift+lip,m.z+r*fz+(sideways+dx)*fx,
              periodic?.29:t,sub,offset,drop?.12:breadth);
          }
        }
      }
      continue;
    }
    if(mode==="crystal"){
      // Growth starts inside the contact surface. The long plane follows the local
      // fault, the tip shears outwards, and secondary slivers split at its foot.
      const strike=print ? rad*print.heading : turn+1.57;
      const tangentX=cos(strike),tangentZ=sin(strike);
      const offset=n>1 ? (rank-.5)*min(1.74,max(width*1.91*n,reach*1.5)) : 0;
      const crook=twist*offset*offset*.48;
      const px=m.x+tangentX*offset-tangentZ*crook;
      const pz=m.z+tangentZ*offset+tangentX*crook;
      const harpoon=[.59,1,.55,.21,.44,.61,.56,.82,.7];
      const thin=[.03,.02,.17,.3,.27,-.03,-.19,-.22,-.13];
      const cross=[-1,-.72,-.07,.29,.74,1,.63,-.21,-.77];
      for(let l=0;l<4;l++){
        const f=l===0, sign=l%2===0?1:-1;
        const rake=turn+sign*(f?0:(.46+l*.19))+.12*(c-.5);
        const len=f ? 1 : (.16+.35*rnd())*(l===3?.61:1);
        const w=min(.26,width)*len*(f?1.14+.39*b:.74+.7*b);
        const bx=px+tangentX*(f?0:sign*width*(.49+.6*rnd()))+cos(rake)*w*.12;
        const bz=pz+tangentZ*(f?0:sign*width*(.49+.6*rnd()))+sin(rake)*w*.12;
        const growth=periodic ? .91+.09*cos(tau*t) : 1-exp(-max(0,t-.018*l)*(f?17:13));
        const breaks=periodic?0:ease(.54+.19*h-.04*l,1,t);
        const top=height*len*growth;
        const lean=min(height*.63,reach*(f?.83:1.7)+.065)*len*growth;
        const tipLean=w*(rnd()<.5?1:-1)*(.36+1.32*rnd());
        const axis=strike+twist*.26+(l?sign*(.72+.5*rnd()):.23*a);
        const root=w*(1-.23*breaks)*growth;
        const angleA=cos(axis),angleB=sin(axis);
        const contrast=jiggle+l*4.173;
        for(let j=0;j<=ny;j++)for(let k=0;k<=nx;k++){
          const r=k%nx, ph=harpoon[(r+i+l)%nx];
          const cut=.57+.33*(.5+.5*cross[r]*sign)+.091*(ph-.5);
          const p=[0,.24*ph,.28+.16*ph,cut-.09,cut,cut+.07,1][j];
          const breadth=[1.01,1.08,.99,.84,.78,.44,0][j];
          const offset=cross[r]+.16*(ph-.5);
          const edge=tipLean*(p-.36*p*p)+root*sign*(j===6?.68:j===5?.37:0);
          const barb=twist*root*1.31*ease(.66,.99,p);
          const dx=offset*root*breadth+edge+barb;
          const dz=thin[r]*root*breadth*(.68+.68*ph);
          const arc=lean*(p*.72+p*p*.28)+root*twist*.16*sin(p*4.92);
          const x=bx+angleA*dx-angleB*dz+cos(rake)*arc;
          const z=bz+angleB*dx+angleA*dz+sin(rake)*arc;
          const y=top*p-.024*(1-p)+.005;
          put(x,y,z,t,(periodic?1:ease(0,.068,t)*(1-breaks*.84))*(f?1:.86),contrast,breaks);
        }
      }
      // The edge shatters progressively. Shards launch from the receding fracture,
      // decelerate and fall independently of the blade's growth envelope.
      for(let l=0;l<8;l++){
        const r1=rnd(), r2=rnd(), r3=rnd();
        const launch=.51+.104*h+l*.031;
        const age=periodic?0:clamp((t-launch)/.314);
        const loft=1.-.077*l;
        const bearing=turn+l*2.4+a;
        const out=min(height*.63,reach*.83+.065)*loft;
        const dist=age*(.13+.36*r2);
        const xc=px+fx*out+cos(bearing)*dist,zc=pz+fz*out+sin(bearing)*dist;
        const yc=height*loft*(1.-.69*age*age)+.95*age*(1-age)*r1;
        const wobble=4.6*age+tau*r3;
        const size=width*(.067+.31*r2*r2)*sin(age*2.91);
        const loss=ease(.01,.12,age)*(1-ease(.49,1,age));
        for(let j=0;j<=ny;j++)for(let k=0;k<=nx;k++){
          const p=j/ny, arc=[0,.3,.7,.94,.74,.43,0][j];
          const r=size*arc, angle=k*tau/nx;
          const x=r*cos(angle), y=size*(p-.5)*(2.8+2*r3), z=r*sin(angle)*.51;
          put(xc+x*cos(wobble)-y*sin(wobble),yc+y*cos(wobble)+x*sin(wobble),zc+z,t,loss,jiggle+l*.5,0);
        }
      }
      continue;
    }
    if(mode==="stone" || mode==="spark"){
      // Launch, contact and restitution occur at different times for each body.
      const flight=.43+.49*b;
      const q=t/flight;
      const bounce=(q-1)/(.23+.23*a);
      const y0=q<=1 ? 4*q*(1-q): bounce<1 ? .39*bounce*(1-bounce):0;
      const y=.017+height*y0;
      const dist=reach*((1-exp(-1.5*min(1,q)))*1.14+.074*clamp(bounce));
      const angle=turn+twist*.26*t;
      const cx=(bound?.x??m.x)+cos(angle)*dist*(bound?.77:1.),cz=(bound?.z??m.z)+sin(angle)*dist*(bound?.77:1.);
      fade=gate*(1-ease(.08+.45*s,1,t));
      if (mode==="spark") {
        // A streak measures displacement over the actual shutter interval.
        const across=.2+.8*noise, ww=(.0039+clamp(width*47)*.008)*(.64+across);
        const span=max(.028,min(.102,width*6.3))*(1.1+1.3*h)*(1-.49*t);
        const yd=q<=1 ? (1-2*q) : -abs(bounce-.5);
        const dx=cos(angle)*span*(1-.62*t),dy=yd*span*min(2,height*3),dz=sin(angle)*span*(1-.62*t);
        const gain=ease(0,.044,t)*(1-ease(.58+.16*s,1,t))*(.62+.94*b)*(.75+.25*sin(time*48+b*25));
        for (let l=0;l<2;l++) for(let j=0;j<2;j++)for(const k of [-1,1]){
          const side=k*ww*(j?.95:.3);
          put(cx-(1-j)*dx+(l?0:-fz*side),y-(1-j)*dy+(l?side:0),cz-(1-j)*dz+(l?0:fx*side),t,gain);
        }
        continue;
      }
      const axis=new T.Vector3(b+.2,.25+noise,s).normalize();
      const angleQ=new T.Quaternion().setFromAxisAngle(axis,a*6.28+min(q,1.15)*(6+c*13));
      const center=new T.Vector3(cx,y+width*.18,cz);
      const weight=ease(.0,.06,t)*(1-ease(.68,.98,t));
      const local=new T.Vector3();
      const ring=Array.from({length:nx},()=>.54+.73*rnd());
      const cool=!!layer.tint && Number.parseInt(layer.tint.slice(5,7),16)>
        Number.parseInt(layer.tint.slice(1,3),16)+15;
      const radius=width*(cool?.078+.62*noise**3+(i%13===0?.23:0):.19+.83*noise**2+(i%6===0?.26:0))*weight;
      fade=ease(0,.04,t)*(1-ease(.69,1,t));
      for(let j=0;j<=ny;j++) for(let k=0;k<=nx;k++) {
        const p=j/ny, u=k/nx;
        const theta=u*tau+.58*p+.17*noise;
        const wf=[0,.87,1,.71,0][j];
        const r=ring[k%nx]*wf*radius;
        const depth=cool ? .12+.24*h : .31+.59*h;
        local.set(r*cos(theta)+radius*(p-.5)*.57,
          (p-.5)*radius*(cool?1.22+2.91*a:.95+.9*a), r*sin(theta)*depth);
        local.applyQuaternion(angleQ).add(center);
        put(local.x,local.y,local.z,t,fade,jiggle,.2+.8*noise);
      }
      continue;
    }
    const imprint=mode==="print", light=mode==="light";
    if(imprint||light) fade=periodic ? .91+.08*cos(tau*time) :
      (1-ease(light?.23:.81,1,t))*(light?1-.56*t:1);
    const contact=1-exp(-14*t);
    const lobes=mode==="crest"||mode==="wall"||mode==="jet"||mode==="cut"||mode==="wake"?3:mode==="vapor"?2:1;
    for(let lobe=0;lobe<lobes;lobe++) for(let row=0;row<=ny;row++) for(let col=0;col<=nx;col++){
      const u=col/nx,vv=row/ny,x=2*u-1,z=2*vv-1;
      if(imprint||light){
        const breadth=imprint ? max(width,min(.77*reach, width*2.45)) : width;
        const bend=imprint?.17*m.bend*reach*(x*x-.23):0;
        const dx=fx*x*reach-fz*(z*breadth+bend),dz=fz*x*reach+fx*(z*breadth+bend);
        let height=light?.025+index*.001:.008+index*.001,profile=88,pulse=0;
        if(imprint && terrain){
          const tx=min(191,Math.floor(192*clamp(.5+.5*(ca*x-sa*z))));
          const ty=min(191,Math.floor(192*clamp(.5-.5*(sa*x+ca*z))));
          const distance=fault![ty*192+tx];
          const folds=sin(14.2*x+18.8*z+jiggle)+.7*sin(32*x-15*z+.6*jiggle);
          const fracture=cos(37*x-43*z+2*jiggle)+.39*sin(67*z+43*x);
          const side=.8+.23*sin(4*z-10*x+jiggle)+.07*folds;
          const slab=ease(.44,3.71+.74*folds,distance)*(1.-ease(4.13,13.8+folds,distance));
          const radial=Math.hypot(x,z);
          const quake=clamp(m.height*3.6);
          const waveTime=t-.103*radial-.037*sin(13*x+jiggle);
          const impulse=periodic?.86:(.48+.63*exp(-8*t))*(1-ease(.74,1,t));
          const rise=periodic?.37:(.29+1.01*exp(-55*(waveTime-.109)**2))*(1-ease(.44,.93,t));
          const heave=side*slab*(impulse*.022+quake*rise*.076);
          const release=periodic?.83:ease(-.05,.08,waveTime);
          height+=release*heave*(.87+.23*folds+.115*fracture);
          if(wave){
            const shear=side-.68+.37*folds+.14*fracture;
            pulse=wave(m.x+dx,m.z+dz,max(.13,reach),shear,.14+.45*slab+.66*terrain[ty*192+tx]/255+.23*folds);
            height+=.136*pulse;
          }
          profile=distance;
        }
        const advance=1+.053*pulse;
        put(m.x+dx*advance,height,m.z+dz*advance,
          periodic ? .29 : t,fade,imprint?profile:jiggle,imprint?(wave?-1-pulse:m.height):1);
      } else if(mode==="vapor"){
        // Sample a rolling plume in a small set of overlapping bounds. Hero
        // vapour is advected away from the moving root, never from the
        // fracture solver's disconnected sites. Spread is angular, not a line.
        const cloud=!!form;
        const plume=!!form?.flowPath;
        const phase=noise*tau+2.37*lobe+(periodic ? tau : 1.53)*time;
        const low=lobe===1;
        const flat=m.height<.38;
        const reachFraction=cloud?.52:.78;
        const root=cloud?form!:(print??m);
        const wind=reach*(.018+reachFraction*t);
        const span=(i===0?1.:.59+.56*s)*(low?.72:1);
        const draw=plume&&!periodic?(form?.profile?.updraft??0):0;
        const gather=draw*ease(.04,.34,time)*(1.-ease(.57,.99,time));
        const spout=low?0:gather;
        const w=max(m.width,cloud?.42:.25)*(cloud?.53+.65*t:.39+.51*t)*span*
          (plume?(low?1.:.54+.22*b):1.)*(1.-.31*spout);
        const stretch=plume?(low?.173+.061*draw:min(1.84,min(1.19,max(.38,height/(width+.19)*.91))+spout*(.73+.34*s))):
          low?.237:min(1.71,max(flat?(cloud?.32:.23):.48,height/(width+.19)*1.23));
        const sideBias=plume&&!low?(i%2?-.36:.36)*(1.01-.41*t)*(1.-.66*spout):0;
        const cross=w*((i===0?0:.81*(a-.43))+.236*cos(phase)+.28*t*twist)+sideBias;
        const shoulder=moving?(i%2?1:-1)*gap.width*(.7+.42*t):0;
        const originX=bound?bound.x-shoulder*sin(root.heading*rad):cloud?.74*root.x+.26*m.x:m.x;
        const originZ=bound?bound.z+shoulder*cos(root.heading*rad):cloud?.74*root.z+.26*m.z:m.z;
        // Keep each integration volume an ellipsoid. Pushing its lower
        // vertices onto the floor creates streaks on the front hemisphere.
        const rise=plume? w*stretch+ (low?.009:height*(.43+.34*b)*t*t):
          low?.032+t*.064:height*t*(.28+.23*b)+w*stretch*(cloud?.52:.69);
        const dy=sin(z*Math.PI*.5), arch=cos(z*Math.PI*.5);
        const feed=(1.-.59*spout);
        const dx=(fx*wind-fz*cross)*feed+w*arch*cos(tau*u);
        const dz=(fz*wind+fx*cross)*feed-w*arch*sin(tau*u);
        const lifeGain=periodic?.61+.14*cos(tau*t):ease(0,low?.13:.22,t)*(1-ease(.35+.24*b,.94+.06*c,t));
        put(originX+dx,rise+dy*w*stretch,originZ+dz,t,
          lifeGain*(moving?.64:1)*(.75+.34*h)*(low?.49*(1.-.54*gather):1.+.18*spout)*min(1,1.79/Math.sqrt(n)),jiggle+3.27*lobe,plume?-stretch:stretch);
      } else if(mode==="crest"||mode==="wall"||mode==="jet"){
        const line=mode==="wall", vertical=mode==="jet";
        // Three independent surfaces share the mouth, with smaller curls on either
        // side. The root stays pinned while the energetic tip leans into its heading.
        const side=lobe===0?0:lobe===1?1:-1;
        const base=line?(rank-.5)*1.31:0;
        const stem=max(0,(vv-.084)/.916);
        const vv2=stem*stem;
        const pulse=sin(tau*(t+noise)+x*3.4+stem*4.2+lobe*1.61);
        const wave=.045*pulse*sin(Math.PI*stem);
        const rise=periodic?.86+.13*sin((time+b)*tau):contact*(.92+.18*sin(t*5.1));
        const w=max(width*1.13,min(.47,.29*height+.078))*(.51+.49*rise)*(lobe===0?1:lobe===1?.55:.39);
        const angle=turn+side*(.41+.39*h)+twist*stem*.31;
        const cx=cos(angle),cz=sin(angle);
        const thickness=w*(.24+.59*sin(Math.PI*vv));
        const foot=2*(graph.materialAtlas?.features?.mouth??.5)-1;
        const rootOffset=frac((jiggle+lobe*3.76)*.72)<.45?-foot:foot;
        const lateral=base+thickness*(x-rootOffset*(1-stem)) + stem*side*reach*.13*rise+wave;
        const throwLength=vertical?.61:1.27;
        const dist=reach*(line ? ease(.02,.81,t): (.56*stem+.44*vv2)*throwLength*rise)*
          (lobe===0?1:.55+.21*noise)+thickness*.53*(1.-x*x)+twist*wave;
        const y=.007+height*rise*stem*(lobe===0?1:lobe===1?.52+.09*b:.31+.18*c)+wave*.45;
        put(m.x+cx*dist-cz*lateral,y,m.z+cz*dist+cx*lateral,
          t,(periodic?.87:gate)*(.96+.15*b)*(lobe===0?1:.71),jiggle+lobe*3.76,side);
      } else {
        const inward=mode==="draw", cut=mode==="cut", coil=mode==="coil", wake=mode==="wake";
        if(cut || wake){
          // A leading edge, a twisting mantle and a thinner split trailing edge, all
          // following one accelerated sweep. A low shoulder joins the fracture.
          const k=clamp(t-lobe*.031);
          const tip=ease(.0,.67,k), widthPhase=sin(Math.PI*k);
          const widthFalloff=Math.pow(max(.001,sin(Math.PI*u)),.58);
          const tail=(1.-u)*(.36+.64*widthPhase);
          const side=lobe===0?0:lobe===1?-1:1;
          const kick=sin(3*u+2*k+twist*.82);
          const path=turn+twist*(.12+.42*u)+spinPhase*.17;
          const phi=cut ? m.heading*rad+spinPhase+max(.67,m.spread*rad)*
            (tip-.43-tail*.87)+i*.088+side*.11*tail : path+side*.16*tail;
          const bow=sin(Math.PI*u);
          const trace=width*(.12+.25*widthPhase);
          const envelope=max(.18,min(.66,width*1.68+.23*height+.08));
          const magnitude=lobe===0?1:lobe===1?.67:.39;
          const skew=(z*.63*magnitude+side*(.39+.14*bow))*widthFalloff;
          const ribbon=skew*envelope*(.25+.75*widthPhase);
          const r=reach*(cut?(.18+.68*bow+.16*u): (2*tip-1-tail*1.18))+
            ribbon*(cut?.69:.12)+side*trace*bow;
          const lateral=ribbon*(cut?.38:1.)+.025*twist*sin(10*u+6*k)*bow;
          const y=.034+height*(cut?(u*.78+.22*bow)*(.84+.14*kick)*(.28+.72*tip):
            (.32+.66*widthPhase+.12*bow)) +ribbon*(cut?.89:.56)+side*.055*bow;
          put(m.x+r*cos(phi)-lateral*sin(phi),y,m.z+r*sin(phi)+lateral*cos(phi),
            periodic?.43:t,gate*(lobe===0?1:lobe===1?.62:.49),jiggle+lobe*3.42,side);
          continue;
        }
        const tail=1-u;
        let follow=clamp(t-tail*(inward?.36:.29));
        let travel=1-exp(-4*follow);
        if(inward) travel=(1-follow)**1.22;
        let angle=turn+twist*(.26+follow);
        if(charge) {
          const jitter=sin((col+key)*132.7+Math.floor(frame*.5)*13.1)*.083+sin(follow*33.+a*12.)*.051;
          angle+=jitter;
        }
        let y=.03+height*(inward?travel*.52:sin(follow*Math.PI)*(.78+.22*a));
        const breadth=inward?min(.23,.085+width*1.25) : coil?max(.22,width*1.18) : max(.14,width*1.86);
        const ribbon=breadth*z*.58*(.44+.56*u);
        if(coil){
          follow=periodic?time:t; travel=1-.49*u+.1*sin(6*u+tau*follow);
          angle=turn+tau*(follow+twist*u);
          y=.026+height*u*(periodic?.83:contact);
        }
        const r=reach*travel+ribbon*(coil?1.:.11);
        const side=ribbon*(coil?.12:1.);
        const g=inward?ease(0,.18,t)*(1-ease(.9,1,t)):gate;
        put(m.x+r*cos(angle)-side*sin(angle),y+ribbon*(coil?.8:.43),m.z+r*sin(angle)+side*cos(angle),
          periodic?.33:t,g*(.72+.38*s)*(form?(inward?.36:.19):1));
      }
    }
  }
  geometry.setDrawRange(0,v/surface.stride*surface.faces);
  geometry.getAttribute("position").needsUpdate=true;
  geometry.getAttribute("state").needsUpdate=true;
  return alpha;
}
