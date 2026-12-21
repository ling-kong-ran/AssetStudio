import { dieEdges } from "./vfxDie";
import { castLeaf, castStrip } from "./vfxDebris";
import type { Medium } from "./vfxMedium";

/** The die, the two coaxial annuli and the floor all have their own transform.
 * The lower shells share the outer silhouette. The polar seam does not carry
 * any animation or mask boundary. Debris samples these same surfaces. */
type Place=(x:number,y:number,z:number,t:number,gain:number,channel:number,active:number)=>void;
const {sin,cos,PI,min,max,abs,exp,sqrt,floor}=Math;
const TAU=PI*2;
const sat=(x:number)=>min(1,max(0,x));
const ease=(a:number,b:number,v:number)=>{const t=sat((v-a)/(b-a));return t*t*(3-2*t);};
const sectors=6;
// At a shallow angle the darker bevel and the gilt face have separate silhouettes.
const plates=[0,4,5,6,7,8,9,1,2,3];
// Extruded dies own a real edge at every contour. Do not draw the two
// offset backing images from the earlier relief under an extruded face.
export const sealParts=(casting:boolean)=>sectors*(casting?4:plates.length);
const plateIndex=(part:number,casting:boolean)=>casting && part>=sectors ? part+6*sectors : part;
type Surface={x:number,y:number,r:number,arc:number,layer:number,foot:number,high:number,mean:number,dx?:number,dy?:number};

function markPosition(index:number,u:number,v:number):Surface{
  const arc=(index%sectors+u)*TAU/sectors;
  const id=plates[floor(index/sectors)],foot=id>6?.51:id>3?1:0;
  const layer=foot?(id-1)%3+1:id;
  const r=layer===0?1.37*v:layer===1?.49+.526*v:layer===2?.39+.626*v:1.028*v;
  return {x:sin(arc)*r,y:cos(arc)*r,r,arc,layer,foot,high:0,mean:0};
}

export function markUV(index:number,u:number,v:number,casting=false){
  const p=markPosition(plateIndex(index,casting),u,v);
  return [.5+.5*p.x,.5+.5*p.y];
}

function engraving(ink:Uint8ClampedArray,x:number,y:number) {
  const k=4*(min(191,floor(192*sat(.5-y*.5)))*192+min(191,floor(192*sat(.5+x*.5))));
  return max(ink[k],ink[k+1],ink[k+2])/255;
}

function profile(p:Surface,texture:readonly Uint8ClampedArray[]){
  if(!p.layer)return p;
  const ink=texture[p.layer===1?0:p.layer===2?2:1];
  let broad=0,weight=0;
  // 2cm chasing and much broader cast relief. A raw value displacement
  // accidentally converts glints and hairline cracks into sharp needles.
  for(let i=-2;i<=2;i++)for(let j=-2;j<=2;j++){
    const w=(3-abs(i))*(3-abs(j));
    broad+=w*engraving(ink,p.x+.037*i,p.y+.037*j);
    weight+=w;
  }
  p.high=engraving(ink,p.x,p.y);
  p.mean=broad/weight;
  return p;
}

const profiles=new WeakMap<Uint8ClampedArray,Surface[]>();
function surfaceProfile(nx:number,ny:number,texture:readonly Uint8ClampedArray[],casting:boolean){
  let points=profiles.get(texture[1]);
  if(points?.length===(nx+1)*(ny+1)*sealParts(casting))return points;
  points=[];
  for(let part=0;part<sealParts(casting);part++)
    for(let row=0;row<=ny;row++)for(let col=0;col<=nx;col++)
      points.push(profile(markPosition(plateIndex(part,casting),col/nx,row/ny),texture));
  profiles.set(texture[1],points);
  return points;
}

const walls=new WeakMap<Uint8ClampedArray,Surface[]>();
function wallProfile(texture:readonly Uint8ClampedArray[]){
  let points=walls.get(texture[1]);
  if(!points){
    points=dieEdges(texture).map(p=>profile({...p,foot:0,high:0,mean:0},texture));
    walls.set(texture[1],points);
  }
  return points;
}

// The clock is piecewise in anticipation and release. Put the contact on the
// actual event frame regardless of the chosen clip length or anticipation.
export function sealStamp(m:Medium,event:number,time:number){
  const hit=min(.76,max(.105,(event-m.start+.5)/(m.end-m.start)));
  return time<hit?.33*time/hit:.33+.67*(time-hit)/(1.-hit);
}

function platePose(m:Medium,seed:number,time:number,periodic:boolean,layer:number){
  const ward=m.rig==="ward",rift=m.rig==="gateway";
  const angle=m.heading*PI/180;
  const up=ward||rift;
  const ax=cos(angle),az=sin(angle);
  const base=min(1.28,max(.48,m.reach)),rise=max(.082,min(.59,m.height));
  const orient=m.bend<0?-1:1;
  const inset=min(.706,max(.38,m.width));
  const phase=time*TAU;
  const pad=layer===0,outer=layer===1,inner=layer===2,core=layer===3;
  const order=.024+m.stagger*.079;
  const t=periodic?.4:time;
  const outward=m.circuit==="outward",paired=m.circuit==="twins";
  const shift=outer?(outward?.021:-order):inner?(paired?.052:.0):(outward?-.043:order*.27);
  const approach=ease(.015+shift,.232+shift,t);
  const insert=periodic?1:ease(.209+shift,.322+shift,t);
  const strike=periodic?0:exp(-((t-.329-shift*.36)**2)*(m.die?1170:846));
  const recoil=periodic?0:exp(-((t-.393)**2)*269.);
  const drop=periodic?0:ease(core?.607:.502,.98,t);
  const open=periodic?.97:ease(.0,pad?.11:.092,t)*(1-ease(pad?.72:.755,pad?.994:.966,t));
  const spin=outer?1:inner?-1:0;
  const variation=(seed%251)*.024;
  const torque=spin*orient*(.52+min(1.6,abs(m.bend)));
  const rotation=periodic?spin*orient*phase:
    torque*(-.37*(1-approach)-.31*(1-insert)+.061*strike+.13*(t-.36)+.54*drop);
  const coast=periodic?.031*sin(phase+layer):0;
  const scale=pad?1.:(outer?1:inner?.69:inset)*(periodic?1.:
    core?.29+.54*approach+.17*insert+.135*strike-.044*recoil-.28*drop:
     (outer?1.22:.62)+(outer?-.22:.38)*insert-(outer?.096:-.054)*strike+.042*recoil+(outer?.116:-.095)*drop);
  const swing=periodic?1:ease(.03,.308,t);
  const ratchet=m.die && !periodic ? ease(.071,.258,t)-ease(.268,.336,t) : 0;
  const torqueStep=m.die?(.34+.51*m.die.hammer)*ratchet:0;
  const die=m.die;
  const hinge=pad?0:(up?(rift?1.22:.97)*(.33+.67*swing)+coast:
    core?(die?.11+.042*strike:.21+.108*strike):0);
  const hill=periodic?(.047+.025*sin(phase+layer*.61)):
    rise*(core?-.59*(1-insert)+.237*strike+.111*recoil-.43*drop:
      (.62+.33*Number(inner))*(1.-insert)-.145*strike+.11*recoil+.23*drop);
  const y0=pad?.009:up?(.17+sin(hinge)*.98)*base:die?
    .029+rise*(outer?.074:inner?.129:.252):.058+rise*(outer?.114:inner?.25:.431);
  const face=pad?0:(up?rise*(core?.365:inner?.206:.088):0);
  const depth=(.78+1.21*rise)*(.61+.39*insert)*(core?.143:outer?.103:.051);
  return (p:Surface)=>{
    const {arc,r,foot,mean,high}=p;
    const press=.5+.5*cos(arc+1.571);
    const radial=pad?r*.69:core?r*.45:outer?.62+.36*r:.41+.26*r;
    let order=outward?radial:m.circuit==="inward"?1.-radial:paired?
      (outer?.046+.48*press:inner?.41+.34*(1-press):.56+.43*(1-r)):
      m.circuit==="tidal"?.5+.5*p.y: .5+.5*sin(arc+radial*5.1+variation);
    let flash=.59,carving=0;
    if(core && m.carving?.length) {
      let total=0,fire=0,glow=0;
      for(const pin of m.carving){
        const dx=(p.x*.5+.5-pin.u)/pin.rx,dy=(.5-.5*p.y-pin.v)/pin.ry;
        const d2=dx*dx+dy*dy;
        if(d2>5.5)continue;
        const weight=exp(-d2*1.17);
        total+=weight;
        fire+=weight*pin.ignition;
        glow+=weight*pin.flash;
        carving+=weight*pin.depth;
      }
      order+=(fire-total*order)/max(.64,total);
      flash+=(glow-total*flash)/max(.54,total);
      carving=.254*Math.tanh(carving*3.6);
    }
    const swirl=pad?0:sin(arc*(core?3:5)+variation+phase*2.)*r;
    const spiral=pad?0:torque*(1.-r)*.36*(drop+1-insert);
    const fluid=pad?0:(.38+.62*swirl)*drop;
    const radius=base*scale*r*(1.+.094*fluid+(die?0:.004*foot));
    const turned=arc+rotation+spiral-.32*spin*orient*torqueStep;
    const lateral=radius*sin(turned);
    const along=-radius*cos(turned);
    const dome=core?.121*(1.-r*r):.039*sin((r-.48)*5.75);
    const mold=depth*(.14+.825*sqrt(mean)+.105*high);
    const spring=insert*(.87+.13*strike);
    const relief=max(.017,mold+carving*spring);
    const lift=pad?0:insert*dome+face+relief*(1.-.88*foot)+.082*fluid;
    if(die){
      // Cast a sloped, structurally joined shell from the raised relief to
      // the floor. Press all parts down together just before the rebound.
      const push=periodic||pad?0:die.hammer*((core?.096:.051)*strike-.072*recoil);
      const crown=core?.041+(.026+.077*die.thickness)*(1-r*r):.031*die.thickness;
      const lip=core?ease(.31,.86,r):0;
      const curve=spring*(1-.93*lip)*carving;
      const stand=pad?0:face+crown*insert+max(.015,mold*(core?1.-.51*lip:.71)+.87*curve)+.051*fluid;
      const shoulder=up?stand-.046-.074*die.thickness:core?.017+.025*(1-r*r):.004;
      const shell=stand+(shoulder-stand)*foot;
      const plunge=up?0:hill*(core?.34:.71)-push;
      const y=pad?.009:y0+plunge+shell*cos(hinge)-along*sin(hinge);
      const z=along*cos(hinge)+shell*sin(hinge);
      const lit=flash*(1.-.49*die.contrast);
      const stamp=pad?die.contrast:lit;
      // The conductive path crosses the teeth, even when all teeth
      // share the same radius. Travel toward the carved landmark last.
      const walk=.5+.5*cos(arc*orient+variation+radial*(inner?2.8:1.4));
      const sweep=.42*order+.58*walk;
      const chase=core?.49+.48*order:inner?.18+.64*sweep:.034+.67*sweep;
      const inject=outward?(core?.04+.37*order:inner?.16+.55*sweep:.33+.58*sweep):chase;
      const path=pad?order:.5+(inject-.5)*(.72+.45*die.chase);
      return {x:m.x+ax*z+az*lateral,y:max(.006,y),z:m.z+az*z-ax*lateral,
        t:sat(path),open,id:10+(foot?layer+3:layer)+.37*stamp};
    }
    const y=pad?.009:y0+hill+lift*cos(hinge)-along*sin(hinge);
    const z=along*cos(hinge)+lift*sin(hinge);
    return {x:m.x+ax*z+az*lateral,y:max(.006,y),z:m.z+az*z-ax*lateral,
      t:order,open,id:(foot?layer+3:layer)+.37*flash};
  };
}

export function assembleSeal(put:Place,m:Medium,seed:number,time:number,periodic:boolean,
                             nx:number,ny:number,texture:readonly Uint8ClampedArray[],event:number,uv:Float32Array){
  const stamp=periodic?time:sealStamp(m,event,time);
  const poses=[0,1,2,3].map(layer=>platePose(m,seed,stamp,periodic,layer));
  const profile=surfaceProfile(nx,ny,texture,!!m.die);
  for(const p of profile){
    const v=poses[p.layer](p);
    put(v.x,v.y,v.z,v.t,v.open,v.id,periodic?.4:stamp);
  }
  if(!m.die)return;
  const wall=wallProfile(texture);
  let offset=profile.length*2;
  for(let i=0;i<wall.length;i+=2){
    for(const foot of [1,.213,.213,0])for(const j of [i,i+1]){
      const p=wall[j];
      const ramp=foot===1?.031:foot===0?.004:-.009;
      const w=ramp*(p.layer===3?.87:1.);
      const x=p.x+w*(p.dx??0), y=p.y+w*(p.dy??0);
      const v=poses[p.layer]({...p,foot,x,y,r:Math.hypot(x,y),arc:Math.atan2(x,y)});
      uv[offset++]=.5+.5*p.x;
      uv[offset++]=.5+.5*p.y;
      put(v.x,v.y,v.z,v.t,v.open,16+p.layer+.37*(1-foot),periodic?.4:stamp);
    }
  }
}

function rand(seed:number){
  return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
}

/** Emit directly off the illuminated metal, using the moving material frame
 * at release rather than its position now (or a fixed world-space point). */
export function scatterSeal(put:Place,seal:Medium,m:Medium,seed:number,key:number,event:number,
                            time:number,n:number,texture:readonly Uint8ClampedArray[]){
  const late=m.start>=event+4;
  const origin=m.heading*PI/180;
  const orient=seal.bend<0?-1:1;
  // Twelve quads for a folded metal shaving and two per incandescent
  // mote. Attached ridges and off-axis echoes share one particle budget.
  const chips=seal.die && m.rig!=="dust"?floor(n*(late?.46:.27)):0;
  const count=seal.die?n*5-5*chips:4*n;
  for(let i=0;i<count;i++){
    const next=rand(key+i*991);
    const chip=i<chips;
    const idx=next(),scale=next(),energy=next();
    const layer=idx<.48?1:idx<.62?2:3;
    const ink=texture[layer===1?0:layer===3?1:2];
    let best=markPosition(0,0,0),value=-1.;
    for(let j=0;j<14;j++){
      const u=(next()-.5)*m.spread/360+(m.heading-seal.heading)/360+.5;
      const a=(u+2.)*sectors;
      const p=markPosition((layer+6)*sectors+floor(a)%sectors,a%1,sqrt(next()));
      const metric=engraving(ink,p.x,p.y)*(.43+next()*.57);
      if(metric>value){value=metric;best=p;}
    }
    const site=profile(best,texture);
    const delay=late?.43*next()+.14*(1.-site.r):(.21+m.stagger*.48)*next();
    const age=sat((time-delay)/min(1.-delay,.32+.35*energy+.16*Number(late)+.21*Number(chip)));
    const release=m.start+delay*(m.end-m.start);
    const at=sat((release-seal.start)/(seal.end-seal.start));
    const stamp=sealStamp(seal,event,at);
    const point=platePose(seal,seed,stamp,false,layer)(site);
    const radial=Math.atan2(point.z-seal.z,point.x-seal.x);
    const direction=radial+orient*(late?1.18:.51)+(next()-.5)*1.93+.22*sin(origin-radial);
    if(chip){
      const material=m.rig==="flake"?"flake":"foil";
      castStrip(put,material,point,age,.44+.77*scale,energy,direction,
        (.083+m.reach*.71)*(.46+.71*next()),(.129+.79*m.height)*(.51+.94*next()),
        orient*.52+m.bend*.46,m.width,.5+.5*site.x,.5+.5*site.y,true);
      continue;
    }
    castLeaf(put,point,age,(seal.die?.89+1.72*scale:.71+1.26*scale),scale,energy,direction,(.078+m.reach*.77)*(.41+.8*next()),
      (.068+m.height*.91)*(.2+.92*next()),orient*1.42+m.bend*.63,m.width);
  }
}
