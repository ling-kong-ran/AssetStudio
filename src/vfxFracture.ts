import type { Medium } from "./vfxMedium";

/**
 * Fracture paths, not screen-space decals. The path is shared by hot seams,
 * dark overhangs, lifted plates and airborne debris. Units are effect radii.
 */
type Sample = {x:number; z:number; u:number; w:number; depth:number};
type Crack = {path:Sample[]; birth:number; strength:number; index:number; root:boolean; anchor?:number};
const TAU=2*Math.PI;
const {sin,cos,abs,min,max,pow,exp,sqrt}=Math;
const sat=(x:number)=>Math.max(0,Math.min(1,x));
const ease=(a:number,b:number,v:number)=>{const t=sat((v-a)/(b-a));return t*t*(3-2*t);};
const frac=(x:number)=>x-Math.floor(x);
const hash=(k:number)=>frac(Math.sin(k*15.719+1.78)*42157.397);
const rnd=(seed:number)=>()=>hash(++seed);
const spread=(u:number)=>pow(max(.00001,sin(u*Math.PI)),.49);
export const fractureLimit=188;
const cache = new WeakMap<Medium,{key:string;paths:Crack[]}>();

function build(m:Medium,seed:number) {
  const salt=seed%45679;
  const r=rnd(salt);
  const paths:Crack[]=[];
  const heading=m.heading*Math.PI/180;
  const cx=cos(heading),cz=sin(heading);
  const base=min(.55,max(.11,m.width));
  const std=(x:number,z:number,u:number,w:number,depth:number):Sample=>({
    x:m.x+cx*x-cz*z,z:m.z+cz*x+cx*z,u,w,depth
  });
  let pieces=0;

  function seam(count:number,birth:number,strength:number,root:boolean,line:(t:number)=>Sample){
    if(pieces+count>fractureLimit)throw new Error("VFX_FRACTURE_BUDGET");
    const raw=Array.from({length:count+1},()=>.53+.93*r()**1.46);
    const total=raw.slice(1).reduce((a,b)=>a+b,0);
    let dist=0;
    const path=raw.map((length,i)=>{
      if(i)dist+=length;
      const v=line(sat(dist/total));
      v.w*=.79+.37*r();
      v.depth*=.71+.56*r();
      return v;
    });
    paths.push({path,birth,strength,index:paths.length,root});
    pieces+=count;
  }
  if(m.rig==="ring" || m.rig==="spiral"){
    const spiral=m.rig==="spiral";
    const radius=min(1.16,m.reach);
    const groups=spiral?[.0,.49,.75,1.]:[.0,.18,.56,.69,1.];
    for(let j=0;j<groups.length-1;j++){
      const from=groups[j],to=groups[j+1];
      const gap=spiral?.003:.012+.023*r(), offset=(r()-.46)*.142;
      const skew=.91+.12*r();
      seam(Math.ceil((to-from)*88),j*.039,.81+.21*r(),true,u=>{
        const a=from+gap*.5+(to-from-gap)*u;
        const b=TAU*a*(spiral?1.52:1.)*Math.sign(m.bend||1);
        const rho=radius*(spiral?.12+.83*(1-a):.813)+
          (.037*sin(4*b+salt)+offset+.026*(r()-.5)+.014*sin(17*b))*spread(u);
        return std(cos(b)*rho,sin(b)*rho*skew,u,base*min(1,sqrt(spread(u)*1.21)),m.height);
      });
    }
  }else if(m.rig==="claw"){
    for(let j=0;j<3;j++){
      const off=(j-1)*.27;
      const length=m.reach*(j===1?1:j===0?.81:.64);
      const shift=j===0?.09:j===2?-.17:0;
      seam(34,j*.042,.95-j*.081,true,u=>{
        const x=(2*u-1)*length+shift;
        const z=off*(.65+.62*u)+m.bend*.24*(x*x-.34)+.026*(r()-.5)*spread(u);
        return std(x,z,u,base*(j===1?.99:j===0?.68:.5)*spread(u)*(.62+.51*u),m.height*(j===1?1:j===0?.72:.54));
      });
    }
  }else if(m.rig==="fork"){
    for(const side of [-1,1]){
      const extent=.89+.18*r();
      seam(34,side===1?.03:0,.93,true,u=>{
        const x=side*m.reach*(.014+.912*u)*extent;
        const z=.36-.37*u+.32*sin(u*3.7)*side*m.bend+.047*(r()-.5);
        return std(x,z,u,base*spread(u)*(.94-.42*u),m.height*(1.-.4*u));
      });
    }
  }else{
    const phase=r()*TAU;
    seam(51,0,1,true,u=>{
      const x=m.reach*(u*2-1);
      const z=(m.bend*.36*(u*4*(u-1)+.63)+.051*sin(12*u+phase)+
        .034*sin(27*u+salt)+.052*(r()-.5));
      const weight=.75+.21*cos(u*8.-2.)+.153*sin(24*u);
      return std(x,z,u,base*spread(u)*weight,m.height*weight);
    });
  }

  // Secondary splits stop inside the frame and taper at their ends. Avoid a
  // regularly spaced comb: source sites are distributed within uneven bands.
  const primaries=paths.slice();
  for(const primary of primaries) {
    const teeth=m.rig==="fork";
    const branches=teeth?3:primaries.length===1?6:primaries.length===3?2:1;
    for(let j=0;j<branches;j++){
      const path=primary.path;
      const anchor=path[Math.floor((.124+.743*(j+.19+.67*r())/branches)*(path.length-1))];
      const direction=teeth?-1:(j%2?1:-1);
      const arc=teeth?(primary.index===1?1:-1)*.13:.77+r()*.69;
      const a=heading+(teeth?-1.57+arc:direction*arc);
      const len=teeth?.31+.32*r():.17+.34*r();
      const bend=(r()-.5)*.24;
      seam(teeth?13:8+Math.floor(4*r()),primary.birth+.05+.075*r(),.63+.32*r(),false,u=>{
        const v=(r()-.5)*.033*spread(u)+bend*u*u;
        const w=anchor.w*(teeth?.58:.41)*(.99-u*.66)*min(1,sqrt(spread(u)*1.92));
        return {x:anchor.x+len*u*cos(a)-v*sin(a),z:anchor.z+len*u*sin(a)+v*cos(a),
          u,w,depth:anchor.depth*.58};
      });
      if (m.front) paths[paths.length-1].anchor=arrival(m,primary,anchor.u);
    }
  }
  return paths;
}

function pathsFor(m:Medium,seed:number) {
  const key=[seed,m.heading,m.width,m.height,m.bend,m.reach,m.x,m.z,m.rig,m.front?.travel].join("/");
  const item=cache.get(m);
  if(item?.key===key)return item.paths;
  const paths=build(m,seed);
  cache.set(m,{key,paths});
  return paths;
}

// All consumers use the same time of arrival. A branch starts at the instant
// its parent reaches the junction, then runs from the junction to its tip.
function arrival(m:Medium,line:Crack,u:number){
  if(!m.front)return 0;
  if(line.anchor!==undefined)return min(.84,line.anchor+.012+u*min(.118,.28*m.front.travel));
  // A hammer lands over a finite patch, not one zero-width endpoint. The
  // remainder of the seam still takes exactly the authored travel time.
  const footprint=min(.092,.29*m.width/max(.4,m.reach));
  return line.birth+m.front.travel*sat((u-footprint)/(1.-footprint));
}

export function fractureSite(m:Medium,seed:number,i:number) {
  const paths=pathsFor(m,seed);
  const vein=paths[Math.floor(hash(i*3+seed)**1.93*paths.length)];
  const line=vein.path;
  const site=line[Math.min(line.length-2,1+Math.floor(frac(i*.618033+hash(seed)*.41)*(line.length-2)))];
  return {x:site.x,z:site.z,r:m.front?0:abs(site.u-.5)*1.9,heat:.51+.45*spread(site.u),
    arrival:arrival(m,vein,site.u)};
}

type Place=(x:number,y:number,z:number,life:number,gain:number,flow:number,id:number)=>void;

// From the white-hot bottom to each dark shoulder. Endpoints shared by
// adjacent spans keep the core continuous while each plate can tip independently.
const thickness=[.0,.008,.017,.033,.064,.081,.043,.012,0];
const profile=[.0,.085,.17,.232,.271,.46,.78,1.05,1.32];

export function openFault(place:Place,m:Medium,seed:number,time:number,looped:boolean) {
  const front=looped?undefined:m.front;
  for (const line of pathsFor(m,seed)){
    const path=line.path;
    const twist=hash(seed+line.index*512);
    const ring=m.rig==="ring",claws=m.rig==="claw";
    const runs=path.map((p,i)=>{
      const prev=path[max(i-3,0)],next=path[min(i+3,path.length-1)];
      const theta=Math.atan2(next.z-prev.z,next.x-prev.x);
      const delay=m.rig==="fork"||claws?p.u:abs(p.u-.51)*1.88;
      const hit=arrival(m,line,p.u);
      const local=time-hit;
      // The near end cools first, while the distal banks still have time to settle.
      const t=front?sat(local/max(.12,1.-hit-.21*sat(1.-hit/front.travel))):
        looped?.39+.07*sin(TAU*time+delay*6):sat((time-line.birth-.095*delay)/(1.-line.birth));
      const contact=front&&line.root ? (1.-ease(.045,.13,p.u))*(1.-ease(.02,.12,local)) : 0;
      const open=looped?.94:(1-exp(-(front?46.+214.*contact:30.)*t))*(1.-ease(.58,1.,t));
      const liftAge=sat(local/.238);
      const recoil=front?4*liftAge*(1-liftAge)*(.48+.89*front.uplift):
        looped?.68:exp(-47.*(t-.144)**2);
      const heat=front?sat(local/front.heat):t;
      const split=ring?(twist-.41)*.4*(ease(.02,.18,t)-.42*ease(.26,.58,t)):0;
      const slide=ring?sin(line.index*3.7)*.12*ease(.0,.19,t):0;
      return {theta,t,heat,recoil,open,contact,dx:cos(theta)*slide-sin(theta)*split,dz:sin(theta)*slide+cos(theta)*split};
    });
    for(let i=0;i<path.length-1;i++){
      const key=seed+line.index*457+i*29;
      const brightness=hash(key+93);
      // Irregular plates follow arc length. Give the two shoulders different
      // loads, so neither bank rises like a vertical fence of identical fins.
      const u=path[i].u;
      const slab=Math.floor(12*u+.18*sin(33*u+twist*TAU));
      const edge=hash(seed+line.index*67+slab*111);
      const block=front&&line.root ? front.uplift*(.66+.46*edge) : 0;
      for(let j=-8;j<=8;j++) for(let end=0;end<2;end++){
        const {theta,t,heat,open,recoil,contact,dx,dz}=runs[i+end];
        const q=path[i+end];
        const k=abs(j),sign=j<0?-1:1;
        const edgeSeed=key+end*29;
        const shear=hash(edgeSeed)*2.-1.;
        const drift=hash(edgeSeed+76)*.11-.055;
        const offset=theta+sign*Math.PI*.5;
        const tilt=(.83+.39*hash(edgeSeed+3*sign))*(1.-.19*sign);
        const energy=sat(t*(39.+174.*contact))*(1-ease(.68,.99,t+(.11+.18*(line.root?0:1))*abs(q.u-.5)*2.));
        const raised=k>3 ? recoil*(.48+tilt)*.74 : .72*recoil;
        const mass=.3+1.6*min(.47,q.depth);
        const rim=thickness[k]*mass*(.61+raised)*open*min(1,q.w*7.);
        const pitch=(k>=4&&k<=6?(.89+shear*.24+tilt*.16):1.);
        const ridge=(k>=4&&k<=6?1.+drift+sign*.16*shear:1.);
        // Each plate shares a hinge at its outer rim. Neighbouring groups
        // have different inclinations, with the inner ledge kicked up first.
        const hinge=k<3||k>7?0:[.14,.89,1.,.68,.13][k-3];
        const load=block*(1.+sign*(.29-.58*edge));
        const shoulder=front ? 1.12+load*(k<=3?.31:.52) : 1;
        // The hinge cannot lift by more than the available plate length.
        // In particular, narrow tips and sub-cracks must taper to the floor.
        const span=q.w*shoulder;
        const kick=min(q.depth,.5*span)*load*hinge*(.17+.81*recoil)*open;
        const lift=front ? min(rim*pitch+kick,span*(2/3)*open) : rim*pitch;
        const shape=profile[k]*q.w*ridge*min(1,open*1.2)*shoulder;
        const depth=claws?.64:1.;
        const distance=shape*(k>=4&&k<=7?.89+.16*tilt:1.);
        const slip=sign*load*.105*min(span,.48)*open*(1.-.54*recoil)*hinge;
        const push=drift*distance*recoil+slip;
        // Lower emissive seam, inner wall, overhanging broken lip, ash
        // and contact falloff are separate parts of this continuous section.
        place(q.x+cos(offset)*distance+dx+push*cos(theta),
          .004+depth*lift+.003*(1-k/8),
          q.z+sin(offset)*distance+dz+push*sin(theta),heat,
          energy*line.strength,q.u+line.index*2,front?-1.-brightness:brightness);
      }
    }
  }
}
