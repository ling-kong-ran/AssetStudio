import {castLeaf, castStrip} from "./vfxDebris";
import type {Medium} from "./vfxMedium";

const {min,max,cos,sin,PI,abs,exp,sqrt}=Math;
const clamp=(t:number)=>min(1,max(0,t));
const ease=(a:number,b:number,t:number)=>{
  const k=clamp((t-a)/(b-a));return k*k*(3-2*k);
};
type Write=(x:number,y:number,z:number,age:number,alpha:number,s:number,tag:number)=>void;
const rad=PI/180;
function random(seed:number) {
  return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
}

function timing(m:Medium,event:number){
  const cue=(event+.5-m.start)/(m.end-m.start);
  return cue<=.04||cue>.79?.36:cue;
}

function phase(t:number,hit:number){
  return t<=hit?.36*t/hit:.36+.64*(t-hit)/(1.-hit);
}
function leading(t:number) {
  return .071+.119*ease(.0,.186,t)+.733*ease(.112,.371,t)+.077*ease(.34,.514,t);
}

/** The tip describes a world-space path. One side of the blade is a
 * rolling cutting edge and the other carries fluid pulled away from it.
 * The secondary surfaces are delayed in arc length, not translated copies.
 * The same field supplies release points for the particle tracks. */
function sword(m:Medium){
  const thrust=m.rig==="thrust",hook=m.rig==="hook",low=m.rig==="reap";
  const down=m.rig==="cleave";
  const angle=m.heading*rad, ax=cos(angle),az=sin(angle);
  const height=min(1.84,max(.12,m.height));
  const radius=min(1.34,max(.17,m.reach));
  const curve=min(2.48,max(.38,m.spread*rad*.49));
  const hand=m.bend<0?-1:1;
  const weight=min(1,abs(m.bend)*.62+.15);
  const depth=radius*min(.64,.31+.076*curve);
  const width=min(.86,max(.14,m.width*1.6));
  function axis(q:number) {
    const w=sin(PI*q), c=cos(PI*q),bow=sin((2*q-1)*min(curve,1.46));
    const travel=bow/max(.27,sin(min(curve,1.46)));
    let along=radius*(.78*travel+.22*(2*q-1)), lateral=depth*w*hand, y=0;
    if(thrust) {
      along=radius*(2*q-1);
      lateral=.083*hand*weight*sin(2*q*PI);
      y=.046+height*(.27+.19*q+.124*w);
    }else if(hook){
      const arc=PI*(-.85+1.62*q);
      along=radius*(sin(arc)-.24*c)*.9;
      lateral=hand*radius*(.68*cos(arc)-.19*c);
      y=.067+height*(.076+.43*w+.38*q+.18*sin(2*arc));
    }else if(low){
      along=radius*sin(curve*(q*2-1))/.98;
      lateral=hand*radius*.87*(cos(curve*(q*2-1))-.51);
      y=.056+height*(.14+.35*w+.24*q+.08*sin(2*q*PI));
    }else{
      const s=down?1-q:q;
      along=radius*(.74*travel+.21*(2*q-1)+.27*hand*w);
      y=.027+height*(.926*s+.067*w+.053*sin(2*PI*s));
      lateral=hand*depth*(w-.23)+.16*radius*weight*c;
    }
    return {x:m.x+ax*along-az*lateral,y:max(.017,y),z:m.z+az*along+ax*lateral};
  }
  return function at(q:number,t:number,panel:number){
    const A=axis(q), lo=axis(q-.004), hi=axis(q+.004);
    const tx=hi.x-lo.x,ty=hi.y-lo.y,tz=hi.z-lo.z;
    const len=max(.0001,Math.hypot(tx,ty,tz));
    const x=tx/len,y=ty/len,z=tz/len;
    // Form a local normal with the horizontal swing plane, then rotate it
    // around the edge tangent. No camera data enters any particle vertex.
    const nx=-y*ax, ny=x*ax+z*az, nz=-y*az;
    const n=max(.00001,Math.hypot(nx,ny,nz));
    const px=nx/n,py=ny/n,pz=nz/n;
    const bx=y*pz-z*py,by=z*px-x*pz,bz=x*py-y*px;
    // Tilt the pressure face into the swing so it can part the air on
    // either hand. Only a fine wake turns nearly edge on.
    const facing=ax>=0?1:-1;
    const roll=-(thrust?.55:low?.75:.61)*facing+.21*m.bend*(q-.44)
      +.13*sin(4.5*q+PI*t)+(panel===2?.86*hand:panel===1?-.157:0.);
    const ca=cos(roll),sa=sin(roll);
    const fx=px*ca+bx*sa,fy=py*ca+by*sa,fz=pz*ca+bz*sa;
    const gx=bx*ca-px*sa,gy=by*ca-py*sa,gz=bz*ca-pz*sa;
    const g=ease(.28,.81,t)*weight, lift=sin(PI*q);
    const pitch=g*lift*(.26+.17*cos(6.7*q+1.5*t));
    const swell=(.08+.96*max(.0,lift)**.31)*(thrust?.59:1);
    const bend=panel===2?-.31:panel===1?.137:0.;
    const lash=panel===2?(.13+.24*weight)*sin(7*q+4*t):0.;
    const twist=width*swell*(pitch+bend*(.53+lift*.43)+lash);
    const drag=width*swell*(panel===2?.33:panel===1?.089:-.04)*(.44+weight*lift+.57*g);
    const start={x:A.x+twist*fx+drag*gx,y:A.y+twist*fy+drag*gy,z:A.z+twist*fz+drag*gz};
    const extent=width*swell*(panel===0?1.:panel===1?.852:.59);
    return {start,x,z,extent,fx,fy,fz,gx,gy,gz,weight};
  };
}

// Register the bevel to the brightest unbroken upper ridge of the actual
// crest. The minimum-cost path penalizes jumping to an unrelated sparkle.
// CPU extraction happens once per atlas, then all engines replay the mesh.
const bevels=new WeakMap<Uint8ClampedArray,Float32Array>();
function bevel(field:Uint8ClampedArray){
  const previous=bevels.get(field);
  if(previous)return previous;
  const width=192,height=72;
  const cells=new Uint8Array(width*height);
  let prev=new Float32Array(height),next=new Float32Array(height);
  for(let x=0;x<width;x++){
    for(let i=0;i<height;i++){
      const offset=(width*(i+23)+x)*4;
      const energy=max(field[offset],field[offset+1],field[offset+2])/255;
      const target=width*.5-23*sin(PI*x/width);
      const cost=.19*((i+23-target)/39)**2-energy;
      let parent=i,best=prev[i];
      for(let j=max(0,i-3);j<=min(height-1,i+3);j++){
        const q=prev[j]+.058*(j-i)**2;
        if(q<best){best=q;parent=j;}
      }
      cells[x*height+i]=parent;
      next[i]=best+cost;
    }
    [next,prev]=[prev,next];
  }
  const out=new Float32Array(width);
  let row=prev.indexOf(min(...prev));
  for(let x=width-1;x>=0;x--){
    out[x]=(.491-(row+23)/width)/.414;
    row=cells[x*height+row];
  }
  // Keep the one continuous metal edge supple. Even a perfect one-pixel
  // path can kink under magnification if sampled as raw column offsets.
  const smooth=out.map((_,i)=>{
    let sum=0,weight=0;
    for(let j=max(i-17,0);j<=min(i+17,width-1);j++){
      const w=exp(-.0141*(i-j)**2);sum+=w*out[j];weight+=w;
    }
    return sum/weight;
  });
  bevels.set(field,smooth);
  return smooth;
}

export function sweepBlade(put:Write,m:Medium,time:number,event:number,nx:number,ny:number,field?:Uint8ClampedArray){
  const ridgePath=field && m.edge?bevel(field):null;
  const hit=timing(m,event), at=sword(m);
  for(let panel=0;panel<3;panel++){
    const pin=panel===1 && ridgePath;
    const t=clamp(phase(time,hit)-(pin?0:m.stagger*.16*panel));
    const lead=leading(t);
    const recoil=ease(.327,.93,t);
    const tail=min(lead,.09*ease(.18,.417,t)+.82*recoil);
    const scale=(.32+.68*ease(.032,.303,t))*(1.-.24*recoil);
    const life=ease(-.019,.107,t)*(1.-ease(.41+.047*panel,.954,t));
    const profile=Array.from({length:nx+1},(_,i)=>{
      const u=i/nx, q=tail+u*(lead-tail);
      const k=at(q,t,pin?0:panel);
      const column=Math.floor((.016+.956*(u+(q-u)*.48*(1-ease(.68,.99,u))))*191);
      const crest=ridgePath?ridgePath[column]-.078*sin(6.17*q-3.1*t):0;
      const r=max(.0001,sin(PI*u));
      const env=(.43+.57*sqrt(sqrt(r)))*(.91+.21*u);
      const radius=k.extent*env*scale;
      const shake=sin(27.1*q+14*t+2.44*panel)+.57*sin(41.3*q-13*t);
      const blow=exp(-492*(t-.36)**2);
      const fold=.22*sin(PI*q)+.069*shake;
      return {k,q,radius,shake,fold,blow,crest};
    });
    for(let j=0;j<=ny;j++){
      const v=2*j/ny-1, ridge=1.-abs(v);
      for(const {k,q,radius,shake,fold,blow,crest} of profile){
        const side=pin?crest+v*(.116+.191*recoil):v;
        const width=side*radius*(1.+(pin?.009:.028)*shake+.071*blow);
        const pad=radius*(.189*(pin?1.-abs(side):ridge)+fold*side*side+.029*shake+(pin?.047:0));
        const p=k.start;
        const fall=m.edge?ease(.417,.845,t)*ease(-.61,.47,-side):0.;
        const px=p.x+k.fx*width+k.gx*pad,py=p.y+k.fy*width+k.gy*pad,pz=p.z+k.fz*width+k.gz*pad;
        put(px-.31*fall*k.x,max(.014,py*(1.-.95*fall)),pz-.31*fall*k.z,t,life,q,5+panel+.28*k.weight);
      }
    }
  }
}

/** Residual vapor stretches along the wake. Each ellipsoid inherits the
 * local tangent and an individual lag from where it separated. */
export function swordMist(put:Write,blade:Medium,m:Medium,time:number,n:number,seed:number,nx:number,ny:number){
  const at=sword(blade),rnd=random(seed);
  for(let i=0;i<n*2;i++){
    const q=.17+.69*((.39+.472*i+.37*rnd())%1);
    const e=rnd(),bias=rnd(),phase=rnd(),lobe=i%2;
    const delay=.21*q+.087*lobe+.263*m.stagger*phase;
    const age=clamp((time-delay)/min(1.-delay,.46+.44*e+.11*phase));
    const gain=ease(0,.19,age)*(1.-ease(.31+.26*bias,.956,age));
    const {start,x,z}=at(q,.41,0);
    const angle=Math.atan2(z,x)+m.bend*(age-.21)*(.27+.39*bias)+.094*(phase-.5);
    const ax=cos(angle),az=sin(angle);
    const along=m.reach*(age-.39)*(.56+e);
    const cross=.092*sin(8.*q-age*3.9+2.*phase)+.074*(lobe-.5);
    const px=start.x+along*ax-cross*az,pz=start.z+along*az+cross*ax;
    const scale=(.17+min(.59,m.width))*(.48+.55*e)*(.57+.83*age);
    const ratio=.083+.114*bias+.036*age;
    const py=.016+ratio*scale+min(.28,m.height)*age*.59+.126*start.y*(1.-age);
    for(let j=0;j<=ny;j++)for(let k=0;k<=nx;k++){
      const latitude=PI*(j/ny-.5),longitude=2*PI*k/nx;
      const a=cos(longitude)*cos(latitude)*scale,b=-sin(longitude)*cos(latitude)*scale*.274;
      put(px+ax*a-az*b,py+ratio*scale*sin(latitude),pz+az*a+ax*b,age,gain*(.68+.32*phase),angle,-2.-ratio);
    }
  }
}

export function swordSpray(put:Write,blade:Medium,m:Medium,time:number,event:number,n:number,seed:number){
  const at=sword(blade),hit=timing(blade,event);
  const duration=blade.end-blade.start;
  const rnd=random(seed);
  const chips=m.rig && m.rig!=="dust"?Math.floor(n*.38):0;
  const grains=Math.floor((12*n-12*chips)/2);
  for(let i=0;i<chips+grains;i++){
    const bias=rnd(),spin=rnd(),scale=rnd();
    const q=blade.rig==="cleave" && spin<.52?.91+.081*bias:.15+.75*bias**.77;
    const born=.109+.247*q+.019*rnd();
    const local=born<.36?hit*born/.36:hit+(1.-hit)*(born-.36)/.64;
    const issue=blade.start+duration*local;
    const lag=clamp((issue-m.start)/(m.end-m.start));
    const delay=min(.79,lag+.057*spin+.23*m.stagger*rnd());
    const live=clamp((time-delay)/min(1.-delay,.42+.36*scale+.12*spin));
    const t=phase(clamp((m.start+delay*(m.end-m.start)-blade.start)/duration),hit);
    const {start,x,z}=at(min(q,leading(t)),t,0);
    const skid=q>.67 && blade.rig!=="cleave" && spin<.71?PI:0;
    const heading=Math.atan2(z,x)+skid+(rnd()-.5)*m.spread*rad+.33*m.bend;
    const reach=max(.069,m.reach)*(.29+.86*rnd());
    const rise=(.047+m.height*(.19+.71*rnd()))*(1.-.64*ease(.9,1.59,start.y));
    const curve=m.bend*.72+.85*(rnd()-.5);
    if(i<chips){
      const material=m.rig==="flake"?"flake":m.rig==="feather"?"feather":"foil";
      castStrip(put,material,start,live,.21+.77*scale,spin,heading,reach,rise,curve,m.width,q,.5,true);
    }else{
      castLeaf(put,start,live,.82+.73*scale,scale,spin,heading,reach,rise,curve,m.width);
    }
  }
}
