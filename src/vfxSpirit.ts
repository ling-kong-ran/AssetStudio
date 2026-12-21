import { castDrop, dropCost, sprayBudget } from "./vfxDrops";
import { castFilaments, motesPerPair } from "./vfxFilament";
import { peelSkin, unravelSilk } from "./vfxMolt";
import type { Medium } from "./vfxMedium";
import { castLeaf, castStrip } from "./vfxDebris";

const {cos,sin,abs,max,min,exp,PI}=Math;
const tau=2*PI,rad=PI/180;
const clamp=(v:number)=>min(1,max(0,v));
const ease=(a:number,b:number,f:number)=>{const t=clamp((f-a)/(b-a));return t*t*(3-2*t);};
type Vertex=(x:number,y:number,z:number,age:number,gain:number,seed:number,kind:number)=>void;

/** Register an articulated volume to the actual event. Use the inverse for
 * release times so debris remains attached as the event marker is moved. */
export function actionPhase(m:Medium,hit:number,t:number,invert=false){
  if(!m.rhythm || hit<m.start || hit>=m.end)return t;
  const cue=clamp((hit-m.start+.5)/(m.end-m.start));
  const at=invert?.366:cue, wanted=invert?cue:.366;
  if(t<=at)return t*wanted/at;
  let x=(t-at)/(1.-at);
  if(m.staging && x<1){
    // Spend more time close to the struck pose. The derivative stays
    // positive throughout and returns to exactly 1 at the end. The
    // inverse keeps every attachment on the surface until it lets go.
    const k=.27+.51*m.staging.sustain;
    const curve=(u:number)=>u*(1.-k*(1.-u)**3);
    if(invert){
      let lo=0,hi=1;
      for(let j=0;j<23;j++){
        const mid=(lo+hi)*.5;
        if(curve(mid)<x)lo=mid;else hi=mid;
      }
      x=(lo+hi)*.5;
    }else x=curve(x);
  }
  return wanted+x*(1.-wanted);
}

/** Motion in the cross section perpendicular to the artist's head-tail
 * landmarks. Keeping its axial position invariant gives the volume shader
 * an analytic inverse, even while a tail flips behind the near fin. */
function spine(m:Medium,t:number,x:number,y:number){
  const path=m.flowPath!;
  const ax=path.u2-path.u0,ay=path.v0-path.v2;
  const len=Math.hypot(ax,ay);
  if(len<.16)return {x,y,z:0};
  const nx=-ay/len,ny=ax/len;
  const q=clamp(((.5+.57*x-path.u0)*ax+(.5+.57*y+path.v0-1)*ay)/(len*len));
  const coil=m.rig==="coil";
  const wave=(coil?8.2:5.6)*q-2*tau*t+1.12;
  const follow=ease(.01,.8,q);
  const flex=exp(-95*(t-.346-.23*q)**2);
  const bank=(coil?.26:.45)*sin(wave+.64)*(.27+.73*follow);
  const sway=(coil?.151:.093)*sin(wave)*(.24+.76*follow)+(.135*q-.067)*flex;
  const alto=(.071+.078*follow)*cos(wave)-.26*flex*(q-.64);
  const side=nx*x+ny*y;
  const move=sway+side*(cos(bank)-1.);
  return {x:x+nx*move,y:y+ny*move,z:alto+side*sin(bank)};
}

/** A single coordinate frame for the volume and all its attachment points.
 * Motion is expressed in emitter coordinates, including at an earlier frame
 * where a particle separated from the skin. */
export function spiritPose(m:Medium,t:number,periodic:boolean,turn:number,twist:number) {
  const wings=m.rig==="wings",beast=m.rig==="pounce";
  const action=!periodic?m.rhythm:null;
  const tension=action?.tension??0, weight=action?.weight??0;
  const pull=ease(.081,.199,t)*(1-ease(.21,.311,t));
  const rebound=exp(-610*(t-.462)**2);
  const bell=m.rig==="bell" && !!m.joints && !periodic;
  const growth=periodic?.94+.06*sin(tau*t):action?
    .33+.46*ease(.0,.212,t)-.09*pull*tension+.21*ease(.219,.352,t)-.033*weight*rebound:
    .21+.79*(1.-exp(-15*t));
  const departure=periodic?0:ease(.54,1.,t);
  const flight=periodic?.5+.27*cos(tau*t):.21*(1-exp(-11*t))+.79*t*t;
  const az=turn+.19*twist*sin(tau*t);
  const sx=sin(az),sz=cos(az);
  const strike=periodic?0:exp(-365*(t-.375)**2);
  const hood=bell?1.+.212*ease(.03,.188,t)-.374*ease(.209,.326,t)+.123*ease(.334,.43,t):1;
  const rx=hood*max(.12,m.width)*(wings?1.19:1.13)*growth*
    (1+.12*departure+(.055+.062*weight)*strike-.056*tension*pull);
  const ry=max(.18,m.height)*.607*growth*
    (1+(.077+.074*weight)*strike-.19*tension*pull-.07*weight*rebound);
  const rz=rx*(wings?.93:beast?.89:.77);
  const surge=beast&&!periodic?ease(.11,.47,t)-.24*ease(.49,.97,t):0;
  const flap=wings?sin(tau*((periodic?1.:1.37)*t-.09))*.113+.033*strike:0;
  const aquatic=m.rig==="breach"||m.rig==="coil";
  const arch=aquatic&&!periodic?ease(.113,.42,t)-.88*ease(.466,.84,t):0;
  const jet=m.rig==="bell"&&!periodic?ease(.327,.484,t)-.46*ease(.521,.83,t):0;
  const dx=m.reach*(beast?.85*surge+flight*.62:flight)-.18*ry+.09*arch*rx+
    m.reach*weight*(.18*strike-.094*rebound-.14*pull);
  const dome=bell?m.height*(.052*ease(.03,.184,t)-.086*ease(.211,.328,t)+.097*ease(.355,.49,t)):0;
  const plunge=m.rig==="breach" && m.joints && !periodic ?
    ry*(.13+.52*(m.wake?.fall??.58))*ease(.449,.858,t) : 0;
  const glide=wings && m.profile && !periodic ?
    ry*.117*ease(.342,.512,t)*(1-ease(.547,.763,t)):0;
  const cy=glide+dome-plunge+ry*(.62+flap+.16*jet+(m.rig==="breach"?.195:.084)*arch+(beast?.16*sin(surge*3.1):0))+
    m.height*(wings?.31:beast?.09:.22)*departure+
    ry*((action?.lift??0)*(.177*strike+.102*ease(.17,.32,t))-.092*weight*rebound);
  const tilt=wings?.747:m.rig==="bloom"?.803:m.rig==="bell"?.854:(m.flowPath?.relief??0)>0?.69:.56;
  const upright=Math.sqrt(1-tilt*tilt);
  return {rx,ry,rz,cy,az,sx,sz,dx,tilt,upright};
}

/** Skinning weights in the hero tile. The shader inverts this same
 * deformation. Keep the displacement below one third of the soft radius
 * to avoid a fold even when both controls overlap. */
function localMotion(m:Medium,t:number,u:number,v:number) {
  let x=0,y=0,z=0,release=0;
  if(m.joints && m.gesture){
    for(const i of [0,1] as const){
      const j=m.joints[i], pad=i?m.gesture.b:m.gesture.a;
      const rx=.10+.91*pad.rx, ry=.10+.91*pad.ry;
      const distance=((u-pad.u)/rx)**2+((v+pad.v-1)/ry)**2;
      const w=exp(-1.23*distance);
      const action=ease(j.peak-j.attack,j.peak,t)*(1.-ease(j.peak,j.peak+j.relax,t));
      const k=w*action;
      x+=.47*rx*j.dx*k;y+=.47*ry*j.dy*k;z+=j.depth*k;
      release+=j.release*w;
    }
  }
  return {x,y,z,release};
}

/** A delayed angular impulse travels along a material axis. It rotates
 * each cross section about that axis, displacing it only in the normal
 * plane. This preserves both the axial coordinate and local volume. */
export function followPose(m:NonNullable<Medium["follow"]>,t:number,x:number,y:number,z:number) {
  const a=m.axis*rad,dx=cos(a),dy=sin(a);
  const along=x*dx+y*dy, side=-x*dy+y*dx;
  const u=clamp(.5+.73*along);
  const time=t-m.delay*u;
  const load=ease(.078,.187,time)*(1-ease(.187,.307,time));
  const fire=ease(.285,.444,time)-1.39*ease(.444,.628,time)+.39*ease(.628,.81,time);
  const tip=.17+.83*ease(.015,.668,abs(along));
  const impulse=tip*(fire-.29*load);
  const curl=m.roll*impulse;
  const cross=side*cos(curl)-z*sin(curl)+.194*m.sweep*impulse;
  const depth=side*sin(curl)+z*cos(curl)+.217*curl;
  return {x:x-dy*(cross-side),y:y+dx*(cross-side),z:depth};
}

/** Match the clamp-to-edge, linear, unsigned R8 sampler at the same
 * half-texel centres in all three runtime shaders. */
export function thicknessAt(data:Uint8Array,u:number,v:number){
  const x=max(0,min(127,u*128-.5)),y=max(0,min(127,v*128-.5));
  const i=Math.floor(x),j=Math.floor(y),s=x-i,t=y-j;
  const x1=min(127,i+1),y1=min(127,j+1);
  const a=data[j*128+i]*(1-s)+data[j*128+x1]*s;
  const b=data[y1*128+i]*(1-s)+data[y1*128+x1]*s;
  return (a*(1-t)+b*t)/255;
}

function surfacePoint(m:Medium,turn:number,twist:number,time:number,u:number,v:number,thickness?:Uint8Array) {
  const {rx,ry,rz,cy,sx,sz,dx,tilt,upright}=spiritPose(m,time,false,turn,twist);
  const joint=localMotion(m,time,u,v);
  const cx=(u-.5)/.57+joint.x,h=(v-.5)/.57+joint.y;
  const a=abs(cx),side=Math.sign(cx);
  let x=cx,y=h,z=.024;
  if(m.rig==="wings" && m.wake){
    // Closed-form forward kinematics, paired with the inverse in volumeFrame.
    const root=.136+.043*ease(-.14,.39,h);
    const delay=.123*side-.43*h,beat=tau*time;
    const power=(m.gesture?.opening??.86)*(1.-.41*ease(.58,.87,time));
    const spread=1.-.84*(1.-ease(.036,.129,abs(time-.366)));
    const sweep=cos(beat*1.48+delay-1.76)*.89+.054;
    let inner=min(.91,max(-.88,power*spread*sweep));
    let tip=min(1.14,max(-.98,inner+power*(.14+.33*cos(beat*1.48+delay-2.42))));
    if(m.profile && m.profile.body+m.profile.tip>0){
      const drive=ease(.381,.555,time)*(1.-ease(.576,.771,time));
      const wrist=ease(.435,.606,time)*(1.-ease(.651,.822,time));
      const cadence=ease(.28,.354,time)*(1.-ease(.506,.658,time));
      inner+=(.035+delay*.19-.58*drive-inner)*cadence;
      tip+=(.106+.13*delay-.61*wrist+.074*sin(5.7*h+beat)-tip)*cadence;
    }
    const span=max(0,a-root);
    const b0=min(.217,span),b1=span-b0;
    x=side*(min(a,root)+b0*cos(inner)+b1*cos(tip));
    z=.15*exp(-35*a*a)*ease(-.55,.16,h)+.069*sin(5.71*h+beat+1.09*side)*ease(.15,.56,a)+
      b0*sin(inner)+b1*sin(tip);
  }else if(m.rig==="wings"){
    // Inverse of the two wing rotations in volumeFrame. Re-evaluate the
    // moving joint masks at the preceding estimate of the local wing span.
    let ix=a;
    const joint=.074;
    const span=a-joint;
    const beat=tau*time;
    const delay=.16*side-.68*h;
    const lazy=1.-.37*ease(.46,.89,time);
    const flap=cos(beat*1.67+delay-1.92)*1.014+.049;
    const under=.147*exp(-40.*a*a)*ease(-.55,.16,h)+.061*sin(5.71*h+beat+1.09*side)*ease(.13,.53,a);
    for(let step=0;step<3;step++){
      const curl=(m.gesture?.opening??.86)*lazy*flap*ease(.03,.19,ix);
      const outer=(m.gesture?.opening??.86)*lazy*(.145+.36*sin(beat*1.64+delay+.24))*ease(.26,.67,ix);
      const theta=curl+outer;
      const p=-.26*sin(outer);
      ix=span*cos(theta)-p*sin(theta)+joint;
      z=p*cos(theta)+span*sin(theta)+under;
    }
    x=side*ix;
  }else if(m.rig==="bloom"){
    const dist=Math.hypot(x,h),az=Math.atan2(h,x);
    const petal=sin(az*5+.6*time+.48);
    const b=ease(.12,.56,dist)*(.11+.07*petal+.93*(1-ease(0,.38+.047*petal,time))+.24*sin(az*3+time*5));
    const scale=((dist-.088)*cos(b)+.088)/max(.001,dist);
    x*=scale;y*=scale;z=.053*petal+(dist-.088)*sin(b);
  }else if(m.rig==="pounce"&&m.flowPath){
    const leap=ease(.09,.41,time)-.64*ease(.47,.81,time);
    const paw=ease(.10,.56,-h)*ease(.13,.42,a);
    const spine=exp(-6.5*(cx*cx+(h-.086)**2));
    z=spine*(.065+.119*leap)+paw*(.15*leap+.052*side)-.26*a*a;
    y-=paw*(.041+.059*leap+.029*side);
  }else if(m.rig==="pounce"){
    const surge=ease(.1,.37,time)-.67*ease(.45,.8,time);
    const paw=ease(.06,.49,-h)*ease(.1,.39,a);
    const spine=exp(-10.*(x*x+(h-.07)**2));
    z=spine*(.08+.29*surge)+paw*(.31*surge+.13*side)-.11*a;
    y-=paw*(.09+.18*surge+.075*side);
  }else if((m.rig==="breach"||m.rig==="coil")&&m.flowPath){
    ({x,y,z}=spine(m,time,cx,h));
  }else if(m.rig==="bell"){
    const pulse=.121*sin(tau*(time-.12))-.337*exp(-380*(time-.339)**2)+.151*exp(-216*(time-.46)**2);
    const hood=ease(-.113,.214,h);
    const tail=(1.-hood)*ease(-.17,.69,-h);
    const lag=time-.24*tail;
    x=x*(1.+hood*pulse)+.126*tail*sin(5.*h+tau*lag+1.28);
    z=(.273-.26*pulse)*hood*max(0.,1.-3.13*(x-.042)**2)+.176*tail*cos(7.*cx+5.*h-tau*lag);
    y+=-.089*pulse*h-.052*exp(-104*(lag-.396)**2);
  }else if(m.rig==="sigil"&&m.flowPath){
    const curl=-.17*ease(.1,.7,a);
    x=side*((a-.074)*cos(curl)+.074);
    z=(a-.074)*sin(curl)-.18*a*a+.12*h*h;
  }else z=-.24*a*a+.085*cos(5.*h+3.*time);
  // Match the projected dome and the two raised anatomical landmarks in
  // volumeFrame. Debris starts on the animated surface in side views too.
  if(m.flowPath?.relief){
    const {a,b}=m.gesture??{a:{u:.5,v:.5,rx:.1,ry:.1},b:{u:.5,v:.5,rx:.1,ry:.1}};
    const bulb=((u-a.u)/(.087+.81*a.rx))**2+((v+a.v-1)/(.087+.81*a.ry))**2;
    const root=((u-b.u)/(.115+.82*b.rx))**2+((v+b.v-1)/(.115+.82*b.ry))**2;
    const raised=.68*exp(-1.36*bulb)+.32*exp(-1.37*root);
    z+=m.flowPath.relief*(.57*exp(-4.9*((cx-joint.x)**2+(h-joint.y)**2))+.82*raised);
  }
  if(m.profile && m.gesture && m.profile.rake){
    const weights=([m.gesture.a,m.gesture.b]).map(pad=>{
      const nx=(u-pad.u)/(.1+.91*pad.rx),ny=(v+pad.v-1)/(.1+.91*pad.ry);
      return exp(-1.23*(nx*nx+ny*ny));
    });
    z+=.167*m.profile.rake*(weights[1]-weights[0]);
  }
  if(m.profile && m.gesture){
    // Match skinPads / skinDepth. Released material lifts off from the
    // nearest shell, independent of the viewing direction.
    const pads=[m.gesture.a,m.gesture.b].map((pad,i)=>{
      const nx=(u-pad.u)/(.045+1.31*pad.rx),ny=(v+pad.v-1)/(.045+1.31*pad.ry);
      return (i?m.profile!.tip:m.profile!.body)*Math.sqrt(max(0,1-nx*nx-ny*ny));
    });
    const blend=max(0,.13-abs(pads[0]-pads[1]));
    const bulk=.321*max(0,max(pads[0],pads[1])+blend*blend/.52-.0325);
    const field=thickness?thicknessAt(thickness,u,v):0;
    z+=thickness?bulk*(.21+.71*field)+field*(.134+.092*m.profile.body):bulk;
  }
  z+=joint.z;
  if(m.follow)({x,y,z}=followPose(m.follow,time,x,y,z));
  const along=dx-tilt*y*ry+upright*z*rz;
  return {x:m.x+sz*along+sx*x*rx,y:cy+upright*y*ry+tilt*z*rz,z:m.z+sx*along-sz*x*rx};
}

/** Traveling displacement at a surface impact. Units are the local
 * radius of the receiving patch and the event-aligned life of the emitter.
 * Wave speed falls off as the displaced rim loses momentum. */
export function rimResponse(age:number,dist:number,shear:number,vein:number) {
  if(age<=0 || age>=.44 || dist>1.16)return 0;
  const radius=.88*(1-exp(-5.7*age));
  const band=(dist-radius*(1+.17*shear))/(.081+.19*age);
  return exp(-band*band)*ease(0,.042,age)*(1-ease(.145,.44,age))*
    (.21+.79*clamp(vein))*(1-ease(.76,1.16,dist));
}

export function contactWave(form:Medium,hit:number,frame:number,formSeed:number,thickness:Uint8Array,wet:boolean){
  const t=actionPhase(form,hit,clamp((frame+.5-form.start)/(form.end-form.start)));
  const knock=.12+.12*(form.rhythm?.tension??.5);
  if(t<=knock || t>=1)return null;
  const back=.53+.108*(1-(form.wake?.fall??.5));
  let tip: {x:number;z:number}|undefined;
  if(wet && form.flowPath && t>back){
    const rnd=random(formSeed);
    rnd();
    tip=surfacePoint(form,form.heading*rad,form.bend*(.7+.54*rnd()),back,
      form.flowPath.u2,1-form.flowPath.v2,thickness);
  }
  const weight=.48+.51*(form.rhythm?.weight??.6);
  return (x:number,z:number,scale:number,shear:number,vein:number)=>{
    const dist=Math.hypot(x-form.x,z-form.z)/scale;
    const launch=rimResponse(t-knock,dist,shear,vein);
    const splash=tip?rimResponse(t-back,Math.hypot(x-tip.x,z-tip.z)/(scale*.79),-shear,vein):0;
    return weight*((wet?1:.45)*launch+.79*splash);
  };
}

function random(seed:number){
  return ()=>{ seed=(Math.imul(seed,1664525)+1013904223)>>>0; return seed/4294967296; };
}

// An arithmetic seed fed straight into the LCG correlates adjacent
// amplitudes and timings. Decorrelate emitters before drawing local traits.
function particleSeed(seed:number,index:number){
  let x=seed^Math.imul(0x9e3779b9,index+1);
  x=Math.imul(x^(x>>>16),0x7feb352d);
  x=Math.imul(x^(x>>>15),0x846ca68b);
  return x^(x>>>16);
}

/** Sample the luminous ridges in UV space. Their release front runs in
 * from the extremities. Offset flakes by the velocity of their specific tip. */
export function scatterSpirit(put:Vertex,m:Medium,form:Medium,time:number,n:number,seed:number,formSeed:number,
                              art:Uint8ClampedArray,hit:number,thickness?:Uint8Array){
  const rnd=random(formSeed);
  rnd();
  const twist=form.bend*(.7+.54*rnd()),turn=form.heading*rad;
  const life=form.end-form.start;
  const start=(m.start-form.start)/life;
  const span=(m.end-m.start)/life;
  const kind=m.rig;
  const spray=kind==="spray";
  const liquid=kind==="droplet" || spray;
  const fluidMotion=form.rhythm && (spray || kind==="feather" || kind==="petal" || kind==="silk");
  const wetImpact=Boolean(spray && form.joints && span>.31);
  const sprayLimit=spray?sprayBudget(n,wetImpact):null;
  const molt=form.molt;
  const maxPieces=Math.floor(n/3);
  const planned=molt?min(maxPieces,Math.round(2+maxPieces*(.14+.86*molt.density))):maxPieces;
  const pieces=spray?sprayLimit!.pieces:liquid?Math.floor(n/4):kind==="feather"||kind==="petal"||kind==="flake"||kind==="foil"||kind==="silk" ? planned : 0;
  const structured=Boolean(form.rhythm) && kind!=="silk";
  const streams=!liquid && form.wake?.brightness && start>=.29 && pieces ?
    min(structured ? 3 : 5,Math.floor(n/8),pieces) : 0;
  const remaining=liquid?spray?sprayLimit!.motes:Math.floor((12*n-pieces*dropCost)/2):n*4-streams*motesPerPair;
  // Each strip costs twelve quads and each filament pair thirty-six.
  // Under-emission is intentional, reserve the unused capacity for edits.
  const motes=molt?Math.round(remaining*(.35+.65*molt.dust)):remaining;
  for(let i=0;i<motes+pieces;i++){
    const strip=i>=motes;
    const next=random(molt?particleSeed(seed,i):seed+(fluidMotion?Math.imul(i*i+21*i,0x1e35a7bd):991*i));
    const size=next(),bias=next(),spin=next();
    // Distribute the largest fragments across the available extremities,
    // with a lagging counter-motion instead of a simultaneous radial fade.
    const major=structured && strip && (molt && !liquid?
      i-motes<2 || size>.57 : (i-motes)%3===0 || size>.81);
    const right=(i-motes)%2===0;
    const lane=molt && strip && !liquid ? .16+.27*((((i-motes)>>1)*.618033989+.23*spin)%1) : 0;
    const crown=major && (kind==="flake" || kind==="petal");
    let u=.5,v=.5,weight=-1;
    const path=form.flowPath;
    const attachedSpray=spray && strip && !!form.follow;
    for(let j=0;j<(major?57:attachedSpray?41:18);j++){
      const a=next(),b=next();
      const p=4*(Math.floor(b*192)*192+Math.floor(a*192));
      const value=max(art[p],art[p+1],art[p+2]);
      const edge=form.rig==="wings"?abs(a-.5):Math.hypot(a-.5,b-.5);
      const tipped=liquid&&form.rig==="bell"?(.081+2.1*ease(.41,.89,b)):1;
      const spatial=major?(.14+.86*Number((a>.5)===right))*(crown?1.31-.98*b:1):1;
      const near=lane?.11+.89*exp(-56*(a-.5-(right?lane:-lane))**2):1;
      // Follow the selected flow line out to the shedding edge. For
      // water, reserve distinct droplets for the two registered landmarks
      // and the tip of the path. Remaining beads find the trailing edge.
      let anchorWeight=1;
      if(attachedSpray && form.gesture){
        const spot=(i-motes)%3;
        const pad=spot===0?form.gesture.a:form.gesture.b;
        const tx=spot===2 && path?path.u2:pad.u;
        const ty=spot===2 && path?path.v2:pad.v;
        const width=.04+(spot===2?.083:pad.rx),height=.04+(spot===2?.083:pad.ry);
        anchorWeight=.019+.981*exp(-.78*(((a-tx)/width)**2+((b-ty)/height)**2));
      }
      const metric=anchorWeight*near*tipped*spatial*Math.sqrt(value)*(.27+.73*next())*(.19+edge*1.4)*(strip?edge*edge:1.);
      if(metric>weight){u=a;v=1-b;weight=metric;}
    }
    const edge=clamp(form.rig==="wings"?abs(u-.5)*2.32:Math.hypot(u-.5,v-.5)*2.);
    const shedding=start+span*.74>.53;
    const light=.317+edge*.116+.11*(bias-.45);
    const hold=form.glaze?.hold??0, bx=(u-.5)/.57, by=(v-.5)/.57;
    // Keep UV-origin release timing in step with the surface fracture.
    const per=form.rig==="wings"?abs(bx):form.rig==="pounce"?.5+.43*by:Math.hypot(bx,by);
    const az=Math.atan2(by,bx+.000001);
    const band=sin(az*9+3.1*per)+.48*sin(az*15-5.7*per);
    const front=form.rig==="bell"?clamp(max(per*.78,-by*1.95)):clamp(per*1.23);
    const peel=.752+.134*(form.gesture?.linger??.65)-(.137+.214*(form.gesture?.erosion??.65))*(hold?front:edge)
      +hold*(.061*band+.041*bx+.032)+(.138-.071*hold)*(bias-.5);
    const brittle=kind==="flake" && major;
    const bead=form.rig==="bell" && liquid && strip;
    const releaseShift=form.joints?localMotion(form,0,u,v).release:0;
    const shedTime=bead?(form.joints?.396+.253*bias:.452+.281*bias):brittle?.384+.146*bias:major?peel+.074*(right?-.31:1):peel;
    const moltTime=molt && strip && !liquid?
      .4*shedTime+.6*(.452+.195*molt.delay+.14*spin+(right?-.038:.019)):shedTime;
    // The same retarded wave front breaks the projected skin in the
    // shader. Opposite tips no longer shed on the exact same frame.
    const sweep=form.follow;
    const pulse=sweep?clamp(.5+.73*(bx*cos(rad*sweep.axis)+by*sin(rad*sweep.axis))):0;
    const lag=sweep?.72*sweep.delay*(pulse-.44):0;
    const target=actionPhase(form,hit,clamp(shedding?moltTime+releaseShift+lag:light),true);
    const release=clamp((target-start)/span);
    const delay=min(molt && strip && !liquid?.51+.11*bias:.67,max(.061,release))*(1.-(.28-.21*hold)*(1.-next()));
    const on=actionPhase(form,hit,clamp(start+delay*span));
    const origin=surfacePoint(form,turn,twist,on,u,v,thickness);
    const before=surfacePoint(form,turn,twist,clamp(on-.029),u,v,thickness);
    const age=clamp((time-delay)/min(1.-delay,(.23+.27*spin+.18*Number(shedding))/span));
    const wind=m.heading*rad;
    if(strip && (liquid||kind==="feather"||kind==="petal"||kind==="flake"||kind==="foil"||kind==="silk")){
      const drift=molt && !liquid ? molt.drift : 0;
      const aim=wind+(bias-.5)*m.spread*rad+drift*.54*sin(5.9*spin+size);
      const reach=(.071+m.reach*(.61+.63*next()))*(bead?.39:1.);
      const momentum=bead?.52:liquid?1.53:2.71;
      const dx=(origin.x-before.x)*momentum+reach*cos(aim);
      const dz=(origin.z-before.z)*momentum+reach*sin(aim);
      const rise=bead&&form.joints?.02+.045*spin:max(.043,min(.49,(origin.y-before.y)*1.38+m.height*(.36+.72*next())));
      const hang=molt && !liquid?.34*drift-.051+.22*spin:wetImpact?-.093+.136*spin:spray?-.075+.18*spin:major?.12+(.11+.42*spin)*span:0;
      const fall=clamp((time-delay)/min(1.-delay,(.46+.19*spin+hang)/span));
      if(liquid){
        // Surface tension holds a growing droplet on the animated
        // material before it takes on the launch velocity. While attached
        // it follows the current joint, including the local depth offset.
        const swelling=attachedSpray?ease(delay-.109-.087*bias,delay,time):0;
        const wetOrigin=swelling>0 && time<delay?
          surfacePoint(form,turn,twist,actionPhase(form,hit,clamp(start+time*span)),u,v,thickness):origin;
        castDrop(put,wetOrigin,fall,major?.84+.16*size:size,spin,Math.atan2(dz,dx),min(.96,Math.hypot(dx,dz)),rise,
          .47*m.bend+.34*(bias-.5),m.width,form.wake,u,v,spray,Boolean(bead && form.joints),wetImpact,!!form.staging,swelling);
        continue;
      }
      if(form.wake && i-motes<streams){
        // Preserve the original strip velocity. Its trail remains in the
        // same submesh and spends the vertex budget of the reserved dust.
        const curl=.84*m.bend+.78*(bias-.5);
        castFilaments(put,structured?{...form.wake,
          brightness:form.wake.brightness*(kind==="feather"?.32:.55),drag:form.wake.drag*.57}:
          form.profile && kind==="silk"?{...form.wake,
            brightness:form.wake.brightness*.41,drag:form.wake.drag*.48}:form.wake,
          origin,fall,spin,Math.atan2(dz,dx),
          min(.86,Math.hypot(dx,dz)),rise,curl,m.width,u,v);
      }
      // Keep some smaller incandescent slivers, peeling larger pieces
      // directly from the moving material at the same registered UVs.
      if(kind==="silk" || (form.flowPath && !(molt && kind==="feather") && (structured?!major && size<.54:size>.4))){
        const project=(t:number,a:number,b:number)=>surfacePoint(form,turn,twist,t,a,b,thickness);
        if(kind==="silk" && form.profile){
          const weight=(.46+.84*size)*(.51+(molt?.scale??.48));
          unravelSilk(put,project,on,u,v,fall,weight,spin,Math.atan2(dz,dx),
            min(.79,Math.hypot(dx,dz)),rise,.87*m.bend+1.07*(bias-.5),m.width);
          continue;
        }
        peelSkin(put,project,on,u,v,fall,kind,size,spin,Math.atan2(dz,dx),min(1.04,Math.hypot(dx,dz)),
          rise,.87*m.bend+1.07*(bias-.5),m.width);
        continue;
      }
      const scale=major?(kind==="foil"?.84:1.08)+.68*size:structured?.32+.54*size:size*(1+hold*(.09+.89*size));
      const weight=molt ? (.49+1.03*molt.scale)*scale : scale;
      castStrip(put,kind,origin,fall,weight,spin,Math.atan2(dz,dx),min(1.2,Math.hypot(dx,dz)),rise,
        .57*m.bend+1.12*(bias-.5)+drift*(spin-.5),m.width,u,v,structured,
        form.joints && kind==="feather" ? (a,b)=>surfacePoint(form,turn,twist,on,a,b,thickness):undefined);
      continue;
    }
    const spinOut=Math.atan2(origin.z-form.z,origin.x-form.x)+2.06*(bias-.5);
    const scatter=.07+(.37+.45*next())*m.reach;
    const lean=min(1.,m.spread/290+.32);
    const dx=(origin.x-before.x)*1.97+scatter*(.52*cos(wind)+lean*cos(spinOut));
    const dz=(origin.z-before.z)*1.97+scatter*(.52*sin(wind)+lean*sin(spinOut));
    const rise=max(.026,min(.44,.076+.41*(origin.y-before.y)+m.height*(.14+.62*next())));
    const gravity=form.wake?.fall??0;
    const landing=gravity>.14 && shedding && spin<(fluidMotion?.019+.091*gravity:.12+.48*gravity);
    const progress=clamp((time-delay)/(1.-delay));
    // Keep contact inside the lifetime of the parent cloud, so the
    // settling light cannot suddenly reappear after the last particle.
    const contact=fluidMotion?.41+.24*bias+.074*(1-gravity):form.rhythm?.43+.12*size+.12*(1-gravity):.43+.27*size+.15*(1-gravity);
    const flight=landing ? clamp(progress/contact) : age;
    const rest=landing ? clamp((progress-contact)/(1.-contact)) : undefined;
    const force=form.rhythm && landing ? (.97-.79*ease(.66,.98,time))*(.84-.46*ease(.0,.66,rest??0)):1;
    const glow=molt?force*(.27+.89*molt.dust):force;
    castLeaf(put,origin,flight,glow*(.46+size*.74),size,spin,Math.atan2(dz,dx),min(1.04,Math.hypot(dx,dz)),rise,
      .65*m.bend+1.68*(bias-.5),min(.044,m.width+.004),rest);
  }
}
