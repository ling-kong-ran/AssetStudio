import { expect, test } from "@playwright/test";
import { unravelSilk } from "../src/vfxMolt";
import { actionPhase, followPose, thicknessAt, rimResponse } from "../src/vfxSpirit";
import { isMedium, type Medium } from "../src/vfxMedium";
import { fractureSite, openFault } from "../src/vfxFracture";

const tear:Medium = {
  mode:"fault", rig:"split", heading:0, spread:0, reach:1, height:.34, width:.32, bend:0,
  stagger:0, x:0, z:0, start:12, end:60, front:{travel:.5, uplift:.76, heat:.2}
};

test("tear is cold ahead of impact and ages from source to destination, reversing with heading",()=>{
  const measure=(heading:number, phase:number)=>{
    const xs:number[]=[], hot:number[]=[], heights:number[]=[];
    openFault((x,y,_z,age,gain,u)=>{
      if (gain<=.01 || u>1) return;
      xs.push(x); heights.push(y);
      if(age<.4) hot.push(x);
    },{...tear,heading},71,phase,false);
    return {xs,hot,heights};
  };
  expect(measure(0,0).xs).toHaveLength(0);
  expect(Math.max(...measure(0,.11).xs)).toBeLessThan(.05);
  expect(Math.min(...measure(180,.11).xs)).toBeGreaterThan(-.05);
  const late=measure(0,.49);
  expect(Math.min(...late.xs)).toBeLessThan(-.9);
  expect(late.hot.length).toBeGreaterThan(10);
  expect(Math.min(...late.hot)).toBeGreaterThan(.14);
  expect(Math.max(...late.heights)).toBeGreaterThan(.2);
  expect(measure(0,1).xs).toHaveLength(0);
});

test("contact occupies the striking patch immediately and tapering ledges stay grounded",()=>{
  for(const seed of [1,71,439,858748]){
    let contact=0, premature=0, tip=0, peak=0;
    openFault((_x,_y,_z,_age,gain,u)=>{
      if(u<.12 && gain>.55)contact++;
      if(u>.24 && u<1)premature=Math.max(premature,gain);
    },tear,seed,.5/(tear.end-tear.start),false);
    expect(contact).toBeGreaterThan(12);
    expect(premature).toBe(0);
    openFault((_x,y,_z,_age,gain,u)=>{
      if(u>1||gain<=.01)return;
      peak=Math.max(peak,y);
      if(u>.91)tip=Math.max(tip,y);
    },{...tear,width:.11,height:1.6},seed,.61,false);
    expect(peak).toBeGreaterThan(.03);
    expect(peak).toBeLessThan(.2);
    expect(tip).toBeLessThan(.1);
  }
});

test("particles use fracture arrival including the delay at branch junctions",()=>{
  const sites=Array.from({length:96},(_,i)=>fractureSite(tear,71,i));
  const early=sites.filter(s=>s.arrival<.1), end=sites.filter(s=>s.x>.8);
  expect(early.length).toBeGreaterThan(0);
  expect(end.length).toBeGreaterThan(0);
  expect(early.every(s=>s.x<-.55)).toBe(true);
  expect(end.every(s=>s.arrival>.35)).toBe(true);
  expect(isMedium(tear)).toBeTruthy();
  expect(isMedium({...tear,rig:"ring"})).toBeFalsy();
  expect(isMedium({...tear,front:{...tear.front,travel:.99}})).toBeFalsy();
  expect(isMedium({...tear,front:{...tear.front,heat:NaN}})).toBeFalsy();
  const {front:_,...old}=tear;
  expect(isMedium(old)).toBeTruthy();
  expect(fractureSite(old,71,1).arrival).toBe(0);
});
import { impactTime, sprayBudget, crownCost, sprayCost } from "../src/vfxDrops";

test("surface attachments sample the same R8 texel centres and clamp as the volume",()=>{
  const mask=new Uint8Array(128*128);
  mask[0]=255;
  mask[1]=128;
  mask[mask.length-1]=64;
  expect(thicknessAt(mask,-1,-2)).toBe(1);
  expect(thicknessAt(mask,.5/128,.5/128)).toBe(1);
  expect(thicknessAt(mask,1/128,.5/128)).toBeCloseTo(383/510,9);
  expect(thicknessAt(mask,1/128,1/128)).toBeCloseTo(383/1020,9);
  expect(thicknessAt(mask,1.2,1.3)).toBeCloseTo(64/255,9);
});

test("ground displacement advances then releases without a leading or lingering ring", ()=>{
  expect(rimResponse(-.03,.04,0,1)).toBe(0);
  expect(rimResponse(.07,.29,0,1)).toBeGreaterThan(.95);
  expect(rimResponse(.07,.61,0,1)).toBeLessThan(.01);
  expect(rimResponse(.21,.61,0,1)).toBeGreaterThan(.65);
  expect(rimResponse(.21,.29,0,1)).toBeLessThan(.01);
  expect(rimResponse(.21,.61,0,0)).toBeLessThan(.22);
  expect(rimResponse(.46,.81,0,1)).toBe(0);
});

test("elastic motion carries cross sections without collapsing them and releases the tips in sequence", ()=>{
  const motion={axis:0, delay:.16, sweep:.78, roll:-.61};
  const measure=(x:number,t:number)=>followPose(motion,t,x,.0,.0);
  expect(measure(-.69,.444).y).toBeGreaterThan(.12);
  expect(Math.abs(measure(.69,.444).y)).toBeLessThan(.01);
  expect(measure(.69,.604).y).toBeGreaterThan(.12);
  expect(measure(-.69,.604).y).toBeLessThan(0);
  for(const axis of [-180,-93,-18,0,67,160,180]){
    const c=Math.cos(axis*Math.PI/180),s=Math.sin(axis*Math.PI/180);
    const pose=(t:number,side:number,z:number)=>followPose({...motion,axis},t,.57*c-side*s,.57*s+side*c,z);
    for(let i=0;i<=60;i++){
      const a=pose(i/60,.04,-.2),b=pose(i/60,.34,.2);
      expect(a.x*c+a.y*s).toBeCloseTo(.57,9);
      expect(Math.hypot(a.x-b.x,a.y-b.y,a.z-b.z)).toBeCloseTo(.5,9);
    }
    const end=pose(1,.14,.21);
    expect(end.z).toBeCloseTo(.21,9);
  }
});

test("a released silk strand keeps one continuous strip within its vertex budget", () => {
  for(const life of [0,.071,.37,.65,.88,1]){
    const vertices:number[][]=[];
    unravelSilk((...v)=>vertices.push(v),(_t,u,v)=>({x:u,y:.65+.13*u,z:v}),
      .5,.36,.98,life,.64,.31,1.535,.53,.17,-.68,.012);
    expect(vertices).toHaveLength(48);
    expect(vertices.flat().every(Number.isFinite)).toBeTruthy();
    for(const v of vertices){
      expect(Math.floor(-v[6])).toEqual(22);
      expect(v[4]).toBeGreaterThanOrEqual(0);
      if(life===0 || life===1)expect(v[4]).toBe(0);
    }
    for(let i=4;i<48;i+=4){
      expect(vertices.slice(i,i+2)).toEqual(vertices.slice(i-2,i));
    }
    if(life>.12 && life<.5)expect(Math.max(...vertices.map(v=>v[4]))).toBeGreaterThan(.16);
  }
});

test("the texture release controls belong to the moving source and are bounded", () => {
  const source = {
    mode:"apparition", rig:"spirit", start:0,end:52, heading:12,spread:15,reach:.21,height:1.3,
    width:.74,bend:.7,x:0,z:0,stagger:0,
  };
  const molt = {density:.48, scale:.71, drift:.65, delay:.27, dust:.39};
  expect(isMedium(source)).toBe(true);
  const {rig: _rig, ...incomplete} = source;
  expect(isMedium(incomplete)).toBe(false);
  expect(isMedium({...source,molt})).toBe(true);
  expect(isMedium({...source,molt,mode:"spark"})).toBe(false);
  for(const bad of [{},null,{...molt,dust:-.1},{...molt,drift:NaN},{...molt,foo:1}]){
    expect(isMedium({...source,molt:bad})).toBe(false);
  }
});

test("holding the impact leaves the event, end and debris registration intact", () => {
  const form = {
    mode:"apparition" as const, rig:"spirit" as const, start:3,end:57, heading:0,spread:0,reach:.21,height:1.3,
    width:.74,bend:.7,x:0,z:0,stagger:0,rhythm:{tension:.6,weight:.7,lift:.2},
  };
  const timed = {...form,staging:{sustain:.87,rim:.43,imprint:.75,swirl:.34}};
  expect(isMedium(timed)).toBe(true);
  const follow={axis:130,delay:.21,sweep:-.8,roll:.55};
  expect(isMedium({...timed,follow})).toBe(true);
  expect(isMedium({...timed,follow:{...follow,delay:0}})).toBe(false);
  expect(isMedium({...timed,follow:{...follow,roll:NaN}})).toBe(false);
  const profile = {body:.52,tip:.13,rake:-.94,updraft:.35};
  expect(isMedium({...timed,profile})).toBe(true);
  expect(isMedium({...timed,profile:{...profile,rake:-2}})).toBe(false);
  expect(isMedium({...timed,profile:{...profile,updraft:undefined}})).toBe(false);
  expect(isMedium({...timed,staging:{...timed.staging,sustain:0}})).toBe(false);
  for(const hit of [3,23,56]){
    const cue=(hit-2.5)/54;
    expect(actionPhase(timed,hit,cue)).toBeCloseTo(.366,7);
    expect(actionPhase(timed,hit,1)).toBeCloseTo(1,7);
    let last=-1;
    for(let n=0;n<=100;n++){
      const x=n/100,y=actionPhase(timed,hit,x);
      expect(y).toBeGreaterThan(last);
      expect(actionPhase(timed,hit,y,true)).toBeCloseTo(x,5);
      last=y;
    }
  }
  expect(actionPhase(timed,23,.49)).toBeLessThan(actionPhase(form,23,.49));
});

test("secondary water contacts stay inside the original quad budget", () => {
  for (const wet of [true, false]) for(let count=0;count<=192;count++){
    const {pieces,motes}=sprayBudget(count,wet);
    const used=pieces*(sprayCost+(wet?crownCost:0))+2*motes;
    expect(motes).toBeGreaterThanOrEqual(0);
    expect(used).toBeLessThanOrEqual(count*22);
    expect(used).toBeGreaterThanOrEqual(count*22-1);
  }
});

test("higher droplets touch down later with time left for the splash", () => {
  for(const seed of [0,.47,1]){
    const atGround=impactTime(0,seed);
    expect(impactTime(-.1,seed)).toBe(atGround);
    expect(atGround).toBeGreaterThan(.5);
    expect(impactTime(.75,seed)).toBeGreaterThan(atGround);
    expect(impactTime(3.4,seed)).toBeLessThan(.8);
  }
});
