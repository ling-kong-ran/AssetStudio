import type { Medium } from "./vfxMedium";
type Origin = {x:number;y:number;z:number};
type Put = (x:number,y:number,z:number,age:number,gain:number,seed:number,kind:number)=>void;

const {sin,cos,min,max,PI,exp}=Math;
const clamp=(v:number)=>min(1,max(0,v));
function ramp(a:number,b:number,t:number){
  const v=clamp((t-a)/(b-a));return v*v*(3-2*v);
}

const sections=12;
export const dropCost=4*5+sections;
export const sprayCost=8*10+5*7+sections;
export const crownCost=11; // One water surface and five raised, articulated jets.

/** Reserve the same topology for every time sample and every backend.
 * One crown is eleven quads. Every fine mote uses two. */
export function sprayBudget(count:number,wet:boolean){
  const pieces=Math.floor(count/7);
  const cost=sprayCost+(wet?crownCost:0);
  const motes=Math.floor((22*count-pieces*cost)/2);
  return {pieces,motes};
}

export function impactTime(originHeight:number,seed:number){
  return min(.777,.531+.113*Math.sqrt(max(0,originHeight))+.11*seed);
}

/** The ripple belongs to the same ballistic sample as its parent. Draw a
 * broken specular front on the ground and a low 3D crown just after contact.
 * Even before impact, emit the fixed sample count for the VAT and morphs. */
function contact(put:Put,p:Origin,t:number,yaw:number,seed:number,bias:number,size:number,reactive:boolean){
  // Small drops lose their surface energy sooner. Carry tangential
  // velocity beyond contact, then let the wave front slow with age.
  const age=clamp(reactive?t*(1.38+.16*seed-.48*bias*bias):t);
  const strength=ramp(.0,.068,age)*(1.-ramp(.28,1,age));
  const reach=reactive ? (.042+size*2.2+.093*bias*bias)*(.13+1.29*(1-exp(-3.51*age))) :
    (.046+size*2.1+.047*bias)*(.41+1.29*Math.sqrt(age));
  const co=cos(yaw),si=sin(yaw);
  for(const b of [-1,1])for(const a of [-1,1]){
    const travel=reactive?(.012+.045*seed)*(1-exp(-3.8*age)):0;
    put(p.x+co*travel+(co*a-si*b*.89)*reach,.011+.006*seed,p.z+si*travel+(si*a+co*b*.89)*reach,
        age,strength,seed,-19.2);
  }
  for(let j=0;j<5;j++){
    const delay=.079*(.5+.5*sin(8.52*j+seed*43));
    const cycle=clamp((age-delay)*1.87);
    const visibility=strength*ramp(.0,.121,cycle)*(1.-ramp(.46,.999,cycle));
    const phi=yaw+1.23*j+.51*sin(seed*43+j*5.12);
    const cx=cos(phi),cz=sin(phi);
    const amp=.74+.42*cos(j*4.52+seed*18.31);
    const r=.027*amp+.048*bias;
    const base=.009+.006*seed;
    const row=(u:number)=>{
      const arc=cycle*(1.-cycle);
      const offset=r*(.38+.65*cycle+.77*cycle*u);
      const rise=(.13+.24*size+amp*.11)*arc*u+.007;
      const w=(.004+.15*size)*(.43+amp)*(1.-.82*u);
      for(const s of [-1,1]){
        put(p.x+cx*offset-cz*w*s+co*cycle*.031,base+rise,p.z+cz*offset+cx*w*s+si*cycle*.031,
            cycle,visibility,u,-20.-.96*seed);
      }
    };
    row(0);row(.54);row(.54);row(1);
  }
}

/** A slowing, gravity-deflected drop with a thread that narrows behind
 * its rounded head. The single event surface includes both pieces. */
export function castDrop(
  put:Put,p:Origin,t:number,bias:number,seed:number,theta:number,reach:number,rise:number,
  bend:number,width:number,wake:Medium["wake"],u:number,v:number,spray=false,bead=false,landing=false,reactive=false,swelling=0
){
  const curve=bend*(.54+.61*(wake?.curl??.54));
  const weight=bead?1.19:.57+.46*(wake?.fall??.54);
  const lag=.18+.16*(wake?.drag??.6);
  const arrival=impactTime(p.y,seed);
  const erode=landing?.29*ramp(.17,arrival,t)+.71*ramp(arrival-.02,arrival+.014,t):bead?ramp(.61,.92,t):spray?ramp(.36+.17*seed,.86+.11*seed,t):ramp(.46,.99,t);
  const r=(bead?.74:1)*(spray?min(.046,(.009+.94*width)*(.43+1.09*bias*bias)):min(.057,(.010+1.06*width)*(.52+1.14*bias*bias)))*
    (.38+.62*ramp(.045,.24,t)+.39*swelling*(1-ramp(0,.19,t)))*(1.-.75*erode);
  const track=(a:number)=>{
    const yaw=theta+curve*a;
    const radius=reach*(1.-exp(-2.64*a));
    const elapsed=landing?a/arrival:a;
    const lift=rise*elapsed*(1.-elapsed)*3.44;
    return {
      yaw,
      x:p.x+cos(yaw)*radius,
      z:p.z+sin(yaw)*radius,
      y:landing?p.y*(1.-elapsed*elapsed)+lift:p.y*(1.-weight*a*a)+lift+.023*a*sin(seed*9+6*a)
    };
  };
  const head=track(t);
  const gain=max(.81*swelling,ramp(.0,.053,t))*(1-(spray?erode:ramp(.57,.97,t)))*ramp(.005,.067,head.y);
  if(!spray){
    // Keep earlier material graphs reproducible in native packages.
    const latitude=4,longitude=5;
    const distortion=.31*sin(14*t+8*seed);
    const point=(i:number,j:number)=>{
      const angle=i/longitude,lat=j/latitude;
      const cx=r*cos((lat-.5)*PI);
      const y=r*sin((lat-.5)*PI)*(1.+distortion);
      const x=cx*cos(angle*2*PI), z=cx*sin(angle*2*PI);
      put(head.x+x,head.y+y,head.z+z,t,gain,angle,-12-.98*lat);
    };
    for(let j=0;j<latitude;j++)for(let i=0;i<longitude;i++){
      point(i,j);point(i+1,j);point(i,j+1);point(i+1,j+1);
    }
  }else{
    const split=ramp(.174+.11*seed,.483+.12*seed,t);
    const prev=track(t-.01), next=track(t+.01);
    const vx=next.x-prev.x,vy=next.y-prev.y,vz=next.z-prev.z;
    const speed=max(1.e-5,Math.hypot(vx,vy,vz));
    const tx=vx/speed,ty=vy/speed,tz=vz/speed;
    const wobble=.15*sin(29.*t+12*seed)*(1.-erode);
    const stretch=max(.8,1.+wobble+min(1.64,speed*24.)*(1.-split));
    // Align the long axis with the actual flight tangent. A second bead
    // pinches off the tail, inherits momentum and then falls behind it.
    const bulb=(nx:number,ny:number,center:Origin,b:number,k:number,intensity:number)=>{
      const point=(i:number,j:number)=>{
        const angle=i/nx,lat=j/ny;
        const ring=cos((lat-.5)*PI),ax=ring*cos(angle*2*PI),ay=sin((lat-.5)*PI),az=ring*sin(angle*2*PI);
        const along=ax*tx+ay*ty+az*tz;
        const across=1./Math.sqrt(k);
        const tug=(k-across)*along;
        const scale=b*(1.+.13*along*(k-1.));
        put(center.x+scale*(across*ax+tx*tug),center.y+scale*(across*ay+ty*tug),
            center.z+scale*(across*az+tz*tug),t,intensity,angle,(bead?-18:-17)-.98*lat);
      };
      for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
        point(i,j);point(i+1,j);point(i,j+1);point(i+1,j+1);
      }
    };
    bulb(10,8,head,r*(1.-.096*split),stretch,gain);
    const slip=track(t-split*(.073+.091*seed));
    const offset=.061*split*(.83-1.41*bias);
    const tiny={x:slip.x-sin(slip.yaw)*offset,y:slip.y-.059*split*t,z:slip.z+cos(slip.yaw)*offset};
    bulb(7,5,tiny,r*split*(.32+.29*seed),1.-wobble,gain*split*.78);
  }
  const back=max(0,t-lag*(1-ramp(.25,.88,t)));
  const row=(s:number)=>{
    const ft=back+s*(t-back);
    const {x,y,z,yaw}=track(ft);
    const dx=reach*2.64*exp(-2.64*ft);
    const roll=seed*7+ft*4.35;
    const twist=yaw+Math.atan2(curve*reach*(1-exp(-2.64*ft)),max(.002,dx));
    const breakUp=ramp(.17,.63,t);
    const bead=.5+.5*sin(47*ft+seed*11);
    const pinch=.21+.79*s**3-.18*breakUp+.34*bead**5;
    const size=r*(spray?.36+.52*ramp(.0,.49,1-t):.65+.77*ramp(.0,.49,1-t))*pinch;
    const lit=gain*ramp(.0,.13,s)*(1.-ramp(.27,.77,t))*ramp(.001,.043,y);
    for(const side of [-1,1]){
      const w=side*size;
      put(x-w*sin(twist)*cos(roll),y+w*sin(roll),z+w*cos(twist)*cos(roll),
          ft,lit*(.37+.48*bead+.42*s),u,-11-min(.99,v));
    }
  };
  for(let i=0;i<sections;i++){row(i/sections);row((i+1)/sections);}
  if(landing){
    const strike=track(arrival);
    contact(put,strike,(t-arrival)/(1.-arrival),strike.yaw,seed,bias,width,reactive);
  }
}
