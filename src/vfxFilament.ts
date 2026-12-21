import type { Medium } from "./vfxMedium";

type Point = { x:number; y:number; z:number };
type Put = (x:number,y:number,z:number,age:number,gain:number,seed:number,kind:number)=>void;
const { exp, sin, cos, max, min, PI } = Math;
const clamp=(v:number)=>min(1,max(0,v));
const ease=(a:number,b:number,v:number)=>{
  const q=clamp((v-a)/(b-a));return q*q*(3-2*q);
};

// A pair uses the same number of quads as eighteen tumbling flecks.
// Streaks track the history of a moving seed, not a camera-facing line.
export const motesPerPair=18;
export function castFilaments(
  put:Put, wake:NonNullable<Medium["wake"]>, p:Point, t:number, phase:number,
  direction:number, reach:number, rise:number, bend:number, width:number, u:number, v:number
){
  const curl=(bend<0?-1:1)*(.43+1.1*Math.abs(bend)+2.21*wake.curl);
  const range=(.17+.97*reach)*(.71+.31*phase);
  const tail=.23+.38*wake.drag;
  const gravity=(.19+.91*wake.fall)*max(.09,p.y);
  const angle=phase*2*PI, length=1-exp(-2.66*t);
  const sourceWidth=min(.057,(.011+1.35*width)*(.67+.43*phase));
  for(let line=0;line<2;line++){
    const turn=direction+.073*(line-.5);
    const front=clamp(t*(line?.96:1.13));
    const back=max(.0,front-tail*(1.-ease(.58,1.,front)*.72));
    const radius=sourceWidth*(line?.39:.94);
    const row=(s:number)=>{
      const f=back+(front-back)*s;
      const r=range*(1-exp(-2.66*f));
      const pitch=angle+f*(6.51+2.6*phase)+line*PI;
      const weight=(.074+.079*wake.curl)*r;
      const yaw=turn+curl*f*.78+.18*length*sin(pitch+.38);
      const cx=cos(yaw),cz=sin(yaw);
      const wobble=weight*cos(pitch);
      const x=p.x+cx*r-cz*wobble;
      const z=p.z+cz*r+cx*wobble;
      const lift=rise*(3.45+.37*line)*f*(1-f)+weight*sin(pitch);
      const y=p.y+lift-gravity*f*f;
      const bank=pitch*.73+.29*sin(10*f);
      const widen=radius*(.15+.85*sin(PI*s)**.6)*(.72+.28*sin(17*f+1.72*phase))*(1-.49*t);
      const wave=.73+.27*cos(11.36*f+.85*phase);
      const lit=ease(.0,.107,t)*(1.-ease(.57,1,t))*ease(.0,.13,s)*(1-ease(.89,1,s));
      const gain=lit*ease(.009,.063,y)*wave*wake.brightness*(line?.78:1.18);
      const tangent=yaw+Math.atan(.78*curl*r/max(.02,range*2.66*exp(-2.66*f)));
      for(const sign of [-1,1]){
        const cross=sign*widen;
        put(x-sin(tangent)*cross*cos(bank),y+cross*sin(bank),z+cos(tangent)*cross*cos(bank),
            f,gain,u,-9-min(.97,v));
      }
    };
    for(let j=0;j<motesPerPair;j++){
      row(j/motesPerPair);
      row((j+1)/motesPerPair);
    }
  }
}
