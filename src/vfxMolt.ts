/** Cut a curved segment from the actual spectral material, still attached
 * at one end. All positions are in emitter space. At the hinge we use the
 * moving skin's tangent and normal; after release we integrate a gust with
 * linear drag, gravity and a torsional wave. The 6 x 2 profile uses exactly
 * the same twelve quads as a simple strip in the debris stream. */
type Point = {x:number;y:number;z:number};
type Project = (t:number,u:number,v:number)=>Point;
type Vertex = (x:number,y:number,z:number,age:number,gain:number,seed:number,kind:number)=>void;
const {max,min,abs,sin,cos,exp,PI}=Math;
const clamp=(v:number)=>min(1,max(0,v));
const ease=(a:number,b:number,v:number)=>{
  const f=clamp((v-a)/(b-a));return f*f*(3-2*f);
};
const vector=(a:Point,b:Point)=>({x:a.x-b.x,y:a.y-b.y,z:a.z-b.z});
function normal(p:Point,q:Point){
  const x=p.y*q.z-p.z*q.y,y=p.z*q.x-p.x*q.z,z=p.x*q.y-p.y*q.x;
  const w=max(.000001,Math.hypot(x,y,z));
  return {x:x/w,y:y/w,z:z/w};
}
/** A tapered thread detaches a little at a time. Carry the original
 * material coordinates along its centreline, then rotate both edges
 * about the moving tangent. The temporal phase stays continuous across
 * the twelve quads, including while the tail is still attached. */
export function unravelSilk(put:Vertex, project:Project, release:number, u:number,v:number,
                            life:number, scale:number,seed:number,heading:number,reach:number,
                            loft:number,wind:number,width:number){
  const axis=Math.atan2(v-.5,u-.5)+.61*(seed-.5);
  const ax=cos(axis),ay=sin(axis);
  const len=(.094+.079*scale)*(.77+min(.54,12*width));
  const size=min(.022,(.004+.72*width)*(.41+.72*scale));
  const period=seed*2*PI;
  const base=project(release,u,v);
  const twist=wind*.91+.48*(seed-.5);
  const nodes=Array.from({length:13},(_,i)=>{
    const q=i/12;
    const curl=.057*len*sin(4.2*q+period);
    const a=clamp(u+ax*len*(q-.5)-ay*curl),b=clamp(v+ay*len*(q-.5)+ax*curl);
    const skin=project(release,a,b);
    const lag=.27*(1-q);
    const t=clamp((life-lag)/(1-lag));
    const wake=ease(0,.19,t);
    const turn=heading+twist*t;
    const phase=period+7.3*t-4.1*q;
    const rise=loft*3.83*t*(1-t)-base.y*t*t*.89;
    const span=reach*(1-exp(-2.8*t))*ease(-.057,.136,t);
    const bend=sin(phase)*wake*(.021+.043*seed);
    const coil=cos(phase)*wake*(.032+.029*scale);
    const shorten=1-.55*ease(.41,.92,t);
    const x=base.x+(skin.x-base.x)*shorten+span*cos(turn)-bend*sin(turn);
    const y=base.y+(skin.y-base.y)*shorten+rise+coil;
    const z=base.z+(skin.z-base.z)*shorten+span*sin(turn)+bend*cos(turn);
    const pulse=.5+.5*cos(phase+1.19*q);
    const fade=ease(.0,.14,life)*(1-ease(.47+.18*q,.84+.15*q,life));
    const gain=ease(.003,.074,y)*fade*(.37+.56*pulse)*ease(0,.16,q)*(1-ease(.83,1,q));
    const radius=size*(.086+.914*sin(q*PI)**.67)*(.61+.39*pulse)*(1-.73*t);
    return {x,y,z,q,a,b,phase,gain,radius};
  });
  const grid=nodes.map((p,i)=>{
    const tangent=vector(nodes[min(12,i+1)],nodes[max(0,i-1)]);
    const support={x:-.31*sin(heading),y:1,z:.31*cos(heading)};
    const lateral=normal(tangent,support);
    const up=normal(lateral,tangent);
    const bank=period+.62*p.phase+.71*life;
    const dx=p.radius*(lateral.x*cos(bank)+up.x*sin(bank));
    const dy=p.radius*(lateral.y*cos(bank)+up.y*sin(bank));
    const dz=p.radius*(lateral.z*cos(bank)+up.z*sin(bank));
    return [-1,1].map(side=>[p.x+side*dx,p.y+side*dy,p.z+side*dz,p.q,p.gain,p.a,-22-min(.978,p.b)]);
  });
  for(let i=0;i<12;i++)for(const row of [grid[i],grid[i+1]]){
    for(const [x,y,z,q,gain,a,b] of row)put(x,y,z,q,gain,a,b);
  }
}

export function peelSkin(put:Vertex,project:Project,release:number,u:number,v:number,
                         life:number,kind:"feather"|"flake"|"foil"|"petal"|"silk",
                         amplitude:number,seed:number,heading:number,reach:number,loft:number,
                         wind:number,width:number){
  if(life<=0 || life>=1){
    // Inactive pieces hold their place in the exported vertex cache.
    for(let i=0;i<48;i++)put(0,0,0,0,0,u,-7-v);
    return;
  }
  const petal=kind==="petal", glass=kind==="flake", silk=kind==="silk";
  const sign=seed>.52?1:-1;
  const uvAxis=Math.atan2(v-.5,u-.5)+(.5-seed)*(glass?1.2:.54);
  const ax=cos(uvAxis),ay=sin(uvAxis);
  const span=(petal?.171:silk?.213:glass?.11:.138)*(.52+.63*amplitude)*(.68+min(.54,18*width));
  const radius=span*(petal?.27:glass?.22:silk?.121:.169)*(.77+.51*seed);
  const anchor=project(release,u,v);
  const along=vector(project(release,u+.5*span*ax,v+.5*span*ay),anchor);
  const across=vector(project(release,u-ay*radius,v+ax*radius),anchor);
  const up=normal(along,across);
  const activation=ease(0,.078,life)*(1.-ease(.49,.97,life));
  const grid:number[][]=[];
  for(let i=0;i<7;i++){
    const q=i/6, s=q-.5;
    const fraction=clamp((life-.145*(1-q))/(.855+.145*q));
    const roll=sign*(glass?7.6:4.72)*fraction*(.67+seed)+wind*fraction*q;
    const twist=cos(roll), flip=sin(roll);
    const rake=(.73+.34*sin(q*19+seed*5))*sin(PI*q)**(glass?.39:.72);
    const flutter=ease(0,.37,fraction)*sin(9*fraction+4.7*q+seed*12);
    const arc=heading+.82*fraction*wind+.23*flutter;
    const drift=reach*(1-exp(-2.63*fraction));
    const gravity=anchor.y*fraction*fraction*(.82+.11*seed);
    const driftY=3.9*loft*fraction*(1-fraction)-gravity+.031*flutter;
    const spark=.49+.53*abs(cos(roll+.79));
    for(let j=0;j<3;j++){
      const cross=j-1;
      const side=cross*rake*(j===0?.81:1.);
      const d=s*span+(glass?.22:.078)*radius*side;
      const chord=side*radius+.068*span*sin(q*4.8+2.5*seed);
      const su=clamp(u+ax*d-ay*chord),sv=clamp(v+ay*d+ax*chord);
      const attached=project(min(1,release+.09*life),su,sv);
      const bend=(silk?.16:glass?.021:.11)*flutter+flip*side*radius*1.52;
      const shear=.96*side*(twist-1.);
      const shrink=(1.-.92*ease(.35,1,fraction))*(1.+.19*sin(fraction*5.23));
      const x=anchor.x+drift*cos(arc)+shrink*(attached.x-anchor.x+up.x*bend+across.x*shear);
      const y=anchor.y+driftY+shrink*(attached.y-anchor.y+up.y*bend+across.y*shear);
      const z=anchor.z+drift*sin(arc)+shrink*(attached.z-anchor.z+up.z*bend+across.z*shear);
      const gain=activation*spark*ease(.005,.083,y)*(j===1?1.07:glass?.52:.04)*
        (1-ease(.36,.79,life-.19*q))*(.34+.66*sin(q*PI)**.4);
      grid.push([x,y,z,gain,su,sv]);
    }
  }
  for(let k=0;k<6;k++) for(let j=0;j<2;j++)for(const offset of [0,1,3,4]){
    const [x,y,z,gain,su,sv]=grid[k*3+j+offset];
    put(x,y,z,life,gain,su,-7-min(.99,sv));
  }
}
