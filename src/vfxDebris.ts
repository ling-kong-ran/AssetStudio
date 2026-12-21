
type Vertex=(x:number,y:number,z:number,age:number,gain:number,seed:number,kind:number)=>void;
const {sin,cos,max,min,PI,exp}=Math;
const clamp=(t:number)=>min(1,max(0,t));
const ease=(a:number,b:number,f:number)=>{const t=clamp((f-a)/(b-a));return t*t*(3-2*t);};
type Source={x:number,y:number,z:number};
type PeelKind = "feather" | "petal" | "flake" | "foil";

/** Twelve joined sections curl and bank as one fragment, sampling its actual
 * point of origin on the source material. Packed in the same dynamic stream
 * as the fine dust to avoid another draw call. */
export function castStrip(put:Vertex,kind:PeelKind,point:Source,t:number,id:number,seed:number,
                          direction:number,reach:number,rise:number,curl:number,width:number,
                          u:number,v:number,detailed=false,skin?:(u:number,v:number)=>Source){
  const feather=kind==="feather",petal=kind==="petal",frost=kind==="flake";
  const tag=skin?21:(detailed?10:0)+(feather?3:petal?4:frost?5:6);
  const drift=1-exp(-3.05*t);
  const easeIn=ease(0,.1,t);
  const fold=ease(.09,.86,t);
  const turn=direction+.44*curl*t;
  const flight=turn+.35*sin(seed*17+4*t)*fold;
  const roll=seed*6.28+(feather?5.4:8.1)*(1.+.3*seed)*t;
  const swing=detailed?.59*sin(roll*.97+seed)*fold:0;
  const pitch=.48*cos(roll*.71)+.64-1.33*t+swing;
  const swell=reach*drift+.047*sin(roll)*fold;
  const x=point.x+cos(turn)*swell, z=point.z+sin(turn)*swell;
  const y=point.y*(1-.83*t*t)+rise*3.2*t*(1-t)+.043*sin(roll)*fold;
  const span=(feather?.209:petal?.145:frost?.078:.087)*(detailed?(feather?1.09:frost?1.31:1.12):1)*(.56+.83*id)*(.67+min(.7,width*18.))*
    (.72+.28*easeIn)*(1.-.89*ease(.57,1,t));
  const broad=span*(feather?.138:petal?.29:frost?.24:.18)*(detailed?1.16:1.);
  const light=(.36+.62*easeIn)*ease(.0,.086,t)*(1-ease(.61,.99,t))*ease(.008,.059,y);
  const cosF=cos(flight),sinF=sin(flight),cosP=cos(pitch),sinP=sin(pitch);
  const az=Math.atan2(v-.5,u-.5);
  const scale=span*.44;
  const row=(q:number)=>{
    const a=roll+q*(.37+curl*.88)*(.57+fold);
    const sideX=-sinF*cos(a)-cosF*sinP*sin(a);
    const sideY=cosP*sin(a);
    const sideZ=cosF*cos(a)-sinF*sinP*sin(a);
    const curve=sin(q*PI)*span*((petal?.39:.18)*sin(roll*.7)+.12*curl);
    const d=(q-.5)*span;
    const profile=feather?sin(q*PI)**.72*(.67+.42*q):
      petal?sin(q*PI)**.52*(.47+.95*q):
      frost?max(.03,1.-Math.abs(q-.38)*1.67)*(.89+.16*cos(q*14.)):
      sin(q*PI)**.69*(.83+.17*sin(23.*q));
    const gain=light*(detailed?.84+.41*Math.abs(cos(a+.73)):.57+.78*Math.abs(cos(a+.73)));
    for(const sign of [-1,1]){
      const across=sign*broad*profile*(sign<0?.76:1.);
      const bend=across+.051*span*sin(q*PI*1.6+seed);
      const along=d+.13*across;
      const uvX=clamp(u+cos(az)*(q-.5)*scale-sin(az)*across*.67);
      const uvY=clamp(v+sin(az)*(q-.5)*scale+cos(az)*across*.67);
      const px=x+cosF*(cosP*along-sinP*curve)+sideX*bend;
      const py=y+sinP*along+cosP*curve+sideY*bend;
      const pz=z+sinF*(cosP*along-sinP*curve)+sideZ*bend;
      if(skin && t<.29){
        // Let the flexible tip separate first, then release the quill
        // along its length from the live wing rather than materializing
        // a fully rolled rigid feather some distance from its source.
        const origin=skin(uvX,uvY);
        const loosen=ease(.11*(1-q),.29-.12*q,t);
        put(origin.x+(px-origin.x)*loosen,origin.y+(py-origin.y)*loosen,
          origin.z+(pz-origin.z)*loosen,q,gain*(.24+.76*loosen),uvX,-tag-min(.992,uvY));
      }else put(px,py,pz,q,gain,uvX,-tag-min(.992,uvY));
    }
  };
  for(let k=0;k<12;k++){row(k/12);row((k+1)/12);}
}

/** A spray is a mixture of tumbling anisotropic flecks and much finer dust.
 * The axis follows the fragment velocity early and rolls around it during
 * free flight. All eight vertices are in world coordinates. */
export function castLeaf(put:Vertex,point:Source,t:number,intensity:number,id:number,seed:number,
                         direction:number,reach:number,rise:number,curl:number,width:number,rest?:number){
  const size=(.0024+(.011+width*.59)*id**3)*(.61+.78*seed)*(1-.48*t);
  const drag=1-exp(-2.72*t);
  const theta=direction+curl*t*.713;
  const along=reach*drag;
  const velocity=2.72*reach*(1-drag);
  const dv=rise*3.8*(1-2*t)-2*point.y*t;
  const dx=cos(theta)*velocity-sin(theta)*along*curl*.713;
  const dz=sin(theta)*velocity+cos(theta)*along*curl*.713;
  const x=point.x+cos(theta)*along,y=point.y+rise*3.8*t*(1-t)-point.y*t*t,z=point.z+sin(theta)*along;
  if(rest!==undefined && t>=1){
    // On contact spend the same two quads on a fading, asymmetric stain
    // and a fragment of reflected light. The point is the trajectory's
    // actual end, including the inherited velocity and angular drift.
    const radius=(.026+.092*id*id)*(.59+.72*seed)*(.43+.94*(1-exp(-5*rest)));
    const glint=1-ease(.038,.31,rest), dim=1-ease(.14,.91,rest);
    for(let face=0;face<2;face++){
      const inside=face===1;
      const yaw=theta+(inside?.56:0);
      const scale=inside?.41*radius:radius;
      const glow=inside?.39*glint:.24*dim;
      for(const end of [-1,1])for(const side of [-1,1]){
        const across=side*scale*(.58+.24*seed), ahead=(end+.176*side)*scale;
        put(x+cos(yaw)*ahead-sin(yaw)*across,.021+face*.002,
          z+sin(yaw)*ahead+cos(yaw)*across,rest,intensity*glow,id,-10-seed*.91);
      }
    }
    return;
  }
  const roll=seed*16.+(10+9*id)*t;
  const bank=.48*cos(roll)+Math.atan2(dv,Math.hypot(dx,dz));
  const ax=cos(theta)*cos(bank),ay=sin(bank),az=sin(theta)*cos(bank);
  const energy=clamp(.59+.45*cos(roll*1.78)+.19*sin(roll*.41));
  const bright=intensity*(.28+energy*.68)*(.31+.69*seed)*ease(.0,.066,t)*(1.-ease(rest===undefined?.49:.78,rest===undefined?.99:1.06,t))*ease(.0,.039,y);
  const tail=seed>.84?1.:.043+.25*seed;
  const span=size*(.75+id*.48+tail*.84)+tail*.008*min(2.,Math.hypot(dx,dz,dv))*(1-t);

  for(let face=0;face<2;face++){
    const a=roll+PI*.5*face;
    const offX=-sin(theta)*cos(a)-cos(theta)*sin(bank)*sin(a);
    const offY=cos(bank)*sin(a);
    const offZ=cos(theta)*cos(a)-sin(theta)*sin(bank)*sin(a);
    for(let end=0;end<2;end++) for(const side of [-1,1]){
      const half=side*size*(end?.93:.45);
      const length=span*(end?.76:-1.)+side*size*.24;
      put(x+ax*length+offX*half,y+ay*length+offY*half,z+az*length+offZ*half,t,bright,id*15.73+seed,-1.-energy);
    }
  }
}
