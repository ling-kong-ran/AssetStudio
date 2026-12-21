import motionCatalog from "../core_daemon/data/vfx_motion.json" with {type:"json"};
/** A bounded, editable 3D emission recipe. See core_daemon.vfx_materials. */
export const mediumKinds = [
  "seal", "fault", "print", "crest", "surge", "apparition", "wall", "vapor", "jet", "scatter", "draw", "cut", "coil", "wake",
  "spark", "stone", "spall", "crystal", "bolt", "light"
] as const;

export type MaterialMotion = typeof mediumKinds[number];
const limits = {
  heading: [-360,360], spread: [0,360], reach: [.01,1.45], height: [0,2.2], width: [.002,1.55],
  bend: [-2,2], stagger:[0,.7], x:[-1.2,1.2], z:[-1.2,1.2], start:[0,178], end:[1,179]
} as const;

export const spiritRigs = ["spirit", "wings", "pounce", "bloom", "sigil", "bell", "breach", "coil"] as const;
export const strokeRigs = ["rise","cleave","hook","reap","thrust"] as const;
export const fragmentRigs = ["dust","feather","petal","flake","foil","silk","droplet","spray"] as const;
export const sealRigs = ["lock","ward","gateway"] as const;
export const faultRigs = ["split","ring","fork","spiral","claw"] as const;
const reliefBounds = {u:[0,1],v:[0,1],rx:[.035,.46],ry:[.035,.46],depth:[-.13,.29],ignition:[0,1],flash:[0,1]} as const;
export type ReliefPad=Record<keyof typeof reliefBounds,number>;
const circuits=["outward","inward","twins","helix","tidal"] as const;

function isPad(p:unknown):p is ReliefPad{
  if(!p || typeof p!=="object" || Object.keys(p).length!==Object.keys(reliefBounds).length)return false;
  return (Object.keys(reliefBounds) as (keyof ReliefPad)[]).every(key=>{
    const v=(p as ReliefPad)[key],[lo,hi]=reliefBounds[key];
    return typeof v==="number" && v>=lo && v<=hi;
  });
}

const jointBounds = {
  dx:[-1,1],dy:[-1,1],depth:[-.22,.28],gain:[0,1.65],peak:[.1,.78],
  attack:[.03,.33],relax:[.055,.39],release:[-.23,.16]
} as const;
export type Joint=Record<keyof typeof jointBounds,number>;
const stagingBounds={sustain:[.01,1],rim:[0,1],imprint:[0,1],swirl:[0,1]} as const;
const followBounds={axis:[-180,180],delay:[.025,.28],sweep:[-1,1],roll:[-1,1]} as const;
const profileBounds={body:[0,1],tip:[0,1],rake:[-1,1],updraft:[0,1]} as const;
const moltBounds={density:[0,1],scale:[0,1],drift:[0,1],delay:[0,1],dust:[0,1]} as const;
const rhythmBounds={tension:[0,1],weight:[0,1],lift:[0,1]} as const;
const dieBounds={thickness:[0,1],hammer:[0,1],chase:[0,1],contrast:[0,1]} as const;
const wakeBounds = {curl:[0,1],drag:[0,1],fall:[0,1],brightness:[0,1.8],reflect:[0,1]} as const;
const flowPathBounds = {
  u0:[0,1],v0:[0,1],u1:[0,1],v1:[0,1],u2:[0,1],v2:[0,1],mirror:[0,1],
  radius:[.019,.225],power:[0,2.7],relief:[0,.31],onset:[.02,.61],duration:[.08,.39]
} as const;
const glazeBounds = {shadow:[0,1],focus:[0,1],sweep:[0,1],hold:[0,1]} as const;
const gestureBounds = {opening:[.42,1.21],exposure:[.3,1.26],erosion:[0,1],linger:[0,1],pulse:[0,2.5]} as const;
const accentBounds = {u:[0,1],v:[0,1],rx:[.014,.32],ry:[.014,.32]} as const;
type Accent = Record<keyof typeof accentBounds,number>;
type Gesture = Record<keyof typeof gestureBounds,number> & {a:Accent;b:Accent;color:string};

function bounded(value:unknown, bounds:Record<string,readonly [number,number]>, extra=0) {
  if(!value || typeof value!=="object" || Object.keys(value).length!==Object.keys(bounds).length+extra)return false;
  return Object.entries(bounds).every(([key,[min,max]])=>{
    const v = (value as Record<string,unknown>)[key];
    return typeof v==="number" && v>=min && v<=max;
  });
}

function isGesture(value:unknown): value is Gesture {
  if(!bounded(value,gestureBounds,3))return false;
  const cue = value as Gesture;
  return typeof cue.color==="string" && /^#[a-f0-9]{6}$/i.test(cue.color) &&
    bounded(cue.a,accentBounds) && bounded(cue.b,accentBounds);
}

export type Medium = Record<keyof typeof limits, number> & {
  mode:MaterialMotion;
  bind?: {source: string; relation: keyof typeof motionCatalog.links};
  front?:{travel:number; uplift:number; heat:number};
  circuit?:typeof circuits[number];
  carving?:ReliefPad[];
  gesture?:Gesture;
  edge?:string;
  joints?:[Joint,Joint];
  staging?:Record<keyof typeof stagingBounds,number>;
  follow?:Record<keyof typeof followBounds,number>;
  profile?:Record<keyof typeof profileBounds,number>;
  molt?:Record<keyof typeof moltBounds,number>;
  rhythm?:Record<keyof typeof rhythmBounds,number>;
  die?:Record<keyof typeof dieBounds, number>;
  wake?:Record<keyof typeof wakeBounds, number>;
  flowPath?:Record<keyof typeof flowPathBounds, number>;
  glaze?:Record<keyof typeof glazeBounds, number>;
  rig?:typeof strokeRigs[number] | typeof spiritRigs[number] | typeof fragmentRigs[number] | typeof faultRigs[number] | typeof sealRigs[number];
};

export function isMedium(value:unknown): value is Medium {
  if (!value || typeof value !== "object") return false;
  const m = value as Medium;
  const linked = "bind" in m;
  if (linked && (!m.bind || typeof m.bind !== "object" || Object.keys(m.bind).length !== 2 ||
      typeof m.bind.source !== "string" || !/^form[0-9]$/.test(m.bind.source) ||
      typeof m.bind.relation !== "string" || !Object.hasOwn(motionCatalog.links,m.bind.relation))) return false;
  const front="front" in m;
  if(front && (m.mode!=="fault" || !(m.rig==="split" || m.rig==="claw") ||
      !bounded(m.front,{travel:[.16,.66],uplift:[0,1],heat:[.09,.48]}))) return false;
  const rim="edge" in m;
  if(rim && (m.mode!=="cut" || typeof m.edge!=="string" || !/^#[a-f0-9]{6}$/i.test(m.edge)))return false;
  const jointed="joints" in m;
  if(jointed && (m.mode!=="apparition" || !m.gesture || !Array.isArray(m.joints) || m.joints.length!==2 ||
      !m.joints.every(j=>bounded(j,jointBounds))))return false;
  const staged="staging" in m;
  if(staged && (m.mode!=="apparition" || !bounded(m.staging,stagingBounds)))return false;
  const following="follow" in m;
  if(following && (m.mode!=="apparition" || !bounded(m.follow,followBounds)))return false;
  const profiled="profile" in m;
  if(profiled && (m.mode!=="apparition" || !bounded(m.profile,profileBounds)))return false;
  const molting="molt" in m;
  if(molting && (m.mode!=="apparition" || !bounded(m.molt,moltBounds)))return false;
  const graded="rhythm" in m;
  if(graded && (m.mode!=="apparition" || !bounded(m.rhythm,rhythmBounds)))return false;
  const die = "die" in m;
  if(die && (m.mode!=="seal" || !bounded(m.die,dieBounds)))return false;
  const wake = "wake" in m;
  if(wake && (m.mode!=="apparition" || !bounded(m.wake,wakeBounds)))return false;
  const curved = "flowPath" in m;
  if(curved && (m.mode!=="apparition" || !bounded(m.flowPath,flowPathBounds)))return false;
  const glazed = "glaze" in m;
  if(glazed && (m.mode!=="apparition" || !bounded(m.glaze,glazeBounds)))return false;
  const articulated = "gesture" in m;
  if(articulated && (m.mode!=="apparition" || !isGesture(m.gesture)))return false;
  const rig = "rig" in m;
  if (rig !== ["cut","seal","spark","fault","apparition"].includes(m.mode)) return false;
  const carved = "carving" in m, traced="circuit" in m;
  if((carved||traced)&&m.mode!=="seal")return false;
  if(carved&&(!Array.isArray(m.carving)||m.carving.length>12||!m.carving.every(isPad)))return false;
  if(traced&&(!m.circuit||!circuits.includes(m.circuit)))return false;
  return mediumKinds.includes(m.mode) && (!rig || (m.rig!==undefined && ((m.mode==="cut" && (strokeRigs as readonly string[]).includes(m.rig)) || (m.mode==="spark" && (fragmentRigs as readonly string[]).includes(m.rig)) || (m.mode==="seal" && (sealRigs as readonly string[]).includes(m.rig)) || (m.mode==="apparition" && (spiritRigs as readonly string[]).includes(m.rig)) || (m.mode==="fault" && (faultRigs as readonly string[]).includes(m.rig))))) &&
    Object.keys(m).length===Object.keys(limits).length+1+Number(linked)+Number(front)+Number(rig)+Number(carved)+Number(traced)+Number(articulated)+Number(glazed)+Number(curved)+Number(wake)+Number(die)+Number(staged)+Number(profiled)+Number(following)+Number(molting)+Number(graded)+Number(jointed)+Number(rim) &&
    Number.isInteger(m.start) && Number.isInteger(m.end) && m.start<m.end &&
    (Object.keys(limits) as (keyof typeof limits)[]).every(k => {
      const n=m[k]; return typeof n==="number" && n>=limits[k][0] && n<=limits[k][1];
    });
}

type SourceLayer = {id:string; medium?:Medium; visible:boolean};

/** Resolve just the declared slot. A missing or hidden source never selects another layer. */
export function boundSource<T extends SourceLayer>(layers: readonly T[], layer:T, includeHidden=false): T | undefined {
  const m=layer.medium, ref=m?.bind;
  if(!m || !ref || ref.source===layer.id) return;
  const link=motionCatalog.links[ref.relation];
  const source=layers.find(item=>item.id===ref.source);
  if(!source?.medium || (!source.visible && !includeHidden) || !link ||
      !link.consumers.includes(m.mode) || !link.sources.includes(source.medium.mode)) return;
  if((ref.relation==="contact" || ref.relation==="splash") && !source.medium.follow) return;
  return source;
}
