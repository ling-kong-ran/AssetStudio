import fragmentShader from "../bridges/vfx/Surface.glsl?raw";
import * as T from "three";
import type { VfxGraph, VfxLayer } from "./vfx";
import { deform, reliefField, surfaceBuffers, type SurfaceData } from "./vfxKinetics";
import { boundSource, spiritRigs, type MaterialMotion } from "./vfxMedium";
import { resolveVfxTexture } from "./vfxTextureCache";

// The four cells are used as independently lit materials on 3D surfaces.
// No camera or normalized screen position enters the animation.
const vertexShader = /* glsl */`
  attribute vec4 state;
  varying vec2 st;
  varying vec4 attr;
  varying vec3 location;
  varying vec3 sphere;
  varying vec3 viewVector;
  void main() {
    st=uv; attr=state; location=(modelMatrix*vec4(position,1.)).xyz;
    viewVector=(vec4(location-cameraPosition,0.)*modelMatrix).xyz;
    float angle=uv.x*6.283185,lat=(uv.y-.5)*3.141593;
    sphere=vec3(cos(angle)*cos(lat),sin(lat),-sin(angle)*cos(lat));
    gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
  }
`;

const modes: Record<MaterialMotion,number> = {
  print:0, crest:1, wall:1, jet:1, scatter:2, draw:2, cut:2, coil:2, wake:2,
  vapor:3, spark:4, stone:5, crystal:6, bolt:7, light:8, surge:9, apparition:10, spall:11, fault:12, seal:13
};

function make(part:VfxLayer, maxCount:number, mode:MaterialMotion, slot:number) {
  const uniforms={
    groundAxis:{value:new T.Vector2(1,0)},anisotropy:{value:0},drawIn:{value:mode==="draw"?1:mode==="cut"||mode==="wake"?2:0},
    thicknessMap:{value:null as T.Texture|null},hasThickness:{value:0},
    atlas:{value:null as T.Texture|null}, hue:{value:new T.Color()}, ember:{value:new T.Color()},
    leadAccent:{value:new T.Vector4()}, echoAccent:{value:new T.Vector4()},
    stageLight:{value:new T.Vector4(0,0,0,0)},
    elasticPose:{value:new T.Vector4(0,0,0,0)},
    bodyProfile:{value:new T.Vector4(0,0,0,0)},
    glaze:{value:new T.Vector4(0,0,0,0)},
    impulseA:{value:new T.Vector4(0,0,0,0)},impulseB:{value:new T.Vector4(0,0,0,0)},
    clockA:{value:new T.Vector4(0,0,0,0)},clockB:{value:new T.Vector4(0,0,0,0)},
    pulseCurve:{value:new T.Vector4(0,0,0,0)},
    pulseTarget:{value:new T.Vector4(0,0,0,0)},
    pulseAction:{value:new T.Vector4(0,1,0,0)},
    accentColor:{value:new T.Vector4()}, gesture:{value:new T.Vector4()},
    rig:{value:0}, shaped:{value:0}, phase:{value:0}, time:{value:0}, burst:{value:0}, looped:{value:0}, luminous:{value:1},
    life:{value:1}, mode:{value:slot}
  };
  const material=new T.ShaderMaterial({vertexShader,fragmentShader,uniforms,
    side:slot===3||slot===10?T.FrontSide:T.DoubleSide,depthWrite:slot===0||slot===5||slot===6||slot===9||slot===11||slot===12||slot===13,transparent:true,toneMapped:false,
    blending:[2,4,7,8].includes(slot) ? T.AdditiveBlending : T.NormalBlending});
  material.forceSinglePass=true;
  const surface:SurfaceData=surfaceBuffers(mode,maxCount,!!part.medium?.die,part.medium?.rig==="spray");
  const mesh=new T.Mesh(surface.geometry,material);
  mesh.name=part.name;
  mesh.userData.vfxLayerId=part.id;
  mesh.frustumCulled=false;
  mesh.renderOrder=[1,6,8,10,11,7,7,9,2,5,6,7,3,4,8][slot];
  return {mesh,uniforms,surface};
}

export function createMaterialAtlas(seed:number,onReady?:()=>void){
  const root=new T.Group();
  root.name="SpatialMaterials";
  root.userData.radiantAtlas=true;
  const layers=new Map<string, ReturnType<typeof make>>();
  let field:string|undefined;
  let distances:Uint8Array|undefined;
  let thicknessMap:T.DataTexture|undefined;
  const loadThickness=(source?:string)=>{
    if(field===source)return;
    field=source;
    thicknessMap?.dispose();
    distances=undefined;
    thicknessMap=undefined;
    if(!field)return;
    distances=Uint8Array.from(atob(field),ch=>ch.charCodeAt(0));
    thicknessMap=new T.DataTexture(distances,128,128,T.RedFormat,T.UnsignedByteType);
    thicknessMap.magFilter=thicknessMap.minFilter=T.LinearFilter;
    thicknessMap.wrapS=thicknessMap.wrapT=T.ClampToEdgeWrapping;
    thicknessMap.needsUpdate=true;
  };
  const drop=(id:string)=>{
    const p=layers.get(id)!;
    p.mesh.removeFromParent();
    p.mesh.geometry.dispose();
    p.mesh.material.dispose();
    layers.delete(id);
  };
  return {
    root,seed,
    update(graph:VfxGraph,frame:number,color:string,intensity:number,focus?:string|null){
      const d=graph.design!;
      const resolved=resolveVfxTexture(graph.materialAtlas!.url,onReady);
      root.visible=resolved.ready && !resolved.failed;
      if(!root.visible)return resolved;
      loadThickness(graph.materialAtlas?.thickness);
      for(const id of layers.keys()) if(!graph.layers.some(l=>l.id===id&&l.medium)) drop(id);
      const f=d.loop?frame%d.frames:Math.min(frame,d.frames);
      const event=d.event;
      graph.layers.forEach((layer,index)=>{
        if(!layer.medium)return;
        const {mode}=layer.medium;
        const parent=boundSource(graph.layers,layer)?.medium;
        const ghost=mode==="apparition"?layer.medium:parent?.mode==="apparition"?parent:undefined;
        const shaped=!!ghost;
        const n=layer.nodes[0];
        const maxCount=mode==="fault"||mode==="seal"?1:Math.max(1,n.params.count,...(n.keys.count??[]).map(k=>k.value));
        const slot=mode==="cut" && layer.medium.rig && !d.loop ? 14 : modes[mode];
        let p=layers.get(layer.id);
        if(p && (p.surface.mode!==mode || p.uniforms.mode.value!==slot || p.surface.casting!==!!layer.medium.die ||
            p.surface.liquid!==(layer.medium.rig==="spray") || maxCount>p.surface.capacity)){
          drop(layer.id);p=undefined;
        }
        if(!p){
          p=make(layer,maxCount,mode,slot);root.add(p.mesh);layers.set(layer.id,p);
        }
        const u=p.uniforms;
        const field=(shaped && mode==="spark" || slot===14) ? reliefField(resolved.texture,1) :
          ["print","spall","spark","vapor"].includes(mode)?reliefField(resolved.texture):undefined;
        const sealArt=mode==="seal" || parent?.mode==="seal"?[0,1,2].map(cell=>reliefField(resolved.texture,cell)):undefined;
        const alpha=deform(p.surface,layer,graph,f,index,field,sealArt,shaped?distances:undefined);
        p.mesh.visible=alpha>0;
        if(!p.mesh.visible)return;
        // Pairs of flag values preserve the reflection amount, including
        // 1.0. Keep this layout in sync with the two native packages.
        u.shaped.value=ghost?.wake ? (ghost.rhythm?4:2)+ghost.wake.reflect : Number(shaped);
        u.rig.value=mode==="apparition" ? (spiritRigs as readonly string[]).indexOf(layer.medium.rig!) : 0;
        u.atlas.value=resolved.texture;
        u.thicknessMap.value=thicknessMap??null;
        u.hasThickness.value=Number(shaped && !!thicknessMap);
        const angle=graph.materialAtlas?.features?.angle??0;
        u.groundAxis.value.set(Math.cos(angle),Math.sin(angle));
        u.anisotropy.value=graph.materialAtlas?.features?.elongation??0;
        const stage=ghost?.staging;
        if(stage)u.stageLight.value.set(stage.sustain,stage.rim,stage.imprint,stage.swirl);
        else u.stageLight.value.set(0,0,0,0);
        const reaction=ghost?.follow;
        if(reaction)u.elasticPose.value.set(reaction.axis,reaction.delay,reaction.sweep,reaction.roll);
        else u.elasticPose.value.set(0,0,0,0);
        const profile=ghost?.profile;
        if(profile)u.bodyProfile.value.set(profile.body,profile.tip,profile.rake,profile.updraft);
        else u.bodyProfile.value.set(0,0,0,0);
        const finish=layer.medium.glaze;
        if(finish)u.glaze.value.set(finish.shadow,finish.focus,finish.sweep,finish.hold);
        else u.glaze.value.set(0,0,0,0);
        const joints=layer.medium.joints;
        for(const i of [0,1] as const){
          const key=joints?.[i];
          const delta=i?u.impulseB.value:u.impulseA.value;
          const clock=i?u.clockB.value:u.clockA.value;
          if(key){
            delta.set(key.dx,key.dy,key.depth,key.gain);
            clock.set(key.peak,key.attack,key.relax,key.release);
          }else{
            delta.set(0,0,0,0);clock.set(0,0,0,0);
          }
        }
        const trace=layer.medium.flowPath;
        if(trace){
          u.pulseCurve.value.set(trace.u0,1-trace.v0,trace.u1,1-trace.v1);
          u.pulseTarget.value.set(trace.u2,1-trace.v2,trace.mirror,trace.relief);
          u.pulseAction.value.set(trace.onset,trace.duration,trace.radius,trace.power);
        }else{
          u.pulseCurve.value.set(0,0,0,0);
          u.pulseTarget.value.set(0,0,0,0);
          u.pulseAction.value.set(0,1,0,0);
        }
        const cue=layer.medium.gesture;
        if(cue){
          const {a,b}=cue;
          u.leadAccent.value.set(a.u,1-a.v,a.rx,a.ry);
          u.echoAccent.value.set(b.u,1-b.v,b.rx,b.ry);
          const rgb=u.hue.value.set(cue.color);
          u.accentColor.value.set(rgb.r,rgb.g,rgb.b,cue.pulse);
          u.gesture.value.set(cue.opening,cue.exposure,cue.erosion,cue.linger);
        }else{
          u.leadAccent.value.set(.5,.5,.1,.1);
          u.echoAccent.value.copy(u.leadAccent.value);
          if(layer.medium.edge){
            const rim=u.hue.value.set(layer.medium.edge);
            u.accentColor.value.set(rim.r,rim.g,rim.b,1);
          }else u.accentColor.value.set(1,1,1,0);
          u.gesture.value.set(.86,1,.65,.65);
        }
        u.hue.value.set(layer.tint??color);
        u.ember.value.set(color);
        u.luminous.value=Math.min(1,u.hue.value.r+u.hue.value.g+u.hue.value.b);
        u.phase.value=f/d.frames;
        u.time.value=f/30;
        u.burst.value=event === undefined ? 0 : f>=event&&f<event+2 ? 1: .19*Math.exp(-Math.abs(f-event)*.32);
        u.looped.value=Number(d.loop);
        u.life.value=alpha*intensity*(focus && layer.id!==focus ? .18:1);
      });
      return resolved;
    },
    dispose(){loadThickness();for(const id of layers.keys()) drop(id);}
  };
}
