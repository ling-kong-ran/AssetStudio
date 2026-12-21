import * as T from "three";
import type { VfxGraph } from "./vfx";
import { surfaceBuffers, deform } from "./vfxKinetics";

// A texture-free layout pass. The final renderer and the engine bake use the
// same draw buffers, emitter seeds and timing functions. Never invent detail
// that depends on the as-yet-unpainted surface mask.
export function createBlocking(graph: VfxGraph) {
  const root = new T.Group();
  const grid = new T.GridHelper(6, 24, 0x596675, 0x343e48);
  grid.position.y = -.005;
  root.add(grid);
  const extent = new T.LineLoop(
    new T.BufferGeometry().setFromPoints(Array.from({length:96}, (_,i) =>
      new T.Vector3(Math.cos(Math.PI*i/48), .001, Math.sin(Math.PI*i/48)))),
    new T.LineBasicMaterial({color:0x8997a0,transparent:true,opacity:.58})
  );
  root.add(extent);
  const blank = new Uint8ClampedArray(192*192*4).fill(175);
  const uncarved = [blank,blank,blank];
  const blocks = graph.layers.flatMap((layer,index) => {
    if(!layer.visible || !layer.medium)return [];
    const m=layer.medium, node=layer.nodes[0];
    const count=Math.max(1,node.params.count,...(node.keys.count??[]).map(key=>key.value));
    const part=surfaceBuffers(m.mode,count,!!m.die,m.rig==="spray");
    const minor=["light","print","vapor"].includes(m.mode);
    const debris=["scatter","spark","spall","stone","draw"].includes(m.mode);
    const ink=m.mode==="print" ? 0x7b8993 : minor ? 0x647581 : debris ? 0xbfe2ed : 0xefa55b;
    const mat = new T.ShaderMaterial({
      transparent:true, depthWrite:!minor, side:T.DoubleSide, toneMapped:false,
      uniforms:{ tint:{value:new T.Color(ink)}, opacity:{value:1}, flatPatch:{value:m.mode==="print"||m.mode==="light"} },
      vertexShader:`
        attribute vec4 state;
        varying vec3 point;
        varying vec2 coord;
        varying float gain;
        void main(){
          point=position;
          coord=uv;
          gain=state.y;
          gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
        }`,
      fragmentShader:`
        uniform vec3 tint;
        uniform float opacity;
        uniform bool flatPatch;
        varying vec3 point;
        varying vec2 coord;
        varying float gain;
        void main(){
          float coverage=clamp(gain,0.,1.)*opacity;
          if (flatPatch) coverage*=1.-smoothstep(.44,.5,length(coord-.5));
          if (coverage<.018) discard;
          vec3 n=cross(dFdx(point),dFdy(point));
          n*=inversesqrt(max(.000000000001,dot(n,n)));
          float key=abs(dot(n,vec3(-.38,.85,.36)));
          gl_FragColor=vec4(tint*(.27+.73*key),coverage);
        }`,
    });
    mat.forceSinglePass=true;
    const mesh=new T.Mesh(part.geometry,mat);
    mesh.frustumCulled=false;
    mesh.renderOrder=minor?-1:index;
    root.add(mesh);
    return [{layer,index,part,mat,minor,mesh}];
  });
  return {
    root,
    update(frame:number) {
      for(const {layer,index,part,mat,minor,mesh} of blocks) {
        const opacity=deform(part, layer, graph, frame, index, undefined, uncarved);
        mat.uniforms.opacity.value=opacity*(minor?.16:1);
        mesh.visible=opacity>0 && part.geometry.drawRange.count>0;
      }
    },
    dispose(){
      grid.dispose();
      extent.geometry.dispose();
      extent.material.dispose();
      for(const {part,mat} of blocks) {
        part.geometry.dispose();
        mat.dispose();
      }
      root.clear();
    },
  };
}
