import * as T from "three";
import { type VfxGraph } from "./vfx";

// A reference set in radius units. It lives outside the asset and the export.
export function createStudyScene(
  graph: VfxGraph,
  light: boolean,
) {
  const d = graph.design!;
  const root = new T.Group();
  root.scale.setScalar(d.radius);
  const floor = new T.Mesh(
    new T.PlaneGeometry(400, 400),
    new T.ShaderMaterial({
      uniforms: {
        lightMode: { value: light ? 1 : 0 },
      },
      vertexShader: `
      varying vec2 v;
      void main(){v=vec2(position.x,-position.y);gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}
    `,
      fragmentShader: `
      varying vec2 v;
      uniform float lightMode;
      float hash(vec2 p) {vec3 t=fract(p.xyx*vec3(.1031,.103,.0973));t+=dot(t,t.yzx+33.33);return fract((t.x+t.y)*t.z);}
      float noise(vec2 p){
        vec2 uv=fract(p);uv=uv*uv*(3.-2.*uv);vec2 i=floor(p);
        return mix(mix(hash(i),hash(i+vec2(1,0)),uv.x),mix(hash(i+vec2(0,1)),hash(i+1.),uv.x),uv.y);
      }
      void main(){
        float r=length(v),fw=fwidth(r)+.0001;
        vec2 p=mat2(.866,-.5,.5,.866)*v/.51;
        p.x+=.5*mod(floor(p.y),2.);
        vec2 dist=abs(fract(p)-.5);
        float joint=.5-max(dist.x,dist.y);
        float edge=1.-smoothstep(.001,.012+fw,joint);
        float variation=.8+.18*hash(floor(p))+.12*noise(v*12.)+.12*noise(v*86.);
        float shine=exp(-.62*dot(v+vec2(.7,1.),v+vec2(.7,1.)));
        float chip=.18*noise(v*250.);
        vec3 base=mix(vec3(.016,.025,.039),vec3(.43,.50,.55),lightMode);
        vec3 c=base*variation*(1.-edge*.49+chip)+vec3(.018,.029,.048)*shine;
        c=mix(c,mix(vec3(.0027,.007,.014),vec3(.386,.434,.445),lightMode),smoothstep(1.2,5.,r));
        gl_FragColor=vec4(c,1.);
        #include <colorspace_fragment>
      }
    `,
    }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -0.002;
  root.add(floor);
  root.add(new T.HemisphereLight(0xe4f0ff, 0x647998, 1.35));
  const key = new T.DirectionalLight(0xd8edff, 1.85);
  key.position.set(-3, 5, 2);
  root.add(key);
  return {
    root,
    dispose() {
      floor.geometry.dispose();
      floor.material.dispose();
    },
  };
}
