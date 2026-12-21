import * as T from "three";
import {
  evaluateParam,
  integratedRate,
  type VfxGraph,
  type VfxLayer,
} from "./vfx";
import { toneColor } from "./vfxTone";
import {
  ATMOSPHERE_PER,
  ATMOSPHERE_SIZE,
  atmosphereParticle,
  type AtmosphereRole,
} from "./vfxAtmosphereParticles";

export function particleRole(l: VfxLayer, _graph: VfxGraph) {
  if (!l.texture) return l.atmosphere;
}

// Geometry is shared by rain and cinders. A quad grows along the projected
// motion vector, keeping the streak visible even from the side.
const vertexShader = /* glsl */ `
uniform float seed, size, age, clockPhase;
#ifndef RAIN
attribute vec3 atmoCenter, atmoVelocity;
attribute vec4 atmoShape;
#endif
varying vec2 coord;
varying float fade, hot, endOn;
float hash(float n) {return fract(sin(mod(n, 659.) * 117.31)*43758.57);}
const float pi=3.14159265;
void main(){
  float id=float(gl_InstanceID)+seed;
  float a=hash(id*13.25+3.),b=hash(id*7.91),c=hash(id*5.15),e=hash(id*2.87+1.);
  float q=6.2831853*c;
  vec3 p=vec3(0.), velocity=vec3(0.,1.,0.);
  vec2 extent=vec2(.02);
  fade=1.; hot=b; endOn=0.;
  coord=position.xy;
  #ifdef RAIN
    float scale=length(instanceMatrix[2].xyz);
    p=instanceMatrix[3].xyz;
    float t=uv.x;
    // The parent instance has already been clipped against the struck face.
    float r=hash(id+t*9.);
    p+=vec3(sin(q+t*145.)*.48,r*1.84,cos(q+t*91.)*.44)*scale;
    extent=vec2(.0065*(.5+b*.7)*smoothstep(0.,.08,scale),scale*(.24+r*.54));
    velocity=vec3(-.097,-1.,0.);
    fade=(.38+.54*r)*smoothstep(0.,.09,scale);
  #endif
  #ifndef RAIN
    // Embers, sparks, flash and dust: computed on the CPU from the shared formula
    // (src/vfxAtmosphereParticles.ts), which the engine packages run too.
    p=atmoCenter;
    velocity=atmoVelocity;
    extent=atmoShape.xy;
    fade=atmoShape.z;
    hot=atmoShape.w;
  #endif
  vec4 center=modelViewMatrix*vec4(p,1.);
  vec2 dir=normalize((modelViewMatrix*vec4(velocity,0.)).xy+vec2(1.e-6,0.));
  #ifndef RAIN
    // As the engines draw them (an axial quad along the travel, facing 1 in
    // src/vfxFlow.ts): the length foreshortens toward the width as the travel turns
    // toward the camera, and a long streak seen end-on shows a round glowing section.
    vec3 travel=(modelViewMatrix*vec4(normalize(velocity+vec3(0.,1.e-9,0.)),0.)).xyz;
    float k=length(travel.xy)/max(length(travel),1.e-9);
    float elongated=clamp((extent.y/max(extent.x,1.e-7)-1.5)/1.5,0.,1.);
    endOn=elongated*(1.-smoothstep(.15,.6,k));
    extent.y=mix(extent.x,extent.y,k);
  #endif
  vec2 offset=position.xy*extent;
  center.xy+=length(modelViewMatrix[0].xyz)*(dir*offset.y+vec2(dir.y,-dir.x)*offset.x);
  gl_Position=projectionMatrix*center;
}`;
const fragmentShader = /* glsl */ `
uniform vec3 tint;
uniform float power;
varying vec2 coord;
varying float fade, hot, endOn;
void main(){
  float r=length(coord);
  float a=1.-smoothstep(.08,.5,r);
  vec3 light=tint;
  #ifdef RAIN
    a*=.59;
  #else
    light=mix(tint*tint,tint+vec3(.42,.18,.047),hot);
  #endif
  #ifdef DUST
    a*=a;
    light=mix(vec3(.114,.084,.069),tint*.8,hot);
  #endif
  #ifdef FLASH
    // Windowed to zero at the quad's inscribed circle: in the linear viewport even 1% of
    // this bright sprite at its border showed the square (core_daemon/vfx_atmosphere.py).
    a=(exp(-r*10.)+exp(-r*22.))*(1.-smoothstep(.3,.5,r));
    light+=.35;
  #endif
  if(endOn>.001){
    float disc=exp(-14.*dot(coord,coord));
    light=mix(light,mix(light,vec3(1.),.55*disc*disc),endOn);
    a=mix(a,disc,endOn);
  }
  gl_FragColor=vec4(light,min(1.,a*fade*power));
  #include <colorspace_fragment>
}`;

function createPass(role: string, source?: T.InstancedMesh) {
  const base = new T.PlaneGeometry(1, 1);
  let geometry: T.BufferGeometry = base;
  if (source) {
    // Five smaller correlated streaks per authored rain path in a single draw.
    const coords: number[] = [],
      uvs: number[] = [],
      indices: number[] = [];
    for (let i = 0; i < 5; i++) {
      coords.push(...base.attributes.position.array);
      uvs.push(i, 0, i, 0, i, 0, i, 0);
      for (const n of base.index!.array) indices.push(n + 4 * i);
    }
    base.dispose();
    geometry = new T.BufferGeometry();
    geometry.setAttribute("position", new T.Float32BufferAttribute(coords, 3));
    geometry.setAttribute("uv", new T.Float32BufferAttribute(uvs, 2));
    geometry.setIndex(indices);
  }
  const material = new T.ShaderMaterial({
    vertexShader,
    fragmentShader,
    defines: { [role.toUpperCase()]: 1 },
    depthWrite: false,
    transparent: true,
    blending:
      role === "rain" || role === "dust"
        ? T.NormalBlending
        : T.AdditiveBlending,
    uniforms: {
      seed: { value: 0 },
      power: { value: 1 },
      size: { value: 1 },
      age: { value: 0 },
      clockPhase: { value: 0 },
      tint: { value: new T.Color() },
    },
  });
  const mesh = new T.InstancedMesh(geometry, material, source ? 64 : 256);
  mesh.frustumCulled = false;
  if (!source) {
    for (const [name, size] of [["atmoCenter", 3], ["atmoVelocity", 3], ["atmoShape", 4]] as const)
      geometry.setAttribute(name, new T.InstancedBufferAttribute(new Float32Array(256 * size), size));
  }
  mesh.renderOrder = role === "dust" ? 16 : 18;
  return mesh;
}
export function createAtmosphere() {
  const group = new T.Group();
  const passes = new Map<string, ReturnType<typeof createPass>>();
  const disposePass = (mesh: ReturnType<typeof createPass>) => {
    mesh.removeFromParent();
    mesh.geometry.dispose();
    mesh.material.dispose();
    mesh.dispose();
  };
  return {
    group,
    update(
      graph: VfxGraph,
      f: number,
      color: string,
      batches: readonly T.InstancedMesh<T.PlaneGeometry, T.MeshBasicMaterial>[],
    ) {
      const replaced: string[] = [];
      const d = graph.design!;
      const event = d.event ?? 0;
      for (const mesh of passes.values()) mesh.visible = false;
      graph.layers.forEach((l, index) => {
        const b = batches[index];
        if (!b?.visible) return;
        const rain = l.shape === "drop" && l.motion === "fall" && !l.texture;
        const role = rain ? "rain" : particleRole(l, graph);
        if (!role) return;
        const key = l.id + role;
        let mesh = passes.get(key);
        if (!mesh) {
          mesh = createPass(role, rain ? b : undefined);
          mesh.userData.vfxLayerId = l.id;
          group.add(mesh);
          passes.set(key, mesh);
        }
        mesh.visible = true;
        mesh.userData.vfxRain = rain;
        const node = l.nodes[0],
          u = mesh.material.uniforms;
        u.seed.value = (d.seed % 4096) + index * 315;
        u.tint.value.set(color);
        // The ambient particles take the layer's tone, as its own quads would
        // (core_daemon/vfx_native.py does the same for the engines).
        if (!rain) toneColor(u.tint.value, l.tone);
        if (rain) u.tint.value.lerp(new T.Color(1, 1, 1), 0.59);
        u.power.value = b.material.opacity;
        u.size.value =
          evaluateParam(node, "size", f) /
          (rain ? 1 : ATMOSPHERE_SIZE[role as AtmosphereRole]);
        const phase = (integratedRate(node, "speed", f) * 30) / d.frames;
        const turns = (integratedRate(node, "speed", d.frames) * 30) / d.frames;
        const t = f / d.frames;
        u.clockPhase.value =
          phase +
          (d.loop
            ? (Math.round(turns) - turns) *
              (t - Math.sin(2 * Math.PI * t) / (2 * Math.PI))
            : 0);
        u.age.value =
          ((integratedRate(node, "speed", f) -
            integratedRate(node, "speed", event)) *
            30) /
          (d.frames - event);
        if (rain) {
          mesh.count = b.count;
          mesh.instanceMatrix = b.instanceMatrix;
        } else {
          const kind = role as AtmosphereRole;
          mesh.count = Math.min(256, b.count * ATMOSPHERE_PER[kind]);
          const g = mesh.geometry;
          const center = g.getAttribute("atmoCenter") as T.InstancedBufferAttribute,
            velocity = g.getAttribute("atmoVelocity") as T.InstancedBufferAttribute,
            shape = g.getAttribute("atmoShape") as T.InstancedBufferAttribute;
          for (let i = 0; i < mesh.count; i++) {
            const [x, y, z, vx, vy, vz, w, h, fade, hot] = atmosphereParticle(
              kind, i, u.seed.value, u.clockPhase.value, u.age.value, u.size.value,
            );
            center.setXYZ(i, x, y, z);
            velocity.setXYZ(i, vx, vy, vz);
            shape.setXYZW(i, w, h, fade, hot);
          }
          center.needsUpdate = velocity.needsUpdate = shape.needsUpdate = true;
          replaced.push(l.id);
        }
      });
      for (const [key, mesh] of passes)
        if (!mesh.visible) {
          disposePass(mesh);
          passes.delete(key);
        }
      return replaced;
    },
    dispose() {
      passes.forEach(disposePass);
      passes.clear();
    },
  };
}
