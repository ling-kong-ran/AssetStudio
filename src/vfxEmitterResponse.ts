import * as T from "three";

/** A small, linear-light pyramid for radiant material highlights. It's applied
 * only when an emissive atlas is actually in the world. Flat legacy content and
 * the transparent asset export path must stay pixel-exact. */
const vertexShader = `
  varying vec2 st;
  void main() {
    st = uv;
    gl_Position = vec4(position.xy,0.,1.);
  }
`;

const down = `
  varying vec2 st;
  uniform sampler2D source;
  uniform vec2 tap;
  uniform float firstPass;
  vec3 pointSample(vec2 delta) {
    vec3 rgb = max(texture2D(source, st+tap*delta).rgb,vec3(0.));
    float value = max(rgb.r,max(rgb.g,rgb.b));
    float cut = smoothstep(.36,1.09,value);
    return rgb*mix(1.,cut*min(1.,4./max(.001,value)),firstPass);
  }
  void main() {
    vec3 four = pointSample(vec2(1.,1.))+pointSample(vec2(1.,-1.))
      +pointSample(vec2(-1.,1.))+pointSample(vec2(-1.,-1.));
    vec3 axes = pointSample(vec2(2.,0.))+pointSample(vec2(-2.,0.))
      +pointSample(vec2(0.,2.))+pointSample(vec2(0.,-2.));
    gl_FragColor = vec4((pointSample(vec2(0.))*4.+2.*four+axes)*.0625,1.);
  }
`;

const compose = `
  varying vec2 st;
  uniform sampler2D source;
  uniform sampler2D halo0;
  uniform sampler2D halo1;
  uniform sampler2D halo2;
  uniform sampler2D halo3;
  void main() {
    vec3 energy=texture2D(halo0,st).rgb*.056+texture2D(halo1,st).rgb*.094+
                texture2D(halo2,st).rgb*.165+texture2D(halo3,st).rgb*.24;
    vec3 radiance=max(texture2D(source,st).rgb,vec3(0.))+energy;
    // Soft shoulder above the stage's white point. Preserve low values and hue.
    float peak=max(radiance.r,max(radiance.g,radiance.b));
    vec3 col = radiance;
    if (peak>.65) {
      float white=.65+.35*(1.-exp(-2.85*(peak-.65)));
      col = (radiance/peak)*white;
      col = mix(col,vec3(white),smoothstep(1.14,5.9,peak)*.53);
    }
    gl_FragColor=vec4(col,1.);
    #include <colorspace_fragment>
  }
`;

export function createEmitterResponse(renderer:T.WebGLRenderer, input:T.WebGLRenderTarget) {
  const pyramid = Array.from({length:4},()=>new T.WebGLRenderTarget(1,1,{
    type:T.HalfFloatType, depthBuffer:false, stencilBuffer:false
  }));
  const camera = new T.OrthographicCamera(-1,1,1,-1,0,1);
  const common = {vertexShader,depthTest:false,depthWrite:false,toneMapped:false,blending:T.NoBlending};
  const filter = new T.ShaderMaterial({...common,fragmentShader:down,uniforms:{
    source:{value:input.texture},tap:{value:new T.Vector2()},firstPass:{value:1}
  }});
  const response = new T.ShaderMaterial({...common,fragmentShader:compose,uniforms:{
    source:{value:input.texture},halo0:{value:pyramid[0].texture},halo1:{value:pyramid[1].texture},
    halo2:{value:pyramid[2].texture},halo3:{value:pyramid[3].texture}
  }});
  const quad=new T.Mesh(new T.PlaneGeometry(2,2),filter);
  quad.frustumCulled=false;
  return {
    render(destination:T.WebGLRenderTarget|null) {
      let src=input;
      quad.material=filter;
      pyramid.forEach((target,level)=>{
        target.setSize(Math.max(1,Math.ceil(src.width/2)),Math.max(1,Math.ceil(src.height/2)));
        filter.uniforms.source.value=src.texture;
        filter.uniforms.firstPass.value=level===0?1:0;
        const offset=level===0?.57:1.07;
        filter.uniforms.tap.value.set(offset/src.width,offset/src.height);
        renderer.setRenderTarget(target);
        renderer.render(quad,camera);
        src=target;
      });
      quad.material=response;
      renderer.setRenderTarget(destination);
      renderer.render(quad,camera);
    },
    dispose() {
      for (const p of pyramid) p.dispose();
      filter.dispose();
      response.dispose();
      quad.geometry.dispose();
    }
  };
}
