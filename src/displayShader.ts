import * as THREE from "three";

/**
 * Some shaders (the stage floor in Viewport.tsx) write display colour: the value they put in gl_FragColor is what should
 * appear on screen. three.js only converts colour for shaders that include
 * <colorspace_fragment>, so in the VFX workshop's linear target those values would be
 * encoded a second time and come out too bright.
 *
 * displayShader() wraps such a shader: it runs the original main(), decodes the result
 * from sRGB to linear, then lets three.js encode for the current output. On the sRGB
 * canvas that is the identity, so the picture is unchanged; in the linear target the
 * shader lands on the same pixels while blending happens in linear light, like the
 * engines. The director stage's filmic pass (postProcess.ts createPostProcessor) has
 * always fed these shaders' raw values to its tone curve; it switches the decode off
 * while it draws, so that stage looks as before.
 */
export const displayDecode = { value: 1 };

const DECODE = /* glsl */ `
uniform float displayDecode;
vec3 displayToLinear(vec3 c) {
  c = max(c, vec3(0.0));
  return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c));
}
`;

/** Wrap a display-colour fragment shader so it is correct for every output. */
export function linearizeDisplayShader(fragment: string): string {
  if (fragment.includes("<colorspace_fragment>")) return fragment;
  const renamed = fragment.replace(/void\s+main\s*\(\s*(?:void)?\s*\)/, "void displayMain()");
  if (renamed === fragment) throw new Error("display shader has no main()");
  return `${renamed}
${DECODE}
void main() {
  displayMain();
  if (displayDecode > 0.5) gl_FragColor.rgb = displayToLinear(gl_FragColor.rgb);
  #include <colorspace_fragment>
}
`;
}

/** A ShaderMaterial whose fragment shader writes display colour. */
export function displayShader(
  parameters: THREE.ShaderMaterialParameters,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    ...parameters,
    uniforms: { ...parameters.uniforms, displayDecode },
    fragmentShader: linearizeDisplayShader(parameters.fragmentShader ?? ""),
  });
}
