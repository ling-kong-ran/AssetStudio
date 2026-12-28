// The player's shaders. bridges/vfx/godot, unity and unreal hold the same steps in their languages: change them together.
// All of them read the tables of one compiled effect from a single data texture.

export const DATA_WIDTH = 2048;

const data = /* glsl */ `
precision highp float;
precision highp int;
uniform highp sampler2D data;
vec4 texel(int i) { return texelFetch(data, ivec2(i % ${DATA_WIDTH}, i / ${DATA_WIDTH}), 0); }
vec4 lut(int base, int row, float x) {
  float f = clamp(x, 0., 1.) * 63.;
  int i = int(f);
  return mix(texel(base + row * 64 + i), texel(base + row * 64 + min(i + 1, 63)), f - float(i));
}
uniform int mapping;
uniform bool originalColor;
uniform vec3 sheet;
float heightChannel(vec4 pixel) { return originalColor ? pixel.a : pixel.b; }
// Inverse turn and translation: a positive offset moves the drawing towards increasing UV.
vec2 mapDirection(vec2 d, vec2 tiles, float a) {
  float c = cos(a), s = sin(a);
  return vec2(c * d.x + s * d.y, c * d.y - s * d.x) * tiles;
}
vec2 mapped(vec2 uv, vec4 tr, float a) { return mapDirection(uv - .5, tr.xy, a) + .5 - tr.zw; }
float insidePicture(vec2 uv, int mode) { return mode == 2 && any(greaterThan(abs(uv - .5), vec2(.5))) ? 0. : 1.; }
vec2 frameCorner(float i, vec2 grid) { return vec2(mod(i, grid.x), mod(floor(i / grid.x), grid.y)) / grid; }
vec3 turn(vec4 q, vec3 v) { return v + 2. * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
`;

// Reads one row at a moment between two frames and says whether it is visible.
const rowReader = /* glsl */ `
uniform int rowBase, rowCount, rowTexels, frameA, frameB;
uniform float fraction, entered, left, fade, bodyLength;
uniform bool wraps, body;
uniform highp sampler2D history;
uniform float historyStep;
uniform bool attached;

int rowAt(int frame, int i) { return rowBase + (frame * rowCount + i) * rowTexels; }
bool joined(float a, float b) { return b >= a || (wraps && b >= 0.); }
float ageBetween(float a, float b) {
  return b >= a ? mix(a, b, fraction) : wraps && b >= 0. ? min(1., a + fraction / bodyLength) : a;
}
// Particles born before a loop was entered or after it was left are not drawn; steady layers fade instead.
float presence(float life, float seconds) {
  if (life < 0.) return 0.;
  float age = life * seconds * 30.;
  if (!body) return age > entered + .5 || (left >= 0. && age < left) ? 0. : 1.;
  if (fade <= 0.) return 1.;
  return clamp(entered / fade, 0., 1.) * (left < 0. ? 1. : clamp(1. - left / fade, 0., 1.));
}
// Places a point of the effect in the world. What is left behind stays where the effect was at its birth.
void place(float seconds, inout vec3 p, inout vec3 n, inout float size) {
  vec4 at = modelMatrix[3], q = vec4(0., 0., 0., 1.);
  if (attached) {
    p = (modelMatrix * vec4(p, 1.)).xyz;
    n = mat3(modelMatrix) * n;
    size *= length(modelMatrix[0].xyz);
    return;
  }
  float f = clamp(seconds / historyStep, 0., 126.);
  int i = int(f);
  at = mix(texelFetch(history, ivec2(i, 0), 0), texelFetch(history, ivec2(i + 1, 0), 0), f - float(i));
  vec4 a = texelFetch(history, ivec2(i, 1), 0), b = texelFetch(history, ivec2(i + 1, 1), 0);
  q = normalize(mix(a, dot(a, b) < 0. ? -b : b, f - float(i)));
  p = at.xyz + turn(q, p * at.w);
  n = turn(q, n);
  size *= at.w;
}
`;

const instance = /* glsl */ `
uniform int facing, lutBase;
uniform ivec3 poses; // first texel, vertices per target, number of targets
uniform bool relief;
// Particles that start on a body: where in the scene each one did, and in which direction, two texels one after the other. The rows hold how
// they moved on from there.
uniform bool sown;
uniform highp sampler2D births;
uniform float smear;
vec3 birth(int i) { int wide = textureSize(births, 0).x; return texelFetch(births, ivec2(i % wide, i / wide), 0).xyz; }
uniform sampler2D mask;
float heightAt(vec2 uv, float life) {
  if (mapping > 0) uv = mapped(uv, lut(lutBase, 2, life), lut(lutBase, 3, life).x);
  if (insidePicture(uv, mapping) == 0.) return 0.;
  vec2 cell = vec2(uv.x, 1. - uv.y), grid = sheet.xy;
  if (mapping == 1) cell = fract(cell);
  if (grid.x * grid.y < 1.5) return heightChannel(textureLod(mask, cell, 0.));
  float at = life * sheet.z * grid.x * grid.y, i = floor(at);
  vec2 inset = 1. / vec2(textureSize(mask, 0));
  cell = clamp(cell / grid, inset, max(inset, 1. / grid - inset));
  return heightChannel(mix(textureLod(mask, frameCorner(i, grid) + cell, 0.),
                           textureLod(mask, frameCorner(i + 1., grid) + cell, 0.), at - i));
}
varying vec2 vUv;
varying float vLife, vAlong, vShow;
varying float vSeed;
varying float vSoft;
vec3 instancePoint, instanceNormal;
void readInstance(vec3 corner, vec3 cornerNormal, vec2 cornerUv) {
  int a = rowAt(frameA, gl_InstanceID), b = rowAt(frameB, gl_InstanceID);
  vec4 pa = texel(a), pb = texel(b), qa = texel(a + 1), qb = texel(b + 1), sa = texel(a + 2), sb = texel(b + 2);
  float f = joined(pa.w, pb.w) ? fraction : 0.;
  vec3 centre = mix(pa.xyz, pb.xyz, f), scale = mix(sa.xyz, sb.xyz, f);
  vec4 q = normalize(mix(qa, dot(qa, qb) < 0. ? -qb : qb, f));
  vLife = ageBetween(pa.w, pb.w);
  vShow = presence(vLife, sa.w);
  vUv = cornerUv;
  vAlong = cornerUv.y;
  vSeed = fract(float(gl_InstanceID) * .618034);
  vSoft = 0.;
  float size = 1., gone = 0.;
  vec3 from = vec3(0.), heading = vec3(0.);
  if (sown) {
    vec4 way = texel(a + 3);
    int one = int(way.y + .5) * 2;
    gone = mix(way.x, texel(b + 3).x, f);
    heading = birth(one + 1);
    // place() adds where the effect was; they are counted from where they started.
    vec3 origin = vec3(0.), skip = vec3(0.);
    place(vLife * sa.w, origin, skip, size);
    from = birth(one) + heading * gone * size - origin;
    size = 1.;
  }
  if (facing == 0) {
    if (poses.z > 0) {
      float key = clamp(lut(lutBase, 3, vLife).w, 0., float(poses.z));
      int lo = int(key), hi = min(lo + 1, poses.z);
      int i = poses.x + 2 * (max(0, lo - 1) * poses.y + gl_VertexID);
      int j = poses.x + 2 * ((hi - 1) * poses.y + gl_VertexID);
      corner = mix(lo == 0 ? corner : texel(i).xyz, texel(j).xyz, fract(key));
      cornerNormal = mix(lo == 0 ? cornerNormal : texel(i + 1).xyz, texel(j + 1).xyz, fract(key));
    }
    if (relief) corner.y += heightAt(cornerUv, vLife) * lut(lutBase, 0, vLife).a;
    instancePoint = centre + turn(q, corner * scale);
    instanceNormal = turn(q, cornerNormal / max(scale, vec3(1e-5)));
    place(vLife * sa.w, instancePoint, instanceNormal, size);
    instancePoint += from;
  } else {
    // The rows of a streak that started on a body have its speed instead of its turn.
    vec4 speed = mix(qa, qb, f);
    vec3 axis = sown && facing == 2 ? speed.xyz : turn(q, vec3(0., 1., 0.));
    float along = length(axis);
    place(vLife * sa.w, centre, axis, size);
    centre += from;
    if (sown && facing == 2) {
      axis = (along > 0. ? normalize(axis) * along : vec3(0.)) + heading * speed.w;
      scale.y += length(axis) * smear;
    }
    vec3 right = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]);
    vec3 up = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);
    vec3 back = vec3(viewMatrix[0][2], viewMatrix[1][2], viewMatrix[2][2]);
    vec2 c = corner.xy * scale.xy * size;
    if (facing == 1) {
      float s = 2. * q.z * q.w, k = 1. - 2. * q.z * q.z;
      c = vec2(k * c.x - s * c.y, s * c.x + k * c.y);
      vSoft = scale.x * size * .3;
    } else {
      // Seen from its end a streak is a dot, never less.
      vec3 toEye = isOrthographic ? back : normalize(cameraPosition - centre);
      axis = normalize(axis);
      vec3 flatAxis = axis - toEye * dot(axis, toEye);
      float seen = length(flatAxis);
      up = seen > 1e-3 ? flatAxis / seen : up;
      right = cross(up, toEye);
      c = corner.xy * vec2(scale.x, max(scale.x, scale.y * seen)) * size;
    }
    instancePoint = centre + right * c.x + up * c.y;
    instanceNormal = back;
  }
  if (vShow <= 0.) instancePoint = vec3(0., -1e6, 0.);
}
`;

// A layer on a body is the mesh of that body once more, with the bones and the shapes it has there: modelMatrix is that of the mesh.
const skinReader = /* glsl */ `
uniform int lutBase;
uniform mat4 effect; // the effect in the scene
uniform vec3 bodyPlace, restLow, restSize; // where the body is in the scene, and the box around it without a motion
uniform float standOff;
attribute vec3 rest, restNormal, away;
varying vec2 vUv;
varying vec3 vRest, vRestNormal;
varying float vLife, vAlong, vShow, vSeed, vSoft;
vec3 instancePoint, instanceNormal;
void readSkin() {
  int a = rowAt(frameA, gl_InstanceID), b = rowAt(frameB, gl_InstanceID);
  vec4 pa = texel(a), pb = texel(b), qa = texel(a + 1), qb = texel(b + 1), sa = texel(a + 2), sb = texel(b + 2);
  float f = joined(pa.w, pb.w) ? fraction : 0.;
  vec3 centre = mix(pa.xyz, pb.xyz, f), scale = mix(sa.xyz, sb.xyz, f);
  vec4 q = normalize(mix(qa, dot(qa, qb) < 0. ? -qb : qb, f));
  vLife = ageBetween(pa.w, pb.w);
  vShow = presence(vLife, sa.w);
  vSeed = fract(float(gl_InstanceID) * .618034);
  vSoft = 0.;
  // The picture covers the longest side once, from the middle; the height alone says how far along a place is.
  vRest = (rest - restLow - .5 * restSize) / max(max(restSize.x, restSize.y), restSize.z) + .5;
  vRestNormal = restNormal;
  vAlong = restSize.y > 0. ? (rest.y - restLow.y) / restSize.y : 0.;
  vUv = vRest.xy;
  vec3 transformed = position, objectNormal = normal, outward = away;
  #include <skinbase_vertex>
  #include <morphinstance_vertex>
  #include <morphnormal_vertex>
  #include <skinnormal_vertex>
  #include <morphtarget_vertex>
  #include <skinning_vertex>
#ifdef USE_SKINNING
  outward = (skinMatrix * vec4(outward, 0.)).xyz;
#endif
  mat3 upright = transpose(inverse(mat3(modelMatrix)));
  float whole = length(effect[0].xyz);
  mat3 axes = mat3(effect) / whole;
  // Moved, turned and enlarged about the place of the body, along the axes of the effect.
  vec3 from = ((modelMatrix * vec4(transformed, 1.)).xyz + normalize(upright * outward) * standOff * whole - bodyPlace) * axes;
  instancePoint = bodyPlace + axes * (centre * whole + turn(q, from * scale));
  instanceNormal = axes * turn(q, normalize(upright * objectNormal) * axes / max(scale, vec3(1e-5)));
  if (vShow <= 0.) instancePoint = vec3(0., -1e6, 0.);
}
`;

const stripReader = /* glsl */ `
uniform int lineBase, lineSets, lineStrips, linePoints, lineTexels, hold, facing, lutBase;
uniform bool trail;
uniform vec3 normalAxis;
uniform ivec2 held;
uniform vec2 heldStep;
uniform float chord, metres, tile;
attribute vec3 station; // strip, point, side
varying vec2 vUv;
varying float vLife, vAlong, vShow, vSeed, vSoft;
vec3 instancePoint, instanceNormal;
// Where an outside place was some seconds ago, and the way it had come by then.
vec4 outside(int row, float step, float ago) {
  float f = clamp(ago / step, 0., 126.);
  int i = int(f);
  return mix(texelFetch(history, ivec2(i, 2 + row), 0), texelFetch(history, ivec2(i + 1, 2 + row), 0), f - float(i));
}
int lineAt(int set, int point) { return lineBase + ((set * lineStrips + int(station.x)) * linePoints + point) * lineTexels; }
void readStrip() {
  int here = int(station.y);
  vec3 centre = vec3(0.), scale = vec3(1.);
  vec4 q = vec4(0., 0., 0., 1.);
  float seconds, f = 0., ago = 0., ago0 = 0., ago1 = 0.;
  int setA, setB;
  if (trail) {
    setA = frameA; setB = frameB;
    vec4 a = texel(lineAt(setA, here) + 1), b = texel(lineAt(setB, here) + 1);
    f = a.y >= 0. && joined(a.y, b.y) ? fraction : 0.;
    vLife = a.y >= 0. ? ageBetween(a.y, b.y) : -1.;
    seconds = a.z;
    ago = mix(a.w, b.w, f);
  } else {
    int a = rowAt(frameA, gl_InstanceID), b = rowAt(frameB, gl_InstanceID);
    vec4 pa = texel(a), pb = texel(b), qa = texel(a + 1), qb = texel(b + 1), sa = texel(a + 2), sb = texel(b + 2);
    float g = joined(pa.w, pb.w) ? fraction : 0.;
    centre = mix(pa.xyz, pb.xyz, g);
    scale = mix(sa.xyz, sb.xyz, g);
    q = normalize(mix(qa, dot(qa, qb) < 0. ? -qb : qb, g));
    vLife = ageBetween(pa.w, pb.w);
    seconds = sa.w;
    setA = setB = lineSets > 1 ? int(max(vLife, 0.) * bodyLength / float(hold)) % lineSets : 0;
  }
  vShow = presence(vLife, seconds);
  vec4 p = mix(texel(lineAt(setA, here)), texel(lineAt(setB, here)), f);
  // A wide ribbon takes its direction from as long a stretch of the line, so that its sides never cross.
  int next = here > 0 ? here - 1 : 1;
  int reach = clamp(int(p.w * .5 / max(distance(p.xyz, texel(lineAt(setA, next)).xyz), 1e-4)), 1, linePoints / 3);
  int before = max(here - reach, 0), after = min(here + reach, linePoints - 1);
  vec4 p0 = mix(texel(lineAt(setA, before)), texel(lineAt(setB, before)), f);
  vec4 p1 = mix(texel(lineAt(setA, after)), texel(lineAt(setB, after)), f);
  if (trail) {
    ago0 = mix(texel(lineAt(setA, before) + 1).w, texel(lineAt(setB, before) + 1).w, f);
    ago1 = mix(texel(lineAt(setA, after) + 1).w, texel(lineAt(setB, after) + 1).w, f);
  }
  vAlong = texel(lineAt(setA, here) + 1).x;
  float size = scale.x, width = p.w;
  vec3 at = centre + turn(q, p.xyz * scale), a0 = centre + turn(q, p0.xyz * scale), a1 = centre + turn(q, p1.xyz * scale);
  // Lines with a third texel carry their own width direction in it.
  bool standing = lineTexels > 2;
  vec4 section = standing ? mix(texel(lineAt(setA, here) + 2), texel(lineAt(setB, here) + 2), f) : vec4(turn(q, normalAxis), 0.);
  vec3 n = section.xyz;
  vec3 skip = n, gap = vec3(0.);
  float one = 1.;
  bool swept = trail && held.y >= 0;
  // How many pictures of the pattern lie before this point.
  float pictures = tile > 0. ? (standing ? section.w : vAlong * metres * scale.x) / tile : vAlong;
  if (held.x < 0) {
    // A point of a trail belongs to the place where the effect was that long ago.
    place(ago, at, n, size);
    place(ago0, a0, skip, one);
    place(ago1, a1, skip, one);
  } else if (trail) {
    // The way of an outside place, or of the line between two of them. The table only holds an offset from it.
    int other = swept ? held.y : held.x;
    float otherStep = swept ? heldStep.y : heldStep.x;
    vec4 b = outside(held.x, heldStep.x, ago), e = outside(other, otherStep, ago);
    vec3 origin = vec3(0.);
    place(ago, at, n, size);
    place(ago, origin, skip, one);
    at += mix(b.xyz, e.xyz, swept ? station.z : 0.) - origin;
    a0 = mix(outside(held.x, heldStep.x, ago0).xyz, outside(other, otherStep, ago0).xyz, .5);
    a1 = mix(outside(held.x, heldStep.x, ago1).xyz, outside(other, otherStep, ago1).xyz, .5);
    gap = e.xyz - b.xyz;
    if (tile > 0.) pictures = (b.w + e.w) * .5 / (tile * size);
  } else {
    // The line between two outside places: as wide as designed and as long as they are apart.
    vec3 from = outside(held.x, heldStep.x, 0.).xyz, way = outside(held.y, heldStep.y, 0.).xyz - from;
    float apart = length(way), whole = length(modelMatrix[0].xyz), pull = apart / chord;
    vec3 ahead = apart > 1e-5 ? way / apart : normalize(modelMatrix[2].xyz);
    vec3 across = cross(normalize(modelMatrix[1].xyz), ahead);
    across = length(across) > 1e-3 ? normalize(across) : normalize(modelMatrix[0].xyz);
    mat3 axes = mat3(across, cross(ahead, across), ahead);
    at = from + axes * (centre * whole + turn(q, p.xyz * scale) * pull);
    a0 = from + axes * (centre * whole + turn(q, p0.xyz * scale) * pull);
    a1 = from + axes * (centre * whole + turn(q, p1.xyz * scale) * pull);
    n = axes * n;
    size *= whole;
    if (tile > 0.) pictures *= pull / whole;
  }
  vec3 tangent = a1 - a0;
  vec3 toEye = isOrthographic ? vec3(viewMatrix[0][2], viewMatrix[1][2], viewMatrix[2][2]) : normalize(cameraPosition - at);
  vec3 side = swept ? gap : standing ? n : cross(tangent, facing == 0 ? n : toEye);
  float len = length(side);
  side = len > 1e-7 ? side / len : vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]);
  instancePoint = swept ? at : at + side * (station.z - .5) * width * size;
  // What always turns its width to the viewer is round.
  instanceNormal = standing || swept ? cross(side, tangent) : facing == 0 ? n : toEye * .3 + side * (station.z * 1.9 - .95);
#ifdef FOR_SHADOW
  // It does not shade itself: a lamp finds it half its width further back.
  if (!standing && !swept && facing != 0) instancePoint -= toEye * .5 * width * size;
#endif
  vUv = vec2(station.z, pictures);
  vSeed = fract(float(gl_InstanceID) * .618034 + station.x * .3819);
  vSoft = 0.;
  if (vShow <= 0.) instancePoint = vec3(0., -1e6, 0.);
}
`;

// What a surface shows: the pattern, the coverage after wearing away and uncovering, and the bare outline.
const surface = /* glsl */ `
uniform sampler2D mask, noise;
uniform sampler2D metalRough, detailNormal, occlusion;
uniform vec4 metalRoughU, metalRoughV, detailNormalU, detailNormalV, occlusionU, occlusionV;
uniform int lutBase, colorBy;
uniform vec4 noiseChannel;
uniform vec2 noiseScale, noiseFlow;
uniform float noiseAmount, noiseWarp, edge, rim, seconds, intensity, tile, bump;
uniform int responseChannel;
varying vec2 vUv;
varying float vLife, vAlong, vShow, vSeed;
#ifdef ON_BODY
varying vec3 vRest, vRestNormal;
// How the place on the picture changes from this pixel to the next. Not every side is looked at everywhere, so it is worked out before.
vec2 slopeX, slopeY;
#define SPOT vec3
#define HERE vRest
#else
#define SPOT vec2
#define HERE vUv
#endif
vec4 picture(vec2 uv, int mode) {
  // Slopes are taken before the ribbon is cut into pictures, or the step from one to the next would count as one.
#ifdef ON_BODY
  vec2 dx = slopeX, dy = slopeY;
#endif
  if (mode > 0) {
    vec4 tr = lut(lutBase, 2, vLife);
    float a = lut(lutBase, 3, vLife).x;
    uv = mapped(uv, tr, a);
#ifdef ON_BODY
    dx = mapDirection(dx, tr.xy, a);
    dy = mapDirection(dy, tr.xy, a);
#endif
  } else {
    uv.x = clamp(uv.x, 0., 1.);
    if (tile <= 0.) uv.y = clamp(uv.y, 0., 1.);
  }
  float show = insidePicture(uv, mode);
  vec2 cell = vec2(uv.x, 1. - uv.y);
#ifdef ON_BODY
  dx.y = -dx.y; dy.y = -dy.y;
#else
  vec2 dx = dFdx(cell), dy = dFdy(cell);
#endif
  if (mode == 1) cell = fract(cell);
  else if (mode == 0 && tile > 0.) cell.y = fract(cell.y);
  if (sheet.x * sheet.y < 1.5) return show * textureGrad(mask, cell, dx, dy);
  float at = vLife * sheet.z * sheet.x * sheet.y, i = floor(at);
  cell /= sheet.xy;
  dx /= sheet.xy;
  dy /= sheet.xy;
  // Stay one pixel inside the frame, and never let a step between frames count as a slope.
  vec2 inset = max(max(abs(dx), abs(dy)), 1. / vec2(textureSize(mask, 0)));
  cell = clamp(cell, inset, max(inset, 1. / sheet.xy - inset));
  vec2 a = frameCorner(i, sheet.xy), b = frameCorner(i + 1., sheet.xy);
  return show * mix(textureGrad(mask, a + cell, dx, dy), textureGrad(mask, b + cell, dx, dy), at - i);
}
// What the picture and the noise have at a place: what is drawn, the noise, and in which order it wears away and is uncovered.
vec4 seenAt(vec2 uv, float weight, inout vec3 pigment, out vec2 warped) {
  float n = 1.;
  vec2 bend = vec2(0.);
  if (noiseAmount + noiseWarp > 0.) {
    vec2 grain = noiseScale.x == 0. ? lut(lutBase, 3, vLife).yz : noiseScale;
    vec2 at = uv * grain - noiseFlow * seconds + vSeed * vec2(3.7, 5.3);
#ifdef ON_BODY
    vec2 dx = slopeX * grain, dy = slopeY * grain;
    n = dot(textureGrad(noise, at, dx, dy), noiseChannel);
    bend = vec2(textureGrad(noise, at * .5 + .37, dx * 1.41, dy * 1.41).r, textureGrad(noise, at.yx * .5 + .71, dx.yx * 1.41, dy.yx * 1.41).r);
#else
    n = dot(texture2D(noise, at), noiseChannel);
    bend = vec2(texture2D(noise, at * .5 + .37, 1.5).r, texture2D(noise, at.yx * .5 + .71, 1.5).r);
#endif
    // No farther than the grain of the noise, or the picture would fold over itself.
    bend = (bend - .5) * noiseWarp * min(vec2(1.), 1.2 / grain);
  }
  warped = uv + bend;
  vec4 m = picture(warped, mapping);
  if (originalColor) {
    pigment += weight * m.rgb;
    vec2 at = clamp(uv + bend, 0., 1.);
    float distanceFromCentre = min(1., length(at * 2. - 1.));
    return vec4(m.a, n, m.a, distanceFromCentre);
  }
#ifndef ON_BODY
  // Reveal is measured on the original shape, even when the main picture slides underneath it.
  if (mapping > 0 && tile <= 0.) m.g = picture(uv + bend, 0).g;
#endif
  // Alpha holds the faint part sixteen times finer: a strong glow would show the steps of red.
  return vec4(max(m.r, m.a / 16.), n, m.b, m.g);
}
vec2 materialUV(vec2 warped, vec4 rowU, vec4 rowV) {
  // Transform in glTF coordinates, then apply the layer's animated mapping in effect coordinates.
  vec3 base = vec3(warped.x, 1. - warped.y, 1.);
  vec2 cell = vec2(dot(base, rowU.xyz), dot(base, rowV.xyz));
  if (mapping > 0) {
    cell.y = 1. - cell.y;
    cell = mapped(cell, lut(lutBase, 2, vLife), lut(lutBase, 3, vLife).x);
    cell.y = 1. - cell.y;
  }
  return cell;
}
vec2 wrappedCell(vec2 cell, vec4 rowV) {
  return rowV.w > 0. ? fract(cell) : clamp(cell, 0., 1.);
}
vec2 materialFactors(vec2 warped) {
  if (metalRoughU.w == 0.) return vec2(1.);
  vec2 cell = materialUV(warped, metalRoughU, metalRoughV);
  return textureGrad(metalRough, wrappedCell(cell, metalRoughV), dFdx(cell), dFdy(cell)).gb;
}
float surfaceOcclusion(vec2 warped) {
  if (occlusionU.w == 0.) return 1.;
  vec2 cell = materialUV(warped, occlusionU, occlusionV);
  return mix(1., textureGrad(occlusion, wrappedCell(cell, occlusionV), dFdx(cell), dFdy(cell)).r, occlusionU.w);
}
vec3 surfaceNormal(vec3 n, vec3 at, vec2 warped) {
  float gain = detailNormalU.w;
  if (gain == 0.) return n;
  vec2 cell = materialUV(warped, detailNormalU, detailNormalV);
  vec2 dx = dFdx(cell), dy = dFdy(cell);
  vec3 px = dFdx(at), py = dFdy(at);
  vec3 delta = textureGrad(detailNormal, wrappedCell(cell, detailNormalV), dx, dy).rgb * 2. - 1.;
  // Derive the tangent and handedness from the deformed surface, before wrapping at seams.
  // glTF's +Y tangent points towards decreasing V. Project onto the bumped normal plane.
  vec3 t = px * dy.y - py * dx.y, b = px * dy.x - py * dx.x;
  t -= n * dot(n, t);
  vec3 other = cross(n, t);
  float area = sign(dx.x * dy.y - dx.y * dy.x), sense = sign(dot(other, b));
  float sq = dot(t, t);
  if (sq <= 0. || area == 0. || sense == 0.) return n;
  vec3 result = n * delta.z + (t * delta.x + other * (sense * delta.y)) * (area * gain * inversesqrt(sq));
  return dot(result, result) > 0. ? normalize(result) : n;
}
vec3 sampleSurface(SPOT spot, out vec3 pigment, out vec2 warped) {
  pigment = vec3(0.);
#ifdef ON_BODY
  // Laid on from three sides, each where the surface faces it, and going around the body the same way on all of them.
  vec3 n = normalize(vRestNormal), share = n * n, side = sign(n), dx = dFdx(vRest), dy = dFdy(vRest);
  share *= share;
  share = max(share / (share.x + share.y + share.z) - .02, 0.);
  share /= share.x + share.y + share.z;
  vec4 seen = vec4(0.);
  if (share.x > 0.) {
    vec2 way = vec2(-side.x, 1.);
    slopeX = dx.zy * way; slopeY = dy.zy * way;
    seen += share.x * seenAt((spot.zy - .5) * way + .5, share.x, pigment, warped);
  }
  if (share.y > 0.) {
    vec2 way = vec2(1., -side.y);
    slopeX = dx.xz * way; slopeY = dy.xz * way;
    seen += share.y * seenAt((spot.xz - .5) * way + .5, share.y, pigment, warped);
  }
  if (share.z > 0.) {
    vec2 way = vec2(side.z, 1.);
    slopeX = dx.xy * way; slopeY = dy.xy * way;
    seen += share.z * seenAt((spot.xy - .5) * way + .5, share.z, pigment, warped);
  }
  // Two patterns laid over each other lose contrast, and less of them would wear away or stay.
  seen.y = clamp(.5 + (seen.y - .5) / length(share), 0., 1.);
#else
  vec4 seen = seenAt(spot, 1., pigment, warped);
#endif
  pigment = originalColor ? pigment / max(seen.x, 1e-6) : vec3(1.);
  float drawn = seen.x, grain = seen.y;
  vec4 state = lut(lutBase, 1, vLife);
  float value = drawn * mix(1., grain, noiseAmount);
  float order = mix(seen.z, grain, noiseAmount);
  float worn = state.z * (1. + edge), open = state.w * (1. + edge);
#ifdef ON_BODY
  float reached = vAlong;
#else
  float reached = tile > 0. ? vAlong : seen.w;
#endif
  float cover = smoothstep(worn - edge, worn, order + 1e-4) * (1. - smoothstep(open - edge, open, reached));
  return vec3(value, cover, drawn);
}
vec3 sampleSurface(SPOT spot, out vec3 pigment) {
  vec2 unused;
  return sampleSurface(spot, pigment, unused);
}
vec3 pattern(SPOT spot) {
  vec3 unused;
  return sampleSurface(spot, unused);
}
float surfaceOpacity(float value) {
  return originalColor ? value : smoothstep(.25, .5, value);
}
// R is relative height, GBA are local roughness, metalness and emission multipliers.
vec4 materialResponse(float value, vec3 pigment) {
  if (responseChannel == 0) return vec4(value, 1., 1., 1.);
  float x = responseChannel == 1 ? value : responseChannel == 2 ? dot(pigment, vec3(.2126, .7152, .0722))
    : responseChannel == 3 ? pigment.r : responseChannel == 4 ? pigment.g : pigment.b;
  vec4 r = lut(lutBase, 4, x);
  if (r.x < 0.) r.x = value;
  return r;
}
float sampleHeight(SPOT spot) {
  vec3 pigment;
  vec3 p = sampleSurface(spot, pigment);
  return materialResponse(p.x, pigment).x;
}
vec3 bumped(vec3 n, vec3 at, float value) {
  if (bump == 0.) return n;
  vec2 high = bump * (vec2(sampleHeight(HERE + dFdx(HERE)), sampleHeight(HERE + dFdy(HERE))) - value);
  vec3 right = dFdx(at), up = dFdy(at), a = cross(up, n), b = cross(n, right);
  float size = dot(right, a);
  return normalize(abs(size) * n - sign(size) * (high.x * a + high.y * b));
}
vec3 paint(float value, float grazing) {
  float at = colorBy == 0 ? vLife : colorBy == 1 ? value : colorBy == 2 ? vAlong : colorBy == 3 ? vUv.x : clamp(grazing, 0., 1.);
  return lut(lutBase, 0, at).rgb;
}
`;

const depthFade = /* glsl */ `
uniform highp sampler2D sceneDepth;
uniform sampler2D scenePicture;
uniform bool depthClip;
uniform float cameraNear, cameraFar;
varying float vSoft;
varying float vViewZ;
float sceneZ() {
  float d = texelFetch(sceneDepth, ivec2(gl_FragCoord.xy), 0).r;
  return isOrthographic ? d * (cameraNear - cameraFar) - cameraNear
    : cameraNear * cameraFar / ((cameraFar - cameraNear) * d - cameraFar);
}
`;

const drawVertex = (reader: string, call: string) => /* glsl */ `
${data}${rowReader}${reader}
varying vec3 vWorld, vNormal;
varying float vViewZ, vReach;
void main() {
  ${call}
  vWorld = instancePoint;
  vNormal = instanceNormal;
  vec4 view = viewMatrix * vec4(instancePoint, 1.);
  vViewZ = view.z;
  // Share of the picture height that a tenth of a metre covers here.
  vReach = .05 * projectionMatrix[1][1] / (isOrthographic ? 1. : max(-view.z, .05));
  gl_Position = projectionMatrix * view;
}`;

export const instanceVertex = drawVertex(instance, "readInstance(position, normal, uv);");
export const stripVertex = drawVertex(stripReader, "readStrip();");
export const skinVertex = `#include <common>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
${drawVertex(skinReader, "readSkin();")}`;

/**
 * Instead of the picture a drawn layer can show what a graphics card does for it: the reads of textures behind every
 * pixel, as a share of this many. The layers add up. To work out a shape costs as much as to read a recording.
 */
export const READS = 8192;
const reads = `
uniform bool counting;
vec4 counted(float reads) { return vec4(vec3(reads / ${READS}.), 0.); }`;

export const drawFragment = /* glsl */ `
${data}${surface}${depthFade}${reads}
uniform int blend;
uniform bool curved;
varying vec3 vWorld, vNormal;
varying float vReach;
void main() {
  if (counting) {
    float extra = mapping == 0 ? 0. : 4. + (tile > 0. ? 0. : sheet.x * sheet.y < 1.5 ? 1. : 2.);
    gl_FragColor = counted(5. + extra); return;
  }
  vec3 pigment;
  vec3 p = sampleSurface(HERE, pigment);
  vec4 state = lut(lutBase, 1, vLife);
  float alpha = p.x * p.y * state.y * vShow;
  vec2 slope = vec2(dFdx(p.x), dFdy(p.x));
  vec3 right = dFdx(vWorld), up = dFdy(vWorld);
  if (vSoft > 0. && depthClip) alpha *= clamp((vViewZ - sceneZ()) / vSoft, 0., 1.);
  if (alpha <= .00002) discard;
  vec3 toEye = isOrthographic ? vec3(viewMatrix[0][2], viewMatrix[1][2], viewMatrix[2][2]) : normalize(cameraPosition - vWorld);
  vec3 n = normalize(vNormal);
  float away = 1. - abs(dot(n, toEye));
  float power = (state.x + rim * away * away * away) * intensity;
  if (blend == 3) {
    // The scene behind, moved by a share of the picture's height. Slopes of the pattern act like a lens, and so do
    // curved bodies where they turn away.
    if (!depthClip) discard;
    vec2 size = vec2(textureSize(scenePicture, 0));
    float steep = length(slope);
    vec2 way = steep > 1e-6 ? slope / steep : vec2(0.);
    // Metres of the surface that a pixel takes on the way up the pattern: seen from its side the surface has less room to move things.
    float pixel = max(length(right * way.x + up * way.y), 1e-6);
    // No farther than to the crest of the pattern, or what lies there would show on both sides of it.
    vec2 push = -way / size.y * min(.1 * alpha * power * min(1., .5 * steep / pixel) / pixel, max(0., 1. - p.x) / max(steep, 1e-6));
    // The last bit before the outline fades, or the body would show as a cut-out.
    if (curved) push += (viewMatrix * vec4(n, 0.)).xy * away * (1. - smoothstep(.65, 1., away)) * alpha * power * vReach;
    push = clamp(push, -.12, .12);
    vec2 at = gl_FragCoord.xy / size - vec2(push.x * size.y / size.x, push.y);
    float cover = min(1., alpha * 8.);
    gl_FragColor = vec4(texture2D(scenePicture, clamp(at, 0., 1.)).rgb * cover, cover);
    return;
  }
  gl_FragColor = vec4(pigment * paint(p.x * p.y, away) * power * alpha, blend == 0 ? 0. : alpha);
}`;

// Bodies lit by the scene use three's standard material; these pieces are put into it.
export type Lies = "instances" | "strips" | "skin";
const READERS = { instances: [instance, "readInstance(position, normal, uv);"], strips: [stripReader, "readStrip();"], skin: [skinReader, "readSkin();"] } as const;
export const litVertexHead = (lies: Lies) => `${data}${rowReader}${READERS[lies][0]}`;
export const litVertexCall = (lies: Lies) => READERS[lies][1];
export const litFragmentHead = `${data}${surface}`;
const behind = /* glsl */ `
uniform sampler2D scenePicture;
uniform mat4 projectionMatrix;
/** The scene behind something clear. \`n\` is its normal and \`toEye\` the way to the viewer, both in the axes of the camera, \`far\` the
 * distance from it. */
vec3 behind(vec3 n, vec3 toEye, float rough, float far) {
  vec2 size = vec2(textureSize(scenePicture, 0));
  float facing = abs(dot(n, toEye)), reach = .05 * projectionMatrix[1][1] / (isOrthographic ? 1. : max(far, .05));
  // Straight through the middle, and the more aside the more the surface turns away: by up to a tenth of a metre.
  vec2 at = gl_FragCoord.xy / size - clamp(n.xy * (1. - facing) * 2. * reach, -.12, .12) * vec2(size.y / size.x, 1.);
  vec3 seen = vec3(0.);
  float wide = rough * rough * reach, turn = 6.2831853 * fract(52.9829 * fract(dot(gl_FragCoord.xy, vec2(.06711056, .00583715))));
  for (int i = 0; i < 8; i++) {
    float angle = 2.39996323 * float(i) + turn;
    seen += texture2D(scenePicture, clamp(at + wide * sqrt((float(i) + .5) / 8.) * vec2(cos(angle) * size.y / size.x, sin(angle)), 0., 1.)).rgb;
  }
  return seen / 8.;
}`;
/** What comes through a clear body from the scene behind it. */
export const clearHead = /* glsl */ `${behind}
uniform bool curved;
uniform float clear;
vec3 through(vec3 n, vec3 toEye, vec3 stain, float rough, float far) {
  float facing = abs(dot(n, toEye));
  // The way through a body is longest in its middle.
  vec3 left = pow(max(stain, 1e-3), vec3(curved ? .4 + 1.6 * facing : 1.));
  return behind(n, toEye, rough, far) * left * (1. - (.04 + .96 * pow(1. - facing, 5.)) * (1. - rough));
}`;

export const volumeVertex = /* glsl */ `
${data}${rowReader}
varying vec3 eye, ray, metres, vKey, vLampBox, eyePlace, rayPlace;
varying float eyeDepth, rayDepth;
flat varying vec4 dose;
flat varying vec3 glow, smokeColor, lampColor;
flat varying float lampRange, show, seed;
flat varying mat3 boxTurn;
uniform vec3 keyDirection;
void main() {
  int a = rowAt(frameA, gl_InstanceID), b = rowAt(frameB, gl_InstanceID);
  vec4 pa = texel(a), pb = texel(b), qa = texel(a + 1), qb = texel(b + 1), sa = texel(a + 2), sb = texel(b + 2);
  bool both = joined(pa.w, pb.w);
  float f = both ? fraction : 0.;
  vec3 centre = mix(pa.xyz, pb.xyz, f), scale = mix(sa.xyz, sb.xyz, f);
  vec4 q = normalize(mix(qa, dot(qa, qb) < 0. ? -qb : qb, f));
  float life = ageBetween(pa.w, pb.w);
  show = presence(life, sa.w);
  dose = mix(texel(a + 3), texel(b + 3), f);
  vec4 smoke = mix(texel(a + 4), texel(b + 4), f), shine = mix(texel(a + 6), texel(b + 6), f);
  smokeColor = smoke.rgb;
  vec4 lamp = mix(texel(a + 5), texel(b + 5), f);
  lampColor = shine.rgb;
  glow = vec3(dose.y, smoke.w, shine.w);
  lampRange = lamp.w;
  seed = fract(float(gl_InstanceID) * .618034);
  mat3 r = mat3(turn(q, vec3(1., 0., 0.)), turn(q, vec3(0., 1., 0.)), turn(q, vec3(0., 0., 1.)));
  mat4 box = modelMatrix * mat4(vec4(r[0] * scale.x, 0.), vec4(r[1] * scale.y, 0.), vec4(r[2] * scale.z, 0.), vec4(centre, 1.));
  metres = vec3(length(box[0].xyz), length(box[1].xyz), length(box[2].xyz));
  mat4 localView = viewMatrix * box;
  mat4 viewToBox = inverse(localView);
  // From the eye (0) to the far side of the box (1), in box coordinates. The far side is drawn so that the gas stays
  // when the camera walks into it.
  vec3 corner = position;
  vec3 from = isOrthographic
    ? corner + viewToBox[2].xyz * 4. * max(metres.x, max(metres.y, metres.z)) : viewToBox[3].xyz;
  eye = from + .5;
  ray = corner - from;
  // Directions stay in metres so that a flat box does not bend the light.
  vKey = transpose(mat3(box[0].xyz / metres.x, box[1].xyz / metres.y, box[2].xyz / metres.z)) * normalize(keyDirection);
  boxTurn = mat3(viewMatrix) * mat3(box[0].xyz / metres.x, box[1].xyz / metres.y, box[2].xyz / metres.z);
  vLampBox = transpose(r) * (lamp.xyz - centre) * length(modelMatrix[0].xyz);
  eyePlace = (box * vec4(from, 1.)).xyz;
  rayPlace = (box * vec4(ray, 0.)).xyz;
  eyeDepth = (localView * vec4(from, 1.)).z;
  rayDepth = (localView * vec4(ray, 0.)).z;
  gl_Position = show > 0. && min(metres.x, min(metres.y, metres.z)) > 1e-4
    ? projectionMatrix * localView * vec4(corner, 1.) : vec4(2., 2., 2., 1.);
}`;

export const volumeFragment = /* glsl */ `
${data}
precision highp sampler3D;
#define KEY_VIEWS 3
varying vec3 eye, ray, metres, vKey, vLampBox, eyePlace, rayPlace;
varying float eyeDepth, rayDepth;
flat varying vec4 dose;
flat varying vec3 glow, smokeColor, lampColor;
flat varying float lampRange, show, seed;
uniform sampler3D gasA, gasB, lattice;
uniform float grainTurn, skin, gasMix, param, detail, detailScale, seconds, loopSeconds, intensity, cameraNear, cameraFar;
uniform int field, rampBase;
${reads}
uniform vec3 drift, keyColor, ambient;
uniform highp sampler2DShadow keyShadow;
uniform mat4 keyInto[KEY_VIEWS];
uniform vec4 keyTiles[KEY_VIEWS];
uniform int keyViews;
/** Share of the key that nothing solid of the scene keeps from this place: the smallest picture that has it says so. */
float keyAt(vec3 place) {
  for (int i = 0; i < KEY_VIEWS; i++) {
    if (i >= keyViews) break;
    vec3 at = (keyInto[i] * vec4(place, 1.)).xyz;
    if (max(abs(at.x - .5), abs(at.y - .5)) < .48) return textureLod(keyShadow, vec3(keyTiles[i].xy + at.xy * keyTiles[i].zw, clamp(at.z, 0., 1.)), 0.);
  }
  return 1.;
}
uniform highp sampler2D sceneDepth;
uniform bool depthClip;
${behind}
flat varying mat3 boxTurn;
const float SKIN = .3; // so much of a fluid makes a liquid's skin: thin sheets do not fill their voxels
// Four octaves, each carried along by the one before it, which draws lumps out into wisps.
vec4 swell(vec3 w) {
  vec4 a = texture(lattice, w) - .5;
  vec4 b = texture(lattice, w * 2.03 + .05 * a.xyz + .31) - .5;
  vec4 c = texture(lattice, w * 4.01 + .07 * b.xyz + .05 * a.yzx + .67) - .5;
  vec4 d = texture(lattice, w * 8.05 + .09 * c.xyz + .13) - .5;
  return a + .6 * b + .36 * c + .2 * d;
}
// In a loop the moving noise is blended with itself one turn earlier, so it closes at any speed.
vec4 turbulence(vec3 p) {
  // Gas that moves is drawn out along its way, the faster the longer.
  float speed = length(drift), drawn = .3 * speed / (1. + .3 * speed);
  vec3 way = speed > 0. ? drift / speed : vec3(0., 1., 0.);
  vec3 m = (p - .5) * metres;
  m -= way * dot(m, way) * drawn;
  vec3 w = m * detailScale / 34. + seed;
  vec3 move = drift * (1. - drawn) * detailScale / 34.;
  vec4 n = swell(w - move * seconds);
  if (loopSeconds <= 0. || speed == 0.) return n;
  float k = seconds / loopSeconds;
  return mix(n, swell(w - move * (seconds - loopSeconds)), k) / sqrt(k * k + (1. - k) * (1. - k));
}
// A column ends in tongues: over each spot of its base it reaches another height, which changes as the gas moves.
float tongues(vec3 p) {
  vec3 w = vec3((p.xz - .5) * metres.xz * detailScale * .55 / 34., 0.) + seed * 1.7;
  float rate = length(drift) * detailScale * .3 / 34.;
  float a = texture(lattice, w + vec3(0., 0., seconds * rate)).x - .5;
  if (loopSeconds > 0.) {
    float k = seconds / loopSeconds, b = texture(lattice, w + vec3(0., 0., (seconds - loopSeconds) * rate)).x - .5;
    a = mix(a, b, k) / sqrt(k * k + (1. - k) * (1. - k));
  }
  vec2 c = (p.xz - .5) * 2.;
  return 1. - detail * clamp(.42 - a * 1.3 + .3 * dot(c, c), 0., .85);
}
// How deep inside its shape a point of the box lies: 0 at the skin, 1 at the heart.
float depthIn(vec3 q, float reach) {
  vec3 c = (q - .5) * 2.;
  if (field == 1) {
    float r = length(c);
    return min(1. - r, param > 0. ? (r - param) / max(.05, 1. - param) * 2. + .15 : 1.);
  }
  if (field == 2) {
    float wide = mix(1., param, clamp(q.y, 0., 1.)) * .8;
    return min(1. - length(c.xz) / max(wide, .05), min((reach - q.y) * 1.1, q.y * 12. + .1));
  }
  if (field == 3) return min((1. - length(c.xz)) * 2.4, (1. - q.y) / param);
  return 1. - length(vec2((length(c.xz) - 1. + param * .5) / (param * .5), c.y));
}
// How far it is at least from a point of the box to the nearest gas, in box lengths. A recording keeps it beside the gas;
// detail displaces what is seen by a little more than its strength at most.
float emptyAround(vec3 p) {
  if (field == 0) return min(texture(gasA, p.xzy).a, texture(gasB, p.xzy).a) - detail * .16;
  return depthIn(p, 1.) > 0. ? 0. : 1e-6;
}
// Heat, smoke and baked shade at a point of the box.
vec3 gasAt(vec3 p, vec4 n, float reach) {
  vec3 q = p + n.xyz * detail * .15 * smoothstep(vec3(0.), vec3(.08), min(p, 1. - p));
  if (field == 0) {
    vec3 g = mix(texture(gasA, q.xzy).rgb, texture(gasB, q.xzy).rgb, gasMix);
    return vec3(g.rg * max(0., 1. + n.w * detail * .9), g.b);
  }
  // Noise tears the gas most at its skin, and never carries it out of its shape: the box must not show.
  // Downstream it has been torn for longer: solid where it comes from, ragged where it goes.
  float speed = length(drift);
  float down = speed > 0. ? clamp(dot((p - .5) * 2., drift / speed), -1., 1.) * min(1., speed * .5) : 0.;
  float d = depthIn(q, reach), torn = detail * (1. + .6 * down);
  float body = clamp(d * 1.6 + n.w * torn * 1.7 * (1.2 - d) - torn * .22, 0., 1.) * smoothstep(0., .16, depthIn(p, 1.));
  return vec3(body, body, 1.);
}
// What the skin of a fluid mirrors: the key light, the lamp of the layer and what is around. \`n\` is its normal, \`toEye\` the way to the
// viewer, both in metres of the box; \`key\` and \`lamp\` what arrives of the two.
vec3 mirrored(vec3 n, vec3 toEye, vec3 toKey, vec3 key, vec3 toLamp, vec3 lamp, out float share) {
  // At its outline a skin of voxels has no exact slope, so it never mirrors all of what comes.
  float facing = clamp(dot(n, toEye), .15, 1.), a = skin * skin, sharp = max(a * a, 4e-4);
  share = (.02 + .98 * pow(1. - facing, 5.)) * (1. - .7 * skin);
  vec3 back = reflect(-toEye, n), sum = ambient * mix(.6, 1.4, smoothstep(-.1 - skin, .1 + skin, back.y)) * share;
  for (int i = 0; i < 2; i++) {
    vec3 l = i == 0 ? toKey : toLamp, h = normalize(l + toEye);
    float nl = clamp(dot(n, l), 0., 1.), nh = clamp(dot(n, h), 0., 1.), lh = clamp(dot(l, h), 0., 1.), d = nh * nh * (sharp - 1.) + 1.;
    sum += (i == 0 ? key : lamp) * min(sharp / (d * d), 200.) * .25 / max(lh * lh, .1) * (.02 + .98 * pow(1. - lh, 5.)) * nl;
  }
  return sum;
}
void main() {
  vec3 way = mix(ray, vec3(1e-7), lessThan(abs(ray), vec3(1e-7)));
  vec3 t0 = -eye / way, t1 = (1. - eye) / way;
  vec3 lo = min(t0, t1), hi = max(t0, t1);
  float start = max(0., max(lo.x, max(lo.y, lo.z))), exit = min(hi.x, min(hi.y, hi.z));
  if (depthClip) {
    float d = texelFetch(sceneDepth, ivec2(gl_FragCoord.xy), 0).r;
    float z = isOrthographic ? d * (cameraNear - cameraFar) - cameraNear
      : cameraNear * cameraFar / ((cameraFar - cameraNear) * d - cameraFar);
    if (rayDepth < -1e-6) exit = min(exit, (z - eyeDepth) / rayDepth);
  }
  if (exit <= start) discard;
  float along = length(ray * metres) * (exit - start);
  float finest = min(metres.x, min(metres.y, metres.z));
  // The less light gas gives and takes on the way through, the fewer steps show it as well.
  float strength = finest * (dose.z * max(glow.r, max(glow.g, glow.b)) * intensity + .2 * dose.w);
  float count = clamp(ceil(along / finest * clamp(24. + 24. * strength, 24., 72.)), 8., 150.);
  float dt = (exit - start) / count, thickness = along / (exit - start);
  // Another beginning in every frame: what one leaves of a pattern the next one fills.
  float jitter = fract(52.9829 * fract(dot(gl_FragCoord.xy, vec2(.06711056, .00583715))) + (grainTurn + floor(seconds * 30. + .5)) * .618034);
  float clear = 1., before = 0., beforeAt = start;
  vec3 skinNormal = vec3(0.); // of the skin that is seen first
  float skinFar = 0.;
  vec3 light = vec3(0.);
  vec3 key = vKey / metres;
  // Each step is judged in its middle. Where the gas is so thick that one step would hide all behind it the step is
  // halved and taken again, or the offset of the first step would be seen as a pattern.
  float at = start, stride = dt * max(jitter, .05), stepLength = length(ray) * dt;
  bool within = false;
  float reads = 0., noise = loopSeconds > 0. && drift != vec3(0.) ? 8. : 4.;
  for (int i = 0; i < 220; i++) {
    if (at >= exit || clear < .008) break;
    stride = min(stride, exit - at);
    float middle = at + stride * .5;
    vec3 p = eye + ray * middle;
    float far = within ? 0. : emptyAround(p);
    if (!within) reads += field == 0 ? 2. : 1.;
    if (far > 0.) {
      at += stride + floor(far / stepLength) * dt;
      stride = dt;
      before = 0.;
      beforeAt = at;
      continue;
    }
    vec4 n = turbulence(p);
    reads += noise + 2. + (field == 2 ? noise / 4. : 0.);
    float reach = field == 2 ? tongues(p) : 1.;
    vec3 gas = gasAt(p, n, reach);
    float heat = clamp(gas.r, 0., 1.);
    float fire = dose.z * smoothstep(0., .8, heat), smoke = skin > 0. && gas.g < SKIN ? 0. : dose.w * gas.g;
    float total = fire + smoke;
    within = total >= .003;
    float depth = total * stride * thickness;
    if (depth > .2 && stride > dt * .04) { stride *= .5; continue; }
    at += stride;
    stride = i == 0 || depth < .01 ? dt : depth < .08 ? min(dt, stride * 2.) : stride;
    if (!within) {
      before = gas.g;
      beforeAt = middle;
      continue;
    }
    if (skin > 0. && before < SKIN && gas.g >= SKIN) {
      // Where the ray enters the fluid. The slope is taken over more than a voxel, or its cells would be seen.
      middle = mix(beforeAt, middle, (SKIN - before) / (gas.g - before));
      p = eye + ray * middle;
      vec3 e = vec3(.012 * finest) / metres;
      vec3 rise = vec3(gasAt(p + vec3(e.x, 0., 0.), n, reach).g - gasAt(p - vec3(e.x, 0., 0.), n, reach).g,
        gasAt(p + vec3(0., e.y, 0.), n, reach).g - gasAt(p - vec3(0., e.y, 0.), n, reach).g,
        gasAt(p + vec3(0., 0., e.z), n, reach).g - gasAt(p - vec3(0., 0., e.z), n, reach).g);
      reads += 12.;
      vec3 toEye = -normalize(ray * metres), toLamp = vLampBox - (p - .5) * metres;
      vec3 n2 = length(rise) > 1e-4 ? -normalize(rise) : toEye;
      float d2 = dot(toLamp, toLamp), window = clamp(1. - d2 * d2 / pow(max(lampRange, .01), 4.), 0., 1.), share;
      vec3 shine = mirrored(n2, toEye, normalize(vKey), keyColor * keyAt(eyePlace + rayPlace * middle) * gas.b,
        toLamp / max(sqrt(d2), 1e-3), lampColor * intensity / max(d2, .09) * window * window * .32, share);
      light += clear * shine;
      clear *= 1. - share;
      if (skinFar == 0.) {
        skinNormal = n2;
        skinFar = max(-eyeDepth - rayDepth * middle, .05);
      }
    }
    before = gas.g;
    beforeAt = middle;
    vec3 source = vec3(0.);
    if (fire > 0.) source += fire * lut(rampBase, 0, heat).rgb * glow * intensity * mix(.05, 1., heat * heat);
    if (smoke > 0.) {
      reads += any(greaterThan(lampColor, vec3(0.))) ? 8. : 4.;
      vec3 arrive = ambient;
      if (any(greaterThan(keyColor, vec3(0.)))) {
        float near = gasAt(p + key * .09 * finest, n, reach).g, beyond = gasAt(p + key * .28 * finest, n, reach).g;
        arrive += keyColor * keyAt(eyePlace + rayPlace * middle) * exp(-(near + 2. * beyond) * dose.w * .1 * finest) * mix(.35, 1., gas.b);
      }
      vec3 toLamp = vLampBox - (p - .5) * metres;
      // What shines is a body, not a point: gas beside it must not burn out in a bright ball.
      float body = max(.3, lampRange * .1);
      float d2 = dot(toLamp, toLamp) + body * body;
      float window = clamp(1. - d2 * d2 / pow(max(lampRange, .01), 4.), 0., 1.);
      if (window > 0. && any(greaterThan(lampColor, vec3(0.)))) {
        vec3 l = toLamp / sqrt(d2) / metres;
        float through = gasAt(p + l * .12 * finest, n, reach).g + gasAt(p + l * .3 * finest, n, reach).g;
        arrive += lampColor * intensity / d2 * window * window * .32 * mix(.12, 1., exp(-through * dose.w * .16 * finest));
      }
      source += smoke * smokeColor * arrive;
    }
    float kept = exp(-depth);
    light += clear * (1. - kept) * source / total;
    clear *= kept;
  }
  if (counting) { gl_FragColor = counted(reads); return; }
  if (skinFar > 0.) {
    light += clear * behind(boxTurn * skinNormal, boxTurn * -normalize(ray * metres), skin, skinFar);
    clear = 0.;
  }
  float cover = (1. - clear) * show;
  if (cover < .002) discard;
  gl_FragColor = vec4(light * show, cover);
}`;
