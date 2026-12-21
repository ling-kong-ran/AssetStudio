shader_type spatial;
render_mode unshaded, fog_disabled, __BLEND__, __CULL__, __DEPTH__;

uniform sampler2D thicknessMap : filter_linear, repeat_disable;
uniform float hasThickness;
uniform sampler2D atlas : source_color, filter_linear_mipmap, repeat_disable;
uniform sampler2D positions : filter_nearest, repeat_disable;
uniform sampler2D states : filter_nearest, repeat_disable;
uniform int row_count;
uniform int sample_id;
uniform vec4 leadAccent;
uniform vec4 echoAccent;
uniform vec4 accentColor;
uniform vec4 gesture;
uniform vec4 glaze;
uniform vec4 bodyProfile;
uniform vec4 elasticPose;
uniform vec4 stageLight;
uniform vec4 pulseCurve;
uniform vec4 pulseTarget;
uniform vec4 pulseAction;
uniform vec4 impulseA;
uniform vec4 impulseB;
uniform vec4 clockA;
uniform vec4 clockB;
uniform vec3 hue;
uniform vec3 ember;
uniform vec2 groundAxis;
uniform float anisotropy;
uniform float shaped;
uniform float drawIn;
uniform float phase;
uniform float time;
uniform float burst;
uniform float life;
uniform float looped;
uniform float luminous;
uniform vec4 output_tint = vec4(1.0);
uniform float marchSteps = 40.0;
uniform int rig;
uniform int mode;

varying vec2 st;
varying vec3 sphere;
varying vec4 attr;
varying vec3 location;
varying vec3 viewVector;
varying vec3 cameraPosition;

void vertex() {
  int w = textureSize(positions, 0).x;
  ivec2 xy = ivec2(VERTEX_ID%w, sample_id*row_count+VERTEX_ID/w);
  vec4 pos = texelFetch(positions,xy,0);
  VERTEX=pos.xyz;
  st=UV;
  attr=texelFetch(states,xy,0);
  attr.y*=pos.w;
  float a=st.x*6.283185;
  float b=(st.y-0.5)*3.141593;
  sphere=vec3(cos(a)*cos(b),sin(b),-sin(a)*cos(b));
  location=(MODEL_MATRIX*vec4(VERTEX,1.0)).xyz;
  cameraPosition=CAMERA_POSITION_WORLD;
  viewVector=(vec4(location-cameraPosition,0.0)*MODEL_MATRIX).xyz;
}

__FRAGMENT__
