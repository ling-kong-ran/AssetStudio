varying vec2 st;
varying vec4 attr;
varying vec3 location;
varying vec3 sphere;
varying vec3 viewVector;
uniform sampler2D atlas;
uniform sampler2D thicknessMap;
uniform float hasThickness;
uniform vec3 hue, ember;
uniform vec2 groundAxis;
uniform float anisotropy, drawIn, shaped;
uniform float phase, time, burst, life, looped, luminous;
uniform int rig;
uniform vec4 leadAccent, echoAccent, accentColor, gesture, glaze;
uniform vec4 stageLight;
uniform vec4 bodyProfile;
uniform vec4 elasticPose;
uniform vec4 pulseCurve, pulseTarget, pulseAction;
uniform vec4 impulseA, impulseB, clockA, clockB;
uniform float marchSteps;
uniform int mode;
float hash(vec2 p){vec3 q=fract(p.xyx*vec3(.1031,.103,.0973));q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
float noise(vec2 p) {
  vec2 i=floor(p); vec2 f=fract(p); f=f*f*(3.-2.*f);
  return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);
}
float sat(float x){return clamp(x,0.,1.);}
// Radius, travel and a trailing ember in hero UV coordinates. Only the
// existing medium is lit, so a gap between two prongs remains a gap.
vec2 travel(vec2 uv,float cycle) {
  float u=sat(cycle);
  vec2 a=mix(pulseCurve.xy,pulseCurve.zw,u);
  vec2 b=mix(pulseCurve.zw,pulseTarget.xy,u);
  vec2 center=mix(a,b,u);
  vec2 tangent=b-a;
  vec2 dir=tangent/max(.001,length(tangent));
  vec2 delta=(uv-center)/max(.019,pulseAction.z);
  float axial=dot(delta,dir);
  float offAxis=max(.0,dot(delta,delta)-axial*axial);
  float head=exp(-1.63*dot(delta,delta)-1.17*offAxis);
  float trail=exp(-3.18*offAxis-.169*axial*axial)*(1.-smoothstep(-.67,.02,axial));
  float gain=smoothstep(-.12,.067,cycle)*(1.-smoothstep(.926,1.27,cycle));
  return vec2(head,trail)*gain;
}
// Local frame along the three-dimensional spine. A pair of articulated
// shoulder and wrist joints rotates the wing mass with a delayed primary
// feather beat. Paws and petals travel along their own trajectories.
float localBeat(float stamp,vec4 times){
  return smoothstep(times.x-times.y,times.x,stamp)*(1.-smoothstep(times.x,times.x+times.z,stamp));
}
vec2 jointWeights(vec2 plane){
  vec2 source=.5+.57*plane;
  vec2 a=(source-leadAccent.xy)/(.10+.91*leadAccent.zw);
  vec2 b=(source-echoAccent.xy)/(.10+.91*echoAccent.zw);
  return exp(-1.23*vec2(dot(a,a),dot(b,b)));
}
// Half-width of the curved skin at a material coordinate. Each pad
// defines a moving ellipsoid. A smooth maximum joins the lobes without
// doubling the depth at their intersection or leaving a hard crease.
vec2 skinPads(vec2 plane){
  vec2 source=.5+.57*plane;
  vec2 d0=(source-leadAccent.xy)/(.045+1.31*leadAccent.zw);
  vec2 d1=(source-echoAccent.xy)/(.045+1.31*echoAccent.zw);
  return bodyProfile.xy*sqrt(max(vec2(.0),1.-vec2(dot(d0,d0),dot(d1,d1))));
}
float localSection(vec2 uv){
  return textureLod(thicknessMap,clamp(uv,.0,1.),.0).r;
}
float skinDepth(vec2 pads,float section){
  float blend=max(.0,.13-abs(pads.x-pads.y));
  float bulk=.321*max(.0,max(pads.x,pads.y)+blend*blend/.52-.0325);
  if(hasThickness<.5)return bulk;
  return bulk*(.21+.71*section)+section*(.134+.092*bodyProfile.x);
}
// Undo followPose in the same 3D material frame used by released
// fragments. The unchanged axial coordinate determines the wave phase
// exactly, including at the rebound. No iteration or screen reprojection.
vec3 unrollSection(vec3 samplePoint,float stamp){
  float azimuth=elasticPose.x*.01745329252;
  vec2 tangent=vec2(cos(azimuth),sin(azimuth));
  vec2 normal=vec2(-tangent.y,tangent.x);
  float along=dot(samplePoint.xy,tangent);
  float side=dot(samplePoint.xy,normal);
  float u=sat(.5+.73*along);
  float frameTime=stamp-elasticPose.y*u;
  float loadUp=smoothstep(.078,.187,frameTime)*(1.-smoothstep(.187,.307,frameTime));
  float drive=smoothstep(.285,.444,frameTime)-1.39*smoothstep(.444,.628,frameTime)+
    .39*smoothstep(.628,.81,frameTime);
  float tip=.17+.83*smoothstep(.015,.668,abs(along));
  float impulse=tip*(drive-.29*loadUp);
  float curl=elasticPose.w*impulse;
  float height=side-.194*elasticPose.z*impulse;
  float depth=samplePoint.z-.217*curl;
  float crossCoord=height*cos(curl)+depth*sin(curl);
  return vec3(samplePoint.xy+normal*(crossCoord-side),depth*cos(curl)-height*sin(curl));
}
vec3 volumeFrame(vec3 p, float stamp, float shapeKey) {
  if(elasticPose.y>.0 && looped<.5)p=unrollSection(p,stamp);
  float x=abs(p.x);
  float side=sign(p.x);
  float height=p.y;
  float lift=p.z;
  float curl=0.;
  float outer=0.;
  float joint=.074;
  float span=x-joint;
  vec2 petalPoint=vec2(0.);
  if(rig==1 && shapeKey>1.5){
    // Invert the articulated span segment by segment. The projected length
    // of each bone stays positive. The central head cannot be repeated on a
    // folded wing, even when the ray traverses the full envelope.
    float reachRoot=.136+.043*smoothstep(-.14,.39,height);
    float delay=.123*side-.43*height;
    float beat=6.283185*stamp;
    float lazy=looped>.5?1.:1.-.41*smoothstep(.58,.87,stamp);
    float sweep=looped>.5?cos(beat+delay-.53)*.66:
       cos(beat*1.48+delay-1.76)*.89+.054;
    float extension=looped>.5?1.:1.-.84*(1.-smoothstep(.036,.129,abs(stamp-.366)));
    float inner=clamp(gesture.x*lazy*extension*sweep,-.88,.91);
    float outerBeat=looped>.5?beat:beat*1.48;
    float tip=clamp(inner+gesture.x*lazy*(.14+.33*cos(outerBeat+delay-2.42)),-.98,1.14);
    if(bodyProfile.x+bodyProfile.y>0. && looped<.5){
      // The inside of a feather fan bears the downstroke first. Hold the
      // primary feathers out across impact, then release the wrist.
      float drive=smoothstep(.381,.555,stamp)*(1.-smoothstep(.576,.771,stamp));
      float wrist=smoothstep(.435,.606,stamp)*(1.-smoothstep(.651,.822,stamp));
      float cadence=smoothstep(.28,.354,stamp)*(1.-smoothstep(.506,.658,stamp));
      inner=mix(inner,.035+delay*.19-.58*drive,cadence);
      tip=mix(tip,.106+.13*delay-.61*wrist+.074*sin(5.7*height+beat),cadence);
    }
    float shoulder=max(0.,x-reachRoot);
    float elbow=.217*cos(inner);
    float bone0=min(shoulder,elbow)/cos(inner);
    float bone1=max(0.,shoulder-elbow)/cos(tip);
    float spanU=min(x,reachRoot)+bone0+bone1;
    float chord=.15*exp(-35.*spanU*spanU)*smoothstep(-.55,.16,height);
    float flutter=.069*sin(5.71*height+beat+1.09*side)*smoothstep(.15,.56,spanU);
    lift-=chord+flutter+bone0*sin(inner)+bone1*sin(tip);
    petalPoint=vec2(side*spanU,height);
  }else if (rig==1) {
    float beat=stamp*6.283185;
    float lazy=looped>.5?1.0:1.-.37*smoothstep(.46,.89,stamp);
    float delay=.16*side-.68*height;
    float flap=cos(beat*1.67+delay-1.92)*1.014+.049;
    if(looped>.5) flap=cos(beat+delay-.53)*.66;
    curl=gesture.x*lazy*flap*smoothstep(.03,.19,x);
    outer=gesture.x*lazy*(.145+.36*sin(beat*(looped>.5?1.:1.64)+delay+.24))*
      smoothstep(.26,.67,x);
    lift-=.147*exp(-40.*x*x)*smoothstep(-.55,.16,height)+
      .061*sin(5.71*height+beat+1.09*side)*smoothstep(.13,.53,x);
  }else if(rig==2 && pulseAction.z>.0){
    // A monotone jaw-to-neck map. The older paw offset could stretch a
    // narrow feature through the whole chest as the projection went flat.
    float leap=smoothstep(.09,.41,stamp)-.64*smoothstep(.47,.81,stamp);
    float paw=0.;
    for(int iter=0;iter<3;iter++){
      paw=smoothstep(.10,.56,-height)*smoothstep(.13,.42,x);
      height=p.y+paw*(.041+.059*leap+.029*side);
    }
    float spine=exp(-6.5*(x*x+(height-.086)*(height-.086)));
    lift-=spine*(.065+.119*leap)+paw*(.15*leap+.052*side)-.26*x*x;
  }else if (rig==2) {
    float surge=smoothstep(.1,.37,stamp)-.67*smoothstep(.45,.8,stamp);
    float paw=smoothstep(.06,.49,-height)*smoothstep(.1,.39,x);
    float spine=exp(-10.*(x*x+(height-.07)*(height-.07)));
    lift-=spine*(.08+.29*surge)+paw*(.31*surge+.13*side)-.11*x;
    height+=paw*(.09+.18*surge+.075*side);
    curl=-.43*smoothstep(.07,.61,x)*surge;
  }else if (rig==3) {
    float r=length(p.xy);
    float az=atan(height,p.x+.000001);
    float petal=sin(az*5.+.6*stamp+.48);
    float opened=smoothstep(.0,.38+.047*petal,stamp);
    float turn=.11+.07*petal+.93*(1.-opened)+.24*sin(az*3.+stamp*5.);
    float bend=smoothstep(.12,.56,r)*turn;
    float radial=(r-.088)*cos(bend)+lift*sin(bend)+.088;
    lift=lift*cos(bend)-(r-.088)*sin(bend)-.053*petal;
    petalPoint=p.xy*radial/max(.0001,r);
  }else if(rig==5){
    // Pulse first at the hood. The release moves down the trailing
    // bundle. Two fixed-point corrections invert the bounded displacement.
    float pulse=.121*sin(6.283185*(stamp-.12))-.337*exp(-380.*(stamp-.339)*(stamp-.339))+
      .151*exp(-216.*(stamp-.46)*(stamp-.46));
    float hood=0.;
    float tail=0.;
    float lag=stamp;
    for(int j=0;j<3;j++){
      hood=smoothstep(-.113,.214,height);
      tail=(1.-hood)*smoothstep(-.17,.69,-height);
      lag=stamp-.24*tail;
      height=(p.y+.052*exp(-104.*(lag-.396)*(lag-.396)))/(1.-.089*pulse);
    }
    float along=(p.x-.126*tail*sin(5.*height+6.283185*lag+1.28))/(1.+hood*pulse);
    float dome=max(0.,1.-3.13*(p.x-.042)*(p.x-.042));
    lift-=(.273-.26*pulse)*hood*dome+.176*tail*cos(7.*along+5.*height-6.283185*lag);
    petalPoint=vec2(along,height);
  }else if(rig==6 || rig==7){
    vec2 axis=pulseTarget.xy-pulseCurve.xy;
    float extent=length(axis);
    petalPoint=p.xy;
    if(extent>=.16){
      vec2 normal=vec2(-axis.y,axis.x)/extent;
      float q=sat(dot(.5+.57*p.xy-pulseCurve.xy,axis)/(extent*extent));
      float wave=(rig==7?8.2:5.6)*q-12.566371*stamp+1.12;
      float follow=smoothstep(.01,.8,q);
      float lag=stamp-.346-.23*q;
      float flex=exp(-95.*lag*lag);
      float bank=(rig==7?.26:.45)*sin(wave+.64)*(.27+.73*follow);
      float sway=(rig==7?.151:.093)*sin(wave)*(.24+.76*follow)+(.135*q-.067)*flex;
      float alto=(.071+.078*follow)*cos(wave)-.26*flex*(q-.64);
      float distanceToAxis=dot(p.xy,normal);
      float recovered=(distanceToAxis-sway)/cos(bank);
      petalPoint+=normal*(recovered-distanceToAxis);
      lift-=alto+recovered*sin(bank);
    }
  }else if(rig==4){
    curl=-.17*smoothstep(.1,.7,x);
    lift+=.18*x*x-.12*height*height;
  }else{
    lift+=.24*x*x-.085*cos(5.*height+3.*stamp);
  }
  float theta=curl+outer;
  float bend=span*cos(theta)+lift*sin(theta)+joint;
  lift=lift*cos(theta)-span*sin(theta)+.26*sin(outer);
  vec2 plane=(rig==3 || rig>=5 || (rig==1 && shapeKey>1.5))?petalPoint:vec2(side*bend,height);
  if(clockA.x>.0){
    // Recover the two soft anatomical joints in the undeformed tile,
    // then apply their depth. The same weights drive debris release.
    vec2 beat=vec2(localBeat(stamp,clockA),localBeat(stamp,clockB));
    vec2 dA=.47*(.10+.91*leadAccent.zw)*impulseA.xy;
    vec2 dB=.47*(.10+.91*echoAccent.zw)*impulseB.xy;
    vec2 raw=plane;
    for(int j=0;j<3;j++){
      vec2 limbs=jointWeights(plane)*beat;
      plane=raw-dA*limbs.x-dB*limbs.y;
    }
    lift-=dot(jointWeights(plane)*beat,vec2(impulseA.z,impulseB.z));
  }
  if(pulseTarget.w>0.){
    vec2 src=.5+.57*plane;
    vec2 bulb=(src-leadAccent.xy)/(.087+.81*leadAccent.zw);
    vec2 root=(src-echoAccent.xy)/(.115+.82*echoAccent.zw);
    float raised=.68*exp(-1.36*dot(bulb,bulb))+.32*exp(-1.37*dot(root,root));
    float mass=exp(-4.9*dot(plane,plane));
    lift-=pulseTarget.w*(.57*mass+.82*raised);
  }
  if(abs(bodyProfile.z)>.0001){
    vec2 reliefWeights=jointWeights(plane);
    lift-=.167*bodyProfile.z*(reliefWeights.y-reliefWeights.x);
  }
  return vec3(plane,lift);
}
void main() {
  float t=attr.x;
  float fade=attr.y*life;
  float seed=mode==0?hash(groundAxis)*17.:attr.z;
  float g=0.;
  vec3 color=vec3(0.);
  vec2 local=st*2.-1.;
  if(mode==10){
    // Integrate emission and transmittance through the turbulent volume.
    // The energy and gas cells drive fields along two different axes.
    vec3 axis=vec3(cos(attr.z),0.,sin(attr.z));
    vec3 along=vec3(axis.z,0.,-axis.x);
    float tilt=rig==1?.747:rig==3?.803:rig==5?.854:pulseTarget.w>.0?.69:.56;
    float upright=sqrt(1.-tilt*tilt);
    vec3 rise=vec3(0.,upright,0.)-tilt*axis;
    vec3 front=upright*axis+vec3(0.,tilt,0.);
    float ratio=rig==1?.93:rig==2?.89:.77;
    vec3 ray=normalize(vec3(dot(viewVector,along),attr.w*dot(viewVector,rise),
            dot(viewVector,front)/ratio));
    vec3 at=normalize(sphere);
    float span=max(0.,-2.*dot(ray,at));
    int maxSteps=int((marchSteps>.5?clamp(marchSteps,8.,40.):40.)+.5);
    float delta=span/float(maxSteps);
    vec3 plasma=vec3(0.);
    float transmission=1.;
    float stamp=looped>.5?.56+.21*sin(6.283*phase):t;
    float gust=looped>.5?.18*cos(6.283*phase):t;
    vec3 dye=hue/max(.125,max(hue.r,max(hue.g,hue.b)));
    float beat=looped>.5?phase:stamp;
    bool action=shaped>3.5 && looped<.5;
    bool keyed=clockA.x>.0 && looped<.5;
    float peak=looped>.5?0.:1.-smoothstep(.014,.076,abs(.366-stamp));
    if(action)peak=1.-smoothstep(.007,.044,abs(.366-stamp));
    float sustain=stageLight.x;
    float linger=sustain*smoothstep(.34,.37,stamp)*(1.-smoothstep(.397,.49,stamp));
    peak=max(peak,linger*.72);
    float decay=looped>.5?0.:smoothstep(.452,.97,stamp);
    // Integrate the luminous body and solve each sub-step crossing of the
    // moving medial surface. The interpolation removes contour terracing
    // even when the view grazes the thinner portions of a wing.
    vec3 previous=volumeFrame(at,beat,shaped);
    bool sculpt=bodyProfile.x+bodyProfile.y>.0;
    float previousRelief=.0;
    if(sculpt){
      float previousSection=hasThickness>.5?localSection(.5+.57*previous.xy):.0;
      previousRelief=skinDepth(skinPads(previous.xy),previousSection);
    }
    float skin=0.;
    vec3 first=vec3(0.);
    float backing=0.;
    float jitter=hash(floor(location.yz*537.+location.x*389.));
    for(int i=0;i<40;i++){
      if(i>=maxSteps)break;
      float march=(float(i)+.28+.44*jitter);
      vec3 p=at+ray*delta*march;
      float radius=dot(p,p);
      vec3 bone=volumeFrame(p,beat,shaped);
      // Model separate, moving ellipsoidal lobes beneath the painted
      // landmarks. Pull the reverse surface around their backs to keep a
      // readable mass when the camera looks along the medial plane.
      float loft=0.;
      vec2 centre=vec2(.5);
      float relief=.0;
      float section=.0;
      if(sculpt){
        vec2 pads=skinPads(bone.xy);
        if(hasThickness>.5)section=localSection(.5+.57*bone.xy);
        relief=skinDepth(pads,section);
        float body=pads.x;
        float wing=pads.y;
        loft=max(body,wing)+.14*min(body,wing);
        if(hasThickness>.5)loft=loft*(.18+.38*section)+.64*section;
        centre=mix(leadAccent.xy,echoAccent.xy,wing/max(.00001,wing+body));
      }
      float shear=.081*sin(5.1*bone.y+3.8*bone.z-5.*gust);
      vec2 eddy=vec2(bone.x+shear+bone.z*.34,bone.y-.38*gust);
      float a=noise(eddy*4.26+1.51*bone.z);
      float b=noise(eddy.yx*13.8+2.37*bone.z+a);
      float wisps=noise(eddy*28.+b+bone.z*6.);
      float detail=sat(.47*a+.33*b+.2*wisps);
      float perimeter=rig==1?abs(bone.x):rig==2?.5+.43*bone.y:length(bone.xy);
      float loose=smoothstep(.12,.87,perimeter+.18*(b-.5));
      float frontTime=.303+.135*loose;
      float surge=looped>.5?0.:1.-smoothstep(.0,.067,abs(stamp-frontTime));
      float outward=rig==5?sat(max(perimeter*.78,-bone.y*1.95)):sat(perimeter*1.23);
      float delay=.752+.134*gesture.w-(.137+.214*gesture.z)*outward;
      // A coherent crack front shared with scatterSpirit. Different primary
      // feathers (or neighbouring petals) separate a few frames apart.
      float angular=atan(bone.y,bone.x+.000001);
      float peelBand=sin(angular*9.+3.1*perimeter)+.48*sin(angular*15.-5.7*perimeter);
      float seam=glaze.w*(.061*peelBand+.041*bone.x);
      if(keyed){
        delay+=dot(jointWeights(bone.xy),vec2(clockA.w,clockB.w));
        seam*=smoothstep(.03,.42,perimeter);
      }
      if(elasticPose.y>.0){
        float axisAngle=elasticPose.x*.01745329252;
        float lagPosition=sat(.5+.73*dot(bone.xy,vec2(cos(axisAngle),sin(axisAngle))));
        delay+=.72*elasticPose.y*(lagPosition-.44);
      }
      float erosion=stamp-delay-seam+(.125-.066*glaze.w)*(a-.5)+.057*(b-.5)+.026*(wisps-.5);
      float tear=looped>.5?0.:smoothstep(-.143,.123,erosion);
      float melt=looped>.5?0.:1.-smoothstep(.016,.097,abs(erosion+.016));
      vec2 swirl=vec2(b-.5,wisps-.5)*(.093+.086*loose);
      vec2 flow=swirl*smoothstep(.001,.25,abs(bone.z))+vec2(a-.5,b-.5)*(.003+.115*tear);
      flow*=1.-.69*glaze.w*tear;
      flow.y-=.082*tear;
      flow+=glaze.w*tear*tear*vec2(.09*bone.y,-.102-.034*peelBand);
      flow.x+=.081*tear*shear-.14*decay*bone.y;
      if(keyed){
        // Break into patches along the local flow instead of stretching
        // radial bands through the centre of a departing silhouette.
        vec2 drift=vec2(.074*(a-.5)+.021*shear,-.066+.038*(b-.5));
        flow=mix(flow,drift+.51*swirl*smoothstep(.004,.18,abs(bone.z)),tear);
      }
      vec2 q=.5+.57*bone.xy+flow;
      if(action){
        // Compress each section towards the medial silhouette. A straight
        // extrusion of the same bright texel produces combs in side views.
        float falloff=smoothstep(.016,.187,abs(bone.z));
        float amount=falloff*(.16+.069*detail);
        vec2 focus=mix(vec2(.5),centre,smoothstep(.01,.39,loft));
        float flank=abs(bone.z)/max(.097,.089+.34*loft);
        q+=(amount+loft*.38*sat(flank*flank))*(q-focus)+.058*bone.z*vec2(1.-a,b-.5);
      }
      float limitQ=.5-max(abs(q.x-.5),abs(q.y-.5));
      float fray=action?smoothstep(.003,.045,limitQ):1.;
      vec3 heat=textureLod(atlas,vec2(.5)+.5*clamp(q,.012,.988),1.04).rgb*fray;
      float intensity=max(heat.r,max(heat.g,heat.b));
      vec3 soft=textureLod(atlas,vec2(.5)+.5*clamp(q,.054,.946),4.02).rgb*fray;
      float mass=max(soft.r,max(soft.g,soft.b));
      float depth=.052+.049*a+.145*sqrt(mass)+.021*wisps;
      depth*=rig==1?.64+.49*(1.-loose):1.07;
      if(action)depth*=.43+.56*smoothstep(.005,.21,mass);
      if(loft>.0){
        float filled=smoothstep(.004,.057,mass+.22*intensity);
        depth+=loft*(.27+.13*smoothstep(.03,.69,mass))*filled;
      }
      if(hasThickness>.5){
        // Thin veils retain wisps, not the density of the body next
        // to them. The half-space outside the silhouette stays open.
        depth=mix(depth*.52,relief+.037+.054*detail,.79);
      }
      float ridge=bone.z-.087*(a-.5)-.14*shear;
      float shape=1.-smoothstep(depth*.29,depth,abs(ridge));
      vec2 passage=vec2(.5+.46*bone.z+.18*bone.x,.5+.37*bone.y-.15*gust);
      vec3 vapor=textureLod(atlas,vec2(.5,0.)+.5*clamp(passage,.012,.988),1.35).rgb;
      float fog=max(vapor.r,max(vapor.g,vapor.b));
      float edge=smoothstep(.0,.14,1.-radius);
      float part=smoothstep(.005,.094,intensity+.047*mass)*shape;
      // Bright veins retain their identity after the soft membrane has eroded.
      if(looped<.5){
        float strength=smoothstep(.03,.41,intensity-.32*mass);
        erosion-=.098*glaze.w*strength;
        if(glaze.w>.0)melt=1.-smoothstep(.006,.051,abs(erosion+.028));
        tear=smoothstep(-.143,.123,erosion);
      }
      float combustion=smoothstep(.018,.287,detail+.16+.24*intensity-(.49+.41*loose)*tear);
      if(looped<.5)combustion*=1.-smoothstep(-.031,.073,erosion-.062*intensity);
      // A moving front gathers a few prominent ridges first. The full
      // mantle stays concealed until the end of the preparatory motion.
      float corona=0.;
      if(action){
        float build=rig==1?.67*abs(bone.x)+.26*(bone.y+.45):
          rig==3?.88*length(bone.xy):.52*(bone.y+.72)+.41*abs(bone.x);
        float wetting=.045+.221*sat(build)+.079*(detail-.52)-.036*sat(intensity);
        float progress=stamp-wetting;
        float ignition=smoothstep(-.059,.021,progress);
        corona=(1.-smoothstep(.003,.041,abs(progress)))*smoothstep(.013,.14,intensity);
        combustion*=ignition;
      }
      // Lift trailing ends free of any painted contact as the volume departs.
      if(rig==5)combustion*=smoothstep(-.82,-.69,-.106*smoothstep(.18,.38,stamp)+bone.y+.061*(b-.5));
      float spine=smoothstep(.052,.23,abs(bone.x));
      float bloomRay=smoothstep(-.12,.18,bone.y)*(1.-smoothstep(.08,.5,abs(bone.x)));
      float mask=rig==1?.24+.64*spine:rig==2?.19+.64*smoothstep(.18,.51,-bone.y):
        rig==3?.28+.65*bloomRay:.72;
      float flare=(.23*peak+.83*surge)*mask+.29*melt;
      float tintWeight=smoothstep(.19,.72,intensity);
      vec3 glint=mix(dye,vec3(.97,.98,1.),.46+.34*tintWeight);
      // Intersect both surfaces, in order along this ray. A thin or
      // unprofiled area still has exactly one material crossing.
      float nearSide=bone.z-relief;
      float prevSide=previous.z-previousRelief;
      float reverseSide=bone.z+relief;
      float prevReverse=previous.z+previousRelief;
      bool forwardHit=nearSide*prevSide<=0.;
      bool reverseHit=reverseSide*prevReverse<=0. && max(previousRelief,relief)>.001;
      if(forwardHit || reverseHit){
        bool rear=reverseHit && (!forwardHit || previous.z<.0);
        float crossing=rear?reverseSide:nearSide;
        float beforeCross=rear?prevReverse:prevSide;
        float correction=abs(crossing)/max(.000001,abs(beforeCross-crossing));
        vec2 uv0=.5+.57*mix(bone.xy,previous.xy,correction)+flow;
        float bulge=mix(relief,previousRelief,correction);
        if(sculpt){
          // Above the neutral layer use a surface-locked displacement.
          // A high-frequency displacement in ray space would stretch light
          // along the ray and smudge engravings at grazing incidence.
          vec2 localRipple=vec2(a-.5,b-.5)*(.003+.021*tear);
          vec2 registration=uv0-flow;
          float raised=smoothstep(.002,.045,bulge);
          uv0-=raised*(1.-tear)*(flow-localRipple);
          if(rear)uv0+=.55*bulge*(registration-centre)+vec2(.026,-.032)*bulge;
        }
        float limitUV=.5-max(abs(uv0.x-.5),abs(uv0.y-.5));
        float edgeAlpha=action?smoothstep(.003,.039,limitUV):1.;
        vec3 field=textureLod(atlas,vec2(.5)+.5*clamp(uv0,.006,.994),.32).rgb*edgeAlpha;
        float localMass=max(field.r,max(field.g,field.b));
        float core=smoothstep(.006,.082,localMass)*edge*combustion;
        if(rear)core*=smoothstep(.002,.034,bulge);
        float activation=.089+surge*.41*mask+peak*.13;
        vec3 ink=pow(max(field,vec3(.0)),vec3(1.13));
        float shield=rig==2?.49+.39*mask:rig==1?.66+.34*spine:rig==3?.69+.23*bloomRay:.84;
        vec3 pigment=ink*(1.10+.17*burst+activation*.83)*shield+dye*localMass*.016;
        float vein=smoothstep(.019,.41,localMass);
        pigment+=sqrt(field)*smoothstep(.19,.68,localMass)*(.089+peak*.083)*mask;
        pigment+=glint*flare*(.061+.53*vein+1.1*localMass)*(.48+.67*wisps);
        pigment+=dye*melt*.38*(.56+detail)*localMass;
        float warmPigment=smoothstep(.026,.147,min(field.r,field.g)-field.b);
        float accent=rig==3?bloomRay*warmPigment:0.;
        float pollen=looped>.5?.22:1.-smoothstep(.008,.089,abs(.311+.18*bone.y-stamp));
        pigment+=accent*pollen*(vec3(.79,1.,.21)*.56+field*2.16);
        pigment*=gesture.y*(.72+.28*smoothstep(.0,.38,stamp));
        // Image-local radiance stays on the material as its surface folds.
        vec2 controlA=(uv0-leadAccent.xy)/leadAccent.zw;
        vec2 controlB=(uv0-echoAccent.xy)/echoAccent.zw;
        float heatA=exp(-dot(controlA,controlA)*1.414);
        float heatB=exp(-dot(controlB,controlB)*1.414);
        float beatA=looped>.5?.69+.26*sin(phase*6.283):exp(-222.*(stamp-.332)*(stamp-.332));
        float beatB=looped>.5?.69+.26*sin(phase*6.283-.49):exp(-173.*(stamp-.404)*(stamp-.404));
        if(keyed){
          beatA=localBeat(stamp,clockA)*impulseA.w;
          beatB=localBeat(stamp,clockB)*impulseB.w;
        }
        pigment+=accentColor.rgb*accentColor.w*(heatA*(.14+beatA)+heatB*(.14+beatB))*
          (.48+.69*smoothstep(.01,.32,localMass))*1.53;
        // Preserve the dark gaps between the body and lower wings; keep
        // the second release of heat at the edges dimmer than the strike.
        if(rig==1){
          float lowerWing=smoothstep(.18,.53,-bone.y);
          float spineGlow=exp(-340.*bone.x*bone.x);
          float lateral=smoothstep(.014,.095,abs(bone.x))*(1.-smoothstep(.1,.23,abs(bone.x)));
          pigment*=1.-.44*lateral*lowerWing;
          pigment+=.13*dye*spineGlow*lowerWing*vein;
          pigment*=1.-.37*smoothstep(.39,.77,-bone.y);
        }
        pigment*=1.+.12*melt;
        // A larger density sample absorbs light under the ridges, preserving holes.
        float anchor=smoothstep(.012,.109,mass)*smoothstep(.002,.049,localMass+mass*.16);
        if(glaze.x>.0){
          // The sampled channels are in linear light. A dark oxide at sRGB
          // 16 is only .005 here. Bind its contour to filtered neighbours
          // and reconstruct the micro bevel without filling empty spaces.
          vec2 mid=.5+.5*clamp(uv0,.023,.977);
          vec3 diffX=textureLod(atlas,mid+vec2(.002,0.),2.1).rgb-textureLod(atlas,mid-vec2(.002,0.),2.1).rgb;
          vec3 diffY=textureLod(atlas,mid+vec2(0.,.002),2.1).rgb-textureLod(atlas,mid-vec2(0.,.002),2.1).rgb;
          vec3 weighting=vec3(.32,.48,.20);
          float slopeX=dot(diffX,weighting),slopeY=dot(diffY,weighting);
          vec3 normalB=normalize(vec3(-slopeX,-slopeY,.019+localMass*.23));
          if(sculpt && bulge>.0){
            vec2 radial=(uv0-centre)*1.754;
            float signFace=rear?-1.:1.;
            vec3 bodyN=normalize(vec3(radial,signFace*(.071+1.27*bulge)));
            if(hasThickness>.5){
              // The section gradient follows the actual anatomy. In a
              // concavity it reverses direction rather than bridging a gap.
              vec2 dxStep=vec2(.012,.0);
              vec2 dyStep=dxStep.yx;
              vec2 slope=vec2(localSection(uv0-dxStep)-localSection(uv0+dxStep),
                              localSection(uv0-dyStep)-localSection(uv0+dyStep));
              vec3 outlineN=normalize(vec3(slope*6.9,signFace));
              bodyN=normalize(.27*bodyN+.73*outlineN);
            }
            normalB.z*=signFace;
            normalB=normalize(normalB+bodyN*1.32*smoothstep(.0,.054,bulge));
            float polish=sat(dot(bodyN,normalize(vec3(-.41,.71,.59)-.33*ray)));
            pigment*=mix(1.,.58+.69*polish,smoothstep(.0,.09,bulge));
          }
          vec3 keyB=normalize(vec3(-.29+2.15*(stamp-.32),.57,.61)-.49*ray);
          float facet=pow(sat(dot(normalB,keyB)),17.);
          float shell=smoothstep(.0009,.0063,localMass+.014*mass)*smoothstep(.0011,.015,mass);
          float metal=smoothstep(.53,.93,glaze.x);
          anchor=max(anchor,shell*(.44+.56*metal));
          float base=shell*glaze.x*edge*combustion*(1.-.55*tear);
          float grazing=1.-sat(abs(dot(ray,normalB)));
          vec3 lustre=mix(vec3(.63,.75,.99),dye,.38);
          vec3 patina=lustre*(.008+.055*grazing*grazing+.22*facet)*(.22+.78*metal);
          if(stageLight.y>.0){
            // A grazing response from the pigment boundary. Use the same
            // bevel and relief in all views, never a screen-space outline.
            float rim=stageLight.y*shell*(1.-smoothstep(.027,.29,localMass));
            float reliefEdge=smoothstep(.004,.041,length(vec2(slopeX,slopeY)));
            float litSide=sat(.42+.74*dot(normalB,keyB));
            float bevel=reliefEdge*(.34+.66*litSide)*(.42+.58*wisps);
            vec3 rimColor=mix(dye,field/max(.021,localMass),.54);
            pigment+=rim*(.041*lustre+(.34*rimColor+.076*glint)*bevel);
            base=max(base,rim*edge*combustion*(.51+.29*reliefEdge));
          }
          core=max(core,base);
          pigment+=shell*glaze.x*(patina+.19*sqrt(max(field,vec3(.0)))*metal);
          pigment+=glaze.w*melt*shell*(.042*dye+.73*field)*(.44+.56*wisps);
        }
        core*=edgeAlpha;
        if(rear)anchor*=smoothstep(.002,.034,bulge);
        backing=max(backing,anchor*edge*combustion*(1.-.64*tear)*edgeAlpha);
        float inner=1.-smoothstep(.035,.44,length(bone.xy*vec2(1.4,.89)));
        float glare=max(pigment.r,max(pigment.g,pigment.b));
        pigment/=1.+glaze.y*inner*(.43+.53*max(.0,glare-.44));
        float crest=looped>.5?.31*surge:1.-smoothstep(.012,.068,abs(stamp-(.287+.148*loose)));
        float veins=smoothstep(.043,.59,localMass-.33*mass);
        pigment+=glaze.z*crest*loose*veins*(.51*dye+.29*field+.11*glint);
        if(pulseAction.w>.0){
          float clockTime=looped>.5?(.5-.5*cos(beat*6.283185)):stamp;
          float runPhase=(clockTime-pulseAction.x)/max(.08,pulseAction.y);
          vec2 track=travel(uv0,runPhase);
          if(pulseTarget.z>.001){
            vec2 twin=travel(vec2(1.-uv0.x,uv0.y),runPhase-.123);
            track=max(track,pulseTarget.z*twin);
          }
          vec3 traceTint=mix(dye,accentColor.rgb,.77);
          float filament=smoothstep(.001,.114,localMass)*(.41+.59*vein);
          float conductor=filament*(.72+.41*wisps+.19*max(0.,a-.5));
          vec3 arcHot=mix(traceTint,vec3(.98,.99,1.),.23*track.x*conductor);
          pigment+=pulseAction.w*conductor*(2.39*arcHot*track.x+.69*traceTint*traceTint*track.y);
          // Keep the original colour of bright cells through a passing flare.
          float cap=max(pigment.r,max(pigment.g,pigment.b));
          pigment/=1.+.39*max(0.,cap-.84);
        }
        if(action){
          float veins2=smoothstep(.009,.26,localMass-.31*mass);
          float shimmer=veins2*(.47+.53*wisps);
          float force=max(burst*peak,.42*linger);
          vec3 sparkHue=mix(accentColor.rgb,glint,.41+.36*vein);
          pigment*=.79+.17*smoothstep(.09,.3,stamp)+.27*force;
          pigment+=sparkHue*shimmer*(.38*corona+.73*force);
          pigment+=dye*corona*(.071+.23*veins2);
          pigment*=1.-.18*smoothstep(.43,.62,stamp);
          if(keyed){
            float silhouette=smoothstep(.009,.18,localMass);
            float dark=1.-smoothstep(.043,.52,localMass);
            vec3 sourceTint=field/max(.009,localMass);
            pigment=mix(pigment,pigment*(.12+.88*sourceTint),.41*silhouette);
            pigment*=1.-glaze.x*(.47*dark+.096*peak);
          }
        }
        first+=pigment*core*(1.-skin);
        skin+=core*(1.-skin);
      }
      previous=bone;
      previousRelief=relief;
      float turbulence=smoothstep(.22,.74,detail+.29*wisps);
      float rho=part*(.73+3.49*intensity)*turbulence+fog*detail*(.061+tear*.32);
      float shellDepth=abs(ridge)/max(.018,depth);
      float shellVolume=loft*exp(-16.*(shellDepth-.71)*(shellDepth-.71));
      float depthOcclusion=smoothstep(.002,.057,intensity+.24*mass);
      rho+=(loft*shape*.63+shellVolume*1.37)*depthOcclusion;
      if(sculpt){
        // Fall back to softer subsurface scattering between skins.
        // A column of the same luminous texel looks like a straight wick.
        float inset=abs(abs(bone.z)-relief);
        float veil=smoothstep(.014,.091,inset);
        rho*=1.-.58*veil;
        if(hasThickness>.5)rho*=.54+.58*section;
        heat=mix(heat,soft,.79*veil);
        intensity=max(heat.r,max(heat.g,heat.b));
      }
      float energy=1.-exp(-rho*edge*combustion*delta*2.94);
      vec3 fuel=heat*(.91+.29*b+.17*burst+.47*peak)*(.69+.31*mask)+.051*dye*intensity;
      float flash=pow(intensity,3.)*(.22+.75*b)*mask;
      vec3 glow=fuel+flash*vec3(.32,.26,.17)+vapor*.097+.16*soft;
      glow+=glint*flare*(.31*mass+.77*intensity)+dye*vapor*.59*melt;
      if(loft>.0){
        float rimView=smoothstep(.29,.9,1.-abs(ray.z));
        float lightSide=sat(.51+.34*bone.y-.23*bone.x+.32*ridge/max(.04,depth));
        float facing=pow(sat(.62+.32*lightSide+.28*wisps),3.);
        vec3 enamel=heat*(.39+1.13*lightSide)+soft*.27;
        enamel+=shellVolume*rimView*(.14*dye+.53*heat+.11*glint)*facing;
        glow=mix(glow,enamel,sat(.71*loft+.53*shellVolume));
      }
      plasma+=energy*transmission*glow*gesture.y;
      transmission*=1.-energy;
    }
    float side=smoothstep(.11,.67,abs(ray.z));
    float frontSkin=skin*(1.-(.59-.41*gesture.w)*decay)*(.61+.39*side);
    g=max(frontSkin,(1.-transmission)*mix(.93,.47,side));
    color=mix(plasma/max(.001,1.-transmission),first/max(.001,skin),frontSkin*.94);
    // Weakly emissive smoke has little extinction. Preserve radiance with
    // straight-alpha blending without laying opaque black on a pale scene.
    float radiance=max(color.r,max(color.g,color.b));
    float extinction=.21+.79*smoothstep(.011,.26,radiance);
    g*=extinction;
    float cover=smoothstep(.08,.95,glaze.x)*backing*(1.-g);
    cover=max(cover,stageLight.y*smoothstep(.018,.68,backing)*(1.-g)*(.51+.39*decay));
    vec3 umber=mix(.012*dye,.049*color,.46);
    color=(color*g/extinction+cover*mix(umber,color,.67*glaze.x))/max(.00001,g+cover);
    g+=cover;
    if(action){
      // Compress the emissive shoulder before the shared bloom pass.
      // Anchor the channels to a common maximum to retain hue and local
      // contrast in a hot wave, independent of the scene background.
      float topEnergy=max(color.r,max(color.g,color.b));
      float above=max(.0,topEnergy-.44);
      float shoulder=.44+above/(1.+.93*above);
      float roll=min(1.,shoulder/max(.0001,topEnergy));
      color*=roll*(.94+.06*peak);
      color=mix(color*color/max(.018,max(color.r,max(color.g,color.b))),color,keyed?.62+.13*peak:.8+.17*peak);
      if(keyed){
        float value=max(color.r,max(color.g,color.b));
        color*=mix(.89,.74,smoothstep(.36,.97,value))+.17*smoothstep(.77,.99,value);
        if(sustain>.0){
          // Separate the last hot ridges from the fading tissue without
          // bleaching the crest or dissolving to a uniform grey.
          float fine=smoothstep(.23,.76,value);
          float cold=smoothstep(.026,.18,value)*(1.-fine);
          color*=1.-.13*peak*fine+.19*linger*cold+.22*stageLight.y*decay*fine;
          g=max(g,backing*(.24+.44*stageLight.y)*smoothstep(.23,.58,stamp));
        }
      }
    }
  }else if(mode==9){
    // Turbulent internal temperature changes the apparent thickness of the
    // crust. Its silhouette and specular response come from the actual jet.
    vec3 n=normalize(cross(dFdx(location),dFdy(location)));
    vec3 eye=normalize(cameraPosition-location);
    n*=sign(dot(n,eye));
    float grazing=pow(1.-sat(dot(n,eye)),2.5);
    float drift=looped>.5?sin(phase*6.283):t;
    float x=sin(st.x*6.283+seed);
    float z=cos(st.x*6.283+seed);
    vec2 q=vec2(x+.37*z,st.y-drift*.54);
    float broad=noise(q*vec2(2.5,5.)+seed);
    float grain=noise(q*vec2(7.,21.)+.9*broad+seed);
    float detail=noise(q*vec2(21.,77.)+.68*grain+seed);
    vec2 uv=vec2(.51+.28*x,.38+.26*z+.23*st.y);
    uv+=.071*vec2(broad-.4,grain-.43);
    vec3 reaction=texture2D(atlas,.5*(vec2(1.)+uv)).rgb;
    vec3 inclusions=texture2D(atlas,.5*(vec2(.0,1.)+vec2(.13+.47*st.y,.5+.29*z))).rgb;
    float field=max(reaction.r,max(reaction.g,reaction.b));
    float light=sat(dot(n,normalize(vec3(-.4,.84,.41))));
    float spec=pow(sat(dot(normalize(eye+vec3(-.38,.64,.38)),n)),12.);
    float bubbles=smoothstep(.59,.88,grain*.63+detail*.37);
    float current=sat(.19*field+.2*light+.24*broad+.17*grain+.21*detail+
      .24*(1.-st.y)+.17*grazing+.16*burst-.38*t);
    float heat=smoothstep(.46,.77,current);
    float seam=pow(sat(1.-abs(current-.59)*9.),3.);
    vec3 dye=hue/max(.05,max(hue.r,max(hue.g,hue.b)));
    vec3 rock=dye*dye*(.008+.054*grain)+vec3(.004,.004,.006);
    vec3 hot=mix(dye*dye*.39,dye*1.38,heat)+.38*inclusions+.3*reaction;
    float frost=noise(q*vec2(3.8,11.)+seed+grain*.61);
    float shell=smoothstep(.45,.68,.26*grain+.54*frost+.2*detail+.18*t-.23*field);
    float cracks=smoothstep(.67,.91,field+.31*detail+.12*light);
    float activeHeat=sat((1.-shell)*(1.43-.69*t)+cracks-.07);
    vec3 stream=mix(1.31*dye*dye,2.28*dye,smoothstep(.53,.82,current));
    color=mix(rock*1.48+light*.021,mix(stream,hot,.49),activeHeat);
    color=mix(color,rock*.18,bubbles*(.31+.61*t));
    color+=seam*(.4+.61*grain)*dye+.078*spec+.26*grazing*(.35+grain)*dye;
    color+=1.49*vec3(.99,.77,.28)*smoothstep(.62,.89,current)*activeHeat;
    color+=.48*cracks*dye+.19*grazing*field;
    color+=.13*inclusions*light;
    g=(.94+.06*field)*smoothstep(.008,.058,location.y+.012);
  }else if(mode==3){
    // Integrate an advected medium with nested rolls and a hollow core.
    // Intersect in the local ellipsoid, with a soft cutoff at the floor.
    bool layers=attr.w<0.;
    bool streak=attr.w< -2.;
    vec3 ray=normalize(viewVector/vec3(1.,abs(attr.w),1.));
    if(streak){
      vec2 axis=vec2(cos(attr.z),sin(attr.z));
      ray=normalize(vec3(dot(viewVector.xz,axis),viewVector.y/max(.045,-attr.w-2.),
                          dot(viewVector.xz,vec2(-axis.y,axis.x))/.274));
    }
    vec3 surface=normalize(sphere);
    float len=max(0.,-2.*dot(ray,surface));
    vec3 front=surface+.5*len*ray;
    float sunset=1.-smoothstep(.01,.57,location.y);
    vec3 warm=ember*sunset*(.17+burst*.56)*(.63-.51*t);
    float drift=looped>.5?sin(phase*6.283):t;
    float cloud=0.,shine=0.;
    vec3 smoke=vec3(0.);
    float dither=hash(floor((location.xz+.49*location.y)*379.));
    vec3 mistTint=hue/max(.069,max(hue.r,max(hue.g,hue.b)));
    for(int i=0;i<11;i++){
      float f=(float(i)+.34+.32*dither)/11.-.5;
      vec3 p=front+ray*len*f;
      float edge=1.-dot(p,p);
      vec2 wind=vec2(p.x+.29*p.z,.67*p.y-.49*p.z-.56*drift);
      float lift=noise(p.zx*4.31-.46*p.y+seed-vec2(.11,.62)*drift);
      wind.y+=(lift-.5)*.35;
      float swirl=1.4*exp(-3.1*dot(wind,wind))-.7*p.z;
      vec2 curl=vec2(dot(wind,vec2(cos(swirl),sin(swirl))),
                     dot(wind,vec2(-sin(swirl),cos(swirl))));
      if(stageLight.w>.0){
        float wake=sin(4.72*p.y+1.6*p.z-6.3*drift+.41*seed);
        curl.x+=stageLight.w*(.24*wake+.16*sin(5.2*wind.y+drift*4.6+lift));
        curl.y-=stageLight.w*(.73*drift+.19*lift);
        if(bodyProfile.w>.02 && abs(attr.w)>.39){
          float arc=bodyProfile.w*sin(2.93*p.y+seed*1.4-4.*drift);
          curl.x+=.23*arc;
          curl.y-=bodyProfile.w*.76*drift;
          curl*=vec2(1.+.38*bodyProfile.w,1.-.42*bodyProfile.w);
        }
      }
      float a=noise(curl*2.14+seed);
      float b=noise(4.76*vec2(p.x+.41*p.z,p.z-p.y*.63)+seed+a*1.61);
      float c=noise(11.4*curl-b*1.51+seed);
      float d=noise(24.6*(curl+.16*p.z)+c+seed);
      float density=.32*a+.26*b+.18*c+.09*d+.15*lift;
      vec2 uv=.5+vec2(.39,.36)*curl+.16*p.z+.29*vec2(b-.5,a-.5);
      vec3 gas=textureLod(atlas,.5*(vec2(1.,0.)+clamp(uv,.018,.982)),1.63).rgb;
      float powder=max(gas.r,max(gas.g,gas.b));
      float broad=smoothstep(.21,.69,edge+.74*(density-.5));
      float vein=abs(p.y+.24*sin(5.*p.x-2.71*drift+seed)+.15*p.z+.71*(b-.5));
      float lace=exp(-11.2*vein*vein)*(.67+.39*powder);
      float air=smoothstep(.41,.78,density+.39*powder+.23*lace);
      float thread=smoothstep(.38,.58,c*.42+.58*d+.16*powder);
      float rho=broad*air*air*(.38+thread*.86+.59*lace);
      if(layers){
        float cell=noise(3.7*wind+5.6*curl+seed-2.4*drift+.58*lift);
        float strand=1.-smoothstep(.031,.174,abs(density-.531+.27*(cell-.5)));
        rho*=.26+1.47*strand+.35*thread;
      }
      if(stageLight.w>.0){
        // Separate advected lobes with open pockets of air. This keeps the
        // ground from becoming a repeating field of pale, parallel streaks.
        float convect=sin(8.1*curl.x+2.9*curl.y+3.7*c+1.06*seed-2.1*drift);
        float streamer=smoothstep(.25,.86,convect+.54*(b-.5)+.43*powder);
        rho*=mix(1.,.11+1.32*streamer,stageLight.w);
      }
      float absorb=(1.-exp(-rho*len*.39))*(1.-cloud);
      cloud+=absorb;
      smoke+=gas*absorb;
      shine+=absorb*sat(.37+.32*p.y-.21*p.x+.71*(a-.5)+.31*c+.19*lace);
    }
    color=mix(vec3(.012,.013,.019)+.016*hue,vec3(.056,.057,.074)+.21*hue,sat(shine/(cloud+.001)));
    color+=smoke*.27/(cloud+.09)+warm*(.47+.34*shine)+mistTint*(.056*shine+.062*cloud);
    if(layers){
      float curls=noise(front.xz*7.23+seed+front.y*2.19+.72*drift);
      color*=.37+.48*curls+.29*shine;
      color+=mistTint*.28*(1.-cloud)*smoke;
    }else color*=.58+.78*noise(front.xz*4.19+seed+front.y*.76);
    g=cloud*smoothstep(.0,.081,location.y)*(1.-.41*t)*(shaped>.5?.72:1.);
    if(streak){
      float fold=noise(front.xz*vec2(5.6,9.3)+vec2(seed,drift));
      float spray=smoothstep(.25,.84,fold+.26*shine+.15*cloud);
      g*=.34+1.14*spray;
      color+=mistTint*(.063+.21*shine)*spray;
    }
  }else if(mode==4){
    // Two intersecting streaks sample a tapered incandescent core, with soft hot falloff.
    float d=abs(local.x);
    g=(.77*exp(-57.*d*d)+.45*exp(-7.*d*d))*
      smoothstep(0.,.68,st.y)*(1.-smoothstep(.77,1.,st.y));
    color=(hue*(3.8-2.4*t)+vec3(.76,.59,.37)*luminous*(1.-t)*g)*1.85;
    if(attr.w< -2.5){
      // Fine residual shards retain the source pigment. Mesh coordinates
      // supply the folded profile and local.x places the central quill.
      float tag=floor(-attr.w);
      vec2 sampleUV=vec2(attr.z,fract(-attr.w));
      vec3 sourceInk=textureLod(atlas,vec2(.5)+.5*clamp(sampleUV,.007,.993),.71).rgb;
      float fiber=noise(vec2(local.x*.87,31.*t-5.6*d)+sampleUV*23.);
      float keel=exp(-96.*local.x*local.x);
      float edgeLight=pow(sat(d),3.);
      float rim=1.-smoothstep(.65,1.,d);
      float tip=smoothstep(.0,.13,t)*(1.-smoothstep(.86,.996,t));
      vec3 tint=hue/max(.081,max(hue.r,max(hue.g,hue.b)));
      float chroma=max(sourceInk.r,max(sourceInk.g,sourceInk.b));
      vec3 silk=mix(tint,sourceInk/max(.067,chroma),.69*smoothstep(.008,.48,chroma));
      if(tag==22.){
        // Along-fibre phase is stable across all twelve segments. The
        // fringe and the strand have separate widths and break points.
        float knot=noise(vec2(37.*sampleUV.x+5.*t,27.*sampleUV.y-1.7*t));
        float gaps=smoothstep(.19,.61,knot+.17*fiber);
        float warp=local.x+.11*sin(7.3*t+.73*knot);
        float filament=exp(-12.7*warp*warp);
        float fringe=exp(-79.*(warp-.56)*(warp-.56));
        float threadInk=smoothstep(.002,.13,chroma);
        float held=(.25+.75*gaps)*(.26+.74*threadInk);
        g=(.22*rim+.73*filament+.33*fringe*gaps)*tip*held;
        color=silk*(.39+.55*filament+.17*knot)+sourceInk*.64;
        color+=vec3(.63,.84,.87)*threadInk*.11*fringe;
      }else if(tag==20.){
        float tipLight=smoothstep(.32,.93,attr.z);
        float lobe=exp(-3.7*local.x*local.x);
        g=lobe*(.57+tipLight*.33);
        color=mix(tint,vec3(.78,.88,.98),.41*tipLight)*(.41+.63*tipLight);
      }else if(tag==19.){
        // Expanding broken crest registered to the projectile's landing,
        // with one subdued echo and a small central impact.
        float radial=length(local);
        float az=atan(local.y,local.x+.0001);
        float turb=noise(local*8.+attr.z*5.);
        float ring=radial-.61-.088*t-.034*sin(4.*az+6.*attr.z)-.067*(turb-.5);
        float crest=exp(-281.*ring*ring);
        float echoWave=exp(-198.*(ring+.23)*(ring+.23));
        float reflectance=.068+.74*pow(sat(.41+.31*cos(az*2.+.73)+.42*turb),3.);
        float splash=(1.-smoothstep(.0,.49,t))*exp(-8.92*radial*radial);
        g=sat(.94*crest*reflectance+.27*echoWave*turb+.48*splash);
        color=mix(tint,vec3(.83,.91,.99),.29)*(.46+.33*splash+.47*crest);
        if(stageLight.x>.0){
          float turn=az+attr.z*27.1+.28*t;
          float radiusRipple=.54+.17*t+.014*sin(3.*turn)+.018*(turb-.5);
          float tailRipple=radiusRipple*(.97-.29*t);
          float glide=exp(-241.*(radial-radiusRipple)*(radial-radiusRipple));
          float echoRipple=exp(-127.*(radial-tailRipple)*(radial-tailRipple));
          float breaks=noise(vec2(cos(turn),sin(turn))*2.72+attr.z*11.+t*.43);
          float gleam=smoothstep(.34,.83,breaks+.17*cos(turn*2.7)-.16*t);
          float fragment=smoothstep(.26,.71,turb*.47+.69*breaks);
          g=(.19+.77*gleam)*glide*fragment+.21*echoRipple*turb+.36*splash;
          color=mix(tint,vec3(.71,.88,1.),.27)*(.38+.37*gleam+.51*splash);
        }
      }else if(tag==17. || tag==18.){
        // Closed droplets. Their light response follows the interpolated
        // spherical normal in emitter space as the camera or particle moves.
        float polar=(sampleUV.y/.98-.5)*3.14159265;
        float longitude=sampleUV.x*6.2831853;
        vec3 normalD=vec3(cos(longitude)*cos(polar),sin(polar),sin(longitude)*cos(polar));
        vec3 eyeD=-normalize(viewVector);
        float ndv=dot(normalD,eyeD);
        vec3 lightD=normalize(vec3(-.41+.29*location.x,.88,-.36+.21*location.z));
        float fleck=pow(sat(dot(normalD,normalize(eyeD+lightD))),24.);
        float bubble=pow(1.-sat(abs(ndv)),2.21);
        float glint=sat(.58-.59*dot(normalD,lightD));
        g=(ndv>0.?.78:.09)*(.118+.53*bubble+.19*glint+.42*fleck);
        float prismatic=pow(sat(.5-.5*dot(normalD,lightD)),6.);
        float glancing=.51+.49*sin(11.*location.y+3.84*location.x+6.7*t);
        color=tint*(.19+.97*bubble+.44*glint*glint+.52*prismatic);
        color+=vec3(.81,.93,1.)*(fleck*(1.07+glancing)+prismatic*.39);
        color*=1.-.51*smoothstep(.37,.84,t);
        if(tag>17.5){
          g=ndv>0.?.91:.06;
          float focus=pow(sat(dot(normalD,normalize(eyeD+lightD))),8.);
          color=tint*(.48+.61*bubble+.54*glint)+vec3(1.,.94,.68)*(.17*glint+.84*focus);
        }
      }else if(tag>12.5){
        // Banked fragments use the actual triangle normal. Vanes have a
        // narrow rachis and interrupted barbs, crystal faces a travelling
        // reflection and broken, brighter cutting edge.
        vec3 sheet=cross(dFdx(location),dFdy(location));
        sheet/=max(.000000001,length(sheet));
        vec3 eyeF=-normalize(viewVector);
        vec3 mainLight=normalize(vec3(-.31,.82,.55));
        float spec=pow(sat(abs(dot(sheet,normalize(mainLight+eyeF)))),9.);
        float diffuse=.28+.62*abs(dot(sheet,mainLight));
        float sheen=pow(sat(1.-abs(dot(sheet,eyeF))),2.2);
        float filament=exp(-147.*local.x*local.x);
        float lace=exp(-92.*(d-.83)*(d-.83));
        float cracks=noise(vec2(16.*t-3.*d,2.43*local.x+sampleUV.x*56.));
        float lobe=.37+.63*smoothstep(.15,.7,cracks);
        vec3 cool=mix(silk,tint,.54);
        vec3 iridescent=mix(cool,vec3(1.),.41);
        float endCap=smoothstep(.0,.047,t)*(1.-smoothstep(.91,1.,t));
        if(tag==13. || tag==21.){
          float vane=sin(89.*t-12.*d+5.7*cracks);
          float split=smoothstep(.32,.68,cracks+.32*(1.-d)+.13*vane);
          float quill=max(filament,.29*exp(-31.*d*d));
          g=endCap*max(.95*quill,(.54+.42*split)*(.53+.47*rim));
          color=cool*(.36+.74*diffuse+.16*vane)*(.65+.35*split);
          color+=iridescent*(.58*quill+.41*spec+.47*sheen+.27*lace);
          if(tag==21.){
            float translucent=smoothstep(.007,.153,chroma);
            vec3 natural=mix(tint,sourceInk/max(.045,chroma),.84*translucent);
            vec3 oil=mix(natural,natural*natural,.57);
            float shimmer=.25*lace+.47*spec+.32*quill;
            color=oil*(.17+.47*diffuse+.15*vane)+.42*sourceInk+iridescent*shimmer;
            g*=.51+.29*translucent+.13*quill;
            if(stageLight.x>.0){
              float barb=smoothstep(.19,.61,cracks+.31*quill+.14*vane);
              float featherEdge=1.-smoothstep(.59,.99,d);
              g*=mix(.19,1.,max(quill,barb))*(.32+.68*featherEdge);
              color*=.69+.24*quill+.19*spec;
            }
          }
        }else if(tag<14.5){
          float veins=pow(sat(cos(15.*local.x+4.*t+cracks)),5.);
          g=endCap*(.48+.39*lobe+.12*filament);
          color=cool*(.31+.58*diffuse+.16*veins)+sourceInk*.76;
          color+=iridescent*(.16*filament+.51*lace+.37*spec+.22*sheen);
        }else{
          float chip=step(.48,cracks+.23*local.x);
          float frost=tag<15.5?1.:.36;
          g=endCap*(.49+.23*lobe+.23*chip+.26*lace);
          color=cool*(.29+diffuse*(.25+.36*chip)+.13*filament)+sourceInk*.51;
          color+=iridescent*(.27+.73*frost)*(.33*chip+.61*sheen+.51*lace+1.51*spec);
        }
      }else if(tag>11.5){
        // Closed droplets. Their light response follows the interpolated
        // spherical normal in emitter space as the camera or particle moves.
        float polar=(sampleUV.y/.98-.5)*3.14159265;
        float longitude=sampleUV.x*6.2831853;
        vec3 normalD=vec3(cos(longitude)*cos(polar),sin(polar),sin(longitude)*cos(polar));
        vec3 eyeD=-normalize(viewVector);
        float ndv=dot(normalD,eyeD);
        vec3 lightD=normalize(vec3(-.47,.88,-.34));
        float fleck=pow(sat(dot(normalD,normalize(eyeD+lightD))),14.);
        float bubble=pow(1.-sat(abs(ndv)),2.21);
        float glint=sat(.58-.59*dot(normalD,lightD));
        g=(ndv>0.?.83:.12)*(.24+.49*bubble+.32*glint+.36*fleck);
        color=tint*(.35+.76*bubble+.87*glint*glint)+vec3(.88,.96,1.)*fleck*2.29;
        color*=1.-.51*smoothstep(.37,.84,t);
      }else if(tag>10.5){
        float tendon=exp(-22.*(local.x-.18)*(local.x-.18));
        float lip=exp(-84.*(d-.71)*(d-.71));
        g=rim*(.17+.57*tendon+.37*lip);
        color=mix(silk,tint,.33)*(.41+.68*lip+.45*tendon)+sourceInk*.61;
      }else if(tag>9.5){
        float scatter=noise(local*5.1+sampleUV*54.);
        float radius=length(local)+.43*(scatter-.5);
        float sear=1.-smoothstep(.15,.81,radius);
        float glazeEdge=1.-smoothstep(.03,.24,abs(.61-radius));
        g=(sear+.37*glazeEdge)*smoothstep(.09,.54,scatter+.2*sear);
        color=tint*(.47+.51*scatter+.37*glazeEdge)+vec3(.6,.88,.97)*sear*.36*(1.-t);
      }else if(tag>8.5){
        // A filament is a strip extruded along the path of the liberated
        // material. Carry its pigment under a moving caustic and unravel it
        // from the edges, retaining an almost hairline specular ridge.
        float stripe=local.x+.12*sin(25.*t+sampleUV.y*15.);
        float thread=exp(-32.*stripe*stripe);
        float fork=exp(-64.*(stripe-.43)*(stripe-.43));
        float wand=noise(vec2(19.*t,2.8*local.x)+sampleUV*71.);
        float bead=pow(sat(.39+.64*cos(46.*t+sampleUV.x*26.+2.14*wand)),5.);
        float dissolve=smoothstep(.11,.69,wand+.14*thread+.27*bead-.29*t);
        float sheen=max(thread,.54*fork);
        float lip=exp(-98.*(d-.78)*(d-.78));
        g=(.11*rim+.58*sheen+.22*lip+.21*bead*rim)*dissolve;
        vec3 radiant=mix(silk,tint,.27);
        color=radiant*(.86+.52*bead+.41*sheen)+sourceInk*.56;
        color+=vec3(.67,.81,.98)*(.21*bead+.056*sheen);
      }else if(tag>6.5){
        // Preserve actual pigment across each hinge. Highlight only the
        // grazing folds; frayed edges dissolve progressively along the grain.
        vec3 planeN=cross(dFdx(location),dFdy(location));
        float cosine=abs(dot(planeN,normalize(viewVector)))/max(.0000001,length(planeN));
        float glancing=pow(1.-sat(cosine),2.3);
        float crackle=noise(sampleUV*54.+.31*t);
        float fracture=noise(sampleUV*21.+.31*t+.26*crackle);
        float vein=smoothstep(.006,.17,chroma);
        float scar=1.-smoothstep(.12,.28,t-(.21*crackle+.26*fracture+.14*vein));
        g=scar*smoothstep(.0009,.024,chroma)*(.41+.51*vein+.28*glancing);
        vec3 iridescence=sourceInk*(1.17+.83*glancing);
        color=iridescence+silk*(.23+.31*crackle)+(.13+.29*glancing)*tint*vein;
        color*=1.-.71*smoothstep(.26,.86,t);
      }else if(tag<3.5){
        float strand=smoothstep(.31,.68,fiber+.27*(1.-d));
        g=tip*max(.73*keel,rim*(.13+.72*strand));
        color=silk*(.52+fiber*.71)+vec3(.83,.92,1.)*(.49*keel+.26*edgeLight);
      }else if(tag<4.5){
        float vein=pow(sat(cos(7.*local.x+2.3*t+fiber)),6.);
        g=tip*rim*(.5+.49*fiber);
        color=silk*(.63+.69*edgeLight+.21*vein+.39*keel)+sourceInk*.91;
      }else{
        float split=step(.46,fiber+.18*local.x);
        float rimFrost=tag<5.5?.82:.39;
        g=tip*rim*(.41+.46*split);
        color=silk*(.49+.38*split+.27*keel)+sourceInk*.72+vec3(.63,.81,1.)*edgeLight*rimFrost;
      }
    }else if(attr.w<-.5){
      float flash=max(.0,-1.-attr.w);
      float leaf=abs(local.x+.21*local.y)+abs(local.y+.19*local.x)*.74;
      float edge=1.-smoothstep(.33,.96,leaf);
      float halo=exp(-4.71*dot(local,local));
      float grain=hash(vec2(attr.z,3.18));
      float rounded=1.-smoothstep(.08,.86,dot(local,local));
      float pointShape=mix(edge,rounded,smoothstep(.11,.89,grain));
      g=halo*.33+pointShape*.71;
      color=(hue*(1.16+flash*3.16)+vec3(.72,.69,.61)*pointShape*flash*flash*luminous)*(.94-.58*t);
    }
  }else if(mode==13){
    // Fire travels along registered highlights. A second, dimmer shell
    // under the rim supplies a chased edge and a shadow below the crest.
    float pathTime=attr.x;
    t=attr.w;
    int shell=int(floor(attr.z+.5));
    bool casting=shell>=10;
    if(casting) shell-=10;
    float firePower=sat(fract(attr.z)/.37);
    bool wallFace=shell>6;
    bool bevel=shell>3;
    int plate=wallFace?shell-6:bevel?shell-3:shell;
    bool floorCast=plate==0;
    bool innerRing=plate==2;
    bool heart=plate==3;
    float r=length(local);
    float arc=atan(local.y,local.x+.000001);
    vec2 tile=heart?vec2(1.,1.):innerRing?vec2(0.,0.):vec2(0.,1.);
    vec2 registeredUV=tile*.5+.5*clamp(st,.007,.993);
    vec3 metal=texture2D(atlas,registeredUV).rgb;
    float strength=max(metal.r,max(metal.g,metal.b));
    float drift=phase*6.283185;
    float crestTime=casting?.243+.128*pathTime:.299+.054*pathTime;
    float wave=looped>.5?.19+.18*sin(drift):exp(-1331.*(attr.w-crestTime)*(attr.w-crestTime));
    float after=looped>.5?0.:exp(-180.*(t-.427-.09*pathTime)*(t-.427-.09*pathTime));
    float rune=noise(st*10.21+float(plate)*17.7);
    float grit=noise(st*83.6+rune);
    float flow=noise(vec2(local.x*7.21+cos(drift),local.y*8.57+sin(drift))+rune);
    float erosion=looped>.5?0.:smoothstep(.447,.977,t);
    vec3 tint=hue/max(.054,max(hue.r,max(hue.g,hue.b)));
    if(floorCast){
      vec3 soil=textureLod(atlas,vec2(.5,0.)+.5*clamp(st,.019,.981),1.27).rgb;
      float grain=max(soil.r,max(soil.g,soil.b));
      float shadow=1.-smoothstep(.73,1.29,r+.14*(.53-rune)+.077*(.5-grit));
      float core=1.-smoothstep(.18,.91,r);
      float rim=exp(-32.*(r-.82)*(r-.82));
      float response=smoothstep(.002,.23,grain+.086*flow);
      float front=abs(r-(t-.26)*6.84-.056*(rune-.5));
      float shock=looped>.5?0.:(1.-smoothstep(.0,.159,front))*(1.-smoothstep(.95,1.33,r));
      float charge=looped>.5?0.:smoothstep(.013,.27,t)*(1.-smoothstep(.26,.34,t));
      color=vec3(.002,.003,.007)*(.47+grit);
      color+=tint*(.014+.056*response)*rim*(.31+wave*2.+charge);
      color+=soil*(.21+wave*.7+charge*.61)*response;
      color+=tint*(.23*wave*core*(.36+.64*flow));
      color+=shock*tint*(.012+.57*response*response)*(.87*grit+.26);
      g=shadow*(.74+.112*response+.076*rune)*(1.-.74*erosion);
      g=max(g,shock*response*.73);
    }else{
      vec3 halo=textureLod(atlas,tile*.5+.5*clamp(st,.035,.965),3.14).rgb;
      vec3 blur=textureLod(atlas,tile*.5+.5*clamp(st,.083,.917),4.64).rgb;
      float light=max(halo.r,max(halo.g,halo.b));
      float broad=max(blur.r,max(blur.g,blur.b));
      float facet=smoothstep(.012,.128,strength);
      float cut=1.-smoothstep(.921,1.011,r);
      float relief=sat(.27*rune+.24*grit+.34*sqrt(max(0.,strength))+.15*flow);
      float contour=heart?r:.5+.5*cos(arc+1.57+.39*(.48-rune));
      float threshold=.041+.224*pathTime;
      if(casting) threshold=.011+.231*pathTime;
      float channel=t-(.059+.237*pathTime+.018*(.41-relief));
      if(casting) channel=t-(.042+.287*pathTime+.019*(.47-relief));
      float chase=looped>.5?0.:exp(-1244.*channel*channel);
      threshold+=.092*(.5-relief)+.011*(.5-flow);
      float wake=t-threshold;
      float open=looped>.5?1.:smoothstep(-.031,.043,wake);
      float leading=looped>.5?0.:1.-smoothstep(.0,.06,abs(wake-.014));
      float retreat=erosion-.086-.51*relief-(heart?.21*(1.-r)+.21:.13*(1.-contour)+.16*(1.-pathTime));
      float quench=looped>.5?0.:exp(-42.*(retreat+.22)*(retreat+.22))*smoothstep(.19,.43,erosion);
      float dissolve=1.-smoothstep(-.082,.086,retreat);
      float trailing=smoothstep(.24,.54,erosion)*(1.-smoothstep(.0,.132,abs(retreat+.044)));
      float pulse=sin(arc*3.-drift*2.+rune*.46+3.37*float(plate));
      float caustic=pow(sat(.5+.5*pulse),13.)*(.31+.69*grit);
      float mask=smoothstep(.003,.019,strength);
      float glimmer=pow(max(.0,strength),2.12)*(.21+caustic*.56);
      float hot=(.39*flow+.22*rune+.36)*(wave*(.36+.54*firePower)+.34*chase+.21*after);
      vec3 metalTint=metal/max(.002,strength);
      vec3 edgeTint=mix(metalTint,tint,.19);
      vec3 ash=mix(vec3(.009,.01,.017),metal*.36,.64);
      float soot=1.-smoothstep(.007,.29,light);
      float charge=looped>.5?1.:smoothstep(.219,.34,t);
      float face=heart?1.:.67-.34*wave;
      vec3 lit=metal*((.36+.43*flow+.54*caustic)*(.49+.51*charge)+.84*hot);
      lit+=edgeTint*glimmer*(.28+.53*grit)+tint*hot*(.026+.21*facet);
      lit+=halo*(.19+.26*caustic)+blur*(.071+.12*wave);
      lit+=vec3(.41,.31,.174)*glimmer*caustic;
      lit=mix(lit,ash,smoothstep(.23,.86,erosion)*.88)*face;
      float spark=leading*(.32+relief)+trailing*(.41+grit)*.94;
      vec3 faceNormal=cross(dFdx(location),dFdy(location));
      float tangent=sat(abs(faceNormal.y)/max(length(faceNormal),.00000001));
      float minted=.56+.46*tangent;
      lit*=minted;
      color=lit+tint*spark*(.056+.53*facet)*(strength+.45*light);
      color+=edgeTint*max(.0,strength-.29)*spark*spark;
      color*=.84+.16*charge;
      if(heart)color+=metal*(.17+.52*hot)*(.56+.48*charge)*minted;
      float molten=wave*(heart?.62:.24)*firePower+chase*(.67+.33*firePower)+.62*quench;
      vec3 veins=tint*(.117+.67*grit)*(.39+1.13*light)*facet;
      color+=veins*molten+halo*(.21*after+.33*quench);
      color+=metal*(.15+.56*chase)*after;
      float incandescent=smoothstep(.008,.18,light+.17*broad);
      float aura=incandescent*(.024+.129*wave)*(.3+.7*flow);
      float solidity=sat(.24*mask+1.62*sqrt(max(.0,strength)));
      if(bevel){
        // Recessed metal under the design, still only where the die is solid.
        color=metal*(.055+.106*grit)+tint*(.012+.046*soot+spark*.113)*light;
        solidity=smoothstep(.006,.23,strength+.173*light);
      }
      if(casting && !bevel){
        // Keep light in the engraved ribs and the few chosen landmarks.
        // The broad metal responds more slowly and keeps its dark recesses.
        float inlay=smoothstep(.005,.32,strength-.42*light);
        float ridge=smoothstep(.008,.117,abs(strength-light));
        float vent=(.52+.48*flow)*(.42+.58*grit)*ridge;
        float gleam=looped>.5?wave:exp(-2910.*channel*channel);
        float flicker=exp(-1590.*(t-.36+.049*pathTime)*(t-.36+.049*pathTime));
        vec3 conductor=mix(tint,edgeTint,.57);
        vec3 detailLight=conductor*(.13+.95*firePower)*(.21+.79*inlay)*vent;
        float vr=length(faceNormal);
        vec3 axis=faceNormal/max(.00000001,vr);
        vec3 source=normalize(vec3(.67,-.71,.14+1.9*phase));
        float highlight=pow(sat(abs(dot(source,axis))),13.);
        float contact=looped>.5?0.:exp(-1610.*(t-.332)*(t-.332));
        float lift=looped>.5?1.:smoothstep(.011,.345,t);
        float darken=heart?.76:.33+smoothstep(.66,.92,r)*.24;
        color*=((.42+.47*lift)*darken+.23*inlay+.183*firePower);
        color+=detailLight*(.63*wave+(heart?1.78:1.03)*gleam+.23*after+.29*quench);
        float lumen=smoothstep(.014,.177,strength-.57*light);
        color+=conductor*contact*(.27+.56*grit)*(.39*inlay+.63*vent)*(heart?.56:.31)*lumen;
        color*=.36+.64*lift;
        color+=metal*(.08+.36*highlight)*(.72+.28*grit);
        if(heart)color+=vent*(metal*.44+conductor*.13)*firePower*(wave+flicker);
        float shaft=max(color.r,max(color.g,color.b));
        color/=1.+.78*max(0.,shaft-.52);
        solidity=max(solidity,.97*smoothstep(.002,.034,strength+.087*light));
        float inkEdge=smoothstep(.002,.021,strength+.036*light);
        color+=edgeTint*(.093+.17*gleam)*inkEdge*(1.-smoothstep(.022,.126,strength));
        solidity*=smoothstep(.0008,.008,strength+.014*light);
      }
      if(wallFace){
        // Lit metal along every cut edge, including holes in the engraving.
        // Height is stored in the fractional channel on these vertices.
        vec3 axis=faceNormal/max(.00000001,length(faceNormal));
        float edge=abs(dot(axis,normalize(vec3(.26,.14,-.85))));
        float stria=noise(vec2((arc+r)*86.,firePower*2.53+grit*.71));
        float band=pow(sat(firePower),5.);
        vec3 enamel=mix(tint,blur/max(.047,broad),.54);
        vec3 patina=mix(vec3(.017,.013,.015),enamel,.069+.036*edge*stria);
        float shoulder=smoothstep(.66,.89,firePower);
        float burnish=exp(-106.*(firePower-.774)*(firePower-.774));
        float etch=noise(vec2(arc*8.,firePower*13.+.13*stria));
        float glimmerSide=.59+.22*cos(3.1*arc+drift)+.19*etch;
        color=patina*(.36+.48*firePower)+blur*.078;
        color+=enamel*(.017+.29*burnish+.12*shoulder+.13*band)*glimmerSide;
        color+=tint*(.081*chase+.109*wave)*(.16+.84*firePower);
        solidity=smoothstep(.021,.41,firePower)*(.83+.17*shoulder);
        solidity*=smoothstep(.001,.022,light+.59*broad);
      }
      g=max(solidity,aura)*cut*open*dissolve;
      if(heart)g=min(1.,g*1.19);
    }
  }else if(mode==12){
    // The wall shading and emissive layer use artist-authored, registered
    // materials. The winding, opening angle and bank profile are physical.
    float d=abs(local.y);
    float path=fract(attr.z*.5)*2.;
    float id=floor(attr.z*.5);
    float side=sign(local.y);
    float branch=hash(vec2(id,1.221));
    vec2 mineral=vec2(path*11.,local.y*4.3+id*.741);
    float c=noise(mineral*2.1);
    float micro=noise(8.37*mineral+.93*c);
    float sand=noise(mineral*24.1+micro);
    float flakes=.59*c+.26*micro+.15*sand;
    float spread=sin(path*3.14159);
    float shift=smoothstep(0.,.19,d);
    float flip=branch>.5?1.:-1.;
    vec2 station=vec2(.046+(.89-.12*branch)*path+.074*branch,
        .5+flip*local.y*(.418+.064*c));
    station+=vec2(.073*(c-.5)+.039*(micro-.5),.075*(flakes-.5))*(.12+.88*shift);
    vec3 bed=texture2D(atlas,vec2(.5)+.5*clamp(station,.012,.988)).rgb;
    vec3 aura=textureLod(atlas,vec2(.5)+.5*clamp(station,.065,.935),3.63).rgb;
    float bedPower=max(bed.r,max(bed.g,bed.b));
    float glow=max(aura.r,max(aura.g,aura.b));
    // Advect only the molten part. The rock texture remains in its rest frame.
    vec2 uv0=vec2(.5)+vec2(.41,.42)*sin(1.04*mineral+id*4.16);
    vec3 crust=texture2D(atlas,.5*(vec2(.0,1.)+uv0)).rgb;
    float plate=max(crust.r,max(crust.g,crust.b));
    vec2 fuel=vec2(.5+.4*sin(path*4.-1.31*t+id*.321+.07*flakes),
      .5+local.y*.43+.11*(flakes-.53));
    vec3 streak=texture2D(atlas,.5*clamp(fuel,.015,.985)).rgb;
    vec3 pigment=hue/max(.064,max(hue.r,max(hue.g,hue.b)));
    vec3 bright=mix(pigment,vec3(1.),.58);
    // A propagated fracture carries thermal age in t, independently from
    // plate lift. Preserve the previous material response for saved effects.
    bool travelling=attr.w<-.5;
    float cool=travelling?t+.14*(.5-flakes):t+.23*abs(path-.52)*2.-.16*flakes+.1*(branch-.5);
    float live=looped>.5?.81+.19*cos(6.28*phase+path*7.):1.-smoothstep(.29,.89,cool);
    float current=smoothstep(.24,.83,noise(mineral*vec2(.47,1.43)-vec2(2.61*t,0.))+.21*flakes);
    float blow=looped>.5?.19:1.-smoothstep(.03,.23,t);
    float width=.084+.072*flakes+.098*blow+.048*current;
    float cut=1.-smoothstep(.13,.52,d+.18*(.54-flakes)-.17*bedPower);
    float channel=exp(-pow(abs(d/width),2.1));
    vec3 bedTint=mix(pigment*bedPower,bed,.81);
    vec3 inside=bedTint*(.78+.66*current+1.04*blow);
    inside+=pigment*.22*channel*(.26+.59*current+.76*blow);
    inside+=bright*pow(channel,4.1)*(.04+.26*current+.26*blow)*flakes;
    inside+=streak*channel*(.07+.66*micro)+.21*crust*micro+.29*aura;
    vec3 n=normalize(cross(dFdx(location),dFdy(location)));
    vec3 eye=normalize(cameraPosition-location);
    n*=sign(dot(n,eye));
    float lit=sat(dot(n,normalize(vec3(-.6,.76,.27))));
    float flank=sat(1.-abs(n.y));
    float frost=pow(1.-sat(dot(eye,n)),2.);
    float inner=1.-smoothstep(.19,.57,d+.12*(flakes-.51));
    float rockId=travelling?-1.-attr.w:attr.w;
    float facet=.27+.27*rockId+.28*flakes+.29*sqrt(plate);
    vec3 stone=vec3(.011,.011,.014)*(.47+lit+.71*frost)*(.67+.72*micro)*facet;
    stone+=pigment*inner*(.028+.115*flank+.028*lit)*live*(.16+.45*flakes);
    stone+=crust*.18*flakes*live+bedTint*(.51+.63*micro)*live;
    float undercut=smoothstep(.19,.38,d)*(1.-smoothstep(.35,.59,d));
    if(travelling){
      // Raking skylight keeps cold stone readable once the incandescent front has passed.
      float ledge=smoothstep(.23,.48,d)*(1.-smoothstep(.64,.84,d));
      float rimLight=ledge*(.2+.8*lit)*(.17+.83*flakes)*(.31+.69*facet);
      stone+=vec3(.088,.092,.099)*rimLight+vec3(.04,.032,.024)*frost*ledge;
    }
    stone*=1.-.49*undercut;
    color=mix(stone,inside*(.036+live*(.65+.82*flakes+.31*blow)),cut);
    color+=pigment*(.051+.11*burst)*live*live*inner;
    float breakage=sat(.15+plate+.76*flakes);
    float sandEdge=d+.18*(micro-.51)+.21*(flakes-.52);
    float mass=1.-smoothstep(.41,.81,sandEdge-.095*breakage);
    float shadow=1.-smoothstep(.29,.92,d);
    float coverage=mix(1.,smoothstep(.22,.779,breakage),
      smoothstep(.38,.67,d));
    g=max(mass*coverage,shadow*.49)*smoothstep(.001,.043,min(path,1.-path));
    color=mix(color,vec3(.004,.006,.009),smoothstep(.55,.84,d));
  }else if(mode==11){
    // Basalt has a matte outside skin, newly split faces and a luminous core.
    vec3 n=normalize(cross(dFdx(location),dFdy(location)));
    vec3 eye=normalize(cameraPosition-location);
    n*=sign(dot(n,eye));
    float rim=pow(1.-sat(dot(eye,n)),2.44);
    float key=sat(dot(n,normalize(vec3(-.38,.71,.42))));
    float sky=sat(n.y*.5+.5);
    vec2 split=st*vec2(6.,3.);
    float speck=noise(split*11.+seed);
    float vein=noise(split*1.69+seed+speck*.35);
    float edge=1.-smoothstep(.01,.19,abs(st.y-.43+vein*.084));
    float flake=smoothstep(.69,.87,.63*vein+.37*speck);
    float heat=sat(attr.w+.23*vein)*(.77+.62*burst)*pow(sat(1.-t),1.7);
    vec3 dye=ember/max(.095,max(ember.r,max(ember.g,ember.b)));
    vec3 rock=mix(vec3(.007,.006,.008),hue,.095)*(.31+.28*sky+1.26*key)*(.43+.91*speck);
    color=rock+vec3(.054,.049,.038)*key*(vein+.37*rim);
    float fire=(.076+.53*edge+.36*rim+.19*flake)*(.12+.88*(1.-sky));
    color+=dye*heat*fire*(.16+2.79*smoothstep(.21,.61,vein+.18*speck));
    color+=dye*.51*(.25+burst)*heat*pow(rim,2.);
    g=smoothstep(.0,.032,location.y)+.11;
  }else if(mode==5 || mode==6){
    vec3 n=normalize(cross(dFdx(location),dFdy(location)));
    vec3 eye=normalize(cameraPosition-location);
    n*=sign(dot(n,eye));
    float rim=pow(sat(1.-abs(dot(eye,n))),2.8);
    float key=max(0.,dot(n,normalize(vec3(-.42,.81,.34))));
    float sky=sat(.52+.48*n.y);
    float vein=noise(location.xz*47.+location.y*73.+seed);
    float face=fract(seed*11.+.37*floor(st.x*(mode==6?9.:6.)));
    if(mode==5){
      float bottom=sat(1.-st.y);
      color=vec3(.012,.013,.015)*(.27+1.26*key+.76*sky)*(.5+vein);
      color+=ember*(.16+.46*burst)*bottom*(.17+rim)*smoothstep(.32,.85,vein)*(1.-t);
      color+=vec3(.025,.023,.022)*key*key;
      color+=hue*(.075+.11*key);
      vec3 incident=normalize(-location-vec3(.01,.18,.01));
      float reflected=pow(max(0.,dot(n,incident)),1.4);
      float crack=smoothstep(.68,.96,vein);
      float emberEdge=pow(sat(rim),.85)*(.23+.77*bottom);
      color+=ember*(.23*reflected+1.12*emberEdge+.21*crack)*(.28+face)*(1.-t);
      color+=vec3(.12,.048,.013)*(reflected+crack)*vein;
    }else{
      // Faceted transmission with offset interior strata and a frayed, icy lip.
      float purity=max(.038,max(hue.r,max(hue.g,hue.b)));
      vec3 pigment=hue/purity;
      vec3 cold=mix(pigment,hue,.36);
      vec3 clearEdge=mix(pigment,vec3(1.),.29);
      vec2 field=vec2(st.x*1.4+st.y*.11,st.y);
      vec2 refr=fract(field+seed*.112+n.xy*.053+eye.xy*.063);
      vec2 inside=.013+.472*refr;
      vec3 caustic=texture2D(atlas,vec2(.5,.5)+inside).rgb;
      vec3 fault=texture2D(atlas,vec2(0.,.5)+vec2(.48-inside.y,inside.x)).rgb;
      float glint=max(caustic.r,max(caustic.g,caustic.b));
      float stress=smoothstep(.16,.91,max(fault.r,max(fault.g,fault.b)));
      float glitter=noise(field*vec2(73.,79.)+seed);
      float thin=fract(st.x*9.);
      float stroke=max(.016,.72*fwidth(9.*st.x));
      float nick=noise(vec2(5.*st.y+seed,floor(9.*st.x+.5)*11.3));
      float fillet=(1.-smoothstep(.003,stroke,min(thin,1.-thin)))*
        smoothstep(.57,.9,nick+.31*glitter-.12)*smoothstep(.2,.92,st.y);
      float fresnel=pow(1.-sat(dot(n,eye)),3.);
      float refractLight=pow(sat(dot(reflect(-eye,n),normalize(vec3(-.33,.5,.41)))),7.);
      float worn=smoothstep(.64,1.,st.y+.21*(glitter-.48));
      vec3 body=mix(.002+.039*pow(max(pigment,vec3(0.)),vec3(1.76)),hue*.31,.04+.53*face);
      body*=.36+1.45*sky;
      float strata=abs(st.y*.9+st.x*.24-.62-.12*noise(field*8.+seed));
      vec2 coreUv=vec2(.16+.635*st.x,.083+.74*st.y);
      vec3 inner=texture2D(atlas,.5*(vec2(1.)+coreUv)).rgb;
      float stressLine=(1.-smoothstep(.002,.012,strata))*worn;
      color=body+caustic*(.29+.7*key)*(.32+st.y)+inner*(.28+.41*glitter)+stressLine*cold;
      color+=cold*(.26*stress+.052*vein+.33*glint*glitter)*(.36+.63*face);
      color+=cold*(.079+.6*key)*worn+.55*refractLight;
      color+=1.13*clearEdge*fillet*(.55+.26*glitter)*(.29+.72*st.y);
      color+=cold*(.57*fresnel+.35*pow(key,4.))+.65*cold*burst*sat(1.-st.y);
      float fracture=noise(18.*field+seed)+.2*glitter;
      float cutback=smoothstep(.0,.12,.23*fracture+1.-st.y-1.1*attr.w);
      color+=cold*(1.-cutback)*1.8;
      g=(.64+.19*rim+.16*key+.12*fillet)*cutback;
    }
    if(mode==5){
      float clearChip=smoothstep(.06,.27,hue.b-hue.r);
      color=mix(color,hue*(.24+.58*key+.27*sky+1.43*rim)+vec3(.48,.84,1.)*pow(key,6.),clearChip);
      g=1.-.25*clearChip;
    }
  }else if(mode==7){
    float dist=abs(local.x);
    float cap=max(0.,(abs(local.y)-1.)/max(.0001,attr.z)+.47);
    float d=length(vec2(dist,cap));
    float hot=exp(-44.*d*d);
    g=(1.-smoothstep(.64,.99,d))*(hot+.23*exp(-11.*d*d)+.066*exp(-3.*d*d));
    color=mix(1.38*pow(max(hue,vec3(0.)),vec3(2.67)),vec3(2.45),hot*.94);
  }else if(mode==8){
    float r=dot(local,local);
    float grain=noise(st*8.+seed);
    g=exp(-4.5*r)*sat(1.-r)*(.14+.14*grain);
    color=hue*(shaped>.5?.74:2.);
  }else if(mode==14){
    // The pressure face is absorptive. An additive stack washes out the
    // valleys in the crest, especially against stone or pale terrain.
    float q=sat(attr.z);
    float panel=floor(attr.w)-5.;
    float torque=fract(attr.w)*3.5714;
    float hit=exp(-621.*(t-.36)*(t-.36));
    float pull=smoothstep(.36,.89,t);
    float line=noise(vec2(8.37*q-.93*t,2.1*local.y+17.57*panel));
    float froth=noise(vec2(23.1*q-3.1*t,14.57*local.y+.41*line));
    float flare=noise(vec2(72.*q-7.*t,4.9*local.y+1.8*line));
    float fiber=noise(vec2(16.31*q-3.15*t,57.*local.y+5.*line));
    float intensity=exp(-38.*(st.x-.83)*(st.x-.83));
    float weight=1.-smoothstep(.371,.74,t);
    float force=weight*(.36+hit*(.47+.31*torque)+.29*intensity);
    float roll=.078*sin(6.17*q-3.1*t+panel);
    float y=local.y+.073*(line-.5)+roll+.21*pull*(froth-.5);
    float center=1.-smoothstep(.61,.987,abs(local.y));
    // Lock the point of the blade to the moving leading vertex.
    // The liquid can flow lengthwise behind it but cannot outrun it.
    float along=mix(st.x,q,.48*(1.-smoothstep(.68,.99,st.x)));
    float driftU=(line-.5)*.061+(froth-.5)*(.011+.052*pull);
    float driftV=(flare-.5)*.011+(fiber-.5)*(.004+.013*pull);
    vec2 coord=clamp(vec2(.016+.956*along+driftU,.509+.414*y+driftV),.007,.993);
    vec2 uv=.5+.5*coord;
    vec3 crest=textureLod(atlas,uv,.45).rgb;
    vec3 spread=textureLod(atlas,uv,3.87).rgb;
    vec3 filament=textureLod(atlas,.5*coord,.62).rgb;
    vec3 vapor=textureLod(atlas,vec2(.5,0.)+.5*coord,.86).rgb;
    vec3 dye=hue/max(.035,max(hue.r,max(hue.g,hue.b)));
    float hot=max(filament.r,max(filament.g,filament.b));
    float broad=max(crest.r,max(crest.g,crest.b));
    float ambient=max(spread.r,max(spread.g,spread.b));
    float mist=max(vapor.r,max(vapor.g,vapor.b));
    float density=smoothstep(.0007,.014,broad+.089*ambient);
    float pressure=smoothstep(.0006,.018,hot);
    float glint=exp(-58.*(q-.06-2.23*t)*(q-.06-2.23*t));
    float retention=.53*froth+.23*flare+.29*line+.17*glint+.18*density;
    float cutout=smoothstep(.005,.26,retention-(.79-.15*st.x)*pull);
    float baseFade=smoothstep(.011,.122,st.x)*(1.-smoothstep(.966,1.,st.x));
    float grain=.71+.17*line+.29*flare;
    float hard=1.-exp(-12.*max(hot,broad));
    vec3 finish=mix(dye,vec3(1.,.974,.91),.26+.38*glint);
    if(panel<.5){
      // Preserve the unlit mass. A narrow internal reflection follows
      // only pigment ridges, leaving holes and chipped edges intact.
      vec3 n=normalize(cross(dFdx(location),dFdy(location))+vec3(.00000001));
      float rim=abs(dot(n,normalize(vec3(.23,.77,.56))));
      float ridge=sat((broad-.67*ambient)*4.7);
      float sparkle=pow(sat(rim*.67+ridge*.52),4.)*(.21+.79*flare);
      vec3 under=mix(crest,dye*broad,.09);
      color=under*(.96+force*.59+.66*rim)*grain;
      color+=spread*(.068+.146*force)+finish*sparkle*(.24+force*.39);
      color+=dye*.011*density*rim;
      g=max(density*(.87+.13*rim),.26*pressure);
    }else if(panel<1.5){
      // A single cutting edge. The filament supplies the serrated metal
      // and the reflected streak, not a set of parallel sine strokes.
      float blade=smoothstep(.011,.19,hot);
      float run=exp(-384.*y*y)*smoothstep(.29,.89,st.x)*weight;
      float kiss=run*(.42+.58*flare);
      color=mix(filament,dye*hot,.28)*(1.29+force+.59*glint);
      color+=finish*(kiss*(.54+.68*force)+blade*.29*flare);
      g=max(pressure*(.56+.43*blade),kiss)*(.72+.28*weight);
    }else{
      float tear=smoothstep(.42,.91,fiber+.27*flare+.13*line);
      float cold=smoothstep(.001,.034,mist);
      color=vapor*(.99+.49*force)+crest*.41+dye*hard*.18;
      g=(cold*.55+density*.25)*tear*(1.-.43*weight);
    }
    if(accentColor.w>.5){
      vec3 hotRim=accentColor.rgb;
      float lightness=max(color.r,max(color.g,color.b));
      if(panel<.5){
        float lower=1.-smoothstep(-.23,.53,y+.16*line);
        color=mix(color,dye*lightness,.54+.26*lower);
        color*=.77-.49*lower+.28*hard;
        color+=hotRim*.31*smoothstep(.28,.68,broad)*force;
      }else if(panel<1.5){
        float vein=exp(-56.*local.y*local.y);
        float point=exp(-47.*(q+.12-2.79*t)*(q+.12-2.79*t));
        float contact=smoothstep(.12,.56,st.x)*weight;
        color=hotRim*(.31+.82*lightness+vein*(.59+.95*contact+point));
        color+=vec3(.74,.71,.63)*vein*vein*(.32*hit+.44*point);
        g=max(g*.89,vein*(.49+.42*contact)*(.46+.54*flare))*smoothstep(.032,.347,st.x);
      }else{
        color=mix(color,dye*lightness,.63);
      }
    }
    float burn=max(color.r,max(color.g,color.b));
    color/=1.+.458*max(.0,burn-1.);
    color*=.78+.32*weight+.12*hit;
    g*=center*cutout*baseFade;
  }else{
    vec2 tile = mode==0 ? vec2(0.,1.) : mode==1 ? vec2(1.,1.) : mode==2 ? vec2(0.) : vec2(1.,0.);
    if(mode==1 && shaped>.5)tile=vec2(1.,0.);
    vec2 uv=st;
    float drift=looped>.5 ? sin(6.283*phase) : time;
    float grain=noise(local*5.5+seed+vec2(.29*drift,-.76*drift));
    float detail=noise(local*31.+seed+vec2(.21,-.56)*drift);
    if(mode==0){
      vec2 p=st-.5;
      // The material may have been painted diagonally in its atlas cell.
      uv=.5+mat2(groundAxis.x,groundAxis.y,-groundAxis.y,groundAxis.x)*p*vec2(1.+.06*anisotropy);
    }else{
      // Flowing erosion avoids stamped repetitions when a material is reused.
      if(mode!=2 && fract(seed*.72)<.45)uv.x=1.-uv.x;
      float edge=sin(uv.x*3.14159)*sin(uv.y*3.14159);
      vec2 flow=vec2(grain-.5,noise(9.*local+seed+drift*.6)-.5);
      uv+=flow*edge*(mode==2?.033:.11);
      uv.y+=edge*(mode==2?.004:.05)*sin(seed+4.2*drift);
    }
    float border=min(min(uv.x,1.-uv.x),min(uv.y,1.-uv.y));
    float edgeDist=1.-max(abs(local.x),abs(local.y));
    float torn=smoothstep(.016,.22,edgeDist+(.52-grain)*.12+(.35-detail)*.059);
    vec2 coord=.5*(tile+clamp(uv,.006,.994));
    vec3 tex=texture2D(atlas,coord).rgb;
    vec3 halo=textureLod(atlas,.5*(tile+clamp(uv,.078,.922)),4.7).rgb;
    vec3 scatter=textureLod(atlas,.5*(tile+clamp(uv,.145,.855)),5.88).rgb;
    float glow=max(halo.r,max(halo.g,halo.b));
    float cushion=smoothstep(.01,.20,border);
    float val=max(tex.r,max(tex.g,tex.b));
    g=smoothstep(.004,.06,border)*smoothstep(.0007,mode==3?.016:.011,val);
    vec3 shade=hue/max(.075,max(hue.r,max(hue.g,hue.b)));
    float shift=length(shade-tex/max(.034,val));
    float dye=smoothstep(.38,1.02,shift)*(1.-smoothstep(.54,1.,val));
    color=mix(tex,tex*(.25+hue*1.32),.24);
    color=mix(color,mix(shade*val,vec3(val),smoothstep(.84,1.,val)),dye*.83);
    if(mode==0){
      float dist=length(local)*(.90+.15*grain+.13*detail);
      float upheaval=smoothstep(.06,.29,attr.w);
      
      float front=looped>.5 ? 1.6 : mix(.83+.58*(1.-exp(-28.*max(0.,t))),
        .047+1.39*(1.-exp(-13.*t)),upheaval);
      float reach=smoothstep(dist-.06,dist+.16,front);
      // Propagate cold tips back to the focal point in uneven, staggered pockets.
      float band=floor(dist*6.+noise(local*3.3+seed)*1.54)*.135;
      float coolTime=t+.76*band-.11*grain-.034*detail;
      float cooling=looped>.5 ? .91+.09*sin(6.28*phase+dist*5.)
        : (1.-smoothstep(.4,1.04,coolTime))*(1.-.68*smoothstep(.74,.81,coolTime));
      vec3 n=normalize(cross(dFdx(location),dFdy(location)));
      float slope=.18+.82*max(0.,dot(n,normalize(vec3(-.35,.82,.44))));
      float vein=smoothstep(.21,.78,val);
      vec3 rock=(vec3(.003,.004,.006)+.16*tex)*(.42+slope);
      float edgeLight=(.06+grain*.32)*cooling*max(0.,dot(n,normalize(-location+vec3(.01,.18,.02))));
      g=max(g,cushion*sat(6.*glow))*reach*torn;
      float burning=pow(sat(cooling),1.69);
      float heat=smoothstep(.4,.98,val)*burst;
      vec3 coal=mix(vec3(.006,.005,.006),tex*.075,.4+grain*.46);
      color=mix(coal,mix(rock+ember*edgeLight*val,color,vein),clamp(1.32*burning,0.,1.));
      color*=.66+.49*grain+1.27*heat;
      color+=vec3(.96,.85,.72)*heat*.68;
      color+=cushion*(halo*.29+scatter*.4)*burning*(.74+burst*.82)*(.39+.61*vein);
      float emberLine=smoothstep(.019,.45,val+.09*detail);
      vec3 baseGlow=ember/max(.078,max(ember.r,max(ember.g,ember.b)));
      float advance=1.-smoothstep(.04,.26,abs(front-dist-.034*grain));
      float erosion=smoothstep(.31,.77,detail+.23*grain-.63*t);
      float ignition=(.48+.83*advance+.24*erosion)*upheaval*cooling;
      vec3 heated=max(tex*.81,baseGlow*val);
      color+=heated*ignition*emberLine*(.38+1.8*val)+(halo*.51+scatter*.39)*ignition;
      float rockOpacity=mix(.34,.91,smoothstep(.036,.15,val+.04*grain));
      float scatterGlow=smoothstep(.009,.098,glow)*(.07+.37*cooling)*cushion;
      float fringe=smoothstep(.01,.045,val)*mix(.56,1.,smoothstep(.031,.175,glow));
      g=max(g*rockOpacity*fringe,scatterGlow*reach*cooling);
      float rimLength=attr.z;
      float recess=1.-smoothstep(.43,3.05,rimLength);
      float bank=smoothstep(.49,2.87,rimLength)*
        (1.-smoothstep(5.38,12.1+2.93*grain,rimLength));
      float grain2=noise(local*96.+seed+grain);
      float chip=noise(local*57.+seed+.13*grain2);
      float ashLine=smoothstep(.07,.18,noise(uv*37.+seed)+.07*grain2);
      vec3 normal=n*sign(n.y);
      float fresnel=pow(1.-sat(dot(normal,normalize(cameraPosition-location))),2.4);
      float rough=(.28+.58*chip+.26*grain2);
      float faceLight=sat(dot(normal,normalize(vec3(-.62,.54,.22))));
      float innerLight=sat(.42-.6*normal.y-.18*normal.x);
      vec3 faceColor=mix(vec3(.006,.006,.007),vec3(.027,.024,.022),grain)*
                     (.36+.57*faceLight+.32*slope+.38*fresnel)*rough;
      faceColor+=baseGlow*cooling*(.009+.34*innerLight)*(.12+.51*detail+.3*burst)*
                 (.46+1.54*glow);
      faceColor+=baseGlow*.113*pow(sat(1.-abs(rimLength-3.2)*.72),3.)*ashLine*cooling;
      float shield=sat(smoothstep(.86,2.85,rimLength)+.2*bank)*upheaval;
      color=mix(color,faceColor,shield);
      color+=baseGlow*advance*(.048+.83*val)*upheaval*recess;
      float bankFade=(1.-smoothstep(.61,.96,t+.047*grain))*smoothstep(.02,.21,glow+.061*grain);
      g=max(g,bank*upheaval*bankFade*reach*(.58+.33*chip));
      g=max(g,upheaval*recess*(.41+.5*cooling)*smoothstep(.075,.28,val)*reach);
      g*=torn*smoothstep(.06,.32,1.-dist+.17*grain);
      if(shaped>.5){
        // Keep a broken contact shadow after launch, never a second legible
        // copy of the airborne figure. Rake light across the wet ground.
        float damp=looped>.5?.67:1.-smoothstep(.06,.39,t);
        float occlusion=(1.-smoothstep(.15,.83,dist))*(.39+.46*grain);
        float ripples=smoothstep(.31,.72,grain+.18*detail);
        color=mix(tex*.099+baseGlow*(.014+.12*glow)*ripples,color,.066+.29*damp);
        g=max(g*(.21+.36*damp),occlusion*.41)*(1.-.54*smoothstep(.48,.91,t));
        float residue=looped>.5?0.:smoothstep(.41,.71,t)*(1.-smoothstep(.76,.982,t));
        float speck=smoothstep(.34,.76,chip*.53+grain2*.31+glow*.27+grain*.16);
        float haloEdge=smoothstep(.11,.22,val)*(1.-smoothstep(.25,.57,val));
        float trace=speck*residue*occlusion;
        color+=trace*(baseGlow*.064+hue*(.14+haloEdge*.69));
        g=max(g,trace*(.62+.39*haloEdge));
        if(shaped>1.5){
          // The migrating caustic is strongest just before the aerial form
          // lifts. Follow only the material contours, never paint a ring.
          float arming=looped>.5?.54:smoothstep(.0,.084,t)*(1.-smoothstep(.16,.43,t));
          float proximity=1.-smoothstep(.13,.79,dist);
          float lens=pow(sat(.29+.33*grain+.62*rough),2.8);
          float shimmer=.52+.48*sin(dot(local,groundAxis)*26.+detail*13.-phase*21.);
          float shock=smoothstep(.009,.107,val+.061*glow)*(.42+.58*shimmer);
          float wet=shaped>3.5?shaped-4.:shaped-2.;
          float bounce=wet*(arming+.49*burst)*reach*torn;
          float contact=shock*(.34+.66*lens)+.26*proximity*grain;
          vec3 specular=mix(baseGlow,hue,.51);
          color+=bounce*(.41*tex+specular*contact*.48+halo*.27);
          g=max(g,bounce*sat(.74*contact+.36*occlusion)*(.62+.38*grain));
          if(shaped>3.5 && looped<.5) {
            // Patches of caustic light run from the outer ridges toward
            // the root. The incoming energy is spent on the launch frame.
            float pull=sat(.97-dist+.23*(grain-.5)+.107*(detail-.5));
            float front=t-.112*pull;
            float gather=exp(-757.*(front-.043)*(front-.043));
            float froth=smoothstep(.004,.19,val+.14*glow);
            float crests=(.21+.79*shimmer)*froth*gather;
            color+=crests*(.61*tex+.23*baseGlow+contact*wet*.49);
            g=max(g,.43*crests)*smoothstep(-.042,.026,front)*(1.-smoothstep(.75,.995,t));
            if(stageLight.z>.0){
              // A soft, darker impression under the bright side of each
              // actual ground vein gives it weight on daylight terrain.
              float bed=smoothstep(.001,.042,val+.19*glow);
              float dark=bed*(1.-smoothstep(.022,.19,val+.034*shock));
              float opaque=stageLight.z*bed*reach*torn*(.46+.38*rough);
              float contactAge=smoothstep(.0,.129,t)*(1.-smoothstep(.34,.87,t));
              g=max(g,opaque*contactAge);
              color*=1.-stageLight.z*(.14+.69*dark)*contactAge;
              color+=stageLight.z*contactAge*specular*.09*pow(sat(val*1.8),2.);
              // The displaced ground carries a broken caustic on its
              // actual veins. Bare terrain never draws a synthetic ring.
              float pressure=max(.0,-1.-attr.w)*reach*torn*bed;
              float glint=pressure*stageLight.z*(.25+.75*shimmer)*(.32+.56*lens);
              color+=glint*(tex*.85+specular*(.34+.65*wet));
              g=max(g,pressure*(.39+.44*shock));
            }
          }
        }
      }
    }else if(mode==1){
      if(shaped>.5){
        float narrow=exp(-32.*local.x*local.x);
        color=shade*val*(.34+.67*narrow)+tex*.18;
        g*=.07+.46*narrow;
      }
      float reveal=looped>.5 ? 1.32 : .08+1.27*(1.-exp(-16.*t));
      float front=smoothstep(st.y-.16,st.y+.09,reveal+.12*grain);
      vec3 faceN=normalize(cross(dFdx(location),dFdy(location)));
      float grazing=abs(dot(faceN,normalize(cameraPosition-location)));
      g*=smoothstep(.014,.27,grazing);
      float tear=looped>.5 ? .25 : smoothstep(.18,.99,t);
      g*=front*smoothstep(.04,.31,grain*.29+detail*.24+val*.76+.29-.79*tear+.09*local.y);
      float thickness=smoothstep(.025,.34,glow*.35+val*.32)*cushion*front;
      float shadow=sat(.31+.64*grain-.27*detail+.36*(1.-st.y));
      float solar=smoothstep(.065,.28,hue.r-hue.b);
      vec3 darkInterior=mix(.11*shade,vec3(.14,.006,.002),solar);
      float crust=smoothstep(.54,.78,noise(local*7.5+seed+.2*drift)*.39+detail*.61);
      darkInterior*=1.-.88*crust;
      color*=1.13+1.02*burst+grain*.38;
      color=mix(color,darkInterior*(.37+.69*detail),(.32+.61*solar)*max(thickness,crust*.79)*shadow);
      color+=mix(ember,shade,dye)*val*.1;
      g=max(g,thickness*(.39+.36*grain)*(1.-tear));
      float lightEdge=pow(max(0.,val),3.75)*(.48+.52*grain);
      color+=lightEdge*mix(vec3(.56),vec3(.94,.58,.17),solar);
      color+=shade*sat(.8-val)*thickness*.17*shadow;
      float aerate=front*(1.-tear)*(1.-tear)*cushion;
      g=max(g,.65*sat(4.*glow)*aerate);
      color+=aerate*(.46*halo+.58*scatter);
      color+=ember*.51*glow*(1.-t)*aerate;
      float inner=smoothstep(.01,.33,glow)*aerate;
      color+=inner*(hue*.43+vec3(.22,.12,.05))*val*(1.-.67*st.y);
      g*=torn*smoothstep(.003,.039,val+.45*glow);
    }else if(mode==2){
      g=max(g,.73*cushion*sat(5.*glow))*(.66+.49*st.x);
      color*=2.14+1.55*grain;
      color+=halo*1.22*cushion;
      float spine=abs(local.y+.087*sin(st.x*9.+seed+t*4.));
      float conductor=exp(-max(0.,spine-.013)*22.)*smoothstep(.0,.61,st.x)*cushion;
      float acceleration=smoothstep(.16,.75,noise(st*vec2(7.,9.)+seed+drift*1.32));
      if(drawIn>1.5){
        vec2 fabric=vec2(st.y+.12*(grain-.5),.92-st.x*.87);
        vec3 plume=texture2D(atlas,.5*(vec2(1.,1.-sat(shaped))+clamp(fabric,.01,.99))).rgb;
        float detailHeat=max(plume.r,max(plume.g,plume.b));
        float core=1.-abs(attr.w);
        float beam=exp(-13.*spine*spine)*smoothstep(.03,.66,st.x)*torn;
        float flick=pow(sat(.55*detail+.57*grain),2.);
        float fringe=exp(-30.*abs(local.y-.44-.08*grain))*torn;
        float sweep=pow(sat(1.-abs(local.y)),.5)*sat(1.2*st.x);
        float fuel=beam*(.18+.49*flick)+.11*fringe;
        vec3 edgeTint=mix(shade,vec3(1.),.41*core);
        vec3 filament=mix(plume,detailHeat*shade,.31)*3.14*mix(.68,1.,core);
        color+=filament*sat(1.43*sweep)+edgeTint*fuel*1.48+.67*edgeTint*conductor;
        g=max(g,max(fuel,(detailHeat*2.84+glow)*sweep)*torn)*(.62+.37*core);
      }else if(drawIn>.5){
        color=color*.29+hue*(3.4*conductor+1.9*val+glow)*(.32+.68*acceleration);
        g=max(g*(.32+.62*acceleration),conductor);
      }
    }
  }
  float a=sat(g*fade);
  if(a<.002) discard;
  gl_FragColor=vec4(color,a);
  #include <colorspace_fragment>
}
