import { cameraBasis, lightGroundOffset } from './core.js';

const vertex = `#version 300 es
in vec2 position;
out vec2 uv;
void main() { uv = position * 0.5 + 0.5; gl_Position = vec4(position, 0., 1.); }
`;
const fragment = `#version 300 es
precision highp float;
in vec2 uv;
out vec4 outputColor;
uniform sampler2D backgroundTexture, objectTexture, maskTexture, depthTexture, geometryTexture, groundLightTexture;
uniform vec2 resolution, objectPosition, anchor, shadowDirection;
uniform vec3 keyColor;
uniform vec4 camera; // height, distance, sin(pitch), cos(pitch)
uniform vec2 cameraRoll; // cos(roll), sin(roll); matches core.js unprojectGround
uniform float focal, objectHeight, objectAspect, tolerance, softness, spill;
uniform float shadowOpacity, shadowRadius, shadowSoftness, exposure, warmth, depthNear, depthFar, depthSoftness;
uniform int extraction, viewMode;
uniform bool hasDepth, occlusionEnabled, gridEnabled;
// Relighting (scene.lighting). geometryTexture: 2x2 half-resolution luma tiles, normal.x | normal.y / depth | thickness.
uniform bool lightingEnabled, hasGeometry, hasGroundLight, selfShadowEnabled;
uniform int shadowMode, marchSteps;
uniform float lightStrength, delight, wrapAmount, contactAO, depthRange, thicknessRange, lightNorm, castScale, contrast, saturation;
uniform vec3 keyDirection, lightColor, ambientColor;
uniform vec4 sourceSH, groundBounds;
uniform vec2 lightGround, geometryTexel;
const vec3 LUMA=vec3(.2126,.7152,.0722);
vec2 chroma(vec3 c) { return vec2(dot(c, vec3(-.168736,-.331264,.5)), dot(c,vec3(.5,-.418688,-.081312))); }
vec3 linearize(vec3 c) { return mix(c/12.92, pow((c+.055)/1.055,vec3(2.4)), step(vec3(.04045), c)); }
vec3 encode(vec3 c) { c=max(c,vec3(0.)); return mix(c*12.92,1.055*pow(c,vec3(1./2.4))-.055,step(vec3(.0031308),c)); }
float visibility(float sceneDepth, float fragmentDepth) {
  return (!hasDepth || !occlusionEnabled) ? 1. : smoothstep(-max(depthSoftness,.001),max(depthSoftness,.001),sceneDepth-fragmentDepth);
}
float foregroundAlpha(vec2 source) {
  if(any(lessThan(source,vec2(0.)))||any(greaterThan(source,vec2(1.))))return 0.;
  if(extraction==1)return texture(maskTexture,source).r;
  vec4 fg=texture(objectTexture,source);
  if(extraction==0)return smoothstep(tolerance,tolerance+max(softness,.001),distance(chroma(fg.rgb),chroma(keyColor)));
  return fg.a;
}
vec2 tileUV(vec2 s, vec2 offset) { return clamp(s,geometryTexel*2.,1.-geometryTexel*2.)*.5+offset; }
vec3 geometryNormal(vec2 s) {
  float x=texture(geometryTexture,tileUV(s,vec2(0.))).r*2.-1., y=texture(geometryTexture,tileUV(s,vec2(.5,0.))).r*2.-1.;
  return vec3(x,y,sqrt(max(0.,1.-x*x-y*y)));
}
// Front-surface depth and thickness in world units (frame-height units x the frame's world height).
float frontDepth(vec2 s) { return (texture(geometryTexture,tileUV(s,vec2(0.,.5))).r-.5)*2.*depthRange*objectHeight; }
float thicknessAt(vec2 s) { return texture(geometryTexture,tileUV(s,vec2(.5))).r*thicknessRange*objectHeight; }
// Key-light visibility on the ground (1 = lit) from the background's ground light map.
float groundVisibility(vec2 xz) {
  if(!hasGroundLight)return 1.;
  return texture(groundLightTexture,clamp((xz-groundBounds.xy)/(groundBounds.zw-groundBounds.xy),0.,1.)).r;
}
// Billboard-local point (x across, height above ground, z towards the camera) -> source UV.
vec2 localToSource(vec3 p) { return vec2(anchor.x+p.x/(objectHeight*objectAspect),anchor.y-p.y/objectHeight); }
// Does the ray segment a -> b pass through the subject's guessed volume? Billboard-local points (x across, height,
// z towards the camera). The volume is the mask, between the front surface and front - thickness. The segment's whole
// z span is tested against that interval, so a step cannot jump over a thin limb in depth.
bool segmentHits(vec3 a, vec3 b) {
  vec3 m=(a+b)*.5;
  vec2 s=localToSource(m);
  if(any(lessThan(s,vec2(0.)))||any(greaterThan(s,vec2(1.)))||foregroundAlpha(s)<.5)return false;
  float front=frontDepth(s),back=front-thicknessAt(s),pad=.002*objectHeight;
  return max(a.z,b.z)>=back-pad&&min(a.z,b.z)<=front+pad;
}
// Fraction of the path p + d*t, t in [t0, t1], that is blocked (0 or 1), marched in marchSteps segments.
float blocked(vec3 p, vec3 d, float t0, float t1) {
  if(t1<=t0)return 0.;
  float stepLength=(t1-t0)/float(marchSteps);
  vec3 a=p+d*t0;
  for(int i=0;i<48;i++){
    if(i>=marchSteps)break;
    vec3 b=a+d*stepLength;
    if(segmentHits(a,b))return 1.;
    a=b;
  }
  return 0.;
}
// Ray / volume-bounds interval: the source frame's extent above the anchor, +-(depth + thickness) in z.
vec2 boundsInterval(vec3 p, vec3 d) {
  float w=objectHeight*objectAspect,zr=(depthRange+thicknessRange)*objectHeight;
  vec3 lo=vec3(-anchor.x*w,0.,-zr),hi=vec3((1.-anchor.x)*w,anchor.y*objectHeight,zr);
  vec3 inv=1./(d+vec3(equal(d,vec3(0.)))*1e-6);
  vec3 ta=(lo-p)*inv,tb=(hi-p)*inv,tn=min(ta,tb),tf=max(ta,tb);
  return vec2(max(max(tn.x,tn.y),max(tn.z,0.)),min(min(tf.x,tf.y),tf.z));
}
// Volume shadow on the ground: four rays in a small cone around the key light (penumbra grows with occluder distance).
float volumeCast(vec2 ground) {
  vec3 p=vec3(ground.x-objectPosition.x,0.,ground.y-objectPosition.y);
  vec3 L=normalize(keyDirection);
  vec3 tx=normalize(cross(L,abs(L.y)<.9?vec3(0.,1.,0.):vec3(1.,0.,0.))),ty=cross(L,tx);
  float cone=.02+shadowSoftness*2.,covered=0.;
  // Interleaved gradient noise rotates the four-ray pattern per pixel: a fine dither instead of stepped penumbra bands.
  float spin=6.2832*fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
  float reach=cone*(.6+.4*fract(spin*1.618));
  for(int k=0;k<4;k++){
    float angle=1.5708*float(k)+spin;
    vec3 d=normalize(L+(tx*cos(angle)+ty*sin(angle))*reach);
    vec2 span=boundsInterval(p,d);
    covered+=.25*blocked(p,d,span.x,span.y);
  }
  return covered;
}
float selfVisibility(vec2 s, vec3 n) {
  if(!selfShadowEnabled||!hasGeometry)return 1.;
  vec3 p=vec3((s.x-anchor.x)*objectHeight*objectAspect,(anchor.y-s.y)*objectHeight,frontDepth(s));
  vec3 d=normalize(keyDirection);
  p+=n*.01*objectHeight+d*.02*objectHeight;      // leave the surface before testing
  vec2 span=boundsInterval(p,d);
  return 1.-blocked(p,d,max(span.x,0.),span.y);
}
vec3 harmonise(vec3 c) {
  float y=max(dot(c,LUMA),1e-4);
  c=mix(vec3(y),c,saturation);
  return c*pow(y/.18,contrast-1.);
}
vec3 relight(vec3 c, vec2 s, float h, vec2 screen) {
  vec3 n=hasGeometry?geometryNormal(s):vec3(0.,0.,1.);
  float sourceShade=max(.25,sourceSH.x+dot(sourceSH.yzw,n));
  vec3 albedo=c/mix(1.,sourceShade,delight);
  // A body point at height h is in shade when the ground point its light ray comes from is: position + offset * h.
  float lit=groundVisibility(objectPosition+lightGround*max(h,0.))*selfVisibility(s,n);
  vec3 shaded=albedo*(ambientColor+lightColor*max(dot(n,keyDirection),0.)*lit)/lightNorm;
  shaded*=1.-contactAO*.45*exp(-max(h,0.)/(.05*objectHeight));
  vec3 result=mix(c,shaded,lightStrength);
  if(wrapAmount>0.){
    // Light wrap: blurred background light bleeds over the silhouette edge.
    float r=.015;
    float edge=min(min(foregroundAlpha(s+vec2(r/objectAspect,0.)),foregroundAlpha(s-vec2(r/objectAspect,0.))),
                   min(foregroundAlpha(s+vec2(0.,r)),foregroundAlpha(s-vec2(0.,r))));
    vec3 environment=linearize(textureLod(backgroundTexture,screen,4.).rgb);
    result=mix(result,environment*max(dot(result,LUMA),.02)/max(dot(environment,LUMA),.02),wrapAmount*(1.-edge)*.6);
  }
  return result;
}
vec2 shadowSource(vec2 delta) {
  float height=delta.y/shadowDirection.y;
  return vec2(anchor.x+(delta.x-shadowDirection.x*height)/(objectHeight*objectAspect),anchor.y-height/objectHeight);
}
float animatedShadow(vec2 ground) {
  vec2 delta=ground-objectPosition;
  float width=objectHeight*objectAspect;
  float height=delta.y/shadowDirection.y;
  float penumbra=.008+shadowSoftness*(.15+max(height,0.));
  float castCoverage=0.;
  vec2 source=shadowSource(delta);
  if(shadowMode==1)castCoverage=volumeCast(ground);
  // Invert the projected upright silhouette. Most ground pixels need no texture samples.
  else if(height>=-penumbra*2.&&height<objectHeight*(anchor.y+.05)&&
     all(greaterThan(source,vec2(-.1)))&&all(lessThan(source,vec2(1.1)))) {
    vec2 alongX=vec2(penumbra/width,0.);
    vec2 alongZ=vec2(-shadowDirection.x*penumbra/(shadowDirection.y*width),-penumbra/(shadowDirection.y*objectHeight));
    castCoverage=foregroundAlpha(source)*.28;
    castCoverage+=(foregroundAlpha(source+alongX)+foregroundAlpha(source-alongX)+foregroundAlpha(source+alongZ)+foregroundAlpha(source-alongZ))*.12;
    castCoverage+=(foregroundAlpha(source+(alongX+alongZ)*.7)+foregroundAlpha(source-(alongX+alongZ)*.7)+
           foregroundAlpha(source+(alongX-alongZ)*.7)+foregroundAlpha(source-(alongX-alongZ)*.7))*.06;
    castCoverage*=smoothstep(-penumbra*2.,0.,height);
  }
  // Weight the current mask nearest the ground most strongly; lifting a foot fades its contact.
  float contact=0.;
  if(abs(delta.y)<shadowRadius*.8&&abs(delta.x)<width*1.1) {
    float u=anchor.x+delta.x/width;
    float support=max(max(foregroundAlpha(vec2(u,anchor.y-.003)),foregroundAlpha(vec2(u,anchor.y-.01))*.85),
                      max(foregroundAlpha(vec2(u,anchor.y-.02))*.55,foregroundAlpha(vec2(u,anchor.y-.035))*.2));
    float distanceToPlane=delta.y/max(shadowRadius*.32,.025);
    contact=support*exp(-distanceToPlane*distanceToPlane)*.95;
  }
  if(lightingEnabled)castCoverage*=castScale*groundVisibility(ground);   // no second shadow inside background shade
  return (1.-(1.-castCoverage*.88)*(1.-contact))*shadowOpacity;
}
void main() {
  vec2 screen = vec2(uv.x, 1.-uv.y);
  vec3 bg = texture(backgroundTexture,screen).rgb;
  vec3 color = linearize(bg);
  float sx=(screen.x*resolution.x-resolution.x*.5)/focal;
  float sy=(resolution.y*.5-screen.y*resolution.y)/focal;
  float dx=cameraRoll.x*sx-cameraRoll.y*sy;
  float dy=cameraRoll.y*sx+cameraRoll.x*sy;
  vec3 origin=vec3(0.,camera.x,camera.y);
  vec3 ray=vec3(dx,dy*camera.w-camera.z,-dy*camera.z-camera.w);
  float sceneDepth=mix(depthNear,depthFar,texture(depthTexture,screen).r);
  if (viewMode==3) { outputColor=vec4(vec3(hasDepth ? texture(depthTexture,screen).r : 1.),1.); return; }
  if (ray.y<-.00001) {
    float t=-origin.y/ray.y;
    vec2 ground=(origin+ray*t).xz;
    if (viewMode==0&&shadowOpacity>0.)color*=1.-animatedShadow(ground)*visibility(sceneDepth,t-.03);
    if (gridEnabled) {
      vec2 lines=abs(fract(ground-.5)-.5)/max(fwidth(ground),vec2(.0001));
      float line=1.-min(min(lines.x,lines.y),1.);
      color=mix(color,linearize(vec3(.35,.9,.72)),line*.28*visibility(sceneDepth,t-.03));
    }
  }
  float t=(objectPosition.y-origin.z)/ray.z;
  vec3 world=origin+ray*t;
  vec2 source=vec2((world.x-objectPosition.x)/(objectHeight*objectAspect)+anchor.x,anchor.y-world.y/objectHeight);
  bool inside=t>.05 && all(greaterThanEqual(source,vec2(0.))) && all(lessThanEqual(source,vec2(1.)));
  if (inside) {
    vec4 fg=texture(objectTexture,source);
    float alpha=foregroundAlpha(source);
    if(extraction==0 && viewMode!=1) {
      // Despill only the key's dominant channel, with strongest correction at mixed edges.
      float amount=spill*(1.-smoothstep(.5,.98,alpha));
      if(keyColor.g>max(keyColor.r,keyColor.b)) fg.g=mix(fg.g,min(fg.g,max(fg.r,fg.b)),amount);
      if(keyColor.b>max(keyColor.r,keyColor.g)) fg.b=mix(fg.b,min(fg.b,max(fg.r,fg.g)),amount);
      if(keyColor.r>max(keyColor.g,keyColor.b)) fg.r=mix(fg.r,min(fg.r,max(fg.g,fg.b)),amount);
    }
    float visible=visibility(sceneDepth,t);
    if(viewMode==2) { color=vec3(alpha*visible); }
    else {
      // Baseline: same placement and source, raw key/mask, sRGB blend, no shadow or exposure correction.
      vec3 foreground=harmonise(linearize(clamp(fg.rgb*exposure*vec3(1.+warmth*.15,1.,1.-warmth*.15),0.,1.)));
      if(viewMode==0&&lightingEnabled)foreground=relight(foreground,source,world.y,screen);
      if(viewMode==1) color=linearize(mix(bg,texture(objectTexture,source).rgb,alpha*visible));
      else color=foreground*(alpha*visible)+color*(1.-alpha*visible);
    }
  } else if(viewMode==2) color=vec3(0.);
  outputColor=vec4(encode(color),1.);
}
`;

export class Renderer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
    if (!gl) throw new Error('WebGL2 is required. Enable hardware acceleration or use a current Chrome, Firefox, or Edge browser.');
    this.gl = gl; this.textures = []; this.sources = new Map(); this.pendingQueries = [];
    this.maxTextureSize=gl.getParameter(gl.MAX_TEXTURE_SIZE);
    this.maxViewport=gl.getParameter(gl.MAX_VIEWPORT_DIMS);
    this.timer = gl.getExtension('EXT_disjoint_timer_query_webgl2');
    const compile = (type, source) => {
      const shader=gl.createShader(type); gl.shaderSource(shader,source); gl.compileShader(shader);
      if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      return shader;
    };
    this.program=gl.createProgram();
    const shaders=[compile(gl.VERTEX_SHADER,vertex),compile(gl.FRAGMENT_SHADER,fragment)];
    shaders.forEach((s)=>gl.attachShader(this.program,s)); gl.linkProgram(this.program);
    if(!gl.getProgramParameter(this.program,gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(this.program));
    shaders.forEach((s)=>gl.deleteShader(s)); gl.useProgram(this.program);
    const vertices=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,vertices);
    gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);
    const location=gl.getAttribLocation(this.program,'position'); gl.enableVertexAttribArray(location);
    gl.vertexAttribPointer(location,2,gl.FLOAT,false,0,0);
    this.uniforms = new Map();
    for(const [i,name] of ['backgroundTexture','objectTexture','maskTexture','depthTexture','geometryTexture','groundLightTexture'].entries()) {
      const texture=gl.createTexture(); this.textures.push(texture);
      gl.activeTexture(gl.TEXTURE0+i); gl.bindTexture(gl.TEXTURE_2D,texture);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array([255,255,255,255]));
      gl.uniform1i(this.location(name),i);
    }
    const debug=gl.getExtension('WEBGL_debug_renderer_info');
    this.device=debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  }
  location(name) {
    if(!this.uniforms.has(name)) this.uniforms.set(name,this.gl.getUniformLocation(this.program,name));
    return this.uniforms.get(name);
  }
  upload(index, source, version) {
    if(!source) return;
    if(source instanceof HTMLVideoElement && source.readyState<2) return;
    const previous=this.sources.get(index);
    const stamp=version ?? (source instanceof HTMLVideoElement ? (source.presentedFrames ?? source.currentTime) : source instanceof HTMLImageElement ? 0 : null);
    if(stamp!==null && previous?.source===source && previous?.stamp===stamp) return;
    const gl=this.gl; gl.activeTexture(gl.TEXTURE0+index); gl.bindTexture(gl.TEXTURE_2D,this.textures[index]);
    // Sources use top-left coordinates. The fragment shader performs the screen flip explicitly.
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL,false);
    const width=source.videoWidth || source.width; const height=source.videoHeight || source.height;
    if(width>this.maxTextureSize||height>this.maxTextureSize)throw new Error(`Source ${width}×${height} exceeds this GPU's texture limit (${this.maxTextureSize}). Use a smaller source video.`);
    if(previous?.width===width && previous?.height===height) gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,gl.RGBA,gl.UNSIGNED_BYTE,source);
    else gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,source);
    this.sources.set(index,{source,stamp,width,height});
    if(index===0)this.backgroundMipmaps=false;
  }
  // The light wrap samples a blurred background (mip level 4); mipmaps are built only while it is in use.
  backgroundMipmap(enabled) {
    const gl=this.gl;gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,this.textures[0]);
    if(enabled&&!this.backgroundMipmaps){gl.generateMipmap(gl.TEXTURE_2D);this.backgroundMipmaps=true;}
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,enabled?gl.LINEAR_MIPMAP_LINEAR:gl.LINEAR);
  }
  draw(scene, sources, state) {
    const gl=this.gl;
    if(scene.output.width>this.maxViewport[0]||scene.output.height>this.maxViewport[1])throw new Error('Output exceeds this GPU’s maximum viewport dimensions.');
    if(this.canvas.width!==scene.output.width || this.canvas.height!==scene.output.height) {
      this.canvas.width=scene.output.width; this.canvas.height=scene.output.height;
    }
    gl.viewport(0,0,this.canvas.width,this.canvas.height); gl.useProgram(this.program);
    let query=null;
    if(this.timer && this.pendingQueries.length<8) { query=gl.createQuery(); gl.beginQuery(this.timer.TIME_ELAPSED_EXT,query); }
    this.upload(0,sources.background,sources.backgroundVersion); this.upload(1,sources.object,sources.objectVersion);
    this.upload(2,sources.mask,sources.maskVersion); this.upload(3,sources.depth,sources.depthVersion);
    this.upload(4,sources.geometry,sources.geometryVersion); this.upload(5,sources.groundLight,sources.groundLightVersion);
    const lighting=scene.lighting, lit=!!lighting?.enabled;
    this.backgroundMipmap(lit&&lighting.wrap>0);
    const f=(name,v)=>gl.uniform1f(this.location(name),v);
    const i=(name,v)=>gl.uniform1i(this.location(name),v);
    gl.uniform2f(this.location('resolution'),this.canvas.width,this.canvas.height);
    gl.uniform2fv(this.location('objectPosition'),state.position); gl.uniform2fv(this.location('anchor'),state.anchor);
    gl.uniform3fv(this.location('keyColor'),scene.key.color);
    const {sin,cos,rollSin,rollCos}=cameraBasis(scene.camera);
    gl.uniform4f(this.location('camera'),scene.camera.height,scene.camera.distance,sin,cos);
    gl.uniform2f(this.location('cameraRoll'),rollCos,rollSin);
    f('focal',this.canvas.height/(2*Math.tan(scene.camera.fov*Math.PI/360)));
    f('objectHeight',scene.object.height/scene.object.referenceHeight); f('objectAspect',state.objectAspect);
    for(const name of ['tolerance','softness','spill']) f(name,scene.key[name]);
    f('shadowOpacity',scene.shadow.opacity); f('shadowRadius',scene.shadow.radius);
    gl.uniform2fv(this.location('shadowDirection'),scene.shadow.direction);f('shadowSoftness',scene.shadow.softness);
    f('exposure',scene.appearance.exposure); f('warmth',scene.appearance.warmth);
    f('depthNear',scene.occlusion.near); f('depthFar',scene.occlusion.far); f('depthSoftness',scene.occlusion.softness);
    i('extraction',['chroma','mask','alpha'].indexOf(scene.extraction)); i('hasDepth',!!sources.depth);
    f('contrast',scene.appearance.contrast??1); f('saturation',scene.appearance.saturation??1);
    i('lightingEnabled',lit); i('hasGeometry',!!sources.geometry); i('hasGroundLight',!!sources.groundLight&&!!lighting?.groundMap);
    i('shadowMode',scene.shadow.mode==='volume'&&sources.geometry?1:0);
    if(lighting){
      const L=lighting.key.direction, lum=(c)=>.2126*c[0]+.7152*c[1]+.0722*c[2];
      const key=lum(lighting.key.color), ambient=lum(lighting.ambient);
      i('selfShadowEnabled',lighting.selfShadow); i('marchSteps',Math.round(lighting.steps));
      f('lightStrength',lighting.strength); f('delight',lighting.delight); f('wrapAmount',lighting.wrap); f('contactAO',lighting.contactAO);
      f('depthRange',lighting.geometry.depthRange); f('thicknessRange',lighting.geometry.thicknessRange*lighting.thickness.factor);
      // Normalise by the mean shading of the subject's visible (camera-facing) hemisphere in full sun:
      // E[max(n . L, 0)] over that hemisphere is (1 + L.z) / 4. Harmonised exposure then holds in sun for any light
      // direction (a backlit subject keeps a bright rim instead of turning black); ground-map shade still darkens it.
      f('lightNorm',Math.max(.05,ambient+key*(1+L[2])/4));
      // Cast shadows weaken as the key light's share of the light falls (overcast scenes keep mostly contact shadow).
      f('castScale',Math.min(1,(key*L[1])/Math.max(1e-3,ambient+key*L[1])/.7));
      gl.uniform3fv(this.location('keyDirection'),L); gl.uniform3fv(this.location('lightColor'),lighting.key.color);
      gl.uniform3fv(this.location('ambientColor'),lighting.ambient); gl.uniform4fv(this.location('sourceSH'),lighting.source.sh);
      gl.uniform2fv(this.location('lightGround'),lightGroundOffset(L));
      gl.uniform4fv(this.location('groundBounds'),lighting.groundMap?.bounds??[0,0,1,1]);
    }
    const geometry=this.sources.get(4);
    gl.uniform2f(this.location('geometryTexel'),1/(geometry?.width||1),1/(geometry?.height||1));
    i('occlusionEnabled',scene.occlusion.enabled); i('gridEnabled',state.grid); i('viewMode',state.viewMode);
    gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
    if(query) { gl.endQuery(this.timer.TIME_ELAPSED_EXT); this.pendingQueries.push(query); }
    let gpu=null;
    while(this.pendingQueries.length && gl.getQueryParameter(this.pendingQueries[0],gl.QUERY_RESULT_AVAILABLE)) {
      const ready=this.pendingQueries.shift();
      if(!gl.getParameter(this.timer.GPU_DISJOINT_EXT)) gpu=gl.getQueryParameter(ready,gl.QUERY_RESULT)/1e6;
      gl.deleteQuery(ready);
    }
    return gpu;
  }
  readPixel(x,y) {
    const result=new Uint8Array(4);
    this.gl.readPixels(x,this.canvas.height-1-y,1,1,this.gl.RGBA,this.gl.UNSIGNED_BYTE,result);
    return [...result];
  }
}
