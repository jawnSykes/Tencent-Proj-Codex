import { cameraBasis } from './core.js';

const vertex = `#version 300 es
in vec2 position;
out vec2 uv;
void main() { uv = position * 0.5 + 0.5; gl_Position = vec4(position, 0., 1.); }
`;
const fragment = `#version 300 es
precision highp float;
in vec2 uv;
out vec4 outputColor;
uniform sampler2D backgroundTexture, objectTexture, maskTexture, depthTexture;
uniform vec2 resolution, objectPosition, anchor, shadowDirection;
uniform vec3 keyColor;
uniform vec4 camera; // height, distance, sin(pitch), cos(pitch)
uniform vec2 cameraRoll; // cos(roll), sin(roll); matches core.js unprojectGround
uniform float focal, objectHeight, objectAspect, tolerance, softness, spill;
uniform float shadowOpacity, shadowRadius, shadowSoftness, exposure, warmth, depthNear, depthFar, depthSoftness;
uniform int extraction, viewMode;
uniform bool hasDepth, occlusionEnabled, gridEnabled;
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
  // Invert the projected upright silhouette. Most ground pixels need no texture samples.
  if(height>=-penumbra*2.&&height<objectHeight*(anchor.y+.05)&&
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
      vec3 foreground=linearize(clamp(fg.rgb*exposure*vec3(1.+warmth*.15,1.,1.-warmth*.15),0.,1.));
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
    for(const [i,name] of ['backgroundTexture','objectTexture','maskTexture','depthTexture'].entries()) {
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
