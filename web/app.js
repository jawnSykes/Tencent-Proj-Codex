import { mergeScene, move, anchorAt, trajectoryAt, FrameMetrics, lightAngles, lightFromAngles, shadowFromLight } from './core.js';
import { Renderer } from './renderer.js';
import { DemoSources, recordDemoPair } from './demo.js';
import { VideoPair, loadVideo, loadImage } from './media.js';
import { fetchCatalog } from './examples.js';

const $=(id)=>document.getElementById(id);
const state={scene:mergeScene(),position:[0,0],time:0,playing:true,grid:false,viewMode:0,trajectory:false,busy:false,activeDemo:true,keys:new Set(),benchmark:null};
const metrics=new FrameMetrics();const recent=new FrameMetrics(120);
const pair=new VideoPair();const demo=new DemoSources();let renderer;
let last=performance.now(),lastUI=0,depthCanvas=null,depthVersion=0,lastReport=null;
let seekPending=null,seeking=false,actionEpoch=0;
let lastRenderKey='';
let lastGpuSample=null;
let examples=[],selectedExampleId=null;

function status(message,error=false){$('status').textContent=message;$('status').classList.toggle('error',error);}
function reportError(error){console.error(error);status(error.message||String(error),true);}
function timeLabel(t){return `${Math.floor(t/60)}:${String(Math.floor(t%60)).padStart(2,'0')}`;}
function duration(){return state.activeDemo?state.scene.playback.duration:pair.duration;}
function download(blob,name){const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),10000);}
function jsonDownload(value,name){download(new Blob([JSON.stringify(value,null,2)+'\n'],{type:'application/json'}),name);}
function dimensions(element){return [element.videoWidth||element.width,element.videoHeight||element.height];}
function trajectoryPosition(){const offset=trajectoryAt(state.time,state.scene.object.speed);return offset.map((value,index)=>value+state.scene.object.position[index]);}
function loadedSources(){return state.activeDemo?demo.sources():pair.sources();}
function buildLayerDepth(){
  depthCanvas=null;depthVersion++;
  if(!state.scene.layers.length)return;
  depthCanvas=document.createElement('canvas');depthCanvas.width=state.scene.output.width;depthCanvas.height=state.scene.output.height;
  const c=depthCanvas.getContext('2d');c.fillStyle='white';c.fillRect(0,0,depthCanvas.width,depthCanvas.height);
  // Far-to-near painting gives the nearest polygon priority in overlaps.
  for(const layer of [...state.scene.layers].sort((a,b)=>b.depth-a.depth)){
    const value=Math.round(Math.max(0,Math.min(1,(layer.depth-state.scene.occlusion.near)/(state.scene.occlusion.far-state.scene.occlusion.near)))*255);
    c.fillStyle=`rgb(${value},${value},${value})`;c.beginPath();
    layer.polygon.forEach(([x,y],i)=>c[i?'lineTo':'moveTo'](x*depthCanvas.width,y*depthCanvas.height));c.closePath();c.fill();
  }
}
function updateControls(){
  const s=state.scene;
  for(const [id,value] of Object.entries({tolerance:s.key.tolerance,softness:s.key.softness,height:s.object.height,shadow:s.shadow.opacity,exposure:s.appearance.exposure})){
    $(id).value=value;$(`${id}-value`).value=Number(value).toFixed(2);
  }
  $('key-color').value='#'+s.key.color.map((c)=>Math.round(c*255).toString(16).padStart(2,'0')).join('');
  $('anchor-x').value=s.object.anchor[0];$('anchor-y').value=s.object.anchor[1];
  $('camera-height').value=s.camera.height;$('camera-distance').value=s.camera.distance;$('camera-fov').value=s.camera.fov;
  $('extraction').value=s.extraction;$('chroma-controls').hidden=s.extraction!=='chroma';
  $('occlusion').checked=s.occlusion.enabled;$('loop').checked=s.playback.loop;
  $('scene-name').textContent=s.name;$('resolution-label').textContent=`${s.output.width} × ${s.output.height}`;
  $('output-size').innerHTML=`${Math.min(s.output.width,s.output.height)}<small> p</small>`;
  $('timeline').max=duration();
  const l=s.lighting,geometry=!!pair.items.geometry&&!state.activeDemo;
  $('lighting-enabled').checked=l.enabled;$('shadow-mode').value=s.shadow.mode;$('self-shadow').checked=l.selfShadow;
  $('shadow-mode').querySelector('[value=volume]').disabled=!geometry;$('self-shadow').disabled=!geometry;
  const angles=lightAngles(l.key.direction);
  for(const [id,value,digits] of [['light-strength',l.strength,2],['delight',l.delight,2],['wrap',l.wrap,2],['contact-ao',l.contactAO,2],
    ['contrast',s.appearance.contrast,2],['saturation',s.appearance.saturation,2],['key-azimuth',angles.azimuth,0],['key-elevation',angles.elevation,0]]){
    $(id).value=value;$(`${id}-value`).value=Number(value).toFixed(digits);
  }
  const estimate=s.preparation?.lighting?.key;
  const geometryNote=geometry?'Subject geometry loaded: per-pixel normals, volume shadow and self-shadowing are available.'
    :'No subject geometry: relighting treats the subject as a flat card; volume shadow and self-shadowing need a scene built with tools/build_scene.py.';
  $('lighting-info').textContent=`${geometryNote} `+(estimate?`Key light ${estimate.estimated?'estimated from the background':'default ('+estimate.reason+')'}${s.preparation.lighting.shadow?.warning?'. '+s.preparation.lighting.shadow.warning:''}. Azimuth 0 = light from behind the camera.`
    :'Azimuth 0 = light from behind the camera.');
}
function updateSourceLabels(){
  const example=examples.find((item)=>item.id===selectedExampleId);
  const synthetic=state.scene.preparation?.seed===127;
  $('mode-badge').textContent=state.activeDemo?'SYNTHETIC STUDY':example?.kind==='real'?'REAL FOOTAGE':example?.kind==='local'?'LOCAL FOOTAGE':synthetic?'DEMO VIDEO PAIR':'VIDEO PAIR';
  $('source-label').textContent=state.activeDemo?'GENERATED SCENE · NO COURSE FOOTAGE':example?.kind==='real'?'REAL VIDEO PAIR · '+example.motion.toUpperCase():example?.kind==='local'?'LOCAL BACKGROUND · '+example.motion.toUpperCase():synthetic?'SYNTHETIC VIDEO PAIR · KNOWN GEOMETRY':'VIDEO COMPOSITE · LOCAL SOURCES';
  $('example-description').textContent=example?.description||(state.activeDemo?'Animated garden study. Use WASD while the toy waves and steps.':'Your local video pair. Source animation plays independently of WASD movement.');
  $('source-credits').hidden=!['real','local'].includes(example?.kind);
  document.querySelectorAll('[data-example]').forEach((button)=>{const active=button.dataset.example===selectedExampleId;button.classList.toggle('selected',active);button.setAttribute('aria-pressed',String(active));});
  $('background-name').textContent=pair.items.background?.name||'Generated garden';
  $('object-name').textContent=pair.items.object?.name||'Animated toy · green screen';
  $('mask-name').textContent=pair.items.mask?.name||'White = object · black = background. Must match the object video.';
  $('depth-name').textContent=pair.items.depth?.name||(state.activeDemo?'Demo post has known depth.':'No depth loaded. Load depth or use scene polygons for occlusion.');
}
async function setPlaying(value){
  if(value&&state.time>=duration()-.02)await seek(0);
  if(!state.activeDemo){if(value)await pair.play();else pair.pause();}
  state.playing=value;last=performance.now();$('play').textContent=value?'Ⅱ':'▶';$('play').setAttribute('aria-label',value?'Pause playback':'Play');
  $('motion-state').textContent=value?'Foreground animating':'Animation paused';$('motion-state').classList.toggle('paused',!value);
}
async function seek(value){
  state.time=Math.max(0,Math.min(duration(),value));
  if(!state.activeDemo){await pair.seek(state.time);if(state.playing)await pair.play();}
  if(state.trajectory)state.position=trajectoryPosition();
  $('timeline').value=state.time;$('time-label').textContent=`${timeLabel(state.time)} / ${timeLabel(duration())}`;
  last=performance.now();
}
async function drainSeek(){
  if(seeking)return;seeking=true;
  try{while(seekPending!==null){const value=seekPending;seekPending=null;await seek(value);}}
  catch(error){reportError(error);}finally{seeking=false;}
}
function validateAux(items){
  const object=items.object?.element;
  if(items.mask&&object){
    const mask=items.mask.element;
    if(mask.videoWidth!==object.videoWidth||mask.videoHeight!==object.videoHeight)throw new Error('Mask dimensions must exactly match the object video.');
    if(Math.abs(mask.duration-object.duration)>.15)throw new Error('Mask duration must match the object video within 150 ms.');
  }
  if(items.geometry&&object){
    const geometry=items.geometry.element;
    if(geometry.videoWidth!==object.videoWidth||geometry.videoHeight!==object.videoHeight)throw new Error('Geometry dimensions must exactly match the object video.');
    if(Math.abs(geometry.duration-object.duration)>.15)throw new Error('Geometry duration must match the object video within 150 ms.');
  }
  const depth=items.depth?.element,bg=items.background?.element;
  if(depth&&bg){
    const [w,h]=dimensions(depth);
    if(Math.abs(w/h-bg.videoWidth/bg.videoHeight)>.01)throw new Error('Depth and background must have the same aspect ratio.');
    if(depth instanceof HTMLVideoElement&&Math.abs(depth.duration-bg.duration)>.15)throw new Error('Depth video duration must match the background video within 150 ms.');
  }
}
async function withBusy(callback){
  if(state.busy)return;state.busy=true;$('loading').hidden=false;
  document.querySelectorAll('[data-example]').forEach((button)=>{button.disabled=true;});
  const epoch=++actionEpoch;
  try{await callback(epoch);}catch(error){reportError(error);}finally{state.busy=false;$('loading').hidden=true;last=performance.now();document.querySelectorAll('[data-example]').forEach((button)=>{button.disabled=false;});}
}
async function loadSource(name,file){
  if(!file)return;
  await withBusy(async()=>{
    const item=name==='depth'&&file.type.startsWith('image/')?await loadImage(file):await loadVideo(file);
    const candidate={...pair.items,[name]:item};
    if(name==='object'){delete candidate.mask;delete candidate.geometry;}
    if(name==='background'){delete candidate.depth;delete candidate.groundLight;}
    try{validateAux(candidate);}catch(error){item.dispose();throw error;}
    await setPlaying(false);
    if(name==='object'&&pair.items.mask){pair.items.mask.dispose();delete pair.items.mask;if(state.scene.extraction==='mask')state.scene.extraction='chroma';}
    if(name==='object'&&pair.items.geometry){pair.items.geometry.dispose();delete pair.items.geometry;state.scene.shadow.mode='silhouette';}
    if(name==='background'&&pair.items.depth){pair.items.depth.dispose();delete pair.items.depth;}
    if(name==='background'&&pair.items.groundLight){pair.items.groundLight.dispose();delete pair.items.groundLight;state.scene.lighting.groundMap=null;}
    pair.replace(name,item);
    if(name==='background'){
      const ratio=item.element.videoWidth/item.element.videoHeight;
      state.scene.output={width:Math.round(720*Math.max(ratio,1)),height:Math.round(720*Math.max(1/ratio,1))};
      state.scene.preparation=null;
    }
    if(name==='object'){state.scene.object.anchors=[];state.scene.preparation=null;}
    if(name==='mask')state.scene.extraction='mask';
    if(pair.ready){
      selectedExampleId=null;
      state.activeDemo=false;state.scene.name='Untitled scene';
      if(name==='background')state.scene.layers=[];
      buildLayerDepth();await seek(0);await setPlaying(true);
      status('Video pair loaded. Calibrate the ground grid, extraction, and contact anchor before evaluating.');
    }else status('First source loaded. Load the other video to activate your pair.');
    metrics.reset();recent.reset();updateControls();updateSourceLabels();
  });
}
async function loadBundle(manifest,resolveAsset){
  const scene=mergeScene(manifest),items={};
  if(!scene.media.background||!scene.media.object)throw new Error('A scene bundle needs media.background and media.object.');
  try{
    if(scene.lighting.groundMap&&!scene.media.groundLight)scene.media.groundLight=scene.lighting.groundMap.src;
    for(const key of ['background','object','mask','depth','geometry','groundLight']){
      const name=scene.media[key];if(!name)continue;
      const asset=resolveAsset(name);
      if(!asset)throw new Error(`Missing scene asset: ${name}. Select the manifest and all media files together.`);
      const isImage=key==='groundLight'||key==='depth'&&(typeof asset==='string'?/\.(png|jpg|jpeg|webp)$/i.test(asset):asset.type.startsWith('image/'));
      items[key]=await (isImage?loadImage:loadVideo)(asset);
    }
    if(scene.extraction==='mask'&&!items.mask)throw new Error('Mask extraction requires media.mask.');
    if(scene.shadow.mode==='volume'&&!items.geometry)scene.shadow.mode='silhouette';   // volume needs the geometry stream
    validateAux(items);
    const bg=items.background.element;
    if(Math.abs(scene.output.width/scene.output.height-bg.videoWidth/bg.videoHeight)>.01)throw new Error('Output and background aspect ratios must match. Set output dimensions in the scene manifest.');
  }catch(error){Object.values(items).forEach((x)=>x.dispose());throw error;}
  pair.dispose();Object.entries(items).forEach(([key,value])=>pair.replace(key,value));
  selectedExampleId=null;
  state.scene=scene;state.position=[...scene.object.position];state.time=0;state.trajectory=false;state.activeDemo=false;
  buildLayerDepth();updateControls();updateSourceLabels();metrics.reset();recent.reset();await setPlaying(true);
  status(`Loaded “${scene.name}”. WASD moves the object; R restores its starting position.`);
}
async function loadExample(id){
  const example=examples.find((item)=>item.id===id);
  if(!example)throw new Error(`Unknown example: ${id}`);
  const manifestURL=new URL(example.manifest,location.href);
  const response=await fetch(manifestURL);
  if(!response.ok)throw new Error(`Unable to load ${example.title}.`);
  await loadBundle(await response.json(),(name)=>new URL(name,manifestURL).href);
  selectedExampleId=id;updateSourceLabels();
  const url=new URL(location.href);url.searchParams.delete('procedural');url.searchParams.delete('demo-video');url.searchParams.set('example',id);history.replaceState(null,'',url);
  status(`${example.title}. ${example.motion}. Foreground animation loops while WASD moves it along the ground.`);
  $('composition').focus({preventScroll:true});
}
async function initializeExamples(){
  const catalog=await fetchCatalog();examples=catalog.examples;
  const library=$('example-library');
  for(const item of examples){
    const button=document.createElement('button');button.className='example-card';button.dataset.example=item.id;button.setAttribute('aria-pressed','false');
    const image=document.createElement('img');image.src=item.poster;image.alt='';image.loading='lazy';
    const copy=document.createElement('span');copy.className='example-copy';
    const title=document.createElement('strong');title.textContent=item.title;
    const detail=document.createElement('small');detail.textContent=item.kind==='real'?`REAL FOOTAGE · ${item.motion}`:item.kind==='local'?`LOCAL · ${item.motion}`:'SYNTHETIC · Wave & step';
    copy.append(title,detail);button.append(image,copy);button.onclick=()=>withBusy(()=>loadExample(item.id));library.append(button);
  }
  $('library-count').textContent=`${examples.length} pairs · animated foregrounds`;
  const params=new URLSearchParams(location.search);
  if(params.has('procedural')){state.scene.playback.loop=true;updateControls();return;}
  const id=params.get('example')||(params.has('demo-video')?'garden':catalog.default);
  await withBusy(()=>loadExample(id));
}
function report(){
  const result=metrics.summary();
  return {
    schemaVersion:1,createdAt:new Date().toISOString(),scene:state.scene.name,
    source:state.activeDemo?'procedural synthetic canvases':'decoded video pair',device:renderer.device,userAgent:navigator.userAgent,
    configuration:structuredClone(state.scene),viewMode:['composite','baseline','alpha','depth'][state.viewMode],
    position:[...state.position],playbackTime:state.time,
    output:state.scene.output,trajectory:state.trajectory,measurements:result,media:pair.quality(),syncCorrections:pair.syncCorrections,
    notes:[
      'Display intervals cover the browser animation/presentation schedule, including stalls; decoder activity is asynchronous.',
      'CPU time covers per-frame input, source synchronization, demo generation (if active), texture uploads and draw submission. GPU query includes uploads/draw when available.',
      'These are browser diagnostics, not a course GPU acceptance result. Scanout and input-to-photon latency are not measured.',
      'Baseline mode is an in-app alpha-compositing reference; it is not an independently approved course baseline.',
    ],courseAcceptance:{clipsAvailable:false,gpuSpecified:false,minimumFPS:null,passed:null},
  };
}
async function startTrajectory(benchmark=false){
  await setPlaying(false);await seek(0);state.position=[...state.scene.object.position];state.trajectory=true;
  if(benchmark){
    state.viewMode=0;
    document.querySelectorAll('[data-view]').forEach((button)=>{button.classList.toggle('active',button.dataset.view==='0');button.setAttribute('aria-pressed',String(button.dataset.view==='0'));});
  }
  state.scene.playback.loop=benchmark?true:state.scene.playback.loop;$('loop').checked=state.scene.playback.loop;
  await setPlaying(true);metrics.reset();recent.reset();
  if(benchmark){state.benchmark={start:performance.now(),duration:8000};$('benchmark').disabled=true;status('Benchmark running for 8 seconds. Keep this tab visible.');}
  else status('Replaying: hold → right → left → away → toward → hold. Manual movement cancels the trajectory.');
}
function finishBenchmark(){
  state.benchmark=null;$('benchmark').disabled=false;lastReport=report();
  const r=lastReport.measurements;
  status(`Benchmark complete: ${r.fps.toFixed(1)} display FPS; p95 ${r.frameIntervalMs.p95.toFixed(1)} ms. Export the report for timing scope and decoder statistics.`);
}

function frame(now){
  const interval=now-last;last=now;const start=performance.now();
  try{
    if(!state.busy&&!seeking){
      if(state.playing){
        if(state.activeDemo)state.time+=Math.min(interval/1000,.25);else{pair.synchronize();state.time=pair.time;}
        if(state.time>=duration()-.01){
          if(state.scene.playback.loop){if(state.activeDemo)state.time=0;else if(!seekPending){seekPending=0;drainSeek();}}
          else{state.time=duration();setPlaying(false).catch(reportError);}
        }
      }
      if(state.trajectory)state.position=trajectoryPosition();
      else state.position=move(state.position,state.keys,Math.min(interval/1000,.1),state.scene.object.speed,state.scene.camera);
      if(state.activeDemo)demo.draw(state.time,state.scene);
      const sources=loadedSources();if(!sources.depth&&depthCanvas){sources.depth=depthCanvas;sources.depthVersion=depthVersion;}
      const object=sources.object;
      const objectTime=state.activeDemo?state.time:(object.presentedTime??object.currentTime);
      const renderKey=JSON.stringify([state.scene,state.time,state.position,state.grid,state.viewMode,
        ...['background','object','mask','depth','geometry'].map((key)=>sources[key]?.presentedFrames)]);
      let gpu=null;
      if(state.playing||lastRenderKey!==renderKey){
        lastRenderKey=renderKey;
        gpu=renderer.draw(state.scene,sources,{position:state.position,anchor:anchorAt(state.scene.object.anchors,objectTime,state.scene.object.anchor),objectAspect:dimensions(object)[0]/dimensions(object)[1],grid:state.grid,viewMode:state.viewMode});
        if(gpu!==null)lastGpuSample=gpu;
      }
      const cpu=performance.now()-start;
      if(state.playing&&!document.hidden&&interval>0){metrics.push(interval,cpu,gpu);if(recent.intervals.length>=120)recent.reset();recent.push(interval,cpu,gpu);}
      if(now-lastUI>250){
        const r=recent.summary();$('fps').innerHTML=`${r.frames>=5?r.fps.toFixed(0):'—'}<small> FPS</small>`;$('frame-time').innerHTML=`${r.frames>=5?r.frameIntervalMs.p95.toFixed(1):'—'}<small> ms</small>`;
        $('gpu-time').innerHTML=`${lastGpuSample===null?'—':lastGpuSample.toFixed(1)}<small> ms</small>`;
        $('position-label').textContent=`X ${state.position[0].toFixed(2)} / Z ${state.position[1].toFixed(2)}`;
        if(!seeking)$('timeline').value=state.time;
        $('time-label').textContent=`${timeLabel(state.time)} / ${timeLabel(duration())}`;lastUI=now;
      }
      if(state.benchmark&&now-state.benchmark.start>=state.benchmark.duration)finishBenchmark();
    }
  }catch(error){state.playing=false;pair.pause();reportError(error);return;}
  requestAnimationFrame(frame);
}

function wire(){
  const safe=(callback)=>(event)=>Promise.resolve().then(()=>callback(event)).catch(reportError);
  $('play').onclick=safe(()=>setPlaying(!state.playing));$('restart').onclick=safe(()=>seek(0));
  $('timeline').oninput=(event)=>{seekPending=Number(event.target.value);drainSeek();};
  $('loop').onchange=(e)=>{state.scene.playback.loop=e.target.checked;};$('grid').onchange=(e)=>{state.grid=e.target.checked;};
  document.querySelectorAll('[data-view]').forEach((b)=>b.onclick=()=>{
    state.viewMode=Number(b.dataset.view);document.querySelectorAll('[data-view]').forEach((x)=>{x.classList.toggle('active',x===b);x.setAttribute('aria-pressed',String(x===b));});
  });
  for(const name of ['background','object','mask','depth'])$(name+'-file').onchange=safe((e)=>loadSource(name,e.target.files[0]));
  $('bundle-file').onchange=safe((event)=>withBusy(async()=>{
    const files=[...event.target.files],manifest=files.find((f)=>f.name.endsWith('.json'));
    if(!manifest)throw new Error('Select a scene JSON manifest and its media files.');
    const names=new Map(files.map((file)=>[file.name,file]));
    if(names.size!==files.length)throw new Error('Bundle assets need distinct file names.');
    await loadBundle(JSON.parse(await manifest.text()),(name)=>names.get(name.split('/').pop()));
  }));
  for(const [id,section,key] of [['tolerance','key','tolerance'],['softness','key','softness'],['height','object','height'],['shadow','shadow','opacity'],['exposure','appearance','exposure']]){
    $(id).oninput=(e)=>{state.scene[section][key]=Number(e.target.value);$(`${id}-value`).value=Number(e.target.value).toFixed(2);};
  }
  for(const [id,section,key] of [['light-strength','lighting','strength'],['delight','lighting','delight'],['wrap','lighting','wrap'],
    ['contact-ao','lighting','contactAO'],['contrast','appearance','contrast'],['saturation','appearance','saturation']]){
    $(id).oninput=(e)=>{state.scene[section][key]=Number(e.target.value);$(`${id}-value`).value=Number(e.target.value).toFixed(2);};
  }
  for(const id of ['key-azimuth','key-elevation'])$(id).oninput=()=>{
    const direction=lightFromAngles(Number($('key-azimuth').value),Number($('key-elevation').value));
    state.scene.lighting.key.direction=direction;state.scene.shadow.direction=shadowFromLight(direction);state.scene.shadow.directionSource='manual';
    $('key-azimuth-value').value=$('key-azimuth').value;$('key-elevation-value').value=$('key-elevation').value;
  };
  $('lighting-enabled').onchange=(e)=>{state.scene.lighting.enabled=e.target.checked;};
  $('self-shadow').onchange=(e)=>{state.scene.lighting.selfShadow=e.target.checked;};
  $('shadow-mode').onchange=(e)=>{
    if(e.target.value==='volume'&&!pair.items.geometry){e.target.value='silhouette';status('The volume shadow needs a subject geometry stream (tools/build_scene.py).',true);return;}
    state.scene.shadow.mode=e.target.value;
  };
  $('key-color').oninput=(e)=>{state.scene.key.color=[1,3,5].map((i)=>parseInt(e.target.value.slice(i,i+2),16)/255);};
  $('extraction').onchange=(e)=>{
    if(e.target.value==='mask'&&!pair.items.mask){e.target.value=state.scene.extraction;status('Load a matching alpha mask video before selecting mask extraction.',true);return;}
    state.scene.extraction=e.target.value;$('chroma-controls').hidden=e.target.value!=='chroma';
  };
  for(const [id,index] of [['anchor-x',0],['anchor-y',1]])$(id).onchange=(e)=>{
    const v=Number(e.target.value);if(!Number.isFinite(v)||v<0||v>1){updateControls();return;}
    state.scene.object.anchor[index]=v;state.scene.object.anchors=[];
  };
  for(const [id,key] of [['camera-height','height'],['camera-distance','distance'],['camera-fov','fov']])$(id).onchange=(e)=>{
    try{const candidate=structuredClone(state.scene);candidate.camera[key]=Number(e.target.value);state.scene=mergeScene(candidate);demo.lastFrame=-1;}
    catch(error){reportError(error);}updateControls();
  };
  $('occlusion').onchange=(e)=>{state.scene.occlusion.enabled=e.target.checked;};
  $('snapshot').onclick=()=>{$('composition').toBlob((blob)=>{if(blob)download(blob,'grounded-frame.png');});};
  $('export-scene').onclick=()=>{
    const scene=structuredClone(state.scene);scene.object.position=[...state.position];
    scene.media=Object.fromEntries(Object.entries(pair.items).map(([key,item])=>[key,item.name]));
    jsonDownload(scene,'scene.json');status('Scene settings saved. Keep the original media files with the manifest to reload it.');
  };
  $('trajectory').onclick=safe(()=>startTrajectory());$('benchmark').onclick=safe(()=>startTrajectory(true));
  $('export-report').onclick=()=>jsonDownload(lastReport||report(),'grounded-report.json');
  $('demo').onclick=safe(()=>withBusy(async()=>{
    pair.dispose();state.scene=mergeScene();state.scene.playback.loop=true;selectedExampleId=null;state.position=[0,0];state.time=0;state.activeDemo=true;state.trajectory=false;
    buildLayerDepth();metrics.reset();recent.reset();updateControls();updateSourceLabels();await setPlaying(true);status('Synthetic demo restored.');
  }));
  $('make-demo').onclick=safe(()=>withBusy(async()=>{
    await setPlaying(false);status('Encoding the animated video pair and diagnostic depth. Please keep this tab open.');
    const scene=mergeScene();const clips=await recordDemoPair(scene,4);
    scene.name='Garden video pair';scene.media={background:'garden.webm',object:'toy.webm',depth:'depth.webm'};
    for(const [key,blob] of Object.entries(clips))download(blob,scene.media[key]);jsonDownload(scene,'scene.json');
    await loadBundle(scene,(name)=>new File([clips[Object.keys(scene.media).find((k)=>scene.media[k]===name)]],name,{type:'video/webm'}));
    status('Real demo video pair loaded. Downloaded clips and manifest can be reloaded together.');
  }));
  window.addEventListener('keydown',(event)=>{
    if(['INPUT','SELECT','TEXTAREA','BUTTON','SUMMARY'].includes(event.target.tagName)||event.ctrlKey||event.metaKey||event.altKey)return;
    if(['KeyW','KeyA','KeyS','KeyD'].includes(event.code)){event.preventDefault();state.keys.add(event.code);state.trajectory=false;}
    if(event.code==='KeyR'){state.position=[...state.scene.object.position];state.trajectory=false;}
    if(event.code==='Space'&&!event.repeat){event.preventDefault();setPlaying(!state.playing).catch(reportError);}
  });
  window.addEventListener('keyup',(e)=>state.keys.delete(e.code));window.addEventListener('blur',()=>state.keys.clear());
  document.addEventListener('visibilitychange',()=>{
    state.keys.clear();last=performance.now();
    if(document.hidden){setPlaying(false).catch(reportError);if(state.benchmark){state.benchmark=null;$('benchmark').disabled=false;status('Benchmark cancelled because the tab was hidden. Keep it visible and rerun.',true);}}
  });
  $('composition').addEventListener('webglcontextlost',(e)=>{e.preventDefault();setPlaying(false).catch(reportError);status('The GPU context was lost. Reload the page to restore the compositor.',true);});
}

try{
  renderer=new Renderer($('composition'));wire();updateControls();updateSourceLabels();demo.draw(0,state.scene);requestAnimationFrame(frame);
  // Small public API supports deterministic tests and reproducible external evaluation.
  window.grounded={state,pair,renderer,report,seek,setPlaying,loadBundle,recordDemoPair,loadExample,get examples(){return examples;},
    async renderAt(time,position=[0,0]){await setPlaying(false);await seek(time);state.position=[...position];demo.lastFrame=-1;await new Promise(requestAnimationFrame);await new Promise(requestAnimationFrame);},
    exportReport:()=>jsonDownload(report(),'grounded-report.json')};
  initializeExamples().catch(reportError);
}catch(error){reportError(error);$('loading').hidden=true;}
