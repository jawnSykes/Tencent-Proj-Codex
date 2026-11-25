import { project } from './core.js';
import { muxWebM } from './webm.js';

const canvas=(w,h)=>{ const c=document.createElement('canvas'); c.width=w;c.height=h;return c; };
const seeded=(seed)=>()=>{ seed=(seed*1664525+1013904223)>>>0;return seed/4294967296; };

export class DemoSources {
  constructor() {
    this.background=canvas(1280,720); this.object=canvas(384,512); this.depth=canvas(1280,720);
    this.base=canvas(1280,720); this.drawBase();
    this.lastFrame=-1;
  }
  drawBase() {
    const c=this.base.getContext('2d'); const random=seeded(127);
    let g=c.createLinearGradient(0,0,0,720);g.addColorStop(0,'#a0c8cc');g.addColorStop(.35,'#dbe3c8');g.addColorStop(.36,'#789c66');g.addColorStop(1,'#384f35');
    c.fillStyle=g;c.fillRect(0,0,1280,720);
    c.fillStyle='#5d7e5f';c.beginPath();c.moveTo(0,265);
    for(let x=0;x<=1280;x+=12)c.lineTo(x,230+Math.sin(x*.006)*30+Math.sin(x*.023)*12);
    c.lineTo(1280,360);c.lineTo(0,360);c.fill();
    c.fillStyle='#a6aa85';c.beginPath();c.moveTo(780,262);c.lineTo(915,262);c.lineTo(1280,720);c.lineTo(1050,720);c.closePath();c.fill();
    // Fixed noise gives the scene fine detail without temporal shimmer.
    for(let j=0;j<20000;j++) {
      const x=random()*1280,y=270+random()*450;
      if(x>780+(y-262)*.6)continue;
      const s=(y-180)/400;
      c.strokeStyle=random()>.5?'#80916155':'#223d3666';c.lineWidth=.7;
      c.beginPath();c.moveTo(x,y);c.lineTo(x+(random()-.5)*4*s,y-4*s);c.stroke();
    }
    c.fillStyle='#f0e9ce';c.fillRect(53,210,285,12);c.fillRect(53,255,285,10);
    for(const x of [62,148,234,320]) { c.fillRect(x,195,9,95); }
    c.fillStyle='#4c6c51';
    for(let j=0;j<24;j++) {const x=350+j*29; c.beginPath();c.ellipse(x,259+Math.sin(j)*7,31,24,0,0,Math.PI*2);c.fill();}
  }
  draw(time,scene) {
    const frame=Math.floor(time*30+1e-6);
    if(frame===this.lastFrame && this.cameraKey===JSON.stringify(scene.camera))return;
    this.lastFrame=frame;this.cameraKey=JSON.stringify(scene.camera);
    const c=this.background.getContext('2d');c.drawImage(this.base,0,0);
    // Gently animated flowers make background playback observable.
    for(let j=0;j<18;j++) {
      const x=70+j*39,y=440+(j%4)*56,dx=Math.sin(time*1.8+j)*3;
      c.strokeStyle='#7c9b57';c.lineWidth=1.6;c.beginPath();c.moveTo(x,y);c.quadraticCurveTo(x+dx,y-11,x+dx,y-20);c.stroke();
      c.fillStyle=j%3?'#d9c988':'#f0dcc8';c.beginPath();c.arc(x+dx,y-21,2.4,0,Math.PI*2);c.fill();
    }
    // The foreground post has a known camera-space depth and is also in the RGB video.
    const p=project([1.55,0,1.25],scene.camera,scene.output);
    const top=project([1.55,2.4,1.25],scene.camera,scene.output);
    const d=this.depth.getContext('2d');d.fillStyle='#fff';d.fillRect(0,0,1280,720);
    if(p&&top) {
      const scale=1280/scene.output.width,scaleY=720/scene.output.height;
      const x=p.x*scale,y=p.y*scaleY,ty=top.y*scaleY,w=32*8/p.depth;
      c.fillStyle='#213a3338';c.beginPath();c.ellipse(x+38,y+6,63,11,-.15,0,Math.PI*2);c.fill();
      const g=c.createLinearGradient(x-w/2,0,x+w/2,0);g.addColorStop(0,'#293d35');g.addColorStop(.35,'#5d7760');g.addColorStop(1,'#263c33');
      c.fillStyle=g;c.fillRect(x-w/2,ty,w,y-ty);c.fillStyle='#b8b493';c.fillRect(x-w*.6,ty-5,w*1.2,7);
      // A vertical plane's axial depth varies with screen y; encode each scanline accordingly.
      const h=scene.camera.height,distance=scene.camera.distance;
      const pitch=Math.atan2(h,distance-scene.camera.targetZ);
      const f=scene.output.height/(2*Math.tan(scene.camera.fov*Math.PI/360));
      for(let py=Math.max(0,Math.floor(ty-5));py<Math.min(720,Math.ceil(y));py++) {
        const dy=(scene.output.height/2-py/scaleY)/f;
        const depth=(1.25-distance)/(-dy*Math.sin(pitch)-Math.cos(pitch));
        const value=Math.round(Math.max(0,Math.min(1,(depth-scene.occlusion.near)/(scene.occlusion.far-scene.occlusion.near)))*255);
        d.fillStyle=`rgb(${value},${value},${value})`;d.fillRect(x-w*.6,py,w*1.2,1);
      }
    }
    this.drawObject(time);
  }
  drawObject(time) {
    const c=this.object.getContext('2d');c.fillStyle='rgb(13,204,46)';c.fillRect(0,0,384,512);
    const sway=Math.sin(time*2)*5;
    c.save();c.translate(192,470);
    // Boots stay on the same ground anchor while the body animates.
    for(const side of [-1,1]){
      const lift=Math.max(0,Math.sin(time*4+side*Math.PI/2))*23;
      c.fillStyle='#b96434';c.fillRect(side<0?-58:29,-72,29,55-lift);
      c.fillStyle='#344e53';c.beginPath();c.roundRect(side<0?-75:11,-25-lift,64,25,10);c.fill();
    }
    c.translate(sway,0);
    let g=c.createLinearGradient(-92,0,92,0);g.addColorStop(0,'#ad4d2b');g.addColorStop(.35,'#f0a469');g.addColorStop(1,'#bd6038');
    c.fillStyle=g;c.beginPath();c.roundRect(-86,-245,172,181,35);c.fill();
    c.strokeStyle='#e6b780';c.lineWidth=3;c.stroke();
    c.fillStyle='#dc8452';c.beginPath();c.roundRect(-105,-365,210,135,40);c.fill();
    g=c.createLinearGradient(0,-360,0,-255);g.addColorStop(0,'#294c53');g.addColorStop(1,'#17323b');
    c.fillStyle=g;c.beginPath();c.roundRect(-85,-347,170,88,28);c.fill();
    const blink=Math.sin(time*1.3)>0.985;
    c.fillStyle='#c6e7da';
    for(const x of [-38,38]) { c.beginPath();c.roundRect(x-8,-322,16,blink?3:29,7);c.fill(); }
    c.strokeStyle='#d59259';c.lineWidth=8;c.beginPath();c.moveTo(0,-365);c.lineTo(Math.sin(time)*5,-394);c.stroke();
    c.fillStyle='#f0d69e';c.beginPath();c.arc(Math.sin(time)*5,-401,10,0,Math.PI*2);c.fill();
    c.fillStyle='#344e53';c.beginPath();c.roundRect(-40,-211,80,58,12);c.fill();
    c.fillStyle='#d8d9b3';c.font='bold 22px monospace';c.textAlign='center';c.fillText('02',0,-174);
    for(const side of [-1]) {
      c.save();c.translate(side*88,-216);c.rotate(side*(.14+Math.sin(time*2)*.08));
      c.fillStyle='#b96434';c.beginPath();c.roundRect(side<0?-35:0,0,35,121,16);c.fill();
      c.fillStyle='#344e53';c.beginPath();c.arc(side*18,117,22,0,Math.PI*2);c.fill();c.restore();
    }
    // A large articulated wave makes source animation obvious even with no WASD input.
    const handX=141+Math.sin(time*5)*14,handY=-329+Math.cos(time*5)*9;
    c.strokeStyle='#b96434';c.lineCap='round';c.lineJoin='round';c.lineWidth=29;
    c.beginPath();c.moveTo(88,-218);c.lineTo(126,-264);c.lineTo(handX,handY);c.stroke();
    c.fillStyle='#344e53';c.beginPath();c.arc(handX,handY,20,0,Math.PI*2);c.fill();
    c.strokeStyle='#344e53';c.lineWidth=6;
    for(const dx of [-10,0,10]){c.beginPath();c.moveTo(handX+dx,handY-10);c.lineTo(handX+dx-3,handY-28);c.stroke();}
    c.restore();
  }
  sources() { return {background:this.background,object:this.object,depth:this.depth,backgroundVersion:this.lastFrame,objectVersion:this.lastFrame,depthVersion:this.lastFrame}; }
}

export async function recordDemoPair(scene, seconds=4) {
  if(!Number.isFinite(seconds)||seconds<.1||seconds>60)throw new Error('Demo encoding duration must be between 0.1 and 60 seconds.');
  if(globalThis.VideoEncoder){
    const config={codec:'vp8',width:384,height:512,bitrate:3000000,framerate:30};
    if((await VideoEncoder.isConfigSupported(config)).supported)return encodeDemoPair(scene,seconds);
  }
  return captureDemoPair(scene,seconds);
}

async function encodeDemoPair(scene,seconds){
  const demo=new DemoSources(),fps=30,items=[];let encodingError=null;
  try{
    for(const name of ['background','object','depth']){
      const chunks=[];const source=demo[name];
      const encoder=new VideoEncoder({output(chunk){const data=new Uint8Array(chunk.byteLength);chunk.copyTo(data);chunks.push({timestamp:chunk.timestamp,key:chunk.type==='key',data});},error(error){encodingError=error;}});
      encoder.configure({codec:'vp8',width:source.width,height:source.height,bitrate:name==='background'?5000000:3000000,framerate:fps,latencyMode:'realtime'});
      items.push({name,encoder,chunks,source});
    }
    const frames=Math.round(seconds*fps);
    for(let index=0;index<frames;index++){
      demo.draw(index/fps,scene);
      for(const item of items){
        const frame=new VideoFrame(item.source,{timestamp:Math.round(index*1e6/fps),duration:Math.round(1e6/fps)});
        item.encoder.encode(frame,{keyFrame:index%60===0});frame.close();
      }
      // Keep encoder queues and memory bounded, and yield so the UI remains responsive.
      if(index%8===7){
        let timer;
        try{await Promise.race([Promise.all(items.map((item)=>item.encoder.flush())),new Promise((_,reject)=>{timer=setTimeout(()=>reject(new Error('Video encoding timed out. Try Chrome with hardware acceleration enabled.')),15000);})]);}
        finally{clearTimeout(timer);}
        await new Promise((r)=>setTimeout(r,0));
      }
      globalThis.groundedEncodingProgress?.(index+1,frames);
      if(encodingError)throw encodingError;
    }
    await Promise.all(items.map((item)=>item.encoder.flush()));
    if(encodingError)throw encodingError;
    return Object.fromEntries(items.map((item)=>[item.name,muxWebM(item.chunks,item.source.width,item.source.height,fps,frames/fps)]));
  }finally{items.forEach((item)=>{if(item.encoder.state!=='closed')item.encoder.close();});}
}

async function captureDemoPair(scene, seconds) {
  if(!globalThis.MediaRecorder || !HTMLCanvasElement.prototype.captureStream) throw new Error('This browser cannot encode demo videos. Use Chrome or Edge.');
  const demo=new DemoSources();demo.draw(0,scene);
  const mime=['video/webm;codecs=vp9','video/webm;codecs=vp8','video/webm'].find((m)=>MediaRecorder.isTypeSupported(m));
  if(!mime)throw new Error('No supported WebM encoder.');
  const items=['background','object','depth'].map((name)=>{
    const stream=demo[name].captureStream(30);const chunks=[];
    const recorder=new MediaRecorder(stream,{mimeType:mime,videoBitsPerSecond:name==='background'?5000000:3000000});
    const done=new Promise((resolve,reject)=>{recorder.ondataavailable=(e)=>{if(e.data.size)chunks.push(e.data);};recorder.onerror=(e)=>reject(e.error||new Error('Encoding failed'));recorder.onstop=()=>{stream.getTracks().forEach((t)=>t.stop());resolve(new Blob(chunks,{type:mime}));};});
    recorder.start();return {name,recorder,done};
  });
  const start=performance.now();
  await new Promise((resolve)=>{
    const tick=()=>{const t=(performance.now()-start)/1000;demo.draw(t,scene);if(t<seconds)requestAnimationFrame(tick);else resolve();};tick();
  });
  items.forEach((item)=>item.recorder.stop());
  return Object.fromEntries(await Promise.all(items.map(async(item)=>[item.name,await item.done])));
}
