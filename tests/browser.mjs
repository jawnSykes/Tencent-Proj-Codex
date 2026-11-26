import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { existsSync } from 'node:fs';
import { createServer } from '../server.mjs';
import { launchBrowser } from '../tools/browser-runtime.mjs';

const server=createServer();await new Promise((r)=>server.listen(0,'127.0.0.1',r));
const base=`http://127.0.0.1:${server.address().port}`;let browser;
const artifactDir=path.resolve('artifacts');await mkdir(artifactDir,{recursive:true});
const errors=[];
try{
  browser=await launchBrowser();const page=await browser.newPage({viewport:{width:1500,height:1120},acceptDownloads:true});
  page.on('pageerror',(e)=>errors.push(e.message));
  await page.goto(`${base}/?procedural`);await page.waitForFunction(()=>window.grounded,{timeout:20000});
  await page.evaluate(()=>window.grounded.renderAt(1));
  await page.screenshot({path:path.join(artifactDir,'workspace.png'),fullPage:true});
  assert.deepEqual(await page.locator('#composition').evaluate((c)=>[c.width,c.height]),[1280,720]);
  await page.locator('#composition').focus();await page.keyboard.down('KeyD');await page.waitForTimeout(200);await page.keyboard.up('KeyD');
  assert.ok(await page.evaluate(()=>window.grounded.state.position[0]>.1));
  await page.keyboard.press('KeyR');assert.equal(await page.evaluate(()=>window.grounded.state.position[0]),0);
  // Editing numeric fields must not move the object or trigger shortcuts.
  await page.locator('#anchor-x').focus();await page.keyboard.press('KeyD');assert.equal(await page.evaluate(()=>window.grounded.state.position[0]),0);
  await page.locator('#anchor-x').fill('0.5');await page.locator('#anchor-x').blur();

  const pixelResults=await page.evaluate(async()=>{
    const {Renderer}=await import('/renderer.js');const {mergeScene,project}=await import('/core.js');
    const canvas=document.createElement('canvas');canvas.width=1280;canvas.height=720;const renderer=new Renderer(canvas);
    const make=(w,h,color)=>{const c=document.createElement('canvas');c.width=w;c.height=h;const ctx=c.getContext('2d');ctx.fillStyle=color;ctx.fillRect(0,0,w,h);return c;};
    const background=make(1280,720,'#303030'),object=make(64,64,'red'),depth=make(1280,720,'white');
    const scene=mergeScene({extraction:'alpha',object:{anchor:[.5,1],referenceHeight:1,height:2},shadow:{opacity:0}});
    const state={position:[0,0],anchor:[.5,1],objectAspect:1,grid:false,viewMode:0};
    const p=project([0,1,0],scene.camera,scene.output);const x=Math.round(p.x),y=Math.round(p.y);
    renderer.draw(scene,{background,object,depth},state);const visible=renderer.readPixel(x,y);
    depth.getContext('2d').fillStyle='black';depth.getContext('2d').fillRect(0,0,1280,720);
    renderer.draw(scene,{background,object,depth},state);const hidden=renderer.readPixel(x,y);
    scene.occlusion.enabled=false;renderer.draw(scene,{background,object,depth},state);const disabled=renderer.readPixel(x,y);
    const mask=make(64,64,'black');scene.extraction='mask';renderer.draw(scene,{background,object,mask},state);const masked=renderer.readPixel(x,y);
    mask.getContext('2d').fillStyle='#808080';mask.getContext('2d').fillRect(0,0,64,64);
    renderer.draw(scene,{background,object,mask},state);const linear=renderer.readPixel(x,y);
    state.viewMode=1;renderer.draw(scene,{background,object,mask},state);const baseline=renderer.readPixel(x,y);
    return {visible,hidden,disabled,masked,linear,baseline,glError:renderer.gl.getError()};
  });
  assert.ok(pixelResults.visible[0]>240&&pixelResults.visible[1]<10,JSON.stringify(pixelResults));
  assert.ok(Math.abs(pixelResults.hidden[0]-48)<3);assert.ok(pixelResults.disabled[0]>240);
  assert.ok(Math.abs(pixelResults.masked[0]-48)<3);assert.ok(pixelResults.linear[0]>pixelResults.baseline[0]+20);
  assert.equal(pixelResults.glError,0);console.log('PASS shader depth ordering, masks, and linear-light blending',pixelResults);

  // The shader's rolled camera rays must land where core.js projects: a thin upright object in Alpha view.
  const rollResults=await page.evaluate(async()=>{
    const {Renderer}=await import('/renderer.js');const {mergeScene,project}=await import('/core.js');
    const canvas=document.createElement('canvas');canvas.width=1280;canvas.height=720;const renderer=new Renderer(canvas);
    const make=(w,h,color)=>{const c=document.createElement('canvas');c.width=w;c.height=h;const ctx=c.getContext('2d');ctx.fillStyle=color;ctx.fillRect(0,0,w,h);return c;};
    const background=make(1280,720,'#303030'),object=make(16,64,'red');
    const samples=[];
    for(const roll of [0,12,-18]){
      const scene=mergeScene({camera:{roll},extraction:'alpha',object:{anchor:[.5,1],referenceHeight:1,height:2},shadow:{opacity:0}});
      const state={position:[2,0],anchor:[.5,1],objectAspect:.1,grid:false,viewMode:2};
      renderer.draw(scene,{background,object},state);
      for(const h of [.3,1,1.7]){
        const p=project([2,h,0],scene.camera,scene.output),q=project([2,h,0],{...scene.camera,roll:0},scene.output);
        samples.push({roll,h,at:renderer.readPixel(Math.round(p.x),Math.round(p.y))[0],unrolled:renderer.readPixel(Math.round(q.x),Math.round(q.y))[0],shift:Math.abs(p.x-q.x)});
      }
    }
    return {samples,glError:renderer.gl.getError()};
  });
  for(const s of rollResults.samples){
    assert.ok(s.at>240,`object pixel missing at roll ${s.roll}: ${JSON.stringify(s)}`);
    if(s.shift>25)assert.ok(s.unrolled<10,`object drawn at the unrolled position: ${JSON.stringify(s)}`);
  }
  assert.ok(rollResults.samples.some((s)=>s.shift>25),'roll test needs a measurable shift');assert.equal(rollResults.glError,0);
  console.log('PASS shader camera roll matches core.js projection',rollResults.samples);
  // An explicit pitch (including looking above the horizon) must reach the shader the same way.
  const pitchResults=await page.evaluate(async()=>{
    const {Renderer}=await import('/renderer.js');const {mergeScene,project}=await import('/core.js');
    const canvas=document.createElement('canvas');canvas.width=1280;canvas.height=720;const renderer=new Renderer(canvas);
    const make=(w,h,color)=>{const c=document.createElement('canvas');c.width=w;c.height=h;const ctx=c.getContext('2d');ctx.fillStyle=color;ctx.fillRect(0,0,w,h);return c;};
    const background=make(1280,720,'#303030'),object=make(32,64,'red');
    const samples=[];
    for(const [pitch,roll] of [[-5.9,0],[-5.9,7],[3,0],[12,-4]]){
      const scene=mergeScene({camera:{pitch,roll},extraction:'alpha',object:{anchor:[.5,1],referenceHeight:1,height:2},shadow:{opacity:0},occlusion:{enabled:false}});
      renderer.draw(scene,{background,object},{position:[1,-20],anchor:[.5,1],objectAspect:.5,grid:false,viewMode:2});
      const lookAt={...scene.camera};delete lookAt.pitch;
      for(const h of [.3,1,1.7]){
        const p=project([1,h,-20],scene.camera,scene.output),q=project([1,h,-20],lookAt,scene.output);
        const inside=q&&q.y>=0&&q.y<720;
        samples.push({pitch,roll,h,at:renderer.readPixel(Math.round(p.x),Math.round(p.y))[0],lookAt:inside?renderer.readPixel(Math.round(q.x),Math.round(q.y))[0]:null,shift:Math.abs(p.y-q.y)});
      }
    }
    return {samples,glError:renderer.gl.getError()};
  });
  for(const s of pitchResults.samples){
    assert.ok(s.at>240,`object pixel missing at pitch ${s.pitch}: ${JSON.stringify(s)}`);
    if(s.shift>40&&s.lookAt!==null)assert.ok(s.lookAt<10,`object drawn at the look-at pitch position: ${JSON.stringify(s)}`);
  }
  assert.ok(pitchResults.samples.every((s)=>s.shift>40),'pitch test needs a measurable shift');assert.equal(pitchResults.glError,0);
  console.log('PASS shader explicit camera pitch matches core.js projection',pitchResults.samples.length,'samples');

  // Load actual browser-decoded videos, including a synchronized diagnostic depth stream.
  await page.goto(`${base}/?demo-video`);await page.waitForFunction(()=>window.grounded&&!window.grounded.state.busy&&!window.grounded.state.activeDemo,{timeout:30000});
  await page.evaluate(()=>window.grounded.renderAt(.8));
  const t0=await page.evaluate(()=>window.grounded.pair.time);
  await page.evaluate(()=>window.grounded.setPlaying(true));await page.waitForTimeout(400);
  const videoState=await page.evaluate(()=>({time:window.grounded.pair.time,quality:window.grounded.pair.quality()}));
  assert.ok(videoState.time>t0+.15,JSON.stringify(videoState));
  assert.ok(Math.abs(videoState.quality.background.currentTime-videoState.quality.object.currentTime)<.2);
  // A source that has actually ended must resume after a loop, not freeze at t=0.
  await page.evaluate(async()=>{await window.grounded.renderAt(7.9);window.grounded.state.scene.playback.loop=true;await window.grounded.setPlaying(true);});
  await page.waitForFunction(()=>window.grounded.pair.time<2&&!window.grounded.pair.items.background.element.paused,{timeout:10000});
  await page.evaluate(()=>window.grounded.renderAt(2));
  assert.equal(Number(await page.locator('#timeline').inputValue()),2);
  await page.screenshot({path:path.join(artifactDir,'video-pair.png'),fullPage:true});
  for(const [mode,name] of [[0,'composite-reference'],[1,'baseline-reference'],[2,'alpha-reference']]){
    const png=await page.evaluate(async({mode})=>{window.grounded.state.viewMode=mode;await window.grounded.renderAt(2);return document.getElementById('composition').toDataURL('image/png').split(',')[1];},{mode});
    await writeFile(path.join(artifactDir,`${name}.png`),Buffer.from(png,'base64'));
  }
  await page.evaluate(()=>{window.grounded.state.viewMode=0;});
  // A manifest with missing assets must leave the existing pair intact.
  const failedLoad=await page.evaluate(async()=>{
    const before=window.grounded.pair.items.background;
    try{await window.grounded.loadBundle({media:{background:'missing.webm',object:'missing2.webm'}},()=>null);}catch(error){return {message:error.message,intact:before===window.grounded.pair.items.background};}
  });
  assert.ok(failedLoad.intact);assert.match(failedLoad.message,/Missing scene asset/);
  const prepared=path.resolve(process.env.PREPARED_SCENE||'scenes/garden');
  if(existsSync(path.join(prepared,'scene.json'))){
    await page.locator('#bundle-file').setInputFiles(['scene.json','background.webm','object.webm','mask.webm','depth.webm'].map((name)=>path.join(prepared,name)));
    await page.waitForFunction(()=>!window.grounded.state.busy&&window.grounded.state.scene.extraction==='mask',{timeout:30000});
    await page.evaluate(()=>window.grounded.renderAt(2));
    await page.screenshot({path:path.join(artifactDir,'prepared-mask.png'),fullPage:true});
    const maskTime=await page.evaluate(()=>({object:window.grounded.pair.items.object.element.currentTime,mask:window.grounded.pair.items.mask.element.currentTime}));
    assert.ok(Math.abs(maskTime.object-maskTime.mask)<.01);console.log('PASS prepared mask scene import and timestamp alignment');
  }
  // Exercise browser file input with a manifest and the actual local assets.
  const files=['scene.json','background.webm','object.webm','depth.webm'].map((name)=>path.resolve('web/assets/demo',name));
  await page.locator('#bundle-file').setInputFiles(files);
  await page.waitForFunction(()=>window.grounded&&!window.grounded.state.busy&&window.grounded.state.scene.name==='Garden video pair');
  assert.match(await page.locator('#mode-badge').textContent(),/VIDEO PAIR/);
  await page.locator('#benchmark').click();await page.waitForFunction(()=>window.grounded.state.benchmark,{timeout:15000});
  await page.waitForFunction(()=>!window.grounded.state.benchmark&&!document.getElementById('benchmark').disabled,{timeout:25000});
  const report=await page.evaluate(()=>window.grounded.report());
  assert.ok(report.measurements.frames>5);assert.equal(report.courseAcceptance.passed,null);
  await writeFile(path.join(artifactDir,'browser-report.json'),JSON.stringify(report,null,2)+'\n');
  const downloaded=page.waitForEvent('download');await page.locator('#snapshot').click();const download=await downloaded;
  assert.equal(download.suggestedFilename(),'grounded-frame.png');await download.saveAs(path.join(artifactDir,'composite.png'));
  await page.setViewportSize({width:390,height:844});await page.screenshot({path:path.join(artifactDir,'mobile.png'),fullPage:true});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.deepEqual(errors,[]);console.log('PASS video decode/sync, seeking, WASD, scene bundles, benchmark, export, and responsive layout');
  console.log(JSON.stringify(report.measurements,null,2));
}finally{if(browser)await browser.close();await new Promise((r)=>server.close(r));}
