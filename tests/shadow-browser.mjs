import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { createServer } from '../server.mjs';
import { launchBrowser } from '../tools/browser-runtime.mjs';

const server=createServer();await new Promise((resolve)=>server.listen(0,'127.0.0.1',resolve));
let browser;
try{
  browser=await launchBrowser();const page=await browser.newPage({viewport:{width:1440,height:1100}});
  page.on('pageerror',(error)=>console.error(error));
  page.on('console',(message)=>{if(message.type()==='error')console.error(message.text());});
  await page.goto(`http://127.0.0.1:${server.address().port}/?procedural`);await page.waitForFunction(()=>window.grounded);
  const measure=(mode)=>page.evaluate(async(mode)=>{
    await window.grounded.setPlaying(false);window.grounded.state.busy=true;
    const {Renderer}=await import('/renderer.js');const {mergeScene}=await import('/core.js');
    const canvas=document.createElement('canvas');canvas.width=1280;canvas.height=720;const renderer=new Renderer(canvas);
    const make=(width,height,color)=>{const c=document.createElement('canvas');c.width=width;c.height=height;c.getContext('2d').fillStyle=color;c.getContext('2d').fillRect(0,0,width,height);return c;};
    const background=make(1280,720,'#b0b0b0'),object=make(128,128,'#db7134'),mask=make(128,128,'black');
    const scene=mergeScene({extraction:'mask',object:{height:2,referenceHeight:1,anchor:[.5,1]},shadow:{opacity:.8,direction:[.85,-.5],softness:.025,mode}});
    // Volume mode: a flat slab (normal facing the camera, depth 0, uniform thickness) driven by the same live mask.
    const geometry=make(128,128,'#808080');geometry.getContext('2d').fillStyle='#808080';
    if(mode==='volume'){const g=geometry.getContext('2d');g.fillStyle='#606060';g.fillRect(64,64,64,64);}
    const state={position:[0,0],anchor:[.5,1],objectAspect:1,grid:false,viewMode:0};
    const draw=(opacity)=>{
      scene.shadow.opacity=opacity;renderer.draw(scene,mode==='volume'?{background,object,mask,geometry}:{background,object,mask},state);
      const pixels=new Uint8Array(1280*720*4);renderer.gl.readPixels(0,0,1280,720,renderer.gl.RGBA,renderer.gl.UNSIGNED_BYTE,pixels);return pixels;
    };
    const context=mask.getContext('2d');
    const pose=(arm)=>{context.fillStyle='black';context.fillRect(0,0,128,128);context.fillStyle='white';context.fillRect(55,63,18,65);context.fillRect(47,27,34,41);if(arm)context.fillRect(72,39,48,17);};
    const difference=(base,shadow)=>{const d=new Uint8Array(base.length/4);for(let i=0;i<d.length;i++)d[i]=Math.max(0,base[i*4]-shadow[i*4]);return d;};
    pose(false);const a0=draw(0),a=draw(.8),da=difference(a0,a);const imageA=canvas.toDataURL('image/png').split(',')[1];
    pose(true);const b0=draw(0),b=draw(.8),db=difference(b0,b);const imageB=canvas.toDataURL('image/png').split(',')[1];
    const visible=da.filter((x)=>x>8);let changed=0;for(let i=0;i<da.length;i++)if(Math.abs(da[i]-db[i])>8)changed++;
    pose(false);const planted=difference(draw(0),draw(.8));
    context.fillStyle='black';context.fillRect(0,113,128,15);const raised=difference(draw(0),draw(.8));
    const contactIndex=(720-1-362)*1280+640;
    context.fillStyle='black';context.fillRect(0,0,128,128);const empty=difference(draw(0),draw(.8));
    return {mode,shadowPixels:visible.length,peakDarkening:Math.max(...visible),poseChangedPixels:changed,plantedContactDarkening:planted[contactIndex],raisedContactDarkening:raised[contactIndex],emptyMaskDarkening:empty.reduce((a,b)=>a+b,0),glError:renderer.gl.getError(),imageA,imageB};
  },mode);
  const result=await measure('silhouette'),volume=await measure('volume');
  await mkdir('artifacts/shadows',{recursive:true});
  for(const r of [result,volume]){
    console.log('Shadow measurements', {...r,imageA:undefined,imageB:undefined});
    const prefix=r.mode==='volume'?'volume-':'';
    for(const [name,field] of [['pose-a','imageA'],['pose-b','imageB']])await writeFile(`artifacts/shadows/${prefix}${name}.png`,Buffer.from(r[field],'base64'));
  }
  for(const r of [result,volume]){
  const label=`[${r.mode}] `;
  assert.ok(r.shadowPixels>1000,label+JSON.stringify({...r,imageA:undefined,imageB:undefined}));
  assert.ok(r.peakDarkening>55,label+'A dark contact shadow must be visible against the mid-gray ground.');
  assert.ok(r.poseChangedPixels>r.shadowPixels*.15,label+'Moving an arm must change a substantial part of the cast shadow at a fixed ground position.');
  assert.ok(r.plantedContactDarkening>25,label);assert.ok(r.raisedContactDarkening<r.plantedContactDarkening*.3,label+'Raising the foot must remove its dark contact patch.');
  assert.equal(r.emptyMaskDarkening,0,label+'An empty foreground must not leave a fixed shadow blob.');
  assert.equal(r.glError,0);
  delete r.imageA;delete r.imageB;delete r.mode;
  }
  result.volume=volume;
  await mkdir('artifacts/reports',{recursive:true});await writeFile('artifacts/reports/shadow-validation.json',JSON.stringify(result,null,2)+'\n');
  console.log('PASS animation-driven shadow shape, strong contact, and empty-mask removal (silhouette and volume)',result);
}finally{if(browser)await browser.close();await new Promise((resolve)=>server.close(resolve));}
