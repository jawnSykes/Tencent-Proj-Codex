import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { createServer } from '../server.mjs';
import { launchBrowser } from '../tools/browser-runtime.mjs';

// Relighting and the volume shadow on a synthetic sphere with exact mask and geometry tiles (known answer).
const server=createServer();await new Promise((resolve)=>server.listen(0,'127.0.0.1',resolve));
let browser;
try{
  browser=await launchBrowser();const page=await browser.newPage({viewport:{width:1440,height:1100}});
  page.on('pageerror',(error)=>console.error(error));
  page.on('console',(message)=>{if(message.type()==='error')console.error(message.text());});
  await page.goto(`http://127.0.0.1:${server.address().port}/?procedural`);await page.waitForFunction(()=>window.grounded);
  const result=await page.evaluate(async()=>{
    await window.grounded.setPlaying(false);window.grounded.state.busy=true;
    const {Renderer}=await import('/renderer.js');const core=await import('/core.js');
    const W=1280,H=720,S=256,R=96,CY=128,anchorY=(CY+R)/S;
    const canvas=document.createElement('canvas');canvas.width=W;canvas.height=H;const renderer=new Renderer(canvas);
    const make=(fill)=>{const c=document.createElement('canvas');c.width=S;c.height=S;const x=c.getContext('2d');x.fillStyle=fill;x.fillRect(0,0,S,S);return c;};
    const background=document.createElement('canvas');background.width=W;background.height=H;
    background.getContext('2d').fillStyle='#b4b4b4';background.getContext('2d').fillRect(0,0,W,H);
    const object=make('#a0a0a0'),mask=make('black');
    const m=mask.getContext('2d');m.fillStyle='white';m.beginPath();m.arc(S/2,CY,R,0,Math.PI*2);m.fill();
    // Exact sphere geometry, centred on the billboard plane: 2x2 tiles at half resolution (see tools/relight_prep.py).
    const depthRange=.4,thicknessRange=.8,geometry=document.createElement('canvas');geometry.width=S;geometry.height=S;
    const g=geometry.getContext('2d'),image=g.createImageData(S,S),T=S/2;
    for(let ty=0;ty<T;ty++)for(let tx=0;tx<T;tx++){
      const dx=((tx+.5)*2-S/2)/R,dy=((ty+.5)*2-CY)/R,r2=dx*dx+dy*dy,inside=r2<1,nz=inside?Math.sqrt(1-r2):0;
      const front=inside?R/S*nz:0,thick=inside?2*R/S*nz:0;
      const values=[inside?dx*.5+.5:.5,inside?-dy*.5+.5:.5,.5+front/(2*depthRange),thick/thicknessRange];
      [[0,0],[T,0],[0,T],[T,T]].forEach(([ox,oy],k)=>{const i=((ty+oy)*S+tx+ox)*4,v=Math.round(Math.min(1,Math.max(0,values[k]))*255);image.data.set([v,v,v,255],i);});
    }
    g.putImageData(image,0,0);
    const ground=document.createElement('canvas');ground.width=64;ground.height=64;      // left half (x < 0) in shade
    const gc=ground.getContext('2d');gc.fillStyle='white';gc.fillRect(0,0,64,64);gc.fillStyle='black';gc.fillRect(0,0,32,64);
    const scene=core.mergeScene({extraction:'mask',object:{height:2*R/S*2,referenceHeight:2*R/S,anchor:[.5,anchorY]},
      shadow:{opacity:.8,radius:.02,direction:[.85,-.5],softness:.02},
      lighting:{enabled:true,strength:1,delight:0,wrap:0,contactAO:0,selfShadow:true,steps:32,ambient:[.3,.3,.3],key:{color:[1.4,1.4,1.4]},
        source:{sh:[1,0,0,0]},geometry:{depthRange,thicknessRange},groundMap:{src:'g.png',bounds:[-10,-10,10,10]}}});
    const radius=R/S*scene.object.height/scene.object.referenceHeight;     // sphere radius in world units
    const state=(position)=>({position,anchor:[.5,anchorY],objectAspect:1,grid:false,viewMode:0});
    const read=()=>{const p=new Uint8Array(W*H*4);renderer.gl.readPixels(0,0,W,H,renderer.gl.RGBA,renderer.gl.UNSIGNED_BYTE,p);return p;};
    const draw=(position,extra={},sources={})=>{renderer.draw(scene,{background,object,mask,geometry,...sources},{...state(position),...extra});return read();};
    const setKey=(az,el)=>{scene.lighting.key.direction=core.lightFromAngles(az,el);scene.shadow.direction=core.shadowFromLight(scene.lighting.key.direction);};
    const lum=(p,i)=>.2126*p[i]+.7152*p[i+1]+.0722*p[i+2];
    // Screen pixels of the sphere at a ground position: left / right halves, from the alpha view.
    const halves=(position)=>{
      const alpha=draw(position,{viewMode:2}),left=[],right=[];let minX=W,maxX=0;
      for(let y=0;y<H;y++)for(let x=0;x<W;x++)if(alpha[(y*W+x)*4]>200){minX=Math.min(minX,x);maxX=Math.max(maxX,x);}
      const mid=(minX+maxX)/2;
      for(let y=0;y<H;y++)for(let x=0;x<W;x++){const i=(y*W+x)*4;if(alpha[i]>250)(x<mid?left:right).push(i);}
      return {left,right,all:[...left,...right]};
    };
    const mean=(p,idx)=>idx.reduce((a,i)=>a+lum(p,i),0)/idx.length;

    // 1. The lit side follows the key azimuth.
    const at=[0,0],h=halves(at);
    setKey(90,30);const fromRight=draw(at);setKey(-90,30);const fromLeft=draw(at);
    const sides={rightLit:[mean(fromRight,h.left),mean(fromRight,h.right)],leftLit:[mean(fromLeft,h.left),mean(fromLeft,h.right)]};
    // 2. Self-shadowing must not darken a convex sphere's lit side (no shadow acne).
    setKey(90,30);scene.lighting.selfShadow=false;const noSelf=draw(at);scene.lighting.selfShadow=true;
    const acne=mean(noSelf,h.right)-mean(fromRight,h.right);
    // 3. Walking into the background's shade darkens the subject (ground light map).
    setKey(0,45);
    const sunny=[2.5,0],shady=[-2.5,0];
    const brightSun=mean(draw(sunny,{},{groundLight:ground}),halves(sunny).all),brightShade=mean(draw(shady,{},{groundLight:ground}),halves(shady).all);
    // 4. Volume shadow vs the analytic sphere shadow; silhouette for comparison.
    const iou=(mode,az,el)=>{
      setKey(az,el);scene.shadow.mode=mode;
      const position=[0,0];scene.shadow.opacity=0;const base=draw(position);scene.shadow.opacity=.8;const shaded=draw(position);
      const alpha=draw(position,{viewMode:2});
      const L=scene.lighting.key.direction,C=[position[0],radius,position[1]];
      let inter=0,union=0;
      for(let y=0;y<H;y++)for(let x=0;x<W;x++){
        const i=((H-1-y)*W+x)*4;                    // readPixels rows are bottom-up
        if(alpha[i]>5)continue;                     // the sphere itself covers this pixel
        const gxz=core.unprojectGround([(x+.5)/W,(y+.5)/H],scene.camera,scene.output);if(!gxz)continue;
        const v=[C[0]-gxz[0],C[1],C[2]-gxz[1]],t=Math.max(0,v[0]*L[0]+v[1]*L[1]+v[2]*L[2]);
        const d2=(v[0]-L[0]*t)**2+(v[1]-L[1]*t)**2+(v[2]-L[2]*t)**2,truth=d2<radius*radius;
        const rendered=base[i]-shaded[i]>12;
        if(truth&&rendered)inter++;if(truth||rendered)union++;
      }
      return union?inter/union:0;
    };
    const cases={front:[0,45],side:[90,35],low:[30,22]},ious={};
    for(const [name,[az,el]] of Object.entries(cases))ious[name]={volume:iou('volume',az,el),silhouette:iou('silhouette',az,el)};
    scene.shadow.mode='volume';setKey(90,35);scene.shadow.opacity=.8;draw([0,0]);const imageVolume=canvas.toDataURL('image/png').split(',')[1];
    scene.shadow.mode='silhouette';draw([0,0]);const imageSilhouette=canvas.toDataURL('image/png').split(',')[1];
    // 5. Empty mask: neither mode casts anything.
    m.fillStyle='black';m.fillRect(0,0,S,S);
    const empty={};
    for(const mode of ['volume','silhouette']){scene.shadow.mode=mode;scene.shadow.opacity=0;const a=draw([0,0]);scene.shadow.opacity=.8;const b=draw([0,0]);
      let sum=0;for(let i=0;i<a.length;i+=4)sum+=Math.max(0,a[i]-b[i]);empty[mode]=sum;}
    return {sides,acne,brightSun,brightShade,ious,empty,glError:renderer.gl.getError(),imageVolume,imageSilhouette};
  });
  const {imageVolume,imageSilhouette,...report}=result;
  console.log('Relight measurements',JSON.stringify(report,null,2));
  await mkdir('artifacts/relight',{recursive:true});
  await writeFile('artifacts/relight/side-light-volume.png',Buffer.from(imageVolume,'base64'));
  await writeFile('artifacts/relight/side-light-silhouette.png',Buffer.from(imageSilhouette,'base64'));
  const {sides,ious}=report;
  assert.ok(sides.rightLit[1]>sides.rightLit[0]+20,'light from the right must light the right half');
  assert.ok(sides.leftLit[0]>sides.leftLit[1]+20,'light from the left must light the left half');
  assert.ok(Math.abs(report.acne)<2,'self-shadowing must not darken the lit side of a convex subject');
  assert.ok(report.brightShade<report.brightSun-15,'walking into background shade must darken the subject');
  for(const name of Object.keys(ious))assert.ok(ious[name].volume>.7,`volume shadow IoU vs analytic (${name}): ${ious[name].volume}`);
  assert.ok(ious.side.volume>ious.side.silhouette+.15,'side light: the volume shadow must beat the camera-view silhouette');
  assert.deepEqual(report.empty,{volume:0,silhouette:0},'an empty mask casts no shadow in either mode');
  assert.equal(report.glError,0);
  await mkdir('artifacts/reports',{recursive:true});await writeFile('artifacts/reports/relight-validation.json',JSON.stringify(report,null,2)+'\n');
  console.log('PASS relighting follows the key light and ground shade; volume shadow matches the analytic sphere shadow');
}finally{if(browser)await browser.close();await new Promise((resolve)=>server.close(resolve));}
