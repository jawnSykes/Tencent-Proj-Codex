import { mkdir, writeFile } from 'node:fs/promises';
import { createServer } from '../server.mjs';
import { launchBrowser } from './browser-runtime.mjs';
import { mergeScene } from '../web/core.js';

const server=createServer();await new Promise((r)=>server.listen(0,'127.0.0.1',r));
let browser;
try{
  browser=await launchBrowser();const page=await browser.newPage({viewport:{width:1440,height:1100}});
  page.on('console',(message)=>console.log(message.text()));
  page.on('pageerror',(e)=>console.error(e));
  await page.goto(`http://127.0.0.1:${server.address().port}/?procedural`);await page.waitForFunction(()=>window.grounded);
  const seconds=Number(process.env.DEMO_SECONDS||8);
  const result=await page.evaluate(async(seconds)=>{
    await window.grounded.setPlaying(false);
    window.grounded.state.busy=true;
    window.groundedEncodingProgress=(index,total)=>{if(index%60===0)console.log(`Encoded ${index}/${total} frames`);};
    const clips=await window.grounded.recordDemoPair(window.grounded.state.scene,seconds);
    const output={};
    for(const [name,blob] of Object.entries(clips))output[name]=Array.from(new Uint8Array(await blob.arrayBuffer()));
    return output;
  },seconds);
  const out=new URL('../web/assets/demo/',import.meta.url);await mkdir(out,{recursive:true});
  for(const [name,bytes] of Object.entries(result))await writeFile(new URL(`${name}.webm`,out),Buffer.from(bytes));
  const scene=mergeScene({name:'Garden video pair',media:{background:'background.webm',object:'object.webm',depth:'depth.webm'}});
  scene.playback.loop=true;
  scene.preparation={method:'deterministic Canvas2D diagnostic scene, VP8 WebCodecs with CFR WebM timestamps',seed:127,depthSource:'synthetic known geometry; not estimated from RGB',nominalFPS:30,requestedDurationSeconds:seconds};
  await writeFile(new URL('scene.json',out),JSON.stringify(scene,null,2)+'\n');
  console.log(`Generated background, object, and depth videos in ${out.pathname}`);
}finally{if(browser)await browser.close();await new Promise((r)=>server.close(r));}
