import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { createServer } from '../server.mjs';
import { launchBrowser } from './browser-runtime.mjs';

const server=createServer();await new Promise((resolve)=>server.listen(0,'127.0.0.1',resolve));
let browser;
try{
  browser=await launchBrowser();const page=await browser.newPage({viewport:{width:1500,height:1300}});
  page.on('pageerror',(error)=>console.error(error));
  await page.goto(`http://127.0.0.1:${server.address().port}/?procedural`);
  await page.waitForFunction(()=>window.grounded?.examples.length===5);
  const catalog=JSON.parse(await readFile('web/assets/examples/catalog.json','utf8'));
  await mkdir('artifacts/examples',{recursive:true});
  for(const example of catalog.examples){
    await page.evaluate(async(id)=>{
      window.grounded.state.busy=true;
      try{await window.grounded.loadExample(id);}finally{window.grounded.state.busy=false;}
      await window.grounded.renderAt(.75,window.grounded.state.scene.object.position);
    },example.id);
    const result=await page.evaluate(()=>{
      const canvas=document.getElementById('composition');const small=document.createElement('canvas');small.width=384;small.height=216;
      small.getContext('2d').drawImage(canvas,0,0,384,216);
      return {poster:small.toDataURL('image/jpeg',.9).split(',')[1],frame:canvas.toDataURL('image/png').split(',')[1]};
    });
    await writeFile(path.join('web',example.poster),Buffer.from(result.poster,'base64'));
    await writeFile(`artifacts/examples/${example.id}.png`,Buffer.from(result.frame,'base64'));
    await page.screenshot({path:`artifacts/examples/${example.id}-workspace.png`,fullPage:true});
    console.log(`Captured ${example.title}`);
  }
}finally{if(browser)await browser.close();await new Promise((resolve)=>server.close(resolve));}
