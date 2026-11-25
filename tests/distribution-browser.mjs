import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import http from 'node:http';
import { createServer } from '../server.mjs';
import { buildStatic } from '../tools/build.mjs';
import { launchBrowser } from '../tools/browser-runtime.mjs';

const temporary=await mkdtemp(path.join(tmpdir(),'grounded-pages-test-'));
let browser,server;
try{
  const site=await buildStatic(path.join(temporary,'site'));const files=createServer(site);
  server=http.createServer((request,response)=>{
    if(!request.url.startsWith('/grounded/')){response.writeHead(404).end();return;}
    request.url=request.url.slice('/grounded'.length);files.emit('request',request,response);
  });
  await new Promise((resolve)=>server.listen(0,'127.0.0.1',resolve));
  browser=await launchBrowser();const page=await browser.newPage();const errors=[];
  page.on('pageerror',(error)=>errors.push(error.message));
  await page.goto(`http://127.0.0.1:${server.address().port}/grounded/`);
  await page.waitForFunction(()=>window.grounded?.examples.length===5&&!window.grounded.state.busy&&!window.grounded.state.activeDemo,{timeout:40000});
  assert.equal(new URL(page.url()).pathname,'/grounded/');
  assert.equal(new URL(page.url()).searchParams.get('example'),'courtyard-dog');
  assert.equal(await page.locator('[data-example]').count(),5);
  assert.equal((await page.request.get(new URL('LICENSING.md',page.url()).href)).status(),200);
  const source=await page.evaluate(()=>window.grounded.pair.quality());
  assert.ok(source.object.width>0&&source.background.width===1280);assert.deepEqual(errors,[]);
  console.log('PASS static distribution boots and decodes real media under a GitHub Pages-style subpath');
}finally{
  if(browser)await browser.close();if(server)await new Promise((resolve)=>server.close(resolve));
  await rm(temporary,{recursive:true,force:true});
}
