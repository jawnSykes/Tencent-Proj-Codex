import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { createServer } from '../server.mjs';
import { launchBrowser } from '../tools/browser-runtime.mjs';

const server=createServer();await new Promise((resolve)=>server.listen(0,'127.0.0.1',resolve));
let browser;
try{
  browser=await launchBrowser();const page=await browser.newPage({viewport:{width:1500,height:1350}});const errors=[];
  page.on('pageerror',(error)=>errors.push(error.message));
  await page.goto(`http://127.0.0.1:${server.address().port}`);
  // An optional, git-ignored local scene library may add entries; the five bundled examples must always be there.
  await page.waitForFunction(()=>window.grounded?.examples.filter((item)=>item.kind!=='local').length===5&&!window.grounded.state.busy&&!window.grounded.state.activeDemo,{timeout:40000});
  assert.equal(await page.locator('[data-example]').count(),await page.evaluate(()=>window.grounded.examples.length));
  assert.match(await page.locator('#mode-badge').textContent(),/REAL FOOTAGE/);
  assert.equal(new URL(page.url()).searchParams.get('example'),'courtyard-dog');
  const all=await page.evaluate(()=>window.grounded.examples);
  // Any local scene goes first: the reload check below expects the last bundled selection to be restored.
  const entries=[...all.filter((item)=>item.kind==='local').slice(0,1),...all.filter((item)=>item.kind!=='local')];
  const results=[];await mkdir('artifacts/examples',{recursive:true});
  for(const entry of entries){
    await page.locator(`[data-example="${entry.id}"]`).click();
    await page.waitForFunction((id)=>!window.grounded.state.busy&&document.querySelector(`[data-example="${id}"]`).getAttribute('aria-pressed')==='true',entry.id,{timeout:40000});
    const result=await page.evaluate(async()=>{
      const app=window.grounded;await app.renderAt(.2,app.state.scene.object.position);
      const before={...app.pair.quality()};await app.setPlaying(true);
      await new Promise((resolve)=>setTimeout(resolve,700));
      const after=app.pair.quality();
      const config={name:app.state.scene.name,loop:app.state.scene.playback.loop,position:[...app.state.position],initial:[...app.state.scene.object.position],extraction:app.state.scene.extraction,output:app.state.scene.output};
      await app.setPlaying(false);
      return {before,after,config};
    });
    assert.equal(result.config.loop,true);assert.deepEqual(result.config.position,result.config.initial);
    assert.ok(result.after.object.totalVideoFrames>result.before.object.totalVideoFrames,`${entry.id} must animate without WASD`);
    if(entry.kind==='real'){
      assert.equal(result.config.extraction,'mask');
      assert.ok(Math.abs(result.after.object.currentTime-result.after.mask.currentTime)<.2);
      assert.equal(await page.locator('#source-credits').isVisible(),true);
    }
    if(entry.kind==='local')assert.match(await page.locator('#mode-badge').textContent(),/LOCAL FOOTAGE/);
    assert.match(await page.locator('#motion-state').textContent(),/paused/);
    await page.screenshot({path:`artifacts/examples/${entry.id}-tested.png`,fullPage:true});
    results.push({id:entry.id,...result});console.log(`PASS ${entry.title}: decoded foreground animation, mask sync, loop and selection`);
  }
  await page.reload();
  await page.waitForFunction(()=>window.grounded?.state.scene.name==='Garden video pair'&&!window.grounded.state.busy,{timeout:30000});
  await page.setViewportSize({width:390,height:844});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await page.locator('[data-example="enclosure-camel"]').scrollIntoViewIfNeeded();
  await page.locator('[data-example="enclosure-camel"]').click();
  await page.waitForFunction(()=>window.grounded.state.scene.name==='Safari crossing'&&!window.grounded.state.busy,{timeout:30000});
  await page.screenshot({path:'artifacts/examples/library-mobile.png',fullPage:true});
  assert.deepEqual(errors,[]);
  await mkdir('artifacts/reports',{recursive:true});await writeFile('artifacts/reports/examples-validation.json',JSON.stringify({createdAt:new Date().toISOString(),device:await page.evaluate(()=>window.grounded.renderer.device),results,checks:{defaultRealPair:true,allPairsAnimated:true,maskSynchronization:true,reloadSelection:true,mobileGallery:true}},null,2)+'\n');
}finally{if(browser)await browser.close();await new Promise((resolve)=>server.close(resolve));}
