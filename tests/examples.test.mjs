import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { validateCatalog, mergeLocalCatalog } from '../web/examples.js';
import { mergeScene } from '../web/core.js';

const entry={id:'test',title:'Test',description:'An animated example',manifest:'assets/examples/test/scene.json',poster:'assets/examples/test/poster.jpg',motion:'Walking',kind:'real'};
test('example catalog rejects duplicate IDs, missing defaults and remote assets',()=>{
  assert.throws(()=>validateCatalog({version:1,default:'test',examples:[entry,entry]}),/unique/);
  assert.throws(()=>validateCatalog({version:1,default:'missing',examples:[entry]}),/missing/);
  assert.throws(()=>validateCatalog({version:1,default:'test',examples:[{...entry,manifest:'https://elsewhere.test/scene.json'}]}),/local assets/);
});
test('local scene catalog merges only git-ignored local entries without shadowing bundled IDs',()=>{
  const bundled=validateCatalog({version:1,default:'test',examples:[entry]});
  const local={...entry,id:'park',kind:'local',manifest:'assets/local-scenes/park/scene.json',poster:'assets/local-scenes/park/poster.jpg'};
  const merged=mergeLocalCatalog(bundled,{version:1,examples:[local]});
  assert.deepEqual(merged.examples.map((item)=>item.id),['test','park']);assert.equal(merged.default,'test');
  assert.equal(bundled.examples.length,1,'the bundled catalog is not mutated');
  assert.throws(()=>mergeLocalCatalog(bundled,{version:1,examples:[{...local,id:'test'}]}),/unique/);
  assert.throws(()=>mergeLocalCatalog(bundled,{version:1,examples:[{...local,kind:'real'}]}),/kind "local"/);
  assert.throws(()=>mergeLocalCatalog(bundled,{version:1,examples:[{...local,manifest:'assets/examples/park/scene.json'}]}),/local-scenes/);
  assert.throws(()=>mergeLocalCatalog(bundled,{version:1,examples:[{...local,poster:'assets/local-scenes/../examples/x.jpg'}]}),/assets/);
  assert.throws(()=>mergeLocalCatalog(bundled,{examples:[]}),/invalid/);
});
test('all bundled video pairs have portable manifests, local assets and looping animation',async()=>{
  const catalog=validateCatalog(JSON.parse(await readFile('web/assets/examples/catalog.json','utf8')));
  assert.equal(catalog.examples.length,5);assert.equal(catalog.examples.filter((item)=>item.kind==='real').length,4);
  for(const item of catalog.examples){
    const filename=path.resolve('web',item.manifest);
    const scene=mergeScene(JSON.parse(await readFile(filename,'utf8')));
    assert.equal(scene.playback.loop,true);assert.equal(Math.min(scene.output.width,scene.output.height),720);
    assert.ok(scene.shadow.opacity>=.7,'Built-in shadows need enough contrast to read on the real footage.');
    if(item.kind==='real'){assert.equal(scene.extraction,'mask');assert.ok(scene.media.mask);assert.equal(scene.preparation.license,'CC BY-NC 4.0');}
    for(const asset of Object.values(scene.media)){
      const assetPath=path.resolve(path.dirname(filename),asset);
      assert.ok(assetPath.startsWith(path.resolve('web/assets')+path.sep));assert.ok((await stat(assetPath)).size>100);
    }
  }
});
