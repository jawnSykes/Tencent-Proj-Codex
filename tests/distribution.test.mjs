import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile, access, mkdtemp, mkdir, rm, writeFile, stat } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import http from 'node:http';
import { buildStatic } from '../tools/build.mjs';
import { createServer } from '../server.mjs';

test('handoff preserves licensing choices and excludes local state',async()=>{
  const metadata=JSON.parse(await readFile('package.json','utf8'));
  assert.equal(metadata.license,'UNLICENSED');assert.equal(metadata.private,true);
  const policy=JSON.parse(await readFile('distribution.json','utf8'));
  for(const item of [...policy.rootFiles,...policy.directories])await access(item);
  for(const name of ['.git','.aws','.codex','.agents','.venv','node_modules','artifacts','scenes','local-scenes','dist','releases']){
    assert.ok(policy.excludedComponents.includes(name));assert.ok(!policy.directories.includes(name));
  }
  assert.ok(policy.rootFiles.includes('LICENSING.md'));
  assert.match(await readFile('.gitignore','utf8'),/^web\/assets\/local-scenes\/$/m);
  assert.doesNotMatch(await readFile('tools/browser-runtime.mjs','utf8'),/\/tmp\/|\/home\/|codex-workspace/);
});

test('static build includes notices and works under a repository subpath',async()=>{
  const temporary=await mkdtemp(path.join(tmpdir(),'grounded-static-test-'));
  let server;
  try{
    const site=await buildStatic(path.join(temporary,'site'));
    const files=createServer(site);
    server=http.createServer((request,response)=>{
      if(!request.url.startsWith('/project/')){response.writeHead(404).end();return;}
      request.url=request.url.slice('/project'.length);files.emit('request',request,response);
    });
    await new Promise((resolve)=>server.listen(0,'127.0.0.1',resolve));
    const base=`http://127.0.0.1:${server.address().port}/project/`;
    for(const resource of ['','app.js','.nojekyll','LICENSING.md','THIRD_PARTY.md','assets/examples/catalog.json'])assert.equal((await fetch(new URL(resource,base))).status,200,resource);
    const catalog=await (await fetch(new URL('assets/examples/catalog.json',base))).json();
    for(const example of catalog.examples){
      const manifestURL=new URL(example.manifest,base);
      const scene=await (await fetch(manifestURL)).json();
      for(const asset of Object.values(scene.media))assert.equal((await fetch(new URL(asset,manifestURL),{method:'HEAD'})).status,200,asset);
    }
  }finally{
    if(server)await new Promise((resolve)=>server.close(resolve));
    await rm(temporary,{recursive:true,force:true});
  }
});

test('static build leaves locally calibrated scenes out',async()=>{
  const local=path.resolve('web/assets/local-scenes'),probe=path.join(local,`build-probe-${process.pid}.json`);
  const existed=await stat(local).then(()=>true,()=>false);
  const temporary=await mkdtemp(path.join(tmpdir(),'grounded-local-test-'));
  try{
    await mkdir(local,{recursive:true});await writeFile(probe,'{}');
    const site=await buildStatic(path.join(temporary,'site'));
    await assert.rejects(access(path.join(site,'assets','local-scenes')));
    await access(path.join(site,'assets','examples','catalog.json'));
  }finally{
    await rm(probe,{force:true});if(!existed)await rm(local,{recursive:true,force:true});
    await rm(temporary,{recursive:true,force:true});
  }
});
