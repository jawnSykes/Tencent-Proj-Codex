import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from '../server.mjs';

test('server delivers ES modules and supports valid byte ranges without exposing repository files',async()=>{
  const server=createServer();await new Promise((r)=>server.listen(0,'127.0.0.1',r));
  const base=`http://127.0.0.1:${server.address().port}`;
  try{
    const index=await fetch(base);assert.equal(index.status,200);assert.match(await index.text(),/Grounded/);
    const poster=await fetch(`${base}/assets/demo/poster.jpg`,{method:'HEAD'});assert.equal(poster.status,200);assert.equal(poster.headers.get('content-type'),'image/jpeg');
    const part=await fetch(`${base}/core.js`,{headers:{Range:'bytes=0-5'}});assert.equal(part.status,206);assert.equal((await part.arrayBuffer()).byteLength,6);
    const bad=await fetch(`${base}/core.js`,{headers:{Range:'bytes=999999-'}});assert.equal(bad.status,416);
    const suffix=await fetch(`${base}/core.js`,{headers:{Range:'bytes=-6'}});assert.equal(suffix.status,206);assert.equal((await suffix.arrayBuffer()).byteLength,6);
    assert.equal((await fetch(`${base}/spec.pdf`)).status,404);
    assert.equal((await fetch(`${base}/%2e%2e%2fpackage.json`)).status,403);
  }finally{await new Promise((r)=>server.close(r));}
});
