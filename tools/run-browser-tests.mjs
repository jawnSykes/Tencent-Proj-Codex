import { spawnSync } from 'node:child_process';

// Run sequentially: competing software WebGL processes distort timings and can stall decoding.
for(const script of ['tests/browser.mjs','tests/library-browser.mjs','tests/shadow-browser.mjs','tests/relight-browser.mjs','tests/distribution-browser.mjs']){
  const result=spawnSync(process.execPath,[script],{stdio:'inherit'});
  if(result.error)throw result.error;
  if(result.status!==0){process.exitCode=result.status??1;break;}
}
