import { cp, mkdir, rm, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const root=fileURLToPath(new URL('../',import.meta.url));

export async function buildStatic(output=path.join(root,'dist')){
  await rm(output,{recursive:true,force:true});
  await mkdir(output,{recursive:true});
  // Local scenes are calibrated from the user's own footage and stay on this machine.
  const local=path.join(root,'web','assets','local-scenes');
  await cp(path.join(root,'web'),output,{recursive:true,filter:(source)=>source!==local&&!source.startsWith(local+path.sep)});
  for(const name of ['LICENSING.md','THIRD_PARTY.md'])await cp(path.join(root,name),path.join(output,name));
  await writeFile(path.join(output,'.nojekyll'),'');
  return output;
}

if(process.argv[1]===fileURLToPath(import.meta.url))console.log(`Static site written to ${await buildStatic()}`);
