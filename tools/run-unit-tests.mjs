import { readdirSync } from 'node:fs';
import { spawnSync } from 'node:child_process';

const tests=readdirSync(new URL('../tests/',import.meta.url)).filter((name)=>name.endsWith('.test.mjs')).sort();
const result=spawnSync(process.execPath,['--test',...tests.map((name)=>`tests/${name}`)],{stdio:'inherit'});
if(result.error)throw result.error;
process.exitCode=result.status??1;
