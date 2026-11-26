// Optional, git-ignored scenes calibrated from the user's own footage (tools/calibrate_background.py).
// They are merged into the library when present and never shipped in builds or handoffs.
export const LOCAL_CATALOG = 'assets/local-scenes/catalog.json';
const KINDS = ['real', 'synthetic', 'local'];

const assetPath = (value, prefix) => value.startsWith(prefix) && !value.includes('..') && !value.includes('\\');

function validateEntry(item, ids) {
  if(typeof item.id!=='string'||!/^[a-z0-9-]+$/.test(item.id)||ids.has(item.id))throw new Error('Example identifiers must be unique.');
  ids.add(item.id);
  for(const key of ['title','description','manifest','poster','motion'])if(typeof item[key]!=='string'||!item[key].trim())throw new Error(`Example ${item.id} needs ${key}.`);
  for(const key of ['manifest','poster'])if(!assetPath(item[key],'assets/'))throw new Error('Example assets must stay inside the local assets directory.');
  if(!KINDS.includes(item.kind))throw new Error('Example kind must be real, synthetic or local.');
}

export function validateCatalog(catalog) {
  if(catalog.version!==1||!Array.isArray(catalog.examples)||!catalog.examples.length)throw new Error('The example library is invalid.');
  const ids=new Set();
  for(const item of catalog.examples)validateEntry(item,ids);
  if(!ids.has(catalog.default))throw new Error('The default example is missing.');
  return catalog;
}

// Local entries must be kind "local", live under assets/local-scenes/ and not shadow bundled IDs.
export function mergeLocalCatalog(catalog, local) {
  if(local?.version!==1||!Array.isArray(local.examples))throw new Error('The local scene library is invalid.');
  const ids=new Set(catalog.examples.map((item)=>item.id));
  for(const item of local.examples){
    validateEntry(item,ids);
    if(item.kind!=='local')throw new Error(`Local scene ${item.id} must have kind "local".`);
    for(const key of ['manifest','poster'])if(!assetPath(item[key],'assets/local-scenes/'))throw new Error(`Local scene ${item.id} assets must stay inside assets/local-scenes/.`);
  }
  return {...catalog,examples:[...catalog.examples,...local.examples]};
}

export async function fetchCatalog(){
  const response=await fetch('assets/examples/catalog.json');
  if(!response.ok)throw new Error('Unable to load the example library.');
  const catalog=validateCatalog(await response.json());
  let local;
  try{
    const extra=await fetch(LOCAL_CATALOG);
    if(!extra.ok)return catalog;
    local=await extra.json();
  }catch{return catalog;}
  try{return mergeLocalCatalog(catalog,local);}
  catch(error){console.warn(`Ignoring ${LOCAL_CATALOG}: ${error.message}`);return catalog;}
}
