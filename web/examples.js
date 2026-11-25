export function validateCatalog(catalog) {
  if(catalog.version!==1||!Array.isArray(catalog.examples)||!catalog.examples.length)throw new Error('The example library is invalid.');
  const ids=new Set();
  for(const item of catalog.examples){
    if(typeof item.id!=='string'||!/^[a-z0-9-]+$/.test(item.id)||ids.has(item.id))throw new Error('Example identifiers must be unique.');
    ids.add(item.id);
    for(const key of ['title','description','manifest','poster','motion'])if(typeof item[key]!=='string'||!item[key].trim())throw new Error(`Example ${item.id} needs ${key}.`);
    for(const key of ['manifest','poster'])if(!item[key].startsWith('assets/')||item[key].includes('..')||item[key].includes('\\'))throw new Error('Example assets must stay inside the local assets directory.');
    if(!['real','synthetic'].includes(item.kind))throw new Error('Example kind must be real or synthetic.');
  }
  if(!ids.has(catalog.default))throw new Error('The default example is missing.');
  return catalog;
}

export async function fetchCatalog(){
  const response=await fetch('assets/examples/catalog.json');
  if(!response.ok)throw new Error('Unable to load the example library.');
  return validateCatalog(await response.json());
}
