// Small, single-video-track WebM writer for deterministic diagnostic clips.
// WebCodecs supplies VP8 frames; all container timing is in milliseconds.
const concat=(parts)=>{const out=new Uint8Array(parts.reduce((n,p)=>n+p.length,0));let at=0;for(const p of parts){out.set(p,at);at+=p.length;}return out;};
function integer(value){let bytes=1;while(value>=2**(bytes*8)&&bytes<8)bytes++;const out=new Uint8Array(bytes);for(let i=bytes-1;i>=0;i--){out[i]=value%256;value=Math.floor(value/256);}return out;}
function size(value){let bytes=1;while(value>=2**(bytes*7)-1)bytes++;const out=new Uint8Array(bytes);for(let i=bytes-1;i>=0;i--){out[i]=value%256;value=Math.floor(value/256);}out[0]|=1<<(8-bytes);return out;}
const element=(id,data)=>concat([integer(id),size(data.length),data]);
const uint=(id,value)=>element(id,integer(value));
const text=(id,value)=>element(id,new TextEncoder().encode(value));
const list=(id,parts)=>element(id,concat(parts));
function float(id,value){const bytes=new Uint8Array(8);new DataView(bytes.buffer).setFloat64(0,value);return element(id,bytes);}

export function muxWebM(chunks,width,height,fps,duration,codec='V_VP8'){
  const header=list(0x1a45dfa3,[uint(0x4286,1),uint(0x42f7,1),uint(0x42f2,4),uint(0x42f3,8),text(0x4282,'webm'),uint(0x4287,4),uint(0x4285,2)]);
  const info=list(0x1549a966,[uint(0x2ad7b1,1000000),text(0x4d80,'Grounded'),text(0x5741,'Grounded WebCodecs'),float(0x4489,duration*1000)]);
  const tracks=list(0x1654ae6b,[list(0xae,[uint(0xd7,1),uint(0x73c5,1),uint(0x83,1),text(0x86,codec),uint(0x23e383,Math.round(1e9/fps)),list(0xe0,[uint(0xb0,width),uint(0xba,height)])])]);
  const clusters=[];let blocks=[],clusterTime=0;
  const flush=()=>{if(blocks.length){clusters.push(list(0x1f43b675,[uint(0xe7,clusterTime),...blocks]));blocks=[];}};
  for(const chunk of chunks){
    const timestamp=Math.round(chunk.timestamp/1000);
    if(timestamp-clusterTime>30000){flush();clusterTime=timestamp;}
    const offset=timestamp-clusterTime;
    const block=new Uint8Array(4+chunk.data.length);block[0]=0x81;
    new DataView(block.buffer).setInt16(1,offset);block[3]=chunk.key?0x80:0;block.set(chunk.data,4);
    blocks.push(element(0xa3,block));
  }
  flush();
  return new Blob([header,list(0x18538067,[info,tracks,...clusters])],{type:'video/webm'});
}
