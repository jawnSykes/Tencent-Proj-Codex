import { localTime } from './core.js';

export function loadVideo(fileOrURL) {
  return new Promise((resolve,reject)=>{
    const video=document.createElement('video');
    video.muted=true;video.playsInline=true;video.preload='auto';video.crossOrigin='anonymous';
    const owned=typeof fileOrURL!=='string';const url=owned?URL.createObjectURL(fileOrURL):fileOrURL;
    const timeout=setTimeout(()=>fail(new Error('Video loading timed out. Check the file and browser codec support.')),20000);
    const fail=(error)=>{clearTimeout(timeout);video.removeAttribute('src');video.load();if(owned)URL.revokeObjectURL(url);reject(error);};
    video.onerror=()=>fail(new Error('Cannot decode this video. Use a browser-supported MP4 (H.264) or WebM (VP8/VP9).'));
    video.onloadeddata=()=>{
      clearTimeout(timeout);video.onerror=null;video.onloadeddata=null;
      if(!Number.isFinite(video.duration)||video.duration<=0){fail(new Error('The video needs a finite, positive duration.'));return;}
      let stopped=false;let callback=null;
      const record=(_,metadata)=>{video.presentedTime=metadata.mediaTime;video.presentedFrames=metadata.presentedFrames;if(!stopped)callback=video.requestVideoFrameCallback(record);};
      if(video.requestVideoFrameCallback)callback=video.requestVideoFrameCallback(record);
      resolve({element:video,name:owned?fileOrURL.name:url.split('/').pop(),dispose(){stopped=true;if(callback!==null)video.cancelVideoFrameCallback(callback);video.pause();video.removeAttribute('src');video.load();if(owned)URL.revokeObjectURL(url);}});
    };
    video.src=url;video.load();
  });
}

export function loadImage(fileOrURL) {
  return new Promise((resolve,reject)=>{
    const image=new Image();image.crossOrigin='anonymous';
    const owned=typeof fileOrURL!=='string',url=owned?URL.createObjectURL(fileOrURL):fileOrURL;
    image.onload=()=>resolve({element:image,name:owned?fileOrURL.name:url.split('/').pop(),dispose(){if(owned)URL.revokeObjectURL(url);}});
    image.onerror=()=>{if(owned)URL.revokeObjectURL(url);reject(new Error('Unable to load image.'));};image.src=url;
  });
}

export function seekVideo(video,time) {
  const target=localTime(time,video.duration);
  if(Math.abs(video.currentTime-target)<0.002 && !video.seeking)return Promise.resolve();
  return new Promise((resolve,reject)=>{
    const timeout=setTimeout(()=>done(new Error('Video seek timed out.')),10000);
    const done=(error)=>{clearTimeout(timeout);video.removeEventListener('seeked',onSeek);video.removeEventListener('error',onError);if(error)reject(error);else resolve();};
    const onSeek=()=>done();const onError=()=>done(new Error('Video seek failed.'));
    video.addEventListener('seeked',onSeek,{once:true});video.addEventListener('error',onError,{once:true});
    video.currentTime=target;
  });
}

export class VideoPair {
  constructor() {this.items={};this.syncCorrections=0;this.playing=false;}
  get ready(){return !!(this.items.background&&this.items.object);}
  get duration(){return this.ready?Math.min(this.items.background.element.duration,this.items.object.element.duration):0;}
  get time(){return this.items.background?.element.currentTime||0;}
  replace(name,item){this.items[name]?.dispose();this.items[name]=item;}
  async play(){
    if(!this.ready)return;
    const videos=Object.values(this.items).map((x)=>x.element).filter((x)=>x instanceof HTMLVideoElement);
    try{await Promise.all(videos.map((v)=>v.play()));this.playing=true;}
    catch(error){videos.forEach((v)=>v.pause());this.playing=false;throw error;}
  }
  pause(){Object.values(this.items).forEach((x)=>{if(x.element instanceof HTMLVideoElement)x.element.pause();});this.playing=false;}
  async seek(time){await Promise.all(Object.values(this.items).filter((x)=>x.element instanceof HTMLVideoElement).map((x)=>seekVideo(x.element,time)));}
  synchronize(){
    if(!this.playing||!this.ready)return;
    for(const name of ['object','mask','depth','geometry']){
      const element=this.items[name]?.element;
      if(!(element instanceof HTMLVideoElement)||element.seeking)continue;
      const target=localTime(this.time,element.duration);
      const delta=target-element.currentTime;
      if(Math.abs(delta)>.12){element.currentTime=target;this.syncCorrections++;}
      else element.playbackRate=Math.abs(delta)>.02?1+Math.sign(delta)*.03:1;
    }
  }
  quality(){return Object.fromEntries(Object.entries(this.items).filter(([,v])=>v.element instanceof HTMLVideoElement).map(([key,v])=>{
    const q=v.element.getVideoPlaybackQuality?.();
    return [key,{width:v.element.videoWidth,height:v.element.videoHeight,duration:v.element.duration,currentTime:v.element.currentTime,presentedTime:v.element.presentedTime??null,totalVideoFrames:q?.totalVideoFrames??null,droppedVideoFrames:q?.droppedVideoFrames??null}];
  }));}
  sources(){return Object.fromEntries(Object.entries(this.items).map(([key,value])=>[key,value.element]));}
  dispose(){this.pause();Object.values(this.items).forEach((x)=>x.dispose());this.items={};}
}
