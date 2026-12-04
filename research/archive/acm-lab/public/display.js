import {parseICC,jpegSegments} from './icc.js';
import {reduceBitmap} from './resize.js';
// Generate lossless, ICC-tagged display-sized previews from the saved JPEG.
// Do not resample the already displayed thumbnail. Never alter experiment data.
const states=new WeakMap();
const observer=typeof ResizeObserver==='undefined'?null:new ResizeObserver(entries=>{for(const entry of entries)schedule(entry.target)});
function crc32(b){let c=0xffffffff;for(const v of b){c^=v;for(let k=0;k<8;k++)c=(c>>>1)^((c&1)?0xedb88320:0)}return (c^0xffffffff)>>>0}
function concat(parts){let out=new Uint8Array(parts.reduce((n,p)=>n+p.length,0)),i=0;for(const p of parts){out.set(p,i);i+=p.length}return out}
export async function tagPNG(blob,icc){
 if(!icc)return blob;
 const packed=new Uint8Array(await new Response(new Blob([icc]).stream().pipeThrough(new CompressionStream('deflate'))).arrayBuffer());
 const name=new TextEncoder().encode('ACM RGB ICC'),payload=concat([name,new Uint8Array([0,0]),packed]);
 const tag=new Uint8Array(12+payload.length),tv=new DataView(tag.buffer);tv.setUint32(0,payload.length);tag.set([105,67,67,80],4);tag.set(payload,8);tv.setUint32(tag.length-4,crc32(tag.subarray(4,tag.length-4)));
 const bytes=new Uint8Array(await blob.arrayBuffer()),view=new DataView(bytes.buffer),parts=[bytes.subarray(0,8)];
 for(let i=8;i+12<=bytes.length;){let n=view.getUint32(i),end=i+n+12;if(end>bytes.length)throw Error('Invalid PNG output');let t=String.fromCharCode(...bytes.subarray(i+4,i+8));if(!['iCCP','sRGB','gAMA','cHRM','cICP'].includes(t))parts.push(bytes.subarray(i,end));if(t==='IHDR')parts.push(tag);i=end;if(t==='IEND')break}
 return new Blob(parts,{type:'image/png'});
}
function release(state){if(state.objectURL){URL.revokeObjectURL(state.objectURL);state.objectURL=null}}
export function displaySize(w,h,cssW,cssH,dpr=1){
 const scale=Math.min(1,cssW*dpr/w,cssH*dpr/h);
 return [Math.max(1,Math.round(w*scale)),Math.max(1,Math.round(h*scale))];
}
function status(img,state,value){
 if(states.get(img)!==state)return;
 img.dataset.resizeState=value;img.style.visibility=value==='ready'?'visible':'hidden';
 img.dispatchEvent(new Event('acm-image-state',{bubbles:true}));
}
function fit(img,s){
 const dpr=window.devicePixelRatio||1;
 img.style.maxWidth=Math.min(s.w,s.w/dpr)+'px';
}
function schedule(img){
 const s=states.get(img);if(!s)return;
 fit(img,s);
 const r=img.getBoundingClientRect();if(r.width<1||r.height<1)return;
 const [w,h]=displaySize(s.w,s.h,r.width,r.height,window.devicePixelRatio||1),key=w+'x'+h;
 if(s.target===key)return;s.target=key;
 clearTimeout(s.timer);status(img,s,'loading');s.timer=setTimeout(()=>render(img,s,w,h,key),35);
}
async function checkedImage(url){const probe=new Image();probe.src=url;await probe.decode()}
async function render(img,s,w,h,key){
 const current=()=>states.get(img)===s&&s.target===key;
 let bitmap=null,newURL=null;
 try{
  let url=s.original;
  if(w!==s.w||h!==s.h){
   const raw=new Uint8Array(await (await fetch(s.original)).arrayBuffer()),info=jpegSegments(raw),profile=info.icc?parseICC(info.icc):null;
   if(!current())return;
   bitmap=await createImageBitmap(new Blob([info.clean],{type:'image/jpeg'}),{colorSpaceConversion:'none',imageOrientation:'none',premultiplyAlpha:'none'});
   if(!current())return;
   const data=reduceBitmap(bitmap,w,h,profile),canvas=document.createElement('canvas');canvas.width=w;canvas.height=h;canvas.getContext('2d',{colorSpace:'srgb'}).putImageData(new ImageData(data,w,h),0,0);
   let blob=await new Promise((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(Error('PNG encode failed')),'image/png'));
   if(info.icc)blob=await tagPNG(blob,info.icc);
   if(!current())return;
   newURL=URL.createObjectURL(blob);url=newURL;
  }
  await checkedImage(url);
  if(!current())return;
  const previous=s.objectURL;
  img.src=url;await img.decode();
  if(!current())return;
  s.objectURL=newURL;newURL=null;if(previous)URL.revokeObjectURL(previous);
  delete img.dataset.resizeWarning;img.removeAttribute('title');status(img,s,'ready');
 }catch(e){if(current()){console.warn('ACM display resize failed',e);img.dataset.resizeWarning=String(e);img.title='表示処理失敗';status(img,s,'error')}}
 finally{bitmap?.close();if(newURL)URL.revokeObjectURL(newURL)}
}
export function setManagedImage(img,url,w,h,source=false){
 const old=states.get(img);if(old){clearTimeout(old.timer);release(old)}
 img.removeAttribute('src');img.width=w;img.height=h;img.style.aspectRatio=w+' / '+h;
 img.style.width=source?'min(100%, '+w+'px, '+(72*w/h)+'vh)':'100%';
 img.style.height='auto';img.style.imageRendering='auto';img.style.marginInline='auto';
 delete img.dataset.resizeWarning;img.removeAttribute('title');
 const s={original:url,w,h,target:null,objectURL:null,timer:null};states.set(img,s);fit(img,s);status(img,s,'loading');
 observer?.observe(img);schedule(img);
}
export function retryManagedImage(img){const s=states.get(img);if(s){s.target=null;schedule(img)}}
export function releaseManagedImages(container){
 for(const img of container.querySelectorAll('img')){let s=states.get(img);if(s){clearTimeout(s.timer);release(s);states.delete(img);observer?.unobserve(img)}}
}
if(typeof window!=='undefined')window.addEventListener('resize',()=>{for(const img of document.querySelectorAll('img'))if(states.has(img))schedule(img)});
