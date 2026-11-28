// ICC matrix/TRC RGB v2/v4, D50 PCS -> D65 -> extended linear sRGB -> OKLab.
// No LUT-profile approximation. No clipping of intermediate linear sRGB.
const ascii=(b,i,n)=>String.fromCharCode(...b.subarray(i,i+n));
const fail=s=>{throw Error('ICC: '+s)};
const mul=(a,b)=>Array.from({length:9},(_,i)=>{let r=Math.floor(i/3)*3,c=i%3;return a[r]*b[c]+a[r+1]*b[c+3]+a[r+2]*b[c+6]});
const inv=m=>{let [a,b,c,d,e,f,g,h,i]=m,k=a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g);if(!Number.isFinite(k)||Math.abs(k)<1e-8)fail('singular matrix');return [e*i-f*h,c*h-b*i,b*f-c*e,f*g-d*i,a*i-c*g,c*d-a*f,d*h-e*g,b*g-a*h,a*e-b*d].map(x=>x/k)};
const adapt=[.955473421488075,-.02309845494876471,.06325924320057072,-.0283697093338637,1.0099953980813041,.021041441191917323,.012314014864481998,-.020507649298898964,1.330365926242124];
const xyzToSRGB=[3.2409699419045226,-1.537383177570094,-.4986107602930034,-.9692436362808796,1.8759675015077202,.04155505740717559,.05563007969699366,-.20397695888897652,1.0569715142428786];
const clip=x=>Math.max(0,Math.min(1,x));
export function parseICC(bytes){
 const b=new Uint8Array(bytes),v=new DataView(b.buffer,b.byteOffset,b.byteLength),u32=i=>v.getUint32(i),s15=i=>v.getInt32(i)/65536;
 if(b.length<132||ascii(b,36,4)!=='acsp'||ascii(b,16,4)!=='RGB '||ascii(b,20,4)!=='XYZ ')fail('RGB / XYZ matrix profile required');
 if(![2,4].includes(b[8])||!['mntr','scnr','spac','prtr'].includes(ascii(b,12,4)))fail('unsupported profile class or version');
 const declared=u32(0);if(declared<132||declared>b.length)fail('invalid profile length');
 if(Math.abs(s15(68)-.9642)>.005||Math.abs(s15(72)-1)>.005||Math.abs(s15(76)-.8249)>.005)fail('non-D50 PCS');
 const n=u32(128),tags=new Map();if(n>512||132+12*n>declared)fail('tag table');
 for(let j=0;j<n;j++){let i=132+12*j,k=ascii(b,i,4),off=u32(i+4),size=u32(i+8);if(off<132+12*n||size<8||off+size>declared)fail('tag bounds');tags.set(k,{off,size})}
 if([...tags.keys()].some(k=>/^(A2B|B2A|D2B|B2D)/.test(k)))fail('LUT profile is not supported in this build');
 const get=k=>{let t=tags.get(k);if(!t)fail('missing '+k);return t};
 const xyz=k=>{let {off,size}=get(k);if(size<20||ascii(b,off,4)!=='XYZ ')fail('XYZ tag');return [s15(off+8),s15(off+12),s15(off+16)]};
 const curve=k=>{
  let {off:o,size}=get(k),type=ascii(b,o,4),f;
  if(size<12)fail('short TRC');
  if(type==='curv'){let n=u32(o+8);if(n>65536||12+2*n>size)fail('curve bounds');
   if(n===0)f=x=>x;
   else if(n===1){let g=v.getUint16(o+12)/256;if(g<=0)fail('gamma');f=x=>x**g}
   else {let table=Array.from({length:n},(_,i)=>v.getUint16(o+12+2*i)/65535);f=x=>{let t=x*(n-1),i=Math.min(n-2,Math.floor(t));return table[i]+(table[i+1]-table[i])*(t-i)}}
  }else if(type==='para'){
   let t=v.getUint16(o+8),n=[1,3,4,5,7][t];if(!n||12+4*n>size)fail('parametric curve');
   let [g,a,c,d,e,f0,g0]=Array.from({length:n},(_,j)=>s15(o+12+4*j));if(g<=0||(t>0&&a<=0))fail('parametric gamma');
   f=x=>t===0?x**g:t===1?(x>=-c/a?Math.max(0,a*x+c)**g:0):t===2?(x>=-c/a?Math.max(0,a*x+c)**g+d:d):t===3?(x>=e?Math.max(0,a*x+c)**g:d*x):(x>=e?Math.max(0,a*x+c)**g+f0:d*x+g0);
  }else fail('unsupported TRC '+type);
  const count=4097,table=Float32Array.from({length:count},(_,i)=>f(i/(count-1)));
  if(table.some((x,i)=>!Number.isFinite(x)||x<-.002||x>1.002||(i>0&&x<table[i-1]-1e-6))||table[0]>.005||table[count-1]<.995)fail('non-normalized or non-monotone TRC');
  const inverse=Float32Array.from({length:count},(_,i)=>{let x=i/(count-1),lo=0,hi=count-1;while(hi-lo>1){let mid=(lo+hi)>>1;if(table[mid]<x)lo=mid;else hi=mid}let delta=table[hi]-table[lo];return clip((lo+(delta>1e-9?clip((x-table[lo])/delta):0))/(count-1))});
  return {decode:Float32Array.from({length:256},(_,i)=>f(i/255)),encode:inverse};
 };
 let r=xyz('rXYZ'),g=xyz('gXYZ'),bl=xyz('bXYZ'),m=mul(mul(xyzToSRGB,adapt),[r[0],g[0],bl[0],r[1],g[1],bl[1],r[2],g[2],bl[2]]);
 let name='Embedded RGB ICC';const desc=tags.get('desc');
 if(desc){let {off:o,size}=desc,t=ascii(b,o,4);
  if(t==='desc'&&size>=12){let len=Math.min(u32(o+8),size-12,256);name=ascii(b,o+12,len).replace(/\0/g,'').trim()||name}
  if(t==='mluc'&&size>=28&&u32(o+8)>0&&u32(o+12)>=12){let len=u32(o+20),off=u32(o+24);if(off+len<=size&&len<=512){let chars=[];for(let j=0;j+1<len;j+=2)chars.push(v.getUint16(o+off+j));name=String.fromCharCode(...chars).trim()||name}}
 }
 return {name,matrix:m,inverse:inv(m),curves:['rTRC','gTRC','bTRC'].map(curve)};
}
const concat=parts=>{let n=parts.reduce((s,x)=>s+x.length,0),b=new Uint8Array(n),i=0;for(const p of parts){b.set(p,i);i+=p.length}return b};
export function jpegSegments(bytes){
 const b=new Uint8Array(bytes);if(b[0]!==255||b[1]!==216)throw Error('Not JPEG');
 let i=2,parts=[],chunks=[],expected=0,orientation=1,exifAdobe=false,exifColor=null;
 function exif(a){
  try{if(ascii(a,0,6)!=='Exif\0\0')return;let v=new DataView(a.buffer,a.byteOffset+6,a.length-6),le=v.getUint16(0)===0x4949;
   if(v.getUint16(2,le)!==42)return;let u16=i=>v.getUint16(i,le),u32=i=>v.getUint32(i,le);
   const ifd=(off,fn)=>{let n=u16(off);if(n>1024)return;for(let i=0;i<n;i++)fn(off+2+12*i)};
   ifd(u32(4),i=>{let tag=u16(i);if(tag===0x112&&u16(i+2)===3)orientation=u16(i+8);if(tag===0x8769)ifd(u32(i+8),j=>{let t=u16(j);if(t===0xa001)exifColor=u16(j+8);if(t===0xa005)ifd(u32(j+8),k=>{if(u16(k)===1){let bytes=new Uint8Array(v.buffer,v.byteOffset+k+8,4);if(ascii(bytes,0,3)==='R03')exifAdobe=true}})})});
  }catch{} 
 }
 while(i<b.length){
  let start=i;if(b[i++]!==255)throw Error('Invalid JPEG marker');while(b[i]===255)i++;
  let marker=b[i++];if(marker===0xda||marker===0xd9){parts.push(b.subarray(start));break}
  if(marker===0x01||(marker>=0xd0&&marker<=0xd7)){parts.push(b.subarray(start,i));continue}
  if(i+2>b.length)throw Error('Truncated JPEG');let n=(b[i]<<8)|b[i+1],end=i+n;if(n<2||end>b.length)throw Error('JPEG segment bounds');
  let a=b.subarray(i+2,end),icc=marker===0xe2&&ascii(a,0,12)==='ICC_PROFILE\0';
  if(icc){let seq=a[12],total=a[13];if(!seq||!total||seq>total||chunks[seq-1]||(expected&&expected!==total))fail('JPEG ICC chunks');expected=total;chunks[seq-1]=a.subarray(14)}
  else if(marker===0xe1){exif(a)} // discard EXIF/XMP to avoid implicit color conversion; preserve orientation separately
  else parts.push(b.subarray(start,end));
  i=end;
 }
 if(expected&&(chunks.length!==expected||Array.from({length:expected},(_,i)=>!chunks[i]).some(Boolean)))fail('missing JPEG ICC chunk');
 return {icc:expected?concat(chunks):null,clean:concat([b.subarray(0,2),...parts]),orientation:orientation>=1&&orientation<=8?orientation:1,exifColor,exifAdobe};
}
export function tagJPEG(bytes,icc){
 if(!icc)return bytes;
 const {clean}=jpegSegments(bytes),b=new Uint8Array(icc),limit=65519,n=Math.ceil(b.length/limit);
 if(n>255)fail('profile too large');let parts=[clean.subarray(0,2)];
 for(let i=0;i<n;i++){let chunk=b.subarray(i*limit,(i+1)*limit),a=new Uint8Array(18+chunk.length),len=16+chunk.length;a.set([255,226,len>>8,len&255],0);a.set(Array.from('ICC_PROFILE\0',x=>x.charCodeAt(0)),4);a[16]=i+1;a[17]=n;a.set(chunk,18);parts.push(a)}
 parts.push(clean.subarray(2));return concat(parts);
}
export async function pngProfile(bytes){
 const b=new Uint8Array(bytes),v=new DataView(b.buffer,b.byteOffset,b.byteLength);
 if(b.length<8||b[0]!==137||ascii(b,1,3)!=='PNG')throw Error('Not PNG');
 let parts=[b.subarray(0,8)],icc=null,other=false,srgb=false,gamma=null,chroma=null;
 for(let i=8;i+12<=b.length;){let n=v.getUint32(i),end=i+12+n;if(end>b.length)throw Error('PNG chunk bounds');let t=ascii(b,i+4,4),a=b.subarray(i+8,end-4);
  if(t==='iCCP'){let k=a.indexOf(0);if(k<1||a[k+1]!==0||icc)fail('invalid PNG iCCP');if(typeof DecompressionStream==='undefined')fail('PNG ICC decompression unavailable');let stream=new Blob([a.subarray(k+2)]).stream().pipeThrough(new DecompressionStream('deflate'));let rd=stream.getReader(),chunks=[],size=0;while(true){let {done,value}=await rd.read();if(done)break;size+=value.length;if(size>4*1024*1024){await rd.cancel();fail('ICC too large')}chunks.push(value)}icc=concat(chunks)}
  else if(t==='sRGB')srgb=true;
  else if(t==='gAMA'){if(n!==4)fail('invalid PNG gamma');gamma=v.getUint32(i+8);other=true}
  else if(t==='cHRM'){if(n!==32)fail('invalid PNG chromaticities');chroma=Array.from({length:8},(_,j)=>v.getUint32(i+8+4*j));other=true}
  else if(t==='cICP')other=true;
  else parts.push(b.subarray(i,end));
  i=end;if(t==='IEND')break;
 }
 if(!icc&&!srgb&&other){let std=[31270,32900,64000,33000,30000,60000,15000,6000];if(gamma!==45455||!chroma||chroma.some((x,i)=>Math.abs(x-std[i])>5))fail('PNG without ICC has non-sRGB or ambiguous color metadata');}
 return {icc,clean:concat(parts),orientation:1,srgb};
}
export function applyMatrix(m,r,g,b){return [m[0]*r+m[1]*g+m[2]*b,m[3]*r+m[4]*g+m[5]*b,m[6]*r+m[7]*g+m[8]*b]}
export function displayCapabilities(){let gamut=matchMedia('(color-gamut: rec2020)').matches?'Rec.2020':matchMedia('(color-gamut: p3)').matches?'P3相当以上':'sRGB相当または不明';let canvasP3=false,float16=false;try{let c=document.createElement('canvas'),x=c.getContext('2d',{colorSpace:'display-p3',colorType:'float16'});canvasP3=x?.getContextAttributes?.().colorSpace==='display-p3';float16=x?.getImageData(0,0,1,1,{colorSpace:'display-p3',pixelFormat:'rgba-float16'}).pixelFormat==='rgba-float16'}catch{}return {gamut,canvasP3,float16,ua:navigator.userAgent}}

// A locally constructed ICC v4 matrix profile for the standard Adobe RGB (1998)
// encoding, not Adobe's proprietary profile file. D50-adapted primaries and
// gamma 563/256 from the published encoding specification.
export function standardAdobeRGB(){
 const str=(b,o,s)=>b.set(Array.from(s,c=>c.charCodeAt(0)),o);
 const block=(type,n)=>{let b=new Uint8Array(n);str(b,0,type);return b};
 const fixed=(b,o,x)=>new DataView(b.buffer).setInt32(o,Math.round(x*65536));
 const xyz=values=>{let b=block('XYZ ',20);values.forEach((x,i)=>fixed(b,8+4*i,x));return b};
 const mluc=s=>{let b=block('mluc',28+2*s.length),v=new DataView(b.buffer);v.setUint32(8,1);v.setUint32(12,12);str(b,16,'enUS');v.setUint32(20,2*s.length);v.setUint32(24,28);for(let i=0;i<s.length;i++)v.setUint16(28+2*i,s.charCodeAt(i));return b};
 const trc=block('curv',14),tv=new DataView(trc.buffer);tv.setUint32(8,1);tv.setUint16(12,563);
 const chad=block('sf32',44);inv(adapt).forEach((x,i)=>fixed(chad,8+4*i,x));
 const tags=[['desc',mluc('Adobe RGB (1998) - ACM standard encoding')],['cprt',mluc('ACM generated from public color encoding specification')],['wtpt',xyz([.9642,1,.8249])],['chad',chad],['rXYZ',xyz([.6097559,.3111242,.0194811])],['gXYZ',xyz([.2052401,.625656,.0608902])],['bXYZ',xyz([.149224,.0632197,.7448387])],['rTRC',trc],['gTRC',trc],['bTRC',trc]];
 const align=n=>(n+3)&~3;
 let offset=132+12*tags.length,size=offset+tags.reduce((n,[,b])=>n+align(b.length),0),b=new Uint8Array(size),v=new DataView(b.buffer);
 v.setUint32(0,size);v.setUint32(8,0x04300000);str(b,12,'mntr');str(b,16,'RGB ');str(b,20,'XYZ ');[2026,11,28,0,0,0].forEach((x,i)=>v.setUint16(24+2*i,x));str(b,36,'acsp');v.setUint32(64,1);[.9642,1,.8249].forEach((x,i)=>fixed(b,68+4*i,x));v.setUint32(128,tags.length);
 tags.forEach(([name,t],i)=>{let o=132+12*i;str(b,o,name);v.setUint32(o+4,offset);v.setUint32(o+8,t.length);b.set(t,offset);offset+=align(t.length)});
 return b;
}
export function resolveInputColor(info, fallback='auto'){
 if(info.icc)return {icc:info.icc,label:parseICC(info.icc).name,source:'embedded-icc'};
 // Explicit EXIF 2 is a widely used nonstandard Adobe RGB code. R03 is DCF
 // Adobe RGB; 65535 by itself is uncalibrated, not an Adobe RGB identifier.
 if(info.exifAdobe&&info.exifColor===1){
  if(fallback==='auto')fail('EXIF色空間が矛盾しています。写真の色空間を指定してください。');
 }else if(info.exifAdobe||info.exifColor===2){
  return {icc:standardAdobeRGB(),label:'Adobe RGB (1998)・EXIFから判定',source:'exif-adobe'};
 }else if(info.exifColor===1||info.srgb){
  return {icc:null,label:'sRGB・メタデータから判定',source:'metadata-srgb'};
 }
 if(fallback==='adobe')return {icc:standardAdobeRGB(),label:'Adobe RGB (1998)・手動指定',source:'manual-adobe'};
 if(fallback==='srgb')return {icc:null,label:'sRGB・手動指定',source:'manual-srgb'};
 if(info.exifColor!==null&&info.exifColor!==undefined)fail('ICCなし・EXIF色空間が未定義です。「ICCなし画像の色空間」で指定してください。');
 return {icc:null,label:'ICCなし・sRGB仮定（未確認）',source:'assumed-srgb'};
}
