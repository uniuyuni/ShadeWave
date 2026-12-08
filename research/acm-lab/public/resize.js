// Separable positive low-pass filter. The support grows with reduction ratio.
// Filter in linear source RGB, then encode using the original profile TRCs.
export const RESIZE_VERSION='linear-gaussian-v2';
const clip=x=>Math.max(0,Math.min(1,x));
export function weights(src,dst){
 if(!Number.isInteger(src)||!Number.isInteger(dst)||dst<1||src<dst)throw Error('Invalid reduction dimensions');
 if(src===dst)return Array.from({length:dst},(_,i)=>({start:i,w:[1]}));
 const scale=src/dst,sigma=.46*scale,radius=3.5*sigma;
 return Array.from({length:dst},(_,i)=>{
  const center=(i+.5)*scale-.5,start=Math.max(0,Math.ceil(center-radius)),end=Math.min(src-1,Math.floor(center+radius));
  const w=Array.from({length:end-start+1},(_,j)=>Math.exp(-.5*((start+j-center)/sigma)**2));
  const sum=w.reduce((a,b)=>a+b,0);return {start,w:w.map(x=>x/sum)};
 });
}
const srgbDecode=Float32Array.from({length:256},(_,i)=>{let x=i/255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4});
function encode(v,curve){v=clip(v);if(!curve)return v<=.0031308?12.92*v:1.055*v**(1/2.4)-.055;let t=curve.encode,x=v*(t.length-1),i=Math.min(t.length-2,Math.floor(x));return t[i]+(t[i+1]-t[i])*(x-i)}
// readRows(y,n) provides unscaled numeric RGBA. Only a small strip is read at once.
export function reduceRGBA(sw,sh,dw,dh,readRows,profile=null){
 const wx=weights(sw,dw),wy=weights(sh,dh),reverse=Array.from({length:sh},()=>[]);
 for(let y=0;y<dh;y++){const {start,w}=wy[y];w.forEach((v,k)=>reverse[start+k].push([y,v]))}
 const decode=profile?profile.curves.map(c=>c.decode):[srgbDecode,srgbDecode,srgbDecode];
 const accum=new Float32Array(dw*dh*3),row=new Float32Array(dw*3);
 const strip=Math.max(1,Math.min(64,Math.floor(1048576/sw)));
 for(let y0=0;y0<sh;y0+=strip){
  let count=Math.min(strip,sh-y0),rgba=readRows(y0,count);
  if(rgba.length!==sw*count*4)throw Error('Invalid source strip');
  for(let y=0;y<count;y++){
   for(let x=0;x<dw;x++){let {start,w}=wx[x],r=0,g=0,b=0;
    for(let j=0;j<w.length;j++){let k=(y*sw+start+j)*4,a=rgba[k+3]/255,f=w[j];r+=f*(decode[0][rgba[k]]*a+1-a);g+=f*(decode[1][rgba[k+1]]*a+1-a);b+=f*(decode[2][rgba[k+2]]*a+1-a)}
    let k=x*3;row[k]=r;row[k+1]=g;row[k+2]=b;
   }
   for(const [oy,f] of reverse[y0+y]){let offset=oy*dw*3;for(let k=0;k<row.length;k++)accum[offset+k]+=row[k]*f}
  }
 }
 const out=new Uint8ClampedArray(dw*dh*4);
 for(let i=0;i<dw*dh;i++){for(let c=0;c<3;c++)out[4*i+c]=Math.round(255*encode(accum[3*i+c],profile?.curves[c]));out[4*i+3]=255}
 return out;
}
export function reduceBitmap(bitmap,dw,dh,profile){
 const sw=bitmap.width,sh=bitmap.height,c=document.createElement('canvas');c.width=sw;c.height=Math.max(1,Math.min(64,Math.floor(1048576/sw)));
 const ctx=c.getContext('2d',{colorSpace:'srgb',willReadFrequently:true});
 ctx.imageSmoothingEnabled=false;
 return reduceRGBA(sw,sh,dw,dh,(y,n)=>{ctx.clearRect(0,0,sw,n);ctx.drawImage(bitmap,0,y,sw,n,0,0,sw,n);return ctx.getImageData(0,0,sw,n).data},profile);
}
export function orientRGBA(data,w,h,orientation){
 if(orientation===1)return {rgba:data,w,h};
 const swap=orientation>=5,dw=swap?h:w,dh=swap?w:h,out=new Uint8ClampedArray(data.length);
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){
  const xy=orientation===2?[w-1-x,y]:orientation===3?[w-1-x,h-1-y]:orientation===4?[x,h-1-y]:orientation===5?[y,x]:orientation===6?[h-1-y,x]:orientation===7?[h-1-y,w-1-x]:[y,w-1-x];
  let a=(y*w+x)*4,b=(xy[1]*dw+xy[0])*4;out[b]=data[a];out[b+1]=data[a+1];out[b+2]=data[a+2];out[b+3]=data[a+3];
 }
 return {rgba:out,w:dw,h:dh};
}
