export function runMixedBoundaryBenchmark(runACM){
 const w=256,h=96,lin=x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4,enc=x=>x<=.0031308?12.92*x:1.055*x**(1/2.4)-.055;
 const F=[65,145,50].map(x=>lin(x/255)),B=[[70,125,210],[190,165,95],[165,165,165]].map(v=>v.map(x=>lin(x/255)));
 const image=new Uint8ClampedArray(w*h*4);
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){let a=x/(w-1),b=B[Math.floor(y/32)],i=4*(y*w+x);image.set([...F.map((v,k)=>Math.round(255*enc(a*v+(1-a)*b[k]))),255],i)}
 const r=runACM(image,w,h,{category:'green',dl:0,dc:0});
 return r.results.filter(v=>['hls','oklab_base','oklab_adaptive'].includes(v.mode)).map(v=>({mode:v.mode,rows:[0,1,2].map(k=>{let m=Array.from({length:w},(_,x)=>v.mask[4*((k*32+16)*w+x)]/255),max=m[w-1],norm=m.map(t=>t/(max||1));return {background:['blue','ochre','gray'][k],alphaSamples:[0,.25,.5,.75,1].map(a=>+m[Math.round(a*(w-1))].toFixed(3)),normalizedMAE:+(norm.reduce((s,t,x)=>s+Math.abs(t-x/(w-1)),0)/w).toFixed(4)}})}));
}
import {readFileSync} from 'node:fs';
const engine=readFileSync(new URL('../public/engine.js',import.meta.url),'utf8');
console.log(JSON.stringify(runMixedBoundaryBenchmark(new Function('self',engine+'\nreturn runACM;')({})),null,2));
