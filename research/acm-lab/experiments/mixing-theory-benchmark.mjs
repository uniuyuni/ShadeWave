// Linear-light two-layer benchmark. Known endpoints are an oracle, not an estimator for photographs.
export function benchmark(runACM){
 const W=256,H=32,cl=x=>Math.max(0,Math.min(1,x)),lin=x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4,enc=x=>x<=.0031308?12.92*x:1.055*x**(1/2.4)-.055;
 const F=[.72,.64,.18].map(lin),gain=1.5,D=F.map(v=>(gain-1)*v),dot=(a,b)=>a.reduce((s,v,k)=>s+v*b[k],0),sub=(a,b)=>a.map((v,k)=>v-b[k]),mix=(a,b,t)=>a.map((v,k)=>v*t+b[k]*(1-t));
 function estimate(I,F,B){let v=sub(F,B);return cl(dot(sub(I,B),v)/Math.max(dot(v,v),1e-12))}
 const results=[];
 for(const [name,b0] of Object.entries({blue:[.27,.45,.74],gray:[.60,.60,.60],ochre:[.70,.58,.25],near:[.71,.63,.19]})){
  const B=b0.map(lin);
  for(const textured of [false,true]){
   const data=new Uint8ClampedArray(W*H*4),samples=[];
   for(let y=0;y<H;y++)for(let x=0;x<W;x++){
    let t=x/(W-1),a=t*t*(3-2*t),b=B.map((v,k)=>cl(v+(textured?.025*Math.sin(x*.8+y*.7+k):0))),I=mix(F,b,a);
    data.set([...I.map(v=>Math.round(enc(v)*255)),255],4*(y*W+x));
    samples.push({a,b,I});
   }
   const r=runACM(data,W,H,{category:'yellow',dl:0,dc:0}),mask=r.results.find(v=>v.mode==='oklab_adaptive').mask;
   let core=0;for(let y=0;y<H;y++)core+=mask[4*(y*W+W-1)]/255/H;
   const modes=['category_endpoint_delta','category_pixel_gain','projection_known_endpoints','projection_constant_background','projection_biased_endpoints'];
   let acc=Object.fromEntries(modes.map(m=>[m,{sq:0,alpha:0,max:0,out:0}]));
   for(let i=0;i<samples.length;i++){
    let {a,b,I}=samples[i],obs=[0,1,2].map(k=>lin(data[4*i+k]/255)),m=cl(mask[4*i]/255/(core||1)),target=I.map((v,k)=>v+a*D[k]);
    const weights={category_endpoint_delta:m,category_pixel_gain:m,projection_known_endpoints:estimate(obs,F,b),projection_constant_background:estimate(obs,F,B),projection_biased_endpoints:estimate(obs,F.map((v,k)=>v+[.01,-.01,.005][k]),B.map((v,k)=>v+[-.01,.01,-.005][k]))};
    for(let mode of modes){let z=weights[mode],out=I.map((v,k)=>v+z*(mode==='category_pixel_gain'?(gain-1)*v:D[k])),e=sub(out,target),s=acc[mode];s.sq+=dot(e,e);s.alpha+=Math.abs(z-a);s.max=Math.max(s.max,...e.map(Math.abs));if(out.some(v=>v<0||v>1))s.out++;}
   }
   results.push({name,textured,separation:Math.sqrt(dot(sub(F,B),sub(F,B))),coreScore:core,metrics:Object.fromEntries(modes.map(m=>[m,{rgbRMSE:Math.sqrt(acc[m].sq/(3*samples.length)),alphaMAE:acc[m].alpha/samples.length,maxError:acc[m].max,gamutViolations:acc[m].out}]))});
  }
 }
 return results;
}

import {readFileSync} from 'node:fs';
const engine=readFileSync(new URL('../public/engine.js',import.meta.url),'utf8');
console.log(JSON.stringify(benchmark(new Function('self',engine+'\nreturn runACM;')({})),null,2));
