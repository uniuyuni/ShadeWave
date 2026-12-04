const fs=require('fs');const E=require('./engine.js');const meta=JSON.parse(fs.readFileSync('meta.json'));
const PRE=[[0,0],[0.2,0.289],[0.4,0.579],[0.5,0.724],[0.6,0.868],[0.7,0.981],[0.8,0.999],[1,1]];
const Fs=(process.argv[2]||'4').split(',').map(Number);
for(const key of ['yellow','glass','IMGP1322','red','DSF6470']){const M=meta.find(q=>q.key===key);if(!M){console.log('no',key);continue}const b=fs.readFileSync('data/'+key+'.dat.wasm');const x=E.decode(new Uint16Array(b.buffer,b.byteOffset,b.length/2));const img=E.prepare(x,M.w,M.h),r=E.range(img,M.px,0);
 const run=(F)=>{E.setFast(F);const y=Float32Array.from(x);const t=performance.now();E.applyPointEdge(y,r.m,{dh:0,cLUT:null,lLUT:E.curveLUT(PRE,1024)},img,'olipisos1',null,M.px,0);return [y,performance.now()-t|0]};
 run(0);const [y0,t0]=run(0);let line=key+' base '+t0+'ms';
 for(const F of Fs){run(F);const [y1,t1]=run(F);let mx=0,s=0,c=0;for(let i=0;i<img.n;i++){const d=Math.abs(Math.log2(Math.max(y0[3*i+1],1e-9)/Math.max(y1[3*i+1],1e-9)));mx=Math.max(mx,d);if(d>.02)c++;}
  line+=` | F${F} ${t1}ms max ${mx.toFixed(3)} >0.02:${(100*c/img.n).toFixed(2)}%`}
 console.log(line);E.setFast(0)}
