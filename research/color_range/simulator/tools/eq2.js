const fs=require('fs');const A=require('./engine.v20.js'),B=require('./engine.js');const meta=JSON.parse(fs.readFileSync('meta.json'));
const PRE=[[0,0],[0.2,0.289],[0.4,0.579],[0.5,0.724],[0.6,0.868],[0.7,0.981],[0.8,0.999],[1,1]];
for(const key of ['yellow','glass','IMGP1322','red']){const M=meta.find(q=>q.key===key);const b=fs.readFileSync('data/'+key+'.dat.wasm');const x=A.decode(new Uint16Array(b.buffer,b.byteOffset,b.length/2));const img=A.prepare(x,M.w,M.h),r=A.range(img,M.px,0);
for(const mode of (process.argv[2]||'olipisos1').split(',')){const o=[],T=[];for(const E of [A,B]){const y=Float32Array.from(x);const t=performance.now();E.applyPointEdge(y,r.m,{dh:0,cLUT:null,lLUT:E.curveLUT(PRE,1024)},img,mode,null,M.px,0);T.push(performance.now()-t|0);o.push(y)}
 let mx=0;for(let i=0;i<img.n;i++)mx=Math.max(mx,Math.abs(Math.log2(Math.max(o[0][3*i+1],1e-9)/Math.max(o[1][3*i+1],1e-9))));console.log(key,mode,'ms',T.join(' -> '),'max stops diff',mx.toExponential(2))}}
