const fs=require('fs');const E=require('./engine.tp.js');const meta=JSON.parse(fs.readFileSync('meta.json'));
const PRE=[[0,0],[0.2,0.289],[0.4,0.579],[0.5,0.724],[0.6,0.868],[0.7,0.981],[0.8,0.999],[1,1]];
const M=meta.find(q=>q.key==='yellow');const b=fs.readFileSync('data/yellow.dat.wasm');const x=E.decode(new Uint16Array(b.buffer,b.byteOffset,b.length/2));const img=E.prepare(x,M.w,M.h),r=E.range(img,M.px,0);
E.setFast(+process.argv[2]||0);for(let it=0;it<3;it++){for(const k in E.T)delete E.T[k];const y=Float32Array.from(x);const t=performance.now();E.applyPointEdge(y,r.m,{dh:0,cLUT:null,lLUT:E.curveLUT(PRE,1024)},img,'olipisos1',null,M.px,0);if(it==2){console.log('total',performance.now()-t|0,'K',globalThis.__K);console.log(Object.entries(E.T).map(([k,v])=>k+' '+(v|0)).join('  '))}}
