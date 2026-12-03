const E=require('./engine.js'),fs=require('fs');const meta=JSON.parse(fs.readFileSync('meta.json'));
for(const k of process.argv.slice(2)){const M=meta.find(m=>m.key===k);const b=fs.readFileSync(`data/${k}.bin`);
const u=new Uint16Array(b.buffer,b.byteOffset,b.length/2);const x=E.decode(u);let t0=Date.now();const img=E.prepare(x,M.w,M.h);const tp=Date.now()-t0;
const rd=f=>{const b=fs.readFileSync(f);return new Float32Array(b.buffer,b.byteOffset,b.length/4)};
for(const [t,tag] of [[0,'m0'],[1,'m1']]){t0=Date.now();const r=E.range(img,M.px,t);const dt=Date.now()-t0;const ref=rd(`ref/${k}_${tag}.f32`);
let mx=0,s=0,I=0,U=0;for(let i=0;i<ref.length;i++){const d=Math.abs(r.m[i]-ref[i]);mx=Math.max(mx,d);s+=d;const a=r.m[i]>.5,c=ref[i]>.5;I+=a&&c;U+=a||c}
console.log(k,tag,'ms',dt,'prep',tp,'maxdiff',mx.toFixed(4),'mean',(s/ref.length).toExponential(2),'IoU',(I/U).toFixed(4),'seedneutral',r.seed.neutral);
if(tag==='m1'){const y=Float32Array.from(x);t0=Date.now();E.applyPoint(y,r.m,{hue:1,sat:.5,light:.5});const rgba=E.display(y,new Uint8ClampedArray(M.w*M.h*4));
const D=fs.readFileSync(`ref/${k}_disp.u8`);let big=0,sum=0,mm=0;for(let i=0;i<M.w*M.h;i++)for(let c=0;c<3;c++){const d=Math.abs(rgba[4*i+c]-D[3*i+c]);sum+=d;if(d>2)big++;mm=Math.max(mm,d)}
console.log('  disp ms',Date.now()-t0,'mean abs',(sum/(M.w*M.h*3)).toFixed(3),'>2 levels',(100*big/(M.w*M.h*3)).toFixed(3)+'%','max',mm)}}}
