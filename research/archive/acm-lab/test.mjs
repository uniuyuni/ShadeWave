import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import worker from './worker.js';
const sandbox={self:{}};
vm.createContext(sandbox);
vm.runInContext(readFileSync(new URL('./public/engine.js',import.meta.url),'utf8'),sandbox);
const run=sandbox.runACM;
const data=new Uint8ClampedArray([100,150,80,255,30,100,200,255,128,128,128,255,255,0,0,255]);
const opts={category:'green',dl:0,dc:0,hue:0,width:1};
test('identity, deterministic masks, finite metrics, two-strength sweep',()=>{
 let a=run(data,2,2,opts,new Uint8Array([1,0,0,0]));
 assert.equal(a.results.length,4);
 for(const x of a.results){assert.deepEqual(Array.from(x.rgba),Array.from(data));assert.ok(Number.isFinite(x.metrics.mean_delta_ok))}
 let b=run(data,2,2,{...opts,dl:-.5,dc:.5,sweep:true}),c=run(data,2,2,{...opts,dl:-.5,dc:.5,sweep:true});
 assert.equal(b.results.length,8);for(let i=0;i<8;i++){assert.deepEqual(Array.from(b.results[i].rgba),Array.from(c.results[i].rgba));assert.ok(Number.isFinite(b.results[i].metrics.mean_delta_ok))}
});
test('fixed mask does not edit blue pixel when green selected',()=>{
 let a=run(data,2,2,{...opts,dl:-.5,dc:.5});for(const x of a.results.slice(0,2))assert.deepEqual(Array.from(x.rgba.slice(4,8)),Array.from(data.slice(4,8)));
});
test('cloud endpoints fail closed and authenticated storage round trip',async()=>{
 const map=new Map(),bucket={
 async put(k,v,opts){map.set(k,{v,opts})},
 async get(k){let x=map.get(k);return x?{body:x.v,json:async()=>JSON.parse(typeof x.v==='string'?x.v:new TextDecoder().decode(x.v))}:null},
 async head(k){return map.has(k)?{}:null},
 async list({prefix}){return{objects:[...map].filter(([k])=>k.startsWith(prefix)).map(([k,x])=>({key:k,customMetadata:x.opts?.customMetadata,uploaded:new Date()})),truncated:false}}
 };
 const token='test-only-long-secret-123456789',env={ACM_RESULTS:bucket,LAB_TOKEN:token};
 const req=(path,method='GET',body,auth=true)=>new Request('https://example.invalid/api/'+path,{method,body,headers:auth?{Authorization:'Bearer '+token}:{}});
 assert.equal((await worker.fetch(req('experiments'),{})).status,503);
 assert.deepEqual(await (await worker.fetch(req('status'),{})).json(),{version:'0.4.4',storage:false,tokenConfigured:false,configured:false});
 assert.deepEqual(await (await worker.fetch(req('status'),env)).json(),{version:'0.4.4',storage:true,tokenConfigured:true,configured:true});
 assert.equal((await worker.fetch(req('experiments'),{ACM_RESULTS:bucket})).status,503);
 assert.equal((await worker.fetch(req('experiments','GET',undefined,false),env)).status,401);
 const id='8234567890123-12345678-1234-1234-1234-123456789012',route='experiments/'+id;
 assert.equal((await worker.fetch(req(route,'PUT','{"test":true}'),env)).status,200);
 assert.deepEqual(await (await worker.fetch(req(route),env)).json(),{test:true});
 assert.equal((await (await worker.fetch(req('experiments'),env)).json()).items.length,1);
 assert.equal((await worker.fetch(req(route+'/votes','POST',JSON.stringify({pair:0,choice:'A',reason:'test'})),env)).status,200);
 assert.equal((await (await worker.fetch(req(route+'/votes'),env)).json()).votes.length,1);
});


import {planFor,reviewPairs,remaining,report} from './public/research.js';
test('automatic presets select dominant color and avoid pretending real masks exist',()=>{
 const sample={rgba:new Uint8ClampedArray([20,130,20,255,10,100,20,255])};
 const plans=planFor(sample);assert.equal(plans.length,2);assert.ok(plans.every(x=>x.options.category==='green'&&!x.options.sweep));
 assert.equal(planFor({...sample,truth:new Uint8Array([1,1])}).length,1);
 assert.equal(planFor({rgba:new Uint8ClampedArray([128,128,128,255])})[0].options.category,'global');
});
test('automatic review tracks unanswered pairs and reports limits',()=>{
 const results=['hls','oklab_fixed','oklab_base','oklab_adaptive'].map((mode,i)=>({mode,strength:1,image:String(i),metrics:{iou:.5+i*.005,outside_delta_ok:.001,affected_pct:20+i}}));
 const pairs=reviewPairs(results,true);assert.equal(pairs.length,3);
 const record={results,pairs,votes:[{pair:1,choice:'tie'}]};assert.deepEqual(remaining(record),[0,2]);assert.ok(report(record).some(x=>x.includes('明確な改善を確認できません')));
 const real={...record,results:results.map(x=>({...x,metrics:{affected_pct:20}}))};assert.ok(report(real).some(x=>x.includes('正解マスクがない')));
 assert.equal(reviewPairs(results.map(x=>({...x,image:'same'})),true).length,0);
});


import {parseICC,jpegSegments,tagJPEG,applyMatrix} from './public/icc.js';
function adobeFixture(){
 const tags=[['rXYZ',[.6097559,.3111242,.0194811]],['gXYZ',[.2052401,.625656,.0608902]],['bXYZ',[.149224,.0632197,.7448387]],['rTRC',null],['gTRC',null],['bTRC',null]];
 const b=new Uint8Array(132+12*tags.length+20*tags.length),v=new DataView(b.buffer);
 const str=(i,s)=>b.set(Array.from(s,c=>c.charCodeAt(0)),i),fix=(i,x)=>v.setInt32(i,Math.round(x*65536));
 v.setUint32(0,b.length);b[8]=2;str(12,'mntr');str(16,'RGB ');str(20,'XYZ ');str(36,'acsp');fix(68,.9642);fix(72,1);fix(76,.8249);v.setUint32(128,tags.length);
 tags.forEach(([k,c],j)=>{let i=132+j*12,o=132+12*tags.length+20*j;str(i,k);v.setUint32(i+4,o);v.setUint32(i+8,20);if(c){str(o,'XYZ ');c.forEach((x,n)=>fix(o+8+n*4,x))}else{str(o,'curv');v.setUint32(o+8,1);v.setUint16(o+12,563)}});
 return b;
}
test('Adobe RGB matrix retains colors outside sRGB and inverts accurately',()=>{
 const profile=parseICC(adobeFixture()),green=applyMatrix(profile.matrix,0,1,0),back=applyMatrix(profile.inverse,...green);
 assert.ok(green[0]<-.39&&green[0]>-.41&&green[2]<-.04&&Math.abs(green[1]-1)<.001);
 assert.ok(Math.abs(back[0])+Math.abs(back[1]-1)+Math.abs(back[2])<1e-9);
 assert.ok(Math.abs(profile.curves[0].decode[128]-(128/255)**(563/256))<1e-6);
});
test('JPEG ICC bytes round trip, invalid profile rejected',()=>{
 const icc=adobeFixture(),tagged=tagJPEG(new Uint8Array([255,216,255,217]),icc),parts=jpegSegments(tagged);
 assert.deepEqual(parts.icc,icc);assert.deepEqual(parts.clean,new Uint8Array([255,216,255,217]));
 const bad=icc.slice();bad[36]=0;assert.throws(()=>parseICC(bad));
});
test('ICC engine identity and finite color change',()=>{
 const profile=parseICC(adobeFixture()),pix=new Uint8ClampedArray([0,255,0,255,128,128,128,255,50,90,40,255]),o={category:'global',dl:0,dc:0,hue:0};
 const a=run(pix,3,1,o,null,()=>{},profile);
 for(const r of a.results){assert.deepEqual(Array.from(r.rgba),Array.from(pix));assert.ok(r.metrics.mean_delta_ok<1e-6)}
 for(const r of run(pix,3,1,{...o,dc:.5},null,()=>{},profile).results)assert.ok(Number.isFinite(r.metrics.mean_delta_ok));
});


import {standardAdobeRGB,resolveInputColor} from './public/icc.js';
test('missing ICC: EXIF R03, explicit Adobe RGB and ambiguous manual fallback',()=>{
 const meta={icc:null,exifColor:65535,exifAdobe:true};
 const a=resolveInputColor(meta);
 assert.equal(a.source,'exif-adobe');assert.equal(resolveInputColor({exifColor:2}).source,'exif-adobe');
 assert.throws(()=>resolveInputColor({...meta,exifAdobe:false}));
 assert.equal(resolveInputColor({...meta,exifAdobe:false},'adobe').source,'manual-adobe');
 assert.equal(resolveInputColor({exifColor:1},'adobe').source,'metadata-srgb');
 assert.equal(resolveInputColor({icc:standardAdobeRGB()},'srgb').source,'embedded-icc');
 const profile=parseICC(a.icc),green=applyMatrix(profile.matrix,0,1,0);
 assert.ok(green[0]<-.39&&green[2]<-.04);
 assert.deepEqual(jpegSegments(tagJPEG(new Uint8Array([255,216,255,217]),a.icc)).icc,a.icc);
});


import {weights,reduceRGBA,orientRGBA} from './public/resize.js';
import {tagPNG} from './public/display.js';
import {pngProfile} from './public/icc.js';
test('linear antialiasing suppresses high-frequency checkerboard during fractional reduction',()=>{
 const n=240,b=new Uint8ClampedArray(n*n*4);
 for(let y=0;y<n;y++)for(let x=0;x<n;x++){let i=(y*n+x)*4,v=(x+y)%2?255:0;b.set([v,v,v,255],i)}
 const out=reduceRGBA(n,n,23,23,(y,c)=>b.subarray(y*n*4,(y+c)*n*4));
 const values=out.filter((_,i)=>i%4===0),min=Math.min(...values),max=Math.max(...values);
 assert.ok(min>=186&&max<=189&&max-min<=2);
 for(const t of weights(240,23))assert.ok(Math.abs(t.w.reduce((a,b)=>a+b,0)-1)<1e-10);
});
test('linear resize retains flat RGB color, source ICC and EXIF orientation',()=>{
 let src=new Uint8ClampedArray(19*17*4);for(let i=0;i<src.length;i+=4)src.set([123,55,200,255],i);
 for(const profile of [null,parseICC(standardAdobeRGB())]){
  const out=reduceRGBA(19,17,7,9,(y,c)=>src.subarray(y*19*4,(y+c)*19*4),profile);
  assert.ok(out.every((x,i)=>x===[123,55,200,255][i%4]));
 }
 const a=orientRGBA(new Uint8ClampedArray([1,0,0,255,2,0,0,255,3,0,0,255,4,0,0,255,5,0,0,255,6,0,0,255]),3,2,6);
 assert.equal(a.w,2);assert.equal(a.h,3);assert.deepEqual(Array.from(a.rgba.filter((_,i)=>i%4===0)),[4,1,5,2,6,3]);
});
test('lossless display PNG retains source ICC bytes',async()=>{
 const png=Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=','base64');
 const icc=standardAdobeRGB(),tagged=await tagPNG(new Blob([png],{type:'image/png'}),icc);
 const parsed=await pngProfile(new Uint8Array(await tagged.arrayBuffer()));
 assert.deepEqual(parsed.icc,icc);
});


import {displaySize} from './public/display.js';
test('display target is physical pixels, never larger than source',()=>{
 assert.deepEqual(displaySize(768,512,500,333,2),[768,512]);
 assert.deepEqual(displaySize(1024,768,300,225,1),[300,225]);
 assert.deepEqual(displaySize(1024,768,300,225,2),[600,450]);
});
test('sharper positive lowpass step response without ringing',()=>{
 const src=new Uint8ClampedArray(256*4);
 for(let i=0;i<256;i++){let z=i<128?0:255;src.set([z,z,z,255],i*4)}
 const out=reduceRGBA(256,1,64,1,()=>src).filter((_,i)=>i%4===0);
 assert.ok(out[31]<=110&&out[32]>=237);
 assert.ok(out.every((x,i)=>!i||x>=out[i-1]));
});

test('stress diagnostic returns exactly two modes; gamut guard preserves saturated red instead of whitening',()=>{
 const pix=new Uint8ClampedArray([255,0,0,255,230,10,20,255,160,30,35,255,120,80,75,255,40,40,40,255]);
 const opts={category:'red',dl:.8,dc:1,hue:0,stressCompare:'red'};
 const a=run(pix,5,1,opts);
 assert.deepEqual(a.results.map(x=>x.mode),['oklab_adaptive','oklab_guarded']);
 assert.ok(a.results[0].rgba[1]>50);
 assert.deepEqual(Array.from(a.results[1].rgba.slice(0,4)),[255,0,0,255]);
 assert.ok(a.results[1].metrics.limited_pct>0);
 assert.deepEqual(run(pix,5,1,{...opts,stressCompare:'hls'}).results.map(x=>x.mode),['hls','oklab_guarded']);
 assert.equal(run(pix,5,1,{...opts,stressCompare:null}).results.length,4);
});
