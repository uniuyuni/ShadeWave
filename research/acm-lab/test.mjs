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
 const token='test-only-long-secret-123456789',env={IMAGES:bucket,LAB_TOKEN:token};
 const req=(path,method='GET',body,auth=true)=>new Request('https://example.invalid/api/'+path,{method,body,headers:auth?{Authorization:'Bearer '+token}:{}});
 assert.equal((await worker.fetch(req('experiments'),{})).status,503);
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
