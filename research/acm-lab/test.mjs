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
