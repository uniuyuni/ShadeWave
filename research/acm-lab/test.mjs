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
