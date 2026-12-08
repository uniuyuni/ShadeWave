const headers={'Cache-Control':'no-store','X-Content-Type-Options':'nosniff'};
const json=(data,status=200)=>Response.json(data,{status,headers});
const idRE=/^[0-9]{13}-[a-f0-9-]{36}$/;
async function authorized(request,env){
 if(!env.LAB_TOKEN||env.LAB_TOKEN.length<24)return false;
 const token=request.headers.get('Authorization')||'';
 if(!token.startsWith('Bearer ')||token.length>512)return false;
 const enc=new TextEncoder();
 const [a,b]=await Promise.all([crypto.subtle.digest('SHA-256',enc.encode(token.slice(7))),crypto.subtle.digest('SHA-256',enc.encode(env.LAB_TOKEN))]);
 let diff=0;const x=new Uint8Array(a),y=new Uint8Array(b);for(let i=0;i<x.length;i++)diff|=x[i]^y[i];return diff===0;
}
async function body(request,limit){
 const declared=Number(request.headers.get('Content-Length')||0);
 if(declared>limit)throw new Error('too_large');
 if(!request.body)throw new Error('empty');
 const reader=request.body.getReader(),chunks=[];let n=0;
 while(true){const {done,value}=await reader.read();if(done)break;n+=value.byteLength;if(n>limit){await reader.cancel();throw new Error('too_large')}chunks.push(value)}
 const result=new Uint8Array(n);let offset=0;for(const c of chunks){result.set(c,offset);offset+=c.byteLength}return result;
}
export default {async fetch(request,env){
 const u=new URL(request.url),p=u.pathname;
 const store=env.ACM_RESULTS||env.IMAGES;
 const storage=!!store&&typeof store.list==='function'&&typeof store.put==='function';
 const tokenConfigured=typeof env.LAB_TOKEN==='string'&&env.LAB_TOKEN.length>=24;
 if(!p.startsWith('/api/'))return env.ASSETS.fetch(request);
 if(p==='/api/status'&&request.method==='GET')return json({version:'0.4.4',storage,tokenConfigured,configured:storage&&tokenConfigured});
 if(!storage||!tokenConfigured)return json({error:!storage?'R2 storage binding ACM_RESULTS is missing':'LAB_TOKEN secret is missing or shorter than 24 characters'},503);
 if(!await authorized(request,env))return json({error:'Invalid lab token'},401);
 try{
  if(p==='/api/experiments'&&request.method==='GET'){
   const cursor=u.searchParams.get('cursor')||undefined;
   const page=await store.list({prefix:'record/',limit:100,cursor,include:['customMetadata']});
   return json({items:page.objects.map(o=>({id:o.key.slice(7),name:o.customMetadata?.name||'',created:o.customMetadata?.created||o.uploaded.toISOString()})),cursor:page.truncated?page.cursor:null});
  }
  const parts=p.split('/'),id=parts[3];
  if(parts[2]!=='experiments'||!idRE.test(id||''))return json({error:'Not found'},404);
  const key='record/'+id;
  if(parts.length===4&&request.method==='PUT'){
   const data=await body(request,8*1024*1024);
   let name='';try{name=decodeURIComponent(request.headers.get('X-Lab-Name')||'').slice(0,120)}catch{}
   const created=new Date(9999999999999-Number(id.slice(0,13))).toISOString();
   await store.put(key,data,{httpMetadata:{contentType:'application/json'},customMetadata:{name,created}});
   return json({ok:true});
  }
  if(parts.length===4&&request.method==='GET'){
   const o=await store.get(key);return o?new Response(o.body,{headers:{...headers,'Content-Type':'application/json'}}):json({error:'Not found'},404);
  }
  if(parts.length===5&&parts[4]==='votes'){
   if(request.method==='POST'){
    if(!await store.head(key))return json({error:'Experiment not found'},404);
    const data=await body(request,8192),v=JSON.parse(new TextDecoder().decode(data));
    if(!['A','B','tie','reject'].includes(v.choice)||!Number.isInteger(v.pair)||v.pair<0||v.pair>40||typeof v.reason!=='string'||v.reason.length>2000)return json({error:'Invalid vote'},400);
    const vote={pair:v.pair,choice:v.choice,reason:v.reason,time:new Date().toISOString(),id:crypto.randomUUID()};
    await store.put('vote/'+id+'/'+vote.id,JSON.stringify(vote));return json(vote);
   }
   if(request.method==='GET'){
    const page=await store.list({prefix:'vote/'+id+'/',limit:50});
    const votes=await Promise.all(page.objects.map(async o=>{const v=await store.get(o.key);return v?await v.json():null}));
    return json({votes:votes.filter(Boolean),truncated:page.truncated});
   }
  }
  return json({error:'Not found'},404);
 }catch(error){if(error.message==='too_large')return json({error:'Upload limit exceeded'},413);if(error instanceof SyntaxError)return json({error:'Invalid JSON'},400);return json({error:'Storage request failed'},500)}
}};
