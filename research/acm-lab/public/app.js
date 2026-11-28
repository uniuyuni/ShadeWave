import {reduceBitmap,orientRGBA,RESIZE_VERSION} from './resize.js';
import {setManagedImage,releaseManagedImages,retryManagedImage} from './display.js';
import {parseICC,jpegSegments,tagJPEG,pngProfile,applyMatrix,displayCapabilities,resolveInputColor} from './icc.js';
import {PLAN_VERSION,planFor,reviewPairs,remaining,report} from './research.js';
const $=id=>document.getElementById(id), clamp=(x,a=0,b=1)=>Math.max(a,Math.min(b,x));
const categories=[['global','全','#777'],['red','赤','#c85555'],['orange','橙','#cc8b4d'],['yellow','黄','#b8ad50'],['green','緑','#729b57'],['cyan','青緑','#4d9998'],['blue','青','#537cc0'],['purple','紫','#8b73b0'],['magenta','桃','#b96c99']];
const labels={hls:'一般HLS（参考）',oklab_fixed:'OKLab・同じ固定マスク',oklab_base:'OKLab・固定色名スコア',oklab_adaptive:'OKLab・画像分布適応'};
const sliders=[['dl','明度',-100,100,0],['dc','クロマ',-100,100,0],['hue','色相',-100,100,0],['separation','色分離',-100,100,0],['width','対照色域',30,200,100]];
let category='green',input=null,queue=[],record=null,pair=0,worker=null,cancelled=false,busy=false,token='',rep={L:.60,C:.12,h:2.35},cloudItems=[],localItems=[],reviewBusy=false,voteBusy=false,mapProfile=null,pairTransition=false;
const displayInfo=displayCapabilities();
function notice(s){$('notice').textContent=s}
function el(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n}
function options(){let o={category,sweep:$('sweep').checked};for(const [id] of sliders)o[id]=Number($(id).value)/100;return o}
function setSlider(id,v){$(id).value=Math.round(v*100);$(id+'Val').textContent=$(id).value}
for(const [id,name,min,max,def] of sliders){const label=el('label'),t=el('span',name),input=el('input'),val=el('output',String(def));input.type='range';input.id=id;input.min=min;input.max=max;input.value=def;input.setAttribute('aria-label',name);val.id=id+'Val';input.oninput=()=>{val.textContent=input.value;drawMap()};label.append(t,input,val);$('sliders').append(label)}
setSlider('dl',-.15);setSlider('dc',.4);
for(const [id,name,c] of categories){let b=el('button',name);b.style.background=c;b.dataset.cat=id;b.title=name;b.onclick=()=>{category=id;updateCategory();$('mapNote').textContent='代表色は次の実験で更新'};$('swatches').append(b)}
function updateCategory(){for(const b of $('swatches').children)b.classList.toggle('active',b.dataset.cat===category);$('mapCategory').textContent=categories.find(c=>c[0]===category)[1];drawMap()}
function rgb(L,a,b){let l=(L+.3963377774*a+.2158037573*b)**3,m=(L-.1055613458*a-.0638541728*b)**3,s=(L-.0894841775*a-1.291485548*b)**3;return [4.0767416621*l-3.3077115913*m+.2309699292*s,-1.2684380046*l+2.6097574011*m-.3413193965*s,-.0041960863*l-.7034186147*m+1.707614701*s]}
function color(L,C,h){let v=rgb(L,C*Math.cos(h),C*Math.sin(h));if(CSS.supports('color','color(xyz-d65 0.2 0.3 0.4)'))return 'color(xyz-d65 '+applyMatrix([.4123907992659595,.357584339383878,.1804807884018343,.2126390058715104,.715168678767756,.0721923153607337,.01933081871559185,.11919477979462599,.9505321522496607],...v).join(' ')+')';return 'rgb('+v.map(v=>{v=clamp(v);return Math.round(255*(v<=.0031308?12.92*v:1.055*v**(1/2.4)-.055))}).join(',')+')'}
const xy=(L,C)=>[28+184*clamp(C/.4),158-143*clamp(L)];
function drawMap(){let o=options(),g=Math.exp(o.dl),L=rep.L*g/(1-rep.L+rep.L*g+1e-12),C=rep.C*Math.exp(o.dc*.55),[x,y]=xy(rep.L,rep.C),[xx,yy]=xy(L,C);
 for(const [id,cx,cy,l,c] of [['origin',x,y,rep.L,rep.C],['point',xx,yy,L,C]]){$(id).setAttribute('cx',cx);$(id).setAttribute('cy',cy);$(id).setAttribute('fill',color(l,c,rep.h))}
 $('arrow').setAttribute('d','M'+x+' '+y+' L'+xx+' '+yy);let ex=Math.min(198,x+58);
 for(const [id,txt,ey] of [['bright','bt',Math.max(16,y-38)],['chroma','ct',y],['depth','dt',Math.min(148,y+38)]]){$(id).setAttribute('d','M'+x+' '+y+' L'+ex+' '+ey);$(txt).setAttribute('x',Math.min(195,ex+2));$(txt).setAttribute('y',ey-3)}
 let points=[];for(let i=0;i<=32;i++){let l=i/32,lo=0,hi=.45;for(let j=0;j<12;j++){let mid=(lo+hi)/2;let v=rgb(l,mid*Math.cos(rep.h),mid*Math.sin(rep.h));if(mapProfile)v=applyMatrix(mapProfile.inverse,...v);if(v.every(v=>v>=-1e-7&&v<=1+1e-7))lo=mid;else hi=mid}points.push(xy(l,lo).join(' '))}
 $('gamut').setAttribute('d','M28 158 L'+points.join(' L')+' L28 15 Z');
}
$('graph').onpointerdown=e=>{$('graph').setPointerCapture(e.pointerId);mapMove(e)};
$('graph').onpointermove=e=>{if($('graph').hasPointerCapture(e.pointerId))mapMove(e)};
function mapMove(e){let pt=$('graph').createSVGPoint();pt.x=e.clientX;pt.y=e.clientY;pt=pt.matrixTransform($('graph').getScreenCTM().inverse());let L=clamp((158-pt.y)/143,.001,.999),C=clamp((pt.x-28)/184*.4),L0=clamp(rep.L,.001,.999);setSlider('dl',clamp(Math.log(L/(1-L))-Math.log(L0/(1-L0)),-1,1));if(rep.C>.0001)setSlider('dc',clamp(Math.log(Math.max(.0001,C)/rep.C)/.55,-1,1));drawMap()}
$('mapToggle').onclick=()=>{$('map').hidden=!$('map').hidden;drawMap()};$('closeMap').onclick=()=>{$('map').hidden=true};$('expand').onclick=()=>{$('map').classList.toggle('large');$('map').style.left='8px';$('map').style.top='8px'};
let drag=null;$('mapHead').onpointerdown=e=>{if(e.target.closest('button'))return;drag={x:e.clientX,y:e.clientY,l:$('map').offsetLeft,t:$('map').offsetTop};$('mapHead').setPointerCapture(e.pointerId)};$('mapHead').onpointermove=e=>{if(!drag)return;let p=$('preview'),m=$('map');m.style.left=clamp(drag.l+e.clientX-drag.x,0,Math.max(0,p.clientWidth-m.offsetWidth))+'px';m.style.top=clamp(drag.t+e.clientY-drag.y,0,Math.max(0,p.clientHeight-m.offsetHeight))+'px'};$('mapHead').onpointerup=$('mapHead').onpointercancel=()=>drag=null;
$('reset').onclick=()=>{for(const [id,,, ,def] of sliders)setSlider(id,def/100);drawMap()};
function canvas(w,h){let c=document.createElement('canvas');c.width=w;c.height=h;return c}
function dataImage(bytes,w,h,mask=false,icc=null){let c=canvas(w,h),ctx=c.getContext('2d',{colorSpace:'srgb'});ctx.putImageData(new ImageData(bytes,w,h),0,0);let url=c.toDataURL('image/jpeg',mask?.90:.95);
 if(mask||!icc)return url;
 const b=Uint8Array.from(atob(url.split(',')[1]),x=>x.charCodeAt(0)),tagged=tagJPEG(b,icc);let binary='';for(let i=0;i<tagged.length;i+=16384)binary+=String.fromCharCode(...tagged.subarray(i,i+16384));return 'data:image/jpeg;base64,'+btoa(binary);
}
function demo(){let c=canvas(640,400),ctx=c.getContext('2d'),m=canvas(640,400),mx=m.getContext('2d');ctx.fillStyle='#93b5d0';ctx.fillRect(0,0,640,400);mx.fillStyle='#000';mx.fillRect(0,0,640,400);let seed=7;const random=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};function ellipse(x,y,rx,ry,col,target){for(const [g,fill] of [[ctx,col],[mx,target?'#fff':'#000']]){g.fillStyle=fill;g.beginPath();g.ellipse(x,y,rx,ry,0,0,Math.PI*2);g.fill()}}for(let i=0;i<55;i++)ellipse(55+random()*365,25+random()*350,20+random()*40,9+random()*20,['#a5b343','#6b8c36','#315a36','#477c64','#9cae69','#75823c'][i%6],true);for(let i=0;i<9;i++)ellipse(475+i%3*48,90+Math.floor(i/3)*80,14,14,['#d0c346','#d1a33e','#a5b343'][i%3],false);let truth=Uint8Array.from({length:640*400},(_,i)=>0),mask=mx.getImageData(0,0,640,400).data;for(let i=0;i<truth.length;i++)truth[i]=mask[i*4]>127?1:0;return {name:'合成見本 v2',w:640,h:400,rgba:ctx.getImageData(0,0,640,400).data,truth,preview:c.toDataURL('image/jpeg',.9)}}
async function decode(file,fallback=$('fallbackColor').value){
 if(file.size>50*1024*1024)throw Error('50MBを超えるファイル');
 const bytes=new Uint8Array(await file.arrayBuffer());let info,type;
 if(bytes[0]===255&&bytes[1]===216){info=jpegSegments(bytes);type='image/jpeg'}
 else if(bytes[0]===137&&bytes[1]===80){info=await pngProfile(bytes);type='image/png'}
 else throw Error('ICC対応版ではJPEG・PNGのみ。RAW、HEIC等は未対応です');
 const resolved=resolveInputColor(info,fallback),icc=resolved.icc;
 const profile=icc?parseICC(icc):null;
 // The stripped image is decoded as numeric RGB, not color-transformed to sRGB.
 const b=await createImageBitmap(new Blob([info.clean],{type}),{imageOrientation:'none',colorSpaceConversion:'none',premultiplyAlpha:'none'});
 let orient=info.orientation||1,scale=Math.min(1,1024/Math.max(b.width,b.height)),bw=Math.max(1,Math.round(b.width*scale)),bh=Math.max(1,Math.round(b.height*scale)),scaled;
 try{scaled=reduceBitmap(b,bw,bh,profile)}finally{b.close()}
 const {rgba,w,h}=orientRGBA(scaled,bw,bh,orient);
 return {name:file.name,w,h,rgba,truth:null,profile,icc,colorLabel:resolved.label,colorSource:resolved.source,preview:dataImage(rgba,w,h,false,icc)};
}
function showInput(v){input=v;mapProfile=v.profile||null;drawMap();setManagedImage($('source'),v.preview,v.w,v.h,true);$('sourceName').textContent=v.name+' · '+v.w+'×'+v.h+' · '+(v.colorLabel||'sRGB 合成見本');$('colorInput').textContent=v.colorLabel||'sRGB 合成見本'}
$('demo').onclick=()=>{if(busy||reviewBusy)return;queue=[];$('files').value='';showInput(demo());notice('合成見本（緑の意図マスクあり）')};
$('files').onchange=async()=>{if(busy||reviewBusy)return;queue=Array.from($('files').files);if(queue.length)try{showInput(await decode(queue[0]));notice(queue.length+'枚を選択')}catch(e){input=null;notice(String(e))}};
$('fallbackColor').onchange=async()=>{if(busy||reviewBusy||!queue.length)return;try{showInput(await decode(queue[0]));notice('色空間を設定しました。自動実験を開始できます。')}catch(e){input=null;notice(String(e))}};
const dbp=new Promise((resolve,reject)=>{let q=indexedDB.open('acm-lab-web',1);q.onupgradeneeded=()=>q.result.createObjectStore('experiments',{keyPath:'id'});q.onsuccess=()=>resolve(q.result);q.onerror=()=>reject(q.error)});
async function dbop(mode,fn){let db=await dbp;return new Promise((resolve,reject)=>{let t=db.transaction('experiments',mode),r=fn(t.objectStore('experiments'));t.oncomplete=()=>resolve(r.result);t.onerror=()=>reject(t.error);t.onabort=()=>reject(t.error)})}
const saveLocal=r=>dbop('readwrite',s=>s.put(r)), getLocal=id=>dbop('readonly',s=>s.get(id));
async function api(path,init={}){if(!token)throw Error('秘密キーを入力してください');let res=await fetch('/api/'+path,{...init,headers:{Authorization:'Bearer '+token,...init.headers},cache:'no-store'});if(!res.ok){let msg=await res.json().catch(()=>({}));throw Error(msg.error||'HTTP '+res.status)}return res.json()}
async function sync(r){if(!token)throw Error('先にクラウド接続してください');let body=JSON.stringify({...r,votes:[]});if(new Blob([body]).size>8*1024*1024)throw Error('結果が8MBを超えました。強度を1段階にしてください');await api('experiments/'+r.id,{method:'PUT',headers:{'Content-Type':'application/json','X-Lab-Name':encodeURIComponent(r.name)},body});for(const v of r.votes||[])if(!v.synced){let saved=await api('experiments/'+r.id+'/votes',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(v)});Object.assign(v,saved,{synced:true})}r.cloud=true;await saveLocal(r)}
async function refresh(){try{localItems=await dbop('readonly',s=>s.getAll());}catch(e){localItems=[]}if(token)try{let data=await api('experiments');cloudItems=data.items;$('cloudState').textContent='クラウド接続済み'}catch(e){notice(String(e));$('cloudState').textContent='同期エラー'}else cloudItems=[];let all=new Map(cloudItems.map(x=>[x.id,x]));for(let r of localItems)all.set(r.id,{...all.get(r.id),...r});$('history').replaceChildren();for(const r of [...all.values()].sort((a,b)=>a.id.localeCompare(b.id))){let b=el('button',(cloudItems.some(x=>x.id===r.id)?'☁ ':'端末 ')+(r.name||r.id)+(Array.isArray(r.pairs)&&!currentResize(r)?' [旧縮小]':'')+' · '+new Date(r.created).toLocaleString());b.onclick=()=>loadRecord(r.id);$('history').append(b)}if(!all.size)$('history').append(el('small','履歴なし'));dashboard()}
async function loadRecord(id){if(busy||reviewBusy||voteBusy)return;try{let r=await getLocal(id);if(token&&cloudItems.some(x=>x.id===id)){let remote=await api('experiments/'+id),v=await api('experiments/'+id+'/votes'),pending=(r?.votes||[]).filter(x=>!x.synced);r={...remote,cloud:true,votes:[...v.votes.map(x=>({...x,synced:true})),...pending]};await saveLocal(r)}if(!r)throw Error('結果が見つかりません');record=r;input=null;queue=[];$('files').value='';showRecord();notice('履歴を表示中。再実験する場合は元画像を選択してください。')}catch(e){notice(String(e))}}
$('connect').onclick=async()=>{token=$('token').value.trim();try{await api('experiments');$('token').value='';await refresh();notice('接続成功。「未同期の結果をまとめて同期」で端末の実験を保存できます。')}catch(e){token='';notice(String(e));$('cloudState').textContent='未接続'}};
$('refresh').onclick=refresh;
$('saveCloud').onclick=async()=>{
 if(busy||reviewBusy||voteBusy)return;
 if(!token){notice('先に秘密キーを入力して「接続・履歴取得」を押してください。');return}
 reviewBusy=true;const controls=['saveCloud','connect','refresh','autoRun','run','reviewNext','nextRecord'];for(const id of controls)$(id).disabled=true;updateReviewReady();
 let sent=0,skipped=0,failed=[];
 try{
  // Check authentication before reading or uploading any local records.
  await api('experiments');
  const ids=await dbop('readonly',s=>s.getAllKeys());
  if(!ids.length){notice('このブラウザに保存された実験はありません。クラウドに保存済みの記録は履歴から確認できます。');return}
  for(let i=0;i<ids.length;i++){
   let r=await getLocal(ids[i]);if(!r)continue;
   if(r.cloud&&!(r.votes||[]).some(v=>!v.synced)){skipped++;continue}
   notice('保存済みの実験を同期中 '+(i+1)+' / '+ids.length);
   try{await sync(r);sent++;if(record?.id===r.id)record=r}
   catch(e){failed.push({name:r.name||r.id,error:e.message});if(record?.id===r.id)record=r}
  }
  await refresh();
  notice((failed.length?'同期終了（一部失敗）：':'同期完了：')+'新規・更新 '+sent+'件／同期済み '+skipped+'件'+(failed.length?'／失敗 '+failed.length+'件（端末内に保持）\n'+failed.slice(0,5).map(x=>x.name+'：'+x.error).join('\n'):'。'));
 }catch(e){notice('同期できませんでした：'+e.message+'。保存済みの結果は削除していません。')}
 finally{reviewBusy=false;for(const id of controls)$(id).disabled=false;updateReviewReady()}
};
function compute(v,o){return new Promise((resolve,reject)=>{worker=new Worker('/engine.js');worker.onmessage=e=>{if(e.data.progress){notice(v.name+' · '+e.data.progress);return}worker.terminate();worker=null;if(e.data.error)reject(Error(e.data.error));else resolve(e.data.result)};worker.onerror=e=>{worker.terminate();worker=null;reject(Error(e.message||'Worker error'))};worker.postMessage({rgba:v.rgba,w:v.w,h:v.h,truth:o.category==='green'?v.truth:null,options:o,profile:v.profile||null});cancelCompute=()=>{if(worker){worker.terminate();worker=null;reject(Error('停止しました'))}}})}
let cancelCompute=()=>{};$('cancel').onclick=()=>{cancelled=true;cancelCompute()};
async function execute(automatic){
 if(busy||reviewBusy||voteBusy)return;
 busy=true;cancelled=false;for(const id of ['run','autoRun','files','demo','reviewNext','nextRecord','fallbackColor'])$(id).disabled=true;$('cancel').disabled=false;
 let opts=options(),files=queue.slice(),count=files.length||1,syncErrors=0,done=0,failures=0,last=null,prepared=[];
 $('progress').value=0;$('progress').max=count;
 try{
  if(automatic&&!files.length&&(!input||input.truth))showInput(demo());
  if(!files.length&&!input)throw Error('写真を選択してください');
  // Decode one file at a time. Do not keep all images in memory.
  $('progress').max=automatic?count*2:count;
  for(let i=0;i<count;i++){
   if(cancelled)break;
   let v;try{v=files.length?await decode(files[i]):input}catch(e){failures++;notice('画像読込失敗: '+e.message);continue}
   if(cancelled)break;showInput(v);
   let plans=automatic?planFor(v):[{id:'manual',label:'手動実験',options:opts}];
   if(automatic&&plans.length===1)$('progress').max=Math.max(1,$('progress').max-1);
   for(const task of plans){
    if(cancelled)break;
    notice((i+1)+'/'+count+'枚 · '+task.label);
    let result=await compute(v,task.options);
    let created=new Date().toISOString(),id=String(9999999999999-Date.now()).padStart(13,'0')+'-'+crypto.randomUUID();
    let r={id,created,name:v.name,source:v.preview,w:v.w,h:v.h,colorManagement:{input:v.colorLabel||'sRGB 合成見本',source:v.colorSource||'synthetic-srgb',working:'OKLab float32 / source RGB gamut',resize:v.truth?'synthetic-native':RESIZE_VERSION,output:v.profile?'source ICC tagged JPEG':'sRGB JPEG',profile:v.profile?{name:v.profile.name,matrix:v.profile.matrix,inverse:v.profile.inverse}:null,display:displayInfo},options:task.options,task:{id:task.id,label:task.label,planVersion:automatic?PLAN_VERSION:'manual'},version:result.version,representative:result.representative,centers:result.centers,results:result.results.map(x=>({mode:x.mode,strength:x.strength,metrics:x.metrics,image:dataImage(x.rgba,v.w,v.h,false,v.icc),mask:dataImage(x.mask,v.w,v.h,true)})),votes:[]};
    r.pairs=reviewPairs(r.results,automatic);await saveLocal(r);last=r;record=r;done++;$('progress').value=done;renderReport(r);
    if(token)try{await sync(r)}catch(e){syncErrors++}
   }
  }
 }catch(e){if(!cancelled){failures++;notice('実験中断: '+e.message)}}
 finally{
  busy=false;for(const id of ['run','autoRun','files','demo','reviewNext','nextRecord','fallbackColor'])$(id).disabled=false;$('cancel').disabled=true;
  if(last){record=last;showRecord()}updateReviewReady();
  await refresh();
  if(done||cancelled)notice((cancelled?'停止 · ':'')+done+'件の実験を保存。'+(failures?' 失敗 '+failures+'件。':'')+(syncErrors?' 同期失敗 '+syncErrors+'件（端末内保存済み）。':token?' クラウド同期済み。':' 端末内保存。')+'「評価待ちを見る」から確認できます。');
 }
}
$('run').onclick=()=>execute(false);$('autoRun').onclick=()=>execute(true);
function currentResize(r){return ['synthetic-native',RESIZE_VERSION].includes(r.colorManagement?.resize)}
function updateReviewReady(){
 const visible=!$('blind').hidden,states=[$('imgA').dataset.resizeState,$('imgB').dataset.resizeState],error=states.includes('error'),ready=visible&&!pairTransition&&states.every(s=>s==='ready');
 for(const b of document.querySelectorAll('[data-vote]'))b.disabled=!ready||busy||reviewBusy||voteBusy;
 $('reviewDisplayStatus').textContent=error?'比較画像の表示に失敗しました。再描画してください。':ready?'表示準備完了':visible?'同じ表示条件で画像を準備中…':'';
 $('retryDisplay').hidden=!error||!visible;
}
document.addEventListener('acm-image-state',e=>{if(e.target.id==='imgA'||e.target.id==='imgB')updateReviewReady()});
$('retryDisplay').onclick=()=>{retryManagedImage($('imgA'));retryManagedImage($('imgB'))};
function renderReport(r){
 $('reportLines').replaceChildren();
 if(!r)return;
 $('reportLines').append(el('h3',r.task?.label||'保存済み実験'),el('small',r.name));
 if(!currentResize(r))$('reportLines').append(el('p','旧縮小方式の記録です。新しい方式の評価と混ぜず、元画像から再実験してください。'));
 for(const line of report(r))$('reportLines').append(el('p',line));
}
function dashboard(){
 const ids=new Set([...localItems,...cloudItems].map(r=>r.id));
 let known=localItems.filter(r=>Array.isArray(r.pairs)),active=known.filter(r=>currentResize(r)||$('includeOld').checked),pending=active.reduce((n,r)=>n+remaining(r).length,0),rated=active.reduce((n,r)=>n+r.pairs.length-remaining(r).length,0);
 $('doneCount').textContent=ids.size;$('pendingCount').textContent=pending;$('ratedCount').textContent=rated;
 const unknown=cloudItems.filter(r=>!known.some(x=>x.id===r.id)).length;
 $('countNote').textContent=unknown?'クラウド未確認 '+unknown+'件。評価待ち検索で取得します。':token?'取得済みの端末・クラウド記録から集計（他端末の評価は再取得時に反映）':'端末内の記録から集計（クラウド接続で共有）';
}
async function findReview(exclude=null){
 if(busy||reviewBusy||voteBusy)return;
 reviewBusy=true;$('reviewNext').disabled=true;$('nextRecord').disabled=true;$('autoRun').disabled=true;
 try{
  await refresh();
  let ids=[...new Set([...cloudItems,...localItems].map(r=>r.id))].sort();
  if(exclude)ids=ids.filter(id=>id!==exclude);
  for(let id of ids){
   let r=await getLocal(id);
   // For synced records refresh votes before trusting pending state.
   if(token&&cloudItems.some(x=>x.id===id)){
    let votes=await api('experiments/'+id+'/votes');
    if(!r)r=await api('experiments/'+id);
    let unsynced=(r.votes||[]).filter(x=>!x.synced&&x.id);
    // A remotely loaded record has an empty vote list, by design.
    r={...r,cloud:true,votes:[...votes.votes.map(x=>({...x,synced:true})),...unsynced]};await saveLocal(r);
   }
   if(r&&remaining(r).length&&(currentResize(r)||$('includeOld').checked)){record=r;input=null;queue=[];$('files').value='';showRecord();await refresh();$('reviewPanel').scrollIntoView({behavior:'smooth',block:'start'});notice('評価待ちの実験を表示中');return}
  }
  await refresh();notice('現行縮小方式の未評価の組はありません。旧記録は履歴から確認できます。');
 }catch(e){notice('評価待ち検索: '+e.message)}
 finally{reviewBusy=false;$('reviewNext').disabled=false;$('nextRecord').disabled=false;$('autoRun').disabled=false;updateReviewReady()}
}
$('includeOld').onchange=dashboard;$('reviewNext').onclick=()=>findReview();$('nextRecord').onclick=()=>findReview(record?.id);
function showRecord(){pair=remaining(record)[0]??0;renderReport(record);rep=record.representative;mapProfile=record.colorManagement?.profile||null;$('colorInput').textContent=record.colorManagement?.input||'旧版記録・sRGB';category=record.options.category;for(const [id] of sliders)setSlider(id,record.options[id]??0);$('sweep').checked=record.options.sweep;updateCategory();$('mapNote').textContent='代表色の目標位置（個々の画素の結果ではない）';setManagedImage($('source'),record.source,record.w,record.h,true);$('sourceName').textContent=record.name+' · 保存結果 · '+(record.colorManagement?.input||'旧版 sRGB');$('detailPanel').hidden=true;$('blind').hidden=!remaining(record).length;$('emptyBlind').hidden=!!remaining(record).length;$('emptyBlind').textContent='この実験の評価は完了しました。「評価待ちを見る」で次へ。';showPair()}
function showPair(){if(!record?.pairs.length){updateReviewReady();return}let [a,b]=record.pairs[pair];pairTransition=true;setManagedImage($('imgA'),record.results[a].image,record.w,record.h);setManagedImage($('imgB'),record.results[b].image,record.w,record.h);pairTransition=false;updateReviewReady();$('pairNumber').textContent=(record.pairs.length-remaining(record).length)+' / '+record.pairs.length+' 評価済み';$('reviewQuestion').textContent=(record.task?.label||'色彩補正')+'：自然で美しく、補正の意図に近い方を選んでください。';$('votes').textContent='このペアの評価 '+record.votes.filter(x=>x.pair===pair).length+'件';$('reason').value=''}
$('nextPair').onclick=()=>{if(record?.pairs.length&&!voteBusy){let rest=remaining(record),i=rest.indexOf(pair);pair=rest.length?rest[(i+1)%rest.length]:(pair+1)%record.pairs.length;showPair()}};
for(const button of document.querySelectorAll('[data-vote]'))button.onclick=async()=>{
 if(!record||busy||reviewBusy||voteBusy||pairTransition||[$('imgA'),$('imgB')].some(img=>img.dataset.resizeState!=='ready'))return;
 voteBusy=true;let buttons=[...document.querySelectorAll('[data-vote]')];buttons.forEach(x=>x.disabled=true);
 let r=record,v={pair,choice:button.dataset.vote,reason:$('reason').value,time:new Date().toISOString(),id:crypto.randomUUID(),synced:false},saved=false;
 try{
  r.votes.push(v);await saveLocal(r);saved=true;
  if(token&&r.cloud){let x=await api('experiments/'+r.id+'/votes',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(v)});Object.assign(v,x,{synced:true});await saveLocal(r)}
  if(record===r){let rest=remaining(r);if(rest.length){pair=rest[0];showPair()}else{$('blind').hidden=true;$('emptyBlind').hidden=false;$('emptyBlind').textContent='この実験の評価は完了しました。「評価待ちを見る」で次へ。'}renderReport(r)}
  await refresh();notice('評価を保存しました');
 }catch(e){if(!saved)r.votes=r.votes.filter(x=>x!==v);notice(saved?'端末に保存済み。同期失敗: '+e.message:'評価保存失敗: '+e.message)}
 finally{voteBusy=false;updateReviewReady()}
};
$('reveal').onclick=()=>{if(!record)return;$('detailPanel').hidden=false;releaseManagedImages($('results'));$('results').replaceChildren();for(const r of record.results){let box=el('div',undefined,'result'),img=el('img'),mask=el('img'),title=el('h3',labels[r.mode]+' ×'+r.strength);setManagedImage(img,r.image,record.w,record.h);setManagedImage(mask,r.mask,record.w,record.h);img.alt='補正結果';mask.alt='選択マスク';box.append(title,img,el('small','選択マスク'),mask);for(const [k,v] of Object.entries(r.metrics))box.append(el('div',k+': '+(v===null?'対象外':Number(v).toFixed(4))));$('results').append(box)}let [a,b]=record.pairs[pair]||[];if(a===undefined)return;notice('現在のペア: A='+labels[record.results[a].mode]+' / B='+labels[record.results[b].mode])};
// Export all stored evidence in one action, without photos, masks or secrets.
// Two-image diagnostic, outside the formal review queue. No automatic save or upload.
$('stressRun').onclick=async()=>{
 if(busy||reviewBusy||voteBusy)return;
 reviewBusy=true;const buttons=['stressRun','autoRun','run','reviewNext','nextRecord','saveCloud','connect','refresh','files','demo','fallbackColor'];const prior=buttons.map(id=>$(id).disabled);buttons.forEach(id=>$(id).disabled=true);updateReviewReady();
 const panel=$('stressPanel'),status=$('stressStatus');panel.open=true;status.textContent='強補正を計算中…';
 $('stressImages').hidden=true;
 try{
  let v,cat='red',comparison=$('stressCompare').value;
  if(comparison==='hls'&&queue.length){v=await decode(queue[0]);cat=planFor(v)[0].options.category}
  else{
   // Reuse the most informative saved red experiment, with ICC-tagged preview intact.
   const ids=await dbop('readonly',s=>s.getAllKeys());let best=null,bestScore=-1;
   for(const id of ids){const r=await getLocal(id);if(!r?.source||!currentResize(r)||r.options?.category!=='red')continue;const score=(r.votes||[]).filter(x=>x.choice==='reject').length*100+Math.max(0,...(r.results||[]).map(x=>x.metrics?.pre_gamut_pct||0));if(score>bestScore){bestScore=score;best=r}}
   if(!best&&queue.length){v=await decode(queue[0]);if(comparison==='hls')cat=planFor(v)[0].options.category}
   else if(best){const blob=await (await fetch(best.source)).blob();v=await decode(new File([blob],best.name,{type:blob.type}),best.colorManagement?.profile?'adobe':'srgb');if(comparison==='hls')cat=best.options.category}
   else throw Error('保存済みの赤の写真がありません。元の写真を選択してください。');
  }
  const o={category:cat,dl:$('stressDirection').value==='depth'?-.8:.8,dc:1,hue:0,separation:0,width:1,sweep:false,stressCompare:comparison};
  const result=await compute(v,o),[a,b]=result.results;
  $('stressLeftLabel').textContent=comparison==='hls'?'一般HLS（参考）':'従来の画像適応ACM';
  $('stressRightLabel').textContent='色域制約付きACM（試験）';
  $('stressImages').hidden=false;
  setManagedImage($('stressA'),dataImage(a.rgba,v.w,v.h,false,v.icc),v.w,v.h);
  setManagedImage($('stressB'),dataImage(b.rgba,v.w,v.h,false,v.icc),v.w,v.h);
  status.textContent=v.name+' / '+cat+' / 明度 '+(o.dl>0?'+80':'−80')+'・クロマ +100。右の補正制限画素 '+b.metrics.limited_pct.toFixed(1)+'%、平均要求変位の抑制 '+(b.metrics.mean_requested_shift_lost*100).toFixed(1)+'%。同じ操作量ですが、実際の色差は揃えていません。評価・保存は不要です。';
  panel.scrollIntoView({behavior:'smooth',block:'start'});
 }catch(e){status.textContent='比較できませんでした：'+e.message}
 finally{reviewBusy=false;buttons.forEach((id,i)=>$(id).disabled=prior[i]);updateReviewReady()}
};
$('exportAll').onclick=async()=>{
 if(busy||reviewBusy||voteBusy)return;
 const button=$('exportAll');button.disabled=true;
 try{
  const ids=await dbop('readonly',s=>s.getAllKeys()),records=[];
  for(const id of ids){
   const r=await getLocal(id);if(!r)continue;
   records.push({id:r.id,created:r.created,name:r.name,w:r.w,h:r.h,version:r.version,task:r.task,options:r.options,
    colorManagement:r.colorManagement,representative:r.representative,centers:r.centers,
    results:(r.results||[]).map(x=>({mode:x.mode,strength:x.strength,metrics:x.metrics})),
    pairs:r.pairs||[],votes:(r.votes||[]).map(v=>({pair:v.pair,choice:v.choice,reason:v.reason,time:v.time,id:v.id})),screening:r.screening});
  }
  if(!records.length){notice('このブラウザに実験記録がありません。実験を行ったブラウザで出力してください。');return}
  const out={schema:'acm-evidence-1',exported:new Date().toISOString(),scope:'local IndexedDB; not an exhaustive cloud export',records};
  const url=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{type:'application/json'})),a=el('a');
  a.href=url;a.download='ACM-evidence-'+new Date().toISOString().slice(0,10)+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  notice(records.length+'件の実験・評価を一括出力しました。画像は含みません。追加の目視評価は不要です。');
 }catch(e){notice('一括出力失敗：'+e.message)}finally{button.disabled=false}
};
$('export').onclick=()=>{if(!record)return;let out={...record,source:undefined,results:record.results.map(({image,mask,...x})=>x)},url=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{type:'application/json'}));let a=el('a');a.href=url;a.download='acm-'+record.id+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
$('displayInfo').textContent=displayInfo.gamut+' / P3 Canvas '+(displayInfo.canvasP3?'対応':'未確認')+' / float16 '+(displayInfo.float16?'対応':'未確認')+'（実際のモニターICCの正確性は判定できません）';updateCategory();showInput(demo());notice('「自動実験を開始」で、すぐに合成見本を検証できます。');fetch('/api/status').then(r=>r.json()).then(x=>$('cloudState').textContent=x.configured?'秘密キーで接続':!x.storage?'R2未接続（端末内モード）':'LAB_TOKEN未設定（端末内モード）').catch(()=>$('cloudState').textContent='端末内モード');refresh();
