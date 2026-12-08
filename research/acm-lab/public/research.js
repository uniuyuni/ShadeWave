// Small, preregistered comparison plans. No model/API or autonomous claims.
export const PLAN_VERSION='acm-auto-01';
const preset=(id,label,category,dl,dc,hue=0)=>({id,label,options:{category,dl,dc,hue,separation:0,width:1,sweep:false}});
export function planFor(input){
 if(input.truth)return [preset('E02-synthetic','緑の選択精度（正解マスクあり）','green',-.15,.4)];
 // Rank likely visible categories using the same simple fixed HLS hue gates, for planning only.
 const names=['red','orange','yellow','green','cyan','blue','purple','magenta'],counts=names.map(()=>0),centers=[0,35,60,120,180,240,280,320];
 const pixels=input.rgba,step=Math.max(1,Math.floor(pixels.length/4/4096));
 for(let i=0;i<pixels.length;i+=4*step){
  const r=pixels[i]/255,g=pixels[i+1]/255,b=pixels[i+2]/255,max=Math.max(r,g,b),min=Math.min(r,g,b),d=max-min;
  if(d<.065||max<.08)continue;
  let h=((max===r?(g-b)/d:max===g?2+(b-r)/d:4+(r-g)/d)*60+360)%360;
  let best=0,dist=Infinity;for(let j=0;j<8;j++){let v=Math.abs((h-centers[j]+540)%360-180);if(v<dist){dist=v;best=j}}counts[best]+=d;
 }
 const sorted=names.map((n,i)=>({n,v:counts[i]})).sort((a,b)=>b.v-a.v);
 if(!sorted[0].v)return [preset('E01-neutral','全体の明度・クロマ変化','global',.18,.3)];
 const first=sorted[0].n;
 return [preset('E01-E02-depth','主要色の深み・補正範囲',first,-.2,.4),
         preset('E01-E02-light','主要色の輝き・補正範囲',first,.22,.35)];
}
export function reviewPairs(results,automatic=false){
 const pairs=[];
 if(automatic){
  // Adjacent ablations; comparison strength is identical, not calibrated equal visual effect.
  for(const [a,b] of [['hls','oklab_fixed'],['oklab_fixed','oklab_base'],['oklab_base','oklab_adaptive']]){
   const i=results.findIndex(r=>r.mode===a&&r.strength===1),j=results.findIndex(r=>r.mode===b&&r.strength===1);
   if(i>=0&&j>=0&&(!results[i].image||results[i].image!==results[j].image))pairs.push(Math.random()<.5?[i,j]:[j,i]);
  }
 }else for(let i=0;i<results.length-1;i++){if(results[i].strength!==results[i+1].strength)continue;pairs.push(Math.random()<.5?[i,i+1]:[i+1,i])}
 return pairs;
}
export function remaining(record){
 const seen=new Set((record.votes||[]).map(v=>v.pair));
 return (record.pairs||[]).map((_,i)=>i).filter(i=>!seen.has(i));
}
export function report(record){
 const r=record.results||[],a=r.find(x=>x.mode==='oklab_base'&&x.strength===1),b=r.find(x=>x.mode==='oklab_adaptive'&&x.strength===1),fixed=r.find(x=>x.mode==='oklab_fixed'&&x.strength===1);
 const lines=[];
 const pp=v=>(v*100).toFixed(1)+'%';
 if(a&&b&&Number.isFinite(a.metrics.iou)&&Number.isFinite(b.metrics.iou)){
  lines.push('選択一致率：固定色名 '+pp(a.metrics.iou)+' → 画像適応 '+pp(b.metrics.iou)+(fixed&&Number.isFinite(fixed.metrics.iou)?'（固定色域 '+pp(fixed.metrics.iou)+'）':'')+'。');
  const d=b.metrics.iou-a.metrics.iou,leak=b.metrics.outside_delta_ok-a.metrics.outside_delta_ok;
  lines.push(Math.abs(d)<.02?'この見本では画像適応による明確な改善を確認できません（暫定差2ポイント未満）。':d>0?'この見本では画像適応で選択一致率が上昇。':'この見本では画像適応で選択一致率が低下。');
  if(Number.isFinite(leak))lines.push('対象外の平均色差：'+a.metrics.outside_delta_ok.toFixed(4)+' → '+b.metrics.outside_delta_ok.toFixed(4)+'（小さいほど漏れが少ない）。');
 }else lines.push('実写には正解マスクがないため、選択精度の優劣は自動判定しません。');
 if(a&&b){lines.push('補正された面積：固定色名 '+a.metrics.affected_pct.toFixed(1)+'% → 画像適応 '+b.metrics.affected_pct.toFixed(1)+'%。面積だけで良否は決まりません。')}
 const pending=remaining(record).length;
 const votes=record.votes||[],wins={};let ties=0,rejects=0;
 for(const v of votes){if(v.choice==='tie'){ties++;continue}if(v.choice==='reject'){rejects++;continue}const indices=record.pairs?.[v.pair],i=indices?.[v.choice==='A'?0:1],mode=r[i]?.mode;if(mode)wins[mode]=(wins[mode]||0)+1;}
 const titles={hls:'一般HLS',oklab_fixed:'OKLab固定範囲',oklab_base:'固定色名',oklab_adaptive:'画像適応'};
 if(votes.length)lines.push('官能評価（票数・対戦回数は方式ごとに異なる）：'+Object.entries(wins).map(([k,v])=>(titles[k]||k)+' '+v+'票').concat(['差なし '+ties+'票','両方不適 '+rejects+'票']).join(' / ')+'。');
 lines.push(pending?'次に必要な判断：写真を比較して自然さ・好みを評価（残り '+pending+' 組）。':(record.pairs?.length?'この実験の比較評価は完了。別の実写でも再現するか確認してください。':'比較候補の表示画像が一致、または比較可能な組がありません。評価は省略。'));
 lines.push('方式の採否は複数画像・公平な補正強度・ShadeWave現行方式との比較後に判断します。');
 return lines;
}
