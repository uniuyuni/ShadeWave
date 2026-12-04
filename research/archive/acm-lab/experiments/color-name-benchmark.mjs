// ACM color naming benchmark: manually mapped, explicit basic terms only.
export function benchmark(csvs){
 const parse=line=>{let a=[],v='',q=false;for(let i=0;i<line.length;i++){let c=line[i];if(c==='"'){if(q&&line[i+1]==='"'){v+='"';i++}else q=!q}else if(c===','&&!q){a.push(v);v=''}else v+=c}a.push(v);return a};
 const maps={de:{grun:'green',hellgrun:'green',dunkelgrun:'green',gelbgrun:'green',olivgrun:'green',rot:'red',hellrot:'red',dunkelrot:'red',blau:'blue',hellblau:'blue',dunkelblau:'blue',gelb:'yellow',orange:'orange',turkis:'cyan',lila:'purple',violett:'purple',pink:'magenta',rosa:'magenta',braun:'other',grau:'other',schwarz:'other',weiss:'other',weis:'other'},fr:{vert:'green',vertclair:'green',vertfonce:'green',vertolive:'green',rouge:'red',rougeclair:'red',rougefonce:'red',bleu:'blue',bleuclair:'blue',bleufonce:'blue',jaune:'yellow',orange:'orange',turquoise:'cyan',violet:'purple',rose:'magenta',magenta:'magenta',marron:'other',brun:'other',gris:'other',noir:'other',blanc:'other'}};
 const clamp=x=>Math.min(1,Math.max(0,x)),smooth=x=>{x=clamp(x);return x*x*(3-2*x)},lin=x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4;
 const lab=(r,g,b)=>{r=lin(r);g=lin(g);b=lin(b);let l=Math.cbrt(.4122214708*r+.5363325363*g+.0514459929*b),m=Math.cbrt(.2119034982*r+.6806995451*g+.1073969566*b),s=Math.cbrt(.0883024619*r+.2817188376*g+.6299787005*b);return [.2104542553*l+.793617785*m-.0040720468*s,1.9779984951*l-2.428592205*m+.4505937099*s,.0259040371*l+.7827717662*m-.808675766*s]};
 const dist=(a,b)=>Math.abs((a-b+540)%360-180);
 const cats=['red','orange','yellow','green','cyan','blue','purple','magenta'];
 const datasets={};const counts={};
 for(const lang of Object.keys(maps)){
  let all=0,rows=[];for(const line of csvs[lang].split(/\r?\n/).slice(1)){let f=parse(line);if(f[6]!=='rgb'||f[12]!=='full')continue;all++;let name=maps[lang][f[3]],rgb=f.slice(7,10).map(Number);if(!name||!f[0]||f[0]==='0'||rgb.some(v=>!Number.isFinite(v)||v<0||v>255))continue;
  let v=rgb.map(v=>v/255);rows.push({id:f[0],name,rgb:v,lab:lab(...v)})}
  datasets[lang]=rows;counts[lang]={all,used:rows.length,participants:new Set(rows.map(r=>r.id)).size,labels:Object.fromEntries([...cats,'other'].map(c=>[c,rows.filter(r=>r.name===c).length]))};
 }
 function fixed(r,cat){let [L,a,b]=r.lab,C=Math.hypot(a,b),h=(Math.atan2(b,a)*180/Math.PI+360)%360,g=smooth((C-.006)/.04),v=[28,58,105,140,195,265,300,340].map(x=>Math.exp(-.5*(dist(h,x)/23)**2)*g);return v[cats.indexOf(cat)]/(v.reduce((a,b)=>a+b,0)+.06+1-g)}
 function hls(r,cat){let [a,b,c]=r.rgb,m=Math.max(a,b,c),n=Math.min(a,b,c),d=m-n,L=(m+n)/2,S=d?d/(1-Math.abs(2*L-1)):0,H=d?((m===a?(b-c)/d:m===b?2+(c-a)/d:4+(a-b)/d)*60+360)%360:0;return (1-smooth((dist(H,[0,35,60,120,180,240,280,320][cats.indexOf(cat)])-15)/25))*smooth(S/.15)}
 function learned(r,train,cat){let num=0,den=0;for(const x of train){let d=(r.lab[0]-x.lab[0])**2+(r.lab[1]-x.lab[1])**2+(r.lab[2]-x.lab[2])**2,w=Math.exp(-d/(2*.045**2));den+=w;if(x.name===cat)num+=w}return den>1e-9?num/den:0}
 function metric(data,cat,score){let rows=data.map(r=>[score(r),r.name===cat]).sort((a,b)=>b[0]-a[0]),P=rows.filter(r=>r[1]).length,N=rows.length-P,tp=0,fp=0,auc=0,ap=0,prevX=0,prevY=0,hit=0,tn=0,fn=0,fpos=0;for(let i=0;i<rows.length;){let j=i;while(j<rows.length&&rows[j][0]===rows[i][0]){let [s,y]=rows[j];if(y)tp++;else fp++;if(s>=.5){if(y)hit++;else fpos++}else{if(y)fn++;else tn++}j++}let x=fp/N,y=tp/P;auc+=(x-prevX)*(y+prevY)/2;ap+=(y-prevY)*tp/(tp+fp);prevX=x;prevY=y;i=j}return {n:rows.length,positive:P,auc:+auc.toFixed(4),ap:+ap.toFixed(4),f1:+(2*hit/(2*hit+fpos+fn||1)).toFixed(4),tp:hit,fp:fpos,fn,tn}}
 let results=[];for(const [training,testing] of [['de','fr'],['fr','de']])for(const cat of ['green','red']){let tr=datasets[training],te=datasets[testing];results.push({training,testing,category:cat,hls:metric(te,cat,r=>hls(r,cat)),fixed:metric(te,cat,r=>fixed(r,cat)),learned:metric(te,cat,r=>learned(r,tr,cat))})}return {counts,results};
}

// Run with downloaded original CSV files: node color-name-benchmark.mjs de.csv fr.csv
import {readFileSync} from 'node:fs';
if(process.argv.length===4) console.log(JSON.stringify(benchmark({de:readFileSync(process.argv[2],'utf8'),fr:readFileSync(process.argv[3],'utf8')}),null,2));
