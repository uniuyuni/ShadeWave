function runACM(rgba,w,h,options,truth=null,progress=()=>{},profile=null){
 const N=w*h, names=['red','orange','yellow','green','cyan','blue','purple','magenta'], hp=[0,35,60,120,180,240,280,320], op=[28,58,105,140,195,265,300,340];
 const clamp=(v,a=0,b=1)=>Math.min(b,Math.max(a,v)), smooth=v=>{v=clamp(v);return v*v*(3-2*v)}, dist=(a,b)=>Math.abs(((a-b+540)%360)-180), lin=x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4, enc=x=>{x=clamp(x);return x<=.0031308?12.92*x:1.055*x**(1/2.4)-.055};
 const lab=(r,g,b)=>{let l=Math.cbrt(.4122214708*r+.5363325363*g+.0514459929*b),m=Math.cbrt(.2119034982*r+.6806995451*g+.1073969566*b),s=Math.cbrt(.0883024619*r+.2817188376*g+.6299787005*b);return [.2104542553*l+.793617785*m-.0040720468*s,1.9779984951*l-2.428592205*m+.4505937099*s,.0259040371*l+.7827717662*m-.808675766*s]};
 const rgb=(L,a,b)=>{let l=(L+.3963377774*a+.2158037573*b)**3,m=(L-.1055613458*a-.0638541728*b)**3,s=(L-.0894841775*a-1.291485548*b)**3;return [4.0767416621*l-3.3077115913*m+.2309699292*s,-1.2684380046*l+2.6097574011*m-.3413193965*s,-.0041960863*l-.7034186147*m+1.707614701*s]};
 const matrix=(m,r,g,b)=>[m[0]*r+m[1]*g+m[2]*b,m[3]*r+m[4]*g+m[5]*b,m[6]*r+m[7]*g+m[8]*b];
 const toLab=(r,g,b)=>profile?lab(...matrix(profile.matrix,profile.curves[0].decode[Math.round(clamp(r)*255)],profile.curves[1].decode[Math.round(clamp(g)*255)],profile.curves[2].decode[Math.round(clamp(b)*255)])):lab(lin(r),lin(g),lin(b));
 const toOutput=(L,a,b)=>{let v=rgb(L,a,b);return profile?matrix(profile.inverse,...v):v};
 const encodeOutput=(v,k)=>{if(!profile)return enc(v);let t=profile.curves[k].encode,x=clamp(v)*(t.length-1),i=Math.min(t.length-2,Math.floor(x));return t[i]+(t[i+1]-t[i])*(x-i)};
 const hls=(r,g,b)=>{let max=Math.max(r,g,b),min=Math.min(r,g,b),d=max-min,L=(max+min)/2,H=0,S=d?d/(1-Math.abs(2*L-1)):0;if(d)H=(max===r?(g-b)/d:max===g?2+(b-r)/d:4+(r-g)/d)*60;return [(H+360)%360,L,S]};
 const fromHls=(H,L,S)=>{let C=(1-Math.abs(2*L-1))*S,X=C*(1-Math.abs(H/60%2-1)),m=L-C/2;let p=H<60?[C,X,0]:H<120?[X,C,0]:H<180?[0,C,X]:H<240?[0,X,C]:H<300?[X,0,C]:[C,0,X];return p.map(x=>clamp(x+m))};
 const ci=names.indexOf(options.category), global=options.category==='global';if(!global&&ci<0)throw Error('Unknown category');
 const Q=new Float32Array(N*3), H=new Float32Array(N*3), base=new Float32Array(N), fixed=new Float32Array(N),adaptive=new Float32Array(N);
 const score=(L,a,b)=>{if(global)return 1;let C=Math.hypot(a,b),hue=(Math.atan2(b,a)*180/Math.PI+360)%360,gate=smooth((C-.006)/.04),sum=0,v=0;for(let j=0;j<8;j++){let z=Math.exp(-.5*(dist(hue,op[j])/23)**2)*gate;sum+=z;if(j===ci)v=z;}return v/(sum+.06+1-gate)};
 let width=clamp(Number(options.width)||1,.3,2);
 for(let i=0;i<N;i++){let j=i*4,k=i*3,r=rgba[j]/255,g=rgba[j+1]/255,b=rgba[j+2]/255,q=toLab(r,g,b),v=hls(r,g,b);Q.set(q,k);H.set(v,k);base[i]=score(...q);fixed[i]=global?1:(1-smooth((dist(v[0],hp[ci])-15*width)/(25*width)))*smooth(v[2]/.15);}
 progress('analysis');
 let centers=[];
 if(global)adaptive.fill(1);else{
  const count=Math.min(2048,N),K=Math.min(10,count),samples=Array.from({length:count},(_,i)=>Math.floor((i+.5)*N/count));
  const D=(i,c)=>.65**2*(Q[i*3]-c[0])**2+(Q[i*3+1]-c[1])**2+(Q[i*3+2]-c[2])**2;
  centers.push(Array.from(Q.slice(samples[0]*3,samples[0]*3+3)));
  while(centers.length<K){let best=-1,bidx=samples[0];for(const i of samples){let d=Math.min(...centers.map(c=>D(i,c)));if(d>best){best=d;bidx=i}}if(best<1e-12)break;centers.push(Array.from(Q.slice(bidx*3,bidx*3+3)))}
  const nearest=i=>{let j=0,d=Infinity;for(let c=0;c<centers.length;c++){let v=D(i,centers[c]);if(v<d){d=v;j=c}}return j};
  for(let it=0;it<12;it++){let sums=centers.map(()=>[0,0,0,0]);for(const i of samples){let t=sums[nearest(i)];for(let j=0;j<3;j++)t[j]+=Q[i*3+j];t[3]++}centers=centers.map((c,j)=>sums[j][3]?sums[j].slice(0,3).map(v=>v/sums[j][3]):c)}
  let stats=centers.map(()=>[0,0,0,0,0]);for(const i of samples){let k=nearest(i),s=stats[k];for(let j=0;j<3;j++)s[j]+=(Q[i*3+j]-centers[k][j])**2;s[3]+=base[i];s[4]++}
  let models=centers.map((c,j)=>{let s=stats[j],n=Math.max(1,s[4]),v=s.slice(0,3).map((x,k)=>Math.max(x/n,k===0?.000025:.000064));return {c,v,member:s[4]?s[3]/n:score(...c),logdet:-.5*Math.log(v[0]*v[1]*v[2])}});
  for(let i=0;i<N;i++){let j=i*3,L=Q[j],a=Q[j+1],b=Q[j+2],max=-Infinity,logs=[];for(const m of models){let z=m.logdet-.25*((L-m.c[0])**2/m.v[0]+(a-m.c[1])**2/m.v[1]+(b-m.c[2])**2/m.v[2]);logs.push(z);max=Math.max(max,z)}let num=0,den=0;for(let k=0;k<models.length;k++){let v=Math.exp(logs[k]-max);num+=v*models[k].member;den+=v}adaptive[i]=(.45*base[i]+.55*(den?num/den:base[i]))*smooth(Math.hypot(a,b)/.012)}
 }
 let sw=0,sl=0,sa=0,sb=0;for(let i=0;i<N;i++){let m=base[i],j=i*3;sw+=m;sl+=m*Q[j];sa+=m*Q[j+1];sb+=m*Q[j+2]}let representative={L:sw?sl/sw:.5,C:sw?Math.hypot(sa,sb)/sw:0,h:Math.atan2(sb,sa)};
 let results=[],modes=options.stressCompare?(options.stressCompare==='hls'?['hls','oklab_guarded']:['oklab_adaptive','oklab_guarded']):options.separation?['oklab_fixed','oklab_base','oklab_adaptive']:['hls','oklab_fixed','oklab_base','oklab_adaptive'];
 let valid=r=>r.every(v=>v>=-1e-7&&v<=1+1e-7);
 for(let strength of (options.sweep?[.5,1]:[1]))for(const mode of modes){
  const t0=Date.now(),mask=mode==='hls'||mode==='oklab_fixed'?fixed:mode==='oklab_base'?base:adaptive,out=new Uint8ClampedArray(rgba),mimg=new Uint8ClampedArray(N*4),deltas=new Float32Array(N);let total=0,bad=0,limited=0,limitSum=0,affected=0,tp=0,union=0,inD=0,outD=0,inN=0,outN=0,muA=0,muB=0,mw=0;
  let dl=clamp(options.dl||0,-1,1)*strength,dc=clamp(options.dc||0,-1,1)*strength,hh=clamp(options.hue||0,-1,1)*strength,sep=clamp(options.separation||0,-1,1)*strength;
  if(sep)for(let i=0;i<N;i++){let j=i*3;mw+=mask[i];muA+=mask[i]*Q[j+1];muB+=mask[i]*Q[j+2]}muA/=mw||1;muB/=mw||1;
  let gain=Math.exp(dl),cg=Math.exp(dc*.55),angle=hh*Math.PI/6,cs=Math.cos(angle),sn=Math.sin(angle),sg=Math.exp(sep*.4)-1;
  for(let i=0;i<N;i++){let j=i*3,k=i*4,m=mask[i],L=Q[j],a=Q[j+1],b=Q[j+2],v=[rgba[k]/255,rgba[k+1]/255,rgba[k+2]/255];
   if(m>0&&(dl||dc||hh||sep)){
    if(mode==='hls'){v=fromHls((H[j]+m*hh*30+360)%360,clamp(H[j+1]+m*dl*.20),clamp(H[j+2]*Math.exp(m*dc*.55)))}
    else{let l=L+m*(L*gain/(1-L+L*gain+1e-12)-L),aa=a+m*((a*cs-b*sn)*cg+(a-muA)*sg-a),bb=b+m*((a*sn+b*cs)*cg+(b-muB)*sg-b),r=toOutput(l,aa,bb);if(!valid(r)){bad++;if(mode==='oklab_guarded'){// Preserve the requested direction; stop before the source gamut boundary.
 let lo=0,hi=1;for(let it=0;it<16;it++){let t=(lo+hi)/2;if(valid(toOutput(L+t*(l-L),a+t*(aa-a),b+t*(bb-b))))lo=t;else hi=t}r=lo>0?toOutput(L+lo*(l-L),a+lo*(aa-a),b+lo*(bb-b)):toOutput(L,a,b);limited++;limitSum+=1-lo;
 }else{l=clamp(l);let lo=0,hi=1;for(let it=0;it<14;it++){let mid=(lo+hi)/2;if(valid(toOutput(l,aa*mid,bb*mid)))lo=mid;else hi=mid}r=toOutput(l,aa*lo,bb*lo)}}v=r.map(encodeOutput)}
    out[k]=Math.round(v[0]*255);out[k+1]=Math.round(v[1]*255);out[k+2]=Math.round(v[2]*255);
   }
   let q=toLab(out[k]/255,out[k+1]/255,out[k+2]/255),d=Math.hypot(q[0]-L,q[1]-a,q[2]-b);deltas[i]=d;total+=d;if(d>.005)affected++;
   let mv=Math.round(m*255);mimg[k]=mimg[k+1]=mimg[k+2]=mv;mimg[k+3]=255;
   if(truth){let t=!!truth[i],s=m>=.5;if(t&&s)tp++;if(t||s)union++;if(t){inD+=d;inN++}else{outD+=d;outN++}}
  }
  deltas.sort();let metrics={mean_delta_ok:total/N,p95_delta_ok:deltas[Math.floor((N-1)*.95)],affected_pct:100*affected/N,pre_gamut_pct:mode==='hls'?null:100*bad/N,elapsed_ms:Date.now()-t0};if(mode==='oklab_guarded')Object.assign(metrics,{limited_pct:100*limited/N,mean_requested_shift_lost:limitSum/N});if(truth)Object.assign(metrics,{iou:tp/Math.max(1,union),inside_delta_ok:inD/Math.max(1,inN),outside_delta_ok:outD/Math.max(1,outN)});
  results.push({mode,strength,metrics,rgba:out,mask:mimg});progress(mode+' '+strength);
 }
 return {representative,results,centers,version:'0.4-icc.1'};
}
self.onmessage=e=>{try{const {rgba,w,h,options,truth,profile}=e.data;const result=runACM(rgba,w,h,options,truth,value=>self.postMessage({progress:value}),profile);const transfer=result.results.flatMap(r=>[r.rgba.buffer,r.mask.buffer]);self.postMessage({result},transfer)}catch(error){self.postMessage({error:String(error)})}};
