// Runs the pure functions of the Lab v8 HTML unchanged in Node and prints JSON results.
// usage: node v8_reference.js <v8.html> <input.json>
'use strict';
const fs = require('fs');
const [html, inputPath] = process.argv.slice(2);
const src = fs.readFileSync(html, 'utf8');
const script = src.slice(src.indexOf('<script>') + 8, src.lastIndexOf('</script>'));
function grab(name) {            // function body by brace matching
  const i = script.indexOf('function ' + name + '(');
  if (i < 0) throw new Error('missing ' + name);
  let j = script.indexOf('{', i), depth = 0;
  for (; j < script.length; j++) { if (script[j] === '{') depth++; else if (script[j] === '}' && --depth === 0) break; }
  return script.slice(i, j + 1);
}
function grabConst(prefix) {     // a top-level statement up to the next ';' at depth 0
  const i = script.indexOf(prefix); let j = i, depth = 0;
  for (; j < script.length; j++) { const c = script[j]; if ('{(['.includes(c)) depth++; else if ('})]'.includes(c)) depth--; else if (c === ';' && depth === 0) break; }
  return script.slice(i, j + 1);
}
const code = [
  "const clamp=(x,a=0,b=1)=>Math.max(a,Math.min(b,x));",
  grabConst('const looks='), grabConst('const defaultState='),
  grabConst('const toLin='), grabConst('const lut='),
  ...['lab', 'rgb', 'gamut', 'analyze', 'localField', 'params', 'correctionLab', 'lookLab', 'pixel', 'makeClusters'].map(grab),
].join('\n');
const input = JSON.parse(fs.readFileSync(inputPath, 'utf8'));
const run = new Function('input', `'use strict';let source,linear,est,clusters;${code}
source={data:Uint8ClampedArray.from(input.rgba),width:input.w,height:input.h};
linear=new Float32Array(input.w*input.h*3);
for(let i=0,j=0;i<source.data.length;i+=4,j+=3){linear[j]=lut[source.data[i]];linear[j+1]=lut[source.data[i+1]];linear[j+2]=lut[source.data[i+2]]}
est={g:[1,1,1],n:0,desc:''};analyze();makeClusters();
const init=defaultState(); if(est.n<.025) init.strength=0;
const out={est,clusters,init,cases:[]};
for(const c of input.cases){const s={...defaultState(),...c.state};
  for(const k of ['cedits','ledits']){const e={};for(const [i,d] of Object.entries(s[k]||{})){const p=params(s,k==='cedits');let q;
      const v=clusters[+i].v; if(k==='cedits'){p.ce=[];q=correctionLab(...v,p)}else{p.le=[];q=lookLab(...lab(...gamut(...correctionLab(...v,p))),p)}
      e[i]={a:q[1],b:q[2],da:d[0],db:d[1]}} s[k]=e}
  const p=params(s,c.base),px=[];for(let j=0;j<linear.length;j+=3)px.push(...pixel(linear[j],linear[j+1],linear[j+2],p));
  out.cases.push({state:s,base:c.base,px})}
return out;`);
process.stdout.write(JSON.stringify(run(input)));
