const {chromium}=require('playwright'),fs=require('fs');const R=__dirname+'/sim',O=__dirname+'/';
(async()=>{const b=await chromium.launch();const p=await b.newPage({viewport:{width:1500,height:1100}});const e=[];p.on('pageerror',x=>e.push(String(x)));p.on('console',m=>{if(m.type()==='error')e.push(m.text())});
await p.route('http://sim.test/**',r=>{const f=R+new URL(r.request().url()).pathname;if(!fs.existsSync(f))return r.fulfill({status:404,body:''});const t=f.endsWith('.html')?'text/html':f.endsWith('.js')?'text/javascript':'application/wasm';r.fulfill({body:fs.readFileSync(f),contentType:t})});
const idle=()=>p.waitForFunction(()=>document.getElementById('busy').style.display==='none',null,{timeout:180000});
const set=async(id,v)=>{await p.evaluate(([id,v])=>{const el=document.getElementById(id);el.value=v;el.dispatchEvent(new Event('input'))},[id,v]);await p.waitForTimeout(400);await idle()};
await p.goto('http://sim.test/index.html');await idle();
await p.click('#photos button[data-key=DSF6470]');await p.waitForTimeout(300);await idle();
await p.click('#mMask');
const cv=await p.locator('#cv').boundingBox();const at=(px,py)=>p.mouse.click(cv.x+px*cv.width/1024,cv.y+py*cv.height/684);
await at(880,180);await idle();await set('shade',75);await set('bSat',0);await set('bEx',50);
await p.locator('.anc').nth(1).click({position:{x:20,y:10}});await at(960,200);await idle();await set('shade',25);await set('bEx',50);
console.log(await p.evaluate(()=>[...document.querySelectorAll('.anc .st')].map(x=>x.textContent).join(' / ')));
await p.locator('#cv').screenshot({path:O+'mask_none.png'});
for(const id of ['eOlipP']){await p.click('#'+id);await p.waitForTimeout(600);const t=Date.now();await idle();console.log(id,'ms',Date.now()-t);await p.locator('#cv').screenshot({path:O+'mask_'+id+'.png'})}
await p.click('#mCurve');await p.waitForTimeout(600);await idle();console.log('curve:',await p.evaluate(()=>[...document.querySelectorAll('.anc .st')].map(x=>x.textContent).join(' / ')));
await p.screenshot({path:O+'mask_ui.png'});await p.click('#mMask');await p.waitForTimeout(300);await p.screenshot({path:O+'mask_ui2.png'});
console.log('errs',e);await b.close()})();
