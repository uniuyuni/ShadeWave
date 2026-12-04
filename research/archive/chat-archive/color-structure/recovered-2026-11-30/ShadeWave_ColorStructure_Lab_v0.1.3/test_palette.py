from pathlib import Path
from playwright.sync_api import sync_playwright
import hashlib,json,sys
root=Path(__file__).parent
photo=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/mnt/data/color_wheel_p0/A_original.png')
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
 results={}
 for folder in ['color_structure_lab_v012','color_structure_lab_v013']:
  page=b.new_page(viewport={'width':1440,'height':900});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  page.set_content((root/'baseline_v012.html' if folder.endswith('012') else root/'index.html').read_text());page.locator('#file').set_input_files(str(photo));page.wait_for_function('labTest.getPixels().W>0');page.wait_for_timeout(200)
  page.evaluate('()=>{let {W,H}=labTest.getPixels();for(let [x,y] of [[.85,.56],[.18,.42],[.45,.18]])labTest.pickColor(Math.floor(W*x),Math.floor(H*y))}')
  page.wait_for_timeout(300);page.locator('#sep').fill('35');page.wait_for_timeout(1100)
  r=page.evaluate('''async()=>{let im=new Image;im.src=document.querySelector('#wheel image').getAttribute('href');await im.decode();let c=document.createElement('canvas');c.width=c.height=640;let x=c.getContext('2d');x.drawImage(im,0,0);let rgba=[[320,100],[540,320],[320,540],[100,320]].map(([a,b])=>Array.from(x.getImageData(a,b,1,1).data)), data=labTest.getPixels().output, chips=[...document.querySelectorAll('#realPalette .chip')],ref=[...document.querySelectorAll('#refPalette .chip')],actual=chips.map(e=>e.style.backgroundColor),valid=chips.filter(e=>e.dataset.pixel!==undefined).map(e=>{let k=+e.dataset.pixel*4;return e.style.backgroundColor===`rgb(${data[k]}, ${data[k+1]}, ${data[k+2]})`}), hash=await crypto.subtle.digest('SHA-256',data);return {rgba,actual,ref:ref.map(e=>e.style.backgroundColor),valid,hash:Array.from(new Uint8Array(hash)).map(x=>x.toString(16).padStart(2,'0')).join('')}}'''.replace("hash=await crypto.subtle.digest('SHA-256',data)","hash=Array.from(data).reduce((h,v)=>Math.imul(h^v,16777619)>>>0,2166136261)").replace("Array.from(new Uint8Array(hash)).map(x=>x.toString(16).padStart(2,'0')).join('')","hash"))
  # Verify output byte for byte in Python rather than relying on a rolling hash.
  r['sha256']=hashlib.sha256(__import__('base64').b64decode(page.evaluate('()=>{let d=labTest.getPixels().output,s="";for(let i=0;i<d.length;i+=16384)s+=String.fromCharCode(...d.subarray(i,i+16384));return btoa(s)}'))).hexdigest()
  if folder.endswith('013'):
   r['wheel_stats']=page.evaluate('''()=>{let m=0,smin=1,smax=0,lmin=1,lmax=0;for(let i=0;i<1440;i++){let v=labTest.wheelRGB(i/4).map(x=>x/255),q=labTest.lab(...v.map(x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4)),h=Math.atan2(q[2],q[1])*180/Math.PI,d=Math.abs(((h-i/4+540)%360)-180),a=Math.max(...v),b=Math.min(...v),l=(a+b)/2,s=(a-b)/(1-Math.abs(2*l-1));m=Math.max(m,d);smin=Math.min(smin,s);smax=Math.max(smax,s);lmin=Math.min(lmin,l);lmax=Math.max(lmax,l)}return {maxHueError:m,smin,smax,lmin,lmax}}''')
   assert len(r['valid'])==9 and all(r['valid']);assert r['wheel_stats']['maxHueError']<2;assert all(v[3]==255 for v in r['rgba']);assert r['wheel_stats']['smin']>.47 and r['wheel_stats']['smax']<.49
  assert not errors,errors;results[folder]=r;page.close()
 assert results['color_structure_lab_v012']['sha256']==results['color_structure_lab_v013']['sha256']
 assert results['color_structure_lab_v012']['ref']==results['color_structure_lab_v013']['ref']
 print(json.dumps(results,ensure_ascii=False,indent=2));print('PASS: actual output pixel chips, B palette HSL values, OKLab angle, reference palette unchanged, rendered image SHA256 identical')
 b.close()
